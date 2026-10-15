//===- Simulator.cpp - PJRT plugin's simulator-backend hooks --------------===//
#include "Simulator.h"

#include <atomic>
#include <chrono>
#include <fcntl.h>
#include <mutex>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

namespace cerebrasstablehlo {
namespace simulator {

bool backendEnabled() {
  const char *e = std::getenv("CEREBRASSTABLEHLO_BACKEND");
  return e && std::string(e) == "simulator";
}

bool timingEnabled() {
  const char *e = std::getenv("CEREBRASSTABLEHLO_TIMING_LOG");
  return e && *e;
}

double nowSeconds() {
  using namespace std::chrono;
  return duration<double>(system_clock::now().time_since_epoch()).count();
}

void timingAppend(const std::string &jsonLine) {
  const char *path = std::getenv("CEREBRASSTABLEHLO_TIMING_LOG");
  if (!path || !*path) return;
  static std::mutex mu;
  std::lock_guard<std::mutex> lock(mu);
  int fd = ::open(path, O_WRONLY | O_CREAT | O_APPEND, 0644);
  if (fd < 0) return;
  std::string line = jsonLine + "\n";
  (void)!::write(fd, line.data(), line.size());
  ::close(fd);
}

namespace {

/// Run a subprocess; return the exit code. stdout + stderr are appended
/// to `log` so the caller can include them in error messages.
int runSubprocess(const std::vector<std::string> &argv, std::string &log) {
  // Build argv with C-style char* pointers (last entry is NULL).
  std::vector<char *> cargv;
  cargv.reserve(argv.size() + 1);
  for (const std::string &s : argv) cargv.push_back(const_cast<char *>(s.c_str()));
  cargv.push_back(nullptr);

  int outFd[2];
  if (pipe(outFd) < 0) {
    log += "pipe() failed\n";
    return -1;
  }
  pid_t pid = fork();
  if (pid < 0) {
    log += "fork() failed\n";
    ::close(outFd[0]); ::close(outFd[1]);
    return -1;
  }
  if (pid == 0) {
    // Child: redirect stdout + stderr into the write end of the pipe.
    dup2(outFd[1], STDOUT_FILENO);
    dup2(outFd[1], STDERR_FILENO);
    ::close(outFd[0]);
    ::close(outFd[1]);
    execvp(cargv[0], cargv.data());
    std::fprintf(stderr, "execvp(%s) failed\n", cargv[0]);
    std::_Exit(127);
  }
  // Parent: read from the pipe until EOF, then wait.
  ::close(outFd[1]);
  char buf[4096];
  ssize_t n;
  while ((n = ::read(outFd[0], buf, sizeof(buf))) > 0)
    log.append(buf, n);
  ::close(outFd[0]);
  int status = 0;
  ::waitpid(pid, &status, 0);
  if (WIFEXITED(status)) return WEXITSTATUS(status);
  return -1;
}

/// Pick a unique build subdir, e.g. <buildRoot>/sim/{pid}_{counter}.
std::string uniqueSubdir(const std::string &buildRoot, const char *prefix) {
  static std::atomic<int> counter{0};
  int c = counter.fetch_add(1);
  fs::path p = fs::path(buildRoot) / "sim" /
               (std::string(prefix) + "_" + std::to_string(::getpid()) + "_" +
                std::to_string(c));
  std::error_code ec;
  fs::create_directories(p, ec);
  return p.string();
}

/// Trim ASCII whitespace from both ends of `s`.
std::string trim(std::string s) {
  size_t a = 0, b = s.size();
  while (a < b && std::isspace((unsigned char)s[a])) ++a;
  while (b > a && std::isspace((unsigned char)s[b - 1])) --b;
  return s.substr(a, b - a);
}

/// Very small JSON-ish field extractor — enough to read the handful of
/// keys we need out of cslc's manifest.json without linking a real parser.
/// Returns "" if not found. Robust to whitespace + nested braces.
std::string findJsonString(const std::string &json, const std::string &key) {
  std::string needle = "\"" + key + "\"";
  size_t i = json.find(needle);
  if (i == std::string::npos) return "";
  i = json.find(':', i);
  if (i == std::string::npos) return "";
  ++i;
  while (i < json.size() && (json[i] == ' ' || json[i] == '\t')) ++i;
  if (i >= json.size() || json[i] != '"') return "";
  ++i;
  size_t start = i;
  while (i < json.size() && json[i] != '"') ++i;
  return json.substr(start, i - start);
}

/// Parse a list-of-objects under "inputs" or "outputs" — extracting each
/// object's "name", "shape", "dtype", and optional "pe".
bool parseBufferList(const std::string &json, const std::string &key,
                     std::vector<BufferSpec> &out, std::string &err) {
  std::string needle = "\"" + key + "\"";
  size_t i = json.find(needle);
  if (i == std::string::npos) { err = "no " + key + " field"; return false; }
  i = json.find('[', i);
  if (i == std::string::npos) { err = key + " missing [ ]"; return false; }
  ++i;
  // Walk objects until ']'.
  while (true) {
    while (i < json.size() && (std::isspace((unsigned char)json[i]) ||
                                json[i] == ',')) ++i;
    if (i >= json.size()) { err = key + " unterminated"; return false; }
    if (json[i] == ']') break;
    if (json[i] != '{') { err = key + " expected { at " + std::to_string(i);
                          return false; }
    // Find the matching '}' — naive brace counting (no nested braces in
    // our cslc-emitted manifests).
    size_t start = i;
    int depth = 0;
    for (; i < json.size(); ++i) {
      if (json[i] == '{') ++depth;
      else if (json[i] == '}') { --depth; if (depth == 0) { ++i; break; } }
    }
    std::string obj = json.substr(start, i - start);
    BufferSpec b;
    b.name = findJsonString(obj, "name");
    b.hostDtype = findJsonString(obj, "dtype");
    // Parse shape = [ ... ]
    {
      size_t s = obj.find("\"shape\"");
      if (s != std::string::npos) {
        s = obj.find('[', s);
        size_t e = obj.find(']', s);
        std::string body = obj.substr(s + 1, e - s - 1);
        std::stringstream ss(body);
        std::string num;
        while (std::getline(ss, num, ',')) {
          num = trim(num);
          if (!num.empty()) b.shape.push_back(std::stoll(num));
        }
      }
    }
    // Optional pe = [x, y]
    {
      size_t s = obj.find("\"pe\"");
      if (s != std::string::npos) {
        s = obj.find('[', s);
        size_t e = obj.find(']', s);
        std::string body = obj.substr(s + 1, e - s - 1);
        std::stringstream ss(body);
        std::string num;
        std::vector<int> coords;
        while (std::getline(ss, num, ',')) {
          num = trim(num);
          if (!num.empty()) coords.push_back(std::stoi(num));
        }
        if (coords.size() == 2) { b.pe_x = coords[0]; b.pe_y = coords[1]; }
      }
    }
    out.push_back(std::move(b));
  }
  return true;
}

std::string parseManifest(const std::string &manifestPath, Artifact &art) {
  std::ifstream in(manifestPath);
  if (!in) return "cannot read manifest " + manifestPath;
  std::stringstream ss;
  ss << in.rdbuf();
  std::string json = ss.str();
  art.launch = findJsonString(json, "launch");
  std::string err;
  if (!parseBufferList(json, "inputs", art.inputs, err))
    return "manifest: " + err;
  if (!parseBufferList(json, "outputs", art.outputs, err))
    return "manifest: " + err;
  return "";
}

std::string getEnvOr(const char *name, const std::string &fallback) {
  if (const char *e = std::getenv(name)) return e;
  return fallback;
}

/// Bytes per element of a jax_meta.json host dtype.
size_t hostElementBytes(const std::string &dt) {
  if (dt == "f64" || dt == "i64" || dt == "u64")
    return 8;
  if (dt == "bf16" || dt == "f16" || dt == "i16" || dt == "u16")
    return 2;
  if (dt == "pred" || dt == "i8" || dt == "u8" || dt == "f8e4m3fn" ||
      dt == "f8e5m2" || dt == "f4e2m1fn")
    return 1;
  return 4;
}

/// Host dtypes whose elements are not the device's 32-bit words (i64 / ui64
/// are two words each, byte for byte, and ui32 is one: those travel raw).
bool isNarrowHostDtype(const std::string &dt) {
  return dt == "bf16" || dt == "f16" || dt == "f8e4m3fn" || dt == "f8e5m2" ||
         dt == "f4e2m1fn" || dt == "i8" || dt == "u8" || dt == "i16" ||
         dt == "u16";
}

float f32FromBits(uint32_t b) {
  float f;
  std::memcpy(&f, &b, 4);
  return f;
}
uint32_t bitsOfF32(float f) {
  uint32_t b;
  std::memcpy(&b, &f, 4);
  return b;
}

/// The f32 value of an f8E4M3FN byte.
float f8e4m3fnToF32(uint8_t v) {
  uint32_t e = (v >> 3) & 0xf, m = v & 7;
  float r;
  if (e == 15 && m == 7)
    r = std::numeric_limits<float>::quiet_NaN();
  else if (e == 0)
    r = (float)m / 512.0f;
  else
    r = f32FromBits(((e + 120) << 23) | (m << 20));
  return (v & 0x80) ? -r : r;
}

/// The f8E4M3FN byte nearest `f` (ties to even); NaN past 448 (the type has
/// no infinity), as XLA's convert gives it.
uint8_t f32ToF8e4m3fn(float f) {
  uint32_t b = bitsOfF32(f);
  uint8_t sg = (b >> 24) & 0x80;
  if (std::isnan(f))
    return sg | 0x7f;
  uint32_t a = b & 0x7fffffff;
  float af = f32FromBits(a);
  uint32_t code;
  if (af < 0.015625f) {
    double t = (double)af * 512.0;
    double lo = std::floor(t), fr = t - lo;
    uint32_t q = (uint32_t)lo;
    if (fr > 0.5 || (fr == 0.5 && (q & 1)))
      ++q;
    code = q; // 8 is the smallest normal's code
  } else {
    uint32_t r = (a + 0x7ffff + ((a >> 20) & 1)) & 0xfff00000;
    if (f32FromBits(r) > 448.0f)
      return sg | 0x7f;
    code = (((r >> 23) - 120) << 3) | ((r >> 20) & 7);
  }
  return sg | (uint8_t)code;
}

/// The f32 value of an f16 bit pattern.
float f16ToF32(uint16_t h) {
  uint32_t e = (h >> 10) & 31, m = h & 1023;
  float r;
  if (e == 0)
    r = std::ldexp((float)m, -24);
  else if (e == 31) // a NaN keeps its payload: f16 m -> f32 m << 13
    r = m ? f32FromBits(0x7f800000u | (m << 13))
          : std::numeric_limits<float>::infinity();
  else
    r = f32FromBits(((e + 112) << 23) | (m << 13));
  return (h & 0x8000) ? -r : r;
}

/// The f16 bit pattern nearest `f` (ties to even, infinity past 65504).
uint16_t f32ToF16(float f) {
  uint32_t b = bitsOfF32(f);
  uint16_t sg = (uint16_t)((b >> 16) & 0x8000);
  if (std::isnan(f)) {
    uint16_t m = (uint16_t)((b >> 13) & 1023);
    return sg | 0x7c00 | (m ? m : 0x200);
  }
  float a = std::fabs(f);
  if (a < 6.103515625e-05f) { // subnormal: multiples of 2^-24
    double t = (double)a * 16777216.0;
    double lo = std::floor(t), fr = t - lo;
    uint32_t q = (uint32_t)lo;
    if (fr > 0.5 || (fr == 0.5 && (q & 1)))
      ++q;
    return sg | (uint16_t)q; // q == 1024 is the smallest normal's code
  }
  uint32_t ab = b & 0x7fffffff;
  uint32_t r = (ab + 0xfff + ((ab >> 13) & 1)) & 0xffffe000;
  if (f32FromBits(r) > 65504.0f)
    return sg | 0x7c00;
  return sg | (uint16_t)((((r >> 23) - 112) << 10) | ((r >> 13) & 1023));
}

/// The f32 value of an f4E2M1FN code (low 4 bits).
float f4e2m1fnToF32(uint8_t v) {
  static const float kVals[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f,
                                 6.0f};
  float r = kVals[v & 7];
  return (v & 8) ? -r : r;
}

/// The f4E2M1FN code of a value the type represents exactly (the device
/// keeps them so); anything else rounds to the nearest code, ties to the
/// even one, saturating at 6 (NaN becomes -0, as XLA converts it).
uint8_t f32ToF4e2m1fn(float f) {
  uint8_t sg = std::signbit(f) ? 8 : 0;
  if (std::isnan(f))
    return 8;
  float a = std::fabs(f);
  uint8_t best = 0;
  for (uint8_t c = 1; c < 8; ++c) {
    float d = std::fabs(f4e2m1fnToF32(c) - a),
          bd = std::fabs(f4e2m1fnToF32(best) - a);
    if (d < bd || (d == bd && (c & 1) == 0))
      best = c;
  }
  return sg | best;
}

/// Narrow host bytes (bf16, f16, f8E4M3FN, f8E5M2, f4E2M1FN, i8, ui8, i16,
/// ui16) as the device's 32-bit words: floats widened to the f32 of the same
/// value, integers sign- / zero-extended.
std::vector<uint32_t> narrowToWords(const std::string &dt,
                                    const std::vector<uint8_t> &bytes) {
  std::vector<uint32_t> w;
  if (hostElementBytes(dt) == 2) {
    w.resize(bytes.size() / 2);
    for (size_t k = 0; k < w.size(); ++k) {
      uint16_t h;
      std::memcpy(&h, bytes.data() + 2 * k, 2);
      if (dt == "bf16")
        w[k] = (uint32_t)h << 16;
      else if (dt == "f16")
        w[k] = bitsOfF32(f16ToF32(h));
      else if (dt == "i16")
        w[k] = (uint32_t)(int32_t)(int16_t)h;
      else
        w[k] = h;
    }
    return w;
  }
  w.resize(bytes.size());
  for (size_t k = 0; k < bytes.size(); ++k) {
    if (dt == "f8e4m3fn")
      w[k] = bitsOfF32(f8e4m3fnToF32(bytes[k]));
    else if (dt == "f8e5m2")
      w[k] = bitsOfF32(f16ToF32((uint16_t)(bytes[k] << 8)));
    else if (dt == "f4e2m1fn")
      w[k] = bitsOfF32(f4e2m1fnToF32(bytes[k]));
    else if (dt == "i8")
      w[k] = (uint32_t)(int32_t)(int8_t)bytes[k];
    else
      w[k] = bytes[k];
  }
  return w;
}

/// The device's 32-bit words back as narrow host bytes (narrowToWords'
/// types).
/// The device keeps these values representable, so the float narrowing is
/// exact (it still rounds to nearest even, and keeps NaN a NaN).
std::vector<uint8_t> wordsToNarrow(const std::string &dt,
                                   const std::vector<uint8_t> &words) {
  size_t n = words.size() / 4;
  std::vector<uint8_t> out(n * hostElementBytes(dt));
  for (size_t k = 0; k < n; ++k) {
    uint32_t w;
    std::memcpy(&w, words.data() + 4 * k, 4);
    if (dt == "bf16") {
      uint16_t h;
      // A NaN keeps its payload; one with none in the top bits is quiet.
      if ((w & 0x7fffffff) > 0x7f800000)
        h = (uint16_t)((w & 0x007f0000) ? (w >> 16) : ((w >> 16) | 0x40));
      else
        h = (uint16_t)((w + 0x7fff + ((w >> 16) & 1)) >> 16);
      std::memcpy(out.data() + 2 * k, &h, 2);
    } else if (dt == "f16" || dt == "i16" || dt == "u16") {
      uint16_t h = dt == "f16" ? f32ToF16(f32FromBits(w)) : (uint16_t)w;
      std::memcpy(out.data() + 2 * k, &h, 2);
    } else if (dt == "f8e4m3fn") {
      out[k] = f32ToF8e4m3fn(f32FromBits(w));
    } else if (dt == "f8e5m2") {
      // The value is exact in f8E5M2, so it is exact in f16: the high byte.
      uint16_t h = f32ToF16(f32FromBits(w));
      if ((h & 0x7fff) > 0x7c00 && (h & 0x0300) == 0)
        h |= 0x0200; // a NaN whose payload f8E5M2 would drop stays NaN
      out[k] = (uint8_t)(h >> 8);
    } else if (dt == "f4e2m1fn") {
      out[k] = f32ToF4e2m1fn(f32FromBits(w));
    } else {
      out[k] = (uint8_t)(w & 0xff);
    }
  }
  return out;
}

} // namespace

std::string compile(const std::string &mlirSource,
                    const std::string &buildRoot, Artifact &out) {
  // Step 1: write MLIR text to a temp file in the build root.
  std::string workDir = uniqueSubdir(buildRoot, "compile");
  std::string mlirPath = workDir + "/program.mlir";
  {
    std::ofstream f(mlirPath);
    if (!f) return "could not write " + mlirPath;
    f << mlirSource;
  }
  std::string cslDir = workDir + "/csl";
  std::string log;
  const double tCompile = nowSeconds();
  double translateS = 0, cslcS = 0;

  // Step 2: cerebrasstablehlo-translate -> CSL files.
  std::string translateBin =
      getEnvOr("CEREBRASSTABLEHLO_TRANSLATE",
               buildRoot + "/bin/cerebrasstablehlo-translate");
  // Default fabric_dims chosen so a ~12-rect transformer block fits with
  // its routes; override per-test via CEREBRASSTABLEHLO_FABRIC_DIMS for
  // bigger graphs. The host I/O reserves the first four columns, so the
  // effective usable width is W-4.
  std::string fabricDims =
      getEnvOr("CEREBRASSTABLEHLO_FABRIC_DIMS", "32,12");
  // cslc runs next, so a region whose PE memory the importer cannot
  // bound tightly enough is left to cslc's link to accept or refuse
  // (DESIGN.md §3.4 "Memory"; CEREBRASSTABLEHLO_PE_MEMORY_CHECK=estimate
  // makes the importer refuse it instead).
  std::string peCheck = "CEREBRASSTABLEHLO_PE_MEMORY_CHECK=" +
                        getEnvOr("CEREBRASSTABLEHLO_PE_MEMORY_CHECK", "link");
  // An SPMD group left to the link that cslc refuses: the importer has
  // further candidates (CEREBRASSTABLEHLO_SPMD_LINK_TRY), tried in turn.
  const bool userTry = std::getenv("CEREBRASSTABLEHLO_SPMD_LINK_TRY");
  std::string manifestPath = cslDir + "/manifest.json";
  for (int attempt = 0;; ++attempt) {
  log.clear();
  runSubprocess({"rm", "-rf", cslDir}, log);
  log.clear();
  double tStep = nowSeconds();
  int rc = runSubprocess({"env", peCheck,
                          "CEREBRASSTABLEHLO_SPMD_LINK_TRY=" +
                              (userTry ? std::string(std::getenv(
                                             "CEREBRASSTABLEHLO_SPMD_LINK_TRY"))
                                       : std::to_string(attempt)),
                          translateBin, mlirPath, "-o", cslDir,
                          "--fabric-dims", fabricDims},
                         log);
  translateS += nowSeconds() - tStep;
  if (rc != 0)
    return "simulator: cerebrasstablehlo-translate failed (exit " +
           std::to_string(rc) + "):\n" + log;
  // The importer's notes on regions left to the link.
  std::string memNotes;
  for (size_t p = log.find("note: --stablehlo-to-fabric:");
       p != std::string::npos;
       p = log.find("note: --stablehlo-to-fabric:", p + 1))
    memNotes += log.substr(p, log.find('\n', p) - p) + "\n";

  // Step 3: read manifest.json to extract fabric_dims / fabric_offsets to
  // pass into cslc, and to extract input/output specs for execute.
  std::ifstream mIn(manifestPath);
  if (!mIn) return "simulator: missing " + manifestPath;
  std::stringstream mSs;
  mSs << mIn.rdbuf();
  std::string manifest = mSs.str();

  // fabric_dims / fabric_offsets come out as "[W, H]" — parse to "W,H".
  auto readPair = [&](const char *key, std::string &commaForm) -> std::string {
    std::string needle = std::string("\"") + key + "\"";
    size_t s = manifest.find(needle);
    if (s == std::string::npos)
      return std::string("manifest missing ") + key;
    s = manifest.find('[', s);
    size_t e = manifest.find(']', s);
    std::string body = manifest.substr(s + 1, e - s - 1);
    // Strip whitespace.
    std::string clean;
    for (char c : body) if (c != ' ' && c != '\t') clean.push_back(c);
    commaForm = clean;
    return "";
  };
  std::string fabDims, fabOffs;
  if (auto e = readPair("fabric_dims", fabDims); !e.empty()) return e;
  if (auto e = readPair("fabric_offsets", fabOffs); !e.empty()) return e;

  // Step 4: cslc inside the Lima VM via the driver script. The driver
  // re-execs through `limactl shell` on its own when invoked from
  // macOS, so the host-side call is the same regardless of where it
  // runs.
  std::string vm = getEnvOr("CEREBRASSTABLEHLO_VM", "cs_sdk");
  std::string repoParent =
      getEnvOr("CEREBRASSTABLEHLO_REPO_PARENT", "/Users/pedro/programming");
  std::string cslcDriver = repoParent + "/CerebrasHLO/runtime/cerebrashlo/"
                                        "cslc_driver.py";

  // The driver expects a relative source-dir, so cd into repoParent and
  // pass a path relative to it. The cslDir already lives under the
  // CerebrasStableHLO repo, which is a sibling of CerebrasHLO under the
  // common parent, so a strip-prefix gets us the right relative path.
  std::string relCslDir;
  {
    std::string prefix = repoParent + "/";
    if (cslDir.compare(0, prefix.size(), prefix) == 0)
      relCslDir = cslDir.substr(prefix.size());
    else
      relCslDir = cslDir;  // best-effort
  }

  // The driver kills and reruns a cslc that hangs (no CPU for a while);
  // pass its knobs through when they are set on the host.
  std::string driverEnv;
  for (const char *k : {"CSLC_DRIVER_IDLE_TIMEOUT", "CSLC_DRIVER_TIMEOUT",
                        "CSLC_DRIVER_RETRIES", "CSLC_DRIVER_RETRY_LOG"}) {
    const char *v = std::getenv(k);
    if (v && *v && std::strchr(v, '\'') == nullptr)
      driverEnv += std::string(k) + "='" + v + "' ";
  }

  log.clear();
  tStep = nowSeconds();
  rc = runSubprocess(
      {"limactl", "shell", vm, "--", "bash", "-lc",
       std::string("cd '") + repoParent + "' && " + driverEnv + "python3 '" +
           cslcDriver +
           "' --source-dir '" + relCslDir + "' --top layout.csl " +
           "--out out --arch wse3 --fabric-dims '" + fabDims +
           "' --fabric-offsets '" + fabOffs + "' --channels 1"},
      log);
  cslcS += nowSeconds() - tStep;
  if (rc != 0) {
    // A PE that does not fit is a typed error, not a link failure to dig
    // out of the log.
    size_t oom = log.find("ran out of PE memory");
    if (oom != std::string::npos && !userTry && attempt < 3 &&
        memNotes.find("cslc's link decides (candidate") != std::string::npos)
      continue;
    if (oom != std::string::npos)
      return "simulator: the program does not fit in PE memory (cslc: " +
             log.substr(oom, log.find('\n', oom) - oom) + ")\n" + memNotes;
    return "simulator: cslc_driver failed (exit " + std::to_string(rc) +
           "):\n" + log;
  }
  if (timingEnabled()) {
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "{\"ev\":\"compile\",\"t\":%.3f,\"dir\":\"%s\","
                  "\"fabric\":\"%s\",\"attempts\":%d,\"translate_s\":%.3f,"
                  "\"cslc_s\":%.3f,\"total_s\":%.3f}",
                  tCompile, workDir.c_str(), fabDims.c_str(), attempt + 1,
                  translateS, cslcS, nowSeconds() - tCompile);
    timingAppend(buf);
  }
  break;
  }

  out.artifactDir = cslDir + "/out";
  out.manifestPath = manifestPath;
  out.cslDir = cslDir;
  if (auto e = parseManifest(manifestPath, out); !e.empty()) return e;

  // Tier 2: parse jax_meta.json (captured-constant metadata). Optional —
  // older artifacts won't have it. Default: numJaxInputs = total input
  // count, no captured constants.
  std::string metaPath = cslDir + "/jax_meta.json";
  std::ifstream metaIn(metaPath);
  out.numJaxInputs = (int)out.inputs.size();  // default: all from JAX
  if (metaIn) {
    std::stringstream metaSs;
    metaSs << metaIn.rdbuf();
    std::string metaJson = metaSs.str();
    // Pull `num_jax_inputs` (integer literal).
    size_t p = metaJson.find("\"num_jax_inputs\"");
    if (p != std::string::npos) {
      p = metaJson.find(':', p);
      while (p < metaJson.size() && !std::isdigit((unsigned char)metaJson[++p]))
        ;
      int n = 0;
      while (p < metaJson.size() && std::isdigit((unsigned char)metaJson[p]))
        n = n * 10 + (metaJson[p++] - '0');
      out.numJaxInputs = n;
    }
    // Parse the captured_constants array's `idx` fields.
    p = metaJson.find("\"captured_constants\"");
    if (p != std::string::npos) {
      // Find the matching outer `]` via bracket counting (shapes have
      // nested `[...]` brackets).
      size_t arrStart = metaJson.find('[', p);
      size_t arrEnd = arrStart;
      if (arrStart != std::string::npos) {
        int depth = 0;
        for (size_t k = arrStart; k < metaJson.size(); ++k) {
          if (metaJson[k] == '[') ++depth;
          else if (metaJson[k] == ']') {
            if (--depth == 0) { arrEnd = k; break; }
          }
        }
      }
      size_t i = arrStart;
      while ((i = metaJson.find("\"idx\"", i)) != std::string::npos &&
             i < arrEnd) {
        i = metaJson.find(':', i);
        while (i < metaJson.size() && !std::isdigit((unsigned char)metaJson[++i]))
          ;
        int n = 0;
        while (i < metaJson.size() && std::isdigit((unsigned char)metaJson[i]))
          n = n * 10 + (metaJson[i++] - '0');
        out.capturedConstIdxs.push_back(n);
      }
    }
    std::string ioErr;
    if (metaJson.find("\"jax_inputs\"") != std::string::npos &&
        !parseBufferList(metaJson, "jax_inputs", out.jaxInputs, ioErr))
      return "jax_meta.json: " + ioErr;
    if (metaJson.find("\"jax_outputs\"") != std::string::npos &&
        !parseBufferList(metaJson, "jax_outputs", out.jaxOutputs, ioErr))
      return "jax_meta.json: " + ioErr;
    if (!out.jaxOutputs.empty() &&
        out.jaxOutputs.size() != out.outputs.size())
      return "jax_meta.json lists " + std::to_string(out.jaxOutputs.size()) +
             " results but the manifest has " +
             std::to_string(out.outputs.size());
  }
  return "";
}

std::string execute(const Artifact &art,
                    const std::vector<std::vector<uint8_t>> &inputs,
                    std::vector<std::vector<uint8_t>> &outputs) {
  // The graph composer emits one manifest entry per (rect, host input);
  // when a single JAX block-arg feeds multiple rects, the same `inN`
  // name appears more than once. Plus Tier-2 captured constants are
  // pre-baked into `<cslDir>/constants/in<idx>.bin` files — JAX only
  // provides `numJaxInputs` buffers. We dedup the manifest, validate
  // PJRT arg count matches numJaxInputs, then write JAX inputs under
  // `in<i>.bin` for i in [0, numJaxInputs) and copy each captured
  // constant from the artifact's constants/ dir.
  std::set<std::string> uniqueNamesSeen;
  for (const auto &b : art.inputs) uniqueNamesSeen.insert(b.name);
  int numJax = art.numJaxInputs >= 0 ? art.numJaxInputs
                                     : (int)uniqueNamesSeen.size();
  if ((int)inputs.size() != numJax)
    return "simulator execute: argument count " +
           std::to_string(inputs.size()) +
           " mismatches expected JAX input count " +
           std::to_string(numJax);
  const double tExec = nowSeconds();
  // Build directory: sibling of artifactDir.
  fs::path artPath(art.artifactDir);
  std::string workDir =
      uniqueSubdir(artPath.parent_path().parent_path().string(), "exec");
  std::string inputDir = workDir + "/inputs";
  std::string outputDir = workDir + "/outputs";
  fs::create_directories(inputDir);
  fs::create_directories(outputDir);
  // Write each JAX-supplied input under its arg-index name. Booleans
  // (one byte per element on the host) travel as one 32-bit 0/1 word.
  for (size_t i = 0; i < inputs.size(); ++i) {
    std::string name = "in" + std::to_string(i);
    if (i < art.jaxInputs.size()) {
      const std::string &dt = art.jaxInputs[i].hostDtype;
      size_t elems = 1;
      for (int64_t d : art.jaxInputs[i].shape) elems *= (size_t)d;
      size_t want = elems * hostElementBytes(dt);
      if (inputs[i].size() != want)
        return "simulator execute: argument " + std::to_string(i) + " has " +
               std::to_string(inputs[i].size()) + " bytes; its " + dt +
               " shape needs " + std::to_string(want);
    }
    std::ofstream f(inputDir + "/" + name + ".bin", std::ios::binary);
    if (!f) return "simulator: could not write input " + name;
    // f64 (the device computes it in f32): narrowed to the nearest f32.
    if (i < art.jaxInputs.size() && art.jaxInputs[i].hostDtype == "f64") {
      size_t n = inputs[i].size() / 8;
      std::vector<float> words(n);
      for (size_t k = 0; k < n; ++k) {
        double d;
        std::memcpy(&d, inputs[i].data() + 8 * k, 8);
        words[k] = (float)d;
      }
      f.write(reinterpret_cast<const char *>(words.data()),
              (std::streamsize)(n * 4));
      continue;
    }
    if (i < art.jaxInputs.size() && art.jaxInputs[i].hostDtype == "pred") {
      std::vector<int32_t> words(inputs[i].size());
      for (size_t k = 0; k < inputs[i].size(); ++k)
        words[k] = inputs[i][k] ? 1 : 0;
      f.write(reinterpret_cast<const char *>(words.data()),
              (std::streamsize)(words.size() * 4));
      continue;
    }
    // Narrow types travel as the device's 32-bit words: bf16 / f8E4M3FN
    // widened to the f32 of the same value, i8 / ui8 sign- / zero-extended.
    if (i < art.jaxInputs.size() &&
        isNarrowHostDtype(art.jaxInputs[i].hostDtype)) {
      std::vector<uint32_t> words =
          narrowToWords(art.jaxInputs[i].hostDtype, inputs[i]);
      f.write(reinterpret_cast<const char *>(words.data()),
              (std::streamsize)(words.size() * 4));
      continue;
    }
    f.write(reinterpret_cast<const char *>(inputs[i].data()),
            (std::streamsize)inputs[i].size());
  }
  // Copy each captured-constant `.bin` (already on disk in the artifact
  // dir) into the exec inputs dir under the same name.
  for (int idx : art.capturedConstIdxs) {
    std::string src = art.cslDir + "/constants/in" + std::to_string(idx) +
                      ".bin";
    std::string dst = inputDir + "/in" + std::to_string(idx) + ".bin";
    std::error_code ec;
    fs::copy_file(src, dst, fs::copy_options::overwrite_existing, ec);
    if (ec)
      return "simulator: could not stage captured constant " + src + ": " +
             ec.message();
  }

  std::string vm = getEnvOr("CEREBRASSTABLEHLO_VM", "cs_sdk");
  std::string repoParent =
      getEnvOr("CEREBRASSTABLEHLO_REPO_PARENT", "/Users/pedro/programming");

  std::string runner =
      getEnvOr("CEREBRASSTABLEHLO_SIMULATOR_RUN",
               repoParent + "/CerebrasStableHLO/python/jax_plugins/"
                            "cerebrasstablehlo/simulator_run.py");

  // With timing on, the runner writes its own phase times next to the
  // outputs; they are merged into this execute's timing line below.
  const bool timing = timingEnabled();
  const std::string timingJson = workDir + "/timing.json";
  const std::string timingArg =
      timing ? "' --timing-out '" + timingJson : std::string();
  const double tStaged = nowSeconds();
  std::string log;
  int rc = runSubprocess(
      {"limactl", "shell", vm, "--", "bash", "-lc",
       // The simulator writes sim.log / simfab_traces / wio_flows_tmpdir.*
       // into its working directory (the shared repo parent), so two
       // concurrent runs trample each other (seen as SIGBUS). Serialize
       // simulator runs machine-wide with a lock inside the VM.
       std::string("cd '") + repoParent +
           "' && flock /tmp/cerebrasstablehlo-simulator.lock cs_python '" +
           runner +
           "' --artifact '" + art.artifactDir + "' --manifest '" +
           art.manifestPath + "' --input-dir '" + inputDir +
           "' --output-dir '" + outputDir + timingArg + "'"},
      log);
  const double tRan = nowSeconds();
  if (rc != 0)
    return "simulator: run failed (exit " + std::to_string(rc) + "):\n" + log;

  // Read each output back. Shape comes from manifest.
  outputs.resize(art.outputs.size());
  for (size_t i = 0; i < art.outputs.size(); ++i) {
    int64_t n = 1;
    for (int64_t d : art.outputs[i].shape) n *= d;
    size_t bytes = (size_t)n * 4;  // f32 only for now
    std::ifstream f(outputDir + "/" + art.outputs[i].name + ".bin",
                    std::ios::binary);
    if (!f) return "simulator: missing output " + art.outputs[i].name;
    outputs[i].resize(bytes);
    f.read(reinterpret_cast<char *>(outputs[i].data()), bytes);
    if ((size_t)f.gcount() != bytes)
      return "simulator: output " + art.outputs[i].name +
             " short read (" + std::to_string(f.gcount()) + "/" +
             std::to_string(bytes) + ")";
    if (i < art.jaxOutputs.size() && art.jaxOutputs[i].hostDtype == "f64") {
      std::vector<uint8_t> wide((size_t)n * 8);
      for (int64_t k = 0; k < n; ++k) {
        float w;
        std::memcpy(&w, outputs[i].data() + 4 * k, 4);
        double d = w;
        std::memcpy(wide.data() + 8 * k, &d, 8);
      }
      outputs[i] = std::move(wide);
    }
    if (i < art.jaxOutputs.size() &&
        isNarrowHostDtype(art.jaxOutputs[i].hostDtype)) {
      outputs[i] = wordsToNarrow(art.jaxOutputs[i].hostDtype, outputs[i]);
      continue;
    }
    if (i < art.jaxOutputs.size() && art.jaxOutputs[i].hostDtype == "pred") {
      std::vector<uint8_t> packed((size_t)n);
      for (int64_t k = 0; k < n; ++k) {
        int32_t w;
        std::memcpy(&w, outputs[i].data() + 4 * k, 4);
        packed[k] = w != 0;
      }
      outputs[i] = std::move(packed);
    }
  }
  if (timing) {
    std::string py = "null";
    if (std::ifstream tf{timingJson}) {
      std::stringstream ts;
      ts << tf.rdbuf();
      py = trim(ts.str());
      if (py.empty()) py = "null";
    }
    char buf[640];
    std::snprintf(buf, sizeof buf,
                  "{\"ev\":\"execute\",\"t\":%.3f,\"dir\":\"%s\","
                  "\"stage_s\":%.3f,\"vm_t0\":%.3f,\"vm_t1\":%.3f,"
                  "\"vm_s\":%.3f,\"read_s\":%.3f,\"total_s\":%.3f,\"py\":",
                  tExec, art.cslDir.c_str(), tStaged - tExec, tStaged, tRan,
                  tRan - tStaged, nowSeconds() - tRan, nowSeconds() - tExec);
    timingAppend(buf + py + "}");
  }
  return "";
}

} // namespace simulator
} // namespace cerebrasstablehlo
