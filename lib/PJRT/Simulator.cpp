//===- Simulator.cpp - PJRT plugin's simulator-backend hooks --------------===//
#include "Simulator.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <dlfcn.h>
#include <fcntl.h>
#include <netdb.h>
#include <poll.h>
#include <sys/socket.h>
#include <mutex>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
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

std::string repoRootFromBinary() {
  Dl_info info;
  if (!dladdr(reinterpret_cast<void *>(&repoRootFromBinary), &info) ||
      !info.dli_fname)
    return "";
  std::string path = info.dli_fname;
  // Walk up from the binary (build/lib/PJRT/*.dylib or
  // build/tools/cerebrasstablehlo-sim-compile/*) until the source-tree
  // marker appears; bounded so a strange layout cannot loop.
  for (int up = 0; up < 8; ++up) {
    size_t slash = path.rfind('/');
    if (slash == std::string::npos) return "";
    path.resize(slash);
    std::error_code ec;
    if (fs::exists(path + "/lib/PJRT/Simulator.h", ec)) return path;
  }
  return "";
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

/// Quote one value for POSIX shell interpolation: wrap in single quotes and
/// escape embedded single quotes ('\'' idiom). Every value interpolated into
/// the `bash -lc` command strings below goes through this — paths, env vars
/// and manifest fields are all untrusted input at this boundary.
std::string shellQuote(const std::string &s) {
  std::string out = "'";
  for (char c : s) {
    if (c == '\'')
      out += "'\\''";
    else
      out += c;
  }
  out += "'";
  return out;
}

/// The repo parent for VM-side paths (the directory holding both this
/// repo and the CerebrasHLO sibling): CEREBRASSTABLEHLO_REPO_PARENT when
/// set, else the parent of the binary-derived repo root. "" when neither
/// resolves — callers turn that into a typed error naming the env var
/// instead of falling back to a hardcoded path.
std::string repoParentDefault() {
  const char *e = std::getenv("CEREBRASSTABLEHLO_REPO_PARENT");
  if (e && *e) return e;
  std::string root = repoRootFromBinary();
  if (root.empty()) return "";
  size_t slash = root.rfind('/');
  return slash == std::string::npos ? "" : root.substr(0, slash);
}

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
  // Parent: poll the pipe and the child until exit or the deadline. The
  // read end is nonblocking so a child that stops writing but stays alive
  // cannot block us past the deadline. The deadline comes from
  // CEREBRASSTABLEHLO_SUBPROCESS_TIMEOUT (seconds; default 0 = no deadline,
  // preserving the historical behavior — compile workloads legitimately
  // run for hours, so enable this knowingly).
  ::close(outFd[1]);
  double timeoutSeconds = 0;
  if (const char *e = std::getenv("CEREBRASSTABLEHLO_SUBPROCESS_TIMEOUT"))
    timeoutSeconds = std::atof(e);
  const double deadline =
      timeoutSeconds > 0 ? nowSeconds() + timeoutSeconds : 0;
  int flags = ::fcntl(outFd[0], F_GETFL, 0);
  if (flags >= 0) ::fcntl(outFd[0], F_SETFL, flags | O_NONBLOCK);
  char buf[4096];
  int status = 0;
  bool exited = false;
  bool timedOut = false;
  // Cap the log so a noisy child cannot grow it without bound.
  const size_t kMaxLogBytes = 16 * 1024 * 1024;
  while (true) {
    // Check the deadline on EVERY iteration, even when data arrives
    // continuously — a noisy child must not be able to postpone the
    // timeout forever.
    if (deadline > 0 && nowSeconds() >= deadline) {
      timedOut = true;
      break;
    }
    ssize_t n = ::read(outFd[0], buf, sizeof(buf));
    if (n > 0) {
      if (log.size() < kMaxLogBytes) {
        size_t room = kMaxLogBytes - log.size();
        log.append(buf, std::min((size_t)n, room));
      }
      // Fall through to waitpid + sleep so the child is reaped promptly
      // and the deadline is re-checked, instead of `continue` which
      // skipped both.
    }
    pid_t r;
    do {
      r = ::waitpid(pid, &status, WNOHANG);
    } while (r < 0 && errno == EINTR);
    if (r == pid) { exited = true; break; }
    if (r < 0) {
      log += "waitpid() failed\n";
      ::kill(pid, SIGKILL);
      ::waitpid(pid, &status, 0);
      ::close(outFd[0]);
      return -1;
    }
    ::usleep(10000);  // poll at 100 Hz
  }
  // Drain anything left in the pipe.
  ssize_t n;
  while ((n = ::read(outFd[0], buf, sizeof(buf))) > 0)
    log.append(buf, (size_t)n);
  ::close(outFd[0]);
  if (timedOut) {
    // Kill the direct child only (not its process group: the child shares
    // the plugin's group so terminal Ctrl-C still reaches it during normal
    // runs). A VM-side command usually dies with the dropped ssh channel.
    ::kill(pid, SIGKILL);
    ::waitpid(pid, &status, 0);
    log += "subprocess timed out after " + std::to_string((int)timeoutSeconds) +
           "s (CEREBRASSTABLEHLO_SUBPROCESS_TIMEOUT)\n";
    return -1;
  }
  if (!exited) {
    // Unreachable given the loop above, but never report an unwaited child
    // as success.
    if (::waitpid(pid, &status, 0) < 0) {
      log += "waitpid() failed\n";
      return -1;
    }
  }
  // `status` is only meaningful after a successful waitpid above; WIFEXITED
  // on a zeroed status would read as a clean exit(0) — a false success.
  if (WIFEXITED(status)) return WEXITSTATUS(status);
  if (WIFSIGNALED(status))
    log += "subprocess killed by signal " + std::to_string(WTERMSIG(status)) +
           "\n";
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

/// SHA-256 (FIPS 180-4), for the content keys of the cslc cache and the
/// execute memo.
class Sha256 {
public:
  Sha256() {
    static const uint32_t init[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372,
                                     0xa54ff53a, 0x510e527f, 0x9b05688c,
                                     0x1f83d9ab, 0x5be0cd19};
    std::memcpy(h_, init, sizeof h_);
  }
  Sha256 &update(const void *data, size_t n) {
    const uint8_t *p = static_cast<const uint8_t *>(data);
    total_ += n;
    while (n > 0) {
      size_t take = std::min(n, (size_t)64 - fill_);
      std::memcpy(buf_ + fill_, p, take);
      fill_ += take;
      p += take;
      n -= take;
      if (fill_ == 64) {
        block(buf_);
        fill_ = 0;
      }
    }
    return *this;
  }
  Sha256 &update(const std::string &s) { return update(s.data(), s.size()); }
  /// A length-prefixed field, so concatenations cannot collide.
  Sha256 &field(const std::string &s) {
    uint64_t n = s.size();
    update(&n, 8);
    return update(s);
  }
  std::string hex() {
    uint64_t bits = total_ * 8;
    uint8_t pad = 0x80;
    update(&pad, 1);
    uint8_t zero = 0;
    while (fill_ != 56) update(&zero, 1);
    uint8_t len[8];
    for (int i = 0; i < 8; ++i) len[i] = (uint8_t)(bits >> (56 - 8 * i));
    update(len, 8);
    static const char *hx = "0123456789abcdef";
    std::string out;
    for (uint32_t w : h_)
      for (int i = 28; i >= 0; i -= 4) out.push_back(hx[(w >> i) & 15]);
    return out;
  }

private:
  static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
  void block(const uint8_t *b) {
    static const uint32_t k[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
        0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
        0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
        0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
        0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
        0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
        0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
        0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    uint32_t w[64];
    for (int i = 0; i < 16; ++i)
      w[i] = (uint32_t)b[4 * i] << 24 | (uint32_t)b[4 * i + 1] << 16 |
             (uint32_t)b[4 * i + 2] << 8 | b[4 * i + 3];
    for (int i = 16; i < 64; ++i) {
      uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h_[0], bb = h_[1], c = h_[2], d = h_[3], e = h_[4], f = h_[5],
             g = h_[6], h = h_[7];
    for (int i = 0; i < 64; ++i) {
      uint32_t t1 = h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) +
                    ((e & f) ^ (~e & g)) + k[i] + w[i];
      uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) +
                    ((a & bb) ^ (a & c) ^ (bb & c));
      h = g; g = f; f = e; e = d + t1; d = c; c = bb; bb = a; a = t1 + t2;
    }
    h_[0] += a; h_[1] += bb; h_[2] += c; h_[3] += d;
    h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
  }
  uint32_t h_[8];
  uint8_t buf_[64];
  size_t fill_ = 0;
  uint64_t total_ = 0;
};

std::string readFileBytes(const std::string &path, bool &ok) {
  std::ifstream f(path, std::ios::binary);
  ok = (bool)f;
  if (!ok) return "";
  std::stringstream ss;
  ss << f.rdbuf();
  // The open succeeding says nothing about the read: a mid-read failure
  // (truncated file, I/O error) must not hash or serve partial bytes as if
  // they were complete.
  if (f.bad()) {
    ok = false;
    return "";
  }
  return ss.str();
}

/// Where compiled artifacts are kept, keyed by content (KNOWN_ISSUES §5):
/// CEREBRASSTABLEHLO_CSLC_CACHE, default <buildRoot>/cslc_cache; "off"
/// disables it. It must sit under the repo parent (the VM's bind mount).
std::string cslcCacheRoot(const std::string &buildRoot) {
  const char *e = std::getenv("CEREBRASSTABLEHLO_CSLC_CACHE");
  if (e && (std::string(e) == "off" || std::string(e) == "0")) return "";
  if (e && *e) return e;
  return buildRoot + "/cslc_cache";
}

/// The SDK the artifacts were built with: the name, size and mtime of each
/// container image in CEREBRASSTABLEHLO_SDK_DIR (default
/// <repoParent>/cerebras/sdk). An SDK upgrade changes every key.
/// Failures are NOT memoized: an SDK directory that is briefly unreadable
/// must not pin a wrong identity for the process lifetime, and stat errors
/// are surfaced in the identity string rather than silently hashing as 0.
/// The memo key includes the directory's own mtime: swapping SDK .sif
/// files updates the directory mtime, so a long-lived process (e.g. the
/// simulator server) sees the new identity instead of a stale memoized one.
std::string sdkIdentity(const std::string &repoParent) {
  static std::mutex mu;
  static std::map<std::string, std::pair<long long, std::string>> memo;
  const char *e = std::getenv("CEREBRASSTABLEHLO_SDK_DIR");
  std::string dir = e && *e ? std::string(e) : repoParent + "/cerebras/sdk";
  // Cheap freshness check: the directory's own mtime changes when .sif
  // files are added, removed or renamed (an SDK swap).
  std::error_code dec;
  long long dirMtime =
      (long long)fs::last_write_time(dir, dec).time_since_epoch().count();
  if (dec) dirMtime = -1;  // unreadable — fall through to full scan
  {
    std::lock_guard<std::mutex> lock(mu);
    auto it = memo.find(dir);
    if (it != memo.end() && it->second.first == dirMtime)
      return it->second.second;
  }
  std::vector<std::string> parts;
  std::error_code ec;
  for (fs::directory_iterator d(dir, ec), end; !ec && d != end;
       d.increment(ec)) {
    if (d->path().extension() != ".sif") continue;
    std::error_code ec2;
    auto sz = fs::file_size(d->path(), ec2);
    if (ec2) return "sdk-stat-error:" + d->path().filename().string();
    auto mt = fs::last_write_time(d->path(), ec2).time_since_epoch().count();
    if (ec2) return "sdk-stat-error:" + d->path().filename().string();
    parts.push_back(d->path().filename().string() + ":" + std::to_string(sz) +
                    ":" + std::to_string((long long)mt));
  }
  if (ec) return "sdk-dir-unreadable:" + dir;
  std::sort(parts.begin(), parts.end());
  std::string id;
  for (auto &p : parts) id += p + ";";
  std::lock_guard<std::mutex> lock(mu);
  memo[dir] = {dirMtime, id};
  return id;
}

/// The content key of one cslc compile: every .csl source the translator
/// wrote, the cslc flags and the SDK. Returns "" when any input cannot be
/// read — the caller treats that as "cache off" for this compile rather
/// than hashing missing files into a key that could collide with a
/// complete one (fail-closed).
std::string cslcKey(const std::string &cslDir, const std::string &flags,
                    const std::string &repoParent) {
  std::vector<std::string> names;
  std::error_code ec;
  for (fs::directory_iterator d(cslDir, ec), end; !ec && d != end;
       d.increment(ec))
    if (d->is_regular_file() && d->path().extension() == ".csl")
      names.push_back(d->path().filename().string());
  if (ec) return "";
  std::sort(names.begin(), names.end());
  Sha256 h;
  h.field("cerebrasstablehlo-cslc-cache-v1").field(flags).field(
      sdkIdentity(repoParent));
  for (auto &n : names) {
    bool ok;
    std::string bytes = readFileBytes(cslDir + "/" + n, ok);
    if (!ok) return "";
    h.field(n).field(bytes);
  }
  return h.hex();
}

/// Content key of the files Execute reads besides the cslc artifact:
/// manifest.json, jax_meta.json and constants/*.bin. Deliberately separate
/// from the cslc key: the .csl sources do not carry captured-constant
/// values, so two compiles with identical code but different constants
/// share the cslc artifact, while each Execute must read its own
/// compile's constants (KNOWN_ISSUES §5). "" when an input is unreadable.
std::string sidecarKey(const std::string &cslDir) {
  Sha256 h;
  h.field("cerebrasstablehlo-sidecar-v1");
  bool ok = false;
  std::string manifest = readFileBytes(cslDir + "/manifest.json", ok);
  if (!ok) return "";
  h.field("manifest.json").field(manifest);
  std::string meta = readFileBytes(cslDir + "/jax_meta.json", ok);
  h.field("jax_meta.json").field(ok ? meta : std::string("<absent>"));
  std::string constDir = cslDir + "/constants";
  if (fs::exists(constDir)) {
    std::vector<std::string> names;
    std::error_code ec;
    for (fs::directory_iterator d(constDir, ec), end; !ec && d != end;
         d.increment(ec))
      if (d->is_regular_file())
        names.push_back(d->path().filename().string());
    if (ec) return "";
    std::sort(names.begin(), names.end());
    for (auto &n : names) {
      std::string bytes = readFileBytes(constDir + "/" + n, ok);
      if (!ok) return "";
      h.field(n).field(bytes);
    }
  }
  return h.hex();
}

/// Publish the execute-time sidecars (manifest.json, jax_meta.json,
/// constants/) from the per-run `cslDir` into `sidecarDir`, hard-linking
/// when the filesystem allows and copying otherwise. Atomic like the out/
/// publish: stage in a tmp sibling, then rename; a concurrent publisher
/// of the same key wins the rename and its bytes are identical (the key
/// hashes them). False when anything could not be read or staged.
bool publishSidecars(const std::string &cslDir,
                     const std::string &sidecarDir) {
  std::error_code ec;
  fs::create_directories(fs::path(sidecarDir).parent_path(), ec);
  if (ec) return false;
  static std::atomic<unsigned> tmpCounter{0};
  std::string tmp = sidecarDir + ".tmp_" + std::to_string(::getpid()) + "_" +
                    std::to_string(tmpCounter.fetch_add(1));
  fs::create_directories(tmp, ec);
  if (ec) return false;
  auto stage = [&](const std::string &rel) -> bool {
    std::error_code lec;
    fs::create_hard_link(cslDir + "/" + rel, tmp + "/" + rel, lec);
    if (!lec) return true;
    bool ok = false;
    std::string bytes = readFileBytes(cslDir + "/" + rel, ok);
    if (!ok) return false;
    std::ofstream f(tmp + "/" + rel, std::ios::binary);
    f.write(bytes.data(), (std::streamsize)bytes.size());
    return (bool)f;
  };
  bool okAll = stage("manifest.json");
  if (fs::exists(cslDir + "/jax_meta.json"))
    okAll = stage("jax_meta.json") && okAll;
  std::string constDir = cslDir + "/constants";
  if (fs::exists(constDir)) {
    fs::create_directories(tmp + "/constants", ec);
    if (ec) okAll = false;
    std::vector<std::string> names;
    std::error_code dec;
    for (fs::directory_iterator d(constDir, dec), end; !dec && d != end;
         d.increment(dec))
      if (d->is_regular_file())
        names.push_back(d->path().filename().string());
    if (dec) okAll = false;
    for (auto &n : names)
      okAll = stage("constants/" + n) && okAll;
  }
  if (!okAll) {
    fs::remove_all(tmp, ec);
    return false;
  }
  fs::rename(tmp, sidecarDir, ec);
  if (ec) {
    // Lost the race, or the entry is already there: identical content by
    // key. Trust it only if it looks complete.
    fs::remove_all(tmp, ec);
    return fs::exists(sidecarDir + "/manifest.json");
  }
  return true;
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
/// When validateName is true (manifest.json inputs/outputs), the name must
/// be non-empty and free of path separators — it is concatenated into
/// cache/work-dir paths. When false (jax_meta.json jax_inputs/jax_outputs),
/// entries are positional dtype/shape metadata with no name field; the name
/// is never used for file paths so no validation is needed.
bool parseBufferList(const std::string &json, const std::string &key,
                     std::vector<BufferSpec> &out, std::string &err,
                     bool validateName = true) {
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
    // Validate the buffer name only when the caller requires it (manifest.json
    // inputs/outputs, where names become file paths). jax_meta.json entries
    // are positional and have no name field.
    if (validateName &&
        (b.name.empty() || b.name.find('/') != std::string::npos ||
         b.name.find('\\') != std::string::npos ||
         b.name.find("..") != std::string::npos)) {
      err = "manifest buffer name '" + b.name +
            "' is empty or contains path separators / '..'";
      return false;
    }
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
          if (num.empty()) continue;
          // Safe parsing: std::stoll throws on invalid input, which would
          // escape the C-API boundary as an uncaught exception.
          try {
            size_t pos = 0;
            int64_t v = std::stoll(num, &pos);
            if (pos != num.size()) {
              err = "manifest shape value '" + num + "' is not a valid integer";
              return false;
            }
            if (v < 0) {
              err = "manifest shape value " + std::to_string(v) + " is negative";
              return false;
            }
            b.shape.push_back(v);
          } catch (const std::exception &) {
            err = "manifest shape value '" + num + "' is not a valid integer";
            return false;
          }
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
          if (num.empty()) continue;
          try {
            size_t pos = 0;
            int v = std::stoi(num, &pos);
            if (pos != num.size()) {
              err = "manifest pe value '" + num + "' is not a valid integer";
              return false;
            }
            coords.push_back(v);
          } catch (const std::exception &) {
            err = "manifest pe value '" + num + "' is not a valid integer";
            return false;
          }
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

std::string cacheRoot(const std::string &buildRoot) {
  return cslcCacheRoot(buildRoot);
}

std::string contentHash(const std::vector<std::string> &parts) {
  Sha256 h;
  for (const auto &p : parts) h.field(p);
  return h.hex();
}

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
  // The automatic retry advances ONE link-decided group per attempt
  // (Batch H's per-group pick list) instead of moving every group
  // together: a retry that fixes one group's OOM must not push the
  // others over the edge (candidates are sorted by size, so moving a
  // group to a later candidate makes it bigger). Attempt 0 picks
  // candidate 0 everywhere; attempt k (1..linkGroups) moves only group
  // k-1 to candidate 1; later attempts fall back to the old diagonal
  // (every group at candidate 1). A user-set CEREBRASSTABLEHLO_SPMD_LINK_TRY
  // always wins and disables the automatic retry.
  const bool userTry = std::getenv("CEREBRASSTABLEHLO_SPMD_LINK_TRY");
  int linkGroups = 0;  // link-decided groups, counted from the notes
  auto linkTryValue = [&](int attempt) -> std::string {
    if (userTry)
      return std::string(std::getenv("CEREBRASSTABLEHLO_SPMD_LINK_TRY"));
    if (attempt == 0 || linkGroups <= 1)
      return std::to_string(attempt);
    std::string s;
    for (int g = 0; g < linkGroups; ++g) {
      if (g) s += ",";
      s += (attempt <= linkGroups && g == attempt - 1) ? "1" :
           (attempt <= linkGroups ? "0" : "1");
    }
    return s;
  };
  std::string contentKey, cachedDir;
  bool cacheHit = false;
  const std::string cacheRoot = cslcCacheRoot(buildRoot);
  std::string manifestPath = cslDir + "/manifest.json";
  for (int attempt = 0;; ++attempt) {
  log.clear();
  runSubprocess({"rm", "-rf", cslDir}, log);
  log.clear();
  double tStep = nowSeconds();
  const std::string linkTry = linkTryValue(attempt);
  int rc = runSubprocess({"env", peCheck,
                          "CEREBRASSTABLEHLO_SPMD_LINK_TRY=" + linkTry,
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
  // One note per link-decided group; the count feeds the next attempt's
  // per-group pick list (stable across attempts: the link-decided set
  // depends on the bounds, not on the pick).
  {
    int g = 0;
    for (size_t p = memNotes.find("cslc's link decides (candidate");
         p != std::string::npos;
         p = memNotes.find("cslc's link decides (candidate", p + 1))
      ++g;
    if (g > 0) linkGroups = g;
  }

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
  // The pair strings are interpolated into a shell command below; validate
  // the format (comma-separated integers, optional sign) instead of trusting
  // the manifest bytes.
  auto validPair = [](const std::string &s) {
    if (s.empty()) return false;
    bool needDigit = true;
    for (size_t i = 0; i < s.size(); ++i) {
      char c = s[i];
      if (c == '-' && needDigit && i + 1 < s.size() &&
          std::isdigit((unsigned char)s[i + 1])) {
        needDigit = true;  // sign, digit still required next
        continue;
      }
      if (std::isdigit((unsigned char)c)) {
        needDigit = false;
      } else if (c == ',' && !needDigit) {
        needDigit = true;
      } else {
        return false;
      }
    }
    return !needDigit;
  };
  if (!validPair(fabDims) || !validPair(fabOffs))
    return "simulator: manifest fabric_dims/fabric_offsets are not "
           "comma-separated integers (got '" + fabDims + "' / '" + fabOffs +
           "')";

  // Step 4: cslc inside the Lima VM via the driver script. The driver
  // re-execs through `limactl shell` on its own when invoked from
  // macOS, so the host-side call is the same regardless of where it
  // runs.
  std::string vm = getEnvOr("CEREBRASSTABLEHLO_VM", "cs_sdk");
  std::string repoParent = repoParentDefault();
  if (repoParent.empty())
    return "simulator: cannot determine the repository parent from the "
           "binary path — set CEREBRASSTABLEHLO_REPO_PARENT";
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
  // pass its knobs through when they are set on the host. Values go through
  // shellQuote like every other interpolated value.
  std::string driverEnv;
  for (const char *k : {"CSLC_DRIVER_IDLE_TIMEOUT", "CSLC_DRIVER_TIMEOUT",
                        "CSLC_DRIVER_RETRIES", "CSLC_DRIVER_RETRY_LOG"}) {
    const char *v = std::getenv(k);
    if (v && *v)
      driverEnv += std::string(k) + "=" + shellQuote(v) + " ";
  }

  // The same CSL, fabric and SDK compile to the same artifact: look it up
  // by content first (the f64 twin of an f32 program, a second run).
  const std::string cslcFlags = "--top layout.csl --arch wse3 --fabric-dims " +
                                fabDims + " --fabric-offsets " + fabOffs +
                                " --channels 1";
  tStep = nowSeconds();
  if (!cacheRoot.empty()) {
    contentKey = cslcKey(cslDir, cslcFlags, repoParent);
    // "" means an input could not be read: cache off for this compile
    // (cachedDir stays empty so nothing looks up or publishes under a
    // keyless directory).
    if (!contentKey.empty()) cachedDir = cacheRoot + "/" + contentKey;
    if (!cachedDir.empty() && fs::exists(cachedDir + "/out.json")) {
      cacheHit = true;
      cslcS += nowSeconds() - tStep;
      if (timingEnabled()) {
        char buf[640];
        std::snprintf(buf, sizeof buf,
                      "{\"ev\":\"compile\",\"t\":%.3f,\"dir\":\"%s\","
                      "\"fabric\":\"%s\",\"attempts\":%d,"
                      "\"translate_s\":%.3f,\"cslc_s\":%.3f,"
                      "\"cslc_cache\":\"hit\",\"total_s\":%.3f}",
                      tCompile, workDir.c_str(), fabDims.c_str(), attempt + 1,
                      translateS, cslcS, nowSeconds() - tCompile);
        timingAppend(buf);
      }
      break;
    }
  }
  log.clear();
  rc = runSubprocess(
      {"limactl", "shell", vm, "--", "bash", "-lc",
       std::string("cd ") + shellQuote(repoParent) + " && " + driverEnv +
           "python3 " + shellQuote(cslcDriver) + " --source-dir " +
           shellQuote(relCslDir) +
           " --top layout.csl --out out --arch wse3 --fabric-dims " +
           shellQuote(fabDims) + " --fabric-offsets " + shellQuote(fabOffs) +
           " --channels 1"},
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
    char buf[640];
    std::snprintf(buf, sizeof buf,
                  "{\"ev\":\"compile\",\"t\":%.3f,\"dir\":\"%s\","
                  "\"fabric\":\"%s\",\"attempts\":%d,\"linkTry\":\"%s\","
                  "\"translate_s\":%.3f,\"cslc_s\":%.3f,"
                  "\"cslc_cache\":\"%s\",\"total_s\":%.3f}",
                  tCompile, workDir.c_str(), fabDims.c_str(), attempt + 1,
                  linkTry.c_str(),
                  translateS, cslcS, contentKey.empty() ? "off" : "miss",
                  nowSeconds() - tCompile);
    timingAppend(buf);
  }
  break;
  }

  out.artifactDir = cslDir + "/out";
  out.contentKey = contentKey;
  // Whether everything Execute reads now lives in the cache (out/ plus
  // the sidecar entry), so the per-run directory can be deleted below.
  bool published = false;
  if (!cachedDir.empty()) {
    // Publish a fresh artifact: move it into the cache under a temporary
    // name, then rename it to its key (atomic; a concurrent compile of the
    // same CSL may win the rename, and its artifact is the same).
    if (!cacheHit) {
      std::error_code ec;
      fs::create_directories(fs::path(cachedDir).parent_path(), ec);
      std::string tmp = cachedDir + ".tmp_" + std::to_string(::getpid()) +
                        "_" + fs::path(workDir).filename().string();
      fs::rename(cslDir + "/out", tmp, ec);
      if (!ec) {
        fs::rename(tmp, cachedDir, ec);
        if (ec) {
          std::error_code ec2;
          if (fs::exists(cachedDir + "/out.json"))
            fs::remove_all(tmp, ec2);
          else
            fs::rename(tmp, cslDir + "/out", ec2);
        }
      }
    }
    if (fs::exists(cachedDir + "/out.json")) {
      out.artifactDir = cachedDir;
      // Sidecars: manifest.json, jax_meta.json and constants/ — everything
      // Execute reads besides out/. Keyed by their own content hash, not
      // the cslc key: the .csl sources do not carry captured-constant
      // values, so code-identical compiles with different constants share
      // the cslc artifact while each Execute reads its own compile's
      // constants (KNOWN_ISSUES §5).
      std::string sk = sidecarKey(cslDir);
      if (!sk.empty() &&
          publishSidecars(cslDir, cacheRoot + "/meta/" + sk)) {
        out.cslDir = cacheRoot + "/meta/" + sk;
        out.manifestPath = out.cslDir + "/manifest.json";
        published = true;
      }
    }
  }
  if (!published) {
    out.manifestPath = manifestPath;
    out.cslDir = cslDir;
  }
  out.execRoot = published ? buildRoot
                           : fs::path(cslDir).parent_path().string();
  if (auto e = parseManifest(out.manifestPath, out); !e.empty()) return e;

  // Tier 2: parse jax_meta.json (captured-constant metadata). Optional —
  // older artifacts won't have it. Default: numJaxInputs = total input
  // count, no captured constants.
  std::string metaPath = out.cslDir + "/jax_meta.json";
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
        !parseBufferList(metaJson, "jax_inputs", out.jaxInputs, ioErr,
                         /*validateName=*/false))
      return "jax_meta.json: " + ioErr;
    if (metaJson.find("\"jax_outputs\"") != std::string::npos &&
        !parseBufferList(metaJson, "jax_outputs", out.jaxOutputs, ioErr,
                         /*validateName=*/false))
      return "jax_meta.json: " + ioErr;
    if (!out.jaxOutputs.empty() &&
        out.jaxOutputs.size() != out.outputs.size())
      return "jax_meta.json lists " + std::to_string(out.jaxOutputs.size()) +
             " results but the manifest has " +
             std::to_string(out.outputs.size());
  }
  if (published) {
    // out/ and the sidecars are in the cache; nothing references the
    // per-run directory (program.mlir, csl/) anymore.
    std::error_code ec;
    fs::remove_all(workDir, ec);
  }
  return "";
}

/// CEREBRASSTABLEHLO_EXEC_MEMO: "run" (default) reuses an identical
/// execute's outputs within this process, "disk" also across runs (under
/// the cslc cache's memo/ directory), "off" never.
static std::string execMemoMode() {
  std::string m = getEnvOr("CEREBRASSTABLEHLO_EXEC_MEMO", "run");
  if (m == "0") return "off";
  return m == "off" || m == "disk" ? m : "run";
}

/// CEREBRASSTABLEHLO_SIM_KEEP_EXEC: set to keep every execute's working
/// directory (staged inputs, outputs, run.log, simfab traces) for
/// debugging; by default a successful execute deletes it once the outputs
/// are read. Failed executes always keep theirs.
static bool keepExecWorkdir() {
  const char *v = std::getenv("CEREBRASSTABLEHLO_SIM_KEEP_EXEC");
  return v && *v;
}

/// Delete an execute's working directory after a successful run.
static void cleanupExecWorkdir(const std::string &workDir) {
  if (keepExecWorkdir()) return;
  std::error_code ec;
  fs::remove_all(workDir, ec);
}

static std::mutex memoMu;
static std::map<std::string, std::vector<std::pair<std::string, std::string>>>
    memoTable;
static size_t memoBytes = 0;
static const size_t kMemoMaxBytes = size_t(512) << 20;

static std::string memoDiskDir(const Artifact &art, const std::string &key) {
  return fs::path(art.artifactDir).parent_path().string() + "/memo/" + key;
}

/// Write a memoized execute's output files into `outputDir`; false when
/// there is none.
static bool memoLookup(const std::string &mode, const Artifact &art,
                       const std::string &key, const std::string &outputDir) {
  std::vector<std::pair<std::string, std::string>> files;
  {
    std::lock_guard<std::mutex> lock(memoMu);
    auto it = memoTable.find(key);
    if (it != memoTable.end()) files = it->second;
  }
  if (files.empty() && mode == "disk") {
    std::string dir = memoDiskDir(art, key);
    if (!fs::exists(dir + "/complete")) return false;
    for (const auto &o : art.outputs) {
      bool ok;
      std::string bytes = readFileBytes(dir + "/" + o.name + ".bin", ok);
      if (!ok) return false;
      files.emplace_back(o.name + ".bin", std::move(bytes));
    }
  }
  if (files.empty()) return false;
  for (auto &f : files) {
    std::ofstream out(outputDir + "/" + f.first, std::ios::binary);
    out.write(f.second.data(), (std::streamsize)f.second.size());
    if (!out) return false;
  }
  return true;
}

/// Remember this execute's output files under `key`.
static void memoStore(const std::string &mode, const Artifact &art,
                      const std::string &key, const std::string &outputDir) {
  std::vector<std::pair<std::string, std::string>> files;
  size_t total = 0;
  for (const auto &o : art.outputs) {
    bool ok;
    std::string bytes = readFileBytes(outputDir + "/" + o.name + ".bin", ok);
    if (!ok) return;
    total += bytes.size();
    files.emplace_back(o.name + ".bin", std::move(bytes));
  }
  if (mode == "disk") {
    std::string dir = memoDiskDir(art, key);
    // Unique tmp per store: two concurrent stores of the same key in this
    // process must not share a staging directory (interleaved writes would
    // corrupt the entry).
    static std::atomic<unsigned> tmpCounter{0};
    std::string tmp = dir + ".tmp_" + std::to_string(::getpid()) + "_" +
                      std::to_string(tmpCounter.fetch_add(1));
    std::error_code ec;
    fs::create_directories(tmp, ec);
    if (ec) return;
    bool writesOk = true;
    for (auto &f : files) {
      std::ofstream out(tmp + "/" + f.first, std::ios::binary);
      out.write(f.second.data(), (std::streamsize)f.second.size());
      if (!out) { writesOk = false; break; }
    }
    // The complete marker is what memoLookup trusts: write it only when
    // every output file landed intact.
    if (writesOk) {
      std::ofstream complete(tmp + "/complete");
      complete << "1\n";
      writesOk = (bool)complete;
    }
    if (!writesOk) {
      fs::remove_all(tmp, ec);
      return;
    }
    fs::rename(tmp, dir, ec);
    if (ec) fs::remove_all(tmp, ec);
  }
  std::lock_guard<std::mutex> lock(memoMu);
  if (memoBytes + total > kMemoMaxBytes) return;
  memoBytes += total;
  memoTable.emplace(key, std::move(files));
}

/// runOnServer's result when no server answered (the caller falls back).
static const int kServerUnavailable = -1000;
/// runOnServer's result when the server accepted the request but did not
/// reply in time. The server-side child may still be running and writing
/// to the work directories, so the caller must NOT fall back to a direct
/// run with the same directories.
static const int kServerTimeout = -1001;

static std::string jsonQuote(const std::string &v) {
  std::string o = "\"";
  for (unsigned char c : v) {
    if (c == '"' || c == '\\') { o += '\\'; o += (char)c; }
    else if (c < 0x20) {
      char b[8];
      std::snprintf(b, sizeof b, "\\u%04x", c);
      o += b;
    } else o += (char)c;
  }
  return o + "\"";
}

/// Send one run to the simulator server at `where` ("<port>" or
/// "<host>:<port>", see python/.../simulator_server.py) and wait for its
/// answer: the run's exit code, its output in `log` when it failed.
static int runOnServer(const std::string &where,
                       const std::vector<std::string> &argv, std::string &log) {
  std::string host = "127.0.0.1", port = where;
  if (size_t c = where.rfind(':'); c != std::string::npos) {
    host = where.substr(0, c);
    port = where.substr(c + 1);
  }
  addrinfo hints{}, *res = nullptr;
  hints.ai_family = AF_INET;
  hints.ai_socktype = SOCK_STREAM;
  if (getaddrinfo(host.c_str(), port.c_str(), &hints, &res) != 0 || !res)
    return kServerUnavailable;
  int fd = ::socket(res->ai_family, res->ai_socktype, res->ai_protocol);
  if (fd < 0) {
    freeaddrinfo(res);
    return kServerUnavailable;
  }
  // Bound the connection establishment itself: a blocking connect to a
  // host that drops SYN packets can hang for minutes (kernel TCP timeout).
  // Use non-blocking connect + poll with a short timeout (default 5s;
  // CEREBRASSTABLEHLO_CONNECT_TIMEOUT overrides, seconds; 0 = block).
  // The read/write timeout below is set after connect and does not cover
  // this phase.
  {
    double connectSecs = 5.0;
    if (const char *e = std::getenv("CEREBRASSTABLEHLO_CONNECT_TIMEOUT"))
      connectSecs = std::atof(e);
    if (connectSecs > 0) {
      int flags = ::fcntl(fd, F_GETFL, 0);
      ::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
      int rc = ::connect(fd, res->ai_addr, res->ai_addrlen);
      if (rc != 0 && errno == EINPROGRESS) {
        struct pollfd pfd;
        pfd.fd = fd;
        pfd.events = POLLOUT;
        pfd.revents = 0;
        int timeoutMs = (int)(connectSecs * 1000.0);
        rc = ::poll(&pfd, 1, timeoutMs);
        if (rc > 0) {
          // poll returned — check if connect succeeded or failed
          int err = 0;
          socklen_t len = sizeof err;
          if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &len) != 0 ||
              err != 0) {
            rc = -1;
          } else {
            rc = 0;
          }
        } else {
          // timeout (rc==0) or poll error (rc<0)
          rc = -1;
        }
      }
      // Restore blocking mode for the subsequent send/recv.
      ::fcntl(fd, F_SETFL, flags);
      if (rc != 0) {
        ::close(fd);
        freeaddrinfo(res);
        return kServerUnavailable;
      }
    } else {
      // connectSecs <= 0: fall back to blocking connect
      if (::connect(fd, res->ai_addr, res->ai_addrlen) != 0) {
        ::close(fd);
        freeaddrinfo(res);
        return kServerUnavailable;
      }
    }
  }
  freeaddrinfo(res);
#ifdef SO_NOSIGPIPE
  int one = 1;
  setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
#endif
  // Bound the wait for the server's answer: a server that accepts but never
  // replies must not hang the execute forever. On timeout recv fails, the
  // reply looks empty, and the caller falls back to a direct `limactl`
  // run — so the default is generous (an hour) and only guards true hangs.
  // CEREBRASSTABLEHLO_SERVER_TIMEOUT overrides (seconds; 0 = no timeout).
  {
    double secs = 3600;
    if (const char *e = std::getenv("CEREBRASSTABLEHLO_SERVER_TIMEOUT"))
      secs = std::atof(e);
    if (secs > 0) {
      struct timeval tv;
      tv.tv_sec = (time_t)secs;
      tv.tv_usec = (suseconds_t)((secs - (double)tv.tv_sec) * 1e6);
      setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
      setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
    }
  }
  std::string req = "{\"argv\": [";
  for (size_t i = 0; i < argv.size(); ++i)
    req += (i ? ", " : "") + jsonQuote(argv[i]);
  req += "]";
  // Shared-secret auth when configured on both sides: the server enforces
  // the token when started with --token-file (tools/sim_server.sh writes
  // the Mac-side CEREBRASSTABLEHLO_SIM_SERVER_TOKEN to a 0600 file on the
  // shared mount and passes it; cs_python scrubs env vars).
  if (const char *tok = std::getenv("CEREBRASSTABLEHLO_SIM_SERVER_TOKEN"))
    req += ", \"token\": " + jsonQuote(tok);
  req += "}\n";
  for (size_t off = 0; off < req.size();) {
    ssize_t n = ::send(fd, req.data() + off, req.size() - off, 0);
    if (n <= 0) { ::close(fd); return kServerUnavailable; }
    off += (size_t)n;
  }
  // The request was fully sent. Read the server's response, which may
  // start with an "ACK\n" line (Tier 1.4 handshake): the server sends ACK
  // after receiving and validating the request, BEFORE running the
  // simulator. This lets the client distinguish:
  // - No ACK received (EOF/timeout before any bytes): the server never
  //   got the request (e.g. Lima port forwarder with no backend) — safe
  //   to fall back to a direct run.
  // - ACK received but no result: the server accepted the request and may
  //   still be running — do NOT fall back (double-execution race).
  // - No ACK but a JSON result (old server without handshake): treat as
  //   before — empty EOF means no server, timeout means ambiguous.
  std::string reply;
  char buf[4096];
  ssize_t n = 0;
  const size_t kMaxReplyBytes = 16 * 1024 * 1024;
  bool gotAck = false;
  while ((n = ::recv(fd, buf, sizeof buf, 0)) > 0) {
    if (reply.size() + (size_t)n > kMaxReplyBytes) {
      ::close(fd);
      return kServerTimeout;
    }
    reply.append(buf, (size_t)n);
    // Check for ACK line at the start of the reply.
    if (!gotAck && reply.find('\n') != std::string::npos) {
      size_t nl = reply.find('\n');
      if (reply.substr(0, nl) == "ACK") {
        gotAck = true;
        reply = reply.substr(nl + 1);  // strip ACK line
        continue;  // keep reading for the actual result
      }
      // First line is not ACK — old server, treat the whole reply as result.
      break;
    }
    if (gotAck && reply.find('\n') != std::string::npos) break;
  }
  ::close(fd);
  // Determine the outcome based on whether we got an ACK and a valid result.
  size_t p = reply.find("\"rc\":");
  bool hasResult = (p != std::string::npos);
  if (gotAck) {
    // Server acknowledged the request. Without a valid result, the
    // server-side child may still be running — do NOT fall back.
    if (!hasResult) return kServerTimeout;
  } else {
    // No ACK: either an old server (JSON reply directly) or no server at
    // all (EOF from Lima port forwarder with no backend).
    if (reply.empty() && n == 0)
      return kServerUnavailable;
    if (!hasResult) return kServerTimeout;
  }
  int rc = std::atoi(reply.c_str() + p + 5);
  if (rc != 0) {
    size_t l = reply.find("\"log\":");
    if (l != std::string::npos) {
      size_t q = reply.find('"', l + 6);
      for (size_t i = q + 1; q != std::string::npos && i < reply.size(); ++i) {
        char c = reply[i];
        if (c == '"') break;
        if (c == '\\' && i + 1 < reply.size()) {
          char e = reply[++i];
          log += e == 'n' ? '\n' : e == 't' ? '\t' : e == 'u' ? '?' : e;
          if (e == 'u') i += 4;
        } else {
          log += c;
        }
      }
    }
  }
  return rc;
}

/// Checked element-count product for manifest shapes. Returns false on
/// overflow or negative dimension — manifest values are untrusted input.
static bool checkedElementCount(const std::vector<int64_t> &shape,
                                size_t &out) {
  size_t n = 1;
  for (int64_t d : shape) {
    if (d < 0) return false;
    if (d != 0 && n > SIZE_MAX / (size_t)d) return false;
    n *= (size_t)d;
  }
  out = n;
  return true;
}

/// Read each output back from `outputDir` (shapes from the manifest) and
/// convert it to the host dtype.
static std::string readOutputs(const Artifact &art, const std::string &outputDir,
                        std::vector<std::vector<uint8_t>> &outputs) {
  outputs.resize(art.outputs.size());
  for (size_t i = 0; i < art.outputs.size(); ++i) {
    size_t n;
    if (!checkedElementCount(art.outputs[i].shape, n))
      return "simulator: output " + art.outputs[i].name +
             " has invalid or overflowing shape";
    if (n > SIZE_MAX / 4)
      return "simulator: output " + art.outputs[i].name + " byte size overflows";
    size_t bytes = n * 4;  // f32 only for now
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
      std::vector<uint8_t> wide(n * 8);
      for (size_t k = 0; k < n; ++k) {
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
      std::vector<uint8_t> packed(n);
      for (size_t k = 0; k < n; ++k) {
        int32_t w;
        std::memcpy(&w, outputs[i].data() + 4 * k, 4);
        packed[k] = w != 0;
      }
      outputs[i] = std::move(packed);
    }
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
  // Build directory: under the artifact's exec root — the build root when
  // the compile published into the cslc cache (its per-run directory is
  // deleted at compile time), next to the per-run CSL otherwise.
  std::string workDir = uniqueSubdir(
      art.execRoot.empty() ? fs::path(art.cslDir).parent_path().string()
                           : art.execRoot,
      "exec");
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
      size_t elems;
      if (!checkedElementCount(art.jaxInputs[i].shape, elems))
        return "simulator execute: argument " + std::to_string(i) +
               " has invalid or overflowing shape";
      size_t hb = hostElementBytes(dt);
      if (hb != 0 && elems > SIZE_MAX / hb)
        return "simulator execute: argument " + std::to_string(i) +
               " byte size overflows";
      size_t want = elems * hb;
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
  std::string repoParent = repoParentDefault();
  if (repoParent.empty())
    return "simulator: cannot determine the repository parent from the "
           "binary path — set CEREBRASSTABLEHLO_REPO_PARENT";

  std::string runner =
      getEnvOr("CEREBRASSTABLEHLO_SIMULATOR_RUN",
               repoParent + "/CerebrasStableHLO/python/jax_plugins/"
                            "cerebrasstablehlo/simulator_run.py");

  // With timing on, the runner writes its own phase times next to the
  // outputs; they are merged into this execute's timing line below.
  const bool timing = timingEnabled();
  const std::string timingJson = workDir + "/timing.json";
  const std::string timingArg =
      timing ? " --timing-out " + shellQuote(timingJson) : std::string();
  // The simulator writes sim.log / simfab_traces / wio_flows_tmpdir.* into
  // its working directory and rewrites the artifact's generated/*.elf when
  // it loads; two runs sharing either trampled each other (SIGBUS, "Unable
  // to map default.elf"). Each run now works in its own exec directory
  // with its own copy of generated/ (--work-dir). Runs through the server
  // go in parallel. Separate `cs_python` processes started at once still
  // trip Rosetta now and then ("Failed to create temporary file",
  // ThreadContextFcntl.cpp, exit 133), so those keep the machine-wide lock
  // inside the VM unless CEREBRASSTABLEHLO_SIMULATOR_LOCK=0.
  const char *lockEnv = std::getenv("CEREBRASSTABLEHLO_SIMULATOR_LOCK");
  const std::string lock =
      lockEnv && std::string(lockEnv) == "0"
          ? ""
          : "flock /tmp/cerebrasstablehlo-simulator.lock ";
  // Simulator worker threads: a number, "default" (the SDK's 16) or
  // "auto" (the runner picks by fabric size: the SDK's 16 runs small
  // fabrics ~4x slower than 1 thread; KNOWN_ISSUES §5).
  const std::string threads =
      getEnvOr("CEREBRASSTABLEHLO_SIMFAB_THREADS", "auto");
  if (threads != "auto" && threads != "default")
    for (char c : threads)
      if (!std::isdigit((unsigned char)c))
        return "simulator: CEREBRASSTABLEHLO_SIMFAB_THREADS must be a "
               "number, auto or default";

  // The simulator is deterministic: the same artifact on the same input
  // bytes gives the same outputs (the f64 twin of an f32 program narrows
  // to the f32 program's inputs). Reuse them (KNOWN_ISSUES §5).
  const std::string memoMode = execMemoMode();
  std::string memoKey;
  if (memoMode != "off" && !art.contentKey.empty()) {
    Sha256 h;
    bool ok = true;
    h.field("cerebrasstablehlo-exec-memo-v1").field(art.contentKey);
    // The runner configuration affects outputs as much as the inputs do:
    // a simulator_run.py update, a different worker-thread count, or
    // timing on/off must not serve outputs memoized under another
    // configuration.
    h.field(threads).field(timing ? "timing" : "notiming");
    {
      bool runnerOk;
      std::string runnerBytes = readFileBytes(runner, runnerOk);
      h.field(runnerOk ? runnerBytes : std::string("UNREADABLE_RUNNER"));
      ok = ok && runnerOk;
    }
    h.field(readFileBytes(art.manifestPath, ok));
    std::vector<std::string> names;
    for (auto &d : fs::directory_iterator(inputDir))
      names.push_back(d.path().filename().string());
    std::sort(names.begin(), names.end());
    for (auto &n : names) {
      bool fileOk;
      h.field(n).field(readFileBytes(inputDir + "/" + n, fileOk));
      ok = ok && fileOk;
    }
    if (ok) memoKey = h.hex();
  }
  if (!memoKey.empty() && memoLookup(memoMode, art, memoKey, outputDir)) {
    if (timingEnabled()) {
      char buf[512];
      std::snprintf(buf, sizeof buf,
                    "{\"ev\":\"execute\",\"t\":%.3f,\"dir\":\"%s\","
                    "\"memo\":\"hit\",\"total_s\":%.3f,\"py\":null}",
                    tExec, art.cslDir.c_str(), nowSeconds() - tExec);
      timingAppend(buf);
    }
    std::string e = readOutputs(art, outputDir, outputs);
    if (e.empty()) cleanupExecWorkdir(workDir);
    return e;
  }
  const double tStaged = nowSeconds();
  std::string log;
  int rc = -1;
  // The long-lived runner in the VM (tools/sim_server.sh), when one is
  // listening: it saves the ~0.85 s of limactl / Apptainer / Python / SDK
  // start-up per execute. No answer: one `limactl shell` as before.
  const char *server = std::getenv("CEREBRASSTABLEHLO_SIM_SERVER");
  if (server && *server &&
      !std::getenv("CEREBRASSTABLEHLO_SIMULATOR_RUN")) {
    std::vector<std::string> argv = {
        "--artifact",   art.artifactDir, "--manifest",   art.manifestPath,
        "--input-dir",  inputDir,        "--output-dir", outputDir,
        "--work-dir",   workDir,         "--simfab-threads", threads};
    if (timing) {
      argv.push_back("--timing-out");
      argv.push_back(timingJson);
    }
    rc = runOnServer(server, argv, log);
  }
  if (rc == kServerTimeout) {
    // The server accepted the request but did not reply in time. Its
    // child may still be running and writing to workDir/inputDir/
    // outputDir — falling back to a direct run with the same directories
    // would race. Report the timeout instead.
    return "simulator: server timeout (the server accepted the execute but "
           "did not reply; its child may still be running — check the VM "
           "before retrying):\n" + log;
  }
  if (rc == kServerUnavailable || rc == -1) {
    log.clear();
    rc = runSubprocess(
        {"limactl", "shell", vm, "--", "bash", "-lc",
         std::string("cd ") + shellQuote(repoParent) + " && " + lock +
             "cs_python " + shellQuote(runner) + " --artifact " +
             shellQuote(art.artifactDir) + " --manifest " +
             shellQuote(art.manifestPath) + " --input-dir " +
             shellQuote(inputDir) + " --output-dir " + shellQuote(outputDir) +
             " --work-dir " + shellQuote(workDir) + " --simfab-threads " +
             shellQuote(threads) + timingArg},
        log);
  }
  const double tRan = nowSeconds();
  if (rc != 0)
    return "simulator: run failed (exit " + std::to_string(rc) + "):\n" + log;
  // Read and validate outputs BEFORE publishing the memo entry: a
  // truncated or corrupt output must not become a persistent memo hit.
  if (auto e = readOutputs(art, outputDir, outputs); !e.empty())
    return e;
  if (!memoKey.empty())
    memoStore(memoMode, art, memoKey, outputDir);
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
  cleanupExecWorkdir(workDir);
  return "";
}

} // namespace simulator
} // namespace cerebrasstablehlo
