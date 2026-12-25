//===- GenericLowering.cpp - StableHLO -> per-PE CSL regions ----*- C++ -*-===//
//
// The generic lowering of `--stablehlo-to-fabric` (DESIGN.md §3.4).
//
// Every function result gets its own PE. The PE runs straight-line CSL that
// recomputes the result's whole dependence cone from the host inputs: each
// StableHLO op becomes a loop nest over flat row-major buffers in the PE's
// SRAM. The code travels to CerebrasHLO as a `fabric.kernel @fused` with two
// string attributes (`csl_decls`, `csl_body`); the graph composer splices them
// into pe.csl. Shared helpers (tanh, atan2, the integer-division edge cases,
// ...) go once into the program's `csl_prelude`.
//
// Device representation:
//   f32  -> f32 words
//   i32  -> i32 words
//   i1   -> i32 words holding 0 / 1 (the PJRT plugin packs / unpacks bytes)
// Every tensor is flat; rank-0 tensors are one element. The host-visible
// shapes and dtypes go to `jax_inputs` / `jax_outputs` on the program (the
// translate tool writes them to jax_meta.json for the plugin).
//
// Constants: splats become CSL scalar literals; any other dense constant is
// hoisted into a captured host input (`captured_constants`), loaded only onto
// the PEs that read it.
//
// Anything outside the supported set is a typed error naming the op (DESIGN.md
// C3) — never a silent fallthrough.
//
//===----------------------------------------------------------------------===//

#include "cerebrasstablehlo/Dialect/StablehloImport/Transforms/GenericLowering.h"

#include "cerebrashlo/Dialect/Fabric/IR/FabricDialect.h"
#include "cerebrashlo/Dialect/Fabric/IR/FabricOps.h"
#include "cerebrashlo/Dialect/Fabric/IR/FabricTypes.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/raw_ostream.h"

#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <optional>
#include <string>
#include <vector>

namespace cerebrasstablehlo {
namespace stablehloimport {

namespace {

/// PE memory (DESIGN.md §3.4, "Memory"; KNOWN_ISSUES §6). cslc lays a PE
/// out as code, constants and .bss (the region's buffers, the host inputs
/// it reads, the stage output, the memcpy runtime's state) from address 0,
/// then the 1 KB task table at the next 1 KB boundary, which must end by
/// 48 KB: a PE links exactly when its .bss ends at or below 47 KB
/// (measured: a probe PE links with .bss ending at 48128 and fails with
/// "ran out of PE memory" four bytes later).
constexpr int64_t kPeLinkEnd = 47 * 1024;
/// Everything on a PE besides the region's buffers is bounded from both
/// sides, from the PEs of the tlaloc corpus compiled with cslc
/// (tools/pe_size/calibrate.py; constants fitted there):
///   - at least kPeMinOverhead bytes (the memcpy runtime, the composer's
///     state and the smallest stage measured, minus a margin);
///   - at most kPeBaseBytes + kPeBytesPerLine per statement line of the
///     stage (PeGen::codeLines) + the measured size of each prelude
///     helper, math function and compiler-rt routine it calls
///     (PeHelperSizes.inc, tools/pe_size/helper_probes.py).
/// A region whose lower bound does not fit is a typed error. One whose
/// upper bound fits is accepted. In between, the importer cannot know:
/// by default that is a typed error too, and with
/// CEREBRASSTABLEHLO_PE_MEMORY_CHECK=link (what the plugin's simulator
/// backend sets, since it runs cslc next) the region is accepted with a
/// note and cslc's link decides; the plugin reports a link that runs out
/// of PE memory as a typed error.
constexpr int64_t kPeMinOverhead = 3072;
constexpr int64_t kPeBaseBytes = 5120;
constexpr int64_t kPeBytesPerLine = 24;
/// A rank of an SPMD group: more index arithmetic per line, the group
/// primitives (grp_bcast, grp_bcast_seg, the chains' queues) and the
/// rotation helper. Fitted on 36 group regions compiled with cslc
/// (tools/pe_size/calibrate_spmd.py: envelope 32 bytes a line, base 5674,
/// plus a margin; re-measured 2026-12-24). The fitted regions include the
/// rotation helper, measured 2512..3180 bytes a region
/// (tools/pe_size/rot_sizes.py), so the base absorbs it; the tightest
/// measured margin of the upper bound over the real footprint is 726
/// bytes (median 5364).
constexpr int64_t kPeGroupBaseBytes = 6400;
constexpr int64_t kPeGroupBytesPerLine = 32;

struct HelperSize {
  const char *name;
  int64_t first, more;
};
const HelperSize kHelperSizes[] = {
#include "PeHelperSizes.inc"
};

/// Occurrences of `name(` in `code` not preceded by an identifier
/// character or a dot.
int64_t callSites(llvm::StringRef code, llvm::StringRef name) {
  int64_t n = 0;
  std::string pat = name.str() + "(";
  for (size_t p = code.find(pat); p != llvm::StringRef::npos;
       p = code.find(pat, p + 1)) {
    char c = p ? code[p - 1] : ' ';
    if (!std::isalnum((unsigned char)c) && c != '_' && c != '.')
      ++n;
  }
  return n;
}

/// Measured bytes of the helpers, math functions and compiler-rt routines
/// a stage's code calls. A helper's own callees are inside its measured
/// size; one the stage also calls directly is counted again (an
/// overestimate, never an underestimate). Operators are recognized from
/// the text: ` / ` (an f32 or index divide), ` % ` (an index remainder),
/// and any i64 value (i64 multiply and the i64 <-> f32 converts; i64
/// divide, remainder and shifts are prelude helpers).
int64_t helperBytes(llvm::StringRef code) {
  auto get = [](llvm::StringRef nm) -> const HelperSize * {
    for (const HelperSize &h : kHelperSizes)
      if (nm == h.name)
        return &h;
    return nullptr;
  };
  int64_t total = 0;
  for (const HelperSize &h : kHelperSizes) {
    llvm::StringRef nm(h.name);
    if (nm.starts_with("op:"))
      continue;
    if (int64_t n = callSites(code, nm))
      total += h.first + (n - 1) * h.more;
  }
  auto op = [&](const char *nm) {
    if (const HelperSize *h = get(nm))
      total += h->first;
  };
  if (code.contains(" / ")) {
    op("op:f32/");
    op("op:i32/");
  }
  if (code.contains(" % "))
    op("op:i32%");
  if (code.contains("i64")) {
    op("op:i64*");
    op("op:i64->f32");
    op("op:f32->i64");
  }
  return total;
}

/// The device word an element lives in: f32, i32, i64 (two 32-bit words on
/// the host side), or i1 held as an i32 0 / 1.
enum class ET { F32, I32, I64, I1 };

/// f64 is computed as f32 (DESIGN.md §3.4, "f64 on the wafer"): the PE has no
/// double-precision arithmetic. An f64 tensor lives on the device as f32
/// words; the host side (jax_meta.json dtype "f64") narrows inputs to the
/// nearest f32 and widens results. CEREBRASSTABLEHLO_F64=error turns the
/// rule off: f64 is then a typed error like any unsupported element type.
bool f64AsF32() {
  const char *e = std::getenv("CEREBRASSTABLEHLO_F64");
  return !(e && std::string(e) == "error");
}

/// Element types that are not their device word (DESIGN.md §3.4, "Narrow
/// types"): computed in the word of their family and rounded back after
/// every op that makes new values.
///   - bf16, f16, f8E4M3FN, f8E5M2 and f4E2M1FN live in f32 words holding
///     values the type represents exactly;
///   - i8 / ui8 / i16 / ui16 in i32 words holding the value sign- /
///     zero-extended;
///   - ui32 in an i32 word and ui64 in an i64 word holding the bit pattern:
///     add, subtract, multiply and the bit operations are the same as for
///     the signed type, and the ops that are not (divide, remainder,
///     min / max, compare, convert) read the word as unsigned.
enum class NK {
  None,
  BF16,
  F16,
  F8E4M3FN,
  F8E5M2,
  F4E2M1FN,
  I8,
  U8,
  I16,
  U16,
  U32,
  U64
};

NK nkOf(mlir::Type t) {
  if (t.isBF16())
    return NK::BF16;
  if (t.isF16())
    return NK::F16;
  if (mlir::isa<mlir::Float8E4M3FNType>(t))
    return NK::F8E4M3FN;
  if (mlir::isa<mlir::Float8E5M2Type>(t))
    return NK::F8E5M2;
  if (mlir::isa<mlir::Float4E2M1FNType>(t))
    return NK::F4E2M1FN;
  if (auto it = mlir::dyn_cast<mlir::IntegerType>(t)) {
    bool u = it.isUnsigned();
    switch (it.getWidth()) {
    case 8:
      return u ? NK::U8 : NK::I8;
    case 16:
      return u ? NK::U16 : NK::I16;
    case 32:
      return u ? NK::U32 : NK::None;
    case 64:
      return u ? NK::U64 : NK::None;
    default:
      break;
    }
  }
  return NK::None;
}

/// A float type held in f32 words other than f32 itself.
bool isNarrowFloat(NK k) {
  return k == NK::BF16 || k == NK::F16 || k == NK::F8E4M3FN ||
         k == NK::F8E5M2 || k == NK::F4E2M1FN;
}
/// An integer narrower than its i32 word (sign- or zero-extended in it).
bool isNarrowInt(NK k) {
  return k == NK::I8 || k == NK::U8 || k == NK::I16 || k == NK::U16;
}
/// An unsigned integer that fills its word (the word holds the bit pattern).
bool isWordUnsigned(NK k) { return k == NK::U32 || k == NK::U64; }
/// Any unsigned integer type.
bool isUnsignedInt(NK k) {
  return k == NK::U8 || k == NK::U16 || k == NK::U32 || k == NK::U64;
}

std::optional<ET> etOf(mlir::Type t) {
  if (t.isF32() || (t.isF64() && f64AsF32()))
    return ET::F32;
  if (t.isInteger(1))
    return ET::I1;
  if (auto it = mlir::dyn_cast<mlir::IntegerType>(t)) {
    switch (it.getWidth()) {
    case 8:
    case 16:
    case 32:
      return ET::I32;
    case 64:
      return ET::I64;
    default:
      return std::nullopt;
    }
  }
  if (isNarrowFloat(nkOf(t)))
    return ET::F32;
  return std::nullopt;
}

const char *cslTy(ET e) {
  return e == ET::F32 ? "f32" : e == ET::I64 ? "i64" : "i32";
}
/// The element types the generic lowering supports, for diagnostics.
const char *kSupportedTypes =
    "f32, f64 (computed in f32), bf16, f16, f8E4M3FN, f8E5M2, f4E2M1FN, "
    "i64, i32, i16, i8, ui64, ui32, ui16, ui8 and i1";
/// Bytes of one element on the device (and 32-bit words times four).
int64_t elemBytes(ET e) { return e == ET::I64 ? 8 : 4; }
/// 32-bit host words per element.
int64_t elemWords(ET e) { return e == ET::I64 ? 2 : 1; }

/// The host-visible dtype of a supported element type (jax_meta.json).
std::string hostDtype(mlir::Type t) {
  if (t.isF64())
    return "f64";
  if (t.isF32())
    return "f32";
  if (t.isInteger(1))
    return "pred";
  if (t.isSignlessInteger(64) || t.isSignedInteger(64))
    return "i64";
  switch (nkOf(t)) {
  case NK::BF16:
    return "bf16";
  case NK::F16:
    return "f16";
  case NK::F8E4M3FN:
    return "f8e4m3fn";
  case NK::F8E5M2:
    return "f8e5m2";
  case NK::F4E2M1FN:
    return "f4e2m1fn";
  case NK::I8:
    return "i8";
  case NK::U8:
    return "u8";
  case NK::I16:
    return "i16";
  case NK::U16:
    return "u16";
  case NK::U32:
    return "u32";
  case NK::U64:
    return "u64";
  case NK::None:
    break;
  }
  return "i32";
}

/// The scalar expression rounding `x` (a device word) to the element type:
/// round-to-nearest-even for the narrow floats (bf16, f16 and f8E5M2
/// overflow to infinity; f8E4M3FN and f4E2M1FN have none: f8E4M3FN gives
/// NaN past 448 and f4E2M1FN saturates at 6, as XLA's convert does),
/// two's-complement wrap for the narrow integers. A type that is its word
/// (or fills it, ui32 / ui64) needs nothing: `x` itself.
std::string snapExpr(NK k, const std::string &x) {
  switch (k) {
  case NK::BF16:
    return "sh_rbf16(" + x + ")";
  case NK::F16:
    return "sh_rf16(" + x + ")";
  case NK::F8E4M3FN:
    return "sh_rf8e4m3(" + x + ")";
  case NK::F8E5M2:
    return "sh_rf8e5m2(" + x + ")";
  case NK::F4E2M1FN:
    return "sh_rf4e2m1(" + x + ")";
  case NK::I8:
    return "sh_wrapi8(" + x + ")";
  case NK::U8:
    return "(" + x + " & 0xff)";
  case NK::I16:
    return "sh_wrapi16(" + x + ")";
  case NK::U16:
    return "(" + x + " & 0xffff)";
  case NK::U32:
  case NK::U64:
  case NK::None:
    break;
  }
  return x;
}

std::string typeStr(mlir::Type t) {
  std::string s;
  llvm::raw_string_ostream os(s);
  os << t;
  return s;
}

struct TT {
  ET et = ET::F32;
  NK nk = NK::None;
  std::vector<int64_t> shape;
  int64_t n = 1;
  /// SPMD groups (DESIGN.md §3.5): a value split across the ranks keeps one
  /// block per split dimension (`shape` is the block's extent, the local
  /// array's layout). Its valid extent may differ by rank (the last block of
  /// a dimension is partial, ranks past the last block hold none): sx[d] is
  /// then a comptime name for it, and every loop over dimension d runs to
  /// sx[d] instead of shape[d]. Empty (or an empty string): static.
  std::vector<std::string> sx;
  /// The value this type was read from (SPMD placement choices).
  mlir::Value src;
};

bool symExt(const TT &t) {
  for (const std::string &x : t.sx)
    if (!x.empty())
      return true;
  return false;
}

std::vector<int64_t> stridesOf(const std::vector<int64_t> &shape) {
  std::vector<int64_t> st(shape.size(), 1);
  for (int d = (int)shape.size() - 2; d >= 0; --d)
    st[d] = st[d + 1] * shape[d + 1];
  return st;
}

std::string f32Lit(float v) {
  uint32_t bits;
  std::memcpy(&bits, &v, 4);
  if (!std::isfinite(v) || (v == 0.0f && std::signbit(v)) ||
      (v != 0.0f && std::fabs(v) < FLT_MIN))
    return "@bitcast(f32, @as(u32, " + std::to_string(bits) + "))";
  char buf[64];
  std::snprintf(buf, sizeof buf, "%.9g", (double)v);
  std::string s = buf;
  size_t e = s.find('e');
  if (s.find('.') == std::string::npos) {
    if (e == std::string::npos)
      s += ".0";
    else
      s.insert(e, ".0");
  }
  return "@as(f32, " + s + ")";
}

/// A float constant as the f32 the device computes with. An f64 constant
/// rounds to the nearest f32, but one whose meaning that would change — a
/// finite value beyond the f32 range (it would become infinite) or a nonzero
/// one below it (it would become zero) — is a typed error.
bool constF32(const llvm::APFloat &ap, float &out, std::string &err) {
  if (&ap.getSemantics() == &llvm::APFloat::IEEEsingle()) {
    out = ap.convertToFloat();
    return true;
  }
  llvm::APFloat v = ap;
  bool loses = false;
  v.convert(llvm::APFloat::IEEEsingle(), llvm::APFloat::rmNearestTiesToEven,
            &loses);
  out = v.convertToFloat();
  if ((ap.isFinite() && std::isinf(out)) || (!ap.isZero() && out == 0.0f)) {
    llvm::SmallString<32> txt;
    ap.toString(txt);
    err = "constant " + std::string(txt) +
          " is outside the f32 range the device computes f64 in";
    return false;
  }
  return true;
}

std::string i32Lit(int64_t v) {
  return "@as(i32, " + std::to_string((int32_t)v) + ")";
}

/// Loop counters and flat indices are i16, the PE's native integer width,
/// unless the PE's cone has a tensor over 2^15 - 1 elements: then they are
/// i32 throughout that PE (PeGen::run sets this before lowering a PE). Such
/// a tensor can only be a value that is never stored whole — a broadcast,
/// transposed or sliced view, a splat — or a loop over one; its elements
/// do not fit in PE memory. i32 arithmetic costs more code and time on the
/// 16-bit PE, so it is used only where it is needed.
thread_local bool gWideIdx = false;
/// The SPMD replication threshold of the group being tried (0: the
/// default, repMaxWords()).
thread_local int64_t gRepWords = 0;
/// CEREBRASSTABLEHLO_SPMD_SEGMENTS=0: every rotation round crosses the
/// whole group (no segmented broadcasts).
static const bool gNoSeg = [] {
  const char *e = std::getenv("CEREBRASSTABLEHLO_SPMD_SEGMENTS");
  return e && std::string(e) == "0";
}();
/// Words up to which a rotation's block goes through the pipelined
/// all-gather (sh_ag_*; its FIFO costs that many words per rank);
/// CEREBRASSTABLEHLO_SPMD_PIPE_WORDS overrides it, 0 turns it off.
static int64_t pipeMaxWords() {
  static int64_t v = [] {
    const char *e = std::getenv("CEREBRASSTABLEHLO_SPMD_PIPE_WORDS");
    return e ? std::max<int64_t>(0, std::atoll(e)) : (int64_t)0;
  }();
  return v;
}
/// The index type, its unsigned twin, and the exported zero of that type.
const char *ixT() { return gWideIdx ? "i32" : "i16"; }
const char *uxT() { return gWideIdx ? "u32" : "u16"; }
const char *zT() { return gWideIdx ? "sh_zw" : "sh_z"; }

/// Loop header over [0, n). The trip count is offset by `sh_z` (`sh_zw`
/// for i32 indices) — an exported zero the compiler cannot see through —
/// so cslc's LLVM does not fully unroll small constant-count loops:
/// unrolled loop nests overflow the PE's 48 KB of SRAM long before the
/// data does.
std::string forRange(int64_t n) {
  return std::string("for (@range(") + ixT() + ", " + std::to_string(n) +
         " + " + zT() + "))";
}

/// A store target inside a loop. The index is or-ed with `sh_z` so a pure
/// copy loop is never recognized as a memcpy: LLVM's memcpy forwarding
/// turns a copy A -> B followed by B -> A into a `memmove`, which the PE
/// runtime does not provide (link error).
std::string sto(const std::string &arr, const std::string &idx) {
  if (idx == "0")
    return arr + "[0]";
  return arr + "[(" + idx + ") | " + zT() + "]";
}

std::string zeroOf(ET e) {
  return e == ET::F32 ? f32Lit(0.0f)
         : e == ET::I64 ? std::string("@as(i64, 0)")
                        : i32Lit(0);
}

mlir::Attribute getAttr(mlir::Operation *op, llvm::StringRef name) {
  if (mlir::Attribute a = op->getAttr(name))
    return a;
  if (auto d = mlir::dyn_cast_or_null<mlir::DictionaryAttr>(
          op->getPropertiesAsAttribute()))
    return d.get(name);
  return {};
}

bool readI64s(mlir::Attribute a, std::vector<int64_t> &out) {
  out.clear();
  if (!a)
    return false;
  if (auto da = mlir::dyn_cast<mlir::DenseI64ArrayAttr>(a)) {
    out.assign(da.asArrayRef().begin(), da.asArrayRef().end());
    return true;
  }
  if (auto ia = mlir::dyn_cast<mlir::DenseIntElementsAttr>(a)) {
    for (const llvm::APInt &v : ia.getValues<llvm::APInt>())
      out.push_back(v.getSExtValue());
    return true;
  }
  if (auto arr = mlir::dyn_cast<mlir::ArrayAttr>(a)) {
    for (mlir::Attribute e : arr) {
      auto ie = mlir::dyn_cast<mlir::IntegerAttr>(e);
      if (!ie)
        return false;
      out.push_back(ie.getInt());
    }
    return true;
  }
  return false;
}

/// Attribute rendered as text (enum attrs survive as opaque attributes or
/// strings depending on how the module was printed).
std::string attrText(mlir::Attribute a) {
  if (!a)
    return "";
  if (auto s = mlir::dyn_cast<mlir::StringAttr>(a))
    return s.getValue().str();
  std::string s;
  llvm::raw_string_ostream os(s);
  os << a;
  return s;
}

/// The comparison keyword (EQ/NE/LT/LE/GT/GE) inside an attribute's text.
std::string enumWord(const std::string &text,
                     std::initializer_list<const char *> words) {
  for (const char *w : words) {
    size_t p = text.find(w);
    while (p != std::string::npos) {
      size_t e = p + std::strlen(w);
      bool lb = p == 0 || !std::isalnum((unsigned char)text[p - 1]);
      bool rb = e >= text.size() || !std::isalnum((unsigned char)text[e]);
      if (lb && rb)
        return w;
      p = text.find(w, p + 1);
    }
  }
  return "";
}

// The CSL helpers shared by all @fused stages (pe.csl already imports
// `math`). Each is a direct transcription of the scalar semantics the
// StableHLO spec gives the op, including the NaN / infinity / signed-zero and
// integer edge cases.
const char *kPrelude = R"CSL(// ---- StableHLO scalar helpers (CerebrasStableHLO generic lowering) ----
// Always 0. Exported, so the compiler cannot assume its value: loop bounds
// and copy-store indices go through it (see forRange / sto in
// GenericLowering.cpp).
export var sh_z: i16 = 0;
export var sh_zw: i32 = 0;
fn sh_nan() f32 { return @bitcast(f32, @as(u32, 0x7fc00000)); }
fn sh_sbit(x: f32) bool { return @bitcast(i32, x) < 0; }
// NaN / finiteness by bit pattern: on the PE `x != x` is false for a NaN
// (float `!=` is not the IEEE unordered-or-unequal), so it cannot be used.
fn sh_isnan(x: f32) bool { return (@bitcast(u32, x) & 0x7fffffff) > 0x7f800000; }
fn sh_isfin(x: f32) bool { return (@bitcast(u32, x) & 0x7f800000) != 0x7f800000; }
fn sh_absf(x: f32) f32 { return @bitcast(f32, @bitcast(u32, x) & 0x7fffffff); }
fn sh_isinf(x: f32) bool { return (@bitcast(u32, x) & 0x7fffffff) == 0x7f800000; }
// IEEE `!=` (true when either side is NaN).
fn sh_nef(a: f32, b: f32) bool { return !(a == b); }
fn sh_maxf(a: f32, b: f32) f32 {
  if (sh_isnan(a)) { return a; }
  if (sh_isnan(b)) { return b; }
  if (a > b) { return a; }
  if (b > a) { return b; }
  if (sh_sbit(a)) { return b; }
  return a;
}
fn sh_minf(a: f32, b: f32) f32 {
  if (sh_isnan(a)) { return a; }
  if (sh_isnan(b)) { return b; }
  if (a < b) { return a; }
  if (b < a) { return b; }
  if (sh_sbit(a)) { return a; }
  return b;
}
fn sh_signf(x: f32) f32 {
  if (x > 0.0) { return 1.0; }
  if (x < 0.0) { return -1.0; }
  return x;
}
fn sh_tanhf(x: f32) f32 {
  const ax = sh_absf(x);
  if (ax < 0.625) {
    const z = x * x;
    return x + x * z * ((((-5.70498872745e-3 * z + 2.06390887954e-2) * z
        - 5.37397155531e-2) * z + 1.33314422036e-1) * z - 3.33332819422e-1);
  }
  if (ax > 9.0) {
    if (x > 0.0) { return 1.0; }
    return -1.0;
  }
  const e = math.exp_f32(2.0 * ax);
  const r = 1.0 - 2.0 / (e + 1.0);
  if (x < 0.0) { return -r; }
  return r;
}
fn sh_atanf(xx: f32) f32 {
  var x = sh_absf(xx);
  var y: f32 = 0.0;
  if (x > 2.414213562373095) {
    y = 1.5707963267948966;
    x = -1.0 / x;
  } else if (x > 0.4142135623730950) {
    y = 0.7853981633974483;
    x = (x - 1.0) / (x + 1.0);
  }
  const z = x * x;
  y = y + ((((8.05374449538e-2 * z - 1.38776856032e-1) * z
      + 1.99777106478e-1) * z - 3.33329491539e-1) * z * x + x);
  if (xx < 0.0) { return -y; }
  return y;
}
// atan2 from the first-quadrant angle of |y|/|x|, then the quadrant and
// the signed-zero / infinity cases of the spec.
fn sh_atan2f(y: f32, x: f32) f32 {
  if (sh_isnan(x) or sh_isnan(y)) { return sh_nan(); }
  const yneg = @bitcast(i32, y) < 0;
  const xneg = @bitcast(i32, x) < 0;
  var r: f32 = 0.0;
  if (sh_isinf(y)) {
    if (sh_isinf(x)) {
      if (xneg) { r = 2.356194490192345; } else { r = 0.7853981633974483; }
    } else {
      r = 1.5707963267948966;
    }
  } else if (sh_isinf(x)) {
    if (xneg) { r = 3.14159265358979; }
  } else if (y == 0.0) {
    if (xneg) { r = 3.14159265358979; }
  } else if (x == 0.0) {
    r = 1.5707963267948966;
  } else {
    r = sh_atanf(sh_absf(y) / sh_absf(x));
    if (xneg) { r = 3.14159265358979 - r; }
  }
  if (yneg) { return -r; }
  return r;
}
// log for x near 1 through 2*atanh((x-1)/(x+1)) (x-1 is exact there): the
// PE's log is accurate only in absolute terms close to 1.
fn sh_logser(s: f32) f32 {
  const z = s * s;
  return 2.0 * s * (1.0 + z * (0.3333333333 + z * (0.2 + z * (0.1428571429
      + z * (0.1111111111 + z * (0.0909090909 + z * (0.0769230769
      + z * 0.0666666667)))))));
}
fn sh_logf(x: f32) f32 {
  if (x > 0.5 and x < 2.0) { return sh_logser((x - 1.0) / (x + 1.0)); }
  return math.log_f32(x);
}
fn sh_expm1f(x: f32) f32 {
  const u = math.exp_f32(x);
  if (u == 1.0) { return x; }
  const um1 = u - 1.0;
  if (um1 == -1.0) { return -1.0; }
  if (!sh_isfin(u)) { return u; }
  return um1 * x / sh_logf(u);
}
fn sh_log1pf(x: f32) f32 {
  if (x > -0.5 and x < 1.0) { return sh_logser(x / (2.0 + x)); }
  return math.log_f32(1.0 + x);
}
fn sh_logisticf(x: f32) f32 { return 1.0 / (1.0 + math.exp_f32(-x)); }
fn sh_powf(a: f32, b: f32) f32 {
  if (b == 0.0) { return 1.0; }
  if (sh_isnan(a) or sh_isnan(b)) { return sh_nan(); }
  if (a < 0.0) {
    if (sh_nef(math.floor_f32(b), b)) { return sh_nan(); }
    const r = math.pow_f32(-a, b);
    if (sh_nef(math.floor_f32(b * 0.5) * 2.0, b)) { return -r; }
    return r;
  }
  return math.pow_f32(a, b);
}
fn sh_fmodf(x: f32, y: f32) f32 {
  if (sh_isnan(x) or sh_isnan(y) or y == 0.0 or sh_isinf(x)) { return sh_nan(); }
  if (sh_isinf(y)) { return x; }
  var ax = sh_absf(x);
  const ay = sh_absf(y);
  while (ax >= ay) {
    var d = ay;
    while (d * 2.0 <= ax) { d = d * 2.0; }
    ax = ax - d;
  }
  if (sh_sbit(x)) { return -ax; }
  return ax;
}
fn sh_f2i(x: f32) i32 {
  if (sh_isnan(x)) { return 0; }
  if (x >= 2147483648.0) { return 2147483647; }
  if (x <= -2147483648.0) { return -2147483647 - 1; }
  return @as(i32, x);
}
// Signed i32 `/`, `%` and `>>` on the PE do not follow two's-complement
// truncating semantics for negative operands (7 % -2 gives -1, -7 >> 2
// gives -1), so the helpers work on unsigned magnitudes and logical shifts.
fn sh_umag(a: i32) u32 {
  if (a < 0) { return @bitcast(u32, 0 - a); }
  return @bitcast(u32, a);
}
fn sh_divi(a: i32, b: i32) i32 {
  if (b == 0) { return -1; }
  if (b == -1) { return 0 - a; }
  const q = @bitcast(i32, sh_umag(a) / sh_umag(b));
  if ((a < 0) != (b < 0)) { return 0 - q; }
  return q;
}
fn sh_remi(a: i32, b: i32) i32 {
  if (b == 0) { return a; }
  if (b == -1) { return 0; }
  const r = @bitcast(i32, sh_umag(a) % sh_umag(b));
  if (a < 0) { return 0 - r; }
  return r;
}
fn sh_shli(a: i32, b: i32) i32 {
  if (b < 0 or b >= 32) { return 0; }
  return @bitcast(i32, @bitcast(u32, a) << @as(u32, b));
}
fn sh_shrli(a: i32, b: i32) i32 {
  if (b < 0 or b >= 32) { return 0; }
  return @bitcast(i32, @bitcast(u32, a) >> @as(u32, b));
}
fn sh_shrai(a: i32, b: i32) i32 {
  if (b < 0 or b >= 32) {
    if (a < 0) { return -1; }
    return 0;
  }
  if (a < 0) { return ~@bitcast(i32, @bitcast(u32, ~a) >> @as(u32, b)); }
  return @bitcast(i32, @bitcast(u32, a) >> @as(u32, b));
}
fn sh_absi(a: i32) i32 {
  if (a < 0) { return 0 - a; }
  return a;
}
fn sh_signi(a: i32) i32 {
  if (a > 0) { return 1; }
  if (a < 0) { return -1; }
  return 0;
}
// IEEE totalOrder as a signed integer key: negative floats have their
// magnitude bits flipped, so larger magnitudes order lower.
fn sh_tokey(x: f32) i32 {
  const i = @bitcast(i32, x);
  if (i < 0) { return i ^ 0x7fffffff; }
  return i;
}
fn sh_b(c: bool) i32 {
  if (c) { return 1; }
  return 0;
}
// A start index clamped into [0, hi] (gather / dynamic_slice /
// dynamic_update_slice keep the whole window inside the operand).
fn sh_clampi(x: i32, hi: i32) i32 {
  if (x < 0) { return 0; }
  if (x > hi) { return hi; }
  return x;
}
// Narrow element types (bf16, f8E4M3FN, f4E2M1FN, i8, ui8): values live in
// f32 / i32 words and are rounded back to the type after every op that
// makes new ones (GenericLowering.cpp, snapExpr).
// bf16: round to nearest even; NaN stays a quiet NaN.
fn sh_rbf16(x: f32) f32 {
  const b = @bitcast(u32, x);
  if ((b & 0x7fffffff) > 0x7f800000) { return @bitcast(f32, (b | 0x00400000) & 0xffff0000); }
  return @bitcast(f32, (b + 0x7fff + ((b >> 16) & 1)) & 0xffff0000);
}
// f8E4M3FN: round to nearest even (subnormals are multiples of 2^-9); no
// infinity, so anything rounding past 448 (and +-inf) is NaN. A NaN keeps
// the sign (0x7f / 0xff).
fn sh_rf8e4m3(x: f32) f32 {
  const b = @bitcast(u32, x);
  if (sh_isnan(x)) { return @bitcast(f32, 0x7fc00000 | (b & 0x80000000)); }
  const ab = b & 0x7fffffff;
  const a = @bitcast(f32, ab);
  var r: f32 = 0.0;
  if (a < 0.015625) {
    var lo = math.floor_f32(a * 512.0);
    const fr = a * 512.0 - lo;
    if (fr > 0.5 or (fr == 0.5 and sh_nef(math.floor_f32(lo * 0.5) * 2.0, lo))) { lo = lo + 1.0; }
    r = lo * 0.001953125;
  } else {
    r = @bitcast(f32, (ab + 0x7ffff + ((ab >> 20) & 1)) & 0xfff00000);
    if (r > 448.0) { return @bitcast(f32, 0x7fc00000 | (b & 0x80000000)); }
  }
  return @bitcast(f32, @bitcast(u32, r) | (b & 0x80000000));
}
// The f32 value of an f8E4M3FN byte (the low 8 bits of `x`).
fn sh_dec_e4m3(x: i32) f32 {
  const u = @bitcast(u32, x) & 0xff;
  const e = (u >> 3) & 0xf;
  const m = u & 7;
  var v: f32 = 0.0;
  if (e == 15 and m == 7) { return @bitcast(f32, 0x7fc00000 | ((u & 0x80) << 24)); }
  if (e == 0) { v = @as(f32, @bitcast(i32, m)) * 0.001953125; }
  else { v = @bitcast(f32, ((e + 120) << 23) | (m << 20)); }
  if ((u & 0x80) != 0) { return -v; }
  return v;
}
// The f8E4M3FN byte (0..255) of a value, rounded to nearest even first.
fn sh_enc_e4m3(x: f32) i32 {
  const r = sh_rf8e4m3(x);
  const sg = (@bitcast(u32, x) >> 24) & 0x80;
  if (sh_isnan(r)) { return @bitcast(i32, sg | 0x7f); }
  const a = @bitcast(u32, r) & 0x7fffffff;
  var code: u32 = 0;
  if (a >= 0x3c800000) { code = (((a >> 23) - 120) << 3) | ((a >> 20) & 7); }
  else { code = @bitcast(u32, @as(i32, @bitcast(f32, a) * 512.0)); }
  return @bitcast(i32, sg | code);
}
// The f32 value of an f4E2M1FN code (the low 4 bits of `x`).
fn sh_dec_e2m1(x: i32) f32 {
  const u = @bitcast(u32, x) & 0xf;
  const e = (u >> 1) & 3;
  var v: f32 = 0.0;
  if (e == 0) { v = @as(f32, @bitcast(i32, u & 1)) * 0.5; }
  else { v = @bitcast(f32, ((e + 126) << 23) | ((u & 1) << 22)); }
  if ((u & 8) != 0) { return -v; }
  return v;
}
fn sh_wrapi8(x: i32) i32 {
  const lo = x & 0xff;
  if (lo >= 128) { return lo - 256; }
  return lo;
}
// Float to a narrow integer: truncated, saturated to [lo, hi], NaN to 0.
fn sh_f2isat(x: f32, lo: f32, hi: f32) i32 {
  if (sh_isnan(x)) { return 0; }
  if (x <= lo) { return @as(i32, lo); }
  if (x >= hi) { return @as(i32, hi); }
  return @as(i32, x);
}
fn sh_wrapi16(x: i32) i32 {
  const lo = x & 0xffff;
  if (lo >= 32768) { return lo - 65536; }
  return lo;
}
fn sh_inf() f32 { return @bitcast(f32, @as(u32, 0x7f800000)); }
// Round to nearest even onto a subnormal grid of step `st` (1 / `inv`, a
// power of two, so both products are exact).
fn sh_rneq(a: f32, inv: f32, st: f32) f32 {
  const q = a * inv;
  var lo = math.floor_f32(q);
  const fr = q - lo;
  if (fr > 0.5 or (fr == 0.5 and sh_nef(math.floor_f32(lo * 0.5) * 2.0, lo))) { lo = lo + 1.0; }
  return lo * st;
}
fn sh_wsign(r: f32, b: u32) f32 { return @bitcast(f32, @bitcast(u32, r) | (b & 0x80000000)); }
// f16: round to nearest even (subnormals are multiples of 2^-24); past
// 65504 it rounds to infinity. NaN stays NaN.
fn sh_rf16(x: f32) f32 {
  if (sh_isnan(x)) { return x; }
  const b = @bitcast(u32, x);
  const ab = b & 0x7fffffff;
  const a = @bitcast(f32, ab);
  var r: f32 = 0.0;
  if (a < 6.103515625e-05) { r = sh_rneq(a, 16777216.0, 5.9604644775390625e-08); }
  else {
    r = @bitcast(f32, (ab + 0xfff + ((ab >> 13) & 1)) & 0xffffe000);
    if (r > 65504.0) { r = sh_inf(); }
  }
  return sh_wsign(r, b);
}
// f8E5M2: round to nearest even (subnormals are multiples of 2^-16); past
// 57344 it rounds to infinity. A NaN stays NaN: one whose payload has
// nothing in the two bits f8E5M2 keeps is made quiet.
fn sh_rf8e5m2(x: f32) f32 {
  if (sh_isnan(x)) {
    const nb = @bitcast(u32, x);
    if ((nb & 0x00600000) == 0) { return @bitcast(f32, nb | 0x00400000); }
    return x;
  }
  const b = @bitcast(u32, x);
  const ab = b & 0x7fffffff;
  const a = @bitcast(f32, ab);
  var r: f32 = 0.0;
  if (a < 6.103515625e-05) { r = sh_rneq(a, 65536.0, 1.52587890625e-05); }
  else {
    r = @bitcast(f32, (ab + 0xfffff + ((ab >> 21) & 1)) & 0xffe00000);
    if (r > 57344.0) { r = sh_inf(); }
  }
  return sh_wsign(r, b);
}
// f4E2M1FN (values 0, 0.5, 1, 1.5, 2, 3, 4, 6): round to nearest even and
// saturate at 6 (the type has no infinity); a NaN becomes -0, as XLA's
// convert gives it.
fn sh_rf4e2m1(x: f32) f32 {
  if (sh_isnan(x)) { return @bitcast(f32, @as(u32, 0x80000000)); }
  const b = @bitcast(u32, x);
  const ab = b & 0x7fffffff;
  const a = @bitcast(f32, ab);
  var r: f32 = 0.0;
  if (a < 1.0) { r = sh_rneq(a, 2.0, 0.5); }
  else {
    r = @bitcast(f32, (ab + 0x1fffff + ((ab >> 22) & 1)) & 0xffc00000);
    if (r > 6.0) { r = 6.0; }
  }
  return sh_wsign(r, b);
}
// The f32 value of an f16 bit pattern (the low 16 bits of `x`).
fn sh_dec_f16(x: i32) f32 {
  const u = @bitcast(u32, x) & 0xffff;
  const e = (u >> 10) & 31;
  const m = u & 1023;
  var v: f32 = 0.0;
  if (e == 0) { v = @as(f32, @bitcast(i32, m)) * 5.9604644775390625e-08; }
  else if (e == 31) {
    // A NaN keeps its payload (bitcasts round-trip): f16 m -> f32 m << 13.
    if (m == 0) { v = sh_inf(); } else { return @bitcast(f32, 0x7f800000 | (m << 13) | ((u & 0x8000) << 16)); }
  } else { v = @bitcast(f32, ((e + 112) << 23) | (m << 13)); }
  if ((u & 0x8000) != 0) { return -v; }
  return v;
}
// The f16 bit pattern (0..65535) of a value f16 represents exactly.
fn sh_enc_f16(x: f32) i32 {
  const b = @bitcast(u32, x);
  const sg = (b >> 16) & 0x8000;
  const a = b & 0x7fffffff;
  if (a > 0x7f800000) {
    var m = (a >> 13) & 1023;
    if (m == 0) { m = 512; }
    return @bitcast(i32, sg | 0x7c00 | m);
  }
  if (a == 0x7f800000) { return @bitcast(i32, sg | 0x7c00); }
  var code: u32 = 0;
  if (a >= 0x38800000) { code = (((a >> 23) - 112) << 10) | ((a >> 13) & 1023); }
  else { code = @bitcast(u32, @as(i32, @bitcast(f32, a) * 16777216.0)); }
  return @bitcast(i32, sg | code);
}
// The bf16 bit pattern of a value bf16 represents exactly (a NaN's payload
// included).
fn sh_enc_bf16(x: f32) i32 { return @bitcast(i32, @bitcast(u32, x) >> 16); }
// The low 32 bits of a 64-bit word.
fn sh_lo32(x: i64) i32 { return @bitcast(i32, @as(u32, @bitcast(u64, x) & 0xffffffff)); }
// The PE converts f32 to i64 / u64 / u32 wrongly from 2^31 up to 2^32
// (it saturates at 2^31 - 1; pe_quirks_simulator_test.py), so magnitudes
// from 2^31 on are built from the float's bits: they are integers, the
// significand shifted left by exponent - 23.
fn sh_fbig(a: f32) u64 {
  const b = @bitcast(u32, a) & 0x7fffffff;
  return @as(u64, (b & 0x7fffff) | 0x800000) << @as(u64, (b >> 23) - 150);
}
// Float to i64: truncated, saturated, NaN to 0.
fn sh_f2l(x: f32) i64 {
  if (sh_isnan(x)) { return 0; }
  if (x >= 9223372036854775808.0) { return 9223372036854775807; }
  if (x <= -9223372036854775808.0) { return -9223372036854775807 - 1; }
  if (sh_absf(x) < 2147483648.0) { return @as(i64, @as(i32, x)); }
  const v = @bitcast(i64, sh_fbig(x));
  if (x < 0.0) { return 0 - v; }
  return v;
}
// Float to ui64 (the bit pattern in an i64 word), as sh_f2l but saturated
// to [0, 2^64 - 1].
fn sh_f2ul(x: f32) i64 {
  if (sh_isnan(x) or x <= 0.0) { return 0; }
  if (x >= 18446744073709551616.0) { return -1; }
  if (x < 2147483648.0) { return @as(i64, @as(i32, x)); }
  return @bitcast(i64, sh_fbig(x));
}
// Float to ui32 (the bit pattern in an i32 word), saturated to
// [0, 2^32 - 1], NaN to 0.
fn sh_f2u32(x: f32) i32 {
  if (sh_isnan(x) or x <= 0.0) { return 0; }
  if (x >= 4294967296.0) { return -1; }
  if (x < 2147483648.0) { return @as(i32, x); }
  return sh_lo32(@bitcast(i64, sh_fbig(x)));
}
fn sh_u32tol(x: i32) i64 { return @as(i64, @bitcast(u32, x)); }
fn sh_u32tof(x: i32) f32 { return @as(f32, sh_u32tol(x)); }
fn sh_u64tof(x: i64) f32 { return @as(f32, @bitcast(u64, x)); }
// ui32 division and remainder on the bit pattern; x / 0 is all ones and
// x % 0 is x (XLA).
fn sh_divu(a: i32, b: i32) i32 {
  if (b == 0) { return -1; }
  return @bitcast(i32, @bitcast(u32, a) / @bitcast(u32, b));
}
fn sh_remu(a: i32, b: i32) i32 {
  if (b == 0) { return a; }
  return @bitcast(i32, @bitcast(u32, a) % @bitcast(u32, b));
}
fn sh_ltu(a: i32, b: i32) bool { return @bitcast(u32, a) < @bitcast(u32, b); }
// i64: x / 0 is -1, x % 0 is x, INT64_MIN / -1 wraps to INT64_MIN (XLA).
fn sh_divl(a: i64, b: i64) i64 {
  if (b == 0) { return -1; }
  if (b == -1) { return 0 - a; }
  return a / b;
}
fn sh_reml(a: i64, b: i64) i64 {
  if (b == 0) { return a; }
  if (b == -1) { return 0; }
  return a % b;
}
fn sh_divul(a: i64, b: i64) i64 {
  if (b == 0) { return -1; }
  return @bitcast(i64, @bitcast(u64, a) / @bitcast(u64, b));
}
fn sh_remul(a: i64, b: i64) i64 {
  if (b == 0) { return a; }
  return @bitcast(i64, @bitcast(u64, a) % @bitcast(u64, b));
}
fn sh_ltul(a: i64, b: i64) bool { return @bitcast(u64, a) < @bitcast(u64, b); }
fn sh_shll(a: i64, b: i64) i64 {
  if (b < 0 or b >= 64) { return 0; }
  return @bitcast(i64, @bitcast(u64, a) << @as(u64, b));
}
fn sh_shrll(a: i64, b: i64) i64 {
  if (b < 0 or b >= 64) { return 0; }
  return @bitcast(i64, @bitcast(u64, a) >> @as(u64, b));
}
fn sh_shral(a: i64, b: i64) i64 {
  if (b < 0 or b >= 64) {
    if (a < 0) { return -1; }
    return 0;
  }
  if (a < 0) { return ~@bitcast(i64, @bitcast(u64, ~a) >> @as(u64, b)); }
  return @bitcast(i64, @bitcast(u64, a) >> @as(u64, b));
}
fn sh_absl(a: i64) i64 {
  if (a < 0) { return 0 - a; }
  return a;
}
fn sh_signl(a: i64) i64 {
  if (a > 0) { return 1; }
  if (a < 0) { return -1; }
  return 0;
}
// A start index clamped into [0, hi] from any integer index type: i64 and
// ui64 (the bit pattern) words, and ui32 words (the bit pattern).
fn sh_clampl(x: i64, hi: i32) i32 {
  if (x < 0) { return 0; }
  if (x > @as(i64, hi)) { return hi; }
  return @as(i32, x);
}
fn sh_clampul(x: i64, hi: i32) i32 {
  if (@bitcast(u64, x) > @as(u64, hi)) { return hi; }
  return @as(i32, x);
}
fn sh_clampu(x: i32, hi: i32) i32 {
  if (@bitcast(u32, x) > @bitcast(u32, hi)) { return hi; }
  return x;
}
fn sh_popcnt(x: i64) i64 {
  var u = @bitcast(u64, x);
  var c: i64 = 0;
  while (u != 0) {
    c = c + @as(i64, u & 1);
    u = u >> 1;
  }
  return c;
}
fn sh_clz(x: i64, w: i64) i64 {
  var u = @bitcast(u64, x);
  var c: i64 = w;
  while (u != 0) {
    c = c - 1;
    u = u >> 1;
  }
  return c;
}
// round_nearest_afz / round_nearest_even on f32 (|x| >= 2^23 is integral).
fn sh_roundafz(x: f32) f32 {
  const a = sh_absf(x);
  if (!(a < 8388608.0)) { return x; }
  // a - floor(a) is exact; a + 0.5 would round (0.49999997 + 0.5 is 1).
  var r = math.floor_f32(a);
  if (a - r >= 0.5) { r = r + 1.0; }
  return sh_wsign(r, @bitcast(u32, x));
}
fn sh_roundeven(x: f32) f32 {
  const a = sh_absf(x);
  if (!(a < 8388608.0)) { return x; }
  return sh_wsign(sh_rneq(a, 1.0, 1.0), @bitcast(u32, x));
}
fn sh_cbrtf(x: f32) f32 {
  const a = sh_absf(x);
  if (a == 0.0 or !sh_isfin(x)) { return x; }
  var y = math.exp_f32(sh_logf(a) * 0.3333333333333333);
  y = y - (y * y * y - a) / (3.0 * y * y);
  return sh_wsign(y, @bitcast(u32, x));
}
// sin / cos with a correct argument reduction. The PE's math.sin_f32 /
// cos_f32 are accurate up to |x| ~ 1e4 but return garbage (+-1e32, +-inf)
// from about 1e5 on (pe_quirks_simulator_test.py), so from |x| >= 1024 the
// argument is reduced here: Payne-Hanek with a 96-bit window of 2/pi
// (0xa2f9836e4e441529fc2757d1f534ddc0db6295993c439041 ...) picked by the
// exponent, an exact fixed-point product, then the PE's functions on the
// remainder in [-pi/4, pi/4] (the reduction of ARM's optimized-routines).
const sh_ipio4 = [24]u32 {
  0xa2, 0xa2f9, 0xa2f983, 0xa2f9836e, 0xf9836e4e, 0x836e4e44, 0x6e4e4415,
  0x4e441529, 0x441529fc, 0x1529fc27, 0x29fc2757, 0xfc2757d1, 0x2757d1f5,
  0x57d1f534, 0xd1f534dd, 0xf534ddc0, 0x34ddc0db, 0xddc0db62, 0xc0db6295,
  0xdb629599, 0x6295993c, 0x95993c43, 0x993c4390, 0x3c439041 };
// |x| >= 2 (as bits): returns the remainder in [-pi/4, pi/4] and sets
// sh_quad to the quadrant (0..3) of |x|.
var sh_quad: u32 = 0;
fn sh_rpio2(xb: u32) f32 {
  const k: u32 = (xb >> 26) & 15;
  const shift: u64 = @as(u64, (xb >> 23) & 7);
  const m: u64 = @as(u64, (xb & 0xffffff) | 0x800000) << shift;
  const r0: u64 = (m * @as(u64, sh_ipio4[k])) & 0xffffffff;
  const r1: u64 = m * @as(u64, sh_ipio4[k + 4]);
  const r2: u64 = m * @as(u64, sh_ipio4[k + 8]);
  var r: u64 = (r2 >> 32) | (r0 << 32);
  r = r + r1;
  const n: u64 = (r + 2305843009213693952) >> 62;
  r = r - (n << 62);
  sh_quad = @as(u32, n & 3);
  return @as(f32, @bitcast(i64, r)) * 3.4061215800865545e-19;
}
fn sh_sinf(x: f32) f32 {
  if (!sh_isfin(x)) { return sh_nan(); }
  const xb = @bitcast(u32, x);
  if ((xb & 0x7fffffff) < 0x44800000) { return math.sin_f32(x); }
  const r = sh_rpio2(xb & 0x7fffffff);
  var v: f32 = 0.0;
  if (sh_quad == 0) { v = math.sin_f32(r); }
  else if (sh_quad == 1) { v = math.cos_f32(r); }
  else if (sh_quad == 2) { v = -math.sin_f32(r); }
  else { v = -math.cos_f32(r); }
  if (x < 0.0) { return -v; }
  return v;
}
fn sh_cosf(x: f32) f32 {
  if (!sh_isfin(x)) { return sh_nan(); }
  const xb = @bitcast(u32, x);
  if ((xb & 0x7fffffff) < 0x44800000) { return math.cos_f32(x); }
  const r = sh_rpio2(xb & 0x7fffffff);
  if (sh_quad == 0) { return math.cos_f32(r); }
  if (sh_quad == 1) { return -math.sin_f32(r); }
  if (sh_quad == 2) { return -math.cos_f32(r); }
  return math.sin_f32(r);
}
// exp with a two-part ln 2 reduction and a degree-7 Taylor polynomial on
// |r| <= ln2 / 2 (about 1 ulp). The PE's math.exp_f32 drifts to ~50 ulps
// for large |x| (pe_quirks_simulator_test.py); sinh / cosh use this one.
fn sh_expf(x: f32) f32 {
  if (sh_isnan(x)) { return x; }
  if (x > 88.72284) { return sh_inf(); }
  if (x < -103.97208) { return 0.0; }
  const n = math.floor_f32(x * 1.4426950408889634 + 0.5);
  const r = (x - n * 0.693145751953125) - n * 1.4286067653302e-06;
  const p = 1.0 + r * (1.0 + r * (0.5 + r * (0.16666666666666666 + r *
      (0.041666666666666664 + r * (0.008333333333333333 + r *
      (0.001388888888888889 + r * 0.0001984126984126984))))));
  var k = @as(i32, n);
  var v = p;
  if (k > 127) { v = v * 1.7014118346046923e+38; k = k - 127; }
  if (k < -100) { v = v * 7.888609052210118e-31; k = k + 100; }
  return v * @bitcast(f32, @bitcast(u32, (k + 127) << 23));
}
// chlo special functions, expanded as XLA's chlo-to-stablehlo legalization
// does for f32: erf (rational approximation on [-4, 4]), erfc (1 - erf
// below 1, then Cephes' erfc), erf_inv (Giles), bessel_i1e (Cephes' i1e
// Clenshaw fits), the inverse trigonometric and hyperbolic functions
// through atan2, log1p and expm1.
fn sh_erff(xx: f32) f32 {
  if (sh_isnan(xx)) { return xx; }
  var x = xx;
  if (x > 4.0) { x = 4.0; }
  if (x < -4.0) { x = -4.0; }
  const z = x * x;
  var p: f32 = -2.72614225801306e-10;
  p = p * z + 2.77068142495902e-08;
  p = p * z - 2.10102402082508e-06;
  p = p * z - 5.69250639462346e-05;
  p = p * z - 7.34990630326855e-04;
  p = p * z - 2.95459980854025e-03;
  p = p * z - 1.60960333262415e-02;
  var q: f32 = -1.45660718464996e-05;
  q = q * z - 2.13374055278905e-04;
  q = q * z - 1.68282697438203e-03;
  q = q * z - 7.37332916720468e-03;
  q = q * z - 1.42647390514189e-02;
  return x * p / q;
}
fn sh_erfcf(x: f32) f32 {
  if (sh_isnan(x)) { return x; }
  const ax = sh_absf(x);
  if (ax < 1.0) { return 1.0 - sh_erff(x); }
  const z = -x * x;
  const q = 1.0 / ax;
  const y = q * q;
  var p: f32 = 0.0;
  if (ax < 2.0) {
    p = 2.326819970068386e-2;
    p = p * y - 1.387039388740657e-1;
    p = p * y + 3.687424674597105e-1;
    p = p * y - 5.824733027278666e-1;
    p = p * y + 6.210004621745983e-1;
    p = p * y - 4.944515323274145e-1;
    p = p * y + 3.404879937665872e-1;
    p = p * y - 2.741127028184656e-1;
    p = p * y + 5.638259427386472e-1;
  } else {
    p = -1.047766399936249e+1;
    p = p * y + 1.297719955372516e+1;
    p = p * y - 7.495518717768503e+0;
    p = p * y + 2.921019019210786e+0;
    p = p * y - 1.015265279202700e+0;
    p = p * y + 4.218463358204948e-1;
    p = p * y - 2.820767439740514e-1;
    p = p * y + 5.641895067754075e-1;
  }
  var r = math.exp_f32(z) * q * p;
  if (z < -88.72283905206835) { r = 0.0; }
  if (x < 0.0) { return 2.0 - r; }
  return r;
}
fn sh_erfinvf(x: f32) f32 {
  if (sh_isnan(x)) { return x; }
  const ax = sh_absf(x);
  if (ax > 1.0) { return sh_nan(); }
  if (ax == 1.0) { return x * sh_inf(); }
  var w = -sh_log1pf(-x * x);
  var p: f32 = 0.0;
  if (w < 5.0) {
    w = w - 2.5;
    p = 2.81022636e-08;
    p = 3.43273939e-07 + p * w;
    p = -3.5233877e-06 + p * w;
    p = -4.39150654e-06 + p * w;
    p = 0.00021858087 + p * w;
    p = -0.00125372503 + p * w;
    p = -0.00417768164 + p * w;
    p = 0.246640727 + p * w;
    p = 1.50140941 + p * w;
  } else {
    w = math.sqrt_f32(w) - 3.0;
    p = -0.000200214257;
    p = 0.000100950558 + p * w;
    p = 0.00134934322 + p * w;
    p = -0.00367342844 + p * w;
    p = 0.00573950773 + p * w;
    p = -0.0076224613 + p * w;
    p = 0.00943887047 + p * w;
    p = 1.00167406 + p * w;
    p = 2.83297682 + p * w;
  }
  return p * x;
}
// chlo.bessel_i1e, expanded as XLA's chlo-to-stablehlo legalization does
// for f32 (Cephes' i1e: Clenshaw evaluations of the Chebyshev fits on
// [0, 8] and [8, inf), then sign(x) * f(|x|); the coefficients are XLA's
// f32 constants).
fn sh_besseli1ef(xx: f32) f32 {
  if (sh_isnan(xx)) { return xx; }
  const ax = sh_absf(xx);
  const z: f32 = 0.0;
  // |x| <= 8: Clenshaw on t = 0.5*|x| - 2
  const t = ax * 0.5 - 2.0;
  var b01 = t * z + 9.38153732e-09;
  var b02 = t * b01 - 4.44505908e-08;
  var b03 = t * b02 - b01 + 2.00329481e-07;
  var b04 = t * b03 - b02 - 8.56872e-07;
  var b05 = t * b04 - b03 + 3.47025139e-06;
  var b06 = t * b05 - b04 - 1.32731639e-05;
  var b07 = t * b06 - b05 + 4.78156508e-05;
  var b08 = t * b07 - b06 - 0.000161760821;
  var b09 = t * b08 - b07 + 0.000512286;
  var b10 = t * b09 - b08 - 0.00151357241;
  var b11 = t * b10 - b09 + 0.0041564228;
  var b12 = t * b11 - b10 - 0.0105640851;
  var b13 = t * b12 - b11 + 0.0247264486;
  var b14 = t * b13 - b12 - 0.0529459827;
  var b15 = t * b14 - b13 + 0.102643661;
  var b16 = t * b15 - b14 - 0.176416516;
  var b17 = t * b16 - b15 + 0.252587199;
  const small = ax * ((b17 - b15) * 0.5);
  // |x| > 8: Clenshaw on u = 32/|x| - 2
  const u = 32.0 / ax - 2.0;
  var c01 = u * z - 3.83538046e-09;
  var c02 = u * c01 - 2.63146891e-08;
  var c03 = u * c02 - c01 - 2.51223611e-07;
  var c04 = u * c03 - c02 - 3.88256467e-06;
  var c05 = u * c04 - c03 - 0.000110588939;
  var c06 = u * c05 - c04 - 0.00976109784;
  var c07 = u * c06 - c05 + 0.778576255;
  const large = (c07 - c05) * 0.5 / math.sqrt_f32(ax);
  var r = small;
  if (ax > 8.0) { r = large; }
  return sh_signf(xx) * r;
}
fn sh_asinf(x: f32) f32 {
  return 2.0 * sh_atan2f(x, 1.0 + math.sqrt_f32((1.0 - x) * (1.0 + x)));
}
fn sh_acosf(x: f32) f32 {
  if (x == -1.0) { return 3.14159265358979; }
  return 2.0 * sh_atan2f(math.sqrt_f32((1.0 - x) * (1.0 + x)), 1.0 + x);
}
fn sh_sinhf(x: f32) f32 {
  if (sh_absf(x) < 1.0) {
    const e = sh_expm1f(x);
    return 0.5 * (e + e / (e + 1.0));
  }
  return sh_expf(x - 0.6931471805599453) - sh_expf(-x - 0.6931471805599453);
}
fn sh_coshf(x: f32) f32 {
  return sh_expf(x - 0.6931471805599453) + sh_expf(-x - 0.6931471805599453);
}
fn sh_asinhf(x: f32) f32 {
  if (sh_isnan(x) or sh_isinf(x)) { return x; }
  const a = sh_absf(x);
  var r: f32 = 0.0;
  if (a >= 1.8446744073709552e+19) { r = sh_logf(a) + 0.6931471805599453; }
  else if (a <= 1.0) {
    const z = a * a;
    r = sh_log1pf(a + z / (1.0 + math.sqrt_f32(1.0 + z)));
  } else { r = sh_logf(a + math.sqrt_f32(a * a + 1.0)); }
  return sh_wsign(r, @bitcast(u32, x));
}
fn sh_acoshf(x: f32) f32 {
  if (sh_isnan(x)) { return x; }
  if (x < 1.0) { return sh_nan(); }
  if (x >= 1.8446744073709552e+19) { return sh_logf(x) + 0.6931471805599453; }
  const y = x - 1.0;
  return sh_log1pf(y + math.sqrt_f32(y * (x + 1.0)));
}
fn sh_atanhf(x: f32) f32 {
  if (sh_isnan(x)) { return x; }
  const a = sh_absf(x);
  if (a > 1.0) { return sh_nan(); }
  if (a == 1.0) { return x * sh_inf(); }
  return 0.5 * (sh_log1pf(x) - sh_log1pf(-x));
}
// chlo.next_after: the next f32 after x in the direction of y.
fn sh_nextafterf(x: f32, y: f32) f32 {
  if (sh_isnan(x) or sh_isnan(y)) { return sh_nan(); }
  if (x == y) { return y; }
  const b = @bitcast(u32, x);
  if ((b & 0x7fffffff) == 0) { return sh_wsign(@bitcast(f32, @as(u32, 1)), @bitcast(u32, y)); }
  if ((x < y) == (x > 0.0)) { return @bitcast(f32, b + 1); }
  return @bitcast(f32, b - 1);
}
// Special functions (chlo.lgamma / digamma / polygamma), expanded the way
// XLA legalizes them: Lanczos (g = 7, n = 9) with the reflection formula
// below 0.5, and the Hurwitz zeta by Euler-Maclaurin for polygamma.
fn sh_lgammaf(x: f32) f32 {
  const reflect = x < 0.5;
  var z: f32 = x - 1.0;
  if (reflect) { z = -x; }
  var sum: f32 = 0.99999999999980993;
  sum = sum + 676.5203681218851 / (z + 1.0);
  sum = sum - 1259.1392167224028 / (z + 2.0);
  sum = sum + 771.3234287776531 / (z + 3.0);
  sum = sum - 176.6150291621406 / (z + 4.0);
  sum = sum + 12.507343278686905 / (z + 5.0);
  sum = sum - 0.13857109526572012 / (z + 6.0);
  sum = sum + 9.984369578019572e-06 / (z + 7.0);
  sum = sum + 1.5056327351493116e-07 / (z + 8.0);
  const t = z + 7.5;
  const logt = 2.0149030205422647 + sh_log1pf(z / 7.5);
  const logy = 0.91893853320467274 + (z + 0.5 - t / logt) * logt + sh_logf(sum);
  const ax = sh_absf(x);
  if (sh_isinf(ax)) { return @bitcast(f32, @as(u32, 0x7f800000)); }
  if (!reflect) { return logy; }
  // log Gamma(x) = log pi - log|sin(pi x)| - log Gamma(1 - x).
  const frac = ax - math.floor_f32(ax);
  var red = frac;
  if (frac > 0.5) { red = 1.0 - frac; }
  const den = sh_logf(math.sin_f32(3.14159265358979 * red));
  if (!sh_isfin(den)) { return -den; }
  return 1.1447298858494002 - den - logy;
}
fn sh_digammaf(x: f32) f32 {
  // Poles at 0, -1, -2, ...
  if (x <= 0.0 and x == math.floor_f32(x)) { return sh_nan(); }
  const reflect = x < 0.5;
  var z: f32 = x - 1.0;
  if (reflect) { z = -x; }
  var num: f32 = 0.0;
  var den: f32 = 0.99999999999980993;
  var zi: f32 = 0.0;
  zi = z + 1.0;
  num = num - 676.5203681218851 / (zi * zi);
  den = den + 676.5203681218851 / zi;
  zi = z + 2.0;
  num = num - -1259.1392167224028 / (zi * zi);
  den = den - 1259.1392167224028 / zi;
  zi = z + 3.0;
  num = num - 771.3234287776531 / (zi * zi);
  den = den + 771.3234287776531 / zi;
  zi = z + 4.0;
  num = num - -176.6150291621406 / (zi * zi);
  den = den - 176.6150291621406 / zi;
  zi = z + 5.0;
  num = num - 12.507343278686905 / (zi * zi);
  den = den + 12.507343278686905 / zi;
  zi = z + 6.0;
  num = num - -0.13857109526572012 / (zi * zi);
  den = den - 0.13857109526572012 / zi;
  zi = z + 7.0;
  num = num - 9.984369578019572e-06 / (zi * zi);
  den = den + 9.984369578019572e-06 / zi;
  zi = z + 8.0;
  num = num - 1.5056327351493116e-07 / (zi * zi);
  den = den + 1.5056327351493116e-07 / zi;
  const t = z + 7.5;
  const logt = 2.0149030205422647 + sh_log1pf(z / 7.5);
  const y = logt + num / den - 7.0 / t;
  if (!reflect) { return y; }
  // psi(x) = psi(1 - x) - pi / tan(pi x).
  const red = x + sh_absf(math.floor_f32(x + 0.5));
  const pr = 3.14159265358979 * red;
  return y - 3.14159265358979 * math.cos_f32(pr) / math.sin_f32(pr);
}
// Hurwitz zeta(s, q) = sum_k (q + k)^-s: ten terms, then the integral and
// the Bernoulli corrections at a = q + 10.
fn sh_zetaf(s: f32, q: f32) f32 {
  if (s < 1.0 or sh_isnan(s) or sh_isnan(q)) { return sh_nan(); }
  if (q <= 0.0) {
    if (q == math.floor_f32(q)) { return @bitcast(f32, @as(u32, 0x7f800000)); }
    if (sh_nef(s, math.floor_f32(s))) { return sh_nan(); }
  }
  var sum = sh_powf(q, -s);
  var a = q;
  var k: i16 = 0;
  while (k < 9) {
    a = a + 1.0;
    sum = sum + sh_powf(a, -s);
    k = k + 1;
  }
  a = a + 1.0;
  const np = sh_powf(a, -s);
  var total = sum + np * a / (s - 1.0);
  const ia2 = 1.0 / (a * a);
  var h: f32 = 0.0;
  h = (s + 21.0) * (s + 22.0) * ia2 * (-1.3954464685812525e-19 + h);
  h = (s + 19.0) * (s + 20.0) * ia2 * (5.5090028283602295e-18 + h);
  h = (s + 17.0) * (s + 18.0) * ia2 * (-2.174868698558062e-16 + h);
  h = (s + 15.0) * (s + 16.0) * ia2 * (8.586062056277845e-15 + h);
  h = (s + 13.0) * (s + 14.0) * ia2 * (-3.3896802963225827e-13 + h);
  h = (s + 11.0) * (s + 12.0) * ia2 * (1.338253653068468e-11 + h);
  h = (s + 9.0) * (s + 10.0) * ia2 * (-5.284190138687493e-10 + h);
  h = (s + 7.0) * (s + 8.0) * ia2 * (2.08767569878681e-08 + h);
  h = (s + 5.0) * (s + 6.0) * ia2 * (-8.267195767195768e-07 + h);
  h = (s + 3.0) * (s + 4.0) * ia2 * (3.3068783068783064e-05 + h);
  h = (s + 1.0) * (s + 2.0) * ia2 * (-0.001388888888888889 + h);
  total = total + np * (0.5 + s / a * (0.08333333333333333 + h));
  return total;
}
// psi^(n)(x): digamma for n = 0, else (-1)^(n+1) n! zeta(n + 1, x); NaN for
// n not a non-negative integer.
fn sh_polygammaf(n: f32, x: f32) f32 {
  if (sh_isnan(n) or n < 0.0 or sh_nef(n, math.floor_f32(n))) { return sh_nan(); }
  if (n == 0.0) { return sh_digammaf(x); }
  const fact = math.exp_f32(sh_lgammaf(n + 1.0));
  const par = n - 2.0 * math.floor_f32(n * 0.5);
  return (2.0 * par - 1.0) * fact * sh_zetaf(n + 1.0, x);
}
)CSL";

std::string opShort(mlir::Operation *op) {
  llvm::StringRef n = op->getName().getStringRef();
  n.consume_front("stablehlo.");
  return n.str();
}

/// An integer literal in the device word `e` (i32 words hold the low 32 bits,
/// so a ui32 constant becomes its bit pattern).
std::string intLit(ET e, int64_t v) {
  if (e != ET::I64)
    return i32Lit(v);
  if (v == INT64_MIN)
    return "@as(i64, -9223372036854775807 - 1)";
  return "@as(i64, " + std::to_string(v) + ")";
}

/// The value of an integer constant element, as its device word holds it:
/// sign-extended for signed types, zero-extended for ui8 / ui16, the bit
/// pattern for ui32 / ui64.
int64_t intWordValue(NK k, const llvm::APInt &ap) {
  if (k == NK::U8 || k == NK::U16 || k == NK::U32)
    return (int64_t)ap.getZExtValue();
  if (ap.getBitWidth() == 1)
    return (int64_t)ap.getZExtValue();
  return ap.getSExtValue();
}

/// The width in bits of an integer element type held in a device word.
int intWidth(ET e, NK k) {
  switch (k) {
  case NK::I8:
  case NK::U8:
    return 8;
  case NK::I16:
  case NK::U16:
    return 16;
  default:
    break;
  }
  return e == ET::I64 ? 64 : 32;
}

/// The bit pattern of an integer word, zero-extended to i64 (for popcnt /
/// count_leading_zeros, which count only the type's own bits).
std::string bitsAsI64(ET e, NK k, const std::string &x) {
  if (e == ET::I64)
    return x;
  int w = intWidth(e, k);
  std::string m = w == 8 ? "(" + x + " & 0xff)"
                  : w == 16 ? "(" + x + " & 0xffff)" : x;
  return "sh_u32tol(" + m + ")";
}

/// One scalar expression for an elementwise op. `a` are the operand
/// expressions, `aet` their device words, `ret` the result's. The element
/// types (for the narrow and unsigned types) come from the op itself.
bool scalarExpr(mlir::Operation *op, llvm::ArrayRef<std::string> a,
                llvm::ArrayRef<ET> aet, ET ret, std::string &out,
                std::string &err) {
  std::string n = opShort(op);
  llvm::StringRef full = op->getName().getStringRef();
  auto unsupported = [&](const std::string &why) {
    err = "'" + full.str() + "' " + why;
    return false;
  };
  ET t = aet.empty() ? ret : aet[0];
  bool f = t == ET::F32, i32w = t == ET::I32, i64w = t == ET::I64,
       b = t == ET::I1;
  bool i = i32w || i64w;
  NK snk = op->getNumOperands()
               ? nkOf(mlir::getElementTypeOrSelf(op->getOperand(0).getType()))
               : NK::None;
  NK rnk = nkOf(mlir::getElementTypeOrSelf(op->getResult(0).getType()));
  // ui32 / ui64: the word holds the bit pattern, read as unsigned.
  bool uw = isWordUnsigned(snk);
  const char *sfx = i64w ? "l" : "i"; // sh_<op>i (i32) / sh_<op>l (i64)
  auto bin = [&](const char *sym) {
    out = "(" + a[0] + " " + sym + " " + a[1] + ")";
    return true;
  };
  auto call = [&](const std::string &fn) {
    out = fn + "(";
    for (size_t k = 0; k < a.size(); ++k)
      out += (k ? ", " : "") + a[k];
    out += ")";
    return true;
  };
  auto ucast = [&](const std::string &x) {
    return std::string("@bitcast(") + (i64w ? "u64" : "u32") + ", " + x + ")";
  };
  size_t na = a.size();
  auto arity = [&](size_t want) {
    if (na == want)
      return true;
    err = "'" + full.str() + "' expects " + std::to_string(want) +
          " operands";
    return false;
  };

  if (n == "add" || n == "subtract" || n == "multiply" || n == "divide" ||
      n == "remainder" || n == "maximum" || n == "minimum" || n == "power" ||
      n == "atan2" || n == "and" || n == "or" || n == "xor" ||
      n == "shift_left" || n == "shift_right_logical" ||
      n == "shift_right_arithmetic" || n == "chlo.next_after" ||
      n == "chlo.zeta") {
    if (!arity(2))
      return false;
    if (n == "chlo.next_after" || n == "chlo.zeta") {
      if (!f)
        return unsupported("needs float operands");
      return call(n == "chlo.zeta" ? "sh_zetaf" : "sh_nextafterf");
    }
    // Integer add / subtract / multiply wrap in the word; a narrow type is
    // wrapped back to its width afterwards (snapExpr).
    if (n == "add")
      return f || i ? bin("+") : bin("|");
    if (n == "multiply")
      return f || i ? bin("*") : bin("&");
    if (n == "subtract") {
      if (b)
        return unsupported("on i1 is not supported");
      return bin("-");
    }
    if (n == "divide" || n == "remainder") {
      bool div = n == "divide";
      if (f)
        return div ? bin("/") : call("sh_fmodf");
      if (b)
        return unsupported("on i1 is not supported");
      if (uw)
        return call(std::string(div ? "sh_div" : "sh_rem") + "u" +
                    (i64w ? "l" : ""));
      return call(std::string(div ? "sh_div" : "sh_rem") + sfx);
    }
    if (n == "maximum" || n == "minimum") {
      bool mx = n == "maximum";
      if (f)
        return call(mx ? "sh_maxf" : "sh_minf");
      if (b)
        return bin(mx ? "|" : "&");
      std::string lt = uw ? ucast(a[0]) + " < " + ucast(a[1])
                          : a[0] + " < " + a[1];
      out = "(if (" + lt + ") " + (mx ? a[1] : a[0]) + " else " +
            (mx ? a[0] : a[1]) + ")";
      return true;
    }
    if (n == "power") {
      if (f)
        return call("sh_powf");
      return unsupported("on integers is not supported yet");
    }
    if (n == "atan2") {
      if (f)
        return call("sh_atan2f");
      return unsupported("needs a float operand");
    }
    if (n == "and" || n == "or" || n == "xor") {
      if (f)
        return unsupported("needs integer or boolean operands");
      return bin(n == "and" ? "&" : n == "or" ? "|" : "^");
    }
    if (!i)
      return unsupported("is only supported on integers");
    if (n == "shift_left")
      return call(std::string("sh_shl") + sfx);
    // Narrow types live sign- / zero-extended in i32: a logical shift
    // works on the type's bit pattern, an arithmetic one on its signed
    // reading (XLA shifts the bits whatever the signedness).
    int w = intWidth(t, snk);
    std::string mask = w == 8 ? "0xff" : "0xffff";
    if (n == "shift_right_logical") {
      if (w < 32) {
        out = "sh_shrli((" + a[0] + " & " + mask + "), " + a[1] + ")";
        return true;
      }
      return call(std::string("sh_shrl") + sfx);
    }
    if (w < 32) {
      out = "sh_shrai(" + std::string(w == 8 ? "sh_wrapi8(" : "sh_wrapi16(") +
            a[0] + "), " + a[1] + ")";
      return true;
    }
    return call(std::string("sh_shra") + sfx);
  }

  if (n == "negate" || n == "abs" || n == "sign" || n == "not" ||
      n == "exponential" || n == "log" || n == "sqrt" || n == "rsqrt" ||
      n == "sine" || n == "cosine" || n == "tan" || n == "tanh" ||
      n == "logistic" || n == "exponential_minus_one" ||
      n == "log_plus_one" || n == "floor" || n == "ceil" ||
      n == "is_finite" || n == "cbrt" || n == "round_nearest_even" ||
      n == "round_nearest_afz" || n == "popcnt" ||
      n == "count_leading_zeros" || n == "chlo.erf" || n == "chlo.erfc" ||
      n == "chlo.erf_inv" || n == "chlo.asin" || n == "chlo.acos" ||
      n == "chlo.atan" || n == "chlo.sinh" || n == "chlo.cosh" ||
      n == "chlo.asinh" || n == "chlo.acosh" || n == "chlo.atanh" ||
      n == "chlo.tan" || n == "chlo.square" || n == "chlo.conj" ||
      n == "chlo.is_inf" || n == "chlo.is_pos_inf" ||
      n == "chlo.is_neg_inf" || n == "chlo.bessel_i1e") {
    if (!arity(1))
      return false;
    const std::string &x = a[0];
    if (n == "chlo.square") {
      if (b)
        return unsupported("on i1 is not supported");
      out = "(" + x + " * " + x + ")";
      return true;
    }
    if (n == "chlo.conj") {
      out = x; // real element types only (complex is rejected by typeOf)
      return true;
    }
    if (n == "not") {
      if (f)
        return unsupported("needs integer or boolean operands");
      out = b ? "(" + x + " ^ @as(i32, 1))" : "(~" + x + ")";
      return true;
    }
    if (n == "popcnt" || n == "count_leading_zeros") {
      if (!i)
        return unsupported("needs integer operands");
      std::string v = n == "popcnt"
                          ? "sh_popcnt(" + bitsAsI64(t, snk, x) + ")"
                          : "sh_clz(" + bitsAsI64(t, snk, x) + ", " +
                                std::to_string(intWidth(t, snk)) + ")";
      out = i64w ? v : "@as(i32, " + v + ")";
      return true;
    }
    if (n == "negate") {
      if (f)
        out = "(-" + x + ")";
      else if (i)
        out = "(" + intLit(t, 0) + " - " + x + ")";
      else
        return unsupported("on i1 is not supported");
      return true;
    }
    if (n == "abs") {
      if (f)
        return call("sh_absf");
      if (b)
        return unsupported("on i1 is not supported");
      if (isUnsignedInt(snk)) {
        out = x;
        return true;
      }
      return call(std::string("sh_abs") + sfx);
    }
    if (n == "sign") {
      if (f)
        return call("sh_signf");
      if (b)
        return unsupported("on i1 is not supported");
      if (isUnsignedInt(snk)) {
        out = "(if (" + x + " != " + intLit(t, 0) + ") " + intLit(t, 1) +
              " else " + intLit(t, 0) + ")";
        return true;
      }
      return call(std::string("sh_sign") + sfx);
    }
    if (!f)
      return unsupported("needs a float operand");
    if (n == "chlo.is_inf" || n == "chlo.is_pos_inf" ||
        n == "chlo.is_neg_inf") {
      std::string bits = "@bitcast(u32, " + x + ")";
      out = n == "chlo.is_inf"       ? "sh_b(sh_isinf(" + x + "))"
            : n == "chlo.is_pos_inf" ? "sh_b(" + bits + " == 0x7f800000)"
                                     : "sh_b(" + bits + " == 0xff800000)";
      return true;
    }
    static const std::pair<const char *, const char *> kFloatFns[] = {
        {"exponential", "math.exp_f32"},
        {"log", "sh_logf"},
        {"sqrt", "math.sqrt_f32"},
        {"sine", "sh_sinf"},
        {"cosine", "sh_cosf"},
        {"tanh", "sh_tanhf"},
        {"logistic", "sh_logisticf"},
        {"exponential_minus_one", "sh_expm1f"},
        {"log_plus_one", "sh_log1pf"},
        {"floor", "math.floor_f32"},
        {"ceil", "math.ceil_f32"},
        {"cbrt", "sh_cbrtf"},
        {"round_nearest_even", "sh_roundeven"},
        {"round_nearest_afz", "sh_roundafz"},
        {"chlo.erf", "sh_erff"},
        {"chlo.erfc", "sh_erfcf"},
        {"chlo.erf_inv", "sh_erfinvf"},
        {"chlo.bessel_i1e", "sh_besseli1ef"},
        {"chlo.asin", "sh_asinf"},
        {"chlo.acos", "sh_acosf"},
        {"chlo.sinh", "sh_sinhf"},
        {"chlo.cosh", "sh_coshf"},
        {"chlo.asinh", "sh_asinhf"},
        {"chlo.acosh", "sh_acoshf"},
        {"chlo.atanh", "sh_atanhf"}};
    for (const auto &kv : kFloatFns)
      if (n == kv.first)
        return call(kv.second);
    if (n == "rsqrt") {
      out = "(" + f32Lit(1.0f) + " / math.sqrt_f32(" + x + "))";
      return true;
    }
    if (n == "tan" || n == "chlo.tan") {
      out = "(sh_sinf(" + x + ") / sh_cosf(" + x + "))";
      return true;
    }
    if (n == "chlo.atan") {
      out = "sh_atan2f(" + x + ", " + f32Lit(1.0f) + ")";
      return true;
    }
    out = "sh_b(sh_isfin(" + x + "))";
    return true;
  }

  if (n == "compare") {
    if (!arity(2))
      return false;
    std::string dir = enumWord(attrText(getAttr(op, "comparison_direction")),
                               {"EQ", "NE", "GE", "GT", "LE", "LT"});
    if (dir.empty())
      return unsupported("has no recognizable comparison_direction");
    std::string ct = enumWord(attrText(getAttr(op, "compare_type")),
                              {"TOTALORDER", "FLOAT", "SIGNED", "UNSIGNED"});
    if (ct == "TOTALORDER" && !f)
      return unsupported("TOTALORDER comparison of non-float operands");
    if (ct == "FLOAT" && !f)
      return unsupported("FLOAT comparison of non-float operands");
    const char *sym = dir == "EQ"   ? "=="
                      : dir == "NE" ? "!="
                      : dir == "GE" ? ">="
                      : dir == "GT" ? ">"
                      : dir == "LE" ? "<="
                                    : "<";
    std::string x = a[0], y = a[1];
    // An unsigned compare (named, or implied by an unsigned element type).
    // ui8 / ui16 are zero-extended, so only ui32 / ui64 words need it, and
    // SIGNED on them would read the words as signed.
    if (i && ((ct == "UNSIGNED" && !isNarrowInt(snk)) ||
              (ct.empty() && uw))) {
      x = ucast(x);
      y = ucast(y);
    } else if (ct == "UNSIGNED" && isNarrowInt(snk)) {
      const char *m = intWidth(t, snk) == 8 ? " & 0xff)" : " & 0xffff)";
      x = "(" + x + m;
      y = "(" + y + m;
    }
    if (ct == "TOTALORDER") {
      // Integer keys in IEEE totalOrder (-NaN < -inf < ... < -0 < +0 < ...
      // < +inf < +NaN): every comparison, NE included, is then exact.
      out = "sh_b(sh_tokey(" + x + ") " + sym + " sh_tokey(" + y + "))";
      return true;
    }
    if (f && dir == "NE")
      out = "sh_b(sh_nef(" + x + ", " + y + "))";
    else
      out = "sh_b(" + x + " " + sym + " " + y + ")";
    return true;
  }

  if (n == "select") {
    if (!arity(3))
      return false;
    out = "(if (" + a[0] + " != 0) " + a[1] + " else " + a[2] + ")";
    return true;
  }

  if (n == "clamp") {
    if (!arity(3))
      return false;
    ET vt = aet[1];
    NK vnk = nkOf(mlir::getElementTypeOrSelf(op->getOperand(1).getType()));
    if (vt == ET::F32) {
      out = "sh_minf(sh_maxf(" + a[1] + ", " + a[0] + "), " + a[2] + ")";
    } else if (vt == ET::I32 || vt == ET::I64) {
      auto lt = [&](const std::string &p, const std::string &q) {
        if (!isWordUnsigned(vnk))
          return p + " < " + q;
        const char *u = vt == ET::I64 ? "u64" : "u32";
        return std::string("@bitcast(") + u + ", " + p + ") < @bitcast(" + u +
               ", " + q + ")";
      };
      // clamp(lo, x, hi) = min(max(x, lo), hi). When lo > hi (reversed
      // bounds), max(x,lo) >= lo > hi so the result is always hi. Check
      // this first; otherwise the x < lo branch would wrongly return lo.
      out = "(if (" + lt(a[2], a[0]) + ") " + a[2] + " else (if (" +
            lt(a[1], a[0]) + ") " + a[0] + " else (if (" +
            lt(a[2], a[1]) + ") " + a[2] + " else " + a[1] + ")))";
    } else {
      return unsupported("on i1 is not supported");
    }
    return true;
  }

  if (n == "convert") {
    if (!arity(1))
      return false;
    const std::string &x = a[0];
    // The result word is rounded / wrapped to the result type by the caller
    // (snapExpr), so each case only produces the value in the result word.
    if (ret == ET::I1) {
      if (t == ET::F32)
        out = "sh_b(sh_nef(" + x + ", " + f32Lit(0.0f) + "))";
      else if (t == ET::I1)
        out = x;
      else
        out = "sh_b(" + x + " != " + intLit(t, 0) + ")";
      return true;
    }
    if (ret == ET::F32) {
      // A float or integer value, rounded to f32 (a narrow float result is
      // rounded again by snapExpr: integers go through f32, as XLA's
      // convert does).
      if (t == ET::F32 || t == ET::I1)
        out = t == ET::F32 ? x : "@as(f32, " + x + ")";
      else if (snk == NK::U32)
        out = "sh_u32tof(" + x + ")";
      else if (snk == NK::U64)
        out = "sh_u64tof(" + x + ")";
      else
        out = "@as(f32, " + x + ")";
      return true;
    }
    // Integer results.
    if (t == ET::F32) {
      // Truncated toward zero and saturated to the result type, NaN to 0
      // (XLA's float -> integer convert).
      switch (rnk) {
      case NK::I8:
        out = "sh_f2isat(" + x + ", -128.0, 127.0)";
        return true;
      case NK::U8:
        out = "sh_f2isat(" + x + ", 0.0, 255.0)";
        return true;
      case NK::I16:
        out = "sh_f2isat(" + x + ", -32768.0, 32767.0)";
        return true;
      case NK::U16:
        out = "sh_f2isat(" + x + ", 0.0, 65535.0)";
        return true;
      case NK::U32:
        out = "sh_f2u32(" + x + ")";
        return true;
      case NK::U64:
        out = "sh_f2ul(" + x + ")";
        return true;
      default:
        out = ret == ET::I64 ? "sh_f2l(" + x + ")" : "sh_f2i(" + x + ")";
        return true;
      }
    }
    if (ret == ET::I64) {
      if (t == ET::I64)
        out = x;
      else if (snk == NK::U32)
        out = "sh_u32tol(" + x + ")";
      else
        out = "@as(i64, " + x + ")"; // sign- / zero-extended already
      return true;
    }
    // An i32-word result: the low 32 bits (wrapped by snapExpr if narrow).
    out = t == ET::I64 ? "sh_lo32(" + x + ")" : x;
    return true;
  }

  if (n == "bitcast_convert") {
    if (!arity(1))
      return false;
    // f64 is held as f32 on the device: its bits are not there to reinterpret.
    for (mlir::Type ty : {op->getOperand(0).getType(), op->getResult(0).getType()})
      if (mlir::getElementTypeOrSelf(ty).isF64())
        return unsupported("of f64 is not supported (the device computes f64 "
                           "in f32)");
    mlir::Type se = mlir::getElementTypeOrSelf(op->getOperand(0).getType());
    mlir::Type re = mlir::getElementTypeOrSelf(op->getResult(0).getType());
    unsigned sw = se.getIntOrFloatBitWidth(), rw = re.getIntOrFloatBitWidth();
    if (sw != rw)
      return unsupported("between these element types is not supported");
    if (sw == 8 || sw == 16) {
      // Through the type's bit pattern in an i32 word.
      std::string bits;
      switch (snk) {
      case NK::I8:
        bits = "(" + a[0] + " & 0xff)";
        break;
      case NK::I16:
        bits = "(" + a[0] + " & 0xffff)";
        break;
      case NK::U8:
      case NK::U16:
        bits = a[0];
        break;
      case NK::F8E4M3FN:
        bits = "sh_enc_e4m3(" + a[0] + ")";
        break;
      case NK::F8E5M2:
        bits = "(sh_enc_f16(" + a[0] + ") >> 8)";
        break;
      case NK::F16:
        bits = "sh_enc_f16(" + a[0] + ")";
        break;
      case NK::BF16:
        bits = "sh_enc_bf16(" + a[0] + ")";
        break;
      default:
        return unsupported("between these element types is not supported");
      }
      switch (rnk) {
      case NK::I8:
      case NK::I16:
      case NK::U8:
      case NK::U16:
        out = bits; // wrapped by snapExpr
        return true;
      case NK::F8E4M3FN:
        out = "sh_dec_e4m3(" + bits + ")";
        return true;
      case NK::F8E5M2:
        out = "sh_dec_f16(" + bits + " << 8)";
        return true;
      case NK::F16:
        out = "sh_dec_f16(" + bits + ")";
        return true;
      case NK::BF16:
        out = "@bitcast(f32, @bitcast(u32, " + bits + ") << 16)";
        return true;
      default:
        return unsupported("between these element types is not supported");
      }
    }
    if (t == ret)
      out = a[0]; // i32 <-> ui32, i64 <-> ui64
    else if (t == ET::F32 && ret == ET::I32)
      out = "@bitcast(i32, " + a[0] + ")";
    else if (t == ET::I32 && ret == ET::F32)
      out = "@bitcast(f32, " + a[0] + ")";
    else
      return unsupported("between these element types is not supported");
    return true;
  }

  if (n == "chlo.lgamma" || n == "chlo.digamma" || n == "chlo.polygamma") {
    if (!arity(n == "chlo.polygamma" ? 2 : 1))
      return false;
    if (!f)
      return unsupported("needs float operands");
    return call(n == "chlo.lgamma"    ? "sh_lgammaf"
                : n == "chlo.digamma" ? "sh_digammaf"
                                      : "sh_polygammaf");
  }

  err = "op '" + full.str() + "' is not supported by the generic lowering";
  return false;
}

/// The chlo ops lowered as elementwise scalar code.
bool isChloElementwise(llvm::StringRef name) {
  static const char *kChlo[] = {
      "chlo.lgamma", "chlo.digamma", "chlo.polygamma", "chlo.erf",
      "chlo.erfc", "chlo.erf_inv", "chlo.bessel_i1e", "chlo.asin",
      "chlo.acos", "chlo.atan",
      "chlo.sinh", "chlo.cosh", "chlo.asinh", "chlo.acosh", "chlo.atanh",
      "chlo.tan", "chlo.square", "chlo.conj", "chlo.is_inf",
      "chlo.is_pos_inf", "chlo.is_neg_inf", "chlo.next_after", "chlo.zeta"};
  for (const char *k : kChlo)
    if (name == k)
      return true;
  return false;
}

bool isElementwise(llvm::StringRef name) {
  static const char *kNames[] = {
      "add", "subtract", "multiply", "divide", "remainder", "maximum",
      "minimum", "power", "atan2", "and", "or", "xor", "shift_left",
      "shift_right_logical", "shift_right_arithmetic", "negate", "abs",
      "sign", "not", "exponential", "log", "sqrt", "rsqrt", "sine",
      "cosine", "tan", "tanh", "logistic", "exponential_minus_one",
      "log_plus_one", "floor", "ceil", "is_finite", "compare", "select",
      "clamp", "convert", "bitcast_convert", "cbrt", "round_nearest_even",
      "round_nearest_afz", "popcnt", "count_leading_zeros"};
  if (isChloElementwise(name))
    return true;
  if (!name.consume_front("stablehlo."))
    return false;
  for (const char *k : kNames)
    if (name == k)
      return true;
  return false;
}

/// A value on the PE: a scalar expression (a splat — every element equal), a
/// flat row-major buffer, or a strided view of another value's buffer.
///
/// A view (broadcast_in_dim, transpose, slice, or a reshape of a contiguous
/// view) reads element (i0, i1, ...) at `p[voff + i0*vst[0] + i1*vst[1] +
/// ...]` and owns no storage: it holds a reference on the buffer it reads, so
/// nothing reuses or updates that buffer in place while the view is alive.
/// Views are never written.
struct VX;
struct PV {
  TT t;
  bool splat = false;
  std::string s; // splat: scalar expression
  std::string p; // buffer: array / pointer name
  int buf = -1;  // pool buffer backing it (-1: input or none)
  bool view = false;        // a strided view of `p`
  std::vector<int64_t> vst; // view: per-dimension strides
  int64_t voff = 0;         // view: element offset into `p`
  /// View: a further, symbolic element offset (a comptime name: an SPMD
  /// rank's block of a value every rank holds whole, DESIGN.md §3.5).
  std::string vx;
  /// A virtual value (SPMD groups): no storage, each element computed where
  /// it is read from replicated values, iotas and splats (DESIGN.md §3.5).
  /// `goff`: per-dimension global offset of the frame it is read in.
  std::shared_ptr<VX> vexpr;
  std::vector<std::string> goff;
};

/// A virtual value's recipe, evaluated at global indices.
struct VX {
  enum Kind { Iota, Op, Map } kind = Op;
  mlir::Operation *op = nullptr; // Op: the elementwise op
  std::vector<PV> args;          // Op: its operands; Map: the one operand
  int64_t dim = 0;               // Iota: the dimension
  /// Map: operand index d = mc[d] + ma[d] * g[mj[d]] (mj[d] < 0: mc[d]).
  std::vector<int64_t> mj, ma, mc;
};

bool isVirtual(const PV &v) { return !v.splat && v.vexpr != nullptr; }
bool isView(const PV &v) { return !v.splat && v.view; }
/// Logical strides of a value's elements in its array.
std::vector<int64_t> stridesOf(const std::vector<int64_t> &shape);
std::vector<int64_t> viewStrides(const PV &v) {
  return isView(v) ? v.vst : stridesOf(v.t.shape);
}
/// A view laid out exactly like a row-major buffer (possibly at an offset):
/// flat indexing still works.
bool isContiguous(const PV &v) {
  if (isVirtual(v))
    return false;
  if (!isView(v))
    return true;
  if (!v.vx.empty())
    return false;
  auto rm = stridesOf(v.t.shape);
  for (size_t d = 0; d < rm.size(); ++d)
    if (v.t.shape[d] != 1 && v.vst[d] != rm[d])
      return false;
  return true;
}
/// The value is a plain buffer starting at element 0 of `p` (writable when
/// it owns `p`).
bool isPlain(const PV &v) {
  return !v.splat && !isView(v) && !isVirtual(v);
}

/// A dense (non-splat) constant hoisted into a host input.
struct Capture {
  mlir::Operation *op;
  unsigned idx;
  TT t;
  mlir::Attribute value; // as the device's words (f64 narrowed to f32)
};

/// Where a value lives in an SPMD group (DESIGN.md §3.5): a block
/// distribution over the group's ranks. A rank's number is read as mixed-
/// radix digits, the first most significant; digit k ranges over cnt
/// values and selects block `digit * blk` .. `+ blk` of dimension `dim`
/// (ranks from ranks() on hold nothing). A digit with dim -1 selects
/// nothing: every rank along it holds the same blocks (replication); -2 is
/// the same but marks a partial result, one term of a sum (or other
/// reduction) over the ranks along it (only between an op and its combine).
/// No dimension digit at all: every rank holds the whole value.
struct Plc {
  struct Dg {
    int64_t dim, blk, cnt;
  };
  std::vector<Dg> dg;
  bool rep() const {
    for (const Dg &d : dg)
      if (d.dim >= 0)
        return false;
    return true;
  }
  int64_t ranks() const {
    int64_t r = 1;
    for (const Dg &d : dg)
      r *= d.cnt;
    return r;
  }
  int find(int64_t dim) const {
    for (size_t k = 0; k < dg.size(); ++k)
      if (dg[k].dim == dim)
        return (int)k;
    return -1;
  }
  /// The rank-number stride of digit k.
  int64_t place(size_t k) const {
    int64_t r = 1;
    for (size_t j = k + 1; j < dg.size(); ++j)
      r *= dg[j].cnt;
    return r;
  }
  void norm() {
    if (rep())
      dg.clear();
  }
};
bool samePlc(Plc a, Plc b) {
  a.norm();
  b.norm();
  if (a.dg.size() != b.dg.size())
    return false;
  for (size_t k = 0; k < a.dg.size(); ++k)
    if (a.dg[k].dim != b.dg[k].dim || a.dg[k].cnt != b.dg[k].cnt ||
        (a.dg[k].dim >= 0 && a.dg[k].blk != b.dg[k].blk))
      return false;
  return true;
}

/// `to` splits like `from` and further along some digit `from` holds
/// whole (replicated): a rank's block of `to` is part of its block of
/// `from`, so moving from one to the other is a local view.
bool refines(Plc from, Plc to) {
  from.norm();
  to.norm();
  if (from.dg.empty() || from.dg.size() != to.dg.size() || samePlc(from, to))
    return false;
  for (size_t k = 0; k < from.dg.size(); ++k) {
    const Plc::Dg &c = from.dg[k], &t = to.dg[k];
    if (c.cnt != t.cnt)
      return false;
    if (c.dim == t.dim && (c.dim < 0 || c.blk == t.blk))
      continue;
    if (c.dim == -1 && t.dim >= 0 && from.find(t.dim) < 0)
      continue;
    return false;
  }
  return true;
}

/// Program-wide state: inputs, captured constants.
struct ProgramState {
  unsigned numArgs = 0;
  std::vector<TT> argTypes;
  std::vector<Capture> captures;
  llvm::DenseMap<mlir::Operation *, unsigned> captureIdx;
};

/// gather / scatter / dynamic slice indices: any integer type (i1 is not).
bool isIndex(const TT &t) { return t.et == ET::I32 || t.et == ET::I64; }
/// An i32 start index clamped into [0, hi] (the spec's clamping), read from
/// any integer index type: signed values as they are, ui32 / ui64 words as
/// unsigned, so an index past 2^31 clamps to `hi` instead of 0.
std::string clampIdx(const TT &t, const std::string &x, int64_t hi) {
  std::string h = ", " + i32Lit(hi) + ")";
  if (t.et == ET::I64)
    return (t.nk == NK::U64 ? "sh_clampul(" : "sh_clampl(") + x + h;
  if (t.nk == NK::U32)
    return "sh_clampu(" + x + h;
  return "sh_clampi(" + x + h;
}

/// Generates the CSL for one PE (one function result).
class PeGen {
public:
  PeGen(ProgramState &ps, int grp = 1) : ps(ps), grp(grp) {}

  /// `extra`: further results computed by the same region (an SPMD group
  /// shared by several results), each into its own output array.
  bool run(mlir::Block &body, mlir::Value result, std::string &err,
           llvm::ArrayRef<mlir::Value> extra = {});
  /// The extra results' local types, placements and global types (SPMD).
  std::vector<TT> extraT, extraGT;
  std::vector<Plc> extraPlc;

  std::string decls, code;
  /// Kernel operands: the host-input index (`in<idx>`) behind each
  /// `@@IN<k>@@` placeholder.
  std::vector<unsigned> operandIdx;
  TT outT;
  int64_t dataBytes = 0;
  /// Statement lines of the region (comments and blank lines excluded):
  /// cslc emits about 30 bytes of PE code per line once loops stay rolled.
  int64_t codeLines() const {
    int64_t lines = 0;
    llvm::StringRef rest(code);
    while (!rest.empty()) {
      auto pr = rest.split('\n');
      llvm::StringRef l = pr.first.trim();
      if (!l.empty() && !l.starts_with("//"))
        ++lines;
      rest = pr.second;
    }
    return lines;
  }

private:
  struct Buf {
    ET word; // F32, I32 (also i1) or I64
    int64_t cap;
    int refs;
  };
  static ET wordOf(ET e) { return e == ET::I1 ? ET::I32 : e; }
  ProgramState &ps;
  std::vector<Buf> bufs;
  llvm::DenseMap<mlir::Value, PV> vals;
  int tmp = 0;
  std::string err_;

  bool fail(const std::string &m) {
    err_ = m;
    return false;
  }
  std::string bufName(int id) {
    return "gb@@PE@@_" + std::to_string(id);
  }
  std::string fresh(const char *p) { return p + std::to_string(tmp++); }

  int alloc(ET et, int64_t n) {
    ET word = wordOf(et);
    int best = -1;
    for (int k = 0; k < (int)bufs.size(); ++k) {
      if (bufs[k].refs || bufs[k].word != word)
        continue;
      if (best < 0) {
        best = k;
        continue;
      }
      int64_t cb = bufs[best].cap, ck = bufs[k].cap;
      bool bFits = cb >= n, kFits = ck >= n;
      if ((kFits && (!bFits || ck < cb)) || (!kFits && !bFits && ck > cb))
        best = k;
    }
    // A small value does not take a free buffer many times its size (a
    // bigger value would then have to grow another one).
    if (grp > 1 && best >= 0 && bufs[best].cap > 4 * n && n < 1024)
      best = -1;
    if (best < 0) {
      bufs.push_back({word, n, 0});
      best = (int)bufs.size() - 1;
    }
    bufs[best].cap = std::max(bufs[best].cap, n);
    bufs[best].refs = 1;
    return best;
  }
  void release(const PV &v) {
    if (isVirtual(v)) {
      for (const PV &a : v.vexpr->args)
        release(a);
      return;
    }
    if (v.buf >= 0 && bufs[v.buf].refs > 0)
      --bufs[v.buf].refs;
  }
  /// One more reference on every buffer `v` reads.
  void retain(const PV &v) {
    if (isVirtual(v)) {
      for (const PV &a : v.vexpr->args)
        retain(a);
      return;
    }
    if (!v.splat && v.buf >= 0)
      ++bufs[v.buf].refs;
  }
  /// `v` reads array `p` (directly or as a virtual value's operand).
  static bool readsArray(const PV &v, const std::string &p) {
    if (v.splat)
      return false;
    if (isVirtual(v)) {
      for (const PV &a : v.vexpr->args)
        if (readsArray(a, p))
          return true;
      return false;
    }
    return v.p == p;
  }
  PV newBuf(const TT &t) {
    PV v;
    v.t = t;
    v.buf = alloc(t.et, t.n);
    v.p = bufName(v.buf);
    return v;
  }
  /// Set when a strided view reaches flat indexing: lowerSeq turns it into
  /// a loud error rather than letting a wrong index through.
  bool viewMisuse = false;
  /// Element access at a flat (row-major) index expression.
  std::string at(const PV &v, const std::string &idx) {
    if (v.splat)
      return v.s;
    if (isView(v)) {
      if (!isContiguous(v)) {
        viewMisuse = true;
        return "<strided view>";
      }
      if (v.t.n == 1)
        return v.p + "[" + std::to_string(v.voff) + "]";
      return v.p + "[" + (v.voff ? idx + " + " + std::to_string(v.voff)
                                 : idx) + "]";
    }
    if (v.t.n == 1)
      return v.p + "[0]";
    return v.p + "[" + idx + "]";
  }
  /// Element access at a multi-index (one expression per dimension, "0" for
  /// a fixed zero); works for every kind of value.
  std::string atv(const PV &v, const std::vector<std::string> &iv) {
    if (v.splat)
      return v.s;
    if (isVirtual(v))
      return evalVirtual(v, iv);
    if (!isView(v))
      return at(v, linear(iv, stridesOf(v.t.shape)));
    std::string l = linear(iv, v.vst);
    if (v.voff)
      l = l == "0" ? std::to_string(v.voff)
                   : l + " + " + std::to_string(v.voff);
    if (!v.vx.empty())
      l = l == "0" ? v.vx : l + " + " + v.vx;
    return v.p + "[" + l + "]";
  }
  /// A virtual value's element at local indices `iv` of the frame it is
  /// read in (its global indices: iv + goff).
  std::string evalVirtual(const PV &v, const std::vector<std::string> &iv) {
    std::vector<std::string> g = iv;
    for (size_t d = 0; d < g.size() && d < v.goff.size(); ++d)
      if (!v.goff[d].empty())
        g[d] = g[d] == "0" ? v.goff[d] : "(" + g[d] + " + " + v.goff[d] + ")";
    return evalVX(*v.vexpr, v.t, g);
  }
  std::string evalVX(const VX &x, const TT &t,
                     const std::vector<std::string> &g);
  /// A view of `in` (any kind but virtual) with logical type `t`.
  static std::vector<std::string> zerosIdx(const PV &v) {
    return std::vector<std::string>(v.t.shape.size(), "0");
  }
  PV viewOf(const PV &in, const TT &t, std::vector<int64_t> vst,
            int64_t voff) {
    PV v;
    v.t = t;
    v.p = in.p;
    v.buf = in.buf;
    v.view = true;
    v.vst = std::move(vst);
    v.voff = voff;
    v.vx = in.splat ? std::string() : in.vx;
    if (v.buf >= 0)
      ++bufs[v.buf].refs;
    return v;
  }
  /// Copy `src` (any kind) into the plain buffer `dst` (same element count).
  void copyAll(const PV &dst, const PV &src, const std::string &ind) {
    if (dst.t.n == 1 && !symExt(dst.t)) {
      code += ind + dst.p + "[0] = " + atv(src, zerosIdx(src)) + ";\n";
      return;
    }
    if (!isContiguous(src) || symExt(src.t)) {
      auto rm = stridesOf(src.t.shape);
      nest(src.t.shape, ind,
           [&](const std::vector<std::string> &iv, const std::string &in2) {
             code += in2 + sto(dst.p, linear(iv, rm)) + " = " + atv(src, iv) +
                     ";\n";
           }, &src.t.sx);
      return;
    }
    code += ind + forRange(dst.t.n) + " |xe| {\n" + ind + "  " +
            sto(dst.p, "xe") + " = " + at(src, "xe") + ";\n" + ind + "}\n";
  }
  /// Bind a scalar expression to a fresh local and return it as a splat.
  /// A `var`, not a `const`: cslc folds expressions over comptime-known
  /// operands and rejects an integer overflow there, while StableHLO
  /// integer arithmetic wraps — runtime operands keep the wrapping.
  PV splatOf(const TT &t, const std::string &expr, const std::string &ind) {
    PV v;
    v.t = t;
    v.splat = true;
    v.s = fresh("xs");
    code += ind + "var " + v.s + ": " + cslTy(t.et) + " = " + expr + ";\n";
    return v;
  }

  /// Nested loops over `shape`; `inner` receives one index expression per
  /// dimension ("0" for an extent-1 dimension, which gets no loop).
  /// `sx`: symbolic loop extents (TT::sx) of an SPMD block, by dimension.
  void nest(const std::vector<int64_t> &shape, const std::string &ind,
            const std::function<void(const std::vector<std::string> &,
                                     const std::string &)> &inner,
            const std::vector<std::string> *sx = nullptr) {
    std::vector<std::string> ivs;
    std::string cur = ind;
    int opened = 0;
    for (size_t k = 0; k < shape.size(); ++k) {
      int64_t d = shape[k];
      bool sym = sx && k < sx->size() && !(*sx)[k].empty();
      if (d == 1 && !sym) {
        ivs.push_back("0");
        continue;
      }
      std::string iv = fresh("xi");
      code += cur + (sym ? std::string("for (@range(") + ixT() + ", " +
                               (*sx)[k] + " + " + zT() + "))"
                         : forRange(d)) +
              " |" + iv + "| {\n";
      cur += "  ";
      ivs.push_back(iv);
      ++opened;
    }
    inner(ivs, cur);
    for (int k = opened; k > 0; --k) {
      cur.resize(cur.size() - 2);
      code += cur + "}\n";
    }
  }
  static std::string linear(const std::vector<std::string> &terms,
                            const std::vector<int64_t> &strides) {
    std::string s;
    for (size_t d = 0; d < terms.size(); ++d) {
      if (terms[d] == "0" || strides[d] == 0)
        continue;
      if (!s.empty())
        s += " + ";
      s += strides[d] == 1 ? terms[d]
                           : terms[d] + "*" + std::to_string(strides[d]);
    }
    return s.empty() ? "0" : s;
  }

  /// The value's type: in an SPMD group, its local block (DESIGN.md §3.5);
  /// `global`: the whole tensor's.
  bool typeOf(mlir::Value v, TT &t, bool global = false) {
    auto rt = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
    if (!rt || !rt.hasStaticShape())
      return fail("value of type " + typeStr(v.getType()) +
                  " is not a static-shape ranked tensor");
    auto e = etOf(rt.getElementType());
    if (!e)
      return fail("element type " + typeStr(rt.getElementType()) +
                  " is not supported (the generic lowering handles " +
                  kSupportedTypes + ")");
    t = TT();
    t.src = v;
    t.et = *e;
    t.nk = nkOf(rt.getElementType());
    t.shape.assign(rt.getShape().begin(), rt.getShape().end());
    t.n = 1;
    for (int64_t d : t.shape)
      t.n *= d;
    if (t.n == 0)
      return fail("zero-element tensor " + typeStr(v.getType()) +
                  " is not supported");
    if (grp > 1) {
      if (global)
        return true;
      auto it = plcs.find(v);
      if (it != plcs.end())
        t = localTT(t, it->second);
    }
    // Loop counters and flat indices are i16, or i32 on a PE whose cone
    // needs them (forRange, run). (In an SPMD group every array is a
    // rank's block or a small replicated value; virtual values have none.)
    if (grp == 1 && t.n > (gWideIdx ? (int64_t)INT32_MAX : (int64_t)32767))
      return fail("tensor " + typeStr(v.getType()) +
                  " has more elements than one PE can index (2^" +
                  (gWideIdx ? "31" : "15") +
                  " - 1); the generic lowering keeps each result's "
                  "computation on a single PE");
    return true;
  }

  bool lowerOp(mlir::Operation *op, const std::string &ind,
               llvm::DenseSet<mlir::Value> &dying);
  bool regionScalar(mlir::Region &r, llvm::ArrayRef<std::string> args,
                    std::vector<std::string> &results, const std::string &ind);
  unsigned inputOperand(unsigned hostIdx, ET et, const std::string &ind,
                        std::string &ptr);
  /// A host-input array (an argument or captured constant, the host
  /// refills it before every run) that no value other than `v` still alive
  /// reads: `v`'s last reader may overwrite it.
  /// A dense constant inside a while body is the same array on every
  /// iteration, so it is never free: overwriting it would change what the
  /// next iteration reads.
  bool inputFree(mlir::Value v) {
    mlir::Operation *d = v.getDefiningOp();
    if (d && d->getName().getStringRef() == "stablehlo.constant")
      for (mlir::Operation *p = d->getParentOp(); p; p = p->getParentOp())
        if (p->getName().getStringRef() == "stablehlo.while")
          return false;
    const PV &src = vals[v];
    for (auto &kv : vals)
      if (kv.first != v && readsArray(kv.second, src.p) &&
          !deadVals.contains(kv.first))
        return false;
    return true;
  }
  PV resultFrom(const PV &src, mlir::Value srcVal, mlir::Operation *op,
                const TT &t, const std::string &ind,
                llvm::DenseSet<mlir::Value> &dying);
  bool lowerGather(mlir::Operation *op, const std::string &ind);
  bool lowerScatter(mlir::Operation *op, const std::string &ind,
                    llvm::DenseSet<mlir::Value> &dying);
  bool lowerDynamicSlice(mlir::Operation *op, const std::string &ind,
                         llvm::DenseSet<mlir::Value> &dying);
  bool lowerCholesky(mlir::Operation *op, const std::string &ind);
  bool lowerTriangularSolve(mlir::Operation *op, const std::string &ind,
                            llvm::DenseSet<mlir::Value> &dying);
  bool lowerSort(mlir::Operation *op, const std::string &ind,
                 llvm::DenseSet<mlir::Value> &dying);
  bool lowerReduceWindow(mlir::Operation *op, const std::string &ind);
  bool lowerTopK(mlir::Operation *op, const std::string &ind);
  bool lowerUnpackBitcast(mlir::Operation *op, const std::string &ind);
  bool snapResults(mlir::Operation *op, const std::string &ind);
  bool lowerConvolution(mlir::Operation *op, const std::string &ind);
  llvm::DenseMap<unsigned, std::string> inputPtr;
  /// The function result this PE computes.
  mlir::Value finalResult;
  /// Region header (host-input pointers), emitted before `code`.
  std::string hdr;
  /// Values past their last use. An in-place update may take over an array
  /// only when every other value sharing it is dead.
  llvm::DenseSet<mlir::Value> deadVals;
  bool lowerSeq(llvm::ArrayRef<mlir::Operation *> ops, const std::string &ind,
                const llvm::DenseSet<mlir::Value> &keep,
                const llvm::DenseSet<mlir::Value> *owned);
  bool lowerWhile(mlir::Operation *op, const std::string &ind,
                  llvm::DenseSet<mlir::Value> &dying);
  bool lowerBranches(mlir::Operation *op, const std::string &ind);
  void copyInto(const PV &dst, const PV &src, const std::string &ind);

  // ---- SPMD groups (DESIGN.md §3.5) ----
public:
  /// Ranks of the group this PE region runs on (1: one PE, the lowering
  /// of §3.4 unchanged).
  int grp = 1;
  /// Placement and global type of every host input the region reads (by
  /// host index) and of its result: the composer's spmd_in / spmd_out.
  std::map<unsigned, Plc> inPlc;
  std::map<unsigned, TT> inGT;
  Plc outPlc;
  TT outGT;

private:
  llvm::DenseMap<mlir::Value, Plc> plcs;
  /// The program's split axes (DESIGN.md §3.5): classes of dimensions that
  /// ops tie together (an elementwise op's operands and result, a dot's
  /// batch dimensions, a loop's carried values, ...), the heaviest of which
  /// every value is split along.
  struct Axis {
    int cls;
    int64_t blk, cnt;
  };
  std::vector<Axis> axes;
  std::map<std::pair<const void *, int64_t>, int> axisKey;
  /// A dimension a reshape merges from (or splits into) others: its
  /// components, outermost first.
  std::map<std::pair<const void *, int64_t>,
           std::vector<std::pair<const void *, int64_t>>>
      axisComp;
  std::vector<int> axisPar;
  int findAxis(int a) {
    while (axisPar[a] != a)
      a = axisPar[a] = axisPar[axisPar[a]];
    return a;
  }
  void axisAnalysis(llvm::ArrayRef<mlir::Operation *> ops);
  /// Host inputs (arguments, captured constants) too big to hold whole on
  /// every rank whose split is not decided yet: the first op that reads
  /// one picks it (the host then delivers each rank its block).
  llvm::DenseSet<mlir::Value> unplaced;
  llvm::DenseMap<mlir::Value, unsigned> hostIdxOf;
  std::map<std::string, std::string> symNames;
  /// Module-scope declarations of the rank-dependent names, and the code
  /// that sets them at the start of the stage.
  std::string symDecls, symInit;
  bool gtype(mlir::Value v, TT &t);
  Plc plcOf(mlir::Value v) {
    auto it = plcs.find(v);
    return it == plcs.end() ? Plc() : it->second;
  }
  void setPlc(mlir::Value v, Plc p) {
    p.norm();
    if (p.dg.empty())
      plcs.erase(v);
    else
      plcs[v] = p;
  }
  TT localTT(const TT &g, const Plc &p);
  std::string symDecl(const std::string &key, const std::string &type,
                      const std::string &expr);
  std::string digitSym(const Plc &p, size_t k);
  std::string offSym(const Plc &p, size_t k);
  std::string extSym(const Plc &p, size_t k, int64_t ext);
  Plc fresh(const TT &g, const std::vector<bool> *allowed = nullptr);
  bool smallT(const TT &g) const;
  bool weak(const Plc &p, const TT &g) const;
  void adopt(mlir::Value v, const Plc &p);
  void ensurePlaced(mlir::Value v);
  PV localView(const PV &pv, const TT &g, const Plc &target);
  PV frameOf(mlir::Value v, const Plc &target, const std::string &ind,
             std::vector<PV> &temps);
  PV frameOfPV(const PV &pv, const TT &g, const Plc &cur, const Plc &target,
               const std::string &ind, std::vector<PV> &temps);
  PV contiguous(const PV &pv, const std::string &ind,
                std::vector<PV> &temps);
  std::string ptrOf(const PV &v) const {
    return v.buf >= 0 ? "&" + v.p : v.p;
  }
  void rotate(const PV &src, const Plc &sp, const std::vector<int64_t> &sext,
              const PV &dst, const Plc &dp, const std::vector<int64_t> &dext,
              const std::vector<int64_t> &shift,
              const std::function<std::string(const std::string &,
                                              const std::string &)> &comb,
              const std::string &ind, int kind = -1);
  /// rotate() through the region's sh_rot helper (one call instead of the
  /// inline loops); false when the shape or combine does not suit it.
  bool rotateCall(const PV &src, const Plc &sp,
                  const std::vector<int64_t> &sext, const PV &dst,
                  const Plc &dp, const std::vector<int64_t> &dext,
                  const std::vector<int64_t> &shift, int kind,
                  const std::string &ind,
                  const std::vector<std::string> &rtShift = {});
  bool needRot = false;
  /// Some round loop is segmented: the region declares sh_seg.
  bool needSeg = false;
  bool combineChain(const PV &part, const Plc &pp, const PV &acc,
                    const std::function<std::string(const std::string &,
                                                    const std::string &)>
                        &comb,
                    const std::string &ind);
  /// The rotations' staging buffer (one round's block; rotations never
  /// overlap, so one buffer serves them all), and typed views of it.
  int64_t stgWords = 0;
  /// The pipelined rotations' FIFO (xgq: the biggest block they send).
  int64_t fifoWords = 0;
  int rotCalls = 0;
  PV staging(const TT &t) {
    stgWords = std::max(stgWords, t.n * elemWords(t.et));
    PV v;
    v.t = t;
    ET w = wordOf(t.et);
    v.p = std::string("xgs") + (w == ET::F32 ? "f" : w == ET::I64 ? "l" : "i") +
          "@@PE@@";
    return v;
  }

public:
  /// PE code bytes beyond the per-line estimate: the sh_rot helper,
  /// measured 2512..3180 bytes (tools/pe_size/rot_sizes.py reads the
  /// sh_rot symbol's size in the compiled ELFs of the calibrate_spmd.py
  /// regions, SDK 2.10.0 wse3; sh_dig, sh_inc, sh_skip, sh_seg and the
  /// pipelined sh_ag_* inline into it). Rotations need rank digits, so
  /// needRot never holds on a one-PE region (0 of the 456 dumped one-PE
  /// regions emit rot code): the one-PE branch of bounds() carries this
  /// as a defensive bound only.
  int64_t extraCodeBytes() const { return needRot ? 3200 : 0; }

private:
  struct Bind {
    mlir::Value v;
    PV old;
    bool wasDying;
  };
  void bindOperand(mlir::Operation *op, unsigned k, const Plc &target,
                   const std::string &ind, llvm::DenseSet<mlir::Value> &dying,
                   std::vector<Bind> &binds, std::vector<PV> &temps);
  void unbind(std::vector<Bind> &binds, std::vector<PV> &temps,
              llvm::DenseSet<mlir::Value> &dying);
  bool lowerOpSpmd(mlir::Operation *op, const std::string &ind,
                   llvm::DenseSet<mlir::Value> &dying);
  bool lowerOpLocal(mlir::Operation *op, const std::string &ind,
                    llvm::DenseSet<mlir::Value> &dying);
  bool spmdElementwise(mlir::Operation *op, const std::string &ind,
                       llvm::DenseSet<mlir::Value> &dying);
  bool spmdView(mlir::Operation *op, const std::string &ind,
                llvm::DenseSet<mlir::Value> &dying);
  bool spmdDot(mlir::Operation *op, const std::string &ind,
               llvm::DenseSet<mlir::Value> &dying);
  /// Segment size for rounds from placement sp into dp: the place of the
  /// last of their shared leading digits (same dimension and block and
  /// not in `moving`, or replicating in both); 0 when none.
  int64_t segPrefix(const Plc &sp, const Plc &dp,
                    const std::vector<bool> &moving) const;
  /// Opens the loop over the rounds of `nsrc` source ranks, confined to
  /// the rank's segment when seg > 0; sets the round's rank variable `q`
  /// and the extra grp_bcast_seg arguments (empty for grp_bcast).
  void openRounds(int64_t seg, int64_t nsrc, const std::string &ind,
                  std::string &q, std::string &segArgs);
  bool spmdDotStream(mlir::Operation *op, const Plc &po, bool streamLhs,
                     const std::string &ind,
                     llvm::DenseSet<mlir::Value> &dying, bool &handled);
  bool spmdReduce(mlir::Operation *op, const std::string &ind,
                  llvm::DenseSet<mlir::Value> &dying);
  bool spmdWindowPull(mlir::Operation *op, const std::string &ind,
                      llvm::DenseSet<mlir::Value> &dying);
  bool spmdUpdateSlice(mlir::Operation *op, const std::string &ind,
                       llvm::DenseSet<mlir::Value> &dying);
  bool spmdBoxMove(mlir::Operation *op, const std::string &ind,
                   llvm::DenseSet<mlir::Value> &dying);
  bool spmdScatter(mlir::Operation *op, const std::string &ind,
                   llvm::DenseSet<mlir::Value> &dying);
  bool spmdTrsmRows(mlir::Operation *op, const std::string &ind,
                    llvm::DenseSet<mlir::Value> &dying, bool &handled);
  void cutBack(mlir::Value r, const std::string &ind);
  void moveFlat(const PV &src, const Plc &sp, const TT &gi, const PV &dst,
                const Plc &dp, const TT &go, const std::string &ind);
  bool spmdLocalOrReplicate(mlir::Operation *op, const std::string &ind,
                            llvm::DenseSet<mlir::Value> &dying,
                            const std::vector<std::vector<bool>> &batchDims);
};

unsigned PeGen::inputOperand(unsigned hostIdx, ET et, const std::string &ind,
                             std::string &ptr) {
  auto it = inputPtr.find(hostIdx);
  if (it != inputPtr.end()) {
    ptr = it->second;
    return 0;
  }
  unsigned k = operandIdx.size();
  operandIdx.push_back(hostIdx);
  ptr = "xa" + std::to_string(k);
  // Declared at the top of the region: a captured constant first read
  // inside a loop body is still in scope everywhere after.
  hdr += "  const " + ptr + ": [*]" + cslTy(et) + " = @ptrcast([*]" +
         cslTy(et) + ", &@@IN" + std::to_string(k) + "@@);\n";
  inputPtr[hostIdx] = ptr;
  return k;
}

bool PeGen::regionScalar(mlir::Region &r, llvm::ArrayRef<std::string> args,
                         std::vector<std::string> &results,
                         const std::string &ind) {
  if (!r.hasOneBlock())
    return fail("reduction body must have exactly one block");
  mlir::Block &blk = r.front();
  if (blk.getNumArguments() != args.size())
    return fail("reduction body argument count mismatch");
  llvm::DenseMap<mlir::Value, std::string> names;
  llvm::DenseMap<mlir::Value, ET> ets;
  for (unsigned k = 0; k < args.size(); ++k) {
    TT t;
    if (!typeOf(blk.getArgument(k), t))
      return false;
    if (t.n != 1)
      return fail("reduction body arguments must be scalars");
    names[blk.getArgument(k)] = args[k];
    ets[blk.getArgument(k)] = t.et;
  }
  for (mlir::Operation &op : blk) {
    llvm::StringRef nm = op.getName().getStringRef();
    if (nm == "stablehlo.return") {
      for (mlir::Value v : op.getOperands()) {
        auto it = names.find(v);
        if (it != names.end()) {
          results.push_back(it->second);
          continue;
        }
        auto ov = vals.find(v);
        if (ov == vals.end() || ov->second.t.n != 1)
          return fail("reduction body returns a non-scalar value defined "
                      "outside it");
        results.push_back(atv(ov->second, zerosIdx(ov->second)));
      }
      return true;
    }
    if (op.getNumResults() != 1)
      return fail("reduction body op '" + nm.str() +
                  "' must have one result");
    TT rt;
    if (!typeOf(op.getResult(0), rt))
      return false;
    std::string expr;
    if (nm == "stablehlo.constant") {
      auto da = mlir::dyn_cast_or_null<mlir::DenseElementsAttr>(
          getAttr(&op, "value"));
      if (!da || !da.isSplat())
        return fail("reduction body constant must be a scalar");
      if (rt.et == ET::F32) {
        float fv;
        std::string ce;
        if (!constF32(da.getSplatValue<llvm::APFloat>(), fv, ce))
          return fail(ce);
        expr = f32Lit(fv);
      } else {
        expr = intLit(rt.et,
                      intWordValue(rt.nk, da.getSplatValue<llvm::APInt>()));
      }
    } else if (isElementwise(nm)) {
      std::vector<std::string> a;
      std::vector<ET> aet;
      for (mlir::Value v : op.getOperands()) {
        auto it = names.find(v);
        if (it != names.end()) {
          a.push_back(it->second);
          aet.push_back(ets[v]);
          continue;
        }
        // A scalar defined outside the body (a constant hoisted out of it).
        auto ov = vals.find(v);
        if (ov == vals.end() || ov->second.t.n != 1)
          return fail("reduction body reads a non-scalar value defined "
                      "outside it");
        a.push_back(atv(ov->second, zerosIdx(ov->second)));
        aet.push_back(ov->second.t.et);
      }
      std::string e2;
      if (!scalarExpr(&op, a, aet, rt.et, expr, e2))
        return fail("in a reduction body: " + e2);
      // Round narrow results to their type, matching the elementwise path
      // (which applies snapExpr via its rnd lambda). Without this, an i8
      // comparator computing x*2 compares the unwrapped i32 product instead
      // of the wrapped i8 result, changing sort order.
      bool exact = nm == "stablehlo.select" || nm == "stablehlo.maximum" ||
                   nm == "stablehlo.minimum" || nm == "stablehlo.clamp";
      if (rt.nk != NK::None && !exact)
        expr = snapExpr(rt.nk, expr);
    } else {
      return fail("reduction body op '" + nm.str() +
                  "' is not supported by the generic lowering");
    }
    std::string nmv = fresh("xs");
    // `var` for the same reason as splatOf: no comptime folding of
    // constant-only integer arithmetic.
    code += ind + "var " + nmv + ": " + cslTy(rt.et) + " = " + expr + ";\n";
    names[op.getResult(0)] = nmv;
    ets[op.getResult(0)] = rt.et;
  }
  return fail("reduction body has no stablehlo.return");
}

bool PeGen::lowerOp(mlir::Operation *op, const std::string &ind,
                    llvm::DenseSet<mlir::Value> &dying) {
  if (grp > 1) {
    if (!lowerOpSpmd(op, ind, dying))
      return false;
    for (mlir::Value r : op->getResults())
      cutBack(r, ind);
    return true;
  }
  return lowerOpLocal(op, ind, dying);
}

bool PeGen::lowerOpLocal(mlir::Operation *op, const std::string &ind,
                         llvm::DenseSet<mlir::Value> &dying) {
  llvm::StringRef nm = op->getName().getStringRef();
  auto operand = [&](unsigned k) -> PV { return vals.lookup(op->getOperand(k)); };

  if (nm == "stablehlo.constant") {
    TT t;
    if (!typeOf(op->getResult(0), t))
      return false;
    auto da = mlir::dyn_cast_or_null<mlir::DenseElementsAttr>(
        getAttr(op, "value"));
    if (!da)
      return fail("stablehlo.constant without a dense value");
    if (da.isSplat()) {
      std::string lit;
      if (t.et == ET::F32) {
        float fv;
        std::string ce;
        if (!constF32(da.getSplatValue<llvm::APFloat>(), fv, ce))
          return fail(ce);
        lit = f32Lit(fv);
      } else {
        lit = intLit(t.et,
                     intWordValue(t.nk, da.getSplatValue<llvm::APInt>()));
      }
      vals[op->getResult(0)] = splatOf(t, lit, ind);
      return true;
    }
    auto it = ps.captureIdx.find(op);
    unsigned idx;
    if (it == ps.captureIdx.end()) {
      // The host writes the captured values as the device's 32-bit words:
      // an f64 constant is narrowed here (constF32), once.
      mlir::Attribute value = da;
      if (t.et == ET::I32 || t.et == ET::I64) {
        // Integers as their device words: i32 words sign- / zero-extended
        // (ui32: the bit pattern); i64 / ui64 as two words, low first.
        std::vector<int32_t> is;
        is.reserve(t.n * elemWords(t.et));
        for (const llvm::APInt &ap : da.getValues<llvm::APInt>()) {
          int64_t v = intWordValue(t.nk, ap);
          is.push_back((int32_t)(uint32_t)(uint64_t)v);
          if (t.et == ET::I64)
            is.push_back((int32_t)(uint32_t)((uint64_t)v >> 32));
        }
        auto it = mlir::RankedTensorType::get(
            {(int64_t)is.size()}, mlir::IntegerType::get(op->getContext(), 32));
        value = mlir::DenseElementsAttr::get(it, llvm::ArrayRef<int32_t>(is));
      } else if (da.getElementType().isF64() || t.nk != NK::None) {
        std::vector<float> fs;
        fs.reserve(t.n);
        for (const llvm::APFloat &ap : da.getValues<llvm::APFloat>()) {
          float fv;
          std::string ce;
          if (!constF32(ap, fv, ce))
            return fail(ce);
          fs.push_back(fv);
        }
        auto ft = mlir::RankedTensorType::get(
            da.getType().getShape(), mlir::Float32Type::get(op->getContext()));
        value = mlir::DenseElementsAttr::get(ft, llvm::ArrayRef<float>(fs));
      }
      idx = ps.numArgs + ps.captures.size();
      ps.captureIdx[op] = idx;
      ps.captures.push_back({op, idx, t, value});
    } else {
      idx = it->second;
    }
    PV v;
    v.t = t;
    inputOperand(idx, t.et, ind, v.p);
    dataBytes += t.n * elemBytes(t.et);
    vals[op->getResult(0)] = v;
    return true;
  }

  if (op->getNumResults() < 1)
    return fail("op '" + nm.str() + "' has no results");

  if (nm == "stablehlo.bitcast_convert" &&
      mlir::cast<mlir::ShapedType>(op->getResult(0).getType()).getRank() !=
          mlir::cast<mlir::ShapedType>(op->getOperand(0).getType())
              .getRank())
    return lowerUnpackBitcast(op, ind);

  if (isElementwise(nm)) {
    TT t;
    if (!typeOf(op->getResult(0), t))
      return false;
    // A narrow result is rounded to its type in the same expression.
    bool exact = nm == "stablehlo.select" || nm == "stablehlo.maximum" ||
                 nm == "stablehlo.minimum" || nm == "stablehlo.clamp";
    auto rnd = [&](const std::string &e) {
      return t.nk == NK::None || exact ? e : snapExpr(t.nk, e);
    };
    std::vector<ET> aet;
    bool allSplat = true;
    for (unsigned k = 0; k < op->getNumOperands(); ++k) {
      PV a = operand(k);
      aet.push_back(a.t.et);
      if (!a.splat)
        allSplat = false;
      if (a.t.n != t.n && a.t.n != 1)
        return fail("'" + nm.str() + "' operand " + std::to_string(k) +
                    " shape does not match its result");
    }
    // An operand that is a strided view (a broadcast or transpose read in
    // place) needs per-dimension indices: a loop nest instead of one flat
    // loop.
    bool strided = false;
    for (unsigned k = 0; k < op->getNumOperands(); ++k)
      strided |= !isContiguous(operand(k));
    std::vector<std::string> sa;
    for (unsigned k = 0; k < op->getNumOperands(); ++k)
      sa.push_back(strided ? std::string() : at(operand(k), "xe"));
    std::string expr, e2;
    if (allSplat) {
      if (!scalarExpr(op, sa, aet, t.et, expr, e2))
        return fail(e2);
      vals[op->getResult(0)] = splatOf(t, rnd(expr), ind);
      return true;
    }
    // In place: a same-size operand that dies here can hand its buffer to
    // the result (each element is read before it is overwritten).
    bool pooled = false;
    for (unsigned k = 0; k < op->getNumOperands(); ++k) {
      mlir::Value ov = op->getOperand(k);
      if (dying.contains(ov) && vals[ov].t.n == t.n && isPlain(vals[ov]) &&
          vals[ov].buf >= 0) {
        release(vals[ov]);
        dying.erase(ov);
        pooled |= bufs[vals[ov].buf].word == wordOf(t.et);
      }
    }
    // Otherwise a dying host input of the same word type whose array no
    // live value shares (the host refills it before every run; see
    // resultFrom) takes the result, instead of a new pool buffer. Not for
    // the PE's result itself: a pool buffer can live in the stage output
    // (run), an input array would need a final copy.
    PV r;
    bool last = op->getResult(0) == finalResult;
    for (unsigned k = 0; !pooled && !last && r.p.empty() &&
                         k < op->getNumOperands();
         ++k) {
      mlir::Value ov = op->getOperand(k);
      PV a = vals[ov];
      if (!dying.contains(ov) || a.t.n != t.n || !isPlain(a) || a.buf >= 0 ||
          a.p.empty() || wordOf(a.t.et) != wordOf(t.et) || !inputFree(ov))
        continue;
      dying.erase(ov);
      r = a;
      r.t = t;
    }
    if (r.p.empty())
      r = newBuf(t);
    if (strided) {
      auto ost = stridesOf(t.shape);
      bool ok = true;
      nest(t.shape, ind,
           [&](const std::vector<std::string> &iv, const std::string &in2) {
             std::vector<std::string> va;
             for (unsigned k = 0; k < op->getNumOperands(); ++k) {
               PV a = operand(k);
               va.push_back(a.t.n == 1 ? atv(a, zerosIdx(a)) : atv(a, iv));
             }
             std::string ex;
             if (!scalarExpr(op, va, aet, t.et, ex, e2)) {
               ok = false;
               return;
             }
             code += in2 + sto(r.p, linear(iv, ost)) + " = " + rnd(ex) +
                     ";\n";
           }, &t.sx);
      if (!ok)
        return fail(e2);
      vals[op->getResult(0)] = r;
      return true;
    }
    if (!scalarExpr(op, sa, aet, t.et, expr, e2))
      return fail(e2);
    expr = rnd(expr);
    if (t.n == 1) {
      code += ind + r.p + "[0] = " + expr + ";\n";
    } else {
      // Experimental DSD vectorization (Item 10 proof-of-concept):
      // contiguous f32 elementwise binary ops (add/multiply) on same-size
      // plain arrays emit one DSD intrinsic instead of a scalar loop.
      // Gated behind CEREBRASSTABLEHLO_VECTOR_DSD=1 — the scalar path
      // remains the default until this is validated on the simulator.
      // NOTE: CSL has @fadds/@fmuls/@fmacs DSD ops but NOT @fsubs/@fdivs
      // (documented in CerebrasHLO kernels/spatial_gemm_subrect/), so
      // subtract and divide always fall through to the scalar loop.
      // The env var is read fresh each time (not cached in a static) so
      // it can be toggled between compile requests in one process.
      bool usedDsd = false;
      {
        const char *vd = std::getenv("CEREBRASSTABLEHLO_VECTOR_DSD");
        bool vectorDsd = vd && std::string(vd) == "1";
        if (vectorDsd && !strided && t.et == ET::F32 && t.nk == NK::None &&
            op->getNumOperands() == 2 && grp == 1 &&
            t.n <= 65535) {  // DSD length field is u16 (@bitcast(u16, n))
          llvm::StringRef opName = nm;
          const char *dsdIntr = nullptr;
          if (opName == "stablehlo.add") dsdIntr = "@fadds";
          else if (opName == "stablehlo.multiply") dsdIntr = "@fmuls";
          // NOTE: no @fsubs/@fdivs in CSL — subtract/divide use scalar loop.
          if (dsdIntr) {
            PV a0 = operand(0), a1 = operand(1);
            // Both operands must be plain contiguous f32 arrays of the same
            // size as the result, not splats, not aliased with the result.
            if (isPlain(a0) && isPlain(a1) && !a0.splat && !a1.splat &&
                a0.t.n == t.n && a1.t.n == t.n && a0.t.et == ET::F32 &&
                a1.t.et == ET::F32 && a0.p != r.p && a1.p != r.p &&
                isContiguous(a0) && isContiguous(a1)) {
              std::string n = std::to_string(t.n);
              code += ind + "{\n";
              code += ind + "  var mdst = @get_dsd(mem1d_dsd, .{ .base_address = &" +
                      r.p + ", .extent = " + n + " });\n";
              code += ind + "  var msrc0 = @get_dsd(mem1d_dsd, .{ .base_address = &" +
                      a0.p + ", .extent = " + n + " });\n";
              code += ind + "  var msrc1 = @get_dsd(mem1d_dsd, .{ .base_address = &" +
                      a1.p + ", .extent = " + n + " });\n";
              code += ind + "  " + dsdIntr + "(mdst, msrc0, msrc1);\n";
              code += ind + "}\n";
              usedDsd = true;
            }
          }
        }
      }
      if (!usedDsd) {
        code += ind + forRange(t.n) + " |xe| {\n" + ind + "  " +
                sto(r.p, "xe") + " = " + expr + ";\n" +
                ind + "}\n";
      }
    }
    // `xe` is reused by every flat loop; make sure it never collides with a
    // generated name (fresh() never yields it).
    vals[op->getResult(0)] = r;
    return true;
  }

  if (nm == "stablehlo.reshape") {
    TT t;
    if (!typeOf(op->getResult(0), t))
      return false;
    PV v = operand(0);
    if (v.t.n != t.n)
      return fail("stablehlo.reshape changes the element count");
    if (!isContiguous(v)) {
      // A strided view has no row-major layout to reinterpret: copy it.
      PV r = newBuf(t);
      copyAll(r, v, ind);
      vals[op->getResult(0)] = r;
      return true;
    }
    if (isView(v))
      v.vst = stridesOf(t.shape);
    v.t = t;
    if (v.buf >= 0)
      ++bufs[v.buf].refs;
    vals[op->getResult(0)] = v;
    return true;
  }

  if (nm == "stablehlo.broadcast_in_dim") {
    TT t;
    if (!typeOf(op->getResult(0), t))
      return false;
    PV in = operand(0);
    if (in.splat) {
      PV v = in;
      v.t = t;
      vals[op->getResult(0)] = v;
      return true;
    }
    if (in.t.n == 1) {
      vals[op->getResult(0)] = splatOf(t, atv(in, zerosIdx(in)), ind);
      return true;
    }
    std::vector<int64_t> bd;
    if (!readI64s(getAttr(op, "broadcast_dimensions"), bd) ||
        bd.size() != in.t.shape.size())
      return fail("stablehlo.broadcast_in_dim: bad broadcast_dimensions");
    // A view: broadcast dimensions get stride 0, so the operand is read in
    // place instead of being replicated into a buffer of the result's size.
    auto ist = viewStrides(in);
    std::vector<int64_t> vst(t.shape.size(), 0);
    for (size_t d = 0; d < bd.size(); ++d) {
      if (bd[d] < 0 || bd[d] >= (int64_t)t.shape.size())
        return fail("stablehlo.broadcast_in_dim: bad broadcast_dimensions");
      if (in.t.shape[d] != 1)
        vst[bd[d]] = ist[d];
    }
    vals[op->getResult(0)] = viewOf(in, t, vst, in.voff);
    return true;
  }

  if (nm == "stablehlo.iota") {
    TT t;
    if (!typeOf(op->getResult(0), t))
      return false;
    auto da = mlir::dyn_cast_or_null<mlir::IntegerAttr>(
        getAttr(op, "iota_dimension"));
    if (!da || da.getInt() < 0 || da.getInt() >= (int64_t)t.shape.size())
      return fail("stablehlo.iota: bad iota_dimension");
    if (t.et == ET::I1)
      return fail("stablehlo.iota of i1 is not supported");
    int64_t dim = da.getInt();
    auto ost = stridesOf(t.shape);
    PV r = newBuf(t);
    nest(t.shape, ind,
         [&](const std::vector<std::string> &iv, const std::string &in2) {
           std::string x = iv[dim];
           if (t.et == ET::F32)
             x = "@as(f32, " + x + ")";
           else
             x = x == "0" ? intLit(t.et, 0)
                          : "@as(" + std::string(cslTy(t.et)) + ", " + x + ")";
           code += in2 + sto(r.p, linear(iv, ost)) + " = " + x + ";\n";
         });
    vals[op->getResult(0)] = r;
    return true;
  }

  if (nm == "stablehlo.transpose") {
    TT t;
    if (!typeOf(op->getResult(0), t))
      return false;
    PV in = operand(0);
    std::vector<int64_t> perm;
    if (!readI64s(getAttr(op, "permutation"), perm) ||
        perm.size() != t.shape.size())
      return fail("stablehlo.transpose: bad permutation");
    if (in.splat) {
      PV v = in;
      v.t = t;
      vals[op->getResult(0)] = v;
      return true;
    }
    // A view with permuted strides.
    auto ist = viewStrides(in);
    std::vector<int64_t> vst;
    for (size_t k = 0; k < perm.size(); ++k) {
      if (perm[k] < 0 || perm[k] >= (int64_t)ist.size())
        return fail("stablehlo.transpose: bad permutation");
      vst.push_back(ist[perm[k]]);
    }
    vals[op->getResult(0)] = viewOf(in, t, vst, in.voff);
    return true;
  }

  if (nm == "stablehlo.slice") {
    TT t;
    if (!typeOf(op->getResult(0), t))
      return false;
    PV in = operand(0);
    std::vector<int64_t> starts, strides;
    if (!readI64s(getAttr(op, "start_indices"), starts) ||
        starts.size() != t.shape.size())
      return fail("stablehlo.slice: bad start_indices");
    if (!readI64s(getAttr(op, "strides"), strides))
      strides.assign(t.shape.size(), 1);
    if (in.splat) {
      PV v = in;
      v.t = t;
      vals[op->getResult(0)] = v;
      return true;
    }
    if (strides.size() != t.shape.size())
      return fail("stablehlo.slice: bad strides");
    auto ist = viewStrides(in);
    std::vector<int64_t> vst;
    int64_t voff = in.voff;
    for (size_t d = 0; d < t.shape.size(); ++d) {
      voff += starts[d] * ist[d];
      vst.push_back(strides[d] * ist[d]);
    }
    PV v = viewOf(in, t, vst, voff);
    // Read in place while the operand stays alive anyway; when this slice is
    // its last reader, copy the (smaller) window out so the operand's buffer
    // is freed now rather than held for the slice's lifetime.
    mlir::Value src = op->getOperand(0);
    if (!dying.contains(src) || in.buf < 0) {
      vals[op->getResult(0)] = v;
      return true;
    }
    PV r = newBuf(t);
    copyAll(r, v, ind);
    release(v);
    vals[op->getResult(0)] = r;
    return true;
  }

  if (nm == "stablehlo.reverse") {
    TT t;
    if (!typeOf(op->getResult(0), t))
      return false;
    PV in = operand(0);
    std::vector<int64_t> dims;
    if (!readI64s(getAttr(op, "dimensions"), dims))
      return fail("stablehlo.reverse: bad dimensions");
    if (in.splat) {
      PV v = in;
      vals[op->getResult(0)] = v;
      return true;
    }
    auto st = stridesOf(t.shape);
    PV r = newBuf(t);
    nest(t.shape, ind,
         [&](const std::vector<std::string> &iv, const std::string &in2) {
           std::vector<std::string> terms = iv;
           for (int64_t d : dims)
             if (d >= 0 && d < (int64_t)iv.size() && iv[d] != "0")
               terms[d] = "(" + std::to_string(t.shape[d] - 1) + " - " +
                          iv[d] + ")";
           code += in2 + sto(r.p, linear(iv, st)) + " = " + atv(in, terms) +
                   ";\n";
         }, &t.sx);
    vals[op->getResult(0)] = r;
    return true;
  }

  if (nm == "stablehlo.pad") {
    TT t;
    if (!typeOf(op->getResult(0), t))
      return false;
    PV in = operand(0);
    PV pv = operand(1);
    std::vector<int64_t> lo, hi, interior;
    if (!readI64s(getAttr(op, "edge_padding_low"), lo) ||
        !readI64s(getAttr(op, "edge_padding_high"), hi) ||
        lo.size() != t.shape.size())
      return fail("stablehlo.pad: bad padding attributes");
    if (!readI64s(getAttr(op, "interior_padding"), interior))
      interior.assign(t.shape.size(), 0);
    PV r = newBuf(t);
    std::string padv = atv(pv, zerosIdx(pv));
    code += ind + forRange(t.n) + " |xe| {\n" +
            ind + "  " + sto(r.p, "xe") + " = " + padv + ";\n" + ind + "}\n";
    auto ist = stridesOf(in.t.shape);
    auto ost = stridesOf(t.shape);
    nest(in.t.shape, ind,
         [&](const std::vector<std::string> &iv, const std::string &in2) {
           std::string cond, oidx;
           int64_t base = 0;
           for (size_t d = 0; d < iv.size(); ++d) {
             base += lo[d] * ost[d];
             std::string pos = std::to_string(lo[d]);
             if (iv[d] != "0") {
               std::string term =
                   iv[d] + "*" + std::to_string((interior[d] + 1) * ost[d]);
               oidx += (oidx.empty() ? "" : " + ") + term;
               pos = "(" + std::to_string(lo[d]) + " + " + iv[d] + "*" +
                     std::to_string(interior[d] + 1) + ")";
             }
             // Negative edge padding crops: keep only in-range positions.
             bool mayCrop = lo[d] < 0 || hi[d] < 0;
             if (mayCrop)
               cond += std::string(cond.empty() ? "" : " and ") + pos +
                       " >= 0 and " + pos + " < " +
                       std::to_string(t.shape[d]);
           }
           std::string full = oidx.empty() ? std::to_string(base)
                                           : oidx + " + " +
                                                 std::to_string(base);
           std::string asg = sto(r.p, full) + " = " + atv(in, iv) + ";";
           if (cond.empty())
             code += in2 + asg + "\n";
           else
             code += in2 + "if (" + cond + ") { " + asg + " }\n";
         }, &in.t.sx);
    vals[op->getResult(0)] = r;
    return true;
  }

  if (nm == "stablehlo.concatenate") {
    TT t;
    if (!typeOf(op->getResult(0), t))
      return false;
    auto da = mlir::dyn_cast_or_null<mlir::IntegerAttr>(
        getAttr(op, "dimension"));
    if (!da)
      return fail("stablehlo.concatenate: missing dimension");
    int64_t dim = da.getInt();
    auto ost = stridesOf(t.shape);
    PV r = newBuf(t);
    int64_t off = 0;
    for (unsigned k = 0; k < op->getNumOperands(); ++k) {
      PV in = operand(k);
      auto ist = stridesOf(in.t.shape);
      int64_t o = off;
      nest(in.t.shape, ind,
           [&](const std::vector<std::string> &iv, const std::string &in2) {
             std::string oi = linear(iv, ost);
             if (o)
               oi += " + " + std::to_string(o * ost[dim]);
             code += in2 + sto(r.p, oi) + " = " + atv(in, iv) + ";\n";
           }, &in.t.sx);
      off += in.t.shape[dim];
    }
    vals[op->getResult(0)] = r;
    return true;
  }

  if (nm == "stablehlo.dot_general") {
    TT t;
    if (!typeOf(op->getResult(0), t))
      return false;
    PV l = operand(0);
    PV rr = operand(1);
    if (t.et == ET::I1 || l.t.et != t.et || rr.t.et != t.et)
      return fail("stablehlo.dot_general: mixed or i1 element types are "
                  "not supported");
    mlir::Attribute dnA = getAttr(op, "dot_dimension_numbers");
    auto dn = mlir::dyn_cast_or_null<mlir::DictionaryAttr>(dnA);
    std::vector<int64_t> lb, rb, lc, rc;
    auto rd = [&](const char *k, std::vector<int64_t> &o) {
      mlir::Attribute a = dn ? dn.get(k) : getAttr(op, k);
      if (!a) {
        o.clear();
        return true;
      }
      return readI64s(a, o);
    };
    if (!dnA && !getAttr(op, "lhs_contracting_dimensions"))
      return fail("stablehlo.dot_general: missing dot_dimension_numbers");
    if (dnA && !dn)
      return fail("stablehlo.dot_general: unrecognized dot_dimension_numbers "
                  "attribute " + attrText(dnA));
    if (!rd("lhs_batching_dimensions", lb) ||
        !rd("rhs_batching_dimensions", rb) ||
        !rd("lhs_contracting_dimensions", lc) ||
        !rd("rhs_contracting_dimensions", rc) || lb.size() != rb.size() ||
        lc.size() != rc.size())
      return fail("stablehlo.dot_general: bad dimension numbers");
    auto in = [](int64_t v, const std::vector<int64_t> &s) {
      for (int64_t x : s)
        if (x == v)
          return true;
      return false;
    };
    std::vector<int64_t> lf, rf;
    for (int64_t d = 0; d < (int64_t)l.t.shape.size(); ++d)
      if (!in(d, lb) && !in(d, lc))
        lf.push_back(d);
    for (int64_t d = 0; d < (int64_t)rr.t.shape.size(); ++d)
      if (!in(d, rb) && !in(d, rc))
        rf.push_back(d);
    if (lb.size() + lf.size() + rf.size() != t.shape.size())
      return fail("stablehlo.dot_general: result rank mismatch");
    std::vector<int64_t> cshape;
    std::vector<std::string> csx;
    for (int64_t d : lc) {
      cshape.push_back(l.t.shape[d]);
      csx.push_back(d < (int64_t)l.t.sx.size() ? l.t.sx[d] : "");
    }
    auto lst = stridesOf(l.t.shape), rst = stridesOf(rr.t.shape);
    auto ost = stridesOf(t.shape);
    PV r = newBuf(t);
    nest(t.shape, ind,
         [&](const std::vector<std::string> &iv, const std::string &in2) {
           std::vector<std::string> lt(l.t.shape.size(), "0"),
               rt(rr.t.shape.size(), "0");
           size_t o = 0;
           for (size_t k = 0; k < lb.size(); ++k, ++o) {
             lt[lb[k]] = iv[o];
             rt[rb[k]] = iv[o];
           }
           for (int64_t d : lf)
             lt[d] = iv[o++];
           for (int64_t d : rf)
             rt[d] = iv[o++];
           std::string acc = fresh("xr");
           code += in2 + "var " + acc + ": " + cslTy(t.et) + " = " +
                   zeroOf(t.et) + ";\n";
           nest(cshape, in2,
                [&](const std::vector<std::string> &cv,
                    const std::string &in3) {
                  for (size_t k = 0; k < lc.size(); ++k) {
                    lt[lc[k]] = cv[k];
                    rt[rc[k]] = cv[k];
                  }
                  code += in3 + acc + " = " + acc + " + " +
                          atv(l, lt) + " * " + atv(rr, rt) + ";\n";
                }, &csx);
           code += in2 + sto(r.p, linear(iv, ost)) + " = " + acc + ";\n";
         }, &t.sx);
    vals[op->getResult(0)] = r;
    return true;
  }

  if (nm == "stablehlo.reduce") {
    unsigned nres = op->getNumResults();
    if (op->getNumOperands() != 2 * nres || op->getNumRegions() != 1)
      return fail("stablehlo.reduce: expects N inputs, N inits and a body");
    std::vector<int64_t> dims;
    if (!readI64s(getAttr(op, "dimensions"), dims))
      return fail("stablehlo.reduce: bad dimensions");
    PV in0 = operand(0);
    const std::vector<int64_t> &ishape = in0.t.shape;
    std::vector<int64_t> keep, red, kshape, rshape;
    std::vector<std::string> ksx, rsx;
    for (int64_t d = 0; d < (int64_t)ishape.size(); ++d) {
      bool isRed = false;
      for (int64_t x : dims)
        isRed |= x == d;
      (isRed ? red : keep).push_back(d);
      (isRed ? rshape : kshape).push_back(ishape[d]);
      (isRed ? rsx : ksx).push_back(d < (int64_t)in0.t.sx.size() ? in0.t.sx[d]
                                                                : "");
    }
    std::vector<PV> outs;
    for (unsigned k = 0; k < nres; ++k) {
      TT t;
      if (!typeOf(op->getResult(k), t))
        return false;
      if (t.n != (int64_t)[&] {
            int64_t p = 1;
            for (int64_t s : kshape)
              p *= s;
            return p;
          }())
        return fail("stablehlo.reduce: result shape mismatch");
      outs.push_back(newBuf(t));
    }
    auto ist = stridesOf(ishape);
    auto ost = stridesOf(kshape);
    bool ok = true;
    nest(kshape, ind,
         [&](const std::vector<std::string> &kv, const std::string &in2) {
           std::vector<std::string> accs;
           for (unsigned k = 0; k < nres; ++k) {
             std::string acc = fresh("xr");
             accs.push_back(acc);
             code += in2 + "var " + acc + ": " + cslTy(outs[k].t.et) +
                     " = " + atv(operand(nres + k), zerosIdx(operand(nres + k))) +
                     ";\n";
           }
           nest(rshape, in2,
                [&](const std::vector<std::string> &rv,
                    const std::string &in3) {
                  std::vector<std::string> full(ishape.size(), "0");
                  for (size_t k = 0; k < keep.size(); ++k)
                    full[keep[k]] = kv[k];
                  for (size_t k = 0; k < red.size(); ++k)
                    full[red[k]] = rv[k];
                  std::vector<std::string> args = accs;
                  for (unsigned k = 0; k < nres; ++k) {
                    std::string x = fresh("xs");
                    code += in3 + "const " + x + ": " +
                            cslTy(operand(k).t.et) + " = " +
                            atv(operand(k), full) + ";\n";
                    args.push_back(x);
                  }
                  std::vector<std::string> res;
                  if (!regionScalar(op->getRegion(0), args, res, in3)) {
                    ok = false;
                    return;
                  }
                  if (res.size() != nres) {
                    ok = false;
                    err_ = "stablehlo.reduce: body result count mismatch";
                    return;
                  }
                  for (unsigned k = 0; k < nres; ++k)
                    code += in3 + accs[k] + " = " + res[k] + ";\n";
                }, &rsx);
           for (unsigned k = 0; k < nres; ++k)
             code += in2 + sto(outs[k].p, linear(kv, ost)) + " = " +
                     accs[k] + ";\n";
         }, &ksx);
    if (!ok)
      return false;
    for (unsigned k = 0; k < nres; ++k)
      vals[op->getResult(k)] = outs[k];
    return true;
  }

  if (nm == "stablehlo.while")
    return lowerWhile(op, ind, dying);
  if (nm == "stablehlo.if" || nm == "stablehlo.case")
    return lowerBranches(op, ind);
  if (nm == "stablehlo.gather")
    return lowerGather(op, ind);
  if (nm == "stablehlo.scatter")
    return lowerScatter(op, ind, dying);
  if (nm == "stablehlo.dynamic_slice" ||
      nm == "stablehlo.dynamic_update_slice")
    return lowerDynamicSlice(op, ind, dying);
  if (nm == "stablehlo.cholesky")
    return lowerCholesky(op, ind);
  if (nm == "stablehlo.triangular_solve")
    return lowerTriangularSolve(op, ind, dying);
  if (nm == "stablehlo.sort")
    return lowerSort(op, ind, dying);
  if (nm == "chlo.top_k")
    return lowerTopK(op, ind);
  if (nm == "stablehlo.reduce_window")
    return lowerReduceWindow(op, ind);
  if (nm == "stablehlo.convolution")
    return lowerConvolution(op, ind);

  return fail("op '" + nm.str() + "' is not supported by the generic lowering");
}

/// The dimension-number dictionary of a gather / scatter. Absent fields are
/// empty lists (the printer drops them).
static mlir::DictionaryAttr dimNumbers(mlir::Operation *op,
                                       const char *name) {
  return mlir::dyn_cast_or_null<mlir::DictionaryAttr>(getAttr(op, name));
}
static bool dnList(mlir::DictionaryAttr d, const char *k,
                   std::vector<int64_t> &o) {
  mlir::Attribute a = d.get(k);
  if (!a) {
    o.clear();
    return true;
  }
  return readI64s(a, o);
}
static bool dnInt(mlir::DictionaryAttr d, const char *k, int64_t &o) {
  mlir::Attribute raw = d.get(k);
  if (!raw) { // the printer drops a zero index_vector_dim
    o = 0;
    return true;
  }
  auto a = mlir::dyn_cast<mlir::IntegerAttr>(raw);
  if (!a)
    return false;
  o = a.getInt();
  return true;
}
static bool contains(const std::vector<int64_t> &s, int64_t v) {
  for (int64_t x : s)
    if (x == v)
      return true;
  return false;
}

PV PeGen::resultFrom(const PV &src, mlir::Value srcVal, mlir::Operation *op,
                     const TT &t, const std::string &ind,
                     llvm::DenseSet<mlir::Value> &dying) {
  // Take over the operand's buffer when this op is its last reader and
  // nothing else aliases it; otherwise copy.
  unsigned uses = 0;
  for (mlir::Value o : op->getOperands())
    uses += o == srcVal;
  bool pooled = src.buf >= 0 && bufs[src.buf].refs == 1 &&
                bufs[src.buf].cap >= t.n;
  // A host input (argument or captured constant) is a per-PE array the
  // host fills before every run, so the last reader may overwrite it too —
  // unless another value still alive (a reshape of it, or the result)
  // shares the array.
  bool input = src.buf < 0 && !src.p.empty() && inputFree(srcVal);
  // A contiguous view at offset 0 (a broadcast or reshape that only adds
  // unit dimensions, say) is laid out like the buffer itself: it can be
  // taken over the same way, its reference standing in for the buffer's.
  bool flat = isPlain(src) || (isContiguous(src) && src.voff == 0);
  if (flat && (pooled || input) && dying.contains(srcVal) && uses == 1) {
    dying.erase(srcVal);
    PV r = src;
    r.t = t;
    r.view = false;
    r.vst.clear();
    return r;
  }
  PV r = newBuf(t);
  copyAll(r, src, ind);
  return r;
}

bool PeGen::lowerGather(mlir::Operation *op, const std::string &ind) {
  TT t;
  if (!typeOf(op->getResult(0), t))
    return false;
  if (op->getNumOperands() != 2)
    return fail("stablehlo.gather expects an operand and start_indices");
  PV in = vals.lookup(op->getOperand(0));
  PV idx = vals.lookup(op->getOperand(1));
  if (!isIndex(idx.t))
    return fail("stablehlo.gather: start_indices must be integers");
  mlir::DictionaryAttr dn = dimNumbers(op, "dimension_numbers");
  if (!dn)
    return fail("stablehlo.gather: unrecognized dimension_numbers " +
                attrText(getAttr(op, "dimension_numbers")));
  std::vector<int64_t> offDims, collapsed, sim, obd, sibd, sizes;
  int64_t ivd;
  if (!dnList(dn, "offset_dims", offDims) ||
      !dnList(dn, "collapsed_slice_dims", collapsed) ||
      !dnList(dn, "start_index_map", sim) ||
      !dnList(dn, "operand_batching_dims", obd) ||
      !dnList(dn, "start_indices_batching_dims", sibd) ||
      !dnInt(dn, "index_vector_dim", ivd) ||
      !readI64s(getAttr(op, "slice_sizes"), sizes))
    return fail("stablehlo.gather: bad dimension numbers");
  const auto &oshape = in.t.shape;
  const auto &ishape = idx.t.shape;
  int64_t orank = oshape.size(), irank = ishape.size(), rrank = t.shape.size();
  bool implicitIvd = ivd == irank;
  int64_t nIdx = implicitIvd ? 1 : (ivd >= 0 && ivd < irank ? ishape[ivd] : -1);
  if ((int64_t)sizes.size() != orank || nIdx != (int64_t)sim.size() ||
      obd.size() != sibd.size())
    return fail("stablehlo.gather: inconsistent dimension numbers");
  for (int64_t d : sim)
    if (d < 0 || d >= orank)
      return fail("stablehlo.gather: bad start_index_map");
  // Result batch dims (not offset dims) pair in order with the index
  // tensor's dims other than index_vector_dim.
  std::vector<int64_t> bdims, bshape, idxDimOfBatch;
  for (int64_t d = 0; d < rrank; ++d)
    if (!contains(offDims, d)) {
      bdims.push_back(d);
      bshape.push_back(t.shape[d]);
    }
  for (int64_t d = 0; d < irank; ++d)
    if (d != ivd)
      idxDimOfBatch.push_back(d);
  if (idxDimOfBatch.size() != bdims.size())
    return fail("stablehlo.gather: batch rank mismatch");
  for (size_t k = 0; k < bdims.size(); ++k)
    if (bshape[k] != ishape[idxDimOfBatch[k]] && grp == 1)
      return fail("stablehlo.gather: batch extent mismatch");
  // Operand dims that carry a window offset, in order, pair with offset_dims.
  std::vector<int64_t> wdims;
  for (int64_t d = 0; d < orank; ++d)
    if (!contains(collapsed, d) && !contains(obd, d))
      wdims.push_back(d);
  if (wdims.size() != offDims.size())
    return fail("stablehlo.gather: offset rank mismatch");
  std::vector<int64_t> wshape;
  std::vector<std::string> bsx, wsx;
  for (size_t k = 0; k < wdims.size(); ++k) {
    if (t.shape[offDims[k]] != sizes[wdims[k]] && grp == 1)
      return fail("stablehlo.gather: offset extent mismatch");
    wshape.push_back(t.shape[offDims[k]]);
    wsx.push_back(offDims[k] < (int64_t)t.sx.size() ? t.sx[offDims[k]] : "");
  }
  for (int64_t d : bdims)
    bsx.push_back(d < (int64_t)t.sx.size() ? t.sx[d] : "");
  for (int64_t d = 0; d < orank; ++d)
    if ((contains(collapsed, d) || contains(obd, d)) && sizes[d] != 1)
      return fail("stablehlo.gather: collapsed dim with slice size != 1");
  if (in.splat) {
    PV v = in;
    v.t = t;
    vals[op->getResult(0)] = v;
    return true;
  }
  auto ost = stridesOf(t.shape), opst = stridesOf(oshape),
       ist = stridesOf(ishape);
  PV r = newBuf(t);
  nest(bshape, ind,
       [&](const std::vector<std::string> &bv, const std::string &in2) {
         // Index-tensor coordinates of this batch position.
         std::vector<std::string> iterms(irank, "0");
         for (size_t k = 0; k < bdims.size(); ++k)
           iterms[idxDimOfBatch[k]] = bv[k];
         std::vector<std::string> start(orank, "0");
         for (size_t k = 0; k < sim.size(); ++k) {
           if (!implicitIvd)
             iterms[ivd] = std::to_string(k);
           std::string s = fresh("xs");
           code += in2 + "var " + s + ": " + ixT() + " = @as(" + ixT() + ", " +
                   clampIdx(idx.t, atv(idx, iterms),
                            oshape[sim[k]] - sizes[sim[k]]) +
                   ");\n";
           start[sim[k]] = s;
         }
         for (size_t k = 0; k < obd.size(); ++k)
           start[obd[k]] = iterms[sibd[k]];
         nest(wshape, in2,
              [&](const std::vector<std::string> &wv,
                  const std::string &in3) {
                std::vector<std::string> rv(rrank, "0");
                for (size_t k = 0; k < bdims.size(); ++k)
                  rv[bdims[k]] = bv[k];
                for (size_t k = 0; k < offDims.size(); ++k)
                  rv[offDims[k]] = wv[k];
                std::vector<std::string> oterms = start;
                for (size_t k = 0; k < wdims.size(); ++k) {
                  std::string &s = oterms[wdims[k]];
                  if (wv[k] != "0")
                    s = s == "0" ? wv[k] : "(" + s + " + " + wv[k] + ")";
                }
                code += in3 + sto(r.p, linear(rv, ost)) + " = " +
                        atv(in, oterms) + ";\n";
              }, &wsx);
       }, &bsx);
  vals[op->getResult(0)] = r;
  return true;
}

bool PeGen::lowerScatter(mlir::Operation *op, const std::string &ind,
                         llvm::DenseSet<mlir::Value> &dying) {
  unsigned nres = op->getNumResults();
  if (op->getNumOperands() != 2 * nres + 1 || op->getNumRegions() != 1)
    return fail("stablehlo.scatter: expects N inputs, indices, N updates "
                "and a body");
  PV idx = vals.lookup(op->getOperand(nres));
  if (!isIndex(idx.t))
    return fail("stablehlo.scatter: scatter_indices must be integers");
  mlir::DictionaryAttr dn = dimNumbers(op, "scatter_dimension_numbers");
  if (!dn)
    return fail("stablehlo.scatter: unrecognized scatter_dimension_numbers " +
                attrText(getAttr(op, "scatter_dimension_numbers")));
  std::vector<int64_t> uwd, iwd, ibd, sibd, sdod;
  int64_t ivd;
  if (!dnList(dn, "update_window_dims", uwd) ||
      !dnList(dn, "inserted_window_dims", iwd) ||
      !dnList(dn, "input_batching_dims", ibd) ||
      !dnList(dn, "scatter_indices_batching_dims", sibd) ||
      !dnList(dn, "scatter_dims_to_operand_dims", sdod) ||
      !dnInt(dn, "index_vector_dim", ivd))
    return fail("stablehlo.scatter: bad dimension numbers");
  std::vector<TT> rts(nres);
  for (unsigned k = 0; k < nres; ++k)
    if (!typeOf(op->getResult(k), rts[k]))
      return false;
  PV upd0 = vals.lookup(op->getOperand(nres + 1));
  const auto &oshape = rts[0].shape;
  const auto &ushape = upd0.t.shape;
  const auto &ishape = idx.t.shape;
  int64_t orank = oshape.size(), urank = ushape.size(), irank = ishape.size();
  bool implicitIvd = ivd == irank;
  int64_t nIdx = implicitIvd ? 1 : (ivd >= 0 && ivd < irank ? ishape[ivd] : -1);
  if (nIdx != (int64_t)sdod.size() || ibd.size() != sibd.size())
    return fail("stablehlo.scatter: inconsistent dimension numbers");
  for (int64_t d : sdod)
    if (d < 0 || d >= orank)
      return fail("stablehlo.scatter: bad scatter_dims_to_operand_dims");
  for (unsigned k = 0; k < nres; ++k) {
    PV u = vals.lookup(op->getOperand(nres + 1 + k));
    if (u.t.shape != ushape || rts[k].shape != oshape)
      return fail("stablehlo.scatter: operand shapes differ");
  }
  // Update scatter dims pair in order with the index dims other than
  // index_vector_dim; update window dims pair with the operand dims that are
  // neither inserted nor batching.
  std::vector<int64_t> sdims, sshape, idxDimOfScatter, wdims, wshape;
  for (int64_t d = 0; d < urank; ++d)
    if (!contains(uwd, d)) {
      sdims.push_back(d);
      sshape.push_back(ushape[d]);
    }
  for (int64_t d = 0; d < irank; ++d)
    if (d != ivd)
      idxDimOfScatter.push_back(d);
  if (sdims.size() != idxDimOfScatter.size())
    return fail("stablehlo.scatter: scatter rank mismatch");
  for (int64_t d = 0; d < orank; ++d)
    if (!contains(iwd, d) && !contains(ibd, d))
      wdims.push_back(d);
  if (wdims.size() != uwd.size())
    return fail("stablehlo.scatter: window rank mismatch");
  std::vector<int64_t> winSize(orank, 1);
  for (size_t k = 0; k < uwd.size(); ++k) {
    wshape.push_back(ushape[uwd[k]]);
    winSize[wdims[k]] = ushape[uwd[k]];
    if (winSize[wdims[k]] > oshape[wdims[k]])
      return fail("stablehlo.scatter: update window larger than the operand");
  }

  std::vector<PV> outs;
  for (unsigned k = 0; k < nres; ++k)
    outs.push_back(resultFrom(vals.lookup(op->getOperand(k)),
                              op->getOperand(k), op, rts[k], ind, dying));
  auto ost = stridesOf(oshape), ust = stridesOf(ushape),
       ist = stridesOf(ishape);
  bool ok = true;
  nest(sshape, ind,
       [&](const std::vector<std::string> &sv, const std::string &in2) {
         std::vector<std::string> iterms(irank, "0");
         for (size_t k = 0; k < sdims.size(); ++k)
           iterms[idxDimOfScatter[k]] = sv[k];
         std::vector<std::string> start(orank, "0");
         std::string valid;
         for (size_t k = 0; k < sdod.size(); ++k) {
           if (!implicitIvd)
             iterms[ivd] = std::to_string(k);
           std::string s = fresh("xs");
           // Any integer index type: a ui32 / ui64 index at or past 2^31 /
           // 2^63 reads as negative in its word, which is outside the
           // operand either way.
           code += in2 + "var " + s + ": " + cslTy(idx.t.et) + " = " +
                   atv(idx, iterms) + ";\n";
           start[sdod[k]] = std::string("@as(") + ixT() + ", " + s + ")";
           // A window that does not fit inside the operand is skipped
           // whole (XLA's behaviour; the spec leaves it to the
           // implementation).
           valid += std::string(valid.empty() ? "" : " and ") + s +
                    " >= 0 and " + s + " <= " +
                    intLit(idx.t.et, oshape[sdod[k]] - winSize[sdod[k]]);
         }
         for (size_t k = 0; k < ibd.size(); ++k)
           start[ibd[k]] = iterms[sibd[k]];
         std::string in3 = in2;
         if (!valid.empty()) {
           code += in2 + "if (" + valid + ") {\n";
           in3 += "  ";
         }
         nest(wshape, in3,
              [&](const std::vector<std::string> &wv,
                  const std::string &in4) {
                std::vector<std::string> uterms(urank, "0");
                for (size_t k = 0; k < sdims.size(); ++k)
                  uterms[sdims[k]] = sv[k];
                for (size_t k = 0; k < uwd.size(); ++k)
                  uterms[uwd[k]] = wv[k];
                std::vector<std::string> oterms = start;
                for (size_t k = 0; k < wdims.size(); ++k) {
                  std::string &s = oterms[wdims[k]];
                  if (wv[k] != "0")
                    s = s == "0" ? wv[k] : "(" + s + " + " + wv[k] + ")";
                }
                std::string oi = fresh("xs");
                code += in4 + "const " + oi + ": " + ixT() + " = " +
                        linear(oterms, ost) + ";\n";
                std::vector<std::string> args;
                for (unsigned k = 0; k < nres; ++k) {
                  std::string x = fresh("xs");
                  code += in4 + "const " + x + ": " + cslTy(rts[k].et) +
                          " = " + at(outs[k], oi) + ";\n";
                  args.push_back(x);
                }
                for (unsigned k = 0; k < nres; ++k) {
                  PV u = vals.lookup(op->getOperand(nres + 1 + k));
                  std::string x = fresh("xs");
                  code += in4 + "const " + x + ": " + cslTy(u.t.et) + " = " +
                          atv(u, uterms) + ";\n";
                  args.push_back(x);
                }
                std::vector<std::string> res;
                if (!regionScalar(op->getRegion(0), args, res, in4)) {
                  ok = false;
                  return;
                }
                if (res.size() != nres) {
                  ok = false;
                  err_ = "stablehlo.scatter: body result count mismatch";
                  return;
                }
                for (unsigned k = 0; k < nres; ++k)
                  code += in4 + sto(outs[k].p, oi) + " = " + res[k] +
                          ";\n";
              });
         if (!valid.empty())
           code += in2 + "}\n";
       });
  if (!ok)
    return false;
  for (unsigned k = 0; k < nres; ++k)
    vals[op->getResult(k)] = outs[k];
  return true;
}

bool PeGen::lowerDynamicSlice(mlir::Operation *op, const std::string &ind,
                              llvm::DenseSet<mlir::Value> &dying) {
  bool update = op->getName().getStringRef() == "stablehlo.dynamic_update_slice";
  const char *name = update ? "stablehlo.dynamic_update_slice"
                            : "stablehlo.dynamic_slice";
  TT t;
  if (!typeOf(op->getResult(0), t))
    return false;
  PV in = vals.lookup(op->getOperand(0));
  unsigned first = update ? 2 : 1;
  int64_t rank = in.t.shape.size();
  if ((int64_t)op->getNumOperands() != first + rank)
    return fail(std::string(name) + ": expects one start index per dimension");
  // The window: slice_sizes (dynamic_slice) or the update's shape.
  std::vector<int64_t> win;
  PV upd;
  if (update) {
    upd = vals.lookup(op->getOperand(1));
    win = upd.t.shape;
  } else if (!readI64s(getAttr(op, "slice_sizes"), win)) {
    return fail("stablehlo.dynamic_slice: bad slice_sizes");
  } else if (grp > 1 && win.size() == t.shape.size()) {
    // SPMD: the window's local block (whole along the split dimensions).
    win = t.shape;
  }
  if ((int64_t)win.size() != rank)
    return fail(std::string(name) + ": window rank mismatch");
  std::vector<std::string> start(rank, "0");
  for (int64_t d = 0; d < rank; ++d) {
    if (win[d] > in.t.shape[d])
      return fail(std::string(name) + ": window larger than the operand");
    PV s = vals.lookup(op->getOperand(first + d));
    if (!isIndex(s.t) || s.t.n != 1)
      return fail(std::string(name) +
                  ": start indices must be integer scalars");
    if (in.t.shape[d] == win[d])
      continue; // clamps to 0
    std::string v = fresh("xs");
    code += ind + "var " + v + ": " + ixT() + " = @as(" + ixT() + ", " +
            clampIdx(s.t, atv(s, zerosIdx(s)), in.t.shape[d] - win[d]) +
            ");\n";
    start[d] = v;
  }
  auto ost = stridesOf(in.t.shape), wst = stridesOf(win);
  auto offTerms = [&](const std::vector<std::string> &iv) {
    std::vector<std::string> terms = start;
    for (int64_t d = 0; d < rank; ++d)
      if (iv[d] != "0")
        terms[d] = terms[d] == "0" ? iv[d]
                                   : "(" + terms[d] + " + " + iv[d] + ")";
    return terms;
  };
  auto offset = [&](const std::vector<std::string> &iv) {
    return linear(offTerms(iv), ost);
  };
  if (!update) {
    if (in.splat) {
      PV v = in;
      v.t = t;
      vals[op->getResult(0)] = v;
      return true;
    }
    PV r = newBuf(t);
    nest(win, ind,
         [&](const std::vector<std::string> &iv, const std::string &in2) {
           code += in2 + sto(r.p, linear(iv, wst)) + " = " +
                   atv(in, offTerms(iv)) + ";\n";
         }, &t.sx);
    vals[op->getResult(0)] = r;
    return true;
  }
  PV r = resultFrom(in, op->getOperand(0), op, t, ind, dying);
  nest(win, ind,
       [&](const std::vector<std::string> &iv, const std::string &in2) {
         code += in2 + sto(r.p, offset(iv)) + " = " +
                 atv(upd, iv) + ";\n";
       }, &upd.t.sx);
  vals[op->getResult(0)] = r;
  return true;
}

/// A boolean attribute; `dflt` when absent, nullopt when present in a form
/// that is not a boolean.
static std::optional<bool> boolAttr(mlir::Operation *op, const char *name,
                                    bool dflt) {
  mlir::Attribute a = getAttr(op, name);
  if (!a)
    return dflt;
  if (auto b = mlir::dyn_cast<mlir::BoolAttr>(a))
    return b.getValue();
  return std::nullopt;
}

/// Loop header over [0, n) for a runtime extent (an index expression): the
/// triangular loops of cholesky and triangular_solve.
static std::string forRangeDyn(const std::string &n) {
  return std::string("for (@range(") + ixT() + ", " + n + "))";
}

/// stablehlo.cholesky: the unblocked column-by-column factorization of every
/// matrix in the batch, reading only the triangle `lower` names (the other
/// one is implementation-defined input). The result's other triangle is
/// zero. A pivot that is not positive (or NaN) makes that whole matrix NaN,
/// which is what XLA returns.
bool PeGen::lowerCholesky(mlir::Operation *op, const std::string &ind) {
  TT t;
  if (!typeOf(op->getResult(0), t))
    return false;
  PV a = vals.lookup(op->getOperand(0));
  int64_t rank = t.shape.size();
  if (t.et != ET::F32 || rank < 2 || t.shape[rank - 1] != t.shape[rank - 2] ||
      a.t.shape != t.shape)
    return fail("stablehlo.cholesky: expects a float [..., n, n] operand and "
                "a result of the same shape");
  std::optional<bool> lower = boolAttr(op, "lower", false);
  if (!lower)
    return fail("stablehlo.cholesky: unrecognized lower attribute " +
                attrText(getAttr(op, "lower")));
  int64_t n = t.shape[rank - 1];
  std::vector<int64_t> bshape(t.shape.begin(), t.shape.end() - 2);
  std::vector<std::string> bsx;
  for (size_t d = 0; d < bshape.size(); ++d)
    bsx.push_back(d < t.sx.size() ? t.sx[d] : "");
  auto ost = stridesOf(t.shape);
  PV r = newBuf(t);
  nest(bshape, ind,
       [&](const std::vector<std::string> &bv, const std::string &in2) {
         // Entry (i, j) of the lower-triangular factor; the upper factor
         // is its transpose.
         auto idx = [&](const std::string &i, const std::string &j) {
           std::vector<std::string> v = bv;
           v.push_back(*lower ? i : j);
           v.push_back(*lower ? j : i);
           return v;
         };
         auto R = [&](const std::string &i, const std::string &j) {
           return r.p + "[" + linear(idx(i, j), ost) + "]";
         };
         auto Rset = [&](const std::string &i, const std::string &j) {
           return sto(r.p, linear(idx(i, j), ost));
         };
         auto fill = [&](const std::string &v, const std::string &in) {
           nest({n, n}, in,
                [&](const std::vector<std::string> &iv,
                    const std::string &in3) {
                  code += in3 + Rset(iv[0], iv[1]) + " = " + v + ";\n";
                });
         };
         fill(f32Lit(0.0f), in2);
         std::string bad = fresh("xs");
         code += in2 + "var " + bad + ": bool = false;\n";
         std::string j = fresh("xi");
         std::string in3 = in2 + "  ", in4 = in3 + "  ", in5 = in4 + "  ";
         code += in2 + forRange(n) + " |" + j + "| {\n";
         std::string d = fresh("xs");
         code += in3 + "var " + d + ": f32 = " + atv(a, idx(j, j)) + ";\n";
         std::string k = fresh("xi");
         code += in3 + forRangeDyn(j) + " |" + k + "| {\n";
         code += in4 + d + " = " + d + " - " + R(j, k) + " * " + R(j, k) +
                 ";\n";
         code += in3 + "}\n";
         code += in3 + "if (sh_isnan(" + d + ") or !(" + d + " > " +
                 f32Lit(0.0f) + ")) { " + bad + " = true; }\n";
         std::string ljj = fresh("xs");
         code += in3 + "const " + ljj + ": f32 = math.sqrt_f32(" + d + ");\n";
         code += in3 + Rset(j, j) + " = " + ljj + ";\n";
         std::string q = fresh("xi");
         code += in3 + forRangeDyn(std::to_string(n - 1) + " - " + j) + " |" +
                 q + "| {\n";
         std::string i = fresh("xs");
         code += in4 + "const " + i + ": " + ixT() + " = " + j + " + 1 + " + q +
                 ";\n";
         std::string sacc = fresh("xs");
         code += in4 + "var " + sacc + ": f32 = " + atv(a, idx(i, j)) + ";\n";
         std::string k2 = fresh("xi");
         code += in4 + forRangeDyn(j) + " |" + k2 + "| {\n";
         code += in5 + sacc + " = " + sacc + " - " + R(i, k2) + " * " +
                 R(j, k2) + ";\n";
         code += in4 + "}\n";
         code += in4 + Rset(i, j) + " = " + sacc + " / " + ljj + ";\n";
         code += in3 + "}\n";
         code += in2 + "}\n";
         code += in2 + "if (" + bad + ") {\n";
         fill("sh_nan()", in3);
         code += in2 + "}\n";
       }, &bsx);
  vals[op->getResult(0)] = r;
  return true;
}

/// stablehlo.triangular_solve: substitution, one right-hand side at a time,
/// for every matrix in the batch. left_side solves op(a)·x = b column by
/// column; otherwise x·op(a) = b row by row, i.e. op(a)ᵀ·xᵀ = bᵀ. Only the
/// triangle `lower` names is read, and with unit_diagonal not the diagonal
/// either. The solution overwrites b's buffer when this op is b's last
/// reader (resultFrom).
bool PeGen::lowerTriangularSolve(mlir::Operation *op, const std::string &ind,
                                 llvm::DenseSet<mlir::Value> &dying) {
  TT t;
  if (!typeOf(op->getResult(0), t))
    return false;
  if (op->getNumOperands() != 2)
    return fail("stablehlo.triangular_solve expects a and b");
  PV a = vals.lookup(op->getOperand(0));
  PV b = vals.lookup(op->getOperand(1));
  int64_t rank = t.shape.size();
  std::optional<bool> left = boolAttr(op, "left_side", false),
                      lower = boolAttr(op, "lower", false),
                      unit = boolAttr(op, "unit_diagonal", false);
  std::string tr = enumWord(attrText(getAttr(op, "transpose_a")),
                            {"NO_TRANSPOSE", "TRANSPOSE", "ADJOINT"});
  if (!left || !lower || !unit || tr.empty())
    return fail("stablehlo.triangular_solve: unrecognized attributes");
  if (t.et != ET::F32 || rank < 2 || b.t.shape != t.shape ||
      a.t.shape.size() != t.shape.size())
    return fail("stablehlo.triangular_solve: expects float a [..., n, n] and "
                "b, result [..., m, k] of the same batch shape");
  int64_t m = t.shape[rank - 2], k = t.shape[rank - 1];
  int64_t na = *left ? m : k;
  for (int64_t d = 0; d + 2 < rank; ++d)
    if (a.t.shape[d] != t.shape[d])
      return fail("stablehlo.triangular_solve: batch shapes differ");
  if (a.t.shape[rank - 1] != na || a.t.shape[rank - 2] != na)
    return fail("stablehlo.triangular_solve: a must be square and match b");
  // Real operands: the adjoint is the transpose.
  bool trans = tr != "NO_TRANSPOSE";
  PV x = resultFrom(b, op->getOperand(1), op, t, ind, dying);
  auto xst = stridesOf(t.shape);
  std::vector<int64_t> outer(t.shape.begin(), t.shape.end() - 2);
  outer.push_back(*left ? k : m);
  std::vector<std::string> osx;
  for (size_t d = 0; d + 1 < outer.size(); ++d)
    osx.push_back(d < t.sx.size() ? t.sx[d] : "");
  osx.push_back("");
  // The matrix of the substitution: op(a) for left_side, op(a)ᵀ otherwise;
  // lower triangular exactly when `effLower`.
  bool mTrans = *left ? trans : !trans;
  bool effLower = *left ? (*lower != trans) : (*lower == trans);
  nest(outer, ind,
       [&](const std::vector<std::string> &ov, const std::string &in2) {
         std::vector<std::string> bv(ov.begin(), ov.end() - 1);
         const std::string &c = ov.back();
         auto X = [&](const std::string &i) {
           std::vector<std::string> v = bv;
           v.push_back(*left ? i : c);
           v.push_back(*left ? c : i);
           return linear(v, xst);
         };
         auto M = [&](const std::string &i, const std::string &j) {
           std::vector<std::string> v = bv;
           v.push_back(mTrans ? j : i);
           v.push_back(mTrans ? i : j);
           return atv(a, v);
         };
         std::string in3 = in2 + "  ", in4 = in3 + "  ";
         std::string ii = fresh("xi");
         code += in2 + forRange(na) + " |" + ii + "| {\n";
         std::string i = fresh("xs");
         code += in3 + "const " + i + ": " + ixT() + " = " +
                 (effLower ? ii : std::to_string(na - 1) + " - " + ii) +
                 ";\n";
         std::string sacc = fresh("xs");
         code += in3 + "var " + sacc + ": f32 = " + x.p + "[" + X(i) + "];\n";
         std::string q = fresh("xi");
         code += in3 + forRangeDyn(ii) + " |" + q + "| {\n";
         std::string kk = effLower ? q : "(" + i + " + 1 + " + q + ")";
         code += in4 + sacc + " = " + sacc + " - " + M(i, kk) + " * " + x.p +
                 "[" + X(kk) + "];\n";
         code += in3 + "}\n";
         code += in3 + sto(x.p, X(i)) + " = " +
                 (*unit ? sacc : sacc + " / " + M(i, i)) + ";\n";
         code += in2 + "}\n";
       }, &osx);
  vals[op->getResult(0)] = x;
  return true;
}

/// stablehlo.sort: an insertion sort along `dimension` for every position
/// of the other dimensions, all operands permuted together. The comparator
/// runs as scalar code on (candidate, predecessor) pairs; an element moves
/// before its predecessor only when the comparator says so, so the sort is
/// stable whatever is_stable asks for.
bool PeGen::lowerSort(mlir::Operation *op, const std::string &ind,
                      llvm::DenseSet<mlir::Value> &dying) {
  unsigned n = op->getNumOperands();
  if (n == 0 || op->getNumResults() != n || op->getNumRegions() != 1)
    return fail("stablehlo.sort: expects N operands, N results and a "
                "comparator");
  std::vector<TT> rts(n);
  for (unsigned k = 0; k < n; ++k) {
    if (!typeOf(op->getResult(k), rts[k]))
      return false;
    if (rts[k].shape != rts[0].shape ||
        vals.lookup(op->getOperand(k)).t.shape != rts[0].shape)
      return fail("stablehlo.sort: operand shapes differ");
  }
  const auto &shape = rts[0].shape;
  int64_t rank = shape.size();
  auto da = mlir::dyn_cast_or_null<mlir::IntegerAttr>(getAttr(op, "dimension"));
  int64_t dim = da ? da.getInt() : -1;
  if (dim < 0)
    dim += rank;
  if (rank == 0 || dim < 0 || dim >= rank)
    return fail("stablehlo.sort: bad dimension");
  std::vector<PV> outs;
  for (unsigned k = 0; k < n; ++k)
    outs.push_back(resultFrom(vals.lookup(op->getOperand(k)),
                              op->getOperand(k), op, rts[k], ind, dying));
  int64_t len = shape[dim];
  if (len > 1) {
    auto st = stridesOf(shape);
    std::vector<int64_t> oshape = shape;
    oshape[dim] = 1;
    std::vector<std::string> osx = rts[0].sx;
    if (dim < (int64_t)osx.size())
      osx[dim].clear();
    bool ok = true;
    nest(oshape, ind,
         [&](const std::vector<std::string> &ov, const std::string &in2) {
           auto pos = [&](const std::string &p) {
             std::vector<std::string> v = ov;
             v[dim] = p;
             return linear(v, st);
           };
           std::string in3 = in2 + "  ", in4 = in3 + "  ";
           std::string i = fresh("xi");
           code += in2 + forRange(len - 1) + " |" + i + "| {\n";
           std::string j = fresh("xs");
           code += in3 + "var " + j + ": " + ixT() + " = " + i + " + 1;\n";
           std::vector<std::string> cur, prev;
           for (unsigned k = 0; k < n; ++k) {
             cur.push_back(fresh("xs"));
             code += in3 + "const " + cur[k] + ": " + cslTy(rts[k].et) +
                     " = " + outs[k].p + "[" + pos(j) + "];\n";
           }
           code += in3 + "while (" + j + " > 0) {\n";
           std::string pj = "(" + j + " - 1)";
           std::vector<std::string> args;
           for (unsigned k = 0; k < n; ++k) {
             prev.push_back(fresh("xs"));
             code += in4 + "const " + prev[k] + ": " + cslTy(rts[k].et) +
                     " = " + outs[k].p + "[" + pos(pj) + "];\n";
             args.push_back(cur[k]);
             args.push_back(prev[k]);
           }
           std::vector<std::string> res;
           if (!regionScalar(op->getRegion(0), args, res, in4)) {
             ok = false;
             return;
           }
           if (res.size() != 1) {
             ok = false;
             err_ = "stablehlo.sort: the comparator must return one i1";
             return;
           }
           code += in4 + "if (" + res[0] + " == 0) { break; }\n";
           for (unsigned k = 0; k < n; ++k)
             code += in4 + sto(outs[k].p, pos(j)) + " = " + prev[k] + ";\n";
           code += in4 + j + " = " + j + " - 1;\n";
           code += in3 + "}\n";
           for (unsigned k = 0; k < n; ++k)
             code += in3 + sto(outs[k].p, pos(j)) + " = " + cur[k] + ";\n";
           code += in2 + "}\n";
         }, &osx);
    if (!ok)
      return false;
  }
  for (unsigned k = 0; k < n; ++k)
    vals[op->getResult(k)] = outs[k];
  return true;
}

/// One window tap along one dimension of reduce_window / convolution: the
/// tap reads position `o*stride + w*wdil - lo` of the operand dilated by
/// `dil` and padded by (lo, hi). Binds the position to a local and returns
/// the operand index in `idx`; when the position can fall into the padding
/// or a dilation hole, `cond` gets the test that it does not (the tap then
/// reads the padding value instead).
static void windowTap(std::string &code, const std::string &ind,
                      const std::string &pos, const std::string &o,
                      const std::string &w, int64_t stride, int64_t wdil,
                      int64_t lo, int64_t dil, int64_t inSize, int64_t outSize,
                      int64_t winSize, std::string &cond, std::string &idx) {
  std::string e;
  auto term = [&](const std::string &v, int64_t k) {
    if (v == "0" || k == 0)
      return;
    e += (e.empty() ? "" : " + ") + (k == 1 ? v : v + "*" + std::to_string(k));
  };
  term(o, stride);
  term(w, wdil);
  if (lo)
    e += (e.empty() ? std::to_string(-lo)
                    : (lo > 0 ? " - " : " + ") + std::to_string(std::abs(lo)));
  if (e.empty())
    e = "0";
  int64_t dilated = (inSize - 1) * dil + 1;
  int64_t minPos = -lo;
  int64_t maxPos = (outSize - 1) * stride + (winSize - 1) * wdil - lo;
  if (dil == 1 && minPos >= 0 && maxPos <= dilated - 1) {
    idx = e == "0" ? "0" : "(" + e + ")";
    return;
  }
  code += ind + "const " + pos + ": " + ixT() + " = " + e + ";\n";
  std::string c;
  if (minPos < 0)
    c = pos + " >= 0";
  if (maxPos > dilated - 1)
    c += (c.empty() ? "" : " and ") + pos + " < " + std::to_string(dilated);
  if (dil != 1) {
    c += (c.empty() ? "" : " and ") + std::string("@bitcast(") + uxT() +
         ", " + pos + ") % " + std::to_string(dil) + " == 0";
    idx = std::string("@bitcast(") + ixT() + ", @bitcast(" + uxT() + ", " +
          pos + ") / " + std::to_string(dil) + ")";
  } else {
    idx = pos;
  }
  if (!c.empty())
    cond += (cond.empty() ? "" : " and ") + c;
}

/// The [rank x 2] (low, high) padding of a windowed op; zeros when absent.
static bool readPadding(mlir::Operation *op, int64_t rank,
                        std::vector<int64_t> &lo, std::vector<int64_t> &hi) {
  lo.assign(rank, 0);
  hi.assign(rank, 0);
  mlir::Attribute a = getAttr(op, "padding");
  if (!a)
    return true;
  std::vector<int64_t> p;
  if (!readI64s(a, p) || (int64_t)p.size() != 2 * rank)
    return false;
  for (int64_t d = 0; d < rank; ++d) {
    lo[d] = p[2 * d];
    hi[d] = p[2 * d + 1];
  }
  return true;
}

/// A per-dimension i64 list attribute, `dflt` in every dimension when absent.
static bool readDims(mlir::Operation *op, const char *name, int64_t rank,
                     int64_t dflt, std::vector<int64_t> &out) {
  mlir::Attribute a = getAttr(op, name);
  if (!a) {
    out.assign(rank, dflt);
    return true;
  }
  return readI64s(a, out) && (int64_t)out.size() == rank;
}

/// stablehlo.reduce_window: for every result position, the reduction body
/// folds the window's elements into the init values, in row-major window
/// order, over the padded, base-dilated operand. A tap that lands in the
/// padding or a dilation hole is skipped. That is XLA's behaviour; the spec
/// text pads with the init value instead, which differs only for an init
/// value that is not the body's identity (measured on XLA:CPU: with init
/// 1.5 and add, every skipped tap is 1.5 less than the spec's reading).
bool PeGen::lowerReduceWindow(mlir::Operation *op, const std::string &ind) {
  unsigned nres = op->getNumResults();
  if (nres == 0 || op->getNumOperands() != 2 * nres ||
      op->getNumRegions() != 1)
    return fail("stablehlo.reduce_window: expects N inputs, N init values "
                "and a body");
  std::vector<TT> rts(nres);
  for (unsigned k = 0; k < nres; ++k)
    if (!typeOf(op->getResult(k), rts[k]))
      return false;
  PV in0 = vals.lookup(op->getOperand(0));
  const auto &ishape = in0.t.shape;
  int64_t rank = ishape.size();
  for (unsigned k = 0; k < nres; ++k)
    if (vals.lookup(op->getOperand(k)).t.shape != ishape ||
        rts[k].shape != rts[0].shape || rts[k].shape.size() != ishape.size())
      return fail("stablehlo.reduce_window: operand / result shapes differ");
  std::vector<int64_t> win, strides, bdil, wdil, lo, hi;
  if (!readDims(op, "window_dimensions", rank, -1, win) ||
      !readDims(op, "window_strides", rank, 1, strides) ||
      !readDims(op, "base_dilations", rank, 1, bdil) ||
      !readDims(op, "window_dilations", rank, 1, wdil) ||
      !readPadding(op, rank, lo, hi))
    return fail("stablehlo.reduce_window: bad window attributes");
  const auto &oshape = rts[0].shape;
  for (int64_t d = 0; d < rank; ++d) {
    if (win[d] < 1 || strides[d] < 1 || bdil[d] < 1 || wdil[d] < 1)
      return fail("stablehlo.reduce_window: bad window attributes");
    int64_t padded = (ishape[d] - 1) * bdil[d] + 1 + lo[d] + hi[d];
    int64_t dwin = (win[d] - 1) * wdil[d] + 1;
    int64_t want = padded < dwin ? 0 : (padded - dwin) / strides[d] + 1;
    if (oshape[d] != want)
      return fail("stablehlo.reduce_window: result shape does not match the "
                  "window attributes");
  }
  std::vector<PV> outs;
  for (unsigned k = 0; k < nres; ++k)
    outs.push_back(newBuf(rts[k]));
  auto ost = stridesOf(oshape);
  bool ok = true;
  nest(oshape, ind,
       [&](const std::vector<std::string> &ov, const std::string &in2) {
         std::vector<std::string> accs;
         for (unsigned k = 0; k < nres; ++k) {
           PV init = vals.lookup(op->getOperand(nres + k));
           accs.push_back(fresh("xr"));
           code += in2 + "var " + accs[k] + ": " + cslTy(rts[k].et) + " = " +
                   atv(init, zerosIdx(init)) + ";\n";
         }
         nest(win, in2,
              [&](const std::vector<std::string> &wv, const std::string &in3) {
                std::string cond;
                std::vector<std::string> iv(rank);
                for (int64_t d = 0; d < rank; ++d)
                  windowTap(code, in3, fresh("xs"), ov[d], wv[d], strides[d],
                            wdil[d], lo[d], bdil[d], ishape[d], oshape[d],
                            win[d], cond, iv[d]);
                // A tap in the padding or a dilation hole is skipped.
                std::string in4 = in3;
                if (!cond.empty()) {
                  code += in3 + "if (" + cond + ") {\n";
                  in4 += "  ";
                }
                std::vector<std::string> args = accs;
                for (unsigned k = 0; k < nres; ++k) {
                  PV x = vals.lookup(op->getOperand(k));
                  std::string v = fresh("xs");
                  code += in4 + "const " + v + ": " + cslTy(x.t.et) + " = " +
                          atv(x, iv) + ";\n";
                  args.push_back(v);
                }
                std::vector<std::string> res;
                if (!regionScalar(op->getRegion(0), args, res, in4)) {
                  ok = false;
                  return;
                }
                if (res.size() != nres) {
                  ok = false;
                  err_ = "stablehlo.reduce_window: body result count mismatch";
                  return;
                }
                for (unsigned k = 0; k < nres; ++k)
                  code += in4 + accs[k] + " = " + res[k] + ";\n";
                if (!cond.empty())
                  code += in3 + "}\n";
              });
         for (unsigned k = 0; k < nres; ++k)
           code += in2 + sto(outs[k].p, linear(ov, ost)) + " = " + accs[k] +
                   ";\n";
       });
  if (!ok)
    return false;
  for (unsigned k = 0; k < nres; ++k)
    vals[op->getResult(k)] = outs[k];
  return true;
}

/// stablehlo.convolution, every attribute of the spec: window strides,
/// padding (negative crops), lhs (base) and rhs (window) dilation, window
/// reversal, feature_group_count and batch_group_count, any dimension
/// layout. Each result element is one dot product over the kernel's input
/// features and spatial window; a tap in the padding or a dilation hole
/// contributes nothing (the spec pads with zero).
bool PeGen::lowerConvolution(mlir::Operation *op, const std::string &ind) {
  TT t;
  if (!typeOf(op->getResult(0), t))
    return false;
  if (op->getNumOperands() != 2)
    return fail("stablehlo.convolution expects lhs and rhs");
  PV l = vals.lookup(op->getOperand(0));
  PV k = vals.lookup(op->getOperand(1));
  if (t.et == ET::I1 || l.t.et != t.et || k.t.et != t.et)
    return fail("stablehlo.convolution: mixed or i1 element types are not "
                "supported");
  int64_t rank = t.shape.size();
  if ((int64_t)l.t.shape.size() != rank || (int64_t)k.t.shape.size() != rank)
    return fail("stablehlo.convolution: operands and result must have the "
                "same rank");
  // Dimension numbers: flat attributes (bytecode_to_text.py expands the
  // #stablehlo.conv form), or a dictionary.
  auto dn = mlir::dyn_cast_or_null<mlir::DictionaryAttr>(
      getAttr(op, "dimension_numbers"));
  auto get = [&](const char *name) -> mlir::Attribute {
    return dn ? dn.get(name) : getAttr(op, name);
  };
  auto intOf = [&](const char *name, int64_t &o) {
    auto a = mlir::dyn_cast_or_null<mlir::IntegerAttr>(get(name));
    if (!a)
      return false;
    o = a.getInt();
    return o >= 0 && o < rank;
  };
  int64_t ib, ifd, kif, kof, ob, of;
  std::vector<int64_t> isp, ksp, osp;
  if (!intOf("input_batch_dimension", ib) ||
      !intOf("input_feature_dimension", ifd) ||
      !intOf("kernel_input_feature_dimension", kif) ||
      !intOf("kernel_output_feature_dimension", kof) ||
      !intOf("output_batch_dimension", ob) ||
      !intOf("output_feature_dimension", of) ||
      !readI64s(get("input_spatial_dimensions"), isp) ||
      !readI64s(get("kernel_spatial_dimensions"), ksp) ||
      !readI64s(get("output_spatial_dimensions"), osp))
    return fail("stablehlo.convolution: unrecognized dimension numbers");
  int64_t S = isp.size();
  if ((int64_t)ksp.size() != S || (int64_t)osp.size() != S || S + 2 != rank)
    return fail("stablehlo.convolution: spatial dimension counts differ");
  std::vector<int64_t> strides, ldil, rdil, lo, hi;
  if (!readDims(op, "window_strides", S, 1, strides) ||
      !readDims(op, "lhs_dilation", S, 1, ldil) ||
      !readDims(op, "rhs_dilation", S, 1, rdil) ||
      !readPadding(op, S, lo, hi))
    return fail("stablehlo.convolution: bad window attributes");
  std::vector<bool> rev(S, false);
  if (mlir::Attribute ra = getAttr(op, "window_reversal")) {
    if (auto ba = mlir::dyn_cast<mlir::DenseBoolArrayAttr>(ra)) {
      if ((int64_t)ba.size() != S)
        return fail("stablehlo.convolution: bad window_reversal");
      for (int64_t d = 0; d < S; ++d)
        rev[d] = ba[d];
    } else if (auto ea = mlir::dyn_cast<mlir::DenseElementsAttr>(ra)) {
      if ((int64_t)ea.getNumElements() != S)
        return fail("stablehlo.convolution: bad window_reversal");
      int64_t d = 0;
      for (bool b : ea.getValues<bool>())
        rev[d++] = b;
    } else {
      return fail("stablehlo.convolution: unrecognized window_reversal " +
                  attrText(ra));
    }
  }
  auto cnt = [&](const char *name, int64_t &o) {
    mlir::Attribute a = getAttr(op, name);
    o = 1;
    if (!a)
      return true;
    auto ia = mlir::dyn_cast<mlir::IntegerAttr>(a);
    if (!ia)
      return false;
    o = ia.getInt();
    return o >= 1;
  };
  int64_t G, B;
  if (!cnt("feature_group_count", G) || !cnt("batch_group_count", B))
    return fail("stablehlo.convolution: bad group counts");
  const auto &ls = l.t.shape, &ks = k.t.shape, &rs = t.shape;
  int64_t N = ls[ib], Cin = ls[ifd], Kin = ks[kif], Cout = ks[kof];
  if (G > 1 && B > 1)
    return fail("stablehlo.convolution: feature and batch grouping together");
  if (Cin != Kin * G || Cin % G || Cout % G || N % B || Cout % B ||
      rs[ob] != N / B || rs[of] != Cout)
    return fail("stablehlo.convolution: feature / batch extents do not match "
                "the group counts");
  for (int64_t d = 0; d < S; ++d) {
    if (strides[d] < 1 || ldil[d] < 1 || rdil[d] < 1)
      return fail("stablehlo.convolution: bad window attributes");
    int64_t padded = (ls[isp[d]] - 1) * ldil[d] + 1 + lo[d] + hi[d];
    int64_t dwin = (ks[ksp[d]] - 1) * rdil[d] + 1;
    int64_t want = padded < dwin ? 0 : (padded - dwin) / strides[d] + 1;
    if (rs[osp[d]] != want)
      return fail("stablehlo.convolution: result shape does not match the "
                  "window attributes");
  }
  int64_t outPerGroup = Cout / (G > 1 ? G : B);
  std::vector<int64_t> wshape{Kin};
  for (int64_t d = 0; d < S; ++d)
    wshape.push_back(ks[ksp[d]]);
  auto ost = stridesOf(rs);
  PV r = newBuf(t);
  nest(rs, ind,
       [&](const std::vector<std::string> &rv, const std::string &in2) {
         const std::string &bo = rv[ob], &fo = rv[of];
         // The group of this output feature: its input features (feature
         // grouping) or its input batch slice (batch grouping).
         std::string grp;
         if (G > 1 || B > 1) {
           if (fo == "0") {
             grp = "0";
           } else {
             grp = fresh("xs");
             code += in2 + "const " + grp + ": " + ixT() + " = @bitcast(" +
                     ixT() + ", @bitcast(" + uxT() + ", " + fo + ") / " +
                     std::to_string(outPerGroup) + ");\n";
           }
         }
         std::string bin = bo;
         if (B > 1 && grp != "0")
           bin = "(" + grp + "*" + std::to_string(N / B) +
                 (bo == "0" ? "" : " + " + bo) + ")";
         std::string acc = fresh("xr");
         code += in2 + "var " + acc + ": " + cslTy(t.et) + " = " +
                 zeroOf(t.et) + ";\n";
         nest(wshape, in2,
              [&](const std::vector<std::string> &wv, const std::string &in3) {
                std::vector<std::string> lv(rank, "0"), kv(rank, "0");
                lv[ib] = bin;
                const std::string &ki = wv[0];
                std::string fin = ki;
                if (G > 1 && grp != "0")
                  fin = "(" + grp + "*" + std::to_string(Kin) +
                        (ki == "0" ? "" : " + " + ki) + ")";
                lv[ifd] = fin;
                kv[kif] = ki;
                kv[kof] = fo;
                std::string cond;
                for (int64_t d = 0; d < S; ++d) {
                  const std::string &w = wv[d + 1];
                  int64_t K = ks[ksp[d]];
                  kv[ksp[d]] = !rev[d] || K == 1
                                   ? w
                                   : "(" + std::to_string(K - 1) + " - " + w +
                                         ")";
                  windowTap(code, in3, fresh("xs"), rv[osp[d]], w,
                            strides[d], rdil[d], lo[d], ldil[d], ls[isp[d]],
                            rs[osp[d]], K, cond, lv[isp[d]]);
                }
                std::string upd = acc + " = " + acc + " + " + atv(l, lv) +
                                  " * " + atv(k, kv) + ";";
                if (cond.empty())
                  code += in3 + upd + "\n";
                else
                  code += in3 + "if (" + cond + ") { " + upd + " }\n";
              });
         code += in2 + sto(r.p, linear(rv, ost)) + " = " + acc + ";\n";
       });
  vals[op->getResult(0)] = r;
  return true;
}

/// chlo.top_k: the k largest elements of each row (the last dimension), in
/// descending order, and their indices. The order is XLA's: floats in IEEE
/// totalOrder (+NaN above +inf, -0 below +0), unsigned integers unsigned,
/// equal keys by increasing index. Each step selects the largest element
/// below the previous pick in (key, -index) order, so no scratch is needed.
bool PeGen::lowerTopK(mlir::Operation *op, const std::string &ind) {
  if (op->getNumOperands() != 1 || op->getNumResults() != 2)
    return fail("chlo.top_k expects one operand and two results");
  TT vt, it;
  if (!typeOf(op->getResult(0), vt) || !typeOf(op->getResult(1), it))
    return false;
  PV in = vals.lookup(op->getOperand(0));
  auto ka = mlir::dyn_cast_or_null<mlir::IntegerAttr>(getAttr(op, "k"));
  if (!ka)
    return fail("chlo.top_k without a k");
  int64_t k = ka.getInt();
  if (in.t.shape.empty() || it.et != ET::I32 || in.t.et == ET::I1)
    return fail("chlo.top_k: needs a ranked float or integer operand and "
                "i32 indices");
  int64_t nrow = in.t.shape.back();
  if (k < 0 || k > nrow || vt.shape.back() != k || it.shape != vt.shape)
    return fail("chlo.top_k: bad k or result shapes");
  if (k == 0)
    return fail("chlo.top_k with k = 0 is not supported");
  int64_t rows = in.t.n / nrow;
  PV src = in;
  if (!isContiguous(in) || in.splat) {
    src = newBuf(in.t);
    copyAll(src, in, ind);
  }
  // The comparison key of an element and its CSL type.
  NK nk = in.t.nk;
  std::string kt;
  auto key = [&](const std::string &x) -> std::string {
    if (in.t.et == ET::F32) {
      kt = "i32";
      return "sh_tokey(" + x + ")";
    }
    if (isWordUnsigned(nk)) {
      kt = in.t.et == ET::I64 ? "u64" : "u32";
      return "@bitcast(" + kt + ", " + x + ")";
    }
    kt = cslTy(in.t.et);
    return x;
  };
  key("x");
  PV rv = newBuf(vt), ri = newBuf(it);
  std::string row = rows == 1 ? "" : fresh("xi");
  std::string in2 = ind;
  if (!row.empty()) {
    code += ind + forRange(rows) + " |" + row + "| {\n";
    in2 += "  ";
  }
  auto base = [&](int64_t n) {
    return row.empty() ? std::string("0")
                       : std::string("@as(") + ixT() + ", " + row + ") * " +
                             std::to_string(n);
  };
  std::string pk = fresh("xs"), pi = fresh("xs"), j = fresh("xi"),
              bk = fresh("xs"), bi = fresh("xs"), e = fresh("xi"),
              kk = fresh("xs");
  std::string in3 = in2 + "  ", in4 = in3 + "  ";
  code += in2 + "var " + pk + ": " + kt + " = 0;\n";
  code += in2 + "var " + pi + ": " + ixT() + " = -1;\n";
  code += in2 + forRange(k) + " |" + j + "| {\n";
  code += in3 + "var " + bk + ": " + kt + " = 0;\n";
  code += in3 + "var " + bi + ": " + ixT() + " = -1;\n";
  code += in3 + forRange(nrow) + " |" + e + "| {\n";
  code += in4 + "const " + kk + ": " + kt + " = " +
          key(at(src, base(nrow) + " + " + e)) + ";\n";
  code += in4 + "if ((" + pi + " < 0 or " + kk + " < " + pk + " or (" + kk +
          " == " + pk + " and " + e + " > " + pi + ")) and (" + bi +
          " < 0 or " + kk + " > " + bk + ")) { " + bk + " = " + kk + "; " +
          bi + " = " + e + "; }\n";
  code += in3 + "}\n";
  code += in3 + sto(rv.p, base(k) + " + " + j) + " = " +
          at(src, base(nrow) + " + " + bi) + ";\n";
  code += in3 + sto(ri.p, base(k) + " + " + j) + " = @as(i32, " + bi +
          ");\n";
  code += in3 + pk + " = " + bk + ";\n";
  code += in3 + pi + " = " + bi + ";\n";
  code += in2 + "}\n";
  if (!row.empty())
    code += ind + "}\n";
  if (src.buf != in.buf || src.p != in.p)
    release(src);
  vals[op->getResult(0)] = rv;
  vals[op->getResult(1)] = ri;
  return true;
}

/// Rounds the narrow-typed results of an op that makes new values (a dot,
/// a reduction, a convolution, iota, a scatter combiner, ...) back to their
/// type, in place: the op computed them in f32 / i32 (XLA's convention for
/// bf16 dots and reductions: accumulate wide, round the result). Elementwise
/// ops round inline; ops that only move or select values need nothing.
bool PeGen::snapResults(mlir::Operation *op, const std::string &ind) {
  llvm::StringRef nm = op->getName().getStringRef();
  static const char *kMoves[] = {
      "stablehlo.constant", "stablehlo.reshape", "stablehlo.broadcast_in_dim",
      "stablehlo.transpose", "stablehlo.slice", "stablehlo.reverse",
      "stablehlo.pad", "stablehlo.concatenate", "stablehlo.gather",
      "stablehlo.dynamic_slice", "stablehlo.dynamic_update_slice",
      "stablehlo.sort", "stablehlo.while", "stablehlo.if", "stablehlo.case",
      "chlo.top_k",
      "stablehlo.bitcast_convert"};
  if (isElementwise(nm))
    return true;
  for (const char *m : kMoves)
    if (nm == m)
      return true;
  for (mlir::Value r : op->getResults()) {
    auto it = vals.find(r);
    if (it == vals.end() || it->second.t.nk == NK::None)
      continue;
    PV v = it->second;
    if (snapExpr(v.t.nk, "x") == "x")
      continue; // ui32 / ui64: the word wraps by itself
    if (v.splat) {
      vals[r] = splatOf(v.t, snapExpr(v.t.nk, v.s), ind);
      continue;
    }
    // Tier 6: virtual values (iota, cheap elementwise maps) are evaluated
    // lazily at each read site; evalVX applies snapExpr for narrow types
    // there. Exempt them from the plain-buffer rounding pass — they have
    // no buffer to round in place.
    if (isVirtual(v))
      continue;
    if (!isPlain(v))
      return fail("internal error: rounding a view result of '" + nm.str() +
                  "'");
    if (v.t.n == 1)
      code += ind + v.p + "[0] = " + snapExpr(v.t.nk, v.p + "[0]") + ";\n";
    else
      code += ind + forRange(v.t.n) + " |xe| {\n" + ind + "  " +
              sto(v.p, "xe") + " = " + snapExpr(v.t.nk, v.p + "[xe]") +
              ";\n" + ind + "}\n";
  }
  return true;
}

/// A bitcast_convert that widens the rank: each byte (ui8 / i8) unpacks into
/// two f4E2M1FN values, low nibble first.
bool PeGen::lowerUnpackBitcast(mlir::Operation *op, const std::string &ind) {
  TT t;
  if (!typeOf(op->getResult(0), t))
    return false;
  PV in = vals.lookup(op->getOperand(0));
  std::vector<int64_t> want = in.t.shape;
  want.push_back(2);
  if ((in.t.nk != NK::U8 && in.t.nk != NK::I8) || t.nk != NK::F4E2M1FN ||
      t.shape != want)
    return fail("stablehlo.bitcast_convert from " +
                typeStr(op->getOperand(0).getType()) + " to " +
                typeStr(op->getResult(0).getType()) +
                " is not supported (only bytes to pairs of f4E2M1FN)");
  auto ost = stridesOf(t.shape);
  PV r = newBuf(t);
  nest(in.t.shape, ind,
       [&](const std::vector<std::string> &iv, const std::string &in2) {
         std::string x = fresh("xs");
         code += in2 + "const " + x + ": u32 = @bitcast(u32, " + atv(in, iv) +
                 ");\n";
         for (int j = 0; j < 2; ++j) {
           std::vector<std::string> ov = iv;
           ov.push_back(std::to_string(j));
           code += in2 + sto(r.p, linear(ov, ost)) + " = sh_dec_e2m1(" +
                   "@bitcast(i32, " + x + (j ? " >> 4" : "") + "));\n";
         }
       });
  vals[op->getResult(0)] = r;
  return true;
}

/// Every value `op` reads: its operands and the values its regions use that
/// are defined outside it (a while body may read outer values directly).
static void forEachUse(mlir::Operation *op,
                       const std::function<void(mlir::Value)> &fn) {
  for (mlir::Value o : op->getOperands())
    fn(o);
  op->walk([&](mlir::Operation *inner) {
    if (inner == op)
      return;
    for (mlir::Value o : inner->getOperands()) {
      mlir::Operation *owner =
          mlir::isa<mlir::BlockArgument>(o)
              ? mlir::cast<mlir::BlockArgument>(o).getOwner()->getParentOp()
              : o.getDefiningOp();
      if (!owner || !op->isAncestor(owner))
        fn(o);
    }
  });
}

bool PeGen::lowerSeq(llvm::ArrayRef<mlir::Operation *> ops,
                     const std::string &ind,
                     const llvm::DenseSet<mlir::Value> &keep,
                     const llvm::DenseSet<mlir::Value> *owned) {
  // Last use of every value in this sequence. Values in `keep` (results the
  // caller still needs) and, inside a loop body, values the body does not
  // own (outer values and the loop state, read again next iteration) are
  // never released here.
  llvm::DenseMap<mlir::Value, size_t> last;
  for (size_t k = 0; k < ops.size(); ++k)
    forEachUse(ops[k], [&](mlir::Value v) { last[v] = k; });
  for (size_t k = 0; k < ops.size(); ++k) {
    mlir::Operation *op = ops[k];
    llvm::DenseSet<mlir::Value> dying;
    forEachUse(op, [&](mlir::Value v) {
      if (last.lookup(v) == k && !keep.contains(v) &&
          (!owned || owned->contains(v)))
        dying.insert(v);
    });
    llvm::DenseSet<mlir::Value> wasDying = dying;
    code += ind + "// " + op->getName().getStringRef().str() + "\n";
    size_t codeBefore = code.size();
    if (!lowerOp(op, ind, dying) || !snapResults(op, ind))
      return false;
    if (grp > 1 && std::getenv("CEREBRASSTABLEHLO_SPMD_DEBUG")) {
      llvm::errs() << "  " << op->getName().getStringRef();
      for (mlir::Value r : op->getResults()) {
        llvm::errs() << " " << typeStr(r.getType()) << " ";
        PV v = vals.lookup(r);
        if (isVirtual(v))
          llvm::errs() << "virtual";
        else if (v.splat)
          llvm::errs() << "splat";
        else {
          Plc p = plcOf(r);
          llvm::errs() << "{";
          for (auto &g : p.dg)
            llvm::errs() << g.dim << ":" << g.blk << "x" << g.cnt << " ";
          llvm::errs() << "}";
        }
      }
      size_t lines = 0;
      for (size_t q = codeBefore; q < code.size(); ++q)
        lines += code[q] == '\n';
      int64_t live = 0, all = 0;
      for (const Buf &b : bufs) {
        all += b.cap * elemBytes(b.word);
        if (b.refs)
          live += b.cap * elemBytes(b.word);
      }
      llvm::errs() << " live " << live << " pool " << all;
      llvm::errs() << " +" << lines << " lines"
                   << (code.find("grp_bcast", codeBefore) != std::string::npos
                           ? " ROT"
                           : "")
                   << "\n";
    }
    if (viewMisuse)
      return fail("internal error: a strided view reached flat indexing in "
                  "'" + op->getName().getStringRef().str() + "'");
    for (mlir::Value o : dying)
      release(vals[o]);
    for (mlir::Value o : wasDying)
      deadVals.insert(o);
    // Results nothing reads (a dead op in a loop body, an unused result of a
    // multi-result op) free their buffers right away.
    for (mlir::Value r : op->getResults())
      if (!last.count(r) && !keep.contains(r) && vals.count(r)) {
        release(vals[r]);
        deadVals.insert(r);
      }
    // Values defined inside the op's regions (a while's state arguments, a
    // branch's results, a loop body's views) cannot be named after it: they
    // no longer hold an array against an in-place update. Without this, a
    // while result held in a host input (its state took the input over, or
    // a pass-through slot) was copied by the first in-place update after
    // the loop.
    if (op->getNumRegions())
      op->walk([&](mlir::Block *blk) {
        for (mlir::BlockArgument a : blk->getArguments())
          deadVals.insert(a);
        for (mlir::Operation &o : *blk)
          for (mlir::Value r : o.getResults())
            deadVals.insert(r);
      });
  }
  return true;
}

void PeGen::copyInto(const PV &dst, const PV &src, const std::string &ind) {
  copyAll(dst, src, ind);
}

bool PeGen::lowerWhile(mlir::Operation *op, const std::string &ind,
                       llvm::DenseSet<mlir::Value> &dying) {
  unsigned n = op->getNumOperands();
  if (op->getNumRegions() != 2 || op->getNumResults() != n)
    return fail("stablehlo.while: expects N operands, N results, cond and "
                "body regions");
  mlir::Region &condR = op->getRegion(0), &bodyR = op->getRegion(1);
  if (!condR.hasOneBlock() || !bodyR.hasOneBlock())
    return fail("stablehlo.while: regions must have one block");
  mlir::Block &cb = condR.front(), &bb = bodyR.front();
  if (cb.getNumArguments() != n || bb.getNumArguments() != n)
    return fail("stablehlo.while: region argument count mismatch");

  if (!bb.mightHaveTerminator() || !cb.mightHaveTerminator())
    return fail("stablehlo.while: regions need terminators");
  mlir::Operation *bterm0 = bb.getTerminator();
  if (bterm0->getNumOperands() != n)
    return fail("stablehlo.while: bad region terminators");
  // A pass-through slot (the body returns its argument k unchanged as
  // result k: a loop-invariant operand carried along) reads its init value
  // directly — no state buffer, no copy per iteration. Nothing writes it:
  // the body argument is a terminator operand, so never released or updated
  // in place inside the body, and the reference taken here keeps the init's
  // buffer from being reused while the loop result is alive.
  std::vector<bool> pass(n, false);
  for (unsigned k = 0; k < n; ++k)
    pass[k] = bterm0->getOperand(k) == bb.getArgument(k);
  // SPMD: each carried value keeps one placement through the loop (its
  // init's when split, else whole when small, else a fresh split); inits
  // and body results in another placement are brought to it.
  std::vector<Plc> stp(n);
  std::vector<Bind> wbinds;
  std::vector<PV> wtemps;
  if (grp > 1) {
    for (unsigned k = 0; k < n; ++k) {
      mlir::Value init = op->getOperand(k);
      TT g;
      if (!typeOf(op->getResult(k), g, true))
        return false;
      if (unplaced.contains(init))
        adopt(init, smallT(g) ? Plc() : fresh(g));
      PV iv = vals.lookup(init);
      bool split = !iv.splat && !isVirtual(iv) && plcs.count(init);
      Plc p = split ? plcOf(init) : (pass[k] || smallT(g)) ? Plc() : fresh(g);
      if (split && !pass[k] && (weak(p, g) || refines(p, fresh(g))))
        p = fresh(g);
      stp[k] = p;
      if (!pass[k] && (iv.splat || isVirtual(iv) || !samePlc(plcOf(init), p)))
        bindOperand(op, k, p, ind, dying, wbinds, wtemps);
      setPlc(op->getResult(k), p);
      setPlc(cb.getArgument(k), p);
      setPlc(bb.getArgument(k), p);
    }
  }
  // The loop state: one buffer per carried value, filled from the inits. An
  // init this loop reads last hands over its buffer instead of being copied.
  std::vector<PV> st;
  // Values the condition or body read directly (outer values): an init
  // among them must keep its own array, since the regions read it while the
  // state changes.
  llvm::DenseSet<mlir::Value> outerReads;
  op->walk([&](mlir::Operation *inner) {
    if (inner == op)
      return;
    for (mlir::Value o : inner->getOperands()) {
      mlir::Operation *owner =
          mlir::isa<mlir::BlockArgument>(o)
              ? mlir::cast<mlir::BlockArgument>(o).getOwner()->getParentOp()
              : o.getDefiningOp();
      if (!owner || !op->isAncestor(owner))
        outerReads.insert(o);
    }
  });
  for (unsigned k = 0; k < n; ++k) {
    TT t;
    if (!typeOf(op->getResult(k), t))
      return false;
    mlir::Value init = op->getOperand(k);
    PV iv = vals.lookup(init);
    if (pass[k]) {
      PV s = iv;
      s.t = t;
      if (s.buf >= 0)
        ++bufs[s.buf].refs;
      st.push_back(s);
      continue;
    }
    unsigned uses = 0;
    for (mlir::Value o : op->getOperands())
      uses += o == init;
    // A splat init (or a shared one) gets its own buffer; otherwise the
    // last reader takes the init's buffer (resultFrom).
    if (iv.splat || uses != 1 || outerReads.contains(init)) {
      PV s = newBuf(t);
      copyInto(s, iv, ind);
      st.push_back(s);
      continue;
    }
    bool took = dying.contains(init);
    st.push_back(resultFrom(iv, init, op, t, ind, dying));
    // Taken over: the init is dead from here on, so it no longer blocks
    // in-place updates of a host-input array that now backs the state.
    if (took && !dying.contains(init))
      deadVals.insert(init);
  }
  // Region ops and terminator; the values each region owns.
  auto split = [&](mlir::Block &b, std::vector<mlir::Operation *> &ops,
                   mlir::Operation *&term,
                   llvm::DenseSet<mlir::Value> &owned) {
    for (mlir::Operation &o : b) {
      if (&o == b.getTerminator()) {
        term = &o;
        continue;
      }
      ops.push_back(&o);
      for (mlir::Value r : o.getResults())
        owned.insert(r);
    }
  };
  std::vector<mlir::Operation *> cops, bops;
  mlir::Operation *cterm = nullptr, *bterm = nullptr;
  llvm::DenseSet<mlir::Value> cown, bown;
  split(cb, cops, cterm, cown);
  split(bb, bops, bterm, bown);
  // The body may consume its state in place (a dynamic_update_slice or
  // scatter of a carried cache writes straight into the state buffer):
  // its arguments are released at their last use like any body value. The
  // condition only reads the state.
  for (unsigned k = 0; k < n; ++k)
    bown.insert(bb.getArgument(k));
  if (!cterm || cterm->getNumOperands() != 1 || !bterm ||
      bterm->getNumOperands() != n)
    return fail("stablehlo.while: bad region terminators");

  std::string in2 = ind + "  ";
  code += ind + "while (true) {\n";
  for (unsigned k = 0; k < n; ++k) {
    vals[cb.getArgument(k)] = st[k];
    vals[bb.getArgument(k)] = st[k];
  }
  // Condition.
  {
    llvm::DenseSet<mlir::Value> keep{cterm->getOperand(0)};
    if (!lowerSeq(cops, in2, keep, &cown))
      return false;
    PV c = vals.lookup(cterm->getOperand(0));
    if (c.t.et != ET::I1 || c.t.n != 1)
      return fail("stablehlo.while: condition must be a scalar i1");
    code += in2 + "if (" + at(c, "0") + " == 0) { break; }\n";
    if (cown.contains(cterm->getOperand(0)))
      release(c);
    // The condition's arguments alias the state; the next read of them is
    // the next iteration's condition, after the body has produced the new
    // state. They do not hold the state against in-place updates.
    for (unsigned k = 0; k < n; ++k)
      deadVals.insert(cb.getArgument(k));
  }
  // Body, then the new state. A result that lives in another carried
  // value's buffer (the body returns its arguments permuted, a reshape of
  // one, or a value computed in a state buffer freed earlier in the body)
  // goes through a temporary first so no state is overwritten before it is
  // read. The state buffers are reserved again first, so the temporaries
  // land elsewhere.
  {
    llvm::DenseSet<mlir::Value> keep;
    for (mlir::Value v : bterm->getOperands())
      keep.insert(v);
    if (!lowerSeq(bops, in2, keep, &bown))
      return false;
    code += in2 + "// loop state <- body results\n";
    for (unsigned k = 0; k < n; ++k)
      if (!pass[k] && st[k].buf >= 0)
        ++bufs[st[k].buf].refs;
    std::vector<PV> res, temps;
    for (unsigned k = 0; k < n; ++k)
      res.push_back(vals.lookup(bterm->getOperand(k)));
    std::vector<PV> btemps;
    if (grp > 1)
      for (unsigned k = 0; k < n; ++k) {
        if (pass[k])
          continue;
        mlir::Value bv = bterm->getOperand(k);
        ensurePlaced(bv);
        res[k] = vals.lookup(bv);
        Plc cur = res[k].splat || isVirtual(res[k]) ? Plc() : plcOf(bv);
        if (res[k].splat || isVirtual(res[k]) || !samePlc(cur, stp[k])) {
          TT g;
          typeOf(op->getResult(k), g, true);
          res[k] = frameOfPV(res[k], g, cur, stp[k], in2, btemps);
        }
      }
    // Already in place: the result is the state buffer itself.
    auto inPlace = [&](unsigned k) {
      return isPlain(res[k]) && res[k].p == st[k].p;
    };
    for (unsigned k = 0; k < n; ++k) {
      if (pass[k] || res[k].splat || inPlace(k))
        continue;
      bool clash = false;
      for (unsigned j = 0; j < n; ++j)
        clash |= !pass[j] && res[k].p == st[j].p &&
                 (j != k || isView(res[k]));
      if (!clash)
        continue;
      PV tmp = newBuf(res[k].t);
      copyInto(tmp, res[k], in2);
      temps.push_back(tmp);
      res[k] = tmp;
    }
    for (unsigned k = 0; k < n; ++k)
      if (!pass[k] && !inPlace(k))
        copyInto(st[k], res[k], in2);
    for (const PV &t : temps)
      release(t);
    for (const PV &t : btemps)
      release(t);
    // Body values the new state was copied from. A pass-through argument is
    // the init's reference held by the loop result: kept.
    llvm::DenseSet<mlir::Value> released;
    for (unsigned k = 0; k < n; ++k)
      if (pass[k])
        released.insert(bb.getArgument(k));
    for (mlir::Value v : bterm->getOperands())
      if (bown.contains(v) && released.insert(v).second)
        release(vals[v]);
    // After the loop each state buffer belongs to the while's result alone.
    for (unsigned k = 0; k < n; ++k)
      if (!pass[k] && st[k].buf >= 0)
        bufs[st[k].buf].refs = 1;
  }
  code += ind + "}\n";
  for (unsigned k = 0; k < n; ++k)
    vals[op->getResult(k)] = st[k];
  unbind(wbinds, wtemps, dying);
  return true;
}

/// stablehlo.if / stablehlo.case: a CSL if / else-if chain on the PE. Each
/// result gets one buffer, allocated before the branches so no branch's
/// scratch lands in it; each branch computes its values (its scratch is
/// released at the end of the branch, so the branches share it — only one
/// runs) and copies them into the result buffers. A case index outside
/// [0, N) runs the last branch, as the spec says.
bool PeGen::lowerBranches(mlir::Operation *op, const std::string &ind) {
  bool isIf = op->getName().getStringRef() == "stablehlo.if";
  const char *name = isIf ? "stablehlo.if" : "stablehlo.case";
  unsigned nb = op->getNumRegions();
  if (op->getNumOperands() != 1 || nb == 0 || (isIf && nb != 2))
    return fail(std::string(name) +
                ": expects one predicate / index operand and its branches");
  PV sel = vals.lookup(op->getOperand(0));
  if (sel.t.n != 1 || sel.t.et != (isIf ? ET::I1 : ET::I32))
    return fail(std::string(name) + (isIf ? ": predicate must be a scalar i1"
                                          : ": index must be a scalar i32"));
  std::vector<PV> res;
  std::vector<Plc> rp;
  for (mlir::Value r : op->getResults()) {
    TT t;
    if (grp > 1) {
      // SPMD: each result whole when small, else split.
      TT g;
      if (!typeOf(r, g, true))
        return false;
      rp.push_back(smallT(g) ? Plc() : fresh(g));
      setPlc(r, rp.back());
    }
    if (!typeOf(r, t))
      return false;
    res.push_back(newBuf(t));
  }
  std::string sv = fresh("xs");
  code += ind + "var " + sv + ": i32 = " + atv(sel, zerosIdx(sel)) + ";\n";
  std::string in2 = ind + "  ";
  for (unsigned b = 0; b < nb; ++b) {
    mlir::Region &reg = op->getRegion(b);
    if (!reg.hasOneBlock() || reg.front().getNumArguments() != 0)
      return fail(std::string(name) +
                  ": branches must be one block without arguments");
    mlir::Block &blk = reg.front();
    // Branch order: `if` runs region 0 when the predicate is true.
    std::string head;
    if (isIf)
      head = b == 0 ? "if (" + sv + " != 0) {\n" : "} else {\n";
    else if (nb == 1)
      head = "{\n";
    else if (b == 0)
      head = "if (" + sv + " == 0) {\n";
    else if (b + 1 < nb)
      head = "} else if (" + sv + " == " + std::to_string(b) + ") {\n";
    else
      head = "} else {\n";
    code += ind + head;
    std::vector<mlir::Operation *> ops;
    llvm::DenseSet<mlir::Value> owned;
    mlir::Operation *term = blk.mightHaveTerminator() ? blk.getTerminator()
                                                      : nullptr;
    if (!term || term->getNumOperands() != op->getNumResults())
      return fail(std::string(name) + ": branch must return one value per "
                                      "result");
    for (mlir::Operation &o : blk) {
      if (&o == term)
        continue;
      ops.push_back(&o);
      for (mlir::Value r : o.getResults())
        owned.insert(r);
    }
    llvm::DenseSet<mlir::Value> keep;
    for (mlir::Value v : term->getOperands())
      keep.insert(v);
    if (!lowerSeq(ops, in2, keep, &owned))
      return false;
    std::vector<PV> btemps;
    for (unsigned k = 0; k < res.size(); ++k) {
      mlir::Value tv = term->getOperand(k);
      PV v = vals.lookup(tv);
      if (grp > 1) {
        ensurePlaced(tv);
        v = vals.lookup(tv);
        TT g;
        typeOf(op->getResult(k), g, true);
        Plc cur = v.splat || isVirtual(v) ? Plc() : plcOf(tv);
        v = frameOfPV(v, g, cur, rp[k], in2, btemps);
      }
      if (v.t.n != res[k].t.n || v.t.et != res[k].t.et)
        return fail(std::string(name) + ": branch result type mismatch");
      copyInto(res[k], v, in2);
    }
    for (const PV &t : btemps)
      release(t);
    llvm::DenseSet<mlir::Value> released;
    for (mlir::Value v : term->getOperands())
      if (owned.contains(v) && released.insert(v).second) {
        release(vals[v]);
        deadVals.insert(v);
      }
  }
  code += ind + "}\n";
  for (unsigned k = 0; k < res.size(); ++k)
    vals[op->getResult(k)] = res[k];
  return true;
}

//===-- SPMD groups (DESIGN.md §3.5) ---------------------------------------===//
//
// A result whose cone does not fit one PE runs on a group of ranks (PEs on
// the composer's snake) that all execute the same region. Every value has a
// placement (Plc): held whole by every rank (replicated, "R"), or split into
// blocks along some dimensions (a block distribution over the ranks). The
// region's code works on each rank's block — the loop extents of a split
// dimension are comptime names that differ by rank — and moves data between
// ranks only through grp_bcast (the composer's group primitive): in round s
// every rank receives rank s's block and keeps the part it needs. A value
// that is cheap to recompute where it is read (an iota, an elementwise op of
// replicated values) is virtual: it has no storage and no placement.

/// Words above which a value is split across the group instead of being
/// held whole by every rank (CEREBRASSTABLEHLO_SPMD_REP_WORDS overrides it:
/// tests split small tensors).
int64_t repMaxWords() {
  static int64_t v = [] {
    const char *e = std::getenv("CEREBRASSTABLEHLO_SPMD_REP_WORDS");
    return e ? std::max<int64_t>(1, std::atoll(e)) : (int64_t)1024;
  }();
  return gRepWords > 0 ? gRepWords : v;
}

bool PeGen::smallT(const TT &g) const {
  return g.n * elemWords(g.et) <= repMaxWords();
}

/// Words up to which an op that needs an operand whole (a sort along a
/// split dimension, a reduce whose body does not combine) gathers it onto
/// every rank; the PE memory bounds then decide whether the ranks fit.
static bool gatherableT(const TT &g) {
  return g.n * elemWords(g.et) <= std::max<int64_t>(repMaxWords(), 4096);
}

/// Elements of a rank's block of a value of type g placed p.
int64_t localWords(const Plc &p, const TT &g) {
  int64_t local = 1;
  for (size_t d = 0; d < g.shape.size(); ++d) {
    int64_t e = g.shape[d];
    for (const Plc::Dg &x : p.dg)
      if (x.dim == (int64_t)d)
        e = std::min(e, x.blk);
    local *= e;
  }
  return local;
}

/// A split that leaves a big value on less than half of the group's ranks'
/// worth of blocks: a fresh split of the result does better.
bool PeGen::weak(const Plc &p, const TT &g) const {
  int64_t local = localWords(p, g);
  return local > repMaxWords() && local * grp > 2 * g.n;
}

std::string PeGen::symDecl(const std::string &key, const std::string &type,
                           const std::string &expr) {
  auto it = symNames.find(key);
  if (it != symNames.end())
    return it->second;
  std::string name = "xg@@PE@@_" + std::to_string(symNames.size());
  symNames[key] = name;
  // The rank is known at run time only (the composer computes grp_rank from
  // the PE's coordinates, so ranks share compiled code): every rank-
  // dependent name is a module-scope variable set when the stage starts.
  symDecls += "var " + name + ": " + type + " = 0;\n";
  symInit += "  " + name + " = " + expr + ";\n";
  return name;
}

std::string PeGen::digitSym(const Plc &p, size_t k) {
  int64_t place = p.place(k), cnt = p.dg[k].cnt;
  return symDecl("d:" + std::to_string(place) + ":" + std::to_string(cnt),
                 "i32",
                 "(@as(i32, grp_rank) / " + std::to_string(place) + ") % " +
                     std::to_string(cnt));
}

std::string PeGen::offSym(const Plc &p, size_t k) {
  int64_t place = p.place(k), cnt = p.dg[k].cnt, blk = p.dg[k].blk;
  std::string d = digitSym(p, k);
  return symDecl("o:" + std::to_string(place) + ":" + std::to_string(cnt) +
                     ":" + std::to_string(blk),
                 ixT(),
                 "@as(" + std::string(ixT()) + ", " + d + " * " +
                     std::to_string(blk) + ")");
}

/// The valid extent of dimension dg[k].dim (global extent `ext`) on this
/// rank; "" when it is the block on every rank.
std::string PeGen::extSym(const Plc &p, size_t k, int64_t ext) {
  int64_t blk = p.dg[k].blk, cnt = p.dg[k].cnt, tot = p.ranks();
  if (ext == cnt * blk && tot == grp)
    return "";
  std::string d = digitSym(p, k);
  std::string e = std::to_string(ext), b = std::to_string(blk);
  std::string rem = "(" + e + " - " + d + " * " + b + ")";
  return symDecl("e:" + std::to_string(p.place(k)) + ":" +
                     std::to_string(cnt) + ":" + b + ":" + e + ":" +
                     std::to_string(tot),
                 ixT(),
                 "@as(" + std::string(ixT()) + ", if (@as(i32, grp_rank) >= " +
                     std::to_string(tot) + ") @as(i32, 0) else if (" + rem +
                     " >= " + b + ") @as(i32, " + b + ") else if (" + rem +
                     " > 0) " + rem + " else @as(i32, 0))");
}

TT PeGen::localTT(const TT &g, const Plc &p) {
  TT t = g;
  t.sx.assign(g.shape.size(), "");
  bool any = false;
  for (size_t k = 0; k < p.dg.size(); ++k) {
    int64_t d = p.dg[k].dim;
    if (d < 0 || d >= (int64_t)g.shape.size())
      continue;
    int64_t ext = g.shape[d];
    t.shape[d] = std::min(p.dg[k].blk, ext);
    t.sx[d] = extSym(p, k, ext);
    any |= !t.sx[d].empty();
  }
  if (!any)
    t.sx.clear();
  t.n = 1;
  for (int64_t e : t.shape)
    t.n *= e;
  return t;
}

/// Blocks of a dimension of extent `ext` over at most `rem` ranks: whole
/// blocks (a divisor count) when that keeps at least half the ranks busy —
/// a reshape then maps the blocks — else the fewest blocks of equal size.
static void splitDim(int64_t ext, int64_t rem, int64_t &blk, int64_t &cnt) {
  cnt = std::min(ext, rem);
  for (int64_t c = cnt; c >= 2 && 2 * c >= cnt; --c)
    if (ext % c == 0) {
      blk = ext / c;
      cnt = c;
      return;
    }
  blk = (ext + cnt - 1) / cnt;
  cnt = (ext + blk - 1) / blk;
}

/// A placement for a value no operand constrains: blocks along its outer
/// dimensions (those `allowed`), as many ranks as the group has.
Plc PeGen::fresh(const TT &g, const std::vector<bool> *allowed) {
  // The program's split axes (axisAnalysis): every value split along them
  // the same way, so values meet in the same blocks.
  if (!axes.empty() && g.src) {
    Plc a;
    bool any = false;
    std::vector<bool> used(g.shape.size(), false);
    auto ok = [&](size_t d) {
      return !used[d] && (!allowed || (d < allowed->size() && (*allowed)[d]));
    };
    for (const Axis &x : axes) {
      int64_t dim = -1, blk = x.blk;
      for (size_t d = 0; d < g.shape.size() && dim < 0; ++d) {
        auto it = axisKey.find({g.src.getAsOpaquePointer(), (int64_t)d});
        if (it != axisKey.end() && findAxis(it->second) == x.cls && ok(d))
          dim = d;
      }
      // A dimension merged from the axis (its outermost component) and
      // whole inner ones: the axis's blocks times the inner extent.
      for (size_t d = 0; d < g.shape.size() && dim < 0; ++d) {
        auto it = axisComp.find({g.src.getAsOpaquePointer(), (int64_t)d});
        if (it == axisComp.end() || it->second.empty() || !ok(d))
          continue;
        auto k0 = axisKey.find(it->second[0]);
        if (k0 == axisKey.end() || findAxis(k0->second) != x.cls)
          continue;
        int64_t inner = 1;
        for (size_t q = 1; q < it->second.size(); ++q) {
          mlir::Value cv = mlir::Value::getFromOpaquePointer(it->second[q].first);
          inner *= mlir::cast<mlir::RankedTensorType>(cv.getType())
                       .getShape()[it->second[q].second];
        }
        dim = d;
        blk = x.blk * inner;
      }
      if (dim >= 0)
        used[dim] = true;
      a.dg.push_back({dim, blk, x.cnt});
      any |= dim >= 0;
    }
    if (any && !weak(a, g))
      return a;
  }
  Plc p;
  int64_t rem = grp;
  for (size_t d = 0; d < g.shape.size() && rem >= 2; ++d) {
    if (allowed && (d >= allowed->size() || !(*allowed)[d]))
      continue;
    int64_t ext = g.shape[d];
    if (ext <= 1)
      continue;
    int64_t c, blk;
    splitDim(ext, rem, blk, c);
    p.dg.push_back({(int64_t)d, blk, c});
    rem /= c;
  }
  return p;
}

void PeGen::adopt(mlir::Value v, const Plc &p0) {
  if (!unplaced.contains(v))
    return;
  unplaced.erase(v);
  Plc p = p0;
  p.norm();
  setPlc(v, p);
  TT g;
  typeOf(v, g, true);
  PV &pv = vals[v];
  pv.t = p.dg.empty() ? g : localTT(g, p);
  dataBytes += pv.t.n * elemBytes(pv.t.et);
  if (std::getenv("CEREBRASSTABLEHLO_SPMD_DEBUG")) {
    llvm::errs() << "  input " << typeStr(v.getType()) << " {";
    for (auto &x : p.dg)
      llvm::errs() << x.dim << ":" << x.blk << "x" << x.cnt << " ";
    llvm::errs() << "} " << pv.t.n << " words\n";
  }
}

void PeGen::ensurePlaced(mlir::Value v) {
  if (!unplaced.contains(v))
    return;
  TT g;
  typeOf(v, g, true);
  adopt(v, smallT(g) ? Plc() : fresh(g));
}

/// `pv`, a value every rank holds whole (or a virtual one), read in the
/// frame of placement `target`: this rank's block, as a view.
PV PeGen::localView(const PV &pv, const TT &g, const Plc &target) {
  TT lt = localTT(g, target);
  if (pv.splat) {
    PV r = pv;
    r.t = lt;
    return r;
  }
  if (isVirtual(pv)) {
    PV r = pv;
    r.t = lt;
    r.goff.assign(g.shape.size(), "");
    for (size_t k = 0; k < target.dg.size(); ++k)
      if (target.dg[k].dim >= 0)
        r.goff[target.dg[k].dim] = offSym(target, k);
    retain(r);
    return r;
  }
  auto st = viewStrides(pv);
  PV r = viewOf(pv, lt, st, pv.voff);
  for (size_t k = 0; k < target.dg.size(); ++k) {
    int64_t d = target.dg[k].dim;
    if (d < 0 || st[d] == 0)
      continue;
    std::string term = offSym(target, k);
    if (st[d] != 1)
      term += "*" + std::to_string(st[d]);
    r.vx = r.vx.empty() ? term : r.vx + " + " + term;
  }
  if (!r.vx.empty())
    r.view = true;
  return r;
}

PV PeGen::contiguous(const PV &pv, const std::string &ind,
                     std::vector<PV> &temps) {
  if (isPlain(pv))
    return pv;
  PV r = newBuf(pv.t);
  copyAll(r, pv, ind);
  temps.push_back(r);
  return r;
}

PV PeGen::frameOf(mlir::Value v, const Plc &target, const std::string &ind,
                  std::vector<PV> &temps) {
  if (unplaced.contains(v)) {
    adopt(v, target);
    return vals[v];
  }
  TT g;
  typeOf(v, g, true);
  PV pv = vals.lookup(v);
  Plc cur = plcOf(v);
  // A broadcast or transposed view of a split value, wanted in another
  // placement: move the (smaller) viewed value into the placement the
  // target pulls back to, and view it again.
  mlir::Operation *def = v.getDefiningOp();
  if (def && !pv.splat && !isVirtual(pv) && !cur.dg.empty() &&
      !samePlc(cur, target) && isView(pv)) {
    llvm::StringRef nm = def->getName().getStringRef();
    mlir::Value src = def->getNumOperands() ? def->getOperand(0)
                                            : mlir::Value();
    TT gs;
    if (src && (nm == "stablehlo.broadcast_in_dim" ||
                nm == "stablehlo.transpose") &&
        plcs.count(src) && !unplaced.contains(src) && typeOf(src, gs, true)) {
      std::vector<int64_t> map; // result dimension -> operand dimension
      map.assign(g.shape.size(), -1);
      bool okMap = true;
      if (nm == "stablehlo.broadcast_in_dim") {
        std::vector<int64_t> bd;
        okMap = readI64s(getAttr(def, "broadcast_dimensions"), bd) &&
                bd.size() == gs.shape.size();
        for (size_t d = 0; okMap && d < bd.size(); ++d)
          if (gs.shape[d] != 1)
            map[bd[d]] = d;
      } else {
        std::vector<int64_t> perm;
        okMap = readI64s(getAttr(def, "permutation"), perm) &&
                perm.size() == g.shape.size();
        for (size_t j = 0; okMap && j < perm.size(); ++j)
          map[j] = perm[j];
      }
      if (okMap) {
        Plc pulled;
        for (const Plc::Dg &x : target.dg)
          pulled.dg.push_back({x.dim < 0 ? x.dim : map[x.dim], x.blk, x.cnt});
        PV xs = frameOf(src, pulled, ind, temps);
        TT lt = localTT(g, target);
        auto ist = viewStrides(xs);
        std::vector<int64_t> vst(g.shape.size(), 0);
        for (size_t j = 0; j < g.shape.size(); ++j)
          if (map[j] >= 0)
            vst[j] = ist[map[j]];
        PV r = viewOf(xs, lt, vst, xs.voff);
        r.view = true;
        temps.push_back(r);
        return r;
      }
    }
  }
  return frameOfPV(pv, g, cur, target, ind, temps);
}

PV PeGen::frameOfPV(const PV &pv, const TT &g, const Plc &cur0,
                    const Plc &target0, const std::string &ind,
                    std::vector<PV> &temps) {
  Plc cur = cur0, target = target0;
  cur.norm();
  target.norm();
  if (pv.splat) {
    PV r = pv;
    r.t = localTT(g, target);
    return r;
  }
  if (!isVirtual(pv) && samePlc(cur, target))
    return pv;
  if (isVirtual(pv) || cur.dg.empty()) {
    PV r = localView(pv, g, target);
    temps.push_back(r);
    return r;
  }
  // A refinement: the same digits, the target splitting along some digit a
  // dimension the value holds whole (it is replicated along that digit) —
  // each rank already holds its block: a view at the block's offset.
  if (cur.dg.size() == target.dg.size()) {
    bool refine = true;
    std::vector<size_t> extra;
    for (size_t k = 0; k < cur.dg.size() && refine; ++k) {
      const Plc::Dg &c = cur.dg[k], &t = target.dg[k];
      if (c.cnt != t.cnt)
        refine = false;
      else if (c.dim == t.dim && (c.dim < 0 || c.blk == t.blk))
        continue;
      else if (c.dim == -1 && t.dim >= 0 && cur.find(t.dim) < 0)
        extra.push_back(k);
      else
        refine = false;
    }
    if (refine) {
      TT lt = localTT(g, target);
      auto st = viewStrides(pv);
      PV r = viewOf(pv, lt, st, pv.voff);
      for (size_t k : extra) {
        int64_t d = target.dg[k].dim;
        if (st[d] == 0)
          continue;
        std::string term = offSym(target, k);
        if (st[d] != 1)
          term += "*" + std::to_string(st[d]);
        r.vx = r.vx.empty() ? term : r.vx + " + " + term;
      }
      temps.push_back(r);
      return r;
    }
  }
  // Another split: through the group.
  PV src = contiguous(pv, ind, temps);
  PV dst = newBuf(localTT(g, target));
  rotate(src, cur, g.shape, dst, target, g.shape,
         std::vector<int64_t>(g.shape.size(), 0), nullptr, ind);
  temps.push_back(dst);
  return dst;
}

/// Moves `src` (placement sp, global extents sext) into `dst` (placement
/// dp, global extents dext; a plain local array): every element of src at
/// global index i lands at dst's global index i + shift, where that index is
/// in this rank's block of dst (and inside dext). `comb` combines the
/// incoming element with dst's (null: overwrite). A split src goes through
/// the group: one grp_bcast round per block of src (one rank per
/// replication class; every rank of a partial class, -2); a src every rank
/// holds whole is read directly.
void PeGen::rotate(const PV &src, const Plc &sp0, const std::vector<int64_t> &sext,
                   const PV &dst, const Plc &dp0,
                   const std::vector<int64_t> &dext,
                   const std::vector<int64_t> &shift,
                   const std::function<std::string(const std::string &,
                                                   const std::string &)> &comb,
                   const std::string &ind, int kind) {
  if ((comb ? kind > 0 : true) &&
      rotateCall(src, sp0, sext, dst, dp0, dext, shift, comb ? kind : 0, ind))
    return;
  Plc sp = sp0, dp = dp0;
  dp.norm();
  bool rounds = !sp.rep() || [&] {
    for (const Plc::Dg &d : sp.dg)
      if (d.dim == -2)
        return true;
    return false;
  }();
  size_t rank = sext.size();
  const char *ix = ixT();
  std::string in2 = ind;
  PV stg;
  std::string xs;
  if (rounds) {
    stg = staging(src.t);
    xs = fresh("xr");
    code += ind + "for (@range(i16, " + std::to_string(sp.ranks()) + " + sh_z)) |" +
            xs + "| {\n";
    in2 += "  ";
    std::string cond;
    for (size_t k = 0; k < sp.dg.size(); ++k)
      if (sp.dg[k].dim == -1)
        cond += std::string(cond.empty() ? "" : " and ") + "(" + xs + " / " +
                std::to_string(sp.place(k)) + ") % " +
                std::to_string(sp.dg[k].cnt) + " == 0";
    if (!cond.empty()) {
      code += in2 + "if (" + cond + ") {\n";
      in2 += "  ";
    }
    code += in2 + "grp_bcast(@ptrcast([*]u32, " + ptrOf(src) + "), " + xs +
            ", @ptrcast([*]u32, " + ptrOf(stg) + "), " +
            std::to_string(src.t.n * elemWords(src.t.et)) + ");\n";
  }
  // Per dimension: the part of this round's source block (global
  // [sl, sl + sn)) that lands in this rank's block of dst ([dl, dl + dn)).
  std::vector<std::string> cnt(rank), dbase, sbase, conds;
  std::vector<std::string> dterm(rank), sterm(rank);
  auto dst_st = stridesOf(dst.t.shape);
  auto src_st = stridesOf(src.t.shape);
  std::string db, sb;
  for (size_t d = 0; d < rank; ++d) {
    int ks = sp.find((int64_t)d);
    int kd = dp.find((int64_t)d);
    if (ks < 0 && kd < 0 && shift[d] == 0 && sext[d] == dext[d]) {
      cnt[d] = "";  // the whole dimension, static
      continue;
    }
    std::string sl = "0", sn = std::to_string(sext[d]);
    if (ks >= 0) {
      const Plc::Dg &g = sp.dg[ks];
      sl = fresh("xs");
      code += in2 + "const " + sl + ": " + ix + " = @as(" + ix + ", (" + xs +
              " / " + std::to_string(sp.place(ks)) + ") % " +
              std::to_string(g.cnt) + ") * " + std::to_string(g.blk) + ";\n";
      sn = fresh("xs");
      code += in2 + "var " + sn + ": " + ix + " = " + std::to_string(sext[d]) +
              " - " + sl + ";\n";
      code += in2 + "if (" + sn + " > " + std::to_string(g.blk) + ") { " + sn +
              " = " + std::to_string(g.blk) + "; }\n";
    }
    std::string tl = shift[d] ? "(" + sl + " + " + std::to_string(shift[d]) + ")"
                              : sl;
    std::string dl = "0", dn = std::to_string(dext[d]);
    if (kd >= 0) {
      dl = offSym(dp, kd);
      std::string e = extSym(dp, kd, dext[d]);
      dn = e.empty() ? std::to_string(dp.dg[kd].blk) : e;
    }
    std::string lo = fresh("xs"), hi = fresh("xs");
    code += in2 + "var " + lo + ": " + ix + " = " + tl + ";\n";
    code += in2 + "if (" + dl + " > " + lo + ") { " + lo + " = " + dl + "; }\n";
    code += in2 + "var " + hi + ": " + ix + " = " + tl + " + " + sn + ";\n";
    code += in2 + "if (" + dl + " + " + dn + " < " + hi + ") { " + hi + " = " +
            dl + " + " + dn + "; }\n";
    cnt[d] = fresh("xs");
    code += in2 + "const " + cnt[d] + ": " + ix + " = " + hi + " - " + lo +
            ";\n";
    conds.push_back(cnt[d] + " > 0");
    auto addTerm = [](std::string &acc, const std::string &t, int64_t st) {
      if (st == 0)
        return;
      std::string x = st == 1 ? "(" + t + ")" : "(" + t + ")*" + std::to_string(st);
      acc = acc.empty() ? x : acc + " + " + x;
    };
    addTerm(db, lo + " - " + dl, dst_st[d]);
    if (rounds)
      addTerm(sb, lo + " - " + tl, src_st[d]);
    else
      sterm[d] = lo + " - " + std::to_string(shift[d]);
  }
  std::string in3 = in2;
  if (!conds.empty()) {
    std::string c;
    for (auto &x : conds)
      c += (c.empty() ? "" : " and ") + x;
    code += in2 + "if (" + c + ") {\n";
    in3 += "  ";
  }
  std::vector<int64_t> shp(rank);
  std::vector<std::string> sx(rank);
  for (size_t d = 0; d < rank; ++d) {
    shp[d] = cnt[d].empty() ? dext[d] : 0;
    sx[d] = cnt[d];
  }
  nest(shp, in3,
       [&](const std::vector<std::string> &iv, const std::string &in4) {
         std::string di = linear(iv, dst_st);
         if (!db.empty())
           di = di == "0" ? db : db + " + " + di;
         std::string x;
         if (rounds) {
           std::string si = linear(iv, src_st);
           if (!sb.empty())
             si = si == "0" ? sb : sb + " + " + si;
           x = stg.p + "[" + si + "]";
         } else {
           std::vector<std::string> gi(rank);
           for (size_t d = 0; d < rank; ++d) {
             if (sterm[d].empty())
               gi[d] = iv[d];
             else
               gi[d] = iv[d] == "0" ? "(" + sterm[d] + ")"
                                    : "(" + sterm[d] + " + " + iv[d] + ")";
           }
           x = atv(src, gi);
         }
         std::string dref = dst.p + "[" + di + "]";
         code += in4 + sto(dst.p, di) + " = " + (comb ? comb(dref, x) : x) +
                 ";\n";
       },
       &sx);
  if (!conds.empty())
    code += in2 + "}\n";
  if (rounds) {
    while (in2.size() > ind.size()) {
      in2.resize(in2.size() - 2);
      code += in2 + "}\n";
    }
  }
}

/// The SPMD region's generic rotation (rotate()): `p` describes the move —
/// p[0] rank, p[1] rounds, p[2] words per block, p[3] source digits; then
/// per digit (place, cnt, blk, dim); then per dimension (source extent,
/// shift, this rank's destination offset and extent, destination stride,
/// staging stride, the destination's global extent). A round whose block
/// lands nowhere in the destination is skipped by every rank. `comb`: 0
/// copy, else the combine of rotateCall's table.
///
/// pipe: the rounds are one pipelined all-gather instead of one broadcast
/// each (KNOWN_ISSUES §1). Every rank of the chain [lo, shi) posts, once,
/// an asynchronous send from its FIFO (xgq) down the forward chain, pushes
/// its own block into the FIFO and posts an asynchronous relay of the
/// blocks of the ranks before it (forward chain into the FIFO): blocks
/// flow down the chain back to back, highest source first, and no rank's
/// main thread waits on a send. The chain's last rank receives them in
/// that order and passes each back (the group's broadcast color when the
/// chain is the whole group, else the backward chain, stored and passed
/// on by each rank); every rank consumes them one by one in the same
/// order. Every op a call posts is finished when the rank has consumed
/// the last block (its own block and every relayed one came back first).
static const char *kRotHelper = R"CSL(
// Source rank s's digits: dv[k] = (s / place_k) % cnt_k, dr[k] = s % place_k.
fn sh_dig@@PE@@(p: [*]i16, s: i16, dv: [*]i16, dr: [*]i16) void {
  for (@range(i16, p[3] + sh_z)) |k| {
    dv[k] = (s / p[4 + 4 * k]) % p[4 + 4 * k + 1];
    dr[k] = s % p[4 + 4 * k];
  }
}

// The digits of s + 1 from those of s (no division: the PE divides in
// software, and the rounds' digit arithmetic was most of a round's cost).
fn sh_inc@@PE@@(p: [*]i16, dv: [*]i16, dr: [*]i16) void {
  for (@range(i16, p[3] + sh_z)) |k| {
    dr[k] += 1;
    if (dr[k] == p[4 + 4 * k]) {
      dr[k] = 0;
      dv[k] += 1;
      if (dv[k] == p[4 + 4 * k + 1]) { dv[k] = 0; }
    }
  }
}

// A round whose block lands nowhere in the destination (every rank agrees);
// dv: the source's digits (sh_dig).
fn sh_skip@@PE@@(p: [*]i16, dv: [*]i16, seg: i16) bool {
  const R = p[0];
  const nd = p[3];
  var skip = false;
  for (@range(i16, nd + sh_z)) |k| {
    if (p[4 + 4 * k + 3] == -1 and (seg == 0 or p[4 + 4 * k] < seg) and
        dv[k] != 0) {
      skip = true;
    }
  }
  for (@range(i16, R + sh_z)) |d| {
    const b = 4 + 4 * nd + 7 * d;
    var sl: i16 = 0;
    var sn: i16 = p[b];
    for (@range(i16, nd + sh_z)) |k| {
      if (p[4 + 4 * k + 3] == d) {
        sl = dv[k] * p[4 + 4 * k + 2];
        sn = p[b] - sl;
        if (sn > p[4 + 4 * k + 2]) { sn = p[4 + 4 * k + 2]; }
      }
    }
    const tl = sl + p[b + 1];
    if (tl + sn <= 0 or tl >= p[b + 6] or sn <= 0) { skip = true; }
  }
  return skip;
}

//<pipe>
// The forward half of the pipelined all-gather over the chain [.., e]:
// this rank's block (own) and the nb blocks of the ranks before it go
// down the chain through the FIFO, its own first; no wait on a send.
fn sh_ag_start@@PE@@(src: [*]u32, n: i16, e: i16, own: bool, nb: i16) void {
  if (grp_rank >= e) { return; }
  var tot = nb * n;
  if (own) { tot += n; }
  if (tot == 0) { return; }
  var fout = @get_dsd(fabout_dsd, .{ .extent = 1, .output_queue = g_oq_e });
  fout = @set_dsd_length(fout, @bitcast(u16, tot));
  @mov32(fout, xgq@@PE@@, .{ .async = true, .ut_id = @get_ut_id(6) });
  if (own) {
    var msrc = @get_dsd(mem1d_dsd, .{ .base_address = &g_dummy, .extent = 1 });
    msrc = @set_dsd_base_addr(msrc, src);
    msrc = @set_dsd_length(msrc, @bitcast(u16, n));
    @mov32(xgq@@PE@@, msrc);
  }
  if (nb > 0) {
    var fin = @get_dsd(fabin_dsd, .{ .extent = 1, .input_queue = g_iq_e });
    fin = @set_dsd_length(fin, @bitcast(u16, nb * n));
    @mov32(xgq@@PE@@, fin, .{ .async = true, .ut_id = @get_ut_id(5) });
  }
}

// The all-gather's next block (source s) into dst on every rank of the
// chain [lo, e]: e takes it from the forward chain (its own from src) and
// sends it back, on the group's broadcast color (useb: the chain is the
// whole group) or down the backward chain, each rank storing and passing
// it on.
fn sh_ag_next@@PE@@(src: [*]u32, s: i16, dst: [*]u32, n: i16, lo: i16, e: i16, useb: bool) void {
  var mdst = @get_dsd(mem1d_dsd, .{ .base_address = &g_dummy, .extent = 1 });
  mdst = @set_dsd_base_addr(mdst, dst);
  mdst = @set_dsd_length(mdst, @bitcast(u16, n));
  if (grp_rank == e) {
    if (s == e) {
      var msrc = @get_dsd(mem1d_dsd, .{ .base_address = &g_dummy, .extent = 1 });
      msrc = @set_dsd_base_addr(msrc, src);
      msrc = @set_dsd_length(msrc, @bitcast(u16, n));
      @mov32(mdst, msrc);
    } else {
      var fin = @get_dsd(fabin_dsd, .{ .extent = 1, .input_queue = g_iq_e });
      fin = @set_dsd_length(fin, @bitcast(u16, n));
      @mov32(mdst, fin);
    }
    if (lo < e) {
      if (useb) {
        var bout = @get_dsd(fabout_dsd, .{ .extent = 1, .output_queue = g_oq_b });
        bout = @set_dsd_length(bout, @bitcast(u16, n));
        @mov32(bout, mdst);
      } else {
        var wout = @get_dsd(fabout_dsd, .{ .extent = 1, .output_queue = g_oq_w });
        wout = @set_dsd_length(wout, @bitcast(u16, n));
        @mov32(wout, mdst);
      }
    }
  } else if (useb) {
    var bin = @get_dsd(fabin_dsd, .{ .extent = 1, .input_queue = g_iq_b });
    bin = @set_dsd_length(bin, @bitcast(u16, n));
    @mov32(mdst, bin);
  } else {
    var win = @get_dsd(fabin_dsd, .{ .extent = 1, .input_queue = g_iq_w });
    win = @set_dsd_length(win, @bitcast(u16, n));
    @mov32(mdst, win);
    if (grp_rank > lo) {
      var wout = @get_dsd(fabout_dsd, .{ .extent = 1, .output_queue = g_oq_w });
      wout = @set_dsd_length(wout, @bitcast(u16, n));
      @mov32(wout, mdst);
    }
  }
}

//<nopipe>
//</pipe>
fn sh_rot@@PE@@(src: [*]u32, stg: [*]u32, dst: [*]u32, p: [*]i16, comb: i16, seg: i16, pipe0: bool) void {
  const R = p[0];
  const nd = p[3];
  var cnt = @zeros([6]i16);
  var dst_st = @zeros([6]i16);
  var stg_st = @zeros([6]i16);
  // seg > 0: only the sources of the rank's segment of seg consecutive
  // ranks (those sharing its outer digits) hold blocks it needs; the
  // segments run their rounds independently (grp_bcast_seg).
  var lo: i16 = 0;
  var hi: i16 = p[1];
  var shi: i16 = grp_size;
  if (seg > 0) {
    lo = (grp_rank / seg) * seg;
    shi = sh_seg@@PE@@(lo, seg, grp_size);
    hi = sh_seg@@PE@@(lo, shi - lo, p[1]);
  }
  var dv = @zeros([8]i16);
  var dr = @zeros([8]i16);
  sh_dig@@PE@@(p, lo, &dv, &dr);
//<pipe>
  // A one-rank group holds every block (grp_bcast copies src whatever the
  // round): those rounds keep the plain path.
  const pipe = pipe0 and grp_size > 1 and hi <= shi;
  // The pipelined rounds' skips, one bit per source (j: s - lo).
  var skm = @zeros([32]u16);
  if (pipe) {
    var own = false;
    var nb: i16 = 0;
    for (@range(i16, hi - lo + sh_z)) |j| {
      const s = lo + j;
      if (j > 0) { sh_inc@@PE@@(p, &dv, &dr); }
      if (sh_skip@@PE@@(p, &dv, seg)) {
        skm[j >> 4] |= @as(u16, 1) << @bitcast(u16, j & 15);
      } else {
        if (s < grp_rank) { nb += 1; }
        if (s == grp_rank) { own = true; }
      }
    }
    sh_ag_start@@PE@@(src, p[2], shi - 1, own, nb);
  }
  for (@range(i16, hi - lo + sh_z)) |j| {
    var s = lo + j;
    var skip = false;
    if (pipe) {
      s = hi - 1 - j;
      const q = s - lo;
      skip = ((skm[q >> 4] >> @bitcast(u16, q & 15)) & 1) != 0;
      if (!skip) { sh_dig@@PE@@(p, s, &dv, &dr); }
    } else {
      if (j > 0) { sh_inc@@PE@@(p, &dv, &dr); }
      skip = sh_skip@@PE@@(p, &dv, seg);
    }
    if (!skip) {
      if (pipe) {
        sh_ag_next@@PE@@(src, s, stg, p[2], lo, shi - 1, seg == 0);
      } else if (seg > 0) {
        grp_bcast_seg(src, s, stg, p[2], lo, shi);
      } else {
        grp_bcast(src, s, stg, p[2]);
      }
//<nopipe>
  for (@range(i16, hi - lo + sh_z)) |j| {
    const s = lo + j;
    if (j > 0) { sh_inc@@PE@@(p, &dv, &dr); }
    if (!sh_skip@@PE@@(p, &dv, seg)) {
      if (seg > 0) {
        grp_bcast_seg(src, s, stg, p[2], lo, shi);
      } else {
        grp_bcast(src, s, stg, p[2]);
      }
//</pipe>
      var ok = true;
      var db: i16 = 0;
      var sb: i16 = 0;
      for (@range(i16, 6 + sh_z)) |d| {
        cnt[d] = 1;
        dst_st[d] = 0;
        stg_st[d] = 0;
        if (d < R) {
          const b = 4 + 4 * nd + 7 * d;
          var sl: i16 = 0;
          var sn: i16 = p[b];
          for (@range(i16, nd + sh_z)) |k| {
            if (p[4 + 4 * k + 3] == d) {
              sl = dv[k] * p[4 + 4 * k + 2];
              sn = p[b] - sl;
              if (sn > p[4 + 4 * k + 2]) { sn = p[4 + 4 * k + 2]; }
            }
          }
          const tl = sl + p[b + 1];
          var lo = tl;
          if (p[b + 2] > lo) { lo = p[b + 2]; }
          var hi = tl + sn;
          if (p[b + 2] + p[b + 3] < hi) { hi = p[b + 2] + p[b + 3]; }
          cnt[d] = hi - lo;
          if (cnt[d] <= 0) { ok = false; }
          dst_st[d] = p[b + 4];
          stg_st[d] = p[b + 5];
          db += (lo - p[b + 2]) * p[b + 4];
          sb += (lo - tl) * p[b + 5];
        }
      }
      if (ok) {
        for (@range(i16, cnt[0] + sh_z)) |a0| {
          const d0 = db + a0 * dst_st[0];
          const s0 = sb + a0 * stg_st[0];
          for (@range(i16, cnt[1] + sh_z)) |a1| {
            const d1 = d0 + a1 * dst_st[1];
            const s1 = s0 + a1 * stg_st[1];
            for (@range(i16, cnt[2] + sh_z)) |a2| {
              const d2 = d1 + a2 * dst_st[2];
              const s2 = s1 + a2 * stg_st[2];
              for (@range(i16, cnt[3] + sh_z)) |a3| {
                const d3 = d2 + a3 * dst_st[3];
                const s3 = s2 + a3 * stg_st[3];
                for (@range(i16, cnt[4] + sh_z)) |a4| {
                  const d4 = d3 + a4 * dst_st[4];
                  const s4 = s3 + a4 * stg_st[4];
                  for (@range(i16, cnt[5] + sh_z)) |a5| {
                    const x = d4 + a5 * dst_st[5];
                    const y = stg[s4 + a5 * stg_st[5]];
                    if (comb == 0) {
                      dst[x | sh_z] = y;
                    } else {
                      const o = dst[x];
                      var v: u32 = y;
                      if (comb == 1) {
                        v = @bitcast(u32, @bitcast(f32, o) + @bitcast(f32, y));
                      } else if (comb == 2) {
                        v = @bitcast(u32, @bitcast(i32, o) + @bitcast(i32, y));
                      } else if (comb == 3) {
                        v = @bitcast(u32, @bitcast(f32, o) * @bitcast(f32, y));
                      } else if (comb == 4) {
                        v = @bitcast(u32, @bitcast(i32, o) * @bitcast(i32, y));
                      } else if (comb == 5) {
                        v = @bitcast(u32, sh_maxf(@bitcast(f32, o), @bitcast(f32, y)));
                      } else if (comb == 6) {
                        v = @bitcast(u32, sh_minf(@bitcast(f32, o), @bitcast(f32, y)));
                      } else if (comb == 7) {
                        if (@bitcast(i32, o) > @bitcast(i32, y)) { v = o; }
                      } else if (comb == 8) {
                        if (@bitcast(i32, o) < @bitcast(i32, y)) { v = o; }
                      } else if (comb == 9) {
                        if (o > y) { v = o; }
                      } else if (comb == 10) {
                        if (o < y) { v = o; }
                      } else if (comb == 11) {
                        v = o & y;
                      } else if (comb == 12) {
                        v = o | y;
                      } else if (comb == 13) {
                        v = o ^ y;
                      }
                      dst[x | sh_z] = v;
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}
)CSL";

int64_t PeGen::segPrefix(const Plc &sp, const Plc &dp,
                         const std::vector<bool> &moving) const {
  if (gNoSeg)
    return 0;
  size_t m = 0;
  while (m < sp.dg.size() && m < dp.dg.size()) {
    const Plc::Dg &a = sp.dg[m], &b = dp.dg[m];
    if (a.cnt != b.cnt || sp.place(m) != dp.place(m))
      break;
    bool same = a.dim == -1 && b.dim == -1;
    if (a.dim >= 0 && a.dim == b.dim && a.blk == b.blk &&
        !((size_t)a.dim < moving.size() && moving[a.dim]))
      same = true;
    if (!same)
      break;
    ++m;
  }
  return m > 0 ? sp.place(m - 1) : 0;
}

void PeGen::openRounds(int64_t seg, int64_t nsrc, const std::string &ind,
                       std::string &q, std::string &segArgs) {
  q = fresh("xr");
  segArgs.clear();
  if (seg <= 0) {
    code += ind + "for (@range(i16, " + std::to_string(nsrc) + " + sh_z)) |" +
            q + "| {\n";
    return;
  }
  // The segment's bounds and source count come from one shared helper
  // (sh_seg), keeping each call site to a few lines of PE code.
  std::string lo = fresh("xl"), hi = fresh("xh"), j = fresh("xj");
  std::string S = std::to_string(seg);
  code += ind + "const " + lo + ": i16 = (grp_rank / " + S + ") * " + S +
          ";\n";
  code += ind + "const " + hi + ": i16 = sh_seg@@PE@@(" + lo + ", " + S +
          ", grp_size);\n";
  code += ind + "for (@range(i16, sh_seg@@PE@@(" + lo + ", " + hi + " - " +
          lo + ", " + std::to_string(nsrc) + ") - " + lo + " + sh_z)) |" + j +
          "| {\n";
  code += ind + "  const " + q + ": i16 = " + lo + " + " + j + ";\n";
  segArgs = ", " + lo + ", " + hi;
  needSeg = true;
}

bool PeGen::rotateCall(const PV &src, const Plc &sp0,
                       const std::vector<int64_t> &sext, const PV &dst,
                       const Plc &dp0, const std::vector<int64_t> &dext,
                       const std::vector<int64_t> &shift, int kind,
                       const std::string &ind,
                       const std::vector<std::string> &rtShift) {
  Plc sp = sp0, dp = dp0;
  dp.norm();
  size_t rank = sext.size();
  bool rounds = !sp.dg.empty();
  if (!rounds || rank > 6 || sp.dg.size() > 8 || elemWords(src.t.et) != 1 ||
      elemWords(dst.t.et) != 1 || gWideIdx)
    return false;
  PV stg = staging(src.t);
  std::vector<std::string> pv;
  pv.push_back(std::to_string(rank));
  pv.push_back(std::to_string(sp.ranks()));
  pv.push_back(std::to_string(src.t.n));
  pv.push_back(std::to_string(sp.dg.size()));
  for (size_t k = 0; k < sp.dg.size(); ++k) {
    pv.push_back(std::to_string(sp.place(k)));
    pv.push_back(std::to_string(sp.dg[k].cnt));
    pv.push_back(std::to_string(sp.dg[k].blk));
    pv.push_back(std::to_string(sp.dg[k].dim));
  }
  auto dst_st = stridesOf(dst.t.shape), src_st = stridesOf(src.t.shape);
  for (size_t d = 0; d < rank; ++d) {
    std::string dl = "0", dn = std::to_string(dext[d]);
    int kd = dp.find((int64_t)d);
    if (kd >= 0) {
      dl = offSym(dp, kd);
      std::string e = extSym(dp, kd, dext[d]);
      dn = e.empty() ? std::to_string(dp.dg[kd].blk) : e;
    }
    pv.push_back(std::to_string(sext[d]));
    pv.push_back(std::to_string(shift[d]));
    pv.push_back(dl);
    pv.push_back(dn);
    pv.push_back(std::to_string(dst_st[d]));
    pv.push_back(std::to_string(src_st[d]));
    pv.push_back(std::to_string(dext[d]));
  }
  std::string arr = "xg@@PE@@_r" + std::to_string(tmp++);
  std::string lst;
  for (size_t q = 0; q < pv.size(); ++q) {
    const std::string &x = pv[q];
    bool lit = !x.empty() && (std::isdigit((unsigned char)x[0]) || x[0] == '-');
    lst += (lst.empty() ? "" : ", ") + std::string("@as(i16, ") +
           (lit ? x : "0") + ")";
    // A rank-dependent entry is set with the names, when the stage starts.
    if (!lit)
      symInit += "  " + arr + "[" + std::to_string(q) + "] = @as(i16, " + x +
                 ");\n";
  }
  symDecls += "var " + arr + " = [" + std::to_string(pv.size()) + "]i16 { " +
              lst + " };\n";
  dataBytes += 2 * pv.size();
  // Runtime shifts (a dynamic slice's start) go into the table first.
  for (size_t d = 0; d < rank && d < rtShift.size(); ++d)
    if (!rtShift[d].empty())
      code += ind + arr + "[" +
              std::to_string(4 + 4 * sp.dg.size() + 7 * d + 1) + "] = " +
              rtShift[d] + ";\n";
  // Segments: the leading digits source and destination share (the same
  // dimension and block, no shift along it, or both replicating) make a
  // rank's sources the ranks of its own run of `seg` ranks.
  std::vector<bool> moving(rank, false);
  for (size_t d = 0; d < rank; ++d)
    moving[d] = shift[d] != 0 || (d < rtShift.size() && !rtShift[d].empty());
  int64_t seg = segPrefix(sp, dp, moving);
  // Pipelined rounds (sh_ag_*) when the block fits the FIFO and a chain's
  // stream fits one fabric DSD's length.
  // CEREBRASSTABLEHLO_SPMD_PIPE_KINDS (bits; default 3): 1 pipelines the
  // whole-group rotations, 2 the segmented ones.
  static const int pipeKinds = [] {
    const char *e = std::getenv("CEREBRASSTABLEHLO_SPMD_PIPE_KINDS");
    return e ? std::atoi(e) : 3;
  }();
  bool pipe = src.t.n <= pipeMaxWords() && grp * src.t.n <= 32000 &&
              grp <= 512 && (pipeKinds & (seg > 0 ? 2 : 1));
  {
    // Debugging aid: CEREBRASSTABLEHLO_SPMD_PIPE_CALLS=a-b pipelines only
    // the region's rotateCalls a..b-1 (in emission order).
    static const char *e = std::getenv("CEREBRASSTABLEHLO_SPMD_PIPE_CALLS");
    int idx = rotCalls++;
    if (e) {
      int a = 0, b = 0;
      if (std::sscanf(e, "%d-%d", &a, &b) == 2 && (idx < a || idx >= b))
        pipe = false;
    }
  }
  if (pipe)
    fifoWords = std::max(fifoWords, src.t.n);
  code += ind + "sh_rot@@PE@@(@ptrcast([*]u32, " + ptrOf(src) +
          "), @ptrcast([*]u32, " + ptrOf(stg) + "), @ptrcast([*]u32, " +
          ptrOf(dst) + "), &" + arr + ", " + std::to_string(kind) + ", " +
          std::to_string(seg) + ", " + (pipe ? "true" : "false") + ");\n";
  needRot = true;
  return true;
}

/// The sh_rot combine of a reduction body op on element type `et` (-1:
/// none fits; the rotation then runs inline).
static int rotKind(llvm::StringRef nm, ET et, NK nk) {
  bool f = et == ET::F32, i = et == ET::I32 || et == ET::I1;
  bool u = nk == NK::U32 || nk == NK::U8 || nk == NK::U16;
  if (nk != NK::None && f)
    return -1;
  if (nm == "stablehlo.add")
    return f ? 1 : i ? 2 : -1;
  if (nm == "stablehlo.multiply")
    return f ? 3 : i ? 4 : -1;
  if (nm == "stablehlo.maximum")
    return f ? 5 : i ? (u ? 9 : 7) : -1;
  if (nm == "stablehlo.minimum")
    return f ? 6 : i ? (u ? 10 : 8) : -1;
  if (nm == "stablehlo.and")
    return i ? 11 : -1;
  if (nm == "stablehlo.or")
    return i ? 12 : -1;
  if (nm == "stablehlo.xor")
    return i ? 13 : -1;
  return -1;
}

/// Partial results combined along the group's forward chain instead of by
/// rotation, when each class of partials is a run of consecutive ranks
/// (the partial digits are the least significant): rank q of a class adds
/// its predecessor's running result to its own and passes it on, and the
/// class's last rank broadcasts the total (one grp_bcast per class). The
/// partials are combined in rank order, so every rank of a class ends with
/// the same bits.
bool PeGen::combineChain(const PV &part, const Plc &pp0, const PV &acc,
                         const std::function<std::string(const std::string &,
                                                         const std::string &)>
                             &comb,
                         const std::string &ind) {
  Plc pp = pp0;
  size_t j = 0;
  while (j < pp.dg.size() && pp.dg[j].dim >= 0)
    ++j;
  int64_t S = 1;
  for (size_t k = j; k < pp.dg.size(); ++k) {
    if (pp.dg[k].dim != -2)
      return false;
    S *= pp.dg[k].cnt;
  }
  if (j == pp.dg.size() || S < 2 || !isPlain(part) || !isPlain(acc))
    return false;
  int64_t C = pp.ranks() / S;
  int64_t n = part.t.n, w = n * elemWords(part.t.et);
  PV stg = staging(part.t);
  std::string sS = std::to_string(S), in2 = ind + "  ", in3 = in2 + "  ";
  code += ind + "if (grp_rank < " + std::to_string(C * S) + ") {\n";
  code += in2 + "if (grp_rank % " + sS + " > 0) {\n";
  code += in3 + "grp_recv_prev(@ptrcast([*]u32, " + stg.p + "), " +
          std::to_string(w) + ");\n";
  code += in3 + forRange(n) + " |xe| { " + sto(part.p, "xe") + " = " +
          comb(stg.p + "[xe]", part.p + "[xe]") + "; }\n";
  code += in2 + "}\n";
  code += in2 + "if (grp_rank % " + sS + " < " + std::to_string(S - 1) +
          ") {\n";
  code += in3 + "grp_send_next(@ptrcast([*]u32, " + ptrOf(part) + "), " +
          std::to_string(w) + ");\n";
  code += in2 + "}\n";
  code += ind + "}\n";
  std::string c = fresh("xr");
  code += ind + "for (@range(i16, " + std::to_string(C) + " + sh_z)) |" + c +
          "| {\n";
  code += in2 + "grp_bcast(@ptrcast([*]u32, " + ptrOf(part) + "), " + c +
          " * " + sS + " + " + std::to_string(S - 1) + ", @ptrcast([*]u32, " +
          stg.p + "), " + std::to_string(w) + ");\n";
  // With no split dimension left the result is replicated: every rank,
  // idle ones included, takes the total.
  code += in2 + (j == 0 ? std::string("{\n")
                        : "if (grp_rank / " + sS + " == " + c + ") {\n");
  code += in3 + forRange(n) + " |xe| { " + sto(acc.p, "xe") + " = " +
          stg.p + "[xe]; }\n";
  code += in2 + "}\n";
  code += ind + "}\n";
  return true;
}

void PeGen::bindOperand(mlir::Operation *op, unsigned k, const Plc &target,
                        const std::string &ind,
                        llvm::DenseSet<mlir::Value> &dying,
                        std::vector<Bind> &binds, std::vector<PV> &temps) {
  mlir::Value v = op->getOperand(k);
  for (const Bind &b : binds)
    if (b.v == v)
      return;
  if (unplaced.contains(v)) {
    adopt(v, target);
    return;
  }
  PV old = vals.lookup(v);
  size_t before = temps.size();
  PV f = frameOf(v, target, ind, temps);
  if (!old.splat && !isVirtual(old) && temps.size() == before)
    return;
  binds.push_back({v, old, dying.contains(v)});
  vals[v] = f;
  dying.erase(v);
}

void PeGen::unbind(std::vector<Bind> &binds, std::vector<PV> &temps,
                   llvm::DenseSet<mlir::Value> &dying) {
  for (auto it = binds.rbegin(); it != binds.rend(); ++it) {
    vals[it->v] = it->old;
    if (it->wasDying)
      dying.insert(it->v);
  }
  binds.clear();
  for (const PV &t : temps)
    release(t);
  temps.clear();
}

/// Elementwise ops cheap enough to recompute wherever a virtual value is
/// read.
static bool cheapElementwise(llvm::StringRef nm) {
  static const char *kCheap[] = {
      "stablehlo.compare",  "stablehlo.select",   "stablehlo.and",
      "stablehlo.or",       "stablehlo.xor",      "stablehlo.not",
      "stablehlo.add",      "stablehlo.subtract", "stablehlo.multiply",
      "stablehlo.negate",   "stablehlo.maximum",  "stablehlo.minimum",
      "stablehlo.clamp",    "stablehlo.convert",  "stablehlo.abs"};
  for (const char *c : kCheap)
    if (nm == c)
      return true;
  return false;
}

static int vxNodes(const PV &v) {
  if (!isVirtual(v))
    return 0;
  int n = 1;
  for (const PV &a : v.vexpr->args)
    n += vxNodes(a);
  return n;
}

std::string PeGen::evalVX(const VX &x, const TT &t,
                          const std::vector<std::string> &g) {
  auto argAt = [&](const PV &a, const std::vector<std::string> &gi) {
    if (a.splat)
      return a.s;
    if (isVirtual(a))
      return evalVX(*a.vexpr, a.t, gi);
    return atv(a, gi);
  };
  if (x.kind == VX::Iota) {
    std::string i = g[x.dim];
    std::string result;
    if (t.et == ET::F32)
      result = "@as(f32, " + i + ")";
    else if (i == "0")
      result = intLit(t.et, 0);
    else
      result = "@as(" + std::string(cslTy(t.et)) + ", " + i + ")";
    // Tier 6: apply narrow-type rounding for iota results. Without this,
    // a bf16/f16/i8 iota produces unrounded values in the storage word.
    // (snapResults exempts virtual values since they are rounded here at
    // evaluation time.)
    if (t.nk != NK::None && snapExpr(t.nk, "x") != "x")
      result = snapExpr(t.nk, result);
    return result;
  }
  if (x.kind == VX::Map) {
    const PV &a = x.args[0];
    std::vector<std::string> gi(x.mj.size());
    for (size_t d = 0; d < x.mj.size(); ++d) {
      if (x.mj[d] < 0) {
        gi[d] = std::to_string(x.mc[d]);
        continue;
      }
      std::string s = g[x.mj[d]];
      if (x.ma[d] != 1 && s != "0")
        s = s + "*" + std::to_string(x.ma[d]);
      if (x.mc[d])
        s = s == "0" ? std::to_string(x.mc[d])
                     : "(" + s + " + " + std::to_string(x.mc[d]) + ")";
      gi[d] = s;
    }
    return argAt(a, gi);
  }
  std::vector<std::string> a;
  std::vector<ET> aet;
  for (const PV &arg : x.args) {
    a.push_back(argAt(arg, arg.t.shape.size() != g.size()
                               ? std::vector<std::string>(arg.t.shape.size(),
                                                          "0")
                               : g));
    aet.push_back(arg.t.et);
  }
  std::string e, e2;
  scalarExpr(x.op, a, aet, t.et, e, e2);
  llvm::StringRef nm = x.op->getName().getStringRef();
  bool exact = nm == "stablehlo.select" || nm == "stablehlo.maximum" ||
               nm == "stablehlo.minimum" || nm == "stablehlo.clamp";
  return t.nk == NK::None || exact ? e : snapExpr(t.nk, e);
}

/// The placement of reshape(v), v placed `pi`, when every rank's block of v
/// is still one block of the result (the reshape is then local: the block's
/// array is reinterpreted). Dimensions are matched in groups whose extents
/// multiply alike; inside a group, split dimensions must be a run of
/// whole-index dimensions then one blocked dimension (a merge), or one
/// dimension blocked by a multiple of the inner extents (a split), with no
/// partial block.
static bool reshapePlc(const std::vector<int64_t> &in, const Plc &pi,
                       const std::vector<int64_t> &out, Plc &po) {
  std::vector<int64_t> a, b;
  for (size_t d = 0; d < in.size(); ++d)
    if (in[d] > 1)
      a.push_back(d);
  for (size_t d = 0; d < out.size(); ++d)
    if (out[d] > 1)
      b.push_back(d);
  po = Plc();
  // A split dimension of extent 1 holds data on its first block's ranks
  // only: no reshape keeps that.
  for (const Plc::Dg &g : pi.dg)
    if (g.dim >= 0 && in[g.dim] == 1)
      return false;
  std::vector<std::vector<Plc::Dg>> repl(pi.dg.size());
  for (size_t k = 0; k < pi.dg.size(); ++k)
    if (pi.dg[k].dim < 0)
      repl[k] = {pi.dg[k]};
  size_t i = 0, j = 0;
  while (i < a.size() || j < b.size()) {
    if (i >= a.size() || j >= b.size())
      return false;
    std::vector<int64_t> A{a[i]}, B{b[j]};
    int64_t pa = in[a[i++]], pb = out[b[j++]];
    while (pa != pb) {
      if (pa < pb) {
        if (i >= a.size())
          return false;
        A.push_back(a[i]);
        pa *= in[a[i++]];
      } else {
        if (j >= b.size())
          return false;
        B.push_back(b[j]);
        pb *= out[b[j++]];
      }
    }
    std::vector<int> ks;
    for (int64_t d : A)
      if (int k = pi.find(d); k >= 0)
        ks.push_back(k);
    if (ks.empty())
      continue;
    if (A.size() == 1 && B.size() == 1) {
      Plc::Dg g = pi.dg[ks[0]];
      g.dim = B[0];
      repl[ks[0]] = {g};
      continue;
    }
    if (B.size() == 1) {
      // Merge: A[0..m] split (consecutive digits), A[0..m-1] by single
      // index, the rest whole.
      size_t m = ks.size() - 1;
      for (size_t q = 0; q < ks.size(); ++q) {
        if (pi.dg[ks[q]].dim != A[q])
          return false;
        if (q && ks[q] != ks[q - 1] + 1)
          return false;
        if (q < m && pi.dg[ks[q]].blk != 1)
          return false;
      }
      const Plc::Dg &last = pi.dg[ks[m]];
      if (in[A[m]] % last.blk || last.cnt * last.blk != in[A[m]])
        return false;
      int64_t inner = 1, cnt = 1;
      for (size_t q = m + 1; q < A.size(); ++q)
        inner *= in[A[q]];
      for (int k : ks)
        cnt *= pi.dg[k].cnt;
      repl[ks[0]] = {{B[0], last.blk * inner, cnt}};
      for (size_t q = 1; q < ks.size(); ++q)
        repl[ks[q]] = {};
      continue;
    }
    if (A.size() == 1) {
      // Split: the block is a multiple of the trailing extents.
      const Plc::Dg &g = pi.dg[ks[0]];
      if (g.cnt * g.blk != in[A[0]])
        return false;
      int64_t T = 1;
      int jj = (int)B.size() - 1;
      for (; jj >= 0; --jj) {
        if (g.blk % T == 0 && g.blk / T <= out[B[jj]] &&
            out[B[jj]] % (g.blk / T) == 0 && g.blk / T >= 1)
          break;
        T *= out[B[jj]];
        if (T > g.blk)
          return false;
      }
      if (jj < 0)
        return false;
      std::vector<Plc::Dg> nd;
      for (int q = 0; q < jj; ++q)
        nd.push_back({B[q], 1, out[B[q]]});
      int64_t bb = g.blk / T;
      nd.push_back({B[jj], bb, out[B[jj]] / bb});
      int64_t c = 1;
      for (auto &x : nd)
        c *= x.cnt;
      if (c != g.cnt)
        return false;
      repl[ks[0]] = nd;
      continue;
    }
    return false;
  }
  for (auto &r : repl)
    for (auto &g : r)
      if (g.cnt > 1 || g.dim < 0)
        po.dg.push_back(g);
  return true;
}

/// A reduce body that is one commutative op of its two arguments with
/// `init` (a splat constant) its identity: partial reductions of the
/// blocks then combine exactly (each element once, init no more often
/// than the identity allows). maximum, minimum, and, or are idempotent, so
/// any init will do: every partial includes it, and op(init, init) = init.
/// Returns the op, or null.
static mlir::Operation *identityReduce(mlir::Operation *op) {
  if (op->getNumResults() != 1 || op->getNumRegions() != 1 ||
      !op->getRegion(0).hasOneBlock())
    return nullptr;
  mlir::Block &blk = op->getRegion(0).front();
  if (blk.getNumArguments() != 2)
    return nullptr;
  auto it = blk.begin();
  mlir::Operation *body = &*it;
  if (++it == blk.end())
    return nullptr;
  mlir::Operation *ret = &*it;
  if (ret->getName().getStringRef() != "stablehlo.return" ||
      ret->getNumOperands() != 1 || ret->getOperand(0) != body->getResult(0))
    return nullptr;
  if (body->getNumOperands() != 2 ||
      !((body->getOperand(0) == blk.getArgument(0) &&
         body->getOperand(1) == blk.getArgument(1)) ||
        (body->getOperand(1) == blk.getArgument(0) &&
         body->getOperand(0) == blk.getArgument(1))))
    return nullptr;
  llvm::StringRef bn = body->getName().getStringRef();
  if (bn == "stablehlo.maximum" || bn == "stablehlo.minimum" ||
      bn == "stablehlo.and" || bn == "stablehlo.or")
    return body;
  mlir::Operation *init = op->getOperand(1).getDefiningOp();
  if (!init || init->getName().getStringRef() != "stablehlo.constant")
    return nullptr;
  auto da = mlir::dyn_cast_or_null<mlir::DenseElementsAttr>(
      getAttr(init, "value"));
  if (!da || !da.isSplat())
    return nullptr;
  llvm::StringRef nm = body->getName().getStringRef();
  mlir::Type et = da.getElementType();
  if (mlir::isa<mlir::FloatType>(et)) {
    llvm::APFloat v = da.getSplatValue<llvm::APFloat>();
    if ((nm == "stablehlo.add" && v.isZero()) ||
        (nm == "stablehlo.multiply" && v.isExactlyValue(1.0)) ||
        (nm == "stablehlo.maximum" && v.isInfinity() && v.isNegative()) ||
        (nm == "stablehlo.minimum" && v.isInfinity() && !v.isNegative()))
      return body;
    return nullptr;
  }
  auto it2 = mlir::dyn_cast<mlir::IntegerType>(et);
  if (!it2)
    return nullptr;
  llvm::APInt v = da.getSplatValue<llvm::APInt>();
  bool uns = it2.isUnsigned();
  if ((nm == "stablehlo.add" && v.isZero()) ||
      (nm == "stablehlo.or" && v.isZero()) ||
      (nm == "stablehlo.xor" && v.isZero()) ||
      (nm == "stablehlo.multiply" && v.isOne()) ||
      (nm == "stablehlo.and" && v.isAllOnes()) ||
      (nm == "stablehlo.maximum" &&
       (uns ? v.isZero() : v.isMinSignedValue())) ||
      (nm == "stablehlo.minimum" &&
       (uns ? v.isAllOnes() : v.isMaxSignedValue())))
    return body;
  return nullptr;
}

bool PeGen::lowerOpSpmd(mlir::Operation *op, const std::string &ind,
                        llvm::DenseSet<mlir::Value> &dying) {
  llvm::StringRef nm = op->getName().getStringRef();
  if (nm == "stablehlo.constant") {
    TT g;
    if (!typeOf(op->getResult(0), g, true))
      return false;
    auto da = mlir::dyn_cast_or_null<mlir::DenseElementsAttr>(
        getAttr(op, "value"));
    if (!da || da.isSplat())
      return lowerOpLocal(op, ind, dying);
    if (smallT(g)) {
      // A small non-splat dense constant is a captured host input just
      // like a big one: lowerOpLocal registers it in ps.captures and
      // operandIdx, so it must also be in hostIdxOf or the SPMD metadata
      // (built from hostIdxOf) will default-insert a zero entry for it.
      if (!lowerOpLocal(op, ind, dying))
        return false;
      auto ci = ps.captureIdx.find(op);
      if (ci != ps.captureIdx.end())
        hostIdxOf[op->getResult(0)] = ci->second;
      return true;
    }
    // A big dense constant is a captured host input: split like an
    // argument, by its first reader.
    if (!lowerOpLocal(op, ind, dying))
      return false;
    dataBytes -= g.n * elemBytes(g.et);
    unplaced.insert(op->getResult(0));
    hostIdxOf[op->getResult(0)] = ps.captureIdx[op];
    return true;
  }
  if (nm == "stablehlo.iota") {
    TT g;
    if (!typeOf(op->getResult(0), g, true))
      return false;
    auto da = mlir::dyn_cast_or_null<mlir::IntegerAttr>(
        getAttr(op, "iota_dimension"));
    if (!da || da.getInt() < 0 || da.getInt() >= (int64_t)g.shape.size() ||
        g.et == ET::I1)
      return fail("stablehlo.iota: bad iota_dimension or i1 result");
    PV v;
    v.t = g;
    v.vexpr = std::make_shared<VX>();
    v.vexpr->kind = VX::Iota;
    v.vexpr->dim = da.getInt();
    vals[op->getResult(0)] = v;
    return true;
  }
  if (nm == "stablehlo.bitcast_convert" &&
      mlir::cast<mlir::ShapedType>(op->getResult(0).getType()).getRank() !=
          mlir::cast<mlir::ShapedType>(op->getOperand(0).getType()).getRank())
    return spmdLocalOrReplicate(op, ind, dying, {});
  if (isElementwise(nm))
    return spmdElementwise(op, ind, dying);
  if (nm == "stablehlo.broadcast_in_dim" || nm == "stablehlo.transpose" ||
      nm == "stablehlo.reshape" || nm == "stablehlo.slice")
    return spmdView(op, ind, dying);
  if (nm == "stablehlo.dot_general")
    return spmdDot(op, ind, dying);
  if (nm == "stablehlo.reduce")
    return spmdReduce(op, ind, dying);
  if (nm == "stablehlo.gather" || nm == "stablehlo.dynamic_slice")
    return spmdWindowPull(op, ind, dying);
  if (nm == "stablehlo.dynamic_update_slice")
    return spmdUpdateSlice(op, ind, dying);
  if (nm == "stablehlo.scatter")
    return spmdScatter(op, ind, dying);
  if (nm == "stablehlo.pad" || nm == "stablehlo.concatenate" ||
      nm == "stablehlo.reverse")
    return spmdBoxMove(op, ind, dying);
  if (nm == "stablehlo.while" || nm == "stablehlo.if" ||
      nm == "stablehlo.case")
    return lowerOpLocal(op, ind, dying);
  if (nm == "stablehlo.sort") {
    int64_t rank =
        mlir::cast<mlir::ShapedType>(op->getOperand(0).getType()).getRank();
    auto da = mlir::dyn_cast_or_null<mlir::IntegerAttr>(getAttr(op, "dimension"));
    int64_t dim = da ? da.getInt() : -1;
    if (dim < 0)
      dim += rank;
    std::vector<bool> bd(rank, true);
    if (dim >= 0 && dim < rank)
      bd[dim] = false;
    return spmdLocalOrReplicate(
        op, ind, dying,
        std::vector<std::vector<bool>>(op->getNumOperands(), bd));
  }
  if (nm == "stablehlo.triangular_solve") {
    bool handled = false;
    bool ok = spmdTrsmRows(op, ind, dying, handled);
    if (handled)
      return ok;
  }
  if (nm == "stablehlo.cholesky" || nm == "stablehlo.triangular_solve") {
    std::vector<std::vector<bool>> bds;
    for (mlir::Value o : op->getOperands()) {
      int64_t rank = mlir::cast<mlir::ShapedType>(o.getType()).getRank();
      std::vector<bool> bd(rank, true);
      for (int64_t d = std::max<int64_t>(0, rank - 2); d < rank; ++d)
        bd[d] = false;
      bds.push_back(bd);
    }
    return spmdLocalOrReplicate(op, ind, dying, bds);
  }
  // Everything else runs on values every rank holds whole.
  return spmdLocalOrReplicate(op, ind, dying, {});
}

/// An op that is local when its operands are split only along the
/// dimensions `batchDims[k]` marks (all of them in the same way); otherwise
/// (or with no batchDims) its operands are first gathered whole onto every
/// rank. Results take the operands' placement.
bool PeGen::spmdLocalOrReplicate(
    mlir::Operation *op, const std::string &ind,
    llvm::DenseSet<mlir::Value> &dying,
    const std::vector<std::vector<bool>> &batchDims) {
  Plc target;
  bool found = false;
  if (!batchDims.empty()) {
    for (unsigned k = 0; k < op->getNumOperands() && !found; ++k) {
      mlir::Value v = op->getOperand(k);
      if (unplaced.contains(v) || !plcs.count(v))
        continue;
      Plc p = plcOf(v);
      for (Plc::Dg &g : p.dg)
        if (g.dim >= 0 && (g.dim >= (int64_t)batchDims[k].size() ||
                           !batchDims[k][g.dim]))
          g.dim = -1;
      // Rank-matching operands share their batch dimensions.
      p.norm();
      target = p;
      found = true;
      TT g;
      typeOf(v, g, true);
      if (weak(target, g)) {
        Plc f = fresh(g, &batchDims[k]);
        if (localWords(f, g) < localWords(target, g))
          target = f;
      }
    }
    if (!found) {
      bool big = false;
      TT g0;
      for (unsigned k = 0; k < op->getNumOperands(); ++k) {
        TT g;
        if (!typeOf(op->getOperand(k), g, true))
          return false;
        if (!smallT(g) && !big) {
          big = true;
          target = fresh(g, &batchDims[k]);
        }
      }
    }
  }
  std::vector<Bind> binds;
  std::vector<PV> temps;
  for (unsigned k = 0; k < op->getNumOperands(); ++k) {
    TT g;
    if (!typeOf(op->getOperand(k), g, true))
      return false;
    if (!target.rep() &&
        mlir::cast<mlir::ShapedType>(op->getOperand(k).getType()).getRank() !=
            mlir::cast<mlir::ShapedType>(op->getOperand(0).getType())
                .getRank())
      return fail("'" + op->getName().getStringRef().str() +
                  "' on operands of different ranks split across an SPMD "
                  "group is not supported");
    if (target.rep() && !gatherableT(g) &&
        !isVirtual(vals.lookup(op->getOperand(k))))
      return fail("'" + op->getName().getStringRef().str() + "' needs its "
                  "operand " + typeStr(op->getOperand(k).getType()) +
                  " whole on every rank of an SPMD group, and it is too big "
                  "to gather (more than 4096 words) (the generic lowering splits only " +
                  "elementwise ops, views, dot_general, reduce, gather, "
                  "dynamic slices, pad and concatenate, and batched "
                  "sort / cholesky / triangular_solve, across ranks)");
    bindOperand(op, k, target, ind, dying, binds, temps);
  }
  for (mlir::Value r : op->getResults())
    setPlc(r, target);
  bool ok = lowerOpLocal(op, ind, dying);
  unbind(binds, temps, dying);
  if (!ok)
    return false;
  // A result held whole along a split axis of the region (the op needed
  // its dimension whole) is cut back to its block: a local copy that frees
  // the rest.
  for (mlir::Value r : op->getResults()) {
    TT g;
    if (!typeOf(r, g, true) || smallT(g))
      continue;
    PV v = vals.lookup(r);
    if (!isPlain(v) || v.buf < 0)
      continue;
    Plc cur = plcOf(r), f = fresh(g);
    if (cur.dg.size() != f.dg.size() || samePlc(cur, f))
      continue;
    bool refine = true;
    for (size_t k = 0; k < cur.dg.size() && refine; ++k) {
      const Plc::Dg &c = cur.dg[k], &t = f.dg[k];
      refine = c.cnt == t.cnt &&
               ((c.dim == t.dim && (c.dim < 0 || c.blk == t.blk)) ||
                (c.dim == -1 && t.dim >= 0 && cur.find(t.dim) < 0));
    }
    if (!refine)
      continue;
    std::vector<PV> rt;
    PV view = frameOfPV(v, g, cur, f, ind, rt);
    setPlc(r, f);
    TT lt;
    typeOf(r, lt);
    PV m = newBuf(lt);
    copyAll(m, view, ind);
    for (const PV &x : rt)
      release(x);
    release(v);
    vals[r] = m;
  }
  return true;
}

bool PeGen::spmdElementwise(mlir::Operation *op, const std::string &ind,
                            llvm::DenseSet<mlir::Value> &dying) {
  TT g;
  if (!typeOf(op->getResult(0), g, true))
    return false;
  // The placement of the operand with the most elements wins; the others
  // are brought to it.
  Plc target;
  bool anyS = false, anyU = false;
  int64_t bestN = -1;
  for (mlir::Value o : op->getOperands()) {
    if (unplaced.contains(o)) {
      anyU = true;
      continue;
    }
    auto it = plcs.find(o);
    if (it == plcs.end())
      continue;
    TT go;
    typeOf(o, go, true);
    if (go.n > bestN) {
      bestN = go.n;
      target = it->second;
      anyS = true;
    }
  }
  if (anyS && weak(target, g))
    target = fresh(g);
  if (anyS) {
    Plc f = fresh(g);
    if (refines(target, f))
      target = f;
  }
  if (!anyS) {
    if (smallT(g)) {
      target = Plc();
    } else if (!anyU && cheapElementwise(op->getName().getStringRef())) {
      // Replicated, iota and splat operands only, too big to hold: a
      // virtual value (each reader recomputes the elements it reads).
      PV v;
      v.t = g;
      v.vexpr = std::make_shared<VX>();
      v.vexpr->kind = VX::Op;
      v.vexpr->op = op;
      int nodes = 1;
      for (mlir::Value o : op->getOperands()) {
        PV a = vals.lookup(o);
        nodes += vxNodes(a);
        v.vexpr->args.push_back(a);
      }
      std::vector<std::string> probe;
      std::vector<ET> pet;
      for (const PV &a : v.vexpr->args) {
        probe.push_back("x");
        pet.push_back(a.t.et);
      }
      std::string e, e2;
      if (nodes <= 12 && scalarExpr(op, probe, pet, g.et, e, e2)) {
        retain(v);
        vals[op->getResult(0)] = v;
        return true;
      }
      target = fresh(g);
    } else {
      target = fresh(g);
    }
  }
  std::vector<Bind> binds;
  std::vector<PV> temps;
  for (unsigned k = 0; k < op->getNumOperands(); ++k)
    bindOperand(op, k, target, ind, dying, binds, temps);
  setPlc(op->getResult(0), target);
  bool ok = lowerOpLocal(op, ind, dying);
  unbind(binds, temps, dying);
  return ok;
}

/// broadcast_in_dim, transpose, reshape, slice: views of the operand's
/// block when they keep each rank's block one block; otherwise the
/// operand is redistributed first.
bool PeGen::spmdView(mlir::Operation *op, const std::string &ind,
                     llvm::DenseSet<mlir::Value> &dying) {
  llvm::StringRef nm = op->getName().getStringRef();
  mlir::Value in = op->getOperand(0);
  TT gi, go;
  if (!typeOf(in, gi, true) || !typeOf(op->getResult(0), go, true))
    return false;
  ensurePlaced(in);
  PV ip = vals.lookup(in);
  int64_t ri = gi.shape.size(), ro = go.shape.size();
  // A virtual operand: a virtual index map.
  auto mapVirtual = [&](std::vector<int64_t> mj, std::vector<int64_t> ma,
                        std::vector<int64_t> mc) {
    PV v;
    v.t = go;
    v.vexpr = std::make_shared<VX>();
    v.vexpr->kind = VX::Map;
    v.vexpr->args.push_back(ip);
    v.vexpr->mj = std::move(mj);
    v.vexpr->ma = std::move(ma);
    v.vexpr->mc = std::move(mc);
    retain(v);
    vals[op->getResult(0)] = v;
    return true;
  };
  Plc pi = plcOf(in);
  if (nm == "stablehlo.broadcast_in_dim") {
    std::vector<int64_t> bd;
    if (!readI64s(getAttr(op, "broadcast_dimensions"), bd) ||
        (int64_t)bd.size() != ri)
      return fail("stablehlo.broadcast_in_dim: bad broadcast_dimensions");
    if (isVirtual(ip)) {
      std::vector<int64_t> mj(ri), ma(ri, 1), mc(ri, 0);
      for (int64_t d = 0; d < ri; ++d)
        mj[d] = gi.shape[d] == 1 ? -1 : bd[d];
      return mapVirtual(mj, ma, mc);
    }
    if (ip.splat || pi.dg.empty())
      return lowerOpLocal(op, ind, dying);
    // A split dimension of extent 1 (a slice of a split dimension) holds
    // data on the ranks of its first block only: the broadcast needs it on
    // every rank along that digit.
    std::vector<PV> btemps;
    {
      Plc pu = pi;
      bool unit = false;
      for (Plc::Dg &g : pu.dg)
        if (g.dim >= 0 && gi.shape[g.dim] == 1) {
          g.dim = -1;
          unit = true;
        }
      if (unit) {
        ip = frameOf(in, pu, ind, btemps);
        pi = pu;
        pi.norm();
        if (pi.dg.empty()) {
          // Now replicated: a plain view of every rank's copy.
          PV v = viewOf(ip, go, viewStrides(ip), ip.voff);
          std::vector<int64_t> vst(ro, 0);
          auto ist0 = viewStrides(ip);
          for (int64_t d = 0; d < ri; ++d)
            if (gi.shape[d] != 1)
              vst[bd[d]] = ist0[d];
          release(v);
          vals[op->getResult(0)] = viewOf(ip, go, vst, ip.voff);
          for (const PV &x : btemps)
            release(x);
          return true;
        }
      }
    }
    Plc po = pi;
    for (Plc::Dg &g : po.dg)
      if (g.dim >= 0)
        g.dim = bd[g.dim];
    setPlc(op->getResult(0), po);
    TT t;
    typeOf(op->getResult(0), t);
    auto ist = viewStrides(ip);
    std::vector<int64_t> vst(ro, 0);
    for (int64_t d = 0; d < ri; ++d)
      if (gi.shape[d] != 1)
        vst[bd[d]] = ist[d];
    vals[op->getResult(0)] = viewOf(ip, t, vst, ip.voff);
    for (const PV &x : btemps)
      release(x);
    return true;
  }
  if (nm == "stablehlo.transpose") {
    std::vector<int64_t> perm;
    if (!readI64s(getAttr(op, "permutation"), perm) ||
        (int64_t)perm.size() != ro)
      return fail("stablehlo.transpose: bad permutation");
    if (isVirtual(ip)) {
      std::vector<int64_t> mj(ri), ma(ri, 1), mc(ri, 0);
      for (int64_t j = 0; j < ro; ++j)
        mj[perm[j]] = j;
      return mapVirtual(mj, ma, mc);
    }
    if (!ip.splat && !pi.dg.empty()) {
      Plc po = pi;
      for (Plc::Dg &g : po.dg)
        if (g.dim >= 0)
          for (int64_t j = 0; j < ro; ++j)
            if (perm[j] == g.dim) {
              g.dim = j;
              break;
            }
      setPlc(op->getResult(0), po);
    }
    return lowerOpLocal(op, ind, dying);
  }
  if (nm == "stablehlo.slice") {
    std::vector<int64_t> starts, strides;
    if (!readI64s(getAttr(op, "start_indices"), starts) ||
        (int64_t)starts.size() != ri)
      return fail("stablehlo.slice: bad start_indices");
    if (!readI64s(getAttr(op, "strides"), strides))
      strides.assign(ri, 1);
    if (isVirtual(ip)) {
      std::vector<int64_t> mj(ri), ma = strides, mc = starts;
      for (int64_t d = 0; d < ri; ++d)
        mj[d] = d;
      return mapVirtual(mj, ma, mc);
    }
    if (ip.splat || pi.dg.empty())
      return lowerOpLocal(op, ind, dying);
    bool local = true, unit = true;
    for (int64_t d = 0; d < ri; ++d)
      unit &= strides[d] == 1;
    for (const Plc::Dg &g : pi.dg)
      if (g.dim >= 0 && (starts[g.dim] != 0 || strides[g.dim] != 1))
        local = false;
    if (local) {
      setPlc(op->getResult(0), pi);
      return lowerOpLocal(op, ind, dying);
    }
    std::vector<PV> temps;
    if (!unit) {
      // A strided slice: local along the split dimensions it leaves in
      // place (start 0, stride 1); the others are gathered whole first
      // (a typed error when the operand is too big to gather).
      std::vector<bool> bd(ri);
      for (int64_t d = 0; d < ri; ++d)
        bd[d] = starts[d] == 0 && strides[d] == 1;
      return spmdLocalOrReplicate(op, ind, dying, {bd});
    }
    Plc po = smallT(go) ? Plc() : fresh(go);
    setPlc(op->getResult(0), po);
    TT t;
    typeOf(op->getResult(0), t);
    PV r = newBuf(t);
    PV src = contiguous(ip, ind, temps);
    std::vector<int64_t> shift(ri);
    for (int64_t d = 0; d < ri; ++d)
      shift[d] = -starts[d];
    rotate(src, pi, gi.shape, r, po, go.shape, shift, nullptr, ind);
    for (const PV &x : temps)
      release(x);
    vals[op->getResult(0)] = r;
    return true;
  }
  // reshape
  if (isVirtual(ip)) {
    std::vector<int64_t> a, b;
    for (int64_t d = 0; d < ri; ++d)
      if (gi.shape[d] != 1)
        a.push_back(d);
    for (int64_t d = 0; d < ro; ++d)
      if (go.shape[d] != 1)
        b.push_back(d);
    bool unitOnly = a.size() == b.size();
    for (size_t k = 0; unitOnly && k < a.size(); ++k)
      unitOnly = gi.shape[a[k]] == go.shape[b[k]];
    if (unitOnly) {
      std::vector<int64_t> mj(ri, -1), ma(ri, 1), mc(ri, 0);
      for (size_t k = 0; k < a.size(); ++k)
        mj[a[k]] = b[k];
      return mapVirtual(mj, ma, mc);
    }
  }
  if (ip.splat)
    return lowerOpLocal(op, ind, dying);
  if (pi.dg.empty() && !isVirtual(ip) && smallT(go))
    return lowerOpLocal(op, ind, dying);
  Plc po;
  std::vector<Bind> binds;
  std::vector<PV> temps;
  if (pi.dg.empty() && !isVirtual(ip)) {
    // A replicated operand: the result is held whole too.
    return lowerOpLocal(op, ind, dying);
  }
  if (!isVirtual(ip) && reshapePlc(gi.shape, pi, go.shape, po)) {
    setPlc(op->getResult(0), po);
    return lowerOpLocal(op, ind, dying);
  }
  // Redistribute the operand into blocks that map onto a split of the
  // result: the result split on its outer dimensions if some operand split
  // maps onto it, else on the dimensions the reshape leaves alone; failing
  // both, every element moves by its flat index.
  Plc pi2;
  bool found = smallT(go);
  if (!found) {
    std::vector<bool> keep(ro, false);
    {
      // Result dimensions in a one-to-one group of the reshape.
      std::vector<int64_t> a, b;
      for (int64_t d = 0; d < ri; ++d)
        if (gi.shape[d] > 1)
          a.push_back(d);
      for (int64_t d = 0; d < ro; ++d)
        if (go.shape[d] > 1)
          b.push_back(d);
      size_t i = 0, j = 0;
      while (i < a.size() && j < b.size()) {
        int64_t pa = gi.shape[a[i]], pb = go.shape[b[j]];
        size_t i0 = i, j0 = j;
        ++i;
        ++j;
        while (pa != pb && i <= a.size() && j <= b.size()) {
          if (pa < pb && i < a.size())
            pa *= gi.shape[a[i++]];
          else if (pb < pa && j < b.size())
            pb *= go.shape[b[j++]];
          else
            break;
        }
        if (i - i0 == 1 && j - j0 == 1)
          keep[b[j0]] = true;
      }
    }
    for (int attempt = 0; attempt < 2 && !found; ++attempt) {
      Plc cand = attempt == 0 ? fresh(go) : fresh(go, &keep);
      Plc back, chk;
      if (!cand.dg.empty() && reshapePlc(go.shape, cand, gi.shape, back) &&
          reshapePlc(gi.shape, back, go.shape, chk) && samePlc(chk, cand)) {
        po = cand;
        pi2 = back;
        found = true;
      }
    }
  }
  if (!found) {
    po = fresh(go);
    setPlc(op->getResult(0), po);
    TT t;
    typeOf(op->getResult(0), t);
    PV r = newBuf(t);
    PV src = isVirtual(ip) || pi.dg.empty() ? ip : contiguous(ip, ind, temps);
    moveFlat(src, isVirtual(ip) ? Plc() : pi, gi, r, po, go, ind);
    for (const PV &x : temps)
      release(x);
    vals[op->getResult(0)] = r;
    return true;
  }
  bindOperand(op, 0, pi2, ind, dying, binds, temps);
  setPlc(op->getResult(0), po);
  bool ok = lowerOpLocal(op, ind, dying);
  unbind(binds, temps, dying);
  return ok;
}

/// Every element of `src` (placement sp, global type gi) to the element of
/// `dst` (placement dp, global type go) with the same row-major flat index
/// — a reshape no block layout maps — through the group: in each round,
/// each rank copies the elements of its block whose source is in the
/// round's block (an index computation per element and round).
void PeGen::moveFlat(const PV &src, const Plc &sp, const TT &gi,
                     const PV &dst, const Plc &dp, const TT &go,
                     const std::string &ind) {
  const char *ix = gWideIdx ? "i32" : "i32";
  std::string in2 = ind;
  bool rounds = !sp.dg.empty();
  PV stg;
  std::vector<std::string> sl(gi.shape.size(), "0"),
      sn(gi.shape.size());
  for (size_t d = 0; d < gi.shape.size(); ++d)
    sn[d] = std::to_string(gi.shape[d]);
  if (rounds) {
    stg = staging(src.t);
    std::string xs = fresh("xr");
    code += ind + "for (@range(i16, " + std::to_string(sp.ranks()) +
            " + sh_z)) |" + xs + "| {\n";
    in2 += "  ";
    std::string cond;
    for (size_t k = 0; k < sp.dg.size(); ++k)
      if (sp.dg[k].dim == -1)
        cond += std::string(cond.empty() ? "" : " and ") + "(" + xs + " / " +
                std::to_string(sp.place(k)) + ") % " +
                std::to_string(sp.dg[k].cnt) + " == 0";
    if (!cond.empty()) {
      code += in2 + "if (" + cond + ") {\n";
      in2 += "  ";
    }
    code += in2 + "grp_bcast(@ptrcast([*]u32, " + ptrOf(src) + "), " + xs +
            ", @ptrcast([*]u32, " + ptrOf(stg) + "), " +
            std::to_string(src.t.n * elemWords(src.t.et)) + ");\n";
    for (size_t k = 0; k < sp.dg.size(); ++k) {
      const Plc::Dg &g = sp.dg[k];
      if (g.dim < 0)
        continue;
      sl[g.dim] = fresh("xs");
      code += in2 + "const " + sl[g.dim] + ": " + ix + " = @as(" + ix +
              ", (" + xs + " / " + std::to_string(sp.place(k)) + ") % " +
              std::to_string(g.cnt) + ") * " + std::to_string(g.blk) + ";\n";
      sn[g.dim] = fresh("xs");
      code += in2 + "var " + sn[g.dim] + ": " + ix + " = " +
              std::to_string(gi.shape[g.dim]) + " - " + sl[g.dim] + ";\n";
      code += in2 + "if (" + sn[g.dim] + " > " + std::to_string(g.blk) +
              ") { " + sn[g.dim] + " = " + std::to_string(g.blk) + "; }\n";
    }
  }
  auto gost = stridesOf(go.shape), gist = stridesOf(gi.shape);
  auto dst_st = stridesOf(dst.t.shape);
  auto sst = rounds ? stridesOf(stg.t.shape) : std::vector<int64_t>();
  nest(dst.t.shape, in2,
       [&](const std::vector<std::string> &iv, const std::string &in3) {
         // Global flat index of this element.
         std::string f = fresh("xs");
         std::string e = "0";
         for (size_t j = 0; j < go.shape.size(); ++j) {
           std::string g = iv[j];
           int k = dp.find(j);
           if (k >= 0)
             g = g == "0" ? offSym(dp, k) : "(" + g + " + " + offSym(dp, k) + ")";
           if (g == "0")
             continue;
           e += " + @as(i32, " + g + ")*" + std::to_string(gost[j]);
         }
         code += in3 + "const " + f + ": i32 = " + e + ";\n";
         std::vector<std::string> sc(gi.shape.size());
         std::string inb;
         for (size_t d = 0; d < gi.shape.size(); ++d) {
           sc[d] = fresh("xs");
           code += in3 + "const " + sc[d] + ": i32 = (" + f + " / " +
                   std::to_string(gist[d]) + ") % " +
                   std::to_string(gi.shape[d]) + ";\n";
           if (rounds && sl[d] != "0")
             inb += std::string(inb.empty() ? "" : " and ") + sc[d] +
                    " >= " + sl[d] + " and " + sc[d] + " < " + sl[d] +
                    " + " + sn[d];
         }
         std::string val;
         std::vector<std::string> li(gi.shape.size());
         for (size_t d = 0; d < gi.shape.size(); ++d)
           li[d] = "@as(" + std::string(ixT()) + ", " +
                   (rounds && sl[d] != "0" ? sc[d] + " - " + sl[d] : sc[d]) +
                   ")";
         if (rounds)
           val = stg.p + "[" + linear(li, sst) + "]";
         else
           val = atv(src, li);
         std::string st = sto(dst.p, linear(iv, dst_st)) + " = " + val + ";";
         code += in3 + (inb.empty() ? st : "if (" + inb + ") { " + st + " }") +
                 "\n";
       },
       &dst.t.sx);
  if (rounds) {
    while (in2.size() > ind.size()) {
      in2.resize(in2.size() - 2);
      code += in2 + "}\n";
    }
  }
}

/// The dot_general dimension numbers.
static bool dotDims(mlir::Operation *op, std::vector<int64_t> &lb,
                    std::vector<int64_t> &rb, std::vector<int64_t> &lc,
                    std::vector<int64_t> &rc) {
  mlir::Attribute dnA = getAttr(op, "dot_dimension_numbers");
  auto dn = mlir::dyn_cast_or_null<mlir::DictionaryAttr>(dnA);
  if (dnA && !dn)
    return false;
  auto rd = [&](const char *k, std::vector<int64_t> &o) {
    mlir::Attribute a = dn ? dn.get(k) : getAttr(op, k);
    if (!a) {
      o.clear();
      return true;
    }
    return readI64s(a, o);
  };
  return rd("lhs_batching_dimensions", lb) &&
         rd("rhs_batching_dimensions", rb) &&
         rd("lhs_contracting_dimensions", lc) &&
         rd("rhs_contracting_dimensions", rc) && lb.size() == rb.size() &&
         lc.size() == rc.size();
}

/// Fills a local array with one value.
static void fillCode(std::string &code, const std::string &ind,
                     const std::string &p, int64_t n,
                     const std::string &val) {
  code += ind + forRange(n) + " |xe| {\n" + ind + "  " + sto(p, "xe") +
          " = " + val + ";\n" + ind + "}\n";
}

bool PeGen::spmdDot(mlir::Operation *op, const std::string &ind,
                    llvm::DenseSet<mlir::Value> &dying) {
  mlir::Value L = op->getOperand(0), R = op->getOperand(1),
              res = op->getResult(0);
  // Aliased operands (the same SSA value as both lhs and rhs) cannot hold
  // two different SPMD placements at once: bindOperand deduplicates by
  // value and vals[] stores one placement per value. Reject loudly rather
  // than silently compute with both operands reading the same block.
  if (L == R)
    return fail("stablehlo.dot_general: aliased operands (the same value "
                "as both lhs and rhs) are not supported on SPMD groups");
  TT gl, gr, go;
  if (!typeOf(L, gl, true) || !typeOf(R, gr, true) || !typeOf(res, go, true))
    return false;
  std::vector<int64_t> lb, rb, lc, rc;
  if (!dotDims(op, lb, rb, lc, rc))
    return lowerOpLocal(op, ind, dying); // reports the error
  auto pos = [](int64_t v, const std::vector<int64_t> &s) -> int {
    for (size_t k = 0; k < s.size(); ++k)
      if (s[k] == v)
        return (int)k;
    return -1;
  };
  std::vector<int64_t> lf, rf;
  for (int64_t d = 0; d < (int64_t)gl.shape.size(); ++d)
    if (pos(d, lb) < 0 && pos(d, lc) < 0)
      lf.push_back(d);
  for (int64_t d = 0; d < (int64_t)gr.shape.size(); ++d)
    if (pos(d, rb) < 0 && pos(d, rc) < 0)
      rf.push_back(d);
  int64_t nb = lb.size();
  // Result dimension of an lhs / rhs dimension (-1: contracted).
  auto outOf = [&](bool lhs, int64_t d) -> int64_t {
    const auto &b = lhs ? lb : rb;
    const auto &f = lhs ? lf : rf;
    if (int k = pos(d, b); k >= 0)
      return k;
    if (int k = pos(d, f); k >= 0)
      return nb + (lhs ? 0 : (int64_t)lf.size()) + k;
    return -1;
  };
  // Operand dimension of a result dimension (-1: the other operand's).
  auto inOf = [&](bool lhs, int64_t j) -> int64_t {
    if (j < nb)
      return (lhs ? lb : rb)[j];
    j -= nb;
    if (j < (int64_t)lf.size())
      return lhs ? lf[j] : -1;
    j -= lf.size();
    return lhs ? -1 : rf[j];
  };
  // A big host input nothing has split yet: split it now (on its outer
  // dimensions, which may be contracted: then the partials are added up).
  for (mlir::Value v : {L, R})
    if (unplaced.contains(v)) {
      TT g;
      typeOf(v, g, true);
      if (!smallT(g))
        adopt(v, fresh(g));
    }
  auto splitOf = [&](mlir::Value v) -> std::optional<Plc> {
    if (unplaced.contains(v) || !plcs.count(v))
      return std::nullopt;
    return plcOf(v);
  };
  std::optional<Plc> pl = splitOf(L), pr = splitOf(R);
  auto contracted = [&](const std::optional<Plc> &p, bool lhs) {
    if (!p)
      return false;
    for (const Plc::Dg &g : p->dg)
      if (g.dim >= 0 && outOf(lhs, g.dim) < 0)
        return true;
    return false;
  };
  std::vector<Bind> binds;
  std::vector<PV> temps;
  bool cl = contracted(pl, true), cr = !cl && contracted(pr, false);
  // One operand split along its contraction, the other not: stream the
  // first one's blocks past the second (spmdDotStream) when that holds less
  // than the partial results would.
  if ((cl && pr && !contracted(pr, false)) || (cr && pl)) {
    const Plc &pk = cl ? *pr : *pl;
    Plc po;
    for (const Plc::Dg &g : pk.dg)
      po.dg.push_back({g.dim < 0 ? g.dim : outOf(!cl, g.dim), g.blk, g.cnt});
    Plc pt;
    for (const Plc::Dg &g : (cl ? *pl : *pr).dg) {
      int64_t j = g.dim < 0 ? g.dim : outOf(cl, g.dim);
      pt.dg.push_back({j < 0 ? -1 : j, g.blk, g.cnt});
    }
    if (!po.dg.empty() && !weak(po, go) &&
        localWords(po, go) < localWords(pt, go)) {
      bool handled = false;
      bool ok = spmdDotStream(op, po, cl, ind, dying, handled);
      if (handled)
        return ok;
    }
  }
  if (cl || cr) {
    // A split contraction: each rank multiplies its blocks (a partial
    // result) and the group adds the partials up.
    bool lhs = cl;
    const Plc &pa = lhs ? *pl : *pr;
    Plc pp, pb;
    for (const Plc::Dg &g : pa.dg) {
      if (g.dim < 0) {
        pp.dg.push_back(g);
        pb.dg.push_back(g);
        continue;
      }
      int64_t j = outOf(lhs, g.dim);
      if (j >= 0) {
        pp.dg.push_back({j, g.blk, g.cnt});
        int64_t od = inOf(!lhs, j);
        pb.dg.push_back({od, g.blk, g.cnt});
        continue;
      }
      int k = pos(g.dim, lhs ? lc : rc);
      pp.dg.push_back({-2, g.blk, g.cnt});
      pb.dg.push_back({(lhs ? rc : lc)[k], g.blk, g.cnt});
    }
    Plc pt = pp;
    for (Plc::Dg &g : pt.dg)
      if (g.dim == -2)
        g.dim = -1;
    bindOperand(op, lhs ? 0 : 1, pa, ind, dying, binds, temps);
    bindOperand(op, lhs ? 1 : 0, pb, ind, dying, binds, temps);
    setPlc(res, pp);
    bool ok = lowerOpLocal(op, ind, dying);
    unbind(binds, temps, dying);
    if (!ok)
      return false;
    PV part = vals[res];
    pt.norm();
    TT tt = localTT(go, pt);
    PV acc = newBuf(tt);
    auto add = [](const std::string &a, const std::string &x) {
      return a + " + " + x;
    };
    if (go.nk == NK::None && combineChain(part, pp, acc, add, ind)) {
      release(part);
      vals[res] = acc;
      setPlc(res, pt);
      return true;
    }
    fillCode(code, ind, acc.p, tt.n, zeroOf(tt.et));
    rotate(part, pp, go.shape, acc, pt, go.shape,
           std::vector<int64_t>(go.shape.size(), 0),
           [](const std::string &a, const std::string &x) {
             return a + " + " + x;
           },
           ind, go.nk == NK::None ? (go.et == ET::F32 ? 1 : 2) : -1);
    release(part);
    vals[res] = acc;
    setPlc(res, pt);
    return true;
  }
  Plc po;
  if (pl) {
    for (const Plc::Dg &g : pl->dg)
      po.dg.push_back({g.dim < 0 ? g.dim : outOf(true, g.dim), g.blk, g.cnt});
  } else if (pr) {
    for (const Plc::Dg &g : pr->dg)
      po.dg.push_back({g.dim < 0 ? g.dim : outOf(false, g.dim), g.blk, g.cnt});
  } else if (!smallT(go)) {
    po = fresh(go);
  }
  if (!po.dg.empty() && weak(po, go))
    po = fresh(go);
  if (!po.dg.empty()) {
    Plc f = fresh(go);
    if (refines(po, f))
      po = f;
  }
  auto frameFor = [&](bool lhs) {
    Plc f;
    for (const Plc::Dg &g : po.dg)
      f.dg.push_back({g.dim < 0 ? g.dim : inOf(lhs, g.dim), g.blk, g.cnt});
    return f;
  };
  // An operand split along dimensions the result's placement holds whole
  // would be gathered: stream its blocks past the other operand instead
  // when the gathered frame is bigger than its own block.
  for (bool lhs : {true, false}) {
    const std::optional<Plc> &p = lhs ? pl : pr;
    if (!p || p->rep() || po.dg.empty())
      continue;
    Plc f = frameFor(lhs);
    if (samePlc(*p, f) || refines(*p, f))
      continue;
    if (localWords(f, lhs ? gl : gr) <= localWords(*p, lhs ? gl : gr))
      continue;
    bool handled = false;
    bool ok = spmdDotStream(op, po, lhs, ind, dying, handled);
    if (handled)
      return ok;
  }
  bindOperand(op, 0, frameFor(true), ind, dying, binds, temps);
  bindOperand(op, 1, frameFor(false), ind, dying, binds, temps);
  setPlc(res, po);
  bool ok = lowerOpLocal(op, ind, dying);
  unbind(binds, temps, dying);
  return ok;
}

/// dot_general with one operand S streamed past the other, K: S stays in
/// its own placement and its blocks go round the group one by one
/// (grp_bcast, one round per block), while K is read in the result's frame
/// `po`. In each round every rank whose batch blocks match the round's adds
/// the products with that block to its block of the result: a block of S's
/// free dimensions fills those result columns, a block of its contracted
/// dimensions adds one partial sum. No rank holds more of S than one block,
/// where gathering it (S split along dimensions the result holds whole) or
/// combining partials (S split along a contraction) would hold the whole.
/// `handled` false: the shapes do not suit (the caller's other paths run).
bool PeGen::spmdDotStream(mlir::Operation *op, const Plc &po0, bool streamLhs,
                          const std::string &ind,
                          llvm::DenseSet<mlir::Value> &dying, bool &handled) {
  handled = false;
  mlir::Value L = op->getOperand(0), R = op->getOperand(1),
              res = op->getResult(0);
  mlir::Value S = streamLhs ? L : R, K = streamLhs ? R : L;
  TT gl, gr, go;
  if (!typeOf(L, gl, true) || !typeOf(R, gr, true) || !typeOf(res, go, true))
    return false;
  if (go.et != ET::F32 || gl.et != ET::F32 || gr.et != ET::F32 ||
      go.nk != NK::None || gl.nk != NK::None || gr.nk != NK::None)
    return true;
  if (unplaced.contains(S) || !plcs.count(S))
    return true;
  std::vector<int64_t> lb, rb, lc, rc;
  if (!dotDims(op, lb, rb, lc, rc))
    return true;
  const TT &gs = streamLhs ? gl : gr, &gk = streamLhs ? gr : gl;
  const std::vector<int64_t> &sb = streamLhs ? lb : rb, &kb = streamLhs ? rb : lb;
  const std::vector<int64_t> &sc = streamLhs ? lc : rc, &kc = streamLhs ? rc : lc;
  auto pos = [](int64_t v, const std::vector<int64_t> &x) -> int {
    for (size_t k = 0; k < x.size(); ++k)
      if (x[k] == v)
        return (int)k;
    return -1;
  };
  std::vector<int64_t> lf, rf;
  for (int64_t d = 0; d < (int64_t)gl.shape.size(); ++d)
    if (pos(d, lb) < 0 && pos(d, lc) < 0)
      lf.push_back(d);
  for (int64_t d = 0; d < (int64_t)gr.shape.size(); ++d)
    if (pos(d, rb) < 0 && pos(d, rc) < 0)
      rf.push_back(d);
  const std::vector<int64_t> &sf = streamLhs ? lf : rf, &kf = streamLhs ? rf : lf;
  int64_t nb = lb.size();
  // Result dimension of an S / K free dimension.
  auto outS = [&](int64_t k) {
    return nb + (streamLhs ? k : (int64_t)lf.size() + k);
  };
  auto outK = [&](int64_t k) {
    return nb + (streamLhs ? (int64_t)lf.size() + k : k);
  };
  Plc po = po0;
  po.norm();
  Plc ps = plcOf(S);
  ps.norm();
  if (ps.dg.empty())
    return true;
  // po splits only batch and K-free result dimensions, each once.
  std::vector<int> poDigit(go.shape.size(), -1);
  for (size_t m = 0; m < po.dg.size(); ++m) {
    int64_t j = po.dg[m].dim;
    if (j == -2)
      return true;
    if (j < 0)
      continue;
    if (poDigit[j] >= 0)
      return true;
    poDigit[j] = (int)m;
    bool kfree = false;
    for (size_t k = 0; k < kf.size(); ++k)
      kfree |= outK(k) == j;
    if (j >= nb && !kfree)
      return true;
  }
  // S's digits: replicas (one source per class), batch digits matching the
  // result's, streamed free or contracted dimensions (each split once).
  struct SD {
    int kind; // 0 replica, 1 batch, 2 streamed
    int m;    // batch: po's digit
  };
  std::vector<SD> sdig;
  std::vector<int> sDigit(gs.shape.size(), -1);
  for (size_t k = 0; k < ps.dg.size(); ++k) {
    const Plc::Dg &g = ps.dg[k];
    if (g.dim == -2)
      return true;
    if (g.dim < 0) {
      sdig.push_back({0, -1});
      continue;
    }
    if (sDigit[g.dim] >= 0)
      return true;
    sDigit[g.dim] = (int)k;
    if (int b = pos(g.dim, sb); b >= 0) {
      int m = poDigit[b];
      if (m < 0 || po.dg[m].blk != g.blk || po.dg[m].cnt != g.cnt)
        return true;
      sdig.push_back({1, m});
      continue;
    }
    sdig.push_back({2, -1});
  }
  bool streams = false;
  for (const SD &x : sdig)
    streams |= x.kind == 2;
  if (!streams)
    return true;
  handled = true;

  // K in the result's frame: its contracted dimensions whole.
  Plc fk;
  for (const Plc::Dg &g : po.dg) {
    int64_t d = -1;
    if (g.dim >= 0 && g.dim < nb)
      d = kb[g.dim];
    else if (g.dim >= 0)
      for (size_t k = 0; k < kf.size(); ++k)
        if (outK(k) == g.dim)
          d = kf[k];
    fk.dg.push_back({g.dim < 0 ? g.dim : d, g.blk, g.cnt});
  }
  std::vector<Bind> binds;
  std::vector<PV> temps;
  bindOperand(op, streamLhs ? 1 : 0, fk, ind, dying, binds, temps);
  PV kv = vals.lookup(K);
  PV sv = contiguous(vals.lookup(S), ind, temps);
  setPlc(res, po);
  TT tl;
  typeOf(res, tl);
  TT ts = localTT(gs, ps);
  PV stg = staging(ts);
  PV out = newBuf(tl);
  fillCode(code, ind, out.p, tl.n, zeroOf(tl.et));
  auto sst = stridesOf(ts.shape), ost = stridesOf(tl.shape);
  const char *ix = ixT();
  std::string q = fresh("xr"), in2 = ind + "  ", in3 = in2 + "  ",
              in4 = in3 + "  ";
  // Segments: leading digits of S that are batch digits matching the
  // result's at the same place (or replicate in both) confine a rank's
  // rounds to the run of ranks sharing them; segments stream independently
  // (grp_bcast_seg).
  int64_t seg = 0;
  {
    size_t m = 0;
    while (m < sdig.size() && m < po.dg.size() && sdig[m].kind != 2 &&
           ps.place(m) == po.place(m) && ps.dg[m].cnt == po.dg[m].cnt &&
           ((sdig[m].kind == 1 && sdig[m].m == (int)m) ||
            (sdig[m].kind == 0 && po.dg[m].dim == -1)))
      ++m;
    if (m > 0 && !gNoSeg)
      seg = ps.place(m - 1);
  }
  std::string seglo = fresh("xl"), seghi = fresh("xh"), segn = fresh("xn");
  if (seg > 0) {
    code += ind + "const " + seglo + ": i16 = (grp_rank / " +
            std::to_string(seg) + ") * " + std::to_string(seg) + ";\n";
    code += ind + "var " + seghi + ": i16 = " + seglo + " + " +
            std::to_string(seg) + ";\n";
    code += ind + "if (" + seghi + " > grp_size) { " + seghi +
            " = grp_size; }\n";
    code += ind + "var " + segn + ": i16 = " + seghi + " - " + seglo + ";\n";
    code += ind + "if (" + seglo + " + " + segn + " > " +
            std::to_string(ps.ranks()) + ") { " + segn + " = " +
            std::to_string(ps.ranks()) + " - " + seglo + "; }\n";
    code += ind + "if (" + segn + " < 0) { " + segn + " = 0; }\n";
    std::string j = fresh("xj");
    code += ind + "for (@range(i16, " + segn + " + sh_z)) |" + j + "| {\n";
    code += ind + "  const " + q + ": i16 = " + seglo + " + " + j + ";\n";
  } else {
    code += ind + "for (@range(i16, " + std::to_string(ps.ranks()) +
            " + sh_z)) |" + q + "| {\n";
  }
  auto dig = [&](size_t k) {
    return "((@as(i32, " + q + ") / " + std::to_string(ps.place(k)) +
           ") % " + std::to_string(ps.dg[k].cnt) + ")";
  };
  std::string src = "true", match = "true";
  for (size_t k = 0; k < sdig.size(); ++k) {
    if (sdig[k].kind == 0 && (seg == 0 || ps.place(k) < seg))
      src += " and " + dig(k) + " == 0";
    else if (sdig[k].kind == 1)
      match += " and " + dig(k) + " == " + digitSym(po, sdig[k].m);
  }
  code += in2 + "if (" + src + ") {\n";
  code += in3 + "grp_bcast" + std::string(seg > 0 ? "_seg" : "") +
          "(@ptrcast([*]u32, " + ptrOf(sv) + "), " + q +
          ", @ptrcast([*]u32, " + stg.p + "), " +
          std::to_string(ts.n * elemWords(ts.et)) +
          (seg > 0 ? ", " + seglo + ", " + seghi : std::string()) + ");\n";
  code += in3 + "if (" + match + ") {\n";
  // The round's block of each streamed dimension: offset and extent.
  std::vector<std::string> soff(gs.shape.size()), sext(gs.shape.size());
  for (size_t k = 0; k < sdig.size(); ++k) {
    if (sdig[k].kind != 2)
      continue;
    int64_t d = ps.dg[k].dim, blk = ps.dg[k].blk, ext = gs.shape[d];
    std::string o = fresh("xo"), n = fresh("xn");
    code += in4 + "const " + o + " = " + dig(k) + " * " + std::to_string(blk) +
            ";\n";
    code += in4 + "const " + n + ": " + ix + " = @as(" + ix + ", if (" +
            std::to_string(ext) + " - " + o + " >= " + std::to_string(blk) +
            ") @as(i32, " + std::to_string(blk) + ") else if (" +
            std::to_string(ext) + " - " + o + " > 0) " + std::to_string(ext) +
            " - " + o + " else @as(i32, 0));\n";
    soff[d] = "@as(" + std::string(ix) + ", " + o + ")";
    sext[d] = n;
  }
  // Result loops: batch and K-free dimensions over this rank's block,
  // S-free ones over the round's block (or whole).
  std::vector<int64_t> rshape(tl.shape.begin(), tl.shape.end());
  std::vector<std::string> rsx(tl.shape.size());
  for (size_t j = 0; j < rsx.size(); ++j)
    rsx[j] = j < tl.sx.size() ? tl.sx[j] : "";
  for (size_t k = 0; k < sf.size(); ++k)
    if (!sext[sf[k]].empty())
      rsx[outS(k)] = sext[sf[k]];
  nest(rshape, in4,
       [&](const std::vector<std::string> &iv, const std::string &in5) {
         std::vector<std::string> oi = iv, kvI(gk.shape.size(), "0"),
                                  si(gs.shape.size(), "0");
         for (int64_t b = 0; b < nb; ++b) {
           kvI[kb[b]] = iv[b];
           si[sb[b]] = iv[b];
           // S holds this batch dimension whole, the result split: the
           // rank's block starts at its offset.
           if (sDigit[sb[b]] < 0 && poDigit[b] >= 0)
             si[sb[b]] = iv[b] == "0"
                             ? offSym(po, poDigit[b])
                             : "(" + offSym(po, poDigit[b]) + " + " + iv[b] +
                                   ")";
         }
         for (size_t k = 0; k < kf.size(); ++k)
           kvI[kf[k]] = iv[outK(k)];
         for (size_t k = 0; k < sf.size(); ++k) {
           si[sf[k]] = iv[outS(k)];
           if (!soff[sf[k]].empty() && iv[outS(k)] != "0")
             oi[outS(k)] = "(" + soff[sf[k]] + " + " + iv[outS(k)] + ")";
           else if (!soff[sf[k]].empty())
             oi[outS(k)] = soff[sf[k]];
         }
         std::vector<int64_t> cshape;
         std::vector<std::string> csx;
         for (int64_t d : sc) {
           cshape.push_back(ts.shape[d]);
           csx.push_back(sext[d]);
         }
         std::string acc = fresh("xs");
         code += in5 + "var " + acc + ": f32 = 0.0;\n";
         nest(cshape, in5,
              [&](const std::vector<std::string> &cv, const std::string &in6) {
                for (size_t c = 0; c < sc.size(); ++c) {
                  si[sc[c]] = cv[c];
                  std::string g = cv[c];
                  if (!soff[sc[c]].empty())
                    g = cv[c] == "0" ? soff[sc[c]]
                                     : "(" + soff[sc[c]] + " + " + cv[c] + ")";
                  kvI[kc[c]] = g;
                }
                code += in6 + acc + " = " + acc + " + " + atv(kv, kvI) +
                        " * " + stg.p + "[" + linear(si, sst) + "];\n";
              },
              &csx);
         std::string at = linear(oi, ost);
         code += in5 + sto(out.p, at) + " = " + out.p + "[" + at + "] + " +
                 acc + ";\n";
       },
       &rsx);
  code += in3 + "}\n";
  code += in2 + "}\n";
  code += ind + "}\n";
  unbind(binds, temps, dying);
  vals[res] = out;
  return true;
}

bool PeGen::spmdReduce(mlir::Operation *op, const std::string &ind,
                       llvm::DenseSet<mlir::Value> &dying) {
  unsigned nres = op->getNumResults();
  if (op->getNumOperands() != 2 * nres)
    return lowerOpLocal(op, ind, dying);
  std::vector<int64_t> dims;
  if (!readI64s(getAttr(op, "dimensions"), dims))
    return fail("stablehlo.reduce: bad dimensions");
  mlir::Value in0 = op->getOperand(0);
  TT gi, go;
  if (!typeOf(in0, gi, true) || !typeOf(op->getResult(0), go, true))
    return false;
  auto isRed = [&](int64_t d) {
    for (int64_t x : dims)
      if (x == d)
        return true;
    return false;
  };
  std::vector<int64_t> outDim(gi.shape.size(), -1);
  int64_t j = 0;
  for (int64_t d = 0; d < (int64_t)gi.shape.size(); ++d)
    if (!isRed(d))
      outDim[d] = j++;
  // The inputs' placement: the first split one's, else a fresh one when
  // they are too big to hold (or a virtual input is read in it).
  Plc pin;
  bool split = false;
  for (unsigned k = 0; k < nres && !split; ++k) {
    mlir::Value v = op->getOperand(k);
    if (!unplaced.contains(v) && plcs.count(v)) {
      pin = plcOf(v);
      split = true;
    }
  }
  if ((!split && !smallT(gi)) || (split && weak(pin, gi)))
    pin = fresh(gi);
  if (split) {
    Plc f = fresh(gi);
    if (refines(pin, f))
      pin = f;
  }
  bool partial = false;
  for (const Plc::Dg &g : pin.dg)
    partial |= g.dim >= 0 && isRed(g.dim);
  mlir::Operation *body = partial ? identityReduce(op) : nullptr;
  if (partial && !body) {
    if (!gatherableT(gi))
      return fail("stablehlo.reduce over a dimension split across an SPMD "
                  "group needs one commutative op as its body: maximum, "
                  "minimum, and, or with any init, or add, multiply, xor "
                  "with that op's identity as init; this one is not "
                  "supported");
    pin = Plc();
    partial = false;
  }
  Plc pp;
  for (const Plc::Dg &g : pin.dg)
    pp.dg.push_back({g.dim < 0 ? g.dim : (isRed(g.dim) ? -2 : outDim[g.dim]),
                     g.blk, g.cnt});
  std::vector<Bind> binds;
  std::vector<PV> temps;
  for (unsigned k = 0; k < nres; ++k)
    bindOperand(op, k, pin, ind, dying, binds, temps);
  for (unsigned k = 0; k < nres; ++k)
    setPlc(op->getResult(k), pp);
  bool ok = lowerOpLocal(op, ind, dying);
  unbind(binds, temps, dying);
  if (!ok || !partial)
    return ok;
  Plc pt = pp;
  for (Plc::Dg &g : pt.dg)
    if (g.dim == -2)
      g.dim = -1;
  pt.norm();
  mlir::Value r = op->getResult(0);
  PV part = vals[r];
  TT tt = localTT(go, pt);
  PV acc = newBuf(tt);
  ET et0 = go.et;
  if (combineChain(part, pp, acc,
                   [&](const std::string &a, const std::string &x) {
                     std::string e, e2;
                     scalarExpr(body, {a, x}, {et0, et0}, et0, e, e2);
                     return e;
                   },
                   ind)) {
    release(part);
    vals[r] = acc;
    setPlc(r, pt);
    return true;
  }
  PV init = vals.lookup(op->getOperand(1));
  fillCode(code, ind, acc.p, tt.n, atv(init, zerosIdx(init)));
  ET et = go.et;
  rotate(part, pp, go.shape, acc, pt, go.shape,
         std::vector<int64_t>(go.shape.size(), 0),
         [&](const std::string &a, const std::string &x) {
           std::string e, e2;
           scalarExpr(body, {a, x}, {et, et}, et, e, e2);
           return e;
         },
         ind, rotKind(body->getName().getStringRef(), et, go.nk));
  release(part);
  vals[r] = acc;
  setPlc(r, pt);
  return true;
}

/// gather / dynamic_slice in an SPMD group. When the operand is held whole
/// (or virtual), or split only along dimensions the window takes whole,
/// every rank computes its block of the result locally. Otherwise each
/// rank pulls its block of the result out of the operand's blocks as
/// they go round the group: in round s it copies the part of each of its
/// windows that falls in rank s's block (DESIGN.md §3.5).
bool PeGen::spmdWindowPull(mlir::Operation *op, const std::string &ind,
                           llvm::DenseSet<mlir::Value> &dying) {
  bool isGather = op->getName().getStringRef() == "stablehlo.gather";
  mlir::Value X = op->getOperand(0), res = op->getResult(0);
  TT gx, go;
  if (!typeOf(X, gx, true) || !typeOf(res, go, true))
    return false;
  int64_t orank = gx.shape.size(), rrank = go.shape.size();
  // Window description: for every operand dimension, either the result
  // dimension its window runs along (wout >= 0) or a single index.
  std::vector<int64_t> wout(orank, -1), sizes;
  std::vector<int64_t> sim, obd, sibd, bdims, idxDimOfBatch, offDims;
  int64_t ivd = 0;
  bool implicitIvd = false;
  if (isGather) {
    mlir::DictionaryAttr dn = dimNumbers(op, "dimension_numbers");
    std::vector<int64_t> collapsed;
    if (!dn || !dnList(dn, "offset_dims", offDims) ||
        !dnList(dn, "collapsed_slice_dims", collapsed) ||
        !dnList(dn, "start_index_map", sim) ||
        !dnList(dn, "operand_batching_dims", obd) ||
        !dnList(dn, "start_indices_batching_dims", sibd) ||
        !dnInt(dn, "index_vector_dim", ivd) ||
        !readI64s(getAttr(op, "slice_sizes"), sizes) ||
        (int64_t)sizes.size() != orank)
      return lowerOpLocal(op, ind, dying); // reports the error
    TT gi;
    if (!typeOf(op->getOperand(1), gi, true))
      return false;
    int64_t irank = gi.shape.size();
    implicitIvd = ivd == irank;
    for (int64_t d = 0; d < rrank; ++d)
      if (!contains(offDims, d))
        bdims.push_back(d);
    for (int64_t d = 0; d < irank; ++d)
      if (d != ivd)
        idxDimOfBatch.push_back(d);
    std::vector<int64_t> wd;
    for (int64_t d = 0; d < orank; ++d)
      if (!contains(collapsed, d) && !contains(obd, d))
        wd.push_back(d);
    if (wd.size() != offDims.size() || bdims.size() != idxDimOfBatch.size())
      return lowerOpLocal(op, ind, dying);
    for (size_t k = 0; k < wd.size(); ++k)
      wout[wd[k]] = offDims[k];
  } else {
    if (!readI64s(getAttr(op, "slice_sizes"), sizes) ||
        (int64_t)sizes.size() != orank ||
        op->getNumOperands() != 1 + (unsigned)orank)
      return lowerOpLocal(op, ind, dying);
    for (int64_t d = 0; d < orank; ++d)
      wout[d] = d;
  }
  if (unplaced.contains(X))
    adopt(X, smallT(gx) ? Plc() : fresh(gx));
  PV xp = vals.lookup(X);
  Plc px = isVirtual(xp) ? Plc() : plcOf(X);
  // The result's placement: whole when small, else split along its batch
  // dimensions (gather) or any (dynamic_slice).
  Plc po;
  if (!smallT(go))
    po = fresh(go);
  bool batchOnly = true;
  for (const Plc::Dg &g : po.dg)
    if (g.dim >= 0 && contains(offDims, g.dim))
      batchOnly = false;
  std::vector<Bind> binds;
  std::vector<PV> temps;
  if (px.dg.empty() && ((isGather && batchOnly) || po.dg.empty())) {
    if (isGather) {
      Plc fi;
      for (const Plc::Dg &g : po.dg) {
        int k = -1;
        for (size_t q = 0; q < bdims.size(); ++q)
          if (bdims[q] == g.dim)
            k = q;
        fi.dg.push_back({k < 0 ? -1 : idxDimOfBatch[k], g.blk, g.cnt});
      }
      bindOperand(op, 1, fi, ind, dying, binds, temps);
    } else {
      for (unsigned k = 1; k < op->getNumOperands(); ++k)
        bindOperand(op, k, Plc(), ind, dying, binds, temps);
    }
    setPlc(res, po);
    bool ok = lowerOpLocal(op, ind, dying);
    unbind(binds, temps, dying);
    return ok;
  }
  // Split only along dimensions whose window is whole: local.
  bool local = !px.dg.empty();
  for (const Plc::Dg &g : px.dg)
    if (g.dim >= 0 && (wout[g.dim] < 0 || sizes[g.dim] != gx.shape[g.dim] ||
                       contains(sim, g.dim)))
      local = false;
  if (local) {
    Plc pl = px;
    for (Plc::Dg &g : pl.dg)
      if (g.dim >= 0)
        g.dim = wout[g.dim];
    for (unsigned k = 1; k < op->getNumOperands(); ++k)
      bindOperand(op, k, Plc(), ind, dying, binds, temps);
    setPlc(res, pl);
    bool ok = lowerOpLocal(op, ind, dying);
    unbind(binds, temps, dying);
    return ok;
  }
  // Pull through the group. The indices are read in the result's frame:
  // each rank's batch positions.
  Plc fi;
  for (const Plc::Dg &g : po.dg) {
    int k = -1;
    for (size_t q = 0; q < bdims.size(); ++q)
      if (bdims[q] == g.dim)
        k = q;
    fi.dg.push_back({k < 0 ? -1 : idxDimOfBatch[k], g.blk, g.cnt});
  }
  for (unsigned k = 1; k < op->getNumOperands(); ++k)
    bindOperand(op, k, isGather ? fi : Plc(), ind, dying, binds, temps);
  const char *ix = ixT();
  setPlc(res, po);
  TT tl;
  typeOf(res, tl);
  PV out = newBuf(tl);
  auto ost = stridesOf(tl.shape);
  // dynamic_slice: the window's start, clamped (global indices).
  std::vector<std::string> dstart(orank, "0");
  if (!isGather)
    for (int64_t d = 0; d < orank; ++d) {
      PV s = vals.lookup(op->getOperand(1 + d));
      if (!isIndex(s.t) || s.t.n != 1)
        return fail("stablehlo.dynamic_slice: start indices must be integer "
                    "scalars");
      if (gx.shape[d] == sizes[d])
        continue;
      dstart[d] = fresh("xs");
      code += ind + "var " + dstart[d] + ": " + ix + " = @as(" + ix + ", " +
              clampIdx(s.t, atv(s, zerosIdx(s)), gx.shape[d] - sizes[d]) +
              ");\n";
    }
  bool rounds = !px.dg.empty();
  if (!isGather && rounds) {
    // A dynamic slice is a box move by the (clamped) start: the region's
    // sh_rot helper, its shifts written at run time.
    PV s0 = contiguous(xp, ind, temps);
    std::vector<std::string> rts(orank);
    for (int64_t d = 0; d < orank; ++d)
      if (dstart[d] != "0")
        rts[d] = "-" + dstart[d];
    if (rotateCall(s0, px, gx.shape, out, po, go.shape,
                   std::vector<int64_t>(orank, 0), 0, ind, rts)) {
      unbind(binds, temps, dying);
      vals[res] = out;
      return true;
    }
  }
  std::string in2 = ind;
  PV src, stg;
  std::vector<std::string> sl(orank, "0"), sn(orank);
  for (int64_t d = 0; d < orank; ++d)
    sn[d] = std::to_string(gx.shape[d]);
  if (rounds) {
    src = contiguous(xp, ind, temps);
    stg = staging(src.t);
    std::string xs = fresh("xr");
    code += ind + "for (@range(i16, " + std::to_string(px.ranks()) +
            " + sh_z)) |" + xs + "| {\n";
    in2 += "  ";
    std::string cond;
    for (size_t k = 0; k < px.dg.size(); ++k)
      if (px.dg[k].dim == -1)
        cond += std::string(cond.empty() ? "" : " and ") + "(" + xs + " / " +
                std::to_string(px.place(k)) + ") % " +
                std::to_string(px.dg[k].cnt) + " == 0";
    for (size_t k = 0; k < px.dg.size(); ++k) {
      const Plc::Dg &g = px.dg[k];
      if (g.dim < 0)
        continue;
      int64_t d = g.dim;
      sl[d] = fresh("xs");
      code += in2 + "const " + sl[d] + ": " + ix + " = @as(" + ix + ", (" +
              xs + " / " + std::to_string(px.place(k)) + ") % " +
              std::to_string(g.cnt) + ") * " + std::to_string(g.blk) + ";\n";
      sn[d] = fresh("xs");
      code += in2 + "var " + sn[d] + ": " + ix + " = " +
              std::to_string(gx.shape[d]) + " - " + sl[d] + ";\n";
      code += in2 + "if (" + sn[d] + " > " + std::to_string(g.blk) + ") { " +
              sn[d] + " = " + std::to_string(g.blk) + "; }\n";
      if (!isGather) {
        // No rank needs a block outside the window: skip its round.
        std::string a = dstart[d], b = "(" + dstart[d] + " + " +
                                       std::to_string(sizes[d]) + ")";
        cond += std::string(cond.empty() ? "" : " and ") + sl[d] + " < " + b +
                " and " + a + " < " + sl[d] + " + " + sn[d];
      }
    }
    if (!cond.empty()) {
      code += in2 + "if (" + cond + ") {\n";
      in2 += "  ";
    }
    code += in2 + "grp_bcast(@ptrcast([*]u32, " + ptrOf(src) + "), " + xs +
            ", @ptrcast([*]u32, " + ptrOf(stg) + "), " +
            std::to_string(src.t.n * elemWords(src.t.et)) + ");\n";
  }
  auto sst = rounds ? stridesOf(stg.t.shape) : std::vector<int64_t>();
  // This rank's range of result dimension j: [ol, ol + on).
  auto outRange = [&](int64_t j, std::string &ol, std::string &on) {
    int k = po.find(j);
    if (k < 0) {
      ol = "0";
      on = std::to_string(go.shape[j]);
      return;
    }
    ol = offSym(po, k);
    std::string e = extSym(po, k, go.shape[j]);
    on = e.empty() ? std::to_string(po.dg[k].blk) : e;
  };
  // Batch positions (gather): this rank's block of the batch dimensions.
  std::vector<int64_t> bshape;
  std::vector<std::string> bsx;
  for (int64_t d : bdims) {
    bshape.push_back(tl.shape[d]);
    bsx.push_back(d < (int64_t)tl.sx.size() ? tl.sx[d] : "");
  }
  PV idx;
  if (isGather)
    idx = vals.lookup(op->getOperand(1));
  bool ok = true;
  nest(bshape, in2,
       [&](const std::vector<std::string> &bv, const std::string &in3) {
         // Global batch coordinates.
         std::vector<std::string> gb(bdims.size());
         for (size_t k = 0; k < bdims.size(); ++k) {
           std::string ol, on;
           outRange(bdims[k], ol, on);
           gb[k] = ol == "0" ? bv[k]
                   : bv[k] == "0" ? ol
                                  : "(" + bv[k] + " + " + ol + ")";
         }
         std::vector<std::string> st = dstart;
         if (isGather) {
           std::vector<std::string> iterms(idx.t.shape.size(), "0");
           for (size_t k = 0; k < bdims.size(); ++k)
             iterms[idxDimOfBatch[k]] = bv[k];
           for (size_t k = 0; k < sim.size(); ++k) {
             if (!implicitIvd)
               iterms[ivd] = std::to_string(k);
             std::string s = fresh("xs");
             code += in3 + "var " + s + ": " + ix + " = @as(" + ix + ", " +
                     clampIdx(idx.t, atv(idx, iterms),
                              gx.shape[sim[k]] - sizes[sim[k]]) +
                     ");\n";
             st[sim[k]] = s;
           }
           for (size_t k = 0; k < obd.size(); ++k)
             for (size_t q = 0; q < bdims.size(); ++q)
               if (idxDimOfBatch[q] == sibd[k])
                 st[obd[k]] = gb[q];
         }
         // Per operand dimension: the part of the window inside the block.
         std::vector<std::string> lo(orank), cnt(orank), wlo(orank);
         std::string conds;
         for (int64_t d = 0; d < orank; ++d) {
           std::string a = st[d], n = "1";
           std::string ol = "0";
           if (wout[d] >= 0) {
             std::string on;
             outRange(wout[d], ol, on);
             if (ol != "0")
               a = "(" + st[d] + " + " + ol + ")";
             n = on;
           }
           wlo[d] = ol;
           bool whole = sl[d] == "0" && sn[d] == std::to_string(gx.shape[d]);
           if (whole && a == "0" && n == sn[d]) {
             lo[d] = "0";
             cnt[d] = "";
             continue;
           }
           lo[d] = fresh("xs");
           std::string hi = fresh("xs");
           code += in3 + "var " + lo[d] + ": " + ix + " = " + a + ";\n";
           if (!whole)
             code += in3 + "if (" + sl[d] + " > " + lo[d] + ") { " + lo[d] +
                     " = " + sl[d] + "; }\n";
           code += in3 + "var " + hi + ": " + ix + " = " + a + " + " + n +
                   ";\n";
           if (!whole)
             code += in3 + "if (" + sl[d] + " + " + sn[d] + " < " + hi +
                     ") { " + hi + " = " + sl[d] + " + " + sn[d] + "; }\n";
           cnt[d] = fresh("xs");
           code += in3 + "const " + cnt[d] + ": " + ix + " = " + hi + " - " +
                   lo[d] + ";\n";
           conds += (conds.empty() ? "" : " and ") + cnt[d] + " > 0";
         }
         std::string in4 = in3;
         if (!conds.empty()) {
           code += in3 + "if (" + conds + ") {\n";
           in4 += "  ";
         }
         // Loop over the window dimensions (by result dimension order).
         std::vector<int64_t> wd;
         std::vector<int64_t> wsh;
         std::vector<std::string> wsx;
         for (int64_t j = 0; j < rrank; ++j)
           for (int64_t d = 0; d < orank; ++d)
             if (wout[d] == j) {
               wd.push_back(d);
               wsh.push_back(cnt[d].empty() ? gx.shape[d] : 0);
               wsx.push_back(cnt[d]);
             }
         nest(wsh, in4,
              [&](const std::vector<std::string> &wv,
                  const std::string &in5) {
                std::vector<std::string> rv(rrank, "0");
                for (size_t k = 0; k < bdims.size(); ++k)
                  rv[bdims[k]] = bv[k];
                std::vector<std::string> xv(orank);
                for (int64_t d = 0; d < orank; ++d)
                  xv[d] = lo[d] == "0" ? "0" : "(" + lo[d] + ")";
                for (size_t k = 0; k < wd.size(); ++k) {
                  int64_t d = wd[k], j = wout[d];
                  // result index: lo - st - ol + w; operand: lo + w.
                  std::string base =
                      lo[d] == "0" ? "0"
                                   : "(" + lo[d] + " - " + st[d] +
                                         (wlo[d] == "0" ? "" : " - " + wlo[d]) +
                                         ")";
                  rv[j] = base == "0" ? wv[k]
                          : wv[k] == "0" ? base
                                         : "(" + base + " + " + wv[k] + ")";
                  xv[d] = xv[d] == "0" ? wv[k]
                          : wv[k] == "0" ? xv[d]
                                         : "(" + xv[d] + " + " + wv[k] + ")";
                }
                std::string val;
                if (rounds) {
                  std::vector<std::string> sv(orank);
                  for (int64_t d = 0; d < orank; ++d)
                    sv[d] = sl[d] == "0" ? xv[d]
                                         : "(" + xv[d] + " - " + sl[d] + ")";
                  val = stg.p + "[" + linear(sv, sst) + "]";
                } else {
                  val = atv(xp, xv);
                }
                code += in5 + sto(out.p, linear(rv, ost)) + " = " + val +
                        ";\n";
              },
              &wsx);
         if (!conds.empty())
           code += in3 + "}\n";
       },
       &bsx);
  if (rounds) {
    while (in2.size() > ind.size()) {
      in2.resize(in2.size() - 2);
      code += in2 + "}\n";
    }
  }
  unbind(binds, temps, dying);
  vals[res] = out;
  return ok;
}

/// dynamic_update_slice in an SPMD group: local when the operand is split
/// only along dimensions the update covers whole; otherwise every rank
/// writes the part of the update that lands in its block of the operand
/// (the update going round the group when it is split itself).
bool PeGen::spmdUpdateSlice(mlir::Operation *op, const std::string &ind,
                            llvm::DenseSet<mlir::Value> &dying) {
  mlir::Value X = op->getOperand(0), U = op->getOperand(1),
              res = op->getResult(0);
  TT gx, gu;
  if (!typeOf(X, gx, true) || !typeOf(U, gu, true))
    return false;
  int64_t rank = gx.shape.size();
  if (op->getNumOperands() != 2 + (unsigned)rank ||
      (int64_t)gu.shape.size() != rank)
    return lowerOpLocal(op, ind, dying);
  if (unplaced.contains(X))
    adopt(X, smallT(gx) ? Plc() : fresh(gx));
  Plc px = isVirtual(vals.lookup(X)) ? Plc() : plcOf(X);
  if (px.dg.empty() && !smallT(gx))
    px = fresh(gx); // a big virtual / splat operand gets split
  std::vector<Bind> binds;
  std::vector<PV> temps;
  bool local = true;
  for (const Plc::Dg &g : px.dg)
    if (g.dim >= 0 && gu.shape[g.dim] != gx.shape[g.dim])
      local = false;
  if (local) {
    bindOperand(op, 0, px, ind, dying, binds, temps);
    bindOperand(op, 1, px, ind, dying, binds, temps);
    for (unsigned k = 2; k < op->getNumOperands(); ++k)
      bindOperand(op, k, Plc(), ind, dying, binds, temps);
    setPlc(res, px);
    bool ok = lowerOpLocal(op, ind, dying);
    unbind(binds, temps, dying);
    return ok;
  }
  // Owner writes.
  bindOperand(op, 0, px, ind, dying, binds, temps);
  for (unsigned k = 2; k < op->getNumOperands(); ++k)
    bindOperand(op, k, Plc(), ind, dying, binds, temps);
  setPlc(res, px);
  TT tl;
  typeOf(res, tl);
  PV r = resultFrom(vals.lookup(X), X, op, tl, ind, dying);
  const char *ix = ixT();
  std::vector<int64_t> shift(rank, 0);
  // The start (clamped) is a runtime shift: write it as a rotation from the
  // update's placement with a per-dimension runtime offset. rotate() takes
  // static shifts, so the update is first moved with offset 0 into the
  // frame (start-relative) here.
  std::vector<std::string> st(rank, "0");
  for (int64_t d = 0; d < rank; ++d) {
    PV s = vals.lookup(op->getOperand(2 + d));
    if (!isIndex(s.t) || s.t.n != 1)
      return fail("stablehlo.dynamic_update_slice: start indices must be "
                  "integer scalars");
    if (gx.shape[d] == gu.shape[d])
      continue;
    st[d] = fresh("xs");
    code += ind + "var " + st[d] + ": " + ix + " = @as(" + ix + ", " +
            clampIdx(s.t, atv(s, zerosIdx(s)), gx.shape[d] - gu.shape[d]) +
            ");\n";
  }
  if (unplaced.contains(U))
    adopt(U, smallT(gu) ? Plc() : fresh(gu));
  PV up = vals.lookup(U);
  Plc pu = isVirtual(up) ? Plc() : plcOf(U);
  bool rounds = !pu.dg.empty();
  std::string in2 = ind;
  PV src, stg;
  std::vector<std::string> ul(rank, "0"), un(rank);
  for (int64_t d = 0; d < rank; ++d)
    un[d] = std::to_string(gu.shape[d]);
  if (rounds) {
    src = contiguous(up, ind, temps);
    stg = staging(src.t);
    // Dimensions the start moves the update along cannot segment.
    std::vector<bool> moving(rank, false);
    for (int64_t d = 0; d < rank; ++d)
      moving[d] = st[d] != "0";
    Plc pxn = px;
    pxn.norm();
    int64_t seg = segPrefix(pu, pxn, moving);
    std::string xs, segArgs;
    openRounds(seg, pu.ranks(), ind, xs, segArgs);
    in2 += "  ";
    std::string cond;
    for (size_t k = 0; k < pu.dg.size(); ++k)
      if (pu.dg[k].dim == -1 && (seg == 0 || pu.place(k) < seg))
        cond += std::string(cond.empty() ? "" : " and ") + "(" + xs + " / " +
                std::to_string(pu.place(k)) + ") % " +
                std::to_string(pu.dg[k].cnt) + " == 0";
    if (!cond.empty()) {
      code += in2 + "if (" + cond + ") {\n";
      in2 += "  ";
    }
    code += in2 + "grp_bcast" + std::string(seg > 0 ? "_seg" : "") +
            "(@ptrcast([*]u32, " + ptrOf(src) + "), " + xs +
            ", @ptrcast([*]u32, " + ptrOf(stg) + "), " +
            std::to_string(src.t.n * elemWords(src.t.et)) + segArgs + ");\n";
    for (size_t k = 0; k < pu.dg.size(); ++k) {
      const Plc::Dg &g = pu.dg[k];
      if (g.dim < 0)
        continue;
      int64_t d = g.dim;
      ul[d] = fresh("xs");
      code += in2 + "const " + ul[d] + ": " + ix + " = @as(" + ix + ", (" +
              xs + " / " + std::to_string(pu.place(k)) + ") % " +
              std::to_string(g.cnt) + ") * " + std::to_string(g.blk) + ";\n";
      un[d] = fresh("xs");
      code += in2 + "var " + un[d] + ": " + ix + " = " +
              std::to_string(gu.shape[d]) + " - " + ul[d] + ";\n";
      code += in2 + "if (" + un[d] + " > " + std::to_string(g.blk) + ") { " +
              un[d] + " = " + std::to_string(g.blk) + "; }\n";
    }
  }
  // Per dimension: operand range [st + ul, st + ul + un) ∩ this rank's
  // block [xl, xl + xn).
  std::vector<std::string> lo(rank), cnt(rank), xl(rank);
  std::string conds;
  for (int64_t d = 0; d < rank; ++d) {
    int k = px.find(d);
    std::string xn = std::to_string(gx.shape[d]);
    xl[d] = "0";
    if (k >= 0) {
      xl[d] = offSym(px, k);
      std::string e = extSym(px, k, gx.shape[d]);
      xn = e.empty() ? std::to_string(px.dg[k].blk) : e;
    }
    std::string a = st[d] == "0" ? ul[d]
                    : ul[d] == "0" ? st[d]
                                   : "(" + st[d] + " + " + ul[d] + ")";
    if (k < 0 && a == "0" && un[d] == xn) {
      lo[d] = "0";
      cnt[d] = "";
      continue;
    }
    lo[d] = fresh("xs");
    std::string hi = fresh("xs");
    code += in2 + "var " + lo[d] + ": " + ix + " = " + a + ";\n";
    code += in2 + "if (" + xl[d] + " > " + lo[d] + ") { " + lo[d] + " = " +
            xl[d] + "; }\n";
    code += in2 + "var " + hi + ": " + ix + " = " + a + " + " + un[d] + ";\n";
    code += in2 + "if (" + xl[d] + " + " + xn + " < " + hi + ") { " + hi +
            " = " + xl[d] + " + " + xn + "; }\n";
    cnt[d] = fresh("xs");
    code += in2 + "const " + cnt[d] + ": " + ix + " = " + hi + " - " + lo[d] +
            ";\n";
    conds += (conds.empty() ? "" : " and ") + cnt[d] + " > 0";
  }
  std::string in3 = in2;
  if (!conds.empty()) {
    code += in2 + "if (" + conds + ") {\n";
    in3 += "  ";
  }
  std::vector<int64_t> shp(rank);
  for (int64_t d = 0; d < rank; ++d)
    shp[d] = cnt[d].empty() ? gx.shape[d] : 0;
  auto rst = stridesOf(tl.shape);
  auto sst = rounds ? stridesOf(stg.t.shape) : std::vector<int64_t>();
  nest(shp, in3,
       [&](const std::vector<std::string> &iv, const std::string &in4) {
         std::vector<std::string> xi(rank), ui(rank);
         for (int64_t d = 0; d < rank; ++d) {
           auto plus = [](const std::string &a, const std::string &b) {
             return a == "0" ? b : b == "0" ? a : "(" + a + " + " + b + ")";
           };
           std::string base = lo[d] == "0" ? "0" : "(" + lo[d] + ")";
           std::string xbase =
               xl[d] == "0" ? base : "(" + base + " - " + xl[d] + ")";
           xi[d] = plus(xbase, iv[d]);
           std::string ubase = base;
           if (st[d] != "0")
             ubase = "(" + ubase + " - " + st[d] + ")";
           if (ul[d] != "0")
             ubase = "(" + ubase + " - " + ul[d] + ")";
           ui[d] = plus(ubase, iv[d]);
         }
         std::string val =
             rounds ? stg.p + "[" + linear(ui, sst) + "]" : atv(up, ui);
         code += in4 + sto(r.p, linear(xi, rst)) + " = " + val + ";\n";
       },
       &cnt);
  if (!conds.empty())
    code += in2 + "}\n";
  if (rounds) {
    while (in2.size() > ind.size()) {
      in2.resize(in2.size() - 2);
      code += in2 + "}\n";
    }
  }
  unbind(binds, temps, dying);
  vals[res] = r;
  return true;
}

/// pad / concatenate / reverse in an SPMD group: local when no split
/// dimension moves (pad only at the high end, concatenation and reversal
/// along whole dimensions); otherwise the operands' blocks go round the
/// group into the result's placement.
bool PeGen::spmdBoxMove(mlir::Operation *op, const std::string &ind,
                        llvm::DenseSet<mlir::Value> &dying) {
  llvm::StringRef nm = op->getName().getStringRef();
  mlir::Value res = op->getResult(0);
  TT go;
  if (!typeOf(res, go, true))
    return false;
  int64_t rank = go.shape.size();
  std::vector<Bind> binds;
  std::vector<PV> temps;
  auto splitOf = [&](mlir::Value v) -> std::optional<Plc> {
    if (unplaced.contains(v) || !plcs.count(v))
      return std::nullopt;
    return plcOf(v);
  };
  auto finishLocal = [&](const Plc &p) {
    setPlc(res, p);
    bool ok = lowerOpLocal(op, ind, dying);
    unbind(binds, temps, dying);
    return ok;
  };
  if (nm == "stablehlo.reverse") {
    std::vector<int64_t> dims;
    if (!readI64s(getAttr(op, "dimensions"), dims))
      return fail("stablehlo.reverse: bad dimensions");
    ensurePlaced(op->getOperand(0));
    Plc p = isVirtual(vals.lookup(op->getOperand(0)))
                ? Plc()
                : plcOf(op->getOperand(0));
    for (Plc::Dg &g : p.dg)
      if (g.dim >= 0 && contains(dims, g.dim))
        g.dim = -1;
    p.norm();
    if (p.dg.empty() && !smallT(go)) {
      // Reversed along every split dimension: the operand is gathered
      // whole (a typed error when it is too big), reversed, and the
      // result cut back to its blocks.
      std::vector<bool> bd(go.shape.size(), true);
      for (int64_t d : dims)
        if (d >= 0 && d < (int64_t)bd.size())
          bd[d] = false;
      return spmdLocalOrReplicate(op, ind, dying, {bd});
    }
    bindOperand(op, 0, p, ind, dying, binds, temps);
    return finishLocal(p);
  }
  if (nm == "stablehlo.pad") {
    mlir::Value in = op->getOperand(0);
    TT gi;
    if (!typeOf(in, gi, true))
      return false;
    std::vector<int64_t> lo, hi, interior;
    if (!readI64s(getAttr(op, "edge_padding_low"), lo) ||
        !readI64s(getAttr(op, "edge_padding_high"), hi) ||
        (int64_t)lo.size() != rank)
      return fail("stablehlo.pad: bad padding attributes");
    if (!readI64s(getAttr(op, "interior_padding"), interior))
      interior.assign(rank, 0);
    std::optional<Plc> pi = splitOf(in);
    bool interiorAny = false;
    for (int64_t x : interior)
      interiorAny |= x != 0;
    // The placement a local pad needs: low padding and interior padding
    // only along dimensions that are not split, and room in the blocks.
    auto localOk = [&](const Plc &p) {
      for (const Plc::Dg &g : p.dg)
        if (g.dim >= 0 && (lo[g.dim] != 0 || interior[g.dim] != 0 ||
                           g.cnt * g.blk < go.shape[g.dim]))
          return false;
      return true;
    };
    bindOperand(op, 1, Plc(), ind, dying, binds, temps);
    if (pi && localOk(*pi) && !weak(*pi, go))
      return finishLocal(*pi);
    if (!pi && smallT(go) && (smallT(gi) || isVirtual(vals.lookup(in)))) {
      bindOperand(op, 0, Plc(), ind, dying, binds, temps);
      return finishLocal(Plc());
    }
    if (!pi && unplaced.contains(in)) {
      // The input is split the way the result will be.
      Plc po = fresh(go);
      Plc pin;
      for (const Plc::Dg &g : po.dg)
        pin.dg.push_back({g.dim, g.blk, g.cnt});
      if (localOk(pin)) {
        bindOperand(op, 0, pin, ind, dying, binds, temps);
        return finishLocal(pin);
      }
    }
    if (interiorAny) {
      if (!smallT(gi) || !smallT(go))
        return fail("stablehlo.pad with interior padding of a tensor split "
                    "across an SPMD group is not supported");
      bindOperand(op, 0, Plc(), ind, dying, binds, temps);
      return finishLocal(Plc());
    }
    ensurePlaced(in);
    Plc po = smallT(go) ? Plc() : fresh(go);
    setPlc(res, po);
    TT tl;
    typeOf(res, tl);
    PV r = newBuf(tl);
    PV pv = vals.lookup(op->getOperand(1));
    fillCode(code, ind, r.p, tl.n, atv(pv, zerosIdx(pv)));
    PV ip = vals.lookup(in);
    Plc pin = isVirtual(ip) ? Plc() : plcOf(in);
    PV src = pin.dg.empty() ? ip : contiguous(ip, ind, temps);
    rotate(src, pin, gi.shape, r, po, go.shape, lo, nullptr, ind);
    unbind(binds, temps, dying);
    vals[res] = r;
    return true;
  }
  // concatenate
  auto da = mlir::dyn_cast_or_null<mlir::IntegerAttr>(getAttr(op, "dimension"));
  if (!da)
    return fail("stablehlo.concatenate: missing dimension");
  int64_t dim = da.getInt();
  std::optional<Plc> common;
  bool same = true;
  for (mlir::Value o : op->getOperands()) {
    std::optional<Plc> p = splitOf(o);
    if (!p)
      continue;
    if (!common)
      common = p;
    else if (!samePlc(*common, *p))
      same = false;
  }
  if (common && same && common->find(dim) < 0 && !weak(*common, go)) {
    for (unsigned k = 0; k < op->getNumOperands(); ++k)
      bindOperand(op, k, *common, ind, dying, binds, temps);
    return finishLocal(*common);
  }
  if (smallT(go)) {
    for (unsigned k = 0; k < op->getNumOperands(); ++k)
      bindOperand(op, k, Plc(), ind, dying, binds, temps);
    return finishLocal(Plc());
  }
  Plc po = fresh(go);
  setPlc(res, po);
  TT tl;
  typeOf(res, tl);
  PV r = newBuf(tl);
  int64_t off = 0;
  for (mlir::Value o : op->getOperands()) {
    TT gi;
    typeOf(o, gi, true);
    ensurePlaced(o);
    PV ip = vals.lookup(o);
    Plc pin = isVirtual(ip) ? Plc() : plcOf(o);
    PV src = pin.dg.empty() ? ip : contiguous(ip, ind, temps);
    std::vector<int64_t> shift(rank, 0);
    shift[dim] = off;
    rotate(src, pin, gi.shape, r, po, go.shape, shift, nullptr, ind);
    off += gi.shape[dim];
  }
  unbind(binds, temps, dying);
  vals[res] = r;
  return true;
}

/// scatter in an SPMD group: every rank applies the updates that land in
/// its block of the operand (each operand element is owned by one rank, so
/// the update computation runs once per element, in update order). The
/// indices are held whole; split updates go round the group.
bool PeGen::spmdScatter(mlir::Operation *op, const std::string &ind,
                        llvm::DenseSet<mlir::Value> &dying) {
  unsigned nres = op->getNumResults();
  mlir::Value X = op->getOperand(0), res = op->getResult(0);
  TT gx;
  if (!typeOf(X, gx, true))
    return false;
  if (unplaced.contains(X))
    adopt(X, smallT(gx) ? Plc() : fresh(gx));
  Plc px = isVirtual(vals.lookup(X)) ? Plc() : plcOf(X);
  if (px.dg.empty() && !smallT(gx))
    px = fresh(gx);
  std::vector<Bind> binds;
  std::vector<PV> temps;
  if (px.dg.empty() || nres != 1) {
    // Held whole: every operand whole too.
    for (unsigned k = 0; k < op->getNumOperands(); ++k) {
      TT g;
      typeOf(op->getOperand(k), g, true);
      if (!smallT(g) && !isVirtual(vals.lookup(op->getOperand(k))))
        return fail("stablehlo.scatter: operand " +
                    typeStr(op->getOperand(k).getType()) +
                    " is too big to hold whole on every rank of an SPMD "
                    "group (a multi-operand scatter into a split tensor is "
                    "not supported)");
      bindOperand(op, k, Plc(), ind, dying, binds, temps);
    }
    for (mlir::Value r : op->getResults())
      setPlc(r, Plc());
    bool ok = lowerOpLocal(op, ind, dying);
    unbind(binds, temps, dying);
    return ok;
  }
  mlir::DictionaryAttr dn = dimNumbers(op, "scatter_dimension_numbers");
  std::vector<int64_t> uwd, iwd, ibd, sibd, sdod;
  int64_t ivd;
  if (!dn || !dnList(dn, "update_window_dims", uwd) ||
      !dnList(dn, "inserted_window_dims", iwd) ||
      !dnList(dn, "input_batching_dims", ibd) ||
      !dnList(dn, "scatter_indices_batching_dims", sibd) ||
      !dnList(dn, "scatter_dims_to_operand_dims", sdod) ||
      !dnInt(dn, "index_vector_dim", ivd))
    return lowerOpLocal(op, ind, dying);
  mlir::Value I = op->getOperand(1), U = op->getOperand(2);
  TT gi, gu;
  if (!typeOf(I, gi, true) || !typeOf(U, gu, true))
    return false;
  int64_t orank = gx.shape.size(), urank = gu.shape.size(),
          irank = gi.shape.size();
  bool implicitIvd = ivd == irank;
  std::vector<int64_t> sdims, idxDimOfScatter, wdims;
  for (int64_t d = 0; d < urank; ++d)
    if (!contains(uwd, d))
      sdims.push_back(d);
  for (int64_t d = 0; d < irank; ++d)
    if (d != ivd)
      idxDimOfScatter.push_back(d);
  for (int64_t d = 0; d < orank; ++d)
    if (!contains(iwd, d) && !contains(ibd, d))
      wdims.push_back(d);
  if (sdims.size() != idxDimOfScatter.size() || wdims.size() != uwd.size())
    return lowerOpLocal(op, ind, dying);
  std::vector<int64_t> winSize(orank, 1), uOfX(orank, -1);
  for (size_t k = 0; k < uwd.size(); ++k) {
    winSize[wdims[k]] = gu.shape[uwd[k]];
    uOfX[wdims[k]] = uwd[k];
  }
  bindOperand(op, 0, px, ind, dying, binds, temps);
  bindOperand(op, 1, Plc(), ind, dying, binds, temps);
  setPlc(res, px);
  TT tl;
  typeOf(res, tl);
  PV r = resultFrom(vals.lookup(X), X, op, tl, ind, dying);
  if (unplaced.contains(U))
    adopt(U, smallT(gu) ? Plc() : fresh(gu));
  PV up = vals.lookup(U);
  Plc pu = isVirtual(up) ? Plc() : plcOf(U);
  PV idx = vals.lookup(I);
  const char *ix = ixT();
  bool rounds = !pu.dg.empty();
  std::string in2 = ind;
  PV src, stg;
  std::vector<std::string> ul(urank, "0"), un(urank);
  for (int64_t d = 0; d < urank; ++d)
    un[d] = std::to_string(gu.shape[d]);
  if (rounds) {
    src = contiguous(up, ind, temps);
    stg = staging(src.t);
    std::string xs = fresh("xr");
    code += ind + "for (@range(i16, " + std::to_string(pu.ranks()) +
            " + sh_z)) |" + xs + "| {\n";
    in2 += "  ";
    std::string cond;
    for (size_t k = 0; k < pu.dg.size(); ++k)
      if (pu.dg[k].dim == -1)
        cond += std::string(cond.empty() ? "" : " and ") + "(" + xs + " / " +
                std::to_string(pu.place(k)) + ") % " +
                std::to_string(pu.dg[k].cnt) + " == 0";
    if (!cond.empty()) {
      code += in2 + "if (" + cond + ") {\n";
      in2 += "  ";
    }
    code += in2 + "grp_bcast(@ptrcast([*]u32, " + ptrOf(src) + "), " + xs +
            ", @ptrcast([*]u32, " + ptrOf(stg) + "), " +
            std::to_string(src.t.n * elemWords(src.t.et)) + ");\n";
    for (size_t k = 0; k < pu.dg.size(); ++k) {
      const Plc::Dg &g = pu.dg[k];
      if (g.dim < 0)
        continue;
      int64_t d = g.dim;
      ul[d] = fresh("xs");
      code += in2 + "const " + ul[d] + ": " + ix + " = @as(" + ix + ", (" +
              xs + " / " + std::to_string(pu.place(k)) + ") % " +
              std::to_string(g.cnt) + ") * " + std::to_string(g.blk) + ";\n";
      un[d] = fresh("xs");
      code += in2 + "var " + un[d] + ": " + ix + " = " +
              std::to_string(gu.shape[d]) + " - " + ul[d] + ";\n";
      code += in2 + "if (" + un[d] + " > " + std::to_string(g.blk) + ") { " +
              un[d] + " = " + std::to_string(g.blk) + "; }\n";
    }
  }
  auto ost = stridesOf(tl.shape);
  auto sst = rounds ? stridesOf(stg.t.shape) : std::vector<int64_t>();
  // The update's scatter positions (in this round's block).
  std::vector<int64_t> sshape;
  std::vector<std::string> ssx;
  for (int64_t d : sdims) {
    bool dyn = un[d] != std::to_string(gu.shape[d]);
    sshape.push_back(dyn ? 0 : gu.shape[d]);
    ssx.push_back(dyn ? un[d] : "");
  }
  bool ok = true;
  auto plus = [](const std::string &a, const std::string &b) {
    return a == "0" ? b : b == "0" ? a : "(" + a + " + " + b + ")";
  };
  nest(sshape, in2,
       [&](const std::vector<std::string> &sv, const std::string &in3) {
         // Global scatter coordinates.
         std::vector<std::string> gs(sdims.size());
         for (size_t k = 0; k < sdims.size(); ++k)
           gs[k] = plus(sv[k], ul[sdims[k]]);
         std::vector<std::string> iterms(irank, "0");
         for (size_t k = 0; k < sdims.size(); ++k)
           iterms[idxDimOfScatter[k]] = gs[k];
         std::vector<std::string> st(orank, "0");
         std::string valid;
         for (size_t k = 0; k < sdod.size(); ++k) {
           if (!implicitIvd)
             iterms[ivd] = std::to_string(k);
           std::string s = fresh("xs");
           code += in3 + "var " + s + ": " + cslTy(idx.t.et) + " = " +
                   atv(idx, iterms) + ";\n";
           st[sdod[k]] = "@as(" + std::string(ix) + ", " + s + ")";
           valid += std::string(valid.empty() ? "" : " and ") + s +
                    " >= 0 and " + s + " <= " +
                    intLit(idx.t.et, gx.shape[sdod[k]] - winSize[sdod[k]]);
         }
         for (size_t k = 0; k < ibd.size(); ++k)
           for (size_t q = 0; q < sdims.size(); ++q)
             if (idxDimOfScatter[q] == sibd[k])
               st[ibd[k]] = gs[q];
         std::string in4 = in3;
         if (!valid.empty()) {
           code += in3 + "if (" + valid + ") {\n";
           in4 += "  ";
         }
         std::vector<std::string> lo(orank), cnt(orank), xl(orank, "0");
         std::string conds;
         for (int64_t d = 0; d < orank; ++d) {
           int k = px.find(d);
           std::string xn = std::to_string(gx.shape[d]);
           if (k >= 0) {
             xl[d] = offSym(px, k);
             std::string e = extSym(px, k, gx.shape[d]);
             xn = e.empty() ? std::to_string(px.dg[k].blk) : e;
           }
           std::string a = st[d], n = "1";
           if (uOfX[d] >= 0) {
             a = plus(st[d], ul[uOfX[d]]);
             n = un[uOfX[d]];
           }
           lo[d] = fresh("xs");
           std::string hi = fresh("xs");
           code += in4 + "var " + lo[d] + ": " + ix + " = " + a + ";\n";
           code += in4 + "if (" + xl[d] + " > " + lo[d] + ") { " + lo[d] +
                   " = " + xl[d] + "; }\n";
           code += in4 + "var " + hi + ": " + ix + " = " + a + " + " + n +
                   ";\n";
           code += in4 + "if (" + xl[d] + " + " + xn + " < " + hi + ") { " +
                   hi + " = " + xl[d] + " + " + xn + "; }\n";
           cnt[d] = fresh("xs");
           code += in4 + "const " + cnt[d] + ": " + ix + " = " + hi + " - " +
                   lo[d] + ";\n";
           conds += (conds.empty() ? "" : " and ") + cnt[d] + " > 0";
         }
         std::string in5 = in4 + "  ";
         code += in4 + "if (" + conds + ") {\n";
         std::vector<int64_t> wsh;
         std::vector<std::string> wsx;
         for (int64_t d : wdims) {
           wsh.push_back(0);
           wsx.push_back(cnt[d]);
         }
         nest(wsh, in5,
              [&](const std::vector<std::string> &wv,
                  const std::string &in6) {
                std::vector<std::string> xi(orank), ui(urank, "0");
                for (int64_t d = 0; d < orank; ++d)
                  xi[d] = "(" + lo[d] + " - " + xl[d] + ")";
                for (size_t k = 0; k < sdims.size(); ++k)
                  ui[sdims[k]] = sv[k];
                for (size_t k = 0; k < wdims.size(); ++k) {
                  int64_t d = wdims[k];
                  xi[d] = "(" + lo[d] + " - " + xl[d] + " + " + wv[k] + ")";
                  std::string b = "(" + lo[d] + " - " + st[d] +
                                  (ul[uOfX[d]] == "0" ? "" : " - " +
                                                                 ul[uOfX[d]]) +
                                  " + " + wv[k] + ")";
                  ui[uOfX[d]] = b;
                }
                std::string oi = fresh("xs");
                code += in6 + "const " + oi + ": " + ix + " = " +
                        linear(xi, ost) + ";\n";
                std::string old = fresh("xs"), nv = fresh("xs");
                code += in6 + "const " + old + ": " + cslTy(tl.et) + " = " +
                        r.p + "[" + oi + "];\n";
                std::string uval;
                if (rounds) {
                  std::vector<std::string> li(urank);
                  for (int64_t d = 0; d < urank; ++d)
                    li[d] = ui[d];
                  uval = stg.p + "[" + linear(li, sst) + "]";
                } else {
                  uval = atv(up, ui);
                }
                code += in6 + "const " + nv + ": " + cslTy(gu.et) + " = " +
                        uval + ";\n";
                std::vector<std::string> res2;
                if (!regionScalar(op->getRegion(0), {old, nv}, res2, in6) ||
                    res2.size() != 1) {
                  ok = false;
                  return;
                }
                code += in6 + sto(r.p, oi) + " = " + res2[0] + ";\n";
              },
              &wsx);
         code += in4 + "}\n";
         if (!valid.empty())
           code += in3 + "}\n";
       },
       &ssx);
  if (rounds) {
    while (in2.size() > ind.size()) {
      in2.resize(in2.size() - 2);
      code += in2 + "}\n";
    }
  }
  unbind(binds, temps, dying);
  vals[res] = r;
  return ok;
}

/// The split axes of an SPMD region: dimensions ops tie together form
/// classes (union-find over (value, dimension)); each class is weighed by
/// the bytes of the values that have it; classes some op needs whole (the
/// matrix dimensions of cholesky / triangular_solve, a sort dimension, the
/// windows of convolution and reduce_window) are left out, and those an op
/// indexes at run time (gather / dynamic slices) count half. The heaviest
/// classes, as many as the group has ranks for, are the axes every value
/// is split along (fresh()).
/// A triangular_solve spmdTrsmRows runs with its rows split: left side,
/// lower, op(a) = a, a and b of the same rank.
static bool trsmByRows(mlir::Operation *op) {
  if (op->getNumOperands() != 2)
    return false;
  auto ta = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(0).getType());
  auto tb = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(1).getType());
  std::optional<bool> left = boolAttr(op, "left_side", false),
                      lower = boolAttr(op, "lower", false);
  std::string tr = enumWord(attrText(getAttr(op, "transpose_a")),
                            {"NO_TRANSPOSE", "TRANSPOSE", "ADJOINT"});
  return ta && tb && ta.getRank() == tb.getRank() && ta.getRank() >= 2 &&
         left && lower && *left && *lower && tr == "NO_TRANSPOSE";
}

void PeGen::axisAnalysis(llvm::ArrayRef<mlir::Operation *> ops) {
  std::vector<int64_t> ext;
  std::vector<bool> whole;
  std::vector<double> weight;
  auto rank = [](mlir::Value v) -> int64_t {
    auto rt = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
    return rt && rt.hasStaticShape() ? rt.getRank() : -1;
  };
  auto extOf = [](mlir::Value v, int64_t d) -> int64_t {
    return mlir::cast<mlir::RankedTensorType>(v.getType()).getShape()[d];
  };
  auto key = [&](mlir::Value v, int64_t d) -> int {
    if (d < 0 || d >= rank(v) || extOf(v, d) <= 1)
      return -1;
    auto k = std::make_pair(v.getAsOpaquePointer(), d);
    auto it = axisKey.find(k);
    if (it != axisKey.end())
      return it->second;
    int id = axisPar.size();
    axisPar.push_back(id);
    ext.push_back(extOf(v, d));
    whole.push_back(false);
    weight.push_back(0);
    axisKey[k] = id;
    return id;
  };
  auto unite = [&](mlir::Value a, int64_t da, mlir::Value b, int64_t db) {
    int x = key(a, da), y = key(b, db);
    if (x < 0 || y < 0)
      return;
    x = findAxis(x);
    y = findAxis(y);
    if (x == y || ext[x] != ext[y])
      return;
    axisPar[y] = x;
  };
  auto same = [&](mlir::Value a, mlir::Value b) {
    if (rank(a) != rank(b))
      return;
    for (int64_t d = 0; d < rank(a); ++d)
      unite(a, d, b, d);
  };
  std::vector<std::pair<int, double>> scale; // (key, factor; < 0: whole)
  auto markWhole = [&](mlir::Value v, int64_t d) {
    if (int k = key(v, d); k >= 0)
      scale.push_back({k, -1.0});
  };
  auto markDyn = [&](mlir::Value v, int64_t d) {
    if (int k = key(v, d); k >= 0)
      scale.push_back({k, 0.5});
  };
  auto markLast = [&](mlir::Value v, int64_t d) {
    if (int k = key(v, d); k >= 0)
      scale.push_back({k, 0.3});
  };
  std::vector<mlir::Value> values;
  auto visit = [&](mlir::Operation *op) {
    llvm::StringRef nm = op->getName().getStringRef();
    for (mlir::Value r : op->getResults())
      values.push_back(r);
    for (mlir::Region &reg : op->getRegions())
      for (mlir::Block &b : reg)
        for (mlir::BlockArgument a : b.getArguments())
          values.push_back(a);
    if (op->getNumResults() == 0)
      return;
    mlir::Value r0 = op->getResult(0);
    if (rank(r0) < 0)
      return;
    std::vector<int64_t> a1;
    if (isElementwise(nm)) {
      for (mlir::Value o : op->getOperands())
        same(o, r0);
    } else if (nm == "stablehlo.broadcast_in_dim") {
      if (readI64s(getAttr(op, "broadcast_dimensions"), a1))
        for (size_t d = 0; d < a1.size(); ++d)
          unite(op->getOperand(0), d, r0, a1[d]);
    } else if (nm == "stablehlo.transpose") {
      if (readI64s(getAttr(op, "permutation"), a1))
        for (size_t j = 0; j < a1.size(); ++j)
          unite(op->getOperand(0), a1[j], r0, j);
    } else if (nm == "stablehlo.reshape") {
      mlir::Value in = op->getOperand(0);
      std::vector<int64_t> a, b;
      for (int64_t d = 0; d < rank(in); ++d)
        if (extOf(in, d) > 1)
          a.push_back(d);
      for (int64_t d = 0; d < rank(r0); ++d)
        if (extOf(r0, d) > 1)
          b.push_back(d);
      size_t i = 0, j = 0;
      while (i < a.size() && j < b.size()) {
        int64_t pa = extOf(in, a[i]), pb = extOf(r0, b[j]);
        size_t i0 = i++, j0 = j++;
        while (pa != pb) {
          if (pa < pb && i < a.size())
            pa *= extOf(in, a[i++]);
          else if (pb < pa && j < b.size())
            pb *= extOf(r0, b[j++]);
          else
            break;
        }
        if (i - i0 == 1 && j - j0 == 1) {
          unite(in, a[i0], r0, b[j0]);
        } else if (i - i0 == 1) {
          // A split: the operand dimension is the result's, outer first.
          auto &c = axisComp[{in.getAsOpaquePointer(), a[i0]}];
          c.clear();
          for (size_t q = j0; q < j; ++q) {
            key(r0, b[q]);
            c.push_back({r0.getAsOpaquePointer(), b[q]});
          }
        } else if (j - j0 == 1) {
          auto &c = axisComp[{r0.getAsOpaquePointer(), b[j0]}];
          c.clear();
          for (size_t q = i0; q < i; ++q) {
            key(in, a[q]);
            c.push_back({in.getAsOpaquePointer(), a[q]});
          }
        }
      }
    } else if (nm == "stablehlo.slice" || nm == "stablehlo.pad" ||
               nm == "stablehlo.reverse" || nm == "stablehlo.dynamic_slice" ||
               nm == "stablehlo.concatenate" ||
               nm == "stablehlo.dynamic_update_slice") {
      mlir::Value in = op->getOperand(0);
      for (int64_t d = 0; d < rank(r0) && rank(in) == rank(r0); ++d) {
        if (extOf(in, d) == extOf(r0, d))
          unite(in, d, r0, d);
        else if (nm == "stablehlo.dynamic_slice")
          markDyn(in, d);
      }
      if (nm == "stablehlo.dynamic_update_slice") {
        mlir::Value u = op->getOperand(1);
        for (int64_t d = 0; d < rank(u) && rank(u) == rank(in); ++d)
          if (extOf(u, d) == extOf(in, d))
            unite(u, d, in, d);
          else
            markDyn(in, d);
      }
      if (nm == "stablehlo.concatenate")
        for (mlir::Value o : op->getOperands())
          for (int64_t d = 0; d < rank(r0) && rank(o) == rank(r0); ++d)
            if (extOf(o, d) == extOf(r0, d))
              unite(o, d, r0, d);
    } else if (nm == "stablehlo.dot_general") {
      std::vector<int64_t> lb, rb, lc, rc;
      if (dotDims(op, lb, rb, lc, rc)) {
        mlir::Value L = op->getOperand(0), R = op->getOperand(1);
        for (size_t k = 0; k < lb.size(); ++k) {
          unite(L, lb[k], r0, k);
          unite(R, rb[k], r0, k);
        }
        for (size_t k = 0; k < lc.size(); ++k)
          unite(L, lc[k], R, rc[k]);
        int64_t j = lb.size();
        for (int64_t d = 0; d < rank(L); ++d)
          if (!contains(lb, d) && !contains(lc, d))
            unite(L, d, r0, j++);
        for (int64_t d = 0; d < rank(R); ++d)
          if (!contains(rb, d) && !contains(rc, d))
            unite(R, d, r0, j++);
      }
    } else if (nm == "stablehlo.reduce") {
      if (readI64s(getAttr(op, "dimensions"), a1)) {
        unsigned n = op->getNumResults();
        for (unsigned k = 0; k < n && k < op->getNumOperands(); ++k) {
          mlir::Value in = op->getOperand(k);
          int64_t j = 0;
          for (int64_t d = 0; d < rank(in); ++d)
            if (!contains(a1, d))
              unite(in, d, op->getResult(k), j++);
        }
      }
    } else if (nm == "stablehlo.while") {
      mlir::Block &cb = op->getRegion(0).front(),
                  &bb = op->getRegion(1).front();
      for (unsigned k = 0; k < op->getNumOperands(); ++k) {
        same(op->getOperand(k), op->getResult(k));
        same(op->getOperand(k), cb.getArgument(k));
        same(op->getOperand(k), bb.getArgument(k));
        if (bb.mightHaveTerminator() &&
            k < bb.getTerminator()->getNumOperands())
          same(op->getOperand(k), bb.getTerminator()->getOperand(k));
      }
    } else if (nm == "stablehlo.if" || nm == "stablehlo.case") {
      for (mlir::Region &reg : op->getRegions())
        if (reg.hasOneBlock() && reg.front().mightHaveTerminator()) {
          mlir::Operation *t = reg.front().getTerminator();
          for (unsigned k = 0;
               k < t->getNumOperands() && k < op->getNumResults(); ++k)
            same(t->getOperand(k), op->getResult(k));
        }
    } else if (nm == "stablehlo.sort" || nm == "chlo.top_k") {
      auto da = mlir::dyn_cast_or_null<mlir::IntegerAttr>(
          getAttr(op, "dimension"));
      for (unsigned k = 0; k < op->getNumOperands(); ++k) {
        mlir::Value o = op->getOperand(k);
        int64_t dim = da ? da.getInt() : rank(o) - 1;
        if (dim < 0)
          dim += rank(o);
        if (k < op->getNumResults())
          same(o, op->getResult(k));
        markWhole(o, dim);
      }
    } else if (nm == "stablehlo.cholesky" ||
               nm == "stablehlo.triangular_solve") {
      // The matrix dimensions are gathered whole for the op itself: split
      // them only after everything else.
      for (mlir::Value o : op->getOperands()) {
        int64_t rk = rank(o);
        for (int64_t d = 0; d + 2 < rk; ++d)
          unite(o, d, r0, d);
        markLast(o, rk - 1);
        markLast(o, rk - 2);
      }
      int64_t rk = rank(r0);
      markLast(r0, rk - 1);
      markLast(r0, rk - 2);
      same(op->getOperand(op->getNumOperands() - 1), r0);
      // Blocked forward substitution (spmdTrsmRows) splits a's rows with
      // b's: the two row dimensions are one class.
      if (nm == "stablehlo.triangular_solve" && trsmByRows(op))
        unite(op->getOperand(0), rk - 2, r0, rk - 2);
    } else if (nm == "stablehlo.gather") {
      mlir::DictionaryAttr dn = dimNumbers(op, "dimension_numbers");
      std::vector<int64_t> off, col, sim, obd, sizes;
      int64_t ivd = 0;
      mlir::Value X = op->getOperand(0), I = op->getOperand(1);
      if (dn && dnList(dn, "offset_dims", off) &&
          dnList(dn, "collapsed_slice_dims", col) &&
          dnList(dn, "start_index_map", sim) &&
          dnList(dn, "operand_batching_dims", obd) &&
          dnInt(dn, "index_vector_dim", ivd) &&
          readI64s(getAttr(op, "slice_sizes"), sizes)) {
        std::vector<int64_t> bd, idd, wd;
        for (int64_t d = 0; d < rank(r0); ++d)
          if (!contains(off, d))
            bd.push_back(d);
        for (int64_t d = 0; d < rank(I); ++d)
          if (d != ivd)
            idd.push_back(d);
        for (size_t k = 0; k < bd.size() && k < idd.size(); ++k)
          unite(I, idd[k], r0, bd[k]);
        for (int64_t d = 0; d < rank(X); ++d)
          if (!contains(col, d) && !contains(obd, d))
            wd.push_back(d);
        for (size_t k = 0; k < wd.size() && k < off.size(); ++k)
          if (wd[k] < (int64_t)sizes.size() &&
              sizes[wd[k]] == extOf(X, wd[k]) && !contains(sim, wd[k]))
            unite(X, wd[k], r0, off[k]);
        for (int64_t d : sim)
          markDyn(X, d);
      }
    } else if (nm == "stablehlo.scatter") {
      same(op->getOperand(0), r0);
    } else if (nm == "stablehlo.convolution" ||
               nm == "stablehlo.reduce_window" || nm == "stablehlo.fft") {
      for (mlir::Value o : op->getOperands())
        for (int64_t d = 0; d < rank(o); ++d)
          markWhole(o, d);
      for (int64_t d = 0; d < rank(r0); ++d)
        markWhole(r0, d);
    }
  };
  for (mlir::Operation *op : ops)
    op->walk([&](mlir::Operation *in) { visit(in); });
  // Weights: the bytes of each value, once per class it has.
  llvm::DenseSet<const void *> seenV;
  for (mlir::Value v : values) {
    if (!seenV.insert(v.getAsOpaquePointer()).second || rank(v) < 0)
      continue;
    auto rt = mlir::cast<mlir::RankedTensorType>(v.getType());
    double bytes = rt.getNumElements() * 4.0;
    llvm::DenseSet<int> classes;
    for (int64_t d = 0; d < rank(v); ++d)
      if (int k = key(v, d); k >= 0)
        classes.insert(findAxis(k));
    for (int c : classes)
      weight[c] += bytes;
  }
  std::map<int, double> factor;
  for (auto &[k, f] : scale) {
    int c = findAxis(k);
    if (f < 0)
      whole[c] = true;
    else if (!factor.count(c) || f < factor[c])
      factor[c] = f;
  }
  for (auto &[c, f] : factor)
    weight[c] *= f;
  std::vector<int> order;
  for (int c = 0; c < (int)axisPar.size(); ++c)
    if (findAxis(c) == c && !whole[c] && ext[c] >= 2)
      order.push_back(c);
  std::stable_sort(order.begin(), order.end(),
                   [&](int a, int b) { return weight[a] > weight[b]; });
  int64_t rem = grp;
  for (int c : order) {
    if (rem < 2)
      break;
    int64_t cnt, blk;
    splitDim(ext[c], rem, blk, cnt);
    axes.push_back({c, blk, cnt});
    rem /= cnt;
  }
  if (std::getenv("CEREBRASSTABLEHLO_SPMD_DEBUG_AXES")) {
    std::map<int, std::vector<std::string>> mem;
    for (auto &[k, id] : axisKey) {
      mlir::Value v = mlir::Value::getFromOpaquePointer(k.first);
      if (mem[findAxis(id)].size() < 6)
        mem[findAxis(id)].push_back(typeStr(v.getType()) + "#" +
                                    std::to_string(k.second));
    }
    for (int c : order) {
      llvm::errs() << "class " << c << " ext " << ext[c] << " w "
                   << weight[c] << ":";
      for (auto &m : mem[c])
        llvm::errs() << " " << m;
      llvm::errs() << "\n";
    }
    for (auto &[c, m] : mem)
      if (whole[c]) {
        llvm::errs() << "whole " << c << " ext " << ext[c] << ":";
        for (auto &x : m)
          llvm::errs() << " " << x;
        llvm::errs() << "\n";
      }
  }
  if (std::getenv("CEREBRASSTABLEHLO_SPMD_DEBUG")) {
    llvm::errs() << "spmd " << grp << " ranks: axes";
    for (const Axis &x : axes)
      llvm::errs() << " [ext " << ext[x.cls] << " blk " << x.blk << " cnt "
                   << x.cnt << " weight " << weight[x.cls] << "]";
    llvm::errs() << "\n";
  }
}

/// A result held whole along a split axis, or split more coarsely than the
/// region's axes allow, is cut back to its axis block when that at least
/// halves it: a local copy that frees the rest.
void PeGen::cutBack(mlir::Value r, const std::string &ind) {
  TT g;
  if (!typeOf(r, g, true) || smallT(g))
    return;
  PV v = vals.lookup(r);
  if (!isPlain(v) || v.buf < 0 || !plcs.count(r))
    return;
  Plc cur = plcOf(r), f = fresh(g);
  if (!refines(cur, f) || 2 * localWords(f, g) > localWords(cur, g))
    return;
  std::vector<PV> rt;
  PV view = frameOfPV(v, g, cur, f, ind, rt);
  setPlc(r, f);
  TT lt;
  typeOf(r, lt);
  PV m = newBuf(lt);
  copyAll(m, view, ind);
  for (const PV &x : rt)
    release(x);
  release(v);
  vals[r] = m;
}

/// triangular_solve (left side, lower, op(a) = a) with the rows of a and b split
/// across the group: blocked forward substitution. For each row block s in
/// turn, the ranks holding it solve their diagonal block; then every rank
/// holding block s broadcasts its solved rows (one rotation round each) and
/// the ranks of the same batch block below subtract their contribution. No
/// rank ever holds a whole matrix. Other shapes of the op (or a matrix not
/// split by rows) set `handled` false.
bool PeGen::spmdTrsmRows(mlir::Operation *op, const std::string &ind,
                         llvm::DenseSet<mlir::Value> &dying, bool &handled) {
  handled = false;
  if (op->getNumOperands() != 2)
    return true;
  mlir::Value A = op->getOperand(0), B = op->getOperand(1),
              res = op->getResult(0);
  TT ga, gb;
  if (!typeOf(A, ga, true) || !typeOf(B, gb, true))
    return false;
  int64_t rank = gb.shape.size();
  std::optional<bool> unit = boolAttr(op, "unit_diagonal", false);
  if (!trsmByRows(op) || !unit || gb.et != ET::F32)
    return true;
  // The rows' digit: b's placement (or a's) on dimension rank - 2. A host
  // input b nothing has placed yet takes its axis placement.
  if (unplaced.contains(B) && (unplaced.contains(A) || !plcs.count(A)))
    ensurePlaced(B);
  Plc pb = unplaced.contains(B) || !plcs.count(B) ? Plc() : plcOf(B);
  Plc pa = unplaced.contains(A) || !plcs.count(A) ? Plc() : plcOf(A);
  Plc base = pb.find(rank - 2) >= 0 ? pb : pa;
  int kr = base.find(rank - 2);
  if (kr < 0)
    return true;
  // Rows split, columns of both whole; the batch digits stay.
  Plc tb = base;
  for (Plc::Dg &g : tb.dg)
    if (g.dim == rank - 1)
      g.dim = -1;
  if (tb.dg[kr].cnt * tb.dg[kr].blk != gb.shape[rank - 2])
    return true; // a partial row block: the gather path
  handled = true;
  int64_t m = gb.shape[rank - 2], k = gb.shape[rank - 1];
  int64_t blk = tb.dg[kr].blk, R = tb.dg[kr].cnt;
  std::vector<Bind> binds;
  std::vector<PV> temps;
  bindOperand(op, 0, tb, ind, dying, binds, temps);
  bindOperand(op, 1, tb, ind, dying, binds, temps);
  setPlc(res, tb);
  TT tl;
  typeOf(res, tl);
  PV a = vals.lookup(A);
  PV x = resultFrom(vals.lookup(B), B, op, tl, ind, dying);
  const char *ix = ixT();
  auto xst = stridesOf(tl.shape);
  std::vector<int64_t> bsh(tl.shape.begin(), tl.shape.end() - 2);
  std::vector<std::string> bsx;
  for (size_t d = 0; d < bsh.size(); ++d)
    bsx.push_back(d < tl.sx.size() ? tl.sx[d] : "");
  std::string myRow = digitSym(tb, kr);
  std::string rows = extSym(tb, kr, m);
  if (rows.empty())
    rows = std::to_string(blk);
  std::string s = fresh("xr"), in2 = ind + "  ", in3 = in2 + "  ";
  code += ind + "for (@range(i16, " + std::to_string(R) + " + sh_z)) |" + s +
          "| {\n";
  // 1. The diagonal block of row block s.
  code += in2 + "if (" + myRow + " == @as(i32, " + s + ")) {\n";
  nest(bsh, in3,
       [&](const std::vector<std::string> &bv, const std::string &in4) {
         std::string c = fresh("xi"), i = fresh("xi"), j = fresh("xi");
         std::string in5 = in4 + "  ", in6 = in5 + "  ", in7 = in6 + "  ";
         code += in4 + forRange(k) + " |" + c + "| {\n";
         code += in5 + "for (@range(" + std::string(ix) + ", " + rows +
                 " + " + zT() + ")) |" + i + "| {\n";
         auto X = [&](const std::string &r) {
           std::vector<std::string> v = bv;
           v.push_back(r);
           v.push_back(c);
           return linear(v, xst);
         };
         auto Aat = [&](const std::string &r, const std::string &col) {
           std::vector<std::string> v = bv;
           v.push_back(r);
           v.push_back(col);
           return atv(a, v);
         };
         std::string acc = fresh("xs");
         code += in6 + "var " + acc + ": f32 = " + x.p + "[" + X(i) + "];\n";
         code += in6 + forRangeDyn(i) + " |" + j + "| {\n";
         code += in7 + acc + " = " + acc + " - " +
                 Aat(i, "(" + s + " * " + std::to_string(blk) + " + " + j +
                            ")") +
                 " * " + x.p + "[" + X(j) + "];\n";
         code += in6 + "}\n";
         code += in6 + sto(x.p, X(i)) + " = " +
                 (*unit ? acc
                        : acc + " / " +
                              Aat(i, "(" + s + " * " + std::to_string(blk) +
                                         " + " + i + ")")) +
                 ";\n";
         code += in5 + "}\n";
         code += in4 + "}\n";
       },
       &bsx);
  code += in2 + "}\n";
  // 2. Every rank of row block s broadcasts its solved rows; the ranks of
  // the same batch block below update theirs.
  PV stg = staging(tl);
  // Leading batch digits: a rank's sources share them (segments).
  int64_t seg = 0;
  {
    size_t m = 0;
    while (m < tb.dg.size() && tb.dg[m].dim >= 0 && tb.dg[m].dim < rank - 2)
      ++m;
    if (m > 0 && !gNoSeg)
      seg = tb.place(m - 1);
  }
  std::string q, segArgs;
  openRounds(seg, tb.ranks(), in2, q, segArgs);
  std::string srcCond = "(" + q + " / " + std::to_string(tb.place(kr)) +
                        ") % " + std::to_string(R) + " == " + s;
  for (size_t kk = 0; kk < tb.dg.size(); ++kk)
    if (tb.dg[kk].dim == -1)
      srcCond += " and (" + q + " / " + std::to_string(tb.place(kk)) + ") % " +
                 std::to_string(tb.dg[kk].cnt) + " == 0";
  code += in3 + "if (" + srcCond + ") {\n";
  std::string in4 = in3 + "  ", in5 = in4 + "  ";
  code += in4 + "grp_bcast" + std::string(seg > 0 ? "_seg" : "") +
          "(@ptrcast([*]u32, " + ptrOf(x) + "), " + q + ", @ptrcast([*]u32, " +
          stg.p + "), " + std::to_string(tl.n) + segArgs + ");\n";
  std::string mine = myRow + " > @as(i32, " + s + ")";
  for (size_t kk = 0; kk < tb.dg.size(); ++kk)
    if (tb.dg[kk].dim >= 0 && (int)kk != kr)
      mine += " and " + digitSym(tb, kk) + " == (@as(i32, " + q + ") / " +
              std::to_string(tb.place(kk)) + ") % " +
              std::to_string(tb.dg[kk].cnt);
  code += in4 + "if (" + mine + ") {\n";
  // Solved rows of block s: all blk (no partial block here).
  nest(bsh, in5,
       [&](const std::vector<std::string> &bv, const std::string &in6) {
         std::string c = fresh("xi"), i = fresh("xi"), j = fresh("xi");
         std::string in7 = in6 + "  ", in8 = in7 + "  ", in9 = in8 + "  ";
         code += in6 + forRange(k) + " |" + c + "| {\n";
         code += in7 + "for (@range(" + std::string(ix) + ", " + rows +
                 " + " + zT() + ")) |" + i + "| {\n";
         auto X = [&](const std::string &r) {
           std::vector<std::string> v = bv;
           v.push_back(r);
           v.push_back(c);
           return linear(v, xst);
         };
         std::string acc = fresh("xs");
         code += in8 + "var " + acc + ": f32 = " + x.p + "[" + X(i) + "];\n";
         code += in8 + forRange(blk) + " |" + j + "| {\n";
         std::vector<std::string> av = bv;
         av.push_back(i);
         av.push_back("(" + s + " * " + std::to_string(blk) + " + " + j + ")");
         code += in9 + acc + " = " + acc + " - " + atv(a, av) + " * " +
                 stg.p + "[" + X(j) + "];\n";
         code += in8 + "}\n";
         code += in8 + sto(x.p, X(i)) + " = " + acc + ";\n";
         code += in7 + "}\n";
         code += in6 + "}\n";
       },
       &bsx);
  code += in4 + "}\n";
  code += in3 + "}\n";
  code += in2 + "}\n";
  code += ind + "}\n";
  unbind(binds, temps, dying);
  vals[res] = x;
  return true;
}

bool PeGen::run(mlir::Block &body, mlir::Value result, std::string &err,
                llvm::ArrayRef<mlir::Value> extra) {
  // The cone: every op the results depend on, in program order.
  llvm::DenseSet<mlir::Operation *> cone;
  std::vector<mlir::Value> work{result};
  work.insert(work.end(), extra.begin(), extra.end());
  while (!work.empty()) {
    mlir::Value v = work.back();
    work.pop_back();
    mlir::Operation *def = v.getDefiningOp();
    if (!def || cone.contains(def))
      continue;
    cone.insert(def);
    forEachUse(def, [&](mlir::Value o) { work.push_back(o); });
  }
  std::vector<mlir::Operation *> ops;
  for (mlir::Operation &op : body)
    if (cone.contains(&op))
      ops.push_back(&op);

  // i32 loop counters and flat indices when any tensor the cone names
  // (results, region arguments, the host inputs it reads) has more than
  // 2^15 - 1 elements; i16 otherwise (forRange).
  auto big = [](mlir::Type ty) {
    auto rt = mlir::dyn_cast<mlir::RankedTensorType>(ty);
    return rt && rt.hasStaticShape() && rt.getNumElements() > 32767;
  };
  gWideIdx = grp == 1 && big(result.getType());
  if (grp > 1) {
    // SPMD: every array is a rank's block (bounded by PE memory) or a
    // value small enough to replicate; only a dimension's own extent can
    // need i32 coordinates.
    auto bigDim = [](mlir::Type ty) {
      auto rt = mlir::dyn_cast<mlir::RankedTensorType>(ty);
      if (rt && rt.hasStaticShape())
        for (int64_t d : rt.getShape())
          if (d > 32767)
            return true;
      return false;
    };
    gWideIdx = bigDim(result.getType());
    for (mlir::Operation *op : ops)
      op->walk([&](mlir::Operation *in) {
        for (mlir::Value r : in->getResults())
          gWideIdx |= bigDim(r.getType());
        for (mlir::Value o : in->getOperands())
          gWideIdx |= bigDim(o.getType());
      });
  }
  for (mlir::Operation *op : grp > 1 ? std::vector<mlir::Operation *>() : ops) {
    forEachUse(op, [&](mlir::Value v) { gWideIdx |= big(v.getType()); });
    op->walk([&](mlir::Operation *in) {
      for (mlir::Value r : in->getResults())
        gWideIdx |= big(r.getType());
      for (mlir::Region &reg : in->getRegions())
        for (mlir::Block &blk : reg)
          for (mlir::BlockArgument a : blk.getArguments())
            gWideIdx |= big(a.getType());
    });
  }

  std::string ind = "  ";
  if (grp > 1 && !std::getenv("CEREBRASSTABLEHLO_SPMD_NO_AXES"))
    axisAnalysis(ops);
  // Host inputs the cone reads.
  llvm::DenseSet<mlir::Value> read{result};
  for (mlir::Value e : extra)
    read.insert(e);
  for (mlir::Operation *op : ops)
    forEachUse(op, [&](mlir::Value v) { read.insert(v); });
  for (mlir::BlockArgument ba : body.getArguments()) {
    if (!read.contains(ba))
      continue;
    TT t;
    if (!typeOf(ba, t, true)) {
      err = err_;
      return false;
    }
    PV v;
    v.t = t;
    inputOperand(ba.getArgNumber(), t.et, ind, v.p);
    vals[ba] = v;
    if (grp > 1) {
      hostIdxOf[ba] = ba.getArgNumber();
      // Too big to hold whole on every rank: split by its first reader.
      if (!smallT(t)) {
        unplaced.insert(ba);
        continue;
      }
    }
    dataBytes += t.n * elemBytes(t.et);
  }

  llvm::DenseSet<mlir::Value> keep{result};
  for (mlir::Value e : extra)
    keep.insert(e);
  finalResult = result;
  if (!lowerSeq(ops, ind, keep, nullptr)) {
    err = err_;
    return false;
  }

  if (grp > 1) {
    // The results: a virtual or splat value is materialized in its
    // placement; every host input gets its placement for the composer.
    std::vector<mlir::Value> all{result};
    all.insert(all.end(), extra.begin(), extra.end());
    for (mlir::Value res : all) {
      ensurePlaced(res);
      PV rv0 = vals[res];
      if (!isVirtual(rv0) && !rv0.splat)
        continue;
      TT g;
      if (!typeOf(res, g, true)) {
        err = err_;
        return false;
      }
      Plc o = smallT(g) ? Plc() : fresh(g);
      std::vector<PV> temps;
      PV f = frameOfPV(rv0, g, Plc(), o, ind, temps);
      setPlc(res, o);
      TT lt;
      typeOf(res, lt);
      PV m = newBuf(lt);
      copyAll(m, f, ind);
      for (const PV &x : temps)
        release(x);
      release(rv0);
      vals[res] = m;
    }
    // Extra results: each into its own output array (f32 words, like the
    // stage output; the composer exports it under the result's name).
    for (size_t k = 0; k < extra.size(); ++k) {
      mlir::Value e = extra[k];
      TT lt, g;
      typeOf(e, lt);
      typeOf(e, g, true);
      extraT.push_back(lt);
      extraGT.push_back(g);
      extraPlc.push_back(plcOf(e));
      std::string arr = "xout@@PE@@_" + std::to_string(k + 1);
      int64_t words = lt.n * elemWords(lt.et);
      decls += "var " + arr + " = @zeros([if (pe_id == @@PE@@) " +
               std::to_string(words) + " else 1]f32);\n";
      dataBytes += words * 4;
      std::string ptr = "xo" + std::to_string(k + 1);
      code += ind + "const " + ptr + ": [*]" + cslTy(lt.et) +
              " = @ptrcast([*]" + cslTy(lt.et) + ", &" + arr + ");\n";
      PV dst;
      dst.t = lt;
      dst.p = ptr;
      copyAll(dst, vals[e], ind);
    }
    for (mlir::Value v : llvm::SmallVector<mlir::Value>(unplaced.begin(),
                                                        unplaced.end()))
      ensurePlaced(v);
    outPlc = plcOf(result);
    typeOf(result, outGT, true);
    for (auto &kv : hostIdxOf) {
      Plc p = plcOf(kv.first);
      p.norm();
      inPlc[kv.second] = p;
      TT g;
      typeOf(kv.first, g, true);
      inGT[kv.second] = g;
    }
  }

  // Copy the result into the stage output.
  PV &rv = vals[result];
  outT = rv.t;
  {
    TT t;
    if (!typeOf(result, t)) {
      err = err_;
      return false;
    }
    outT = t;
  }
  std::string xoDecl = ind + "const xo: [*]" + cslTy(outT.et) +
                       " = @ptrcast([*]" + cslTy(outT.et) + ", &@@OUT@@);\n";
  // The result's own buffer can live in the stage output: when it is a pool
  // buffer no larger than the output, every use of it (by this value and by
  // the values that held it earlier) addresses the output array instead and
  // the final copy disappears. Buffer names only ever appear indexed
  // (`name[`), so the rename is a plain textual one.
  int outBuf = -1;
  if (isPlain(rv) && rv.buf >= 0 && bufs[rv.buf].cap <= outT.n &&
      bufs[rv.buf].word == wordOf(outT.et))
    outBuf = rv.buf;
  if (outBuf >= 0) {
    // The group primitives take the array's address (SPMD).
    {
      std::string amp = "&" + bufName(outBuf) + ")", o2;
      llvm::StringRef rest(code);
      while (true) {
        size_t a = rest.find(amp);
        if (a == llvm::StringRef::npos) {
          o2 += rest.str();
          break;
        }
        o2 += rest.substr(0, a).str() + "xo)";
        rest = rest.substr(a + amp.size());
      }
      code = o2;
    }
    std::string from = bufName(outBuf) + "[", out;
    llvm::StringRef rest(code);
    while (true) {
      size_t a = rest.find(from);
      if (a == llvm::StringRef::npos) {
        out += rest.str();
        break;
      }
      out += rest.substr(0, a).str() + "xo[";
      rest = rest.substr(a + from.size());
    }
    code = out;
    hdr += xoDecl;
  } else {
    code += xoDecl;
    PV xo;
    xo.t = outT;
    xo.p = "xo";
    copyAll(xo, rv, ind);
  }

  // Post-pass (KNOWN_ISSUES §1, step 3): a pipelined WHOLE-GROUP rotation
  // (sh_rot with seg=0, pipe=true) deadlocks iff a chain-reduction op
  // (grp_recv_prev / grp_send_next) or a segmented rotation (sh_rot with
  // seg>0, which calls grp_bcast_seg internally) occurs between it and the
  // next whole-group rotation (or program end). The async microthread ops
  // of the pipelined path interact badly with the following seg/chain op.
  // Fix: clear the pipe flag on any pipelined whole-group rotation that
  // has such an op before the next whole-group rotation.
  if (fifoWords > 0 && needRot) {
    // Parse the trailing "KIND, SEG, PIPE);" of a sh_rot call.
    // Returns (seg, pipe) or (-1, false) on parse failure.
    auto parseRotArgs = [](const std::string &call) -> std::pair<int, bool> {
      size_t end = call.rfind(");");
      if (end == std::string::npos) return {-1, false};
      // Walk back over "PIPE" (true/false), then ", ", then "SEG" (digits).
      size_t p = end;
      // Skip whitespace before );
      while (p > 0 && std::isspace((unsigned char)call[p - 1])) --p;
      bool pipe = false;
      if (p >= 4 && call.substr(p - 4, 4) == "true") { pipe = true; p -= 4; }
      else if (p >= 5 && call.substr(p - 5, 5) == "false") { p -= 5; }
      else return {-1, false};
      // Skip ", "
      while (p > 0 && std::isspace((unsigned char)call[p - 1])) --p;
      if (p == 0 || call[p - 1] != ',') return {-1, false};
      --p;
      while (p > 0 && std::isspace((unsigned char)call[p - 1])) --p;
      // Parse SEG (integer, possibly negative)
      size_t segEnd = p;
      while (p > 0 && (std::isdigit((unsigned char)call[p - 1]) || call[p - 1] == '-')) --p;
      if (p == segEnd) return {-1, false};
      int seg = std::atoi(call.substr(p, segEnd - p).c_str());
      return {seg, pipe};
    };

    std::string fixed;
    llvm::StringRef rest(code);
    while (true) {
      size_t a = rest.find("sh_rot@@PE@@(");
      if (a == llvm::StringRef::npos) {
        fixed += rest.str();
        break;
      }
      fixed += rest.substr(0, a).str();
      rest = rest.substr(a);
      size_t callEnd = rest.find(");\n");
      if (callEnd == llvm::StringRef::npos) {
        fixed += rest.str();
        break;
      }
      std::string call = rest.substr(0, callEnd + 3).str();
      auto [seg, pipe] = parseRotArgs(call);
      if (seg == 0 && pipe) {
        // Pipelined whole-group rotation: scan forward for danger.
        // Danger = a chain op (grp_recv_prev/grp_send_next) or a
        // SEGMENTED sh_rot (which calls grp_bcast_seg internally) before
        // the next WHOLE-GROUP sh_rot (seg==0) or program end.
        llvm::StringRef ahead = rest.substr(callEnd + 3);
        bool danger = false;
        size_t scanPos = 0;
        while (scanPos < ahead.size()) {
          // Find the next interesting token: chain op or sh_rot call.
          size_t chainRecv = ahead.find("grp_recv_prev(", scanPos);
          size_t chainSend = ahead.find("grp_send_next(", scanPos);
          size_t nextRot = ahead.find("sh_rot@@PE@@(", scanPos);
          size_t chainMin = std::min(chainRecv, chainSend);
          // If a chain op comes before the next sh_rot, that's danger.
          if (chainMin != llvm::StringRef::npos &&
              (nextRot == llvm::StringRef::npos || chainMin < nextRot)) {
            danger = true;
            break;
          }
          if (nextRot == llvm::StringRef::npos) {
            // No more sh_rot calls: scan the rest for chain ops.
            if (chainMin != llvm::StringRef::npos) danger = true;
            break;
          }
          // Found the next sh_rot: parse its seg value.
          size_t ce = ahead.find(");\n", nextRot);
          if (ce == llvm::StringRef::npos) break;
          std::string nextCall = ahead.substr(nextRot, ce - nextRot + 3).str();
          auto [nextSeg, nextPipe] = parseRotArgs(nextCall);
          if (nextSeg != 0) {
            // Segmented rotation: calls grp_bcast_seg internally → danger.
            danger = true;
            break;
          }
          // Whole-group rotation: safe, stop scanning here.
          break;
        }
        if (danger) {
          size_t tp = call.rfind(", true);");
          if (tp != std::string::npos)
            call = call.substr(0, tp) + ", false);" + call.substr(tp + 8);
        }
      }
      fixed += call;
      rest = rest.substr(callEnd + 3);
    }
    code = fixed;

    // Recompute fifoWords from surviving pipelined calls. The post-pass
    // may have cleared every pipe flag; leaving fifoWords > 0 would still
    // emit the pipelined helper code and allocate the xgq FIFO, wasting
    // PE memory (and potentially causing a link OOM on tight regions).
    {
      bool anyPipe = false;
      llvm::StringRef scan(code);
      while (true) {
        size_t a = scan.find("sh_rot@@PE@@(");
        if (a == llvm::StringRef::npos) break;
        size_t ce = scan.find(");\n", a);
        if (ce == llvm::StringRef::npos) break;
        std::string c = scan.substr(a, ce - a + 3).str();
        if (parseRotArgs(c).second) {
          anyPipe = true;
        }
        scan = scan.substr(ce + 3);
      }
      if (!anyPipe)
        fifoWords = 0;
    }
  }

  code = hdr + symInit + code;
  decls = symDecls + decls;
  if (needRot) {
    // Without pipelined rotations the helper drops their code: each
    // //<pipe> A //<nopipe> B //</pipe> keeps B, else A.
    std::string h = kRotHelper;
    for (size_t a; (a = h.find("//<pipe>\n")) != std::string::npos;) {
      size_t m = h.find("//<nopipe>\n", a), e = h.find("//</pipe>\n", m);
      size_t ma = a + 9, mb = m + 11;
      h = h.substr(0, a) +
          (fifoWords > 0 ? h.substr(ma, m - ma) : h.substr(mb, e - mb)) +
          h.substr(e + 10);
    }
    decls += h;
  }
  if (needSeg || needRot)
    decls += "// min(lo + n, cap), at least lo: a segment's end.\n"
             "fn sh_seg@@PE@@(lo: i16, n: i16, cap: i16) i16 {\n"
             "  var e = lo + n;\n"
             "  if (e > cap) { e = cap; }\n"
             "  if (e < lo) { e = lo; }\n"
             "  return e;\n"
             "}\n";
  if (fifoWords > 0) {
    decls += "var xgqb@@PE@@ = @zeros([if (pe_id == @@PE@@) " +
                      std::to_string(fifoWords) + " else 1]u32);\n"
             "const xgq@@PE@@ = @allocate_fifo(xgqb@@PE@@);\n";
    dataBytes += fifoWords * 4;
  }
  if (stgWords) {
    decls += "var xgsb@@PE@@ = @zeros([if (pe_id == @@PE@@) " +
             std::to_string(stgWords) + " else 1]u32);\n";
    code = "  const xgsf@@PE@@: [*]f32 = @ptrcast([*]f32, &xgsb@@PE@@);\n"
           "  const xgsi@@PE@@: [*]i32 = @ptrcast([*]i32, &xgsb@@PE@@);\n"
           "  const xgsl@@PE@@: [*]i64 = @ptrcast([*]i64, &xgsb@@PE@@);\n" +
           code;
    dataBytes += stgWords * 4;
  }

  // Module-scope buffers: full size on this PE, one element elsewhere.
  for (size_t k = 0; k < bufs.size(); ++k) {
    if ((int)k == outBuf)
      continue;
    decls += "var " + bufName(k) + " = @zeros([if (pe_id == @@PE@@) " +
             std::to_string(bufs[k].cap) + " else 1]" +
             cslTy(bufs[k].word) + ");\n";
    dataBytes += bufs[k].cap * elemBytes(bufs[k].word);
  }
  dataBytes += outT.n * elemBytes(outT.et);
  return true;
}

} // namespace

/// JAX serializes most chlo ops (erf, sinh, top_k, ...) as a
/// `stablehlo.composite` for a plugin. One the generic lowering implements
/// itself becomes that chlo op again (its `composite_attributes`, e.g.
/// top_k's k, become the op's attributes); any other is replaced by the
/// body of its decomposition function, plain StableHLO, so both lowerings
/// see only ops they know or reject by name. `func.call`s are inlined the
/// same way. Nested ones are expanded too (16 levels); a callee that is
/// missing or not a one-block function is an error.
mlir::LogicalResult inlineComposites(mlir::ModuleOp module) {
  for (int round = 0; round < 16; ++round) {
    llvm::SmallVector<mlir::Operation *> comps;
    module.walk([&](mlir::Operation *op) {
      if (op->getName().getStringRef() == "stablehlo.composite" ||
          mlir::isa<mlir::func::CallOp>(op))
        comps.push_back(op);
    });
    if (comps.empty())
      break;
    for (mlir::Operation *op : comps) {
      auto prop = [&](llvm::StringRef k) -> mlir::Attribute {
        if (mlir::Attribute a = op->getAttr(k))
          return a;
        if (auto d = mlir::dyn_cast_or_null<mlir::DictionaryAttr>(
                op->getPropertiesAsAttribute()))
          return d.get(k);
        return {};
      };
      auto name = mlir::dyn_cast_or_null<mlir::StringAttr>(prop("name"));
      if (name && (isChloElementwise(name.getValue()) ||
                   name.getValue() == "chlo.top_k")) {
        mlir::OperationState st(op->getLoc(), name.getValue());
        st.addOperands(op->getOperands());
        st.addTypes(op->getResultTypes());
        if (auto ca = mlir::dyn_cast_or_null<mlir::DictionaryAttr>(
                prop("composite_attributes")))
          for (mlir::NamedAttribute na : ca)
            st.addAttribute(na.getName(), na.getValue());
        mlir::OpBuilder b(op);
        mlir::Operation *chlo = b.create(st);
        op->replaceAllUsesWith(chlo->getResults());
        op->erase();
        continue;
      }
      // A func.call is inlined the same way (MLIR's inliner would not inline
      // a body holding chlo ops, an unregistered dialect).
      auto call = mlir::dyn_cast<mlir::func::CallOp>(op);
      mlir::Attribute a = call ? (mlir::Attribute)call.getCalleeAttr()
                               : prop("decomposition");
      auto sym = mlir::dyn_cast_or_null<mlir::FlatSymbolRefAttr>(a);
      auto fn = sym ? module.lookupSymbol<mlir::func::FuncOp>(sym.getAttr())
                    : mlir::func::FuncOp();
      if (!fn || !fn.getBody().hasOneBlock() ||
          fn.getNumArguments() != op->getNumOperands())
        return op->emitError("--stablehlo-to-fabric: ")
               << op->getName() << " without a usable callee / decomposition "
               << "function";
      mlir::Block &blk = fn.getBody().front();
      mlir::IRMapping map;
      for (unsigned k = 0; k < op->getNumOperands(); ++k)
        map.map(blk.getArgument(k), op->getOperand(k));
      mlir::OpBuilder b(op);
      for (mlir::Operation &inner : blk.without_terminator())
        b.clone(inner, map);
      mlir::Operation *ret = blk.getTerminator();
      if (ret->getNumOperands() != op->getNumResults())
        return op->emitError("--stablehlo-to-fabric: ")
               << op->getName() << " result count differs from its callee";
      for (unsigned k = 0; k < op->getNumResults(); ++k)
        op->getResult(k).replaceAllUsesWith(
            map.lookupOrDefault(ret->getOperand(k)));
      op->erase();
    }
  }
  // Decomposition functions nothing refers to any more.
  llvm::SmallVector<mlir::func::FuncOp> dead;
  for (auto fn : module.getOps<mlir::func::FuncOp>())
    if (fn.isPrivate() && mlir::SymbolTable::symbolKnownUseEmpty(fn, module))
      dead.push_back(fn);
  for (auto fn : dead)
    fn.erase();
  return mlir::success();
}

mlir::LogicalResult lowerGeneric(mlir::ModuleOp module,
                                 mlir::func::FuncOp entry, int64_t fabW,
                                 int64_t fabH, std::string &err) {
  namespace fab = cerebrashlo::fabric;
  mlir::MLIRContext *ctx = module.getContext();
  if (entry.getBlocks().size() != 1) {
    err = "entry function must have exactly one block";
    return mlir::failure();
  }
  mlir::Block &body = entry.getBlocks().front();
  auto ret = mlir::dyn_cast<mlir::func::ReturnOp>(body.getTerminator());
  if (!ret || ret.getNumOperands() == 0) {
    err = "entry function must return at least one tensor";
    return mlir::failure();
  }

  ProgramState ps;
  ps.numArgs = entry.getNumArguments();
  // Validate every argument type up front (an unused argument still has to
  // be a type the plugin can stage).
  std::vector<std::pair<ET, std::vector<int64_t>>> argMeta;
  std::vector<std::string> argDtype;
  for (mlir::BlockArgument ba : body.getArguments()) {
    auto rt = mlir::dyn_cast<mlir::RankedTensorType>(ba.getType());
    std::optional<ET> e = rt ? etOf(rt.getElementType()) : std::nullopt;
    if (!rt || !rt.hasStaticShape() || !e) {
      err = "argument element type " +
            (rt ? typeStr(rt.getElementType()) : typeStr(ba.getType())) +
            " is not supported (argument " +
            std::to_string(ba.getArgNumber()) + ": " + typeStr(ba.getType()) +
            "; the generic lowering takes static-shape tensors of " +
            kSupportedTypes + ")";
      return mlir::failure();
    }
    argMeta.push_back({*e, {rt.getShape().begin(), rt.getShape().end()}});
    argDtype.push_back(hostDtype(rt.getElementType()));
  }


  // Each result's region: on one PE when it fits (§3.4), otherwise split
  // across an SPMD group of ranks (§3.5) — the smallest group, from the
  // sizes below, whose ranks each fit.
  // CEREBRASSTABLEHLO_SPMD_RANKS=<n> runs every result on n ranks instead
  // (tests); CEREBRASSTABLEHLO_SPMD_MAX_RANKS caps the search (384).
  int forced = 0, maxRanks = 384;
  if (const char *f = std::getenv("CEREBRASSTABLEHLO_SPMD_RANKS"))
    forced = std::atoi(f);
  if (const char *f = std::getenv("CEREBRASSTABLEHLO_SPMD_MAX_RANKS"))
    maxRanks = std::atoi(f);
  const char *mode = std::getenv("CEREBRASSTABLEHLO_PE_MEMORY_CHECK");
  bool linkMode = mode && std::string(mode) == "link";
  auto kb = [](int64_t b) { return std::to_string((b + 1023) / 1024); };
  // Each region: the result indices it computes (one for a single PE).
  struct Region {
    std::unique_ptr<PeGen> pg;
    std::vector<unsigned> res;
  };
  std::vector<Region> regions;
  unsigned nres = ret.getNumOperands();
  auto bounds = [&](const PeGen &pg, const std::vector<unsigned> &idx,
                    int64_t &lo, int64_t &hi, int64_t &helpers) {
    helpers = helperBytes(pg.code);
    lo = pg.dataBytes + kPeMinOverhead;
    hi = pg.grp > 1
             ? pg.dataBytes + kPeGroupBaseBytes +
                   pg.codeLines() * kPeGroupBytesPerLine + helpers
             : pg.dataBytes + kPeBaseBytes + pg.codeLines() * kPeBytesPerLine +
                   helpers + pg.extraCodeBytes();
    // CEREBRASSTABLEHLO_GENERIC_DUMP=<file>: append every PE's region and
    // its size estimate (written before the budget checks, so a region that
    // does not fit can still be inspected).
    if (const char *dump = std::getenv("CEREBRASSTABLEHLO_GENERIC_DUMP")) {
      std::error_code ec;
      llvm::raw_fd_ostream os(dump, ec, llvm::sys::fs::OF_Append);
      if (!ec) {
        os << "// ===== result";
        for (unsigned i : idx)
          os << " " << i;
        os << (pg.grp > 1 ? " on " + std::to_string(pg.grp) + " ranks"
                          : std::string())
           << ": " << pg.dataBytes << " data bytes, " << pg.codeLines()
           << " code lines, " << helpers << " helper bytes, " << lo << ".."
           << hi << " PE bytes (links up to " << kPeLinkEnd << ")\n"
           << pg.decls << pg.code;
      }
    }
  };
  std::vector<int> cands;
  if (forced >= 2)
    cands.push_back(forced);
  else
    for (int p : {2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256,
                  384, 512})
      if (p <= maxRanks)
        cands.push_back(p);
  // CEREBRASSTABLEHLO_SPMD_LINK_TRY selects which link candidate each
  // link-decided group uses. A single integer k keeps the legacy meaning
  // (every group picks its k-th candidate); a comma-separated list
  // "k0,k1,..." gives per-group picks — the i-th link-decided group (in
  // search order) uses element i, groups beyond the list repeat the last
  // element — so a retry can move only the group cslc refused instead of
  // moving every group at once (KNOWN_ISSUES §1).
  // These live in the enclosing scope (not function-local statics inside
  // searchGroup) so they reset for each translation pass but persist across
  // searchGroup calls within one pass. Function-local statics would leak
  // the counter and the cached env value across separate translations in
  // one process (e.g. multiple PJRT compile requests).
  const std::vector<int> linkPicks = [] {
    std::vector<int> v;
    if (const char *t = std::getenv("CEREBRASSTABLEHLO_SPMD_LINK_TRY")) {
      std::string s(t);
      size_t start = 0;
      while (true) {
        size_t comma = s.find(',', start);
        v.push_back(std::max(0, std::atoi(s.c_str() + start)));
        if (comma == std::string::npos) break;
        start = comma + 1;
      }
    }
    return v;
  }();
  unsigned linkGroupCounter = 0;  // link-decided groups seen this pass
  // The smallest group computing results `idx` whose ranks each fit; null
  // (and why in `spErr`) when none does.
  auto searchGroup = [&](const std::vector<unsigned> &idx,
                         std::string &spErr) -> std::unique_ptr<PeGen> {
    // Under the link check (the simulator backend), should no group fit for
    // sure: the candidates whose lower bound fits, by upper bound, cslc's
    // link deciding. CEREBRASSTABLEHLO_SPMD_LINK_TRY=k takes the k-th (the
    // plugin retries with the next one when a link runs out of memory).
    struct LinkCand {
      int64_t hi, lo;
      int P;
      int64_t rw;
    };
    std::vector<LinkCand> linkCands;
    std::vector<mlir::Value> extra;
    for (size_t k = 1; k < idx.size(); ++k)
      extra.push_back(ret.getOperand(idx[k]));
    // Per group size, values up to 1024 words are replicated first; when
    // the ranks do not fit, smaller thresholds (256, 128, 64) split more of
    // them (more rotations and code, less data).
    // CEREBRASSTABLEHLO_SPMD_REP_WORDS fixes it.
    std::vector<int64_t> reps{0};
    if (!std::getenv("CEREBRASSTABLEHLO_SPMD_REP_WORDS"))
      reps = {0, 256, 128, 64};
    struct RepReset {
      ~RepReset() { gRepWords = 0; }
    } repReset;
    for (int P : cands)
    for (int64_t rw : reps) {
      gRepWords = rw;
      auto q = std::make_unique<PeGen>(ps, P);
      std::string qe;
      if (!q->run(body, ret.getOperand(idx[0]), qe, extra)) {
        spErr = qe;
        continue;
      }
      int64_t qlo, qhi, qh;
      bounds(*q, idx, qlo, qhi, qh);
      if (qhi <= kPeLinkEnd ||
          (forced >= 2 && (linkMode ? qlo : qhi) <= kPeLinkEnd)) {
        if (qhi > kPeLinkEnd)
          llvm::errs() << "note: --stablehlo-to-fabric: result " << idx[0]
                       << " needs " << qlo << " to " << qhi
                       << " bytes on each of " << P
                       << " ranks; cslc's link decides\n";
        return q;
      }
      spErr = "on " + std::to_string(P) + " ranks each needs " + kb(qlo) +
              " to " + kb(qhi) + " KB";
      if (linkMode && forced < 2 && qlo <= kPeLinkEnd)
        linkCands.push_back({qhi, qlo, P, rw});
    }
    std::stable_sort(linkCands.begin(), linkCands.end(),
                     [](const LinkCand &a, const LinkCand &b) {
                       return a.hi < b.hi;
                     });
    // CEREBRASSTABLEHLO_SPMD_LINK_TRY selects which link candidate each
    // link-decided group uses (parsed in the enclosing scope; see there).
    // linkGroupCounter counts only groups that actually selected a
    // candidate — a failed search (pick >= linkCands.size()) must not
    // advance it, or the next group would skip a link pick.
    size_t pick = 0;
    if (!linkPicks.empty()) {
      if (linkPicks.size() == 1)
        pick = (size_t)linkPicks[0];  // legacy: every group picks k
      else
        pick = (size_t)linkPicks[std::min(linkGroupCounter,
                                         (unsigned)linkPicks.size() - 1)];
    }
    if (pick >= linkCands.size()) {
      if (!linkCands.empty())
        spErr = "link group " + std::to_string(linkGroupCounter) + ": none of the " +
                std::to_string(linkCands.size()) +
                " group sizes left to cslc's link fits (pick " +
                std::to_string(pick) + ")";
      return nullptr;
    }
    // Only count this group after a candidate is confirmed selected.
    unsigned thisGroup = linkGroupCounter++;
    const LinkCand &c = linkCands[pick];
    gRepWords = c.rw;
    auto q = std::make_unique<PeGen>(ps, c.P);
    std::string qe;
    if (!q->run(body, ret.getOperand(idx[0]), qe, extra)) {
      spErr = qe;
      return nullptr;
    }
    llvm::errs() << "note: --stablehlo-to-fabric: result " << idx[0]
                 << " needs " << c.lo << " to " << c.hi << " bytes on each of "
                 << c.P << " ranks; cslc's link decides (candidate "
                 << pick + 1 << " of " << linkCands.size() << ", link group "
                 << thisGroup << ")\n";
    return q;
  };

  // One PE per result where it fits (§3.4); the others need a group.
  std::vector<std::unique_ptr<PeGen>> singles(nres);
  std::vector<int64_t> los(nres, 0), his(nres, 0);
  std::vector<unsigned> need;
  for (unsigned i = 0; i < nres; ++i) {
    if (forced >= 2) {
      need.push_back(i);
      continue;
    }
    std::string e;
    singles[i] = std::make_unique<PeGen>(ps);
    if (!singles[i]->run(body, ret.getOperand(i), e)) {
      err = e;
      return mlir::failure();
    }
    int64_t h;
    bounds(*singles[i], {i}, los[i], his[i], h);
    if (his[i] > kPeLinkEnd && !cands.empty())
      need.push_back(i);
  }
  // Results that need a group share one when it fits: their cones mostly
  // overlap (the same loop, the same gathered cache), and one group runs
  // the shared part once.
  // Results are clustered when their cones share a big value (more than
  // the replication threshold, so it would be stored split) or a loop /
  // branch; results with disjoint cones keep their own, smaller, groups.
  if (need.size() >= 2) {
    std::vector<llvm::DenseSet<mlir::Operation *>> cones(need.size());
    for (size_t k = 0; k < need.size(); ++k) {
      std::vector<mlir::Value> work{ret.getOperand(need[k])};
      while (!work.empty()) {
        mlir::Value v = work.back();
        work.pop_back();
        mlir::Operation *def = v.getDefiningOp();
        if (!def || !cones[k].insert(def).second)
          continue;
        forEachUse(def, [&](mlir::Value o) { work.push_back(o); });
      }
    }
    auto shared = [&](mlir::Operation *op) {
      if (op->getNumRegions() > 0)
        return true;
      for (mlir::Value r : op->getResults())
        if (auto rt = mlir::dyn_cast<mlir::RankedTensorType>(r.getType()))
          if (rt.hasStaticShape() && rt.getNumElements() > repMaxWords())
            return true;
      return false;
    };
    std::vector<size_t> root(need.size());
    for (size_t k = 0; k < need.size(); ++k)
      root[k] = k;
    std::function<size_t(size_t)> find = [&](size_t k) {
      return root[k] == k ? k : root[k] = find(root[k]);
    };
    for (size_t a = 0; a < need.size(); ++a)
      for (size_t c = a + 1; c < need.size(); ++c)
        for (mlir::Operation *op : cones[a])
          if (cones[c].contains(op) && shared(op)) {
            root[find(c)] = find(a);
            break;
          }
    std::vector<unsigned> rest;
    std::map<size_t, std::vector<unsigned>> clusters;
    for (size_t k = 0; k < need.size(); ++k)
      clusters[find(k)].push_back(need[k]);
    for (auto &kv : clusters) {
      std::string spErr;
      std::unique_ptr<PeGen> g;
      if (kv.second.size() >= 2)
        g = searchGroup(kv.second, spErr);
      if (g)
        regions.push_back({std::move(g), kv.second});
      else
        rest.insert(rest.end(), kv.second.begin(), kv.second.end());
    }
    std::sort(rest.begin(), rest.end());
    need = rest;
  }
  for (unsigned i : need) {
    std::string spErr;
    if (auto g = searchGroup({i}, spErr)) {
      regions.push_back({std::move(g), {i}});
      continue;
    }
    if (forced >= 2) {
      err = "result " + std::to_string(i) + " on an SPMD group of " +
            std::to_string(forced) + " ranks: " + spErr;
      return mlir::failure();
    }
    std::string why = " Split across an SPMD group of up to " +
                      std::to_string(cands.back()) + " ranks: " + spErr;
    int64_t lo = los[i], hi = his[i];
    PeGen &single = *singles[i];
    std::string sizes = kb(single.dataBytes) + " KB of buffers and " +
                        kb(hi - single.dataBytes) +
                        " KB of code and runtime at most";
    const char *how = "; the PE has 48 KB, 47 KB of it before the task "
                      "table)";
    if (lo > kPeLinkEnd) {
      err = "result " + std::to_string(i) + " needs at least " + kb(lo) +
            " KB on one PE (" + kb(single.dataBytes) + " KB of buffers" +
            how + "." + why;
      return mlir::failure();
    }
    if (!linkMode) {
      err = "result " + std::to_string(i) + " may not fit on one PE (" +
            kb(lo) + " to " + kb(hi) + " KB: " + sizes + how +
            ". CEREBRASSTABLEHLO_PE_MEMORY_CHECK=link lets cslc's link "
            "decide." + why;
      return mlir::failure();
    }
    llvm::errs() << "note: --stablehlo-to-fabric: result " << i << " needs "
                 << lo << " to " << hi << " bytes on one PE (it links up to "
                 << kPeLinkEnd << "); cslc's link decides\n";
    regions.push_back({std::move(singles[i]), {i}});
  }
  for (unsigned i = 0; i < nres; ++i)
    if (singles[i] && his[i] <= kPeLinkEnd)
      regions.push_back({std::move(singles[i]), {i}});
  // Regions without SPMD groups keep the single-PE error messages above
  // for results over the bounds (cands empty: groups off).
  for (unsigned i = 0; i < nres; ++i)
    if (singles[i] && his[i] > kPeLinkEnd && cands.empty()) {
      int64_t lo = los[i], hi = his[i];
      PeGen &single = *singles[i];
      std::string sizes = kb(single.dataBytes) + " KB of buffers and " +
                          kb(hi - single.dataBytes) +
                          " KB of code and runtime at most";
      const char *how = "; the PE has 48 KB, 47 KB of it before the task "
                        "table)";
      if (lo > kPeLinkEnd) {
        err = "result " + std::to_string(i) + " needs at least " + kb(lo) +
              " KB on one PE (" + kb(single.dataBytes) + " KB of buffers" +
              how;
        return mlir::failure();
      }
      if (!linkMode) {
        err = "result " + std::to_string(i) + " may not fit on one PE (" +
              kb(lo) + " to " + kb(hi) + " KB: " + sizes + how +
              ". CEREBRASSTABLEHLO_PE_MEMORY_CHECK=link lets cslc's link "
              "decide";
        return mlir::failure();
      }
      llvm::errs() << "note: --stablehlo-to-fabric: result " << i
                   << " needs " << lo << " to " << hi
                   << " bytes on one PE (it links up to " << kPeLinkEnd
                   << "); cslc's link decides\n";
      regions.push_back({std::move(singles[i]), {i}});
    }
  std::sort(regions.begin(), regions.end(),
            [](const Region &a, const Region &b) { return a.res[0] < b.res[0]; });
  // The dump's last word on each region: the candidate kept (the search
  // above dumps every one it tried).
  if (const char *dump = std::getenv("CEREBRASSTABLEHLO_GENERIC_DUMP")) {
    std::error_code ec;
    llvm::raw_fd_ostream os(dump, ec, llvm::sys::fs::OF_Append);
    for (const Region &reg : regions) {
      int64_t lo, hi, h;
      const PeGen &pg = *reg.pg;
      h = helperBytes(pg.code);
      lo = pg.dataBytes + kPeMinOverhead;
      hi = pg.grp > 1 ? pg.dataBytes + kPeGroupBaseBytes +
                            pg.codeLines() * kPeGroupBytesPerLine + h
                      : pg.dataBytes + kPeBaseBytes +
                            pg.codeLines() * kPeBytesPerLine + h +
                            pg.extraCodeBytes();
      if (!ec) {
        os << "// ===== kept result";
        for (unsigned i : reg.res)
          os << " " << i;
        os << " on " << pg.grp << " ranks: " << pg.dataBytes
           << " data bytes, " << pg.codeLines() << " code lines, " << h
           << " helper bytes, " << lo << ".." << hi << " PE bytes\n";
      }
    }
  }

  gWideIdx = false;

  mlir::OpBuilder b(ctx);
  b.setInsertionPointToStart(module.getBody());
  mlir::Location loc = entry.getLoc();
  auto program =
      fab::ProgramOp::create(b, loc, b.getDenseI64ArrayAttr({fabW, fabH}));
  program->setAttr("num_jax_inputs", b.getI64IntegerAttr(ps.numArgs));
  program->setAttr("csl_prelude", b.getStringAttr(kPrelude));
  auto ioDict = [&](llvm::StringRef dtype, llvm::ArrayRef<int64_t> shape) {
    mlir::NamedAttrList nas;
    nas.append("dtype", b.getStringAttr(dtype));
    nas.append("shape", b.getDenseI64ArrayAttr(shape));
    return b.getDictionaryAttr(nas);
  };
  {
    llvm::SmallVector<mlir::Attribute> ins, outs;
    for (size_t k = 0; k < argMeta.size(); ++k)
      ins.push_back(ioDict(argDtype[k], argMeta[k].second));
    for (unsigned i = 0; i < nres; ++i)
      outs.push_back(ioDict(
          hostDtype(mlir::cast<mlir::RankedTensorType>(
                        ret.getOperand(i).getType())
                        .getElementType()),
          mlir::cast<mlir::RankedTensorType>(ret.getOperand(i).getType())
              .getShape()));
    program->setAttr("jax_inputs", b.getArrayAttr(ins));
    program->setAttr("jax_outputs", b.getArrayAttr(outs));
  }
  if (!ps.captures.empty()) {
    llvm::SmallVector<mlir::Attribute> caps;
    for (const Capture &c : ps.captures) {
      mlir::NamedAttrList nas;
      nas.append("idx", b.getI64IntegerAttr(c.idx));
      nas.append("value", c.value);
      caps.push_back(b.getDictionaryAttr(nas));
    }
    program->setAttr("captured_constants", b.getArrayAttr(caps));
  }

  auto hostEt = [&](unsigned idx) -> ET {
    if (idx < ps.numArgs)
      return argMeta[idx].first;
    for (const Capture &c : ps.captures)
      if (c.idx == idx)
        return c.t.et;
    return ET::F32;
  };
  auto hostN = [&](unsigned idx) -> int64_t {
    int64_t n = 1;
    if (idx < ps.numArgs) {
      for (int64_t d : argMeta[idx].second)
        n *= d;
      return n * elemWords(argMeta[idx].first);
    }
    for (const Capture &c : ps.captures)
      if (c.idx == idx)
        return c.t.n * elemWords(c.t.et);
    return 1;
  };

  b.setInsertionPointToStart(&program.getBody().emplaceBlock());
  for (Region &reg : regions) {
    PeGen &pg = *reg.pg;
    auto rect = fab::RectOp::create(b, loc, mlir::TypeRange{},
                                      b.getDenseI64ArrayAttr({1, 1}),
                                      mlir::DenseI64ArrayAttr{});
    mlir::OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(&rect.getBody().emplaceBlock());
    llvm::SmallVector<mlir::Value> operands;
    // An SPMD group: how each host input and the result are split across
    // its ranks (the composer's manifest; the host slices and assembles).
    auto spmdDict = [&](const TT &g, const Plc &p) {
      mlir::NamedAttrList nas;
      nas.append("shape", b.getDenseI64ArrayAttr(g.shape));
      llvm::SmallVector<int64_t> dims, blocks, counts;
      for (const Plc::Dg &d : p.dg) {
        dims.push_back(d.dim < 0 ? -1 : d.dim);
        blocks.push_back(d.blk);
        counts.push_back(d.cnt);
      }
      nas.append("dims", b.getDenseI64ArrayAttr(dims));
      nas.append("blocks", b.getDenseI64ArrayAttr(blocks));
      nas.append("counts", b.getDenseI64ArrayAttr(counts));
      nas.append("words", b.getI64IntegerAttr(elemWords(g.et)));
      return b.getDictionaryAttr(nas);
    };
    llvm::SmallVector<mlir::Attribute> spIn;
    for (unsigned idx : pg.operandIdx) {
      mlir::Type elt = hostEt(idx) == ET::F32 ? (mlir::Type)b.getF32Type()
                                              : (mlir::Type)b.getI32Type();
      int64_t words = hostN(idx);
      if (pg.grp > 1) {
        const TT &g = pg.inGT[idx];
        const Plc &p = pg.inPlc[idx];
        int64_t n = 1;
        for (size_t d = 0; d < g.shape.size(); ++d) {
          int64_t e = g.shape[d];
          for (const Plc::Dg &x : p.dg)
            if (x.dim == (int64_t)d)
              e = std::min(e, x.blk);
          n *= e;
        }
        words = n * elemWords(g.et);
        spIn.push_back(spmdDict(g, p));
      }
      auto dt = fab::DTensorType::get(ctx, elt, {words}, {});
      operands.push_back(
          fab::DistOp::create(b, loc, dt, "in" + std::to_string(idx)));
    }
    // An i64 result leaves as two 32-bit words per element.
    auto resType = [&](const TT &t) -> mlir::Type {
      mlir::Type relt = t.et == ET::F32 ? (mlir::Type)b.getF32Type()
                                        : (mlir::Type)b.getI32Type();
      return fab::DTensorType::get(ctx, relt, {t.n * elemWords(t.et)}, {});
    };
    // Result 0 leaves through the stage output (Cout); further results of
    // an SPMD group shared by several results through their own arrays,
    // named in `csl_outs` for the composer to export.
    llvm::SmallVector<mlir::Type> resTys{resType(pg.outT)};
    for (const TT &t : pg.extraT)
      resTys.push_back(resType(t));
    auto kernel = fab::KernelOp::create(b,
        loc, mlir::TypeRange(resTys), mlir::SymbolRefAttr::get(ctx, "fused"),
        operands);
    kernel->setAttr("csl_decls", b.getStringAttr(pg.decls));
    kernel->setAttr("csl_body", b.getStringAttr(pg.code));
    if (pg.grp > 1) {
      kernel->setAttr("spmd_ranks", b.getI64IntegerAttr(pg.grp));
      kernel->setAttr("spmd_in", b.getArrayAttr(spIn));
      kernel->setAttr("spmd_out", spmdDict(pg.outGT, pg.outPlc));
      if (!pg.extraT.empty()) {
        llvm::SmallVector<mlir::Attribute> outs, syms;
        for (size_t k = 0; k < pg.extraT.size(); ++k) {
          Plc p = pg.extraPlc[k];
          p.norm();
          outs.push_back(spmdDict(pg.extraGT[k], p));
          syms.push_back(
              b.getStringAttr("xout@@PE@@_" + std::to_string(k + 1)));
        }
        kernel->setAttr("spmd_outs", b.getArrayAttr(outs));
        kernel->setAttr("csl_outs", b.getArrayAttr(syms));
      }
    }
    for (size_t k = 0; k < reg.res.size(); ++k)
      fab::CollectOp::create(b, loc, "out" + std::to_string(reg.res[k]),
                             kernel.getResult(k));
    fab::YieldOp::create(b, loc);
  }
  return mlir::success();
}

} // namespace stablehloimport
} // namespace cerebrasstablehlo
