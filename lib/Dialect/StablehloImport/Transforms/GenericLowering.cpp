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
#include <optional>
#include <string>
#include <vector>

namespace cerebrasstablehlo {
namespace stablehloimport {

namespace {

/// Data budget of one PE for the buffers a region allocates (inputs, scratch,
/// result). The WSE PE has 48 KB of SRAM shared with code and the memcpy
/// runtime; a region whose working set exceeds this is a typed error rather
/// than a link failure deep inside cslc.
constexpr int64_t kPeDataBudgetBytes = 40 * 1024;
/// The whole PE: 48 KB holds the region's code and data, the prelude, the
/// memcpy runtime and the task table. Code is estimated per CSL line
/// (PeGen::codeLines; measured ~30 bytes/line on WSE-3 plus ~1.3 KB of
/// helpers), runtime state at ~1.7 KB.
constexpr int64_t kPeSramBytes = 48 * 1024;
constexpr int64_t kCodeBytesPerLine = 30;
constexpr int64_t kPeFixedBytes = 3 * 1024;

enum class ET { F32, I32, I1 };

/// f64 is computed as f32 (DESIGN.md §3.4, "f64 on the wafer"): the PE has no
/// double-precision arithmetic. An f64 tensor lives on the device as f32
/// words; the host side (jax_meta.json dtype "f64") narrows inputs to the
/// nearest f32 and widens results. CEREBRASSTABLEHLO_F64=error turns the
/// rule off: f64 is then a typed error like any unsupported element type.
bool f64AsF32() {
  const char *e = std::getenv("CEREBRASSTABLEHLO_F64");
  return !(e && std::string(e) == "error");
}

/// Narrow element types (DESIGN.md §3.4, "Narrow types"): computed in the
/// device word of their family and rounded back after every op that makes
/// new values. bf16, f8E4M3FN and f4E2M1FN live in f32 words holding values
/// the type can represent exactly; i8 / ui8 in i32 words holding the value
/// sign- / zero-extended.
enum class NK { None, BF16, F8E4M3FN, F4E2M1FN, I8, U8 };

NK nkOf(mlir::Type t) {
  if (t.isBF16())
    return NK::BF16;
  if (mlir::isa<mlir::Float8E4M3FNType>(t))
    return NK::F8E4M3FN;
  if (mlir::isa<mlir::Float4E2M1FNType>(t))
    return NK::F4E2M1FN;
  if (auto it = mlir::dyn_cast<mlir::IntegerType>(t))
    if (it.getWidth() == 8)
      return it.isUnsigned() ? NK::U8 : NK::I8;
  return NK::None;
}

std::optional<ET> etOf(mlir::Type t) {
  if (t.isF32() || (t.isF64() && f64AsF32()))
    return ET::F32;
  if (t.isInteger(32))
    return ET::I32;
  if (t.isInteger(1))
    return ET::I1;
  switch (nkOf(t)) {
  case NK::BF16:
  case NK::F8E4M3FN:
  case NK::F4E2M1FN:
    return ET::F32;
  case NK::I8:
  case NK::U8:
    return ET::I32;
  case NK::None:
    break;
  }
  return std::nullopt;
}

const char *cslTy(ET e) { return e == ET::F32 ? "f32" : "i32"; }
/// The host-visible dtype of a supported element type (jax_meta.json).
std::string hostDtype(mlir::Type t) {
  if (t.isF64())
    return "f64";
  if (t.isF32())
    return "f32";
  switch (nkOf(t)) {
  case NK::BF16:
    return "bf16";
  case NK::F8E4M3FN:
    return "f8e4m3fn";
  case NK::F4E2M1FN:
    return "f4e2m1fn";
  case NK::I8:
    return "i8";
  case NK::U8:
    return "u8";
  case NK::None:
    break;
  }
  return t.isInteger(1) ? "pred" : "i32";
}

/// The scalar expression rounding `x` (a device word) to the narrow type:
/// round-to-nearest-even for the floats (f8E4M3FN, which has no infinity,
/// gives NaN past 448, as XLA's convert does), two's-complement wrap for the
/// integers. Empty when the type has no rounding the device implements.
std::string snapExpr(NK k, const std::string &x) {
  switch (k) {
  case NK::BF16:
    return "sh_rbf16(" + x + ")";
  case NK::F8E4M3FN:
    return "sh_rf8e4m3(" + x + ")";
  case NK::I8:
    return "sh_wrapi8(" + x + ")";
  case NK::U8:
    return "(" + x + " & 0xff)";
  case NK::F4E2M1FN:
  case NK::None:
    break;
  }
  return "";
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
};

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

/// Loop header over [0, n). Indices are i16 — the PE's native integer
/// width; every buffer fits the per-PE budget, far below 2^15 elements
/// (PeGen::fits checks). The trip count is offset by `sh_z` — an exported
/// zero the compiler cannot see through — so cslc's LLVM does not fully
/// unroll small constant-count loops: unrolled loop nests overflow the PE's
/// 48 KB of SRAM long before the data does.
std::string forRange(int64_t n) {
  return "for (@range(i16, " + std::to_string(n) + " + sh_z))";
}

/// A store target inside a loop. The index is or-ed with `sh_z` so a pure
/// copy loop is never recognized as a memcpy: LLVM's memcpy forwarding
/// turns a copy A -> B followed by B -> A into a `memmove`, which the PE
/// runtime does not provide (link error).
std::string sto(const std::string &arr, const std::string &idx) {
  if (idx == "0")
    return arr + "[0]";
  return arr + "[(" + idx + ") | sh_z]";
}

std::string zeroOf(ET e) { return e == ET::F32 ? f32Lit(0.0f) : i32Lit(0); }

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

/// One scalar expression for an elementwise op. `a` are the operand
/// expressions, `aet` their element types, `ret` the result's.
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
  bool f = t == ET::F32, i = t == ET::I32, b = t == ET::I1;
  NK snk = op->getNumOperands()
               ? nkOf(mlir::getElementTypeOrSelf(op->getOperand(0).getType()))
               : NK::None;
  NK rnk = nkOf(mlir::getElementTypeOrSelf(op->getResult(0).getType()));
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
      n == "shift_right_arithmetic") {
    if (!arity(2))
      return false;
    if (n == "add")
      return f || i ? bin("+") : bin("|");
    if (n == "multiply")
      return f || i ? bin("*") : bin("&");
    if (n == "subtract") {
      if (b)
        return unsupported("on i1 is not supported");
      return bin("-");
    }
    if (n == "divide") {
      if (f)
        return bin("/");
      if (i)
        return call("sh_divi");
      return unsupported("on i1 is not supported");
    }
    if (n == "remainder") {
      if (f)
        return call("sh_fmodf");
      if (i)
        return call("sh_remi");
      return unsupported("on i1 is not supported");
    }
    if (n == "maximum") {
      if (f)
        return call("sh_maxf");
      if (b)
        return bin("|");
      out = "(if (" + a[0] + " > " + a[1] + ") " + a[0] + " else " + a[1] +
            ")";
      return true;
    }
    if (n == "minimum") {
      if (f)
        return call("sh_minf");
      if (b)
        return bin("&");
      out = "(if (" + a[0] + " < " + a[1] + ") " + a[0] + " else " + a[1] +
            ")";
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
      return unsupported("is only supported on i32");
    if (n == "shift_left")
      return call("sh_shli");
    if (n == "shift_right_logical") {
      // i8 lives sign-extended: shift its 8-bit pattern.
      if (snk == NK::I8) {
        out = "sh_shrli((" + a[0] + " & 0xff), " + a[1] + ")";
        return true;
      }
      return call("sh_shrli");
    }
    return call("sh_shrai");
  }

  if (n == "negate" || n == "abs" || n == "sign" || n == "not" ||
      n == "exponential" || n == "log" || n == "sqrt" || n == "rsqrt" ||
      n == "sine" || n == "cosine" || n == "tan" || n == "tanh" ||
      n == "logistic" || n == "exponential_minus_one" ||
      n == "log_plus_one" || n == "floor" || n == "ceil" ||
      n == "is_finite") {
    if (!arity(1))
      return false;
    const std::string &x = a[0];
    if (n == "not") {
      if (f)
        return unsupported("needs integer or boolean operands");
      out = b ? "(" + x + " ^ @as(i32, 1))" : "(~" + x + ")";
      return true;
    }
    if (n == "negate") {
      if (f)
        out = "(-" + x + ")";
      else if (i)
        out = "(@as(i32, 0) - " + x + ")";
      else
        return unsupported("on i1 is not supported");
      return true;
    }
    if (n == "abs") {
      if (f)
        return call("sh_absf");
      if (i)
        return call("sh_absi");
      return unsupported("on i1 is not supported");
    }
    if (n == "sign") {
      if (f)
        return call("sh_signf");
      if (i)
        return call("sh_signi");
      return unsupported("on i1 is not supported");
    }
    if (!f)
      return unsupported("needs a float operand");
    if (n == "exponential")
      return call("math.exp_f32");
    if (n == "log")
      return call("sh_logf");
    if (n == "sqrt")
      return call("math.sqrt_f32");
    if (n == "rsqrt") {
      out = "(" + f32Lit(1.0f) + " / math.sqrt_f32(" + x + "))";
      return true;
    }
    if (n == "sine")
      return call("math.sin_f32");
    if (n == "cosine")
      return call("math.cos_f32");
    if (n == "tan") {
      out = "(math.sin_f32(" + x + ") / math.cos_f32(" + x + "))";
      return true;
    }
    if (n == "tanh")
      return call("sh_tanhf");
    if (n == "logistic")
      return call("sh_logisticf");
    if (n == "exponential_minus_one")
      return call("sh_expm1f");
    if (n == "log_plus_one")
      return call("sh_log1pf");
    if (n == "floor")
      return call("math.floor_f32");
    if (n == "ceil")
      return call("math.ceil_f32");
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
    if (ct == "UNSIGNED" && i) {
      x = "@bitcast(u32, " + x + ")";
      y = "@bitcast(u32, " + y + ")";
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
    if (vt == ET::F32)
      out = "sh_minf(sh_maxf(" + a[1] + ", " + a[0] + "), " + a[2] + ")";
    else if (vt == ET::I32)
      out = "(if (" + a[1] + " < " + a[0] + ") " + a[0] + " else (if (" +
            a[1] + " > " + a[2] + ") " + a[2] + " else " + a[1] + "))";
    else
      return unsupported("on i1 is not supported");
    return true;
  }

  if (n == "convert") {
    if (!arity(1))
      return false;
    const std::string &x = a[0];
    if (t == ET::F32 && (rnk == NK::I8 || rnk == NK::U8)) {
      // Saturating, as XLA converts a float to an integer.
      out = rnk == NK::I8 ? "sh_f2isat(" + x + ", -128.0, 127.0)"
                          : "sh_f2isat(" + x + ", 0.0, 255.0)";
      return true;
    }
    if (t == ret) {
      out = x;
      return true;
    }
    if (t == ET::F32 && ret == ET::I32)
      out = "sh_f2i(" + x + ")";
    else if (t == ET::F32 && ret == ET::I1)
      out = "sh_b(sh_nef(" + x + ", " + f32Lit(0.0f) + "))";
    else if (ret == ET::F32)
      out = "@as(f32, " + x + ")";
    else if (t == ET::I32 && ret == ET::I1)
      out = "sh_b(" + x + " != 0)";
    else
      out = x; // i1 -> i32: already 0 / 1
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
    if (snk != NK::None || rnk != NK::None) {
      // f8E4M3FN <-> its byte; i8 <-> ui8 (the result is wrapped after).
      bool sByte = snk == NK::I8 || snk == NK::U8;
      bool rByte = rnk == NK::I8 || rnk == NK::U8;
      if (sByte && rnk == NK::F8E4M3FN)
        out = "sh_dec_e4m3(" + a[0] + ")";
      else if (snk == NK::F8E4M3FN && rByte)
        out = "sh_enc_e4m3(" + a[0] + ")";
      else if (sByte && rByte)
        out = a[0];
      else
        return unsupported("between these element types is not supported");
      return true;
    }
    if (t == ret)
      out = a[0];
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

bool isElementwise(llvm::StringRef name) {
  static const char *kNames[] = {
      "add", "subtract", "multiply", "divide", "remainder", "maximum",
      "minimum", "power", "atan2", "and", "or", "xor", "shift_left",
      "shift_right_logical", "shift_right_arithmetic", "negate", "abs",
      "sign", "not", "exponential", "log", "sqrt", "rsqrt", "sine",
      "cosine", "tan", "tanh", "logistic", "exponential_minus_one",
      "log_plus_one", "floor", "ceil", "is_finite", "compare", "select",
      "clamp", "convert", "bitcast_convert"};
  if (name == "chlo.lgamma" || name == "chlo.digamma" ||
      name == "chlo.polygamma")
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
struct PV {
  TT t;
  bool splat = false;
  std::string s; // splat: scalar expression
  std::string p; // buffer: array / pointer name
  int buf = -1;  // pool buffer backing it (-1: input or none)
  bool view = false;        // a strided view of `p`
  std::vector<int64_t> vst; // view: per-dimension strides
  int64_t voff = 0;         // view: element offset into `p`
};

bool isView(const PV &v) { return !v.splat && v.view; }
/// Logical strides of a value's elements in its array.
std::vector<int64_t> stridesOf(const std::vector<int64_t> &shape);
std::vector<int64_t> viewStrides(const PV &v) {
  return isView(v) ? v.vst : stridesOf(v.t.shape);
}
/// A view laid out exactly like a row-major buffer (possibly at an offset):
/// flat indexing still works.
bool isContiguous(const PV &v) {
  if (!isView(v))
    return true;
  auto rm = stridesOf(v.t.shape);
  for (size_t d = 0; d < rm.size(); ++d)
    if (v.t.shape[d] != 1 && v.vst[d] != rm[d])
      return false;
  return true;
}
/// The value is a plain buffer starting at element 0 of `p` (writable when
/// it owns `p`).
bool isPlain(const PV &v) { return !v.splat && !isView(v); }

/// A dense (non-splat) constant hoisted into a host input.
struct Capture {
  mlir::Operation *op;
  unsigned idx;
  TT t;
  mlir::Attribute value; // as the device's words (f64 narrowed to f32)
};

/// Program-wide state: inputs, captured constants.
struct ProgramState {
  unsigned numArgs = 0;
  std::vector<TT> argTypes;
  std::vector<Capture> captures;
  llvm::DenseMap<mlir::Operation *, unsigned> captureIdx;
};

/// Generates the CSL for one PE (one function result).
class PeGen {
public:
  PeGen(ProgramState &ps) : ps(ps) {}

  bool run(mlir::Block &body, mlir::Value result, std::string &err);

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
    bool isF;
    int64_t cap;
    int refs;
  };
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
    bool isF = et == ET::F32;
    int best = -1;
    for (int k = 0; k < (int)bufs.size(); ++k) {
      if (bufs[k].refs || bufs[k].isF != isF)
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
    if (best < 0) {
      bufs.push_back({isF, n, 0});
      best = (int)bufs.size() - 1;
    }
    bufs[best].cap = std::max(bufs[best].cap, n);
    bufs[best].refs = 1;
    return best;
  }
  void release(const PV &v) {
    if (v.buf >= 0 && bufs[v.buf].refs > 0)
      --bufs[v.buf].refs;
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
    if (!isView(v))
      return at(v, linear(iv, stridesOf(v.t.shape)));
    std::string l = linear(iv, v.vst);
    if (v.voff)
      l = l == "0" ? std::to_string(v.voff)
                   : l + " + " + std::to_string(v.voff);
    return v.p + "[" + l + "]";
  }
  static std::vector<std::string> zerosIdx(const PV &v) {
    return std::vector<std::string>(v.t.shape.size(), "0");
  }
  /// A view of `in` with logical type `t`.
  PV viewOf(const PV &in, const TT &t, std::vector<int64_t> vst,
            int64_t voff) {
    PV v;
    v.t = t;
    v.p = in.p;
    v.buf = in.buf;
    v.view = true;
    v.vst = std::move(vst);
    v.voff = voff;
    if (v.buf >= 0)
      ++bufs[v.buf].refs;
    return v;
  }
  /// Copy `src` (any kind) into the plain buffer `dst` (same element count).
  void copyAll(const PV &dst, const PV &src, const std::string &ind) {
    if (dst.t.n == 1) {
      code += ind + dst.p + "[0] = " + atv(src, zerosIdx(src)) + ";\n";
      return;
    }
    if (!isContiguous(src)) {
      auto rm = stridesOf(src.t.shape);
      nest(src.t.shape, ind,
           [&](const std::vector<std::string> &iv, const std::string &in2) {
             code += in2 + sto(dst.p, linear(iv, rm)) + " = " + atv(src, iv) +
                     ";\n";
           });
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
  void nest(const std::vector<int64_t> &shape, const std::string &ind,
            const std::function<void(const std::vector<std::string> &,
                                     const std::string &)> &inner) {
    std::vector<std::string> ivs;
    std::string cur = ind;
    int opened = 0;
    for (int64_t d : shape) {
      if (d == 1) {
        ivs.push_back("0");
        continue;
      }
      std::string iv = fresh("xi");
      code += cur + forRange(d) + " |" + iv +
              "| {\n";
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

  bool typeOf(mlir::Value v, TT &t) {
    auto rt = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
    if (!rt || !rt.hasStaticShape())
      return fail("value of type " + typeStr(v.getType()) +
                  " is not a static-shape ranked tensor");
    auto e = etOf(rt.getElementType());
    if (!e)
      return fail("element type " + typeStr(rt.getElementType()) +
                  " is not supported (the generic lowering handles f32, f64 "
                  "(computed in f32), bf16, f8E4M3FN, f4E2M1FN, i32, i8, ui8 "
                  "and i1)");
    t.et = *e;
    t.nk = nkOf(rt.getElementType());
    t.shape.assign(rt.getShape().begin(), rt.getShape().end());
    t.n = 1;
    for (int64_t d : t.shape)
      t.n *= d;
    if (t.n == 0)
      return fail("zero-element tensor " + typeStr(v.getType()) +
                  " is not supported");
    // Loop counters and flat indices are i16 (forRange).
    if (t.n > 32767)
      return fail("tensor " + typeStr(v.getType()) +
                  " has more elements than one PE can index (2^15 - 1); the "
                  "generic lowering keeps each result's computation on a "
                  "single PE");
    return true;
  }

  bool lowerOp(mlir::Operation *op, const std::string &ind,
               llvm::DenseSet<mlir::Value> &dying);
  bool regionScalar(mlir::Region &r, llvm::ArrayRef<std::string> args,
                    std::vector<std::string> &results, const std::string &ind);
  unsigned inputOperand(unsigned hostIdx, ET et, const std::string &ind,
                        std::string &ptr);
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
  bool lowerUnpackBitcast(mlir::Operation *op, const std::string &ind);
  bool snapResults(mlir::Operation *op, const std::string &ind);
  bool lowerConvolution(mlir::Operation *op, const std::string &ind);
  llvm::DenseMap<unsigned, std::string> inputPtr;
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
      } else if (rt.et == ET::I32 && rt.nk != NK::U8)
        expr = i32Lit(da.getSplatValue<llvm::APInt>().getSExtValue());
      else
        expr = i32Lit(da.getSplatValue<llvm::APInt>().getZExtValue());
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
      } else if (t.et == ET::I32 && t.nk != NK::U8)
        lit = i32Lit(da.getSplatValue<llvm::APInt>().getSExtValue());
      else
        lit = i32Lit(da.getSplatValue<llvm::APInt>().getZExtValue());
      vals[op->getResult(0)] = splatOf(t, lit, ind);
      return true;
    }
    auto it = ps.captureIdx.find(op);
    unsigned idx;
    if (it == ps.captureIdx.end()) {
      // The host writes the captured values as the device's 32-bit words:
      // an f64 constant is narrowed here (constF32), once.
      mlir::Attribute value = da;
      if (t.nk == NK::I8 || t.nk == NK::U8) {
        // Narrow integers: i32 words, sign- / zero-extended.
        std::vector<int32_t> is;
        is.reserve(t.n);
        for (const llvm::APInt &ap : da.getValues<llvm::APInt>())
          is.push_back((int32_t)(t.nk == NK::U8 ? ap.getZExtValue()
                                                : ap.getSExtValue()));
        auto it = mlir::RankedTensorType::get(
            da.getType().getShape(),
            mlir::IntegerType::get(op->getContext(), 32));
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
    dataBytes += t.n * 4;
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
    if (t.nk != NK::None && !exact && snapExpr(t.nk, "x").empty())
      return fail("'" + nm.str() + "' producing " +
                  typeStr(mlir::getElementTypeOrSelf(op->getResult(0))) +
                  " is not supported (f4E2M1FN values only come from a "
                  "bitcast_convert of bytes)");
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
    for (unsigned k = 0; k < op->getNumOperands(); ++k) {
      mlir::Value ov = op->getOperand(k);
      if (dying.contains(ov) && vals[ov].t.n == t.n && isPlain(vals[ov])) {
        release(vals[ov]);
        dying.erase(ov);
      }
    }
    PV r = newBuf(t);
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
           });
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
      code += ind + forRange(t.n) + " |xe| {\n" + ind + "  " +
              sto(r.p, "xe") + " = " + expr + ";\n" +
              ind + "}\n";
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
             x = x == "0" ? i32Lit(0) : "@as(i32, " + x + ")";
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
         });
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
         });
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
           });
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
    for (int64_t d : lc)
      cshape.push_back(l.t.shape[d]);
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
                });
           code += in2 + sto(r.p, linear(iv, ost)) + " = " + acc + ";\n";
         });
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
    for (int64_t d = 0; d < (int64_t)ishape.size(); ++d) {
      bool isRed = false;
      for (int64_t x : dims)
        isRed |= x == d;
      (isRed ? red : keep).push_back(d);
      (isRed ? rshape : kshape).push_back(ishape[d]);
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
                });
           for (unsigned k = 0; k < nres; ++k)
             code += in2 + sto(outs[k].p, linear(kv, ost)) + " = " +
                     accs[k] + ";\n";
         });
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
  bool input = src.buf < 0 && !src.p.empty();
  if (input)
    for (auto &kv : vals)
      if (kv.first != srcVal && !kv.second.splat && kv.second.p == src.p &&
          !deadVals.contains(kv.first))
        input = false;
  if (isPlain(src) && (pooled || input) && dying.contains(srcVal) &&
      uses == 1) {
    dying.erase(srcVal);
    PV r = src;
    r.t = t;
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
  if (idx.t.et != ET::I32)
    return fail("stablehlo.gather: start_indices must be i32");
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
    if (bshape[k] != ishape[idxDimOfBatch[k]])
      return fail("stablehlo.gather: batch extent mismatch");
  // Operand dims that carry a window offset, in order, pair with offset_dims.
  std::vector<int64_t> wdims;
  for (int64_t d = 0; d < orank; ++d)
    if (!contains(collapsed, d) && !contains(obd, d))
      wdims.push_back(d);
  if (wdims.size() != offDims.size())
    return fail("stablehlo.gather: offset rank mismatch");
  std::vector<int64_t> wshape;
  for (size_t k = 0; k < wdims.size(); ++k) {
    if (t.shape[offDims[k]] != sizes[wdims[k]])
      return fail("stablehlo.gather: offset extent mismatch");
    wshape.push_back(t.shape[offDims[k]]);
  }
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
           code += in2 + "var " + s + ": i16 = @as(i16, sh_clampi(" +
                   atv(idx, iterms) + ", " +
                   i32Lit(oshape[sim[k]] - sizes[sim[k]]) + "));\n";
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
              });
       });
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
  if (idx.t.et != ET::I32)
    return fail("stablehlo.scatter: scatter_indices must be i32");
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
           code += in2 + "var " + s + ": i32 = " +
                   atv(idx, iterms) + ";\n";
           start[sdod[k]] = "@as(i16, " + s + ")";
           // A window that does not fit inside the operand is skipped
           // whole (XLA's behaviour; the spec leaves it to the
           // implementation).
           valid += std::string(valid.empty() ? "" : " and ") + s +
                    " >= 0 and " + s + " <= " +
                    i32Lit(oshape[sdod[k]] - winSize[sdod[k]]);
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
                code += in4 + "const " + oi + ": i16 = " +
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
  }
  if ((int64_t)win.size() != rank)
    return fail(std::string(name) + ": window rank mismatch");
  std::vector<std::string> start(rank, "0");
  for (int64_t d = 0; d < rank; ++d) {
    if (win[d] > in.t.shape[d])
      return fail(std::string(name) + ": window larger than the operand");
    PV s = vals.lookup(op->getOperand(first + d));
    if (s.t.et != ET::I32 || s.t.n != 1)
      return fail(std::string(name) + ": start indices must be i32 scalars");
    if (in.t.shape[d] == win[d])
      continue; // clamps to 0
    std::string v = fresh("xs");
    code += ind + "var " + v + ": i16 = @as(i16, sh_clampi(" +
            atv(s, zerosIdx(s)) +
            ", " + i32Lit(in.t.shape[d] - win[d]) + "));\n";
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
         });
    vals[op->getResult(0)] = r;
    return true;
  }
  PV r = resultFrom(in, op->getOperand(0), op, t, ind, dying);
  nest(win, ind,
       [&](const std::vector<std::string> &iv, const std::string &in2) {
         code += in2 + sto(r.p, offset(iv)) + " = " +
                 atv(upd, iv) + ";\n";
       });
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

/// Loop header over [0, n) for a runtime extent (an i16 expression): the
/// triangular loops of cholesky and triangular_solve.
static std::string forRangeDyn(const std::string &n) {
  return "for (@range(i16, " + n + "))";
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
         code += in4 + "const " + i + ": i16 = " + j + " + 1 + " + q + ";\n";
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
       });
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
         code += in3 + "const " + i + ": i16 = " +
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
       });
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
           code += in3 + "var " + j + ": i16 = " + i + " + 1;\n";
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
         });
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
  code += ind + "const " + pos + ": i16 = " + e + ";\n";
  std::string c;
  if (minPos < 0)
    c = pos + " >= 0";
  if (maxPos > dilated - 1)
    c += (c.empty() ? "" : " and ") + pos + " < " + std::to_string(dilated);
  if (dil != 1) {
    c += (c.empty() ? "" : " and ") + std::string("@bitcast(u16, ") + pos +
         ") % " + std::to_string(dil) + " == 0";
    idx = "@bitcast(i16, @bitcast(u16, " + pos + ") / " + std::to_string(dil) +
          ")";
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
             code += in2 + "const " + grp + ": i16 = @bitcast(i16, " +
                     "@bitcast(u16, " + fo + ") / " +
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
    std::string e = snapExpr(v.t.nk, "x");
    if (e.empty())
      return fail("'" + nm.str() + "' producing " +
                  typeStr(mlir::getElementTypeOrSelf(r.getType())) +
                  " is not supported (f4E2M1FN values only come from a "
                  "bitcast_convert of bytes)");
    if (v.splat) {
      vals[r] = splatOf(v.t, snapExpr(v.t.nk, v.s), ind);
      continue;
    }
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
    if (!lowerOp(op, ind, dying) || !snapResults(op, ind))
      return false;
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
  for (mlir::Value r : op->getResults()) {
    TT t;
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
    for (unsigned k = 0; k < res.size(); ++k) {
      PV v = vals.lookup(term->getOperand(k));
      if (v.t.n != res[k].t.n || v.t.et != res[k].t.et)
        return fail(std::string(name) + ": branch result type mismatch");
      copyInto(res[k], v, in2);
    }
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

bool PeGen::run(mlir::Block &body, mlir::Value result, std::string &err) {
  // The cone: every op the result depends on, in program order.
  llvm::DenseSet<mlir::Operation *> cone;
  std::vector<mlir::Value> work{result};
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

  std::string ind = "  ";
  // Host inputs the cone reads.
  llvm::DenseSet<mlir::Value> read{result};
  for (mlir::Operation *op : ops)
    forEachUse(op, [&](mlir::Value v) { read.insert(v); });
  for (mlir::BlockArgument ba : body.getArguments()) {
    if (!read.contains(ba))
      continue;
    TT t;
    if (!typeOf(ba, t)) {
      err = err_;
      return false;
    }
    PV v;
    v.t = t;
    inputOperand(ba.getArgNumber(), t.et, ind, v.p);
    dataBytes += t.n * 4;
    vals[ba] = v;
  }

  llvm::DenseSet<mlir::Value> keep{result};
  if (!lowerSeq(ops, ind, keep, nullptr)) {
    err = err_;
    return false;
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
      bufs[rv.buf].isF == (outT.et == ET::F32))
    outBuf = rv.buf;
  if (outBuf >= 0) {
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

  code = hdr + code;

  // Module-scope buffers: full size on this PE, one element elsewhere.
  for (size_t k = 0; k < bufs.size(); ++k) {
    if ((int)k == outBuf)
      continue;
    decls += "var " + bufName(k) + " = @zeros([if (pe_id == @@PE@@) " +
             std::to_string(bufs[k].cap) + " else 1]" +
             (bufs[k].isF ? "f32" : "i32") + ");\n";
    dataBytes += bufs[k].cap * 4;
  }
  dataBytes += outT.n * 4;
  return true;
}

} // namespace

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
    if (!rt || !rt.hasStaticShape() || !e ||
        nkOf(rt.getElementType()) == NK::F4E2M1FN) {
      err = "argument element type " +
            (rt ? typeStr(rt.getElementType()) : typeStr(ba.getType())) +
            " is not supported (argument " +
            std::to_string(ba.getArgNumber()) + ": " + typeStr(ba.getType()) +
            "; the generic lowering takes static-shape f32, f64 (computed "
            "in f32), bf16, f8E4M3FN, i32, i8, ui8 and i1 tensors)";
      return mlir::failure();
    }
    argMeta.push_back({*e, {rt.getShape().begin(), rt.getShape().end()}});
    argDtype.push_back(hostDtype(rt.getElementType()));
  }

  for (mlir::Value r : ret.getOperands())
    if (nkOf(mlir::getElementTypeOrSelf(r.getType())) == NK::F4E2M1FN) {
      err = "result element type f4E2M1FN is not supported (the host side "
            "stages bf16, f8E4M3FN, i8 and ui8 but no sub-byte types)";
      return mlir::failure();
    }

  std::vector<PeGen> pes;
  pes.reserve(ret.getNumOperands());
  for (unsigned i = 0; i < ret.getNumOperands(); ++i) {
    pes.emplace_back(ps);
    std::string e;
    if (!pes.back().run(body, ret.getOperand(i), e)) {
      err = e;
      return mlir::failure();
    }
    // CEREBRASSTABLEHLO_GENERIC_DUMP=<file>: append every PE's region and
    // its size estimate (written before the budget checks, so a region that
    // does not fit can still be inspected).
    if (const char *dump = std::getenv("CEREBRASSTABLEHLO_GENERIC_DUMP")) {
      std::error_code ec;
      llvm::raw_fd_ostream os(dump, ec, llvm::sys::fs::OF_Append);
      if (!ec)
        os << "// ===== result " << i << ": " << pes.back().dataBytes
           << " data bytes, " << pes.back().codeLines() << " code lines\n"
           << pes.back().decls << pes.back().code;
    }
    if (pes.back().dataBytes > kPeDataBudgetBytes) {
      err = "result " + std::to_string(i) + " needs about " +
            std::to_string(pes.back().dataBytes / 1024) +
            " KB of buffers on one PE (budget " +
            std::to_string(kPeDataBudgetBytes / 1024) +
            " KB); the generic lowering keeps each result's computation on "
            "a single PE";
      return mlir::failure();
    }
    int64_t codeBytes = pes.back().codeLines() * kCodeBytesPerLine;
    if (pes.back().dataBytes + codeBytes + kPeFixedBytes > kPeSramBytes) {
      err = "result " + std::to_string(i) + " needs about " +
            std::to_string((pes.back().dataBytes + codeBytes + kPeFixedBytes) /
                           1024) +
            " KB on one PE (" + std::to_string(pes.back().dataBytes / 1024) +
            " KB of buffers, ~" + std::to_string(codeBytes / 1024) +
            " KB of code; the PE has " + std::to_string(kPeSramBytes / 1024) +
            " KB); the generic lowering keeps each result's computation on "
            "a single PE";
      return mlir::failure();
    }
  }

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
    for (unsigned i = 0; i < pes.size(); ++i)
      outs.push_back(ioDict(
          hostDtype(mlir::cast<mlir::RankedTensorType>(
                        ret.getOperand(i).getType())
                        .getElementType()),
          pes[i].outT.shape));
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
      return n;
    }
    for (const Capture &c : ps.captures)
      if (c.idx == idx)
        return c.t.n;
    return 1;
  };

  b.setInsertionPointToStart(&program.getBody().emplaceBlock());
  for (unsigned i = 0; i < pes.size(); ++i) {
    PeGen &pg = pes[i];
    auto rect = fab::RectOp::create(b, loc, mlir::TypeRange{},
                                      b.getDenseI64ArrayAttr({1, 1}),
                                      mlir::DenseI64ArrayAttr{});
    mlir::OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(&rect.getBody().emplaceBlock());
    llvm::SmallVector<mlir::Value> operands;
    for (unsigned idx : pg.operandIdx) {
      mlir::Type elt = hostEt(idx) == ET::F32 ? (mlir::Type)b.getF32Type()
                                              : (mlir::Type)b.getI32Type();
      auto dt = fab::DTensorType::get(ctx, elt, {hostN(idx)}, {});
      operands.push_back(
          fab::DistOp::create(b, loc, dt, "in" + std::to_string(idx)));
    }
    mlir::Type relt = pg.outT.et == ET::F32 ? (mlir::Type)b.getF32Type()
                                            : (mlir::Type)b.getI32Type();
    auto resDt = fab::DTensorType::get(ctx, relt, {pg.outT.n}, {});
    auto kernel = fab::KernelOp::create(b,
        loc, mlir::TypeRange{resDt}, mlir::SymbolRefAttr::get(ctx, "fused"),
        operands);
    kernel->setAttr("csl_decls", b.getStringAttr(pg.decls));
    kernel->setAttr("csl_body", b.getStringAttr(pg.code));
    fab::CollectOp::create(b, loc, "out" + std::to_string(i),
                             kernel.getResult(0));
    fab::YieldOp::create(b, loc);
  }
  return mlir::success();
}

} // namespace stablehloimport
} // namespace cerebrasstablehlo
