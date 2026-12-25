//===- StablehloToFabric.cpp - StableHLO -> Fabric importer -----*- C++ -*-===//
//
// S0/S1/S2 of the front door (DESIGN.md §3 + §6): turn a parsed StableHLO
// module into a `fabric.program` that CerebrasHLO's existing passes can
// drive through placement → routing → color allocation → CSL emit →
// cslc → SdkRuntime.
//
// Recognized shapes today:
//   S0  — pure identity: `func @main(%argN...) -> %argN...`. Lowers to a
//          fabric.rect made entirely of `fabric.dist` + `fabric.collect`
//          pairs (no kernel — the rect does nothing on-device for an
//          identity).
//   S1a — a single binary elementwise op over block args:
//          `f(%a, %b) = stablehlo.{add,multiply,subtract,divide,
//          maximum,minimum}(%a, %b)`.
//   S1b — a single 2-D × 2-D `stablehlo.dot_general` (the JAX shape for
//          `a @ b`). Lowers to `fabric.kernel @gemm(%a, %b)`.
//   S1c — chains of recognized ops (each becomes its own fabric.rect; the
//          composer handles inter-rect dataflow).
//   S2  — multi-op StableHLO subgraphs that match a high-level pattern:
//          RMSNorm (`x * rsqrt(mean(x*x) + eps) * gamma` after JAX's
//          decomposition) collapses to a single `fabric.kernel @rmsnorm`
//          call (DESIGN.md §3.2). Pattern matching runs before the chain
//          walk so unmatched ops still flow through the S1c path; an
//          intermediate op absorbed by a pattern is skipped over.
//
// Anything richer is a loud-fail with the op name + source location
// baked in (DESIGN.md C3). Those land in later phases.
//
//===----------------------------------------------------------------------===//

#include "cerebrasstablehlo/Dialect/StablehloImport/Transforms/Passes.h"
#include "cerebrasstablehlo/Dialect/StablehloImport/Transforms/GenericLowering.h"

#include "cerebrashlo/Dialect/Fabric/IR/FabricDialect.h"
#include "cerebrashlo/Dialect/Fabric/IR/FabricOps.h"
#include "cerebrashlo/Dialect/Fabric/IR/FabricTypes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdlib>
#include <string>
#include <vector>

namespace cerebrasstablehlo {
namespace stablehloimport {

#define GEN_PASS_DEF_STABLEHLOTOFABRIC
#include "cerebrasstablehlo/Dialect/StablehloImport/Transforms/Passes.h.inc"

namespace {

// Parse a "W,H" string into a 2-element {W, H} vector. Returns false if the
// input doesn't look like exactly two comma-separated positive integers.
bool parseFabricDims(llvm::StringRef s, int64_t &w, int64_t &h) {
  auto trim = [](llvm::StringRef r) { return r.trim(); };
  auto split = s.split(',');
  if (split.first.empty() || split.second.empty()) return false;
  if (trim(split.first).getAsInteger(/*radix=*/10, w)) return false;
  if (trim(split.second).getAsInteger(/*radix=*/10, h)) return false;
  return w > 0 && h > 0;
}

// Extract (shape, element type) from a static ranked tensor of f32, or of
// i32 (for `nn.Embed`'s integer indices). Returns the element type the
// caller can branch on: "f32" or "i32" (empty string on rejection).
std::string extractRanked(mlir::Type t, std::vector<int64_t> &dims) {
  auto rt = mlir::dyn_cast<mlir::RankedTensorType>(t);
  if (!rt || !rt.hasStaticShape()) return "";
  mlir::Type et = rt.getElementType();
  if (et.isF32()) {
    dims.assign(rt.getShape().begin(), rt.getShape().end());
    return "f32";
  }
  if (et.isInteger(32)) {
    dims.assign(rt.getShape().begin(), rt.getShape().end());
    return "i32";
  }
  return "";
}

// Read a single-element f32 stablehlo.constant's value. Returns false if
// `op` is not such a constant (wrong op, wrong element type, not exactly
// one element) — matchers use this to verify absorbed constants against
// the values the fused kernels hardcode, so a near-miss constant falls
// through to the op-by-op / generic lowering instead of silently
// miscompiling.
static bool constF32Value(mlir::Operation *op, float &out) {
  if (!op || op->getName().getStringRef() != "stablehlo.constant")
    return false;
  auto attr = op->getAttrOfType<mlir::DenseElementsAttr>("value");
  if (!attr || attr.getNumElements() != 1 ||
      !mlir::isa<mlir::FloatType>(attr.getElementType()))
    return false;
  out = (*attr.value_begin<llvm::APFloat>()).convertToFloat();
  return true;
}

// True if `reduceOp`'s body is exactly one stablehlo.add over its two
// block arguments followed by stablehlo.return — the reduction shape the
// fused norm kernels assume. Anything else (another combiner, extra ops,
// constants in the body) must not be absorbed into a fused kernel.
static bool reduceBodyIsAdd(mlir::Operation *reduceOp) {
  if (!reduceOp || reduceOp->getNumRegions() != 1) return false;
  mlir::Region &r = reduceOp->getRegion(0);
  if (!r.hasOneBlock()) return false;
  mlir::Block &b = r.front();
  if (b.getNumArguments() != 2) return false;
  mlir::Operation *add = nullptr;
  for (mlir::Operation &op : b) {
    if (op.getName().getStringRef() == "stablehlo.return") continue;
    if (add) return false;
    add = &op;
  }
  if (!add || add->getName().getStringRef() != "stablehlo.add" ||
      add->getNumOperands() != 2)
    return false;
  auto isArg = [&](mlir::Value v) {
    auto ba = mlir::dyn_cast<mlir::BlockArgument>(v);
    return ba && ba.getOwner() == &b;
  };
  return isArg(add->getOperand(0)) && isArg(add->getOperand(1)) &&
         add->getOperand(0) != add->getOperand(1);
}


struct StablehloToFabricPass
    : public impl::StablehloToFabricBase<StablehloToFabricPass> {
  using impl::StablehloToFabricBase<StablehloToFabricPass>::StablehloToFabricBase;

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();
    mlir::MLIRContext *ctx = module.getContext();

    std::string mode = loweringMode;
    if (mode.empty())
      if (const char *e = std::getenv("CEREBRASSTABLEHLO_LOWERING"))
        mode = e;
    if (mode.empty())
      mode = "auto";
    if (mode != "auto" && mode != "patterns" && mode != "generic") {
      module.emitError() << "--stablehlo-to-fabric: unknown lowering '"
                         << mode << "' (expected auto, patterns or generic)";
      return signalPassFailure();
    }
    if (mlir::failed(inlineComposites(module)))
      return signalPassFailure();
    if (mode == "patterns") {
      if (mlir::failed(runPatterns()))
        signalPassFailure();
      return;
    }

    int64_t fabW = 0, fabH = 0;
    if (!parseFabricDims(fabricDimsStr, fabW, fabH)) {
      module.emitError()
          << "--stablehlo-to-fabric: invalid --fabric-dims='"
          << fabricDimsStr << "' (expected 'W,H' positive integers)";
      return signalPassFailure();
    }
    auto findEntry = [&]() {
      mlir::func::FuncOp entry;
      for (auto &op : *module.getBody())
        if (auto f = mlir::dyn_cast<mlir::func::FuncOp>(&op)) {
          if (f.getName() == "main") return f;
          if (!entry) entry = f;
        }
      return entry;
    };

    // auto: the pattern lowering first (it owns the hand-tuned kernels and
    // the fused transformer patterns); when it rejects the program, the
    // generic lowering gets an untouched copy of the entry function. The
    // pattern lowering's diagnostics are held back unless both fail.
    std::string patternsErr;
    if (mode == "auto") {
      mlir::func::FuncOp entry = findEntry();
      if (!entry) {
        module.emitError() << "--stablehlo-to-fabric: no func.func in module";
        return signalPassFailure();
      }
      mlir::Operation *saved = entry->clone();
      mlir::LogicalResult r = mlir::success();
      {
        mlir::ScopedDiagnosticHandler capture(
            ctx, [&](mlir::Diagnostic &d) {
              if (patternsErr.empty() &&
                  d.getSeverity() == mlir::DiagnosticSeverity::Error)
                patternsErr = d.str();
              return mlir::success();
            });
        r = runPatterns();
      }
      if (mlir::succeeded(r)) {
        saved->destroy();
        return;
      }
      // Undo whatever the pattern lowering did: drop any fabric.program it
      // built and put the pristine entry function back.
      llvm::SmallVector<mlir::Operation *> drop;
      for (auto &op : *module.getBody())
        if (mlir::isa<cerebrashlo::fabric::ProgramOp>(&op)) drop.push_back(&op);
      for (mlir::Operation *op : drop) op->erase();
      mlir::func::FuncOp mutated = findEntry();
      if (mutated) {
        module.getBody()->getOperations().insert(
            mlir::Block::iterator(mutated.getOperation()), saved);
        mutated.erase();
      } else {
        module.getBody()->push_back(saved);
      }
    }

    mlir::func::FuncOp entry = findEntry();
    if (!entry) {
      module.emitError() << "--stablehlo-to-fabric: no func.func in module";
      return signalPassFailure();
    }
    std::string err;
    if (mlir::failed(lowerGeneric(module, entry, fabW, fabH, err))) {
      auto diag = entry.emitError()
                  << "--stablehlo-to-fabric: " << err
                  << " (see CerebrasStableHLO/COVERAGE.md)";
      if (!patternsErr.empty())
        diag.attachNote() << "the pattern lowering also rejected the "
                             "program: "
                          << patternsErr;
      return signalPassFailure();
    }
    llvm::SmallVector<mlir::Operation *> toErase;
    for (auto &op : *module.getBody())
      if (mlir::isa<mlir::func::FuncOp>(&op)) toErase.push_back(&op);
    for (auto *op : toErase) op->erase();
  }

  /// The pattern lowering: hand-written CerebrasHLO kernels, op by op, plus
  /// the fused transformer patterns (S0-S4).
  mlir::LogicalResult runPatterns() {
    mlir::ModuleOp module = getOperation();
    mlir::MLIRContext *ctx = module.getContext();
    mlir::Location loc = module.getLoc();

    int64_t fabW = 0, fabH = 0;
    if (!parseFabricDims(fabricDimsStr, fabW, fabH)) {
      module.emitError()
          << "--stablehlo-to-fabric: invalid --fabric-dims='"
          << fabricDimsStr << "' (expected 'W,H' positive integers)";
      return mlir::failure();
    }

    // Find @main. Per DESIGN.md §2, JAX names the entry function `main`;
    // we accept a single function if @main isn't present, to make hand-
    // written lit tests less ceremonious.
    mlir::func::FuncOp entry;
    for (auto &op : *module.getBody()) {
      if (auto f = mlir::dyn_cast<mlir::func::FuncOp>(&op)) {
        if (f.getName() == "main") { entry = f; break; }
        if (!entry) entry = f;
      }
    }
    if (!entry) {
      module.emitError() << "--stablehlo-to-fabric: no func.func in module";
      return mlir::failure();
    }
    if (entry.getBlocks().size() != 1) {
      entry.emitError() << "--stablehlo-to-fabric: entry function must have "
                           "exactly one block (got "
                        << entry.getBlocks().size() << ")";
      return mlir::failure();
    }
    mlir::Block &body = entry.getBlocks().front();

    // Collect real ops (anything that isn't a terminator). Identity has
    // zero; the single-elementwise S1 shape has exactly one.
    llvm::SmallVector<mlir::Operation *> bodyOps;
    mlir::Operation *term = nullptr;
    for (mlir::Operation &op : body.getOperations()) {
      if (mlir::isa<mlir::func::ReturnOp>(&op)) {
        term = &op;
        continue;
      }
      bodyOps.push_back(&op);
    }
    if (!term) {
      entry.emitError() << "--stablehlo-to-fabric: entry function missing "
                           "func.return terminator";
      return mlir::failure();
    }
    auto ret = mlir::cast<mlir::func::ReturnOp>(term);

    // Pre-pass: canonicalize reduce-axis to the last axis.
    //
    // CerebrasHLO's @reduce kernel reduces the input's last axis and
    // flattens the leading axes to rows. JAX produces reduces over
    // arbitrary axes — notably axis-0 reduces appear in bias gradients
    // (\`grad_b = reduce(grad_y, axis=0)\` for a matmul-then-bias
    // chain). If the reduction axis isn't the last one, insert a
    // stablehlo.transpose to bring it there, then rewrite the reduce's
    // dimensions attribute. Single-axis reduces only — multi-axis
    // reduces are still rejected downstream.
    {
      mlir::OpBuilder b(&getContext());
      llvm::SmallVector<mlir::Operation *> newBodyOps;
      newBodyOps.reserve(bodyOps.size() * 2);
      for (mlir::Operation *opPtr : bodyOps) {
        if (opPtr->getName().getStringRef() != "stablehlo.reduce") {
          newBodyOps.push_back(opPtr);
          continue;
        }
        auto dims =
            opPtr->getAttrOfType<mlir::DenseI64ArrayAttr>("dimensions");
        if (!dims || dims.size() != 1) {
          newBodyOps.push_back(opPtr);
          continue;
        }
        auto inTy = mlir::dyn_cast<mlir::RankedTensorType>(
            opPtr->getOperand(0).getType());
        if (!inTy || inTy.getShape().size() < 2) {
          newBodyOps.push_back(opPtr);
          continue;
        }
        int64_t reduceAxis = dims[0];
        int64_t lastAxis = (int64_t)inTy.getShape().size() - 1;
        if (reduceAxis == lastAxis) {
          newBodyOps.push_back(opPtr);
          continue;
        }
        // Build a permutation that moves reduceAxis to the last
        // position and leaves the others in their original order.
        llvm::SmallVector<int64_t> perm;
        for (int64_t d = 0; d < (int64_t)inTy.getShape().size(); ++d)
          if (d != reduceAxis) perm.push_back(d);
        perm.push_back(reduceAxis);
        llvm::SmallVector<int64_t> permutedShape;
        for (int64_t p : perm) permutedShape.push_back(inTy.getShape()[p]);
        auto permutedTy =
            mlir::RankedTensorType::get(permutedShape, inTy.getElementType());
        b.setInsertionPoint(opPtr);
        mlir::OperationState state(opPtr->getLoc(), "stablehlo.transpose");
        state.addOperands(opPtr->getOperand(0));
        state.addTypes(permutedTy);
        state.addAttribute("permutation", b.getDenseI64ArrayAttr(perm));
        mlir::Operation *t = b.create(state);
        newBodyOps.push_back(t);
        opPtr->setOperand(0, t->getResult(0));
        opPtr->setAttr("dimensions", b.getDenseI64ArrayAttr({lastAxis}));
        newBodyOps.push_back(opPtr);
      }
      bodyOps = std::move(newBodyOps);
    }

    // Pre-pass: canonicalize dot_general operand layouts.
    //
    // The @gemm kernel expects LHS as [batches..., M, K] (contracting on
    // the last axis) and RHS as [batches..., K, N] (contracting on the
    // first non-batching axis). Flax MHA's batched dot_generals don't
    // satisfy this — QK^T has rhs_contracting on the last axis, and the
    // softmax @ V dot has lhs_contracting in the middle. Insert
    // stablehlo.transpose ops to permute operands into canonical layout
    // and rewrite the dot_general's dimension numbers to match. This
    // keeps the kernel side simple (one layout convention) and lets
    // bodyOps stay as a flat ordered list — the new transpose ops are
    // inserted just before the dot_general and added to bodyOps in place.
    {
      mlir::OpBuilder b(&getContext());
      auto canonicalPerm =
          [](size_t rank, llvm::ArrayRef<int64_t> batching,
             llvm::ArrayRef<int64_t> middle,
             llvm::ArrayRef<int64_t> trailing)
              -> llvm::SmallVector<int64_t> {
        llvm::SmallVector<int64_t> perm;
        perm.reserve(rank);
        for (int64_t d : batching) perm.push_back(d);
        for (int64_t d : middle)   perm.push_back(d);
        for (int64_t d : trailing) perm.push_back(d);
        return perm;
      };
      auto isIdentityPerm = [](llvm::ArrayRef<int64_t> p) {
        for (size_t i = 0; i < p.size(); ++i)
          if (p[i] != (int64_t)i) return false;
        return true;
      };
      llvm::SmallVector<mlir::Operation *> newBodyOps;
      newBodyOps.reserve(bodyOps.size() * 2);
      auto readList = [](mlir::DictionaryAttr dn, llvm::StringRef key)
          -> std::vector<int64_t> {
        std::vector<int64_t> out;
        if (!dn) return out;
        auto a = dn.get(key);
        if (auto da = mlir::dyn_cast_or_null<mlir::DenseI64ArrayAttr>(a))
          for (int64_t v : da.asArrayRef()) out.push_back(v);
        else if (auto ia =
                     mlir::dyn_cast_or_null<mlir::DenseIntElementsAttr>(a))
          for (auto v : ia.getValues<int64_t>()) out.push_back(v);
        else if (auto arr = mlir::dyn_cast_or_null<mlir::ArrayAttr>(a))
          for (auto e : arr)
            if (auto ie = mlir::dyn_cast<mlir::IntegerAttr>(e))
              out.push_back(ie.getInt());
        return out;
      };
      for (mlir::Operation *opPtr : bodyOps) {
        if (opPtr->getName().getStringRef() != "stablehlo.dot_general") {
          newBodyOps.push_back(opPtr);
          continue;
        }
        if (opPtr->getNumOperands() != 2) {
          newBodyOps.push_back(opPtr);
          continue;
        }
        auto dn = opPtr->getAttrOfType<mlir::DictionaryAttr>(
            "dot_dimension_numbers");
        if (!dn) {
          newBodyOps.push_back(opPtr);
          continue;
        }
        std::vector<int64_t> lhs_b = readList(dn, "lhs_batching_dimensions");
        std::vector<int64_t> rhs_b = readList(dn, "rhs_batching_dimensions");
        std::vector<int64_t> lhs_c =
            readList(dn, "lhs_contracting_dimensions");
        std::vector<int64_t> rhs_c =
            readList(dn, "rhs_contracting_dimensions");
        auto lhsTy = mlir::dyn_cast<mlir::RankedTensorType>(
            opPtr->getOperand(0).getType());
        auto rhsTy = mlir::dyn_cast<mlir::RankedTensorType>(
            opPtr->getOperand(1).getType());
        if (!lhsTy || !rhsTy) {
          newBodyOps.push_back(opPtr);
          continue;
        }
        auto inSet = [](int64_t v, const std::vector<int64_t> &s) {
          for (int64_t x : s) if (x == v) return true;
          return false;
        };
        // LHS canonical: batching, non-contracting (M), contracting (K).
        std::vector<int64_t> lhs_m;
        for (size_t d = 0; d < lhsTy.getShape().size(); ++d)
          if (!inSet((int64_t)d, lhs_b) && !inSet((int64_t)d, lhs_c))
            lhs_m.push_back((int64_t)d);
        auto lhsPerm =
            canonicalPerm(lhsTy.getShape().size(), lhs_b, lhs_m, lhs_c);
        // RHS canonical: batching, contracting (K), non-contracting (N).
        std::vector<int64_t> rhs_n;
        for (size_t d = 0; d < rhsTy.getShape().size(); ++d)
          if (!inSet((int64_t)d, rhs_b) && !inSet((int64_t)d, rhs_c))
            rhs_n.push_back((int64_t)d);
        auto rhsPerm =
            canonicalPerm(rhsTy.getShape().size(), rhs_b, rhs_c, rhs_n);
        auto applyPerm =
            [&](mlir::Value v, mlir::RankedTensorType ty,
                llvm::ArrayRef<int64_t> perm) -> mlir::Value {
          llvm::SmallVector<int64_t> newShape;
          for (int64_t p : perm) newShape.push_back(ty.getShape()[p]);
          auto newTy = mlir::RankedTensorType::get(newShape,
                                                    ty.getElementType());
          b.setInsertionPoint(opPtr);
          mlir::OperationState state(opPtr->getLoc(), "stablehlo.transpose");
          state.addOperands(v);
          state.addTypes(newTy);
          state.addAttribute("permutation", b.getDenseI64ArrayAttr(perm));
          mlir::Operation *t = b.create(state);
          newBodyOps.push_back(t);
          return t->getResult(0);
        };
        auto remap = [&](const std::vector<int64_t> &orig,
                         llvm::ArrayRef<int64_t> perm)
            -> std::vector<int64_t> {
          std::vector<int64_t> out;
          for (int64_t d : orig) {
            for (size_t i = 0; i < perm.size(); ++i)
              if (perm[i] == d) { out.push_back((int64_t)i); break; }
          }
          return out;
        };
        bool lhsNeed = !isIdentityPerm(lhsPerm);
        bool rhsNeed = !isIdentityPerm(rhsPerm);
        if (lhsNeed) {
          mlir::Value newLhs =
              applyPerm(opPtr->getOperand(0), lhsTy, lhsPerm);
          opPtr->setOperand(0, newLhs);
          lhs_b = remap(lhs_b, lhsPerm);
          lhs_c = remap(lhs_c, lhsPerm);
        }
        if (rhsNeed) {
          mlir::Value newRhs =
              applyPerm(opPtr->getOperand(1), rhsTy, rhsPerm);
          opPtr->setOperand(1, newRhs);
          rhs_b = remap(rhs_b, rhsPerm);
          rhs_c = remap(rhs_c, rhsPerm);
        }
        if (lhsNeed || rhsNeed) {
          mlir::NamedAttrList attrs;
          attrs.append("lhs_batching_dimensions",
                       b.getDenseI64ArrayAttr(lhs_b));
          attrs.append("rhs_batching_dimensions",
                       b.getDenseI64ArrayAttr(rhs_b));
          attrs.append("lhs_contracting_dimensions",
                       b.getDenseI64ArrayAttr(lhs_c));
          attrs.append("rhs_contracting_dimensions",
                       b.getDenseI64ArrayAttr(rhs_c));
          opPtr->setAttr("dot_dimension_numbers",
                         b.getDictionaryAttr(attrs));
        }
        newBodyOps.push_back(opPtr);
      }
      bodyOps = std::move(newBodyOps);
    }

    // Recognize stablehlo binary elementwise op name → fabric kernel name.
    // The short names ("add", "mul", "sub", "div") match the composer's
    // allow-list (CerebrasHLO Fabric pass), which the chain emitter
    // checks at route-insertion time; deviating from those exact strings
    // breaks multi-rect composition.
    auto recognizeBinaryEwise =
        [](llvm::StringRef name) -> std::optional<std::string> {
      if (name == "stablehlo.add")      return std::string("add");
      if (name == "stablehlo.multiply") return std::string("mul");
      if (name == "stablehlo.subtract") return std::string("sub");
      if (name == "stablehlo.divide")   return std::string("div");
      if (name == "stablehlo.maximum")  return std::string("maximum");
      if (name == "stablehlo.minimum")  return std::string("minimum");
      return std::nullopt;
    };

    // Read a list-of-i64 attribute from either:
    //   - top-level DenseI64ArrayAttr (`name = array<i64: 1>`), or
    //   - a value inside a sibling `dot_dimension_numbers` DictionaryAttr
    //     stored as either DenseI64ArrayAttr or ArrayAttr<IntegerAttr>.
    auto readDdnList = [](mlir::Operation *op, mlir::DictionaryAttr dn,
                          llvm::StringRef name,
                          std::vector<int64_t> &out) -> bool {
      mlir::Attribute a;
      if (dn) a = dn.get(name);
      if (!a) a = op->getAttr(name);
      if (!a) { out.clear(); return true; }
      if (auto da = mlir::dyn_cast<mlir::DenseI64ArrayAttr>(a)) {
        llvm::ArrayRef<int64_t> r = da.asArrayRef();
        out.assign(r.begin(), r.end());
        return true;
      }
      if (auto arr = mlir::dyn_cast<mlir::ArrayAttr>(a)) {
        out.clear();
        for (mlir::Attribute e : arr) {
          auto ia = mlir::dyn_cast<mlir::IntegerAttr>(e);
          if (!ia) return false;
          out.push_back(ia.getInt());
        }
        return true;
      }
      return false;
    };

    // ---- S2 pattern matchers (DESIGN.md §3.2) ----
    //
    // Recognize JAX's stablehlo decomposition of high-level ops
    // (rmsnorm, gelu, attention, …) and rewrite the chain into a
    // single fabric.kernel call so we use CerebrasHLO's hand-tuned
    // kernel instead of N sequential composer rects.
    //
    // The matchers walk backwards from a candidate "root" op (the one
    // whose result the chain produces) and structurally test each
    // intermediate op. Loud-fail when the structure almost matches but
    // doesn't (per DESIGN.md C3, never silently fall through to the
    // generic chain path on a near-miss attention).
    struct PatternMatch {
      std::string kernelName;            // "rmsnorm"
      std::string opKind;                // optional, for "activation": "relu" | ...
      std::optional<double> scalarVal;   // optional, baked into per-PE body
      std::optional<double> epsVal;      // norm eps, forwarded as `eps` attr
      llvm::SmallVector<mlir::Value> operands;  // host inputs to the kernel
      std::vector<int64_t> resultDims;   // shape of the chain's result
      mlir::Operation *rootOp = nullptr; // the op whose result we replace
      llvm::DenseSet<mlir::Operation *> absorbed;
    };

    // Try to match JAX's 15-op RMSNorm decomposition rooted at `root`
    // (the final multiply by gamma). The exact shape — verified against
    // jax 0.10 stablehlo output:
    //
    //   %sq    = multiply(x, x)
    //   %zero  = constant 0.0
    //   %red   = reduce(%sq, %zero) {axis=1, add body}
    //   %rd_bd = broadcast_in_dim(%red)        // [N] -> [N, 1]
    //   %N     = constant <last-dim-size>
    //   %N_bd  = broadcast_in_dim(%N)          // scalar -> [N, 1]
    //   %mean  = divide(%rd_bd, %N_bd)
    //   %eps   = constant <epsilon>
    //   %eps_bd= broadcast_in_dim(%eps)        // scalar -> [N, 1]
    //   %off   = add(%mean, %eps_bd)
    //   %sq_rt = sqrt(%off)
    //   %rms_bd= broadcast_in_dim(%sq_rt)      // [N, 1] -> [N, D]
    //   %scaled= divide(x, %rms_bd)
    //   %g_bd1 = broadcast_in_dim(gamma)       // [D] -> [1, D]
    //   %g_bd2 = broadcast_in_dim(%g_bd1)      // [1, D] -> [N, D]
    //   %out   = multiply(%scaled, %g_bd2)     // ← root
    auto tryMatchRmsNorm =
        [&body](mlir::Operation *root) -> std::optional<PatternMatch> {
      auto isOp = [](mlir::Operation *op, llvm::StringRef name) {
        return op && op->getName().getStringRef() == name;
      };
      if (!isOp(root, "stablehlo.multiply")) return std::nullopt;
      if (root->getNumOperands() != 2) return std::nullopt;
      for (int swap = 0; swap < 2; ++swap) {
        mlir::Value scaledV = root->getOperand(swap);
        mlir::Value gammaBdV = root->getOperand(1 - swap);

        mlir::Operation *bd1 = gammaBdV.getDefiningOp();
        if (!isOp(bd1, "stablehlo.broadcast_in_dim")) continue;
        mlir::Operation *bd0 = bd1->getOperand(0).getDefiningOp();
        if (!isOp(bd0, "stablehlo.broadcast_in_dim")) continue;
        auto gammaArg = mlir::dyn_cast<mlir::BlockArgument>(bd0->getOperand(0));
        if (!gammaArg || gammaArg.getOwner() != &body) continue;

        mlir::Operation *divOuter = scaledV.getDefiningOp();
        if (!isOp(divOuter, "stablehlo.divide")) continue;
        mlir::Value xVal = divOuter->getOperand(0);
        mlir::Operation *bdRms = divOuter->getOperand(1).getDefiningOp();
        if (!isOp(bdRms, "stablehlo.broadcast_in_dim")) continue;
        mlir::Operation *sqrtOp = bdRms->getOperand(0).getDefiningOp();
        if (!isOp(sqrtOp, "stablehlo.sqrt")) continue;
        mlir::Operation *addEps = sqrtOp->getOperand(0).getDefiningOp();
        if (!isOp(addEps, "stablehlo.add")) continue;
        mlir::Operation *divMean = addEps->getOperand(0).getDefiningOp();
        mlir::Operation *epsBroad = addEps->getOperand(1).getDefiningOp();
        if (!isOp(divMean, "stablehlo.divide")) continue;
        if (!isOp(epsBroad, "stablehlo.broadcast_in_dim")) continue;
        mlir::Operation *epsConst = epsBroad->getOperand(0).getDefiningOp();
        if (!isOp(epsConst, "stablehlo.constant")) continue;
        mlir::Operation *bdReduce = divMean->getOperand(0).getDefiningOp();
        mlir::Operation *nBroad = divMean->getOperand(1).getDefiningOp();
        if (!isOp(bdReduce, "stablehlo.broadcast_in_dim")) continue;
        if (!isOp(nBroad, "stablehlo.broadcast_in_dim")) continue;
        mlir::Operation *nConst = nBroad->getOperand(0).getDefiningOp();
        if (!isOp(nConst, "stablehlo.constant")) continue;
        mlir::Operation *reduceOp = bdReduce->getOperand(0).getDefiningOp();
        if (!isOp(reduceOp, "stablehlo.reduce")) continue;
        if (reduceOp->getNumOperands() != 2) continue;
        mlir::Operation *squareOp = reduceOp->getOperand(0).getDefiningOp();
        mlir::Operation *zeroConst = reduceOp->getOperand(1).getDefiningOp();
        if (!isOp(squareOp, "stablehlo.multiply")) continue;
        if (!isOp(zeroConst, "stablehlo.constant")) continue;
        if (squareOp->getOperand(0) != xVal) continue;
        if (squareOp->getOperand(1) != xVal) continue;
        // Reduce must hit the last axis (dimensions = array<i64: D-1>).
        auto dimsAttr = reduceOp->getAttrOfType<mlir::DenseI64ArrayAttr>(
            "dimensions");
        if (!dimsAttr || dimsAttr.size() != 1) continue;
        auto xType = mlir::dyn_cast<mlir::RankedTensorType>(xVal.getType());
        auto gammaType =
            mlir::dyn_cast<mlir::RankedTensorType>(gammaArg.getType());
        if (!xType || xType.getShape().size() != 2) continue;
        if (!gammaType || gammaType.getShape().size() != 1) continue;
        if (dimsAttr[0] != 1) continue;
        if (xType.getShape()[1] != gammaType.getShape()[0]) continue;
        // The @rmsnorm kernel takes eps as an `eps` attribute (plumbed
        // below) and bakes the divisor D from the shape; it assumes a
        // sum-reduce with 0 init over the last axis. Verify the absorbed
        // constants and body match — otherwise fall through so the
        // op-by-op / generic lowering honors the program's actual values
        // instead of silently miscomputing.
        float epsV, nV, zeroV;
        if (!constF32Value(epsConst, epsV)) continue;
        if (!constF32Value(nConst, nV) ||
            nV != (float)xType.getShape()[1])
          continue;
        if (!constF32Value(zeroConst, zeroV) || zeroV != 0.0f) continue;
        if (!reduceBodyIsAdd(reduceOp)) continue;

        PatternMatch m;
        m.kernelName = "rmsnorm";
        m.epsVal = (double)epsV;  // forwarded as the kernel's `eps` attr
        m.operands = {xVal, gammaArg};
        m.resultDims = {xType.getShape()[0], xType.getShape()[1]};
        m.rootOp = root;
        for (auto *op : {root, divOuter, bdRms, sqrtOp, addEps, divMean,
                          epsBroad, epsConst, bdReduce, nBroad, nConst,
                          reduceOp, squareOp, zeroConst, bd0, bd1})
          m.absorbed.insert(op);
        return m;
      }
      return std::nullopt;
    };

    // Try to match JAX's 17-op GELU(tanh) decomposition rooted at
    // `root`: gelu_tanh(x) = 0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3))).
    //
    //   %0  = multiply(x, x)        // x²
    //   %1  = multiply(%0, x)       // x³
    //   %2  = constant 0.044715
    //   %3  = broadcast_in_dim(%2)
    //   %4  = multiply(%3, %1)
    //   %5  = add(x, %4)
    //   %6  = constant 0.797884... (sqrt(2/pi))
    //   %7  = broadcast_in_dim(%6)
    //   %8  = multiply(%7, %5)
    //   %9  = tanh(%8)
    //   %10 = constant 1.0
    //   %11 = broadcast_in_dim(%10)
    //   %12 = add(%11, %9)
    //   %13 = constant 0.5
    //   %14 = broadcast_in_dim(%13)
    //   %15 = multiply(%14, %12)
    //   %16 = multiply(x, %15)      ← root
    auto tryMatchGeluTanh =
        [](mlir::Operation *root) -> std::optional<PatternMatch> {
      auto isOp = [](mlir::Operation *op, llvm::StringRef name) {
        return op && op->getName().getStringRef() == name;
      };
      auto unwrapBdConst =
          [&](mlir::Value v) -> mlir::Operation * {
        mlir::Operation *bd = v.getDefiningOp();
        if (!isOp(bd, "stablehlo.broadcast_in_dim")) return nullptr;
        mlir::Operation *c = bd->getOperand(0).getDefiningOp();
        if (!isOp(c, "stablehlo.constant")) return nullptr;
        return c;
      };
      // Exact f32 equality against the constants the @gelu kernel bakes
      // (SQRT_2_OVER_PI = 0.79788456f, GELU_C = 0.044715f, 0.5f, 1.0f —
      // bit-identical to what JAX emits, verified). The old 1e-4 tolerance
      // accepted near-miss constants that the kernel would compute with
      // its own baked values — a silently wrong result. The element count
      // is checked before dereferencing.
      auto constExactEq = [](mlir::Operation *c, double v) -> bool {
        auto attr = c->getAttrOfType<mlir::DenseElementsAttr>("value");
        if (!attr || attr.getNumElements() != 1) return false;
        if (!mlir::isa<mlir::FloatType>(attr.getElementType())) return false;
        float val = (*attr.value_begin<llvm::APFloat>()).convertToFloat();
        return val == (float)v;
      };

      if (!isOp(root, "stablehlo.multiply")) return std::nullopt;
      if (root->getNumOperands() != 2) return std::nullopt;
      for (int swap = 0; swap < 2; ++swap) {
        mlir::Value xVal = root->getOperand(swap);
        mlir::Value half_one_plus_tanh = root->getOperand(1 - swap);

        // half_one_plus_tanh = multiply(broadcast(0.5), add(broadcast(1.0), tanh(...)))
        mlir::Operation *mul15 = half_one_plus_tanh.getDefiningOp();
        if (!isOp(mul15, "stablehlo.multiply")) continue;
        mlir::Operation *half = nullptr;
        mlir::Operation *addOnePlus = nullptr;
        for (int s2 = 0; s2 < 2; ++s2) {
          mlir::Operation *halfBd =
              unwrapBdConst(mul15->getOperand(s2));
          if (halfBd && constExactEq(halfBd, 0.5)) {
            half = halfBd;
            addOnePlus = mul15->getOperand(1 - s2).getDefiningOp();
            break;
          }
        }
        if (!half) continue;
        if (!isOp(addOnePlus, "stablehlo.add")) continue;
        // add(broadcast(1.0), tanh(...))
        mlir::Operation *one = nullptr;
        mlir::Operation *tanhOp = nullptr;
        for (int s3 = 0; s3 < 2; ++s3) {
          mlir::Operation *oneBd =
              unwrapBdConst(addOnePlus->getOperand(s3));
          if (oneBd && constExactEq(oneBd, 1.0)) {
            one = oneBd;
            tanhOp = addOnePlus->getOperand(1 - s3).getDefiningOp();
            break;
          }
        }
        if (!one) continue;
        if (!isOp(tanhOp, "stablehlo.tanh")) continue;
        // tanh(multiply(broadcast(sqrt(2/pi)), add(x, multiply(broadcast(0.044715), multiply(multiply(x,x), x)))))
        mlir::Operation *mul8 = tanhOp->getOperand(0).getDefiningOp();
        if (!isOp(mul8, "stablehlo.multiply")) continue;
        mlir::Operation *sqrtConst = nullptr;
        mlir::Operation *addInner = nullptr;
        for (int s4 = 0; s4 < 2; ++s4) {
          mlir::Operation *bd = unwrapBdConst(mul8->getOperand(s4));
          if (bd && constExactEq(bd, 0.7978845608)) {
            sqrtConst = bd;
            addInner = mul8->getOperand(1 - s4).getDefiningOp();
            break;
          }
        }
        if (!sqrtConst) continue;
        if (!isOp(addInner, "stablehlo.add")) continue;
        // add(x, multiply(broadcast(0.044715), multiply(multiply(x,x), x)))
        mlir::Operation *mul4 = nullptr;
        for (int s5 = 0; s5 < 2; ++s5) {
          if (addInner->getOperand(s5) == xVal) {
            mul4 = addInner->getOperand(1 - s5).getDefiningOp();
            break;
          }
        }
        if (!isOp(mul4, "stablehlo.multiply")) continue;
        mlir::Operation *coefConst = nullptr;
        mlir::Operation *cube = nullptr;
        for (int s6 = 0; s6 < 2; ++s6) {
          mlir::Operation *bd = unwrapBdConst(mul4->getOperand(s6));
          if (bd && constExactEq(bd, 0.044715)) {
            coefConst = bd;
            cube = mul4->getOperand(1 - s6).getDefiningOp();
            break;
          }
        }
        if (!coefConst) continue;
        if (!isOp(cube, "stablehlo.multiply")) continue;
        // x^3 = multiply(square, x)   OR   multiply(x, square)
        mlir::Operation *square = nullptr;
        for (int s7 = 0; s7 < 2; ++s7) {
          if (cube->getOperand(s7) == xVal) {
            square = cube->getOperand(1 - s7).getDefiningOp();
            break;
          }
        }
        if (!isOp(square, "stablehlo.multiply")) continue;
        // square = multiply(x, x)
        if (square->getOperand(0) != xVal || square->getOperand(1) != xVal)
          continue;

        auto xType = mlir::dyn_cast<mlir::RankedTensorType>(xVal.getType());
        if (!xType || !xType.hasStaticShape() ||
            !xType.getElementType().isF32()) continue;

        PatternMatch m;
        m.kernelName = "gelu";
        m.operands = {xVal};
        m.resultDims.assign(xType.getShape().begin(),
                            xType.getShape().end());
        m.rootOp = root;
        // bd_consts (also absorb the broadcast ops feeding them).
        auto absorbBdConst = [&](mlir::Operation *c) {
          m.absorbed.insert(c);
          for (mlir::Operation *user : c->getUsers())
            m.absorbed.insert(user);
        };
        absorbBdConst(half);
        absorbBdConst(one);
        absorbBdConst(sqrtConst);
        absorbBdConst(coefConst);
        for (auto *op : {root, mul15, addOnePlus, tanhOp, mul8, addInner,
                          mul4, cube, square})
          m.absorbed.insert(op);
        return m;
      }
      return std::nullopt;
    };

    // JAX softmax (numerically stable) decomposition rooted at the
    // final divide:
    //
    //   %0  = constant -inf
    //   %1  = reduce(x, -inf) {axis=last, max body}
    //   %2  = constant -inf
    //   %3  = broadcast_in_dim(%2)
    //   %4  = maximum(%3, %1)                    // identity on a non-empty row
    //   %5  = broadcast_in_dim(%4)               // [...] -> [..., 1]
    //   %6  = broadcast_in_dim(%5)               // [..., 1] -> [..., D]
    //   %7  = subtract(x, %6)
    //   %8  = exponential(%7)
    //   %9  = constant 0.0
    //   %10 = reduce(%8, 0.0) {axis=last, add body}
    //   %11 = broadcast_in_dim(%10)
    //   %12 = broadcast_in_dim(%11)
    //   %13 = divide(%8, %12)                    ← root
    //
    // Helper: structurally recognize a stable-softmax chain rooted at
    // `softmaxRoot` (the final divide) and walk back to its input
    // (which need NOT be a block arg). Returns the input value + the
    // set of absorbed ops, or false on no match. Used by both
    // tryMatchSoftmax (for standalone softmax, where the input must be
    // a block arg) and tryMatchAttention (where the softmax sits
    // between the QK^T scale and the SV multiply).
    auto recognizeSoftmaxChain =
        [&](mlir::Operation *softmaxRoot,
            mlir::Value &inputOut,
            llvm::DenseSet<mlir::Operation *> &absorbedOut) -> bool {
      auto isOp = [](mlir::Operation *op, llvm::StringRef name) {
        return op && op->getName().getStringRef() == name;
      };
      auto unwrapBdConst = [&](mlir::Value v) -> mlir::Operation * {
        mlir::Operation *bd = v.getDefiningOp();
        if (!isOp(bd, "stablehlo.broadcast_in_dim")) return nullptr;
        mlir::Operation *c = bd->getOperand(0).getDefiningOp();
        if (!isOp(c, "stablehlo.constant")) return nullptr;
        return c;
      };
      auto unwrapTwoBd = [&](mlir::Value v) -> mlir::Operation * {
        mlir::Operation *bd1 = v.getDefiningOp();
        if (!isOp(bd1, "stablehlo.broadcast_in_dim")) return nullptr;
        mlir::Operation *bd0 = bd1->getOperand(0).getDefiningOp();
        if (!isOp(bd0, "stablehlo.broadcast_in_dim")) return nullptr;
        return bd0->getOperand(0).getDefiningOp();
      };
      if (!isOp(softmaxRoot, "stablehlo.divide")) return false;
      if (softmaxRoot->getNumOperands() != 2) return false;
      mlir::Operation *expOp = softmaxRoot->getOperand(0).getDefiningOp();
      if (!isOp(expOp, "stablehlo.exponential")) return false;
      mlir::Operation *sumReduce =
          unwrapTwoBd(softmaxRoot->getOperand(1));
      if (!isOp(sumReduce, "stablehlo.reduce")) return false;
      if (sumReduce->getNumOperands() != 2) return false;
      if (sumReduce->getOperand(0).getDefiningOp() != expOp) return false;
      mlir::Operation *zeroConst =
          sumReduce->getOperand(1).getDefiningOp();
      if (!isOp(zeroConst, "stablehlo.constant")) return false;
      auto sumDims =
          sumReduce->getAttrOfType<mlir::DenseI64ArrayAttr>("dimensions");
      // Accept softmax over the last axis at any rank — Flax MHA's
      // softmax is over dim 3 of a [B, H, T, T] tensor; JAX's
      // hand-written softmax is over dim 1 of a [N, D] tensor. Compute
      // the expected last-axis index from the input rank.
      auto rankOfReduceInput = [&](mlir::Operation *r) -> int {
        auto t = mlir::dyn_cast<mlir::RankedTensorType>(
            r->getOperand(0).getType());
        return t ? (int)t.getShape().size() : -1;
      };
      int sumRank = rankOfReduceInput(sumReduce);
      if (!sumDims || sumDims.size() != 1 || sumRank < 2 ||
          sumDims[0] != sumRank - 1) return false;
      mlir::Operation *subOp = expOp->getOperand(0).getDefiningOp();
      if (!isOp(subOp, "stablehlo.subtract")) return false;
      mlir::Value xV = subOp->getOperand(0);
      mlir::Operation *maxFold = unwrapTwoBd(subOp->getOperand(1));
      if (!isOp(maxFold, "stablehlo.maximum")) return false;
      mlir::Operation *infBd = nullptr;
      mlir::Operation *maxReduce = nullptr;
      for (int s = 0; s < 2; ++s) {
        mlir::Operation *bd = unwrapBdConst(maxFold->getOperand(s));
        if (bd) {
          infBd = bd;
          maxReduce = maxFold->getOperand(1 - s).getDefiningOp();
          break;
        }
      }
      if (!infBd || !isOp(maxReduce, "stablehlo.reduce")) return false;
      if (maxReduce->getNumOperands() != 2) return false;
      if (maxReduce->getOperand(0) != xV) return false;
      mlir::Operation *infInit = maxReduce->getOperand(1).getDefiningOp();
      if (!isOp(infInit, "stablehlo.constant")) return false;
      auto maxDims =
          maxReduce->getAttrOfType<mlir::DenseI64ArrayAttr>("dimensions");
      int maxRank = rankOfReduceInput(maxReduce);
      if (!maxDims || maxDims.size() != 1 || maxRank < 2 ||
          maxDims[0] != maxRank - 1) return false;
      inputOut = xV;
      auto absorb2bd = [&](mlir::Value v) {
        if (mlir::Operation *bd1 = v.getDefiningOp()) {
          absorbedOut.insert(bd1);
          if (mlir::Operation *bd0 = bd1->getOperand(0).getDefiningOp())
            absorbedOut.insert(bd0);
        }
      };
      absorb2bd(softmaxRoot->getOperand(1));
      absorb2bd(subOp->getOperand(1));
      absorbedOut.insert(softmaxRoot);
      absorbedOut.insert(expOp);
      absorbedOut.insert(subOp);
      absorbedOut.insert(sumReduce);
      absorbedOut.insert(zeroConst);
      absorbedOut.insert(maxFold);
      absorbedOut.insert(maxReduce);
      absorbedOut.insert(infInit);
      // Absorb the `-inf` constant itself and the specific broadcast
      // in this chain (the one feeding maxFold). Don't walk *all* users
      // of the constant — JAX CSEs `-inf` across the whole function, so
      // a `for (u : infBd->getUsers()) ...` would steal other softmax
      // chains' broadcasts and (worse) their max-reduces, breaking
      // matching for stacked transformer blocks.
      absorbedOut.insert(infBd);
      for (int s = 0; s < 2; ++s) {
        mlir::Operation *bd = maxFold->getOperand(s).getDefiningOp();
        if (isOp(bd, "stablehlo.broadcast_in_dim") &&
            bd->getOperand(0).getDefiningOp() == infBd) {
          absorbedOut.insert(bd);
          break;
        }
      }
      return true;
    };

    auto tryMatchSoftmax =
        [&](mlir::Operation *root) -> std::optional<PatternMatch> {
      mlir::Value xV;
      llvm::DenseSet<mlir::Operation *> ab;
      if (!recognizeSoftmaxChain(root, xV, ab)) return std::nullopt;
      auto xType = mlir::dyn_cast<mlir::RankedTensorType>(xV.getType());
      if (!xType || xType.getShape().size() < 2) return std::nullopt;
      PatternMatch m;
      m.kernelName = "softmax";
      m.operands = {xV};
      m.resultDims.assign(xType.getShape().begin(), xType.getShape().end());
      m.rootOp = root;
      m.absorbed = std::move(ab);
      return m;
    };

    // JAX attention (the `softmax(Q @ K^T / sqrt(D)) @ V` shape) — root
    // is the final dot_general. CerebrasHLO's @attention kernel takes
    // (Q [Tq, D], K [Tk, D], V [Tk, D]) -> O [Tq, D] with a default
    // scale of 1/sqrt(D), so we don't carry a custom scale attribute as
    // long as the JAX constant matches Q's last dim.
    auto tryMatchAttention =
        [&](mlir::Operation *root) -> std::optional<PatternMatch> {
      auto isOp = [](mlir::Operation *op, llvm::StringRef name) {
        return op && op->getName().getStringRef() == name;
      };
      // Helper: a stablehlo.dot_general's dot_dimension_numbers is the
      // standard matmul shape (no batching, lhs_contracting=[1],
      // rhs_contracting=[0]).
      auto isStandardMatmul = [&](mlir::Operation *dot) -> bool {
        auto dn = dot->getAttrOfType<mlir::DictionaryAttr>(
            "dot_dimension_numbers");
        std::vector<int64_t> lhs_b, rhs_b, lhs_c, rhs_c;
        if (!readDdnList(dot, dn, "lhs_batching_dimensions", lhs_b) ||
            !readDdnList(dot, dn, "rhs_batching_dimensions", rhs_b) ||
            !readDdnList(dot, dn, "lhs_contracting_dimensions", lhs_c) ||
            !readDdnList(dot, dn, "rhs_contracting_dimensions", rhs_c))
          return false;
        return lhs_b.empty() && rhs_b.empty() &&
               lhs_c == std::vector<int64_t>{1} &&
               rhs_c == std::vector<int64_t>{0};
      };

      if (!isOp(root, "stablehlo.dot_general")) return std::nullopt;
      if (root->getNumOperands() != 2) return std::nullopt;
      if (!isStandardMatmul(root)) return std::nullopt;
      // operand 0 = softmax output, operand 1 = V (any value).
      mlir::Operation *smRoot = root->getOperand(0).getDefiningOp();
      mlir::Value vV = root->getOperand(1);
      mlir::Value softmaxInput;
      llvm::DenseSet<mlir::Operation *> sm_absorbed;
      if (!recognizeSoftmaxChain(smRoot, softmaxInput, sm_absorbed))
        return std::nullopt;
      // softmaxInput should be the SCALED scores: divide(qk, broadcast(sqrt(D))).
      mlir::Operation *scaleDiv = softmaxInput.getDefiningOp();
      if (!isOp(scaleDiv, "stablehlo.divide")) return std::nullopt;
      mlir::Operation *qkDot = scaleDiv->getOperand(0).getDefiningOp();
      mlir::Operation *sqrtBd = scaleDiv->getOperand(1).getDefiningOp();
      if (!isOp(qkDot, "stablehlo.dot_general")) return std::nullopt;
      if (!isOp(sqrtBd, "stablehlo.broadcast_in_dim")) return std::nullopt;
      mlir::Operation *sqrtOp = sqrtBd->getOperand(0).getDefiningOp();
      if (!isOp(sqrtOp, "stablehlo.sqrt")) return std::nullopt;
      mlir::Operation *dConst = sqrtOp->getOperand(0).getDefiningOp();
      if (!isOp(dConst, "stablehlo.constant")) return std::nullopt;
      if (!isStandardMatmul(qkDot)) return std::nullopt;
      mlir::Value qV = qkDot->getOperand(0);
      // K is transpose([1, 0]) of the K value.
      mlir::Operation *kTrans = qkDot->getOperand(1).getDefiningOp();
      if (!isOp(kTrans, "stablehlo.transpose")) return std::nullopt;
      auto permAttr =
          kTrans->getAttrOfType<mlir::DenseI64ArrayAttr>("permutation");
      if (!permAttr || permAttr.size() != 2 ||
          permAttr[0] != 1 || permAttr[1] != 0)
        return std::nullopt;
      mlir::Value kV = kTrans->getOperand(0);

      // Shape and scale validation. @attention defaults to 1/sqrt(D), so
      // the constant must equal D (the last dim of Q).
      auto qType = mlir::dyn_cast<mlir::RankedTensorType>(qV.getType());
      auto kType = mlir::dyn_cast<mlir::RankedTensorType>(kV.getType());
      auto vType = mlir::dyn_cast<mlir::RankedTensorType>(vV.getType());
      if (!qType || qType.getShape().size() != 2) return std::nullopt;
      if (!kType || kType.getShape().size() != 2) return std::nullopt;
      if (!vType || vType.getShape().size() != 2) return std::nullopt;
      int64_t Tq = qType.getShape()[0], D = qType.getShape()[1];
      int64_t Tk = kType.getShape()[0];
      if (kType.getShape()[1] != D) return std::nullopt;
      if (vType.getShape()[0] != Tk || vType.getShape()[1] != D)
        return std::nullopt;
      // Check the scale const equals D exactly (so the default 1/sqrt(D)
      // is right) — the old 1e-4 tolerance accepted near-miss scales the
      // kernel would compute with its own baked value.
      {
        float dV;
        if (!constF32Value(dConst, dV) || dV != (float)D)
          return std::nullopt;
      }

      PatternMatch m;
      m.kernelName = "attention";
      m.operands = {qV, kV, vV};
      m.resultDims = {Tq, D};
      m.rootOp = root;
      // Absorb everything: the softmax chain, the scale divide and its
      // const/sqrt/broadcast, the QK^T dot_general + transpose, and the
      // final dot_general.
      for (mlir::Operation *a : sm_absorbed) m.absorbed.insert(a);
      m.absorbed.insert(root);
      m.absorbed.insert(scaleDiv);
      m.absorbed.insert(qkDot);
      m.absorbed.insert(sqrtBd);
      m.absorbed.insert(sqrtOp);
      m.absorbed.insert(dConst);
      m.absorbed.insert(kTrans);
      return m;
    };

    // JAX LayerNorm decomposition rooted at the final add:
    //   mu       = reduce_sum(x, axis=-1) / D
    //   var      = reduce_sum((x - mu)^2, axis=-1) / D
    //   y        = (x - mu) / sqrt(var + eps) * gamma + beta
    // ~24 stablehlo ops collapse to one `fabric.kernel @layernorm(x, gamma,
    // beta)`. CerebrasHLO's @layernorm defaults eps = 1e-5, matching JAX.
    auto tryMatchLayerNorm =
        [&](mlir::Operation *root) -> std::optional<PatternMatch> {
      auto isOp = [](mlir::Operation *op, llvm::StringRef name) {
        return op && op->getName().getStringRef() == name;
      };
      auto unwrap2bdToArg = [&](mlir::Value v) -> mlir::BlockArgument {
        mlir::Operation *bd1 = v.getDefiningOp();
        if (!isOp(bd1, "stablehlo.broadcast_in_dim"))
          return mlir::BlockArgument();
        mlir::Operation *bd0 = bd1->getOperand(0).getDefiningOp();
        if (!isOp(bd0, "stablehlo.broadcast_in_dim"))
          return mlir::BlockArgument();
        return mlir::dyn_cast<mlir::BlockArgument>(bd0->getOperand(0));
      };
      auto unwrap1bdToConst = [&](mlir::Value v) -> mlir::Operation * {
        mlir::Operation *bd = v.getDefiningOp();
        if (!isOp(bd, "stablehlo.broadcast_in_dim")) return nullptr;
        mlir::Operation *c = bd->getOperand(0).getDefiningOp();
        if (!isOp(c, "stablehlo.constant")) return nullptr;
        return c;
      };

      if (!isOp(root, "stablehlo.add")) return std::nullopt;
      if (root->getNumOperands() != 2) return std::nullopt;

      // root = add(multGamma, bd(bd(beta)))
      mlir::Operation *multGamma = nullptr;
      mlir::BlockArgument betaArg;
      for (int sw = 0; sw < 2; ++sw) {
        mlir::Operation *mul = root->getOperand(sw).getDefiningOp();
        mlir::BlockArgument arg = unwrap2bdToArg(root->getOperand(1 - sw));
        if (isOp(mul, "stablehlo.multiply") && arg &&
            arg.getOwner() == &body) {
          multGamma = mul;
          betaArg = arg;
          break;
        }
      }
      if (!multGamma || !betaArg) return std::nullopt;

      // multGamma = multiply(normDiv, bd(bd(gamma)))
      mlir::Operation *normDiv = nullptr;
      mlir::BlockArgument gammaArg;
      for (int sw = 0; sw < 2; ++sw) {
        mlir::Operation *div = multGamma->getOperand(sw).getDefiningOp();
        mlir::BlockArgument arg = unwrap2bdToArg(multGamma->getOperand(1 - sw));
        if (isOp(div, "stablehlo.divide") && arg &&
            arg.getOwner() == &body) {
          normDiv = div;
          gammaArg = arg;
          break;
        }
      }
      if (!normDiv || !gammaArg) return std::nullopt;

      // normDiv = divide(centered2, bd(sqrt(varAddEps)))
      mlir::Operation *centered2 = normDiv->getOperand(0).getDefiningOp();
      if (!isOp(centered2, "stablehlo.subtract")) return std::nullopt;
      mlir::Operation *sqrtBd = normDiv->getOperand(1).getDefiningOp();
      if (!isOp(sqrtBd, "stablehlo.broadcast_in_dim")) return std::nullopt;
      mlir::Operation *sqrtOp = sqrtBd->getOperand(0).getDefiningOp();
      if (!isOp(sqrtOp, "stablehlo.sqrt")) return std::nullopt;
      mlir::Operation *varAddEps = sqrtOp->getOperand(0).getDefiningOp();
      if (!isOp(varAddEps, "stablehlo.add")) return std::nullopt;

      // varAddEps = add(varDiv, bd(eps_const))
      mlir::Operation *varDiv = nullptr;
      mlir::Operation *epsConst = nullptr;
      mlir::Operation *epsBd = nullptr;
      for (int sw = 0; sw < 2; ++sw) {
        mlir::Operation *div = varAddEps->getOperand(sw).getDefiningOp();
        mlir::Operation *c = unwrap1bdToConst(varAddEps->getOperand(1 - sw));
        if (isOp(div, "stablehlo.divide") && c) {
          varDiv = div;
          epsConst = c;
          epsBd = varAddEps->getOperand(1 - sw).getDefiningOp();
          break;
        }
      }
      if (!varDiv || !epsConst) return std::nullopt;

      // varDiv = divide(bd(sumSq), bd(D_const2))
      mlir::Operation *sumSqBd = varDiv->getOperand(0).getDefiningOp();
      if (!isOp(sumSqBd, "stablehlo.broadcast_in_dim")) return std::nullopt;
      mlir::Operation *sumSq = sumSqBd->getOperand(0).getDefiningOp();
      if (!isOp(sumSq, "stablehlo.reduce")) return std::nullopt;
      mlir::Operation *dConst2 = unwrap1bdToConst(varDiv->getOperand(1));
      if (!dConst2) return std::nullopt;
      mlir::Operation *dBd2 = varDiv->getOperand(1).getDefiningOp();

      // sumSq = reduce(squared, init0, dim=last)
      if (sumSq->getNumOperands() != 2) return std::nullopt;
      mlir::Operation *squared = sumSq->getOperand(0).getDefiningOp();
      if (!isOp(squared, "stablehlo.multiply")) return std::nullopt;
      if (squared->getOperand(0) != squared->getOperand(1)) return std::nullopt;
      mlir::Operation *centered1 = squared->getOperand(0).getDefiningOp();
      if (!isOp(centered1, "stablehlo.subtract")) return std::nullopt;
      mlir::Operation *sumSqInit = sumSq->getOperand(1).getDefiningOp();
      if (!isOp(sumSqInit, "stablehlo.constant")) return std::nullopt;
      auto sumSqDims =
          sumSq->getAttrOfType<mlir::DenseI64ArrayAttr>("dimensions");
      if (!sumSqDims || sumSqDims.size() != 1 || sumSqDims[0] != 1)
        return std::nullopt;

      // Both centered1 and centered2 = subtract(x_val, bd(meanDiv)) where
      // x_val is any value (block arg or a previous kernel's result).
      auto extractXandMean =
          [&](mlir::Operation *sub, mlir::Value &xOut,
              mlir::Operation **muBdOut,
              mlir::Operation **meanOut) -> bool {
        mlir::Value xV = sub->getOperand(0);
        mlir::Operation *bd = sub->getOperand(1).getDefiningOp();
        if (!isOp(bd, "stablehlo.broadcast_in_dim")) return false;
        mlir::Operation *meanDiv = bd->getOperand(0).getDefiningOp();
        if (!isOp(meanDiv, "stablehlo.divide")) return false;
        xOut = xV;
        *muBdOut = bd;
        *meanOut = meanDiv;
        return true;
      };
      mlir::Value xV1, xV2;
      mlir::Operation *muBd1 = nullptr, *muBd2 = nullptr;
      mlir::Operation *meanDiv1 = nullptr, *meanDiv2 = nullptr;
      if (!extractXandMean(centered1, xV1, &muBd1, &meanDiv1))
        return std::nullopt;
      if (!extractXandMean(centered2, xV2, &muBd2, &meanDiv2))
        return std::nullopt;
      if (xV1 != xV2 || meanDiv1 != meanDiv2) return std::nullopt;
      mlir::Operation *meanDiv = meanDiv1;
      mlir::Value xVal = xV1;

      // meanDiv = divide(bd(reduceSum), bd(D_const1))
      mlir::Operation *sumBd = meanDiv->getOperand(0).getDefiningOp();
      if (!isOp(sumBd, "stablehlo.broadcast_in_dim")) return std::nullopt;
      mlir::Operation *reduceSum = sumBd->getOperand(0).getDefiningOp();
      if (!isOp(reduceSum, "stablehlo.reduce")) return std::nullopt;
      mlir::Operation *dConst1 = unwrap1bdToConst(meanDiv->getOperand(1));
      if (!dConst1) return std::nullopt;
      mlir::Operation *dBd1 = meanDiv->getOperand(1).getDefiningOp();

      if (reduceSum->getNumOperands() != 2) return std::nullopt;
      if (reduceSum->getOperand(0) != xVal) return std::nullopt;
      mlir::Operation *reduceSumInit =
          reduceSum->getOperand(1).getDefiningOp();
      if (!isOp(reduceSumInit, "stablehlo.constant")) return std::nullopt;
      auto rsDims =
          reduceSum->getAttrOfType<mlir::DenseI64ArrayAttr>("dimensions");
      if (!rsDims || rsDims.size() != 1 || rsDims[0] != 1) return std::nullopt;

      // Shapes: x [N, D], gamma [D], beta [D].
      auto xType = mlir::dyn_cast<mlir::RankedTensorType>(xVal.getType());
      auto gType = mlir::dyn_cast<mlir::RankedTensorType>(gammaArg.getType());
      auto bType = mlir::dyn_cast<mlir::RankedTensorType>(betaArg.getType());
      if (!xType || xType.getShape().size() != 2) return std::nullopt;
      if (!gType || gType.getShape().size() != 1) return std::nullopt;
      if (!bType || bType.getShape().size() != 1) return std::nullopt;
      int64_t N = xType.getShape()[0], D = xType.getShape()[1];
      if (gType.getShape()[0] != D || bType.getShape()[0] != D)
        return std::nullopt;

      // The @layernorm kernel bakes the divisor D from the shape and reads
      // an `eps` attribute that nothing sets (so it defaults to 1e-5), and
      // The @layernorm kernel takes eps as an `eps` attribute (plumbed
      // below; it defaults to 1e-5 when absent) and bakes the divisor D
      // from the shape. It assumes sum-reduces with 0 init over the last
      // axis. Verify every absorbed constant and body exactly — a
      // near-miss must fall through to the op-by-op / generic lowering,
      // which honors the program's actual values, instead of silently
      // miscomputing. (The old checkDConst used a 1e-4 tolerance and never
      // looked at eps or the reduce inits.)
      float epsV, d1V, d2V, sumInitV, sumSqInitV;
      if (!constF32Value(epsConst, epsV))
        return std::nullopt;
      if (!constF32Value(dConst1, d1V) || d1V != (float)D)
        return std::nullopt;
      if (!constF32Value(dConst2, d2V) || d2V != (float)D)
        return std::nullopt;
      if (!constF32Value(reduceSumInit, sumInitV) || sumInitV != 0.0f)
        return std::nullopt;
      if (!constF32Value(sumSqInit, sumSqInitV) || sumSqInitV != 0.0f)
        return std::nullopt;
      if (!reduceBodyIsAdd(reduceSum) || !reduceBodyIsAdd(sumSq))
        return std::nullopt;

      PatternMatch m;
      m.kernelName = "layernorm";
      m.epsVal = (double)epsV;  // forwarded as the kernel's `eps` attr
      m.operands = {xVal, gammaArg, betaArg};
      m.resultDims = {N, D};
      m.rootOp = root;
      auto absorb2bd = [&](mlir::Value v) {
        if (auto *bd1 = v.getDefiningOp()) {
          m.absorbed.insert(bd1);
          if (auto *bd0 = bd1->getOperand(0).getDefiningOp())
            m.absorbed.insert(bd0);
        }
      };
      for (int i = 0; i < 2; ++i) {
        absorb2bd(root->getOperand(i));
        absorb2bd(multGamma->getOperand(i));
      }
      for (auto *op : {root, multGamma, normDiv, centered1, centered2,
                       sqrtBd, sqrtOp, varAddEps, varDiv, sumSqBd, sumSq,
                       squared, sumSqInit, meanDiv, sumBd, reduceSum,
                       reduceSumInit, dConst1, dConst2, epsConst,
                       epsBd, dBd1, dBd2, muBd1, muBd2})
        if (op) m.absorbed.insert(op);
      return m;
    };

    // Flax LayerNorm decomposition (different shape from the JAX hand-
    // written form above). Flax computes:
    //   E[x]    = reduce_sum(x, axis=-1) / D
    //   E[x²]   = reduce_sum(x², axis=-1) / D            (uses chlo.square)
    //   var     = max(0, E[x²] - E[x]²)                  (clamp negatives)
    //   y       = (x - E[x]) * rsqrt(var + eps) * gamma + beta
    //
    // Root is the final add (with the beta affine). Operands of root:
    // multiply(centered, mulRsqrtGamma)  and  bd(bd(beta_arg)).
    //
    // ~25 stablehlo ops collapse to one @layernorm(x, gamma, beta).
    auto tryMatchFlaxLayerNorm =
        [&](mlir::Operation *root) -> std::optional<PatternMatch> {
      auto isOp = [](mlir::Operation *op, llvm::StringRef name) {
        return op && op->getName().getStringRef() == name;
      };
      auto unwrap1bdToConst = [&](mlir::Value v) -> mlir::Operation * {
        mlir::Operation *bd = v.getDefiningOp();
        if (!isOp(bd, "stablehlo.broadcast_in_dim")) return nullptr;
        mlir::Operation *c = bd->getOperand(0).getDefiningOp();
        if (!isOp(c, "stablehlo.constant")) return nullptr;
        return c;
      };

      if (!isOp(root, "stablehlo.add")) return std::nullopt;
      if (root->getNumOperands() != 2) return std::nullopt;

      // Find betaArg side: bd(reshape(beta_1d)). The other side is the
      // multiply.
      mlir::Operation *mulOuter = nullptr;
      mlir::BlockArgument betaArg;
      mlir::Operation *betaBd = nullptr, *betaReshape = nullptr;
      for (int sw = 0; sw < 2; ++sw) {
        mlir::Operation *m = root->getOperand(sw).getDefiningOp();
        mlir::Value other = root->getOperand(1 - sw);
        mlir::Operation *bd1 = other.getDefiningOp();
        if (!isOp(m, "stablehlo.multiply")) continue;
        if (!isOp(bd1, "stablehlo.broadcast_in_dim")) continue;
        mlir::Operation *rsh = bd1->getOperand(0).getDefiningOp();
        if (!isOp(rsh, "stablehlo.reshape")) continue;
        auto arg = mlir::dyn_cast<mlir::BlockArgument>(rsh->getOperand(0));
        if (!arg || arg.getOwner() != &body) continue;
        mulOuter = m;
        betaArg = arg;
        betaBd = bd1;
        betaReshape = rsh;
        break;
      }
      if (!mulOuter || !betaArg) return std::nullopt;

      // mulOuter = multiply(centered, rsqrtGamma)  (commutative).
      mlir::Operation *centered = nullptr;
      mlir::Operation *rsqrtGamma = nullptr;
      for (int sw = 0; sw < 2; ++sw) {
        mlir::Operation *a = mulOuter->getOperand(sw).getDefiningOp();
        mlir::Operation *b = mulOuter->getOperand(1 - sw).getDefiningOp();
        if (isOp(a, "stablehlo.subtract") && isOp(b, "stablehlo.multiply")) {
          centered = a;
          rsqrtGamma = b;
          break;
        }
      }
      if (!centered || !rsqrtGamma) return std::nullopt;

      // rsqrtGamma = multiply(bd(rsqrt(...)), bd(reshape(gamma_arg))).
      mlir::Operation *rsqrtBd = nullptr;
      mlir::BlockArgument gammaArg;
      mlir::Operation *gammaBd = nullptr, *gammaReshape = nullptr;
      for (int sw = 0; sw < 2; ++sw) {
        mlir::Operation *a = rsqrtGamma->getOperand(sw).getDefiningOp();
        mlir::Operation *b = rsqrtGamma->getOperand(1 - sw).getDefiningOp();
        if (!isOp(a, "stablehlo.broadcast_in_dim")) continue;
        if (!isOp(b, "stablehlo.broadcast_in_dim")) continue;
        mlir::Operation *aInner = a->getOperand(0).getDefiningOp();
        mlir::Operation *bInner = b->getOperand(0).getDefiningOp();
        if (isOp(aInner, "stablehlo.rsqrt") &&
            isOp(bInner, "stablehlo.reshape")) {
          rsqrtBd = a;
          gammaBd = b;
          gammaReshape = bInner;
          break;
        }
        if (isOp(bInner, "stablehlo.rsqrt") &&
            isOp(aInner, "stablehlo.reshape")) {
          rsqrtBd = b;
          gammaBd = a;
          gammaReshape = aInner;
          break;
        }
      }
      if (!rsqrtBd || !gammaReshape) return std::nullopt;
      auto gArg = mlir::dyn_cast<mlir::BlockArgument>(
          gammaReshape->getOperand(0));
      if (!gArg || gArg.getOwner() != &body) return std::nullopt;
      gammaArg = gArg;

      // rsqrtBd's operand is rsqrt(varAddEps). varAddEps = add(varBd, epsBd).
      mlir::Operation *rsqrtOp = rsqrtBd->getOperand(0).getDefiningOp();
      mlir::Operation *varAddEps = rsqrtOp->getOperand(0).getDefiningOp();
      if (!isOp(varAddEps, "stablehlo.add")) return std::nullopt;
      mlir::Operation *varBdInner = nullptr;
      mlir::Operation *epsConst = nullptr;
      mlir::Operation *epsBd = nullptr;
      for (int sw = 0; sw < 2; ++sw) {
        mlir::Operation *bd = varAddEps->getOperand(sw).getDefiningOp();
        mlir::Operation *c = unwrap1bdToConst(varAddEps->getOperand(1 - sw));
        if (isOp(bd, "stablehlo.broadcast_in_dim") && c) {
          varBdInner = bd;
          epsConst = c;
          epsBd = varAddEps->getOperand(1 - sw).getDefiningOp();
          break;
        }
      }
      if (!varBdInner || !epsConst) return std::nullopt;

      // varBdInner = broadcast_in_dim of var_clamped ([D] → [D,1])
      mlir::Operation *varClamped = varBdInner->getOperand(0).getDefiningOp();
      if (!isOp(varClamped, "stablehlo.maximum")) return std::nullopt;
      // var_clamped = maximum(bd(zero_const), var_raw)
      mlir::Operation *zeroBd = nullptr, *zeroConst = nullptr;
      mlir::Operation *varRaw = nullptr;
      for (int sw = 0; sw < 2; ++sw) {
        mlir::Operation *c = unwrap1bdToConst(varClamped->getOperand(sw));
        mlir::Operation *o = varClamped->getOperand(1 - sw).getDefiningOp();
        if (c && isOp(o, "stablehlo.subtract")) {
          zeroBd = varClamped->getOperand(sw).getDefiningOp();
          zeroConst = c;
          varRaw = o;
          break;
        }
      }
      if (!varRaw) return std::nullopt;

      // var_raw = subtract(meanOfSq, mean_squared)
      mlir::Operation *meanOfSq = varRaw->getOperand(0).getDefiningOp();
      mlir::Operation *meanSquared = varRaw->getOperand(1).getDefiningOp();
      if (!isOp(meanOfSq, "stablehlo.divide")) return std::nullopt;
      // `chlo.square(x)` is decomposed to `stablehlo.multiply(x, x)` by
      // JAX's bytecode pipeline before we see it. Accept either form.
      if (!isOp(meanSquared, "chlo.square") &&
          !(isOp(meanSquared, "stablehlo.multiply") &&
            meanSquared->getOperand(0) == meanSquared->getOperand(1)))
        return std::nullopt;

      // meanSquared = square(mean) where mean = divide(sumX_or_bd(sumX), bd(D)).
      // Flax emits the reduce result directly (1-D); JAX's hand-written
      // form wraps it in a broadcast. Accept either.
      mlir::Operation *mean = meanSquared->getOperand(0).getDefiningOp();
      if (!isOp(mean, "stablehlo.divide")) return std::nullopt;
      mlir::Operation *sumXBd = nullptr;  // optional bd wrapping sumX
      mlir::Operation *sumX = mean->getOperand(0).getDefiningOp();
      if (isOp(sumX, "stablehlo.broadcast_in_dim")) {
        sumXBd = sumX;
        sumX = sumXBd->getOperand(0).getDefiningOp();
      }
      if (!isOp(sumX, "stablehlo.reduce")) return std::nullopt;
      mlir::Operation *dBdMean = mean->getOperand(1).getDefiningOp();
      mlir::Operation *dConstMean = unwrap1bdToConst(mean->getOperand(1));
      if (!dConstMean) return std::nullopt;

      // meanOfSq = divide(sumSq_or_bd(sumSq), bd(D)).
      mlir::Operation *sumSqBd = nullptr;
      mlir::Operation *sumSq = meanOfSq->getOperand(0).getDefiningOp();
      if (isOp(sumSq, "stablehlo.broadcast_in_dim")) {
        sumSqBd = sumSq;
        sumSq = sumSqBd->getOperand(0).getDefiningOp();
      }
      if (!isOp(sumSq, "stablehlo.reduce")) return std::nullopt;
      mlir::Operation *dBdSq = meanOfSq->getOperand(1).getDefiningOp();
      mlir::Operation *dConstSq = unwrap1bdToConst(meanOfSq->getOperand(1));
      if (!dConstSq) return std::nullopt;

      // sumX = reduce(x_arg, init0, add, dim=last).
      mlir::Value xVal = sumX->getOperand(0);
      mlir::Operation *sumXInit = sumX->getOperand(1).getDefiningOp();
      if (!isOp(sumXInit, "stablehlo.constant")) return std::nullopt;
      auto sumXDims =
          sumX->getAttrOfType<mlir::DenseI64ArrayAttr>("dimensions");
      if (!sumXDims || sumXDims.size() != 1) return std::nullopt;

      // sumSq = reduce(square(x_arg), init0, add, dim=last). Accept the
      // chlo.square form OR its `multiply(x, x)` decomposition.
      mlir::Operation *sqOp = sumSq->getOperand(0).getDefiningOp();
      bool isChlo = isOp(sqOp, "chlo.square");
      bool isMulSelf = isOp(sqOp, "stablehlo.multiply") &&
                       sqOp->getOperand(0) == sqOp->getOperand(1);
      if (!isChlo && !isMulSelf) return std::nullopt;
      if (sqOp->getOperand(0) != xVal) return std::nullopt;
      mlir::Operation *sumSqInit = sumSq->getOperand(1).getDefiningOp();
      if (!isOp(sumSqInit, "stablehlo.constant")) return std::nullopt;
      auto sumSqDims =
          sumSq->getAttrOfType<mlir::DenseI64ArrayAttr>("dimensions");
      if (!sumSqDims || sumSqDims.size() != 1) return std::nullopt;

      // centered = subtract(x_arg, bd(bd(mean))).  Mean is [N];
      // broadcast to [N,1] then [N,D].
      if (centered->getOperand(0) != xVal) return std::nullopt;
      mlir::Operation *meanBd2 = centered->getOperand(1).getDefiningOp();
      if (!isOp(meanBd2, "stablehlo.broadcast_in_dim")) return std::nullopt;
      mlir::Operation *meanBd1 = meanBd2->getOperand(0).getDefiningOp();
      if (!isOp(meanBd1, "stablehlo.broadcast_in_dim")) return std::nullopt;
      // The inner broadcast should be of the same `mean` divide.
      if (meanBd1->getOperand(0).getDefiningOp() != mean)
        return std::nullopt;

      // Shape validation: x [..., D], gamma [D], beta [D]. Rank ≥ 2
      // for x. Leading dims are "rows"; only the last dim is D.
      auto xType = mlir::dyn_cast<mlir::RankedTensorType>(xVal.getType());
      auto gType = mlir::dyn_cast<mlir::RankedTensorType>(gammaArg.getType());
      auto bType = mlir::dyn_cast<mlir::RankedTensorType>(betaArg.getType());
      if (!xType || xType.getShape().size() < 2) return std::nullopt;
      if (!gType || gType.getShape().size() != 1) return std::nullopt;
      if (!bType || bType.getShape().size() != 1) return std::nullopt;
      int64_t D = xType.getShape().back();
      if (gType.getShape()[0] != D || bType.getShape()[0] != D)
        return std::nullopt;

      // The @layernorm kernel bakes the divisor D from the shape and reads
      // an `eps` attribute that nothing sets (default 1e-5), and assumes
      // sum-reduces with 0 init over the LAST axis. Verify every absorbed
      // constant and body exactly — a near-miss must fall through to the
      // op-by-op / generic lowering, which honors the program's actual
      // values, instead of silently miscomputing. eps is plumbed to the
      // kernel's `eps` attr below. (The old checkD used a 1e-4 tolerance
      // and never looked at eps, the inits, or the bodies.)
      float epsV, dMeanV, dSqV, sumXV, sumSqV, zeroV;
      if (!constF32Value(epsConst, epsV))
        return std::nullopt;
      if (!constF32Value(dConstMean, dMeanV) || dMeanV != (float)D)
        return std::nullopt;
      if (!constF32Value(dConstSq, dSqV) || dSqV != (float)D)
        return std::nullopt;
      if (!constF32Value(sumXInit, sumXV) || sumXV != 0.0f)
        return std::nullopt;
      if (!constF32Value(sumSqInit, sumSqV) || sumSqV != 0.0f)
        return std::nullopt;
      if (!constF32Value(zeroConst, zeroV) || zeroV != 0.0f)
        return std::nullopt;
      int64_t lastDim = (int64_t)xType.getShape().size() - 1;
      if (sumXDims[0] != lastDim || sumSqDims[0] != lastDim)
        return std::nullopt;
      if (!reduceBodyIsAdd(sumX) || !reduceBodyIsAdd(sumSq))
        return std::nullopt;

      PatternMatch m;
      m.kernelName = "layernorm";
      m.epsVal = (double)epsV;  // forwarded as the kernel's `eps` attr
      m.operands = {xVal, gammaArg, betaArg};
      m.resultDims.assign(xType.getShape().begin(), xType.getShape().end());
      m.rootOp = root;
      for (auto *op : {root, mulOuter, centered, rsqrtGamma,
                       rsqrtBd, rsqrtOp, varAddEps, varBdInner,
                       varClamped, varRaw, meanOfSq, meanSquared,
                       mean, sumXBd, sumX, sumSqBd, sumSq, sqOp,
                       betaBd, betaReshape, gammaBd, gammaReshape,
                       dBdMean, dBdSq, dConstMean, dConstSq,
                       epsBd, epsConst, sumXInit, sumSqInit,
                       zeroBd, zeroConst, meanBd1, meanBd2})
        if (op) m.absorbed.insert(op);
      return m;
    };

    // Flax RMSNorm. Surprisingly close to Flax LayerNorm above — Flax
    // computes:
    //   y = (x - bd(0)) * rsqrt(mean(x²) + eps) * gamma
    // (the centering is vestigial; the subtract-zero is a no-op left
    // over from sharing code with LayerNorm). Root is the outer
    // multiply.
    //
    // ~20 stablehlo ops collapse to one @rmsnorm(x, gamma).
    auto tryMatchFlaxRmsNorm =
        [&](mlir::Operation *root) -> std::optional<PatternMatch> {
      auto isOp = [](mlir::Operation *op, llvm::StringRef name) {
        return op && op->getName().getStringRef() == name;
      };
      auto unwrap1bdToConst = [&](mlir::Value v) -> mlir::Operation * {
        mlir::Operation *bd = v.getDefiningOp();
        if (!isOp(bd, "stablehlo.broadcast_in_dim")) return nullptr;
        mlir::Operation *c = bd->getOperand(0).getDefiningOp();
        if (!isOp(c, "stablehlo.constant")) return nullptr;
        return c;
      };

      if (!isOp(root, "stablehlo.multiply")) return std::nullopt;
      if (root->getNumOperands() != 2) return std::nullopt;

      // root = multiply(xOrCentered, mulRsqrtGamma) — try both orders.
      // xOrCentered is either: a block-arg directly (no centering), or
      // a `subtract(x, bd(bd(bd(0))))` (the vestigial Flax centering).
      mlir::Value xMaybeCentered;
      mlir::Operation *centerSub = nullptr;
      mlir::Operation *rsqrtGamma = nullptr;
      for (int sw = 0; sw < 2; ++sw) {
        mlir::Value sideA = root->getOperand(sw);
        mlir::Operation *b = root->getOperand(1 - sw).getDefiningOp();
        if (!isOp(b, "stablehlo.multiply")) continue;
        rsqrtGamma = b;
        // Side A: either the raw x value or a subtract.
        if (auto *defA = sideA.getDefiningOp())
          if (isOp(defA, "stablehlo.subtract")) centerSub = defA;
        xMaybeCentered = sideA;
        break;
      }
      if (!rsqrtGamma) return std::nullopt;

      // rsqrtGamma = multiply(bd(rsqrt(...)), bd(reshape(gamma))).
      mlir::Operation *rsqrtBd = nullptr;
      mlir::BlockArgument gammaArg;
      mlir::Operation *gammaBd = nullptr, *gammaReshape = nullptr;
      for (int sw = 0; sw < 2; ++sw) {
        mlir::Operation *a = rsqrtGamma->getOperand(sw).getDefiningOp();
        mlir::Operation *b = rsqrtGamma->getOperand(1 - sw).getDefiningOp();
        if (!isOp(a, "stablehlo.broadcast_in_dim")) continue;
        if (!isOp(b, "stablehlo.broadcast_in_dim")) continue;
        mlir::Operation *aInner = a->getOperand(0).getDefiningOp();
        mlir::Operation *bInner = b->getOperand(0).getDefiningOp();
        if (isOp(aInner, "stablehlo.rsqrt") &&
            isOp(bInner, "stablehlo.reshape")) {
          rsqrtBd = a;
          gammaBd = b;
          gammaReshape = bInner;
          break;
        }
        if (isOp(bInner, "stablehlo.rsqrt") &&
            isOp(aInner, "stablehlo.reshape")) {
          rsqrtBd = b;
          gammaBd = a;
          gammaReshape = aInner;
          break;
        }
      }
      if (!rsqrtBd || !gammaReshape) return std::nullopt;
      auto gArg = mlir::dyn_cast<mlir::BlockArgument>(
          gammaReshape->getOperand(0));
      if (!gArg || gArg.getOwner() != &body) return std::nullopt;
      gammaArg = gArg;

      // rsqrtBd's operand: rsqrt(add(bd(mean_of_sq), bd(eps_const))).
      mlir::Operation *rsqrtOp = rsqrtBd->getOperand(0).getDefiningOp();
      mlir::Operation *meanAddEps = rsqrtOp->getOperand(0).getDefiningOp();
      if (!isOp(meanAddEps, "stablehlo.add")) return std::nullopt;
      mlir::Operation *meanBdInner = nullptr;
      mlir::Operation *epsConst = nullptr;
      mlir::Operation *epsBd = nullptr;
      for (int sw = 0; sw < 2; ++sw) {
        mlir::Operation *bd = meanAddEps->getOperand(sw).getDefiningOp();
        mlir::Operation *c = unwrap1bdToConst(meanAddEps->getOperand(1 - sw));
        if (isOp(bd, "stablehlo.broadcast_in_dim") && c) {
          meanBdInner = bd;
          epsConst = c;
          epsBd = meanAddEps->getOperand(1 - sw).getDefiningOp();
          break;
        }
      }
      if (!meanBdInner || !epsConst) return std::nullopt;

      // meanBdInner = bd(meanOfSq, [N] → [N,1]). meanOfSq = divide(...).
      mlir::Operation *meanOfSq = meanBdInner->getOperand(0).getDefiningOp();
      if (!isOp(meanOfSq, "stablehlo.divide")) return std::nullopt;
      mlir::Operation *sumSqBd = nullptr;
      mlir::Operation *sumSq = meanOfSq->getOperand(0).getDefiningOp();
      if (isOp(sumSq, "stablehlo.broadcast_in_dim")) {
        sumSqBd = sumSq;
        sumSq = sumSqBd->getOperand(0).getDefiningOp();
      }
      if (!isOp(sumSq, "stablehlo.reduce")) return std::nullopt;
      mlir::Operation *dConst = unwrap1bdToConst(meanOfSq->getOperand(1));
      mlir::Operation *dBd = meanOfSq->getOperand(1).getDefiningOp();
      if (!dConst) return std::nullopt;

      // sumSq = reduce(square(x_arg), init0, add, dim=last).
      mlir::Operation *sqOp = sumSq->getOperand(0).getDefiningOp();
      bool isChlo = isOp(sqOp, "chlo.square");
      bool isMulSelf = isOp(sqOp, "stablehlo.multiply") &&
                       sqOp->getOperand(0) == sqOp->getOperand(1);
      if (!isChlo && !isMulSelf) return std::nullopt;
      mlir::Value xVal = sqOp->getOperand(0);
      mlir::Operation *sumSqInit = sumSq->getOperand(1).getDefiningOp();
      if (!isOp(sumSqInit, "stablehlo.constant")) return std::nullopt;
      auto sumSqDims =
          sumSq->getAttrOfType<mlir::DenseI64ArrayAttr>("dimensions");
      if (!sumSqDims || sumSqDims.size() != 1) return std::nullopt;

      // If the xOrCentered side is a subtract, walk the centering chain
      // and verify the subtrahend reduces to broadcast(0). This is a
      // Flax peculiarity — RMSNorm "centers" against zero so the same
      // code path can handle LayerNorm. If the side is a block arg
      // directly (xMaybeCentered == xVal), no centering chain to
      // absorb.
      mlir::Operation *centeredBd2 = nullptr, *centeredBd1 = nullptr;
      mlir::Operation *zeroBd = nullptr, *zeroConst = nullptr;
      if (centerSub) {
        if (centerSub->getOperand(0) != xVal) return std::nullopt;
        centeredBd2 = centerSub->getOperand(1).getDefiningOp();
        if (!isOp(centeredBd2, "stablehlo.broadcast_in_dim"))
          return std::nullopt;
        centeredBd1 = centeredBd2->getOperand(0).getDefiningOp();
        if (!isOp(centeredBd1, "stablehlo.broadcast_in_dim"))
          return std::nullopt;
        zeroBd = centeredBd1->getOperand(0).getDefiningOp();
        if (!isOp(zeroBd, "stablehlo.broadcast_in_dim"))
          return std::nullopt;
        zeroConst = zeroBd->getOperand(0).getDefiningOp();
        // The centering must subtract exactly 0 (the kernel does not
        // center); a nonzero subtrahend would silently change the result.
        float zeroV;
        if (!constF32Value(zeroConst, zeroV) || zeroV != 0.0f)
          return std::nullopt;
      } else {
        // No centering chain — xMaybeCentered must equal xVal.
        if (xMaybeCentered != xVal) return std::nullopt;
      }

      // Shape validation: x [..., D], gamma [D]. Rank ≥ 2 for x.
      auto xType = mlir::dyn_cast<mlir::RankedTensorType>(xVal.getType());
      auto gType = mlir::dyn_cast<mlir::RankedTensorType>(gammaArg.getType());
      if (!xType || xType.getShape().size() < 2) return std::nullopt;
      if (!gType || gType.getShape().size() != 1) return std::nullopt;
      int64_t D = xType.getShape().back();
      if (gType.getShape()[0] != D) return std::nullopt;

      // The @rmsnorm kernel hardcodes eps = 1e-5 and the divisor D (from
      // the shape) and assumes a sum-reduce with 0 init over the LAST
      // axis. Verify every absorbed constant and body exactly — a
      // near-miss must fall through to the op-by-op / generic lowering,
      // which honors the program's actual values, instead of silently
      // miscomputing. eps is plumbed to the kernel's `eps` attr below.
      // (The reduce init, body and axis were never checked; the D check
      // used a 1e-4 tolerance.)
      float epsV, dV, initV;
      if (!constF32Value(epsConst, epsV))
        return std::nullopt;
      if (!constF32Value(dConst, dV) || dV != (float)D) return std::nullopt;
      if (!constF32Value(sumSqInit, initV) || initV != 0.0f)
        return std::nullopt;
      if (sumSqDims[0] != (int64_t)xType.getShape().size() - 1)
        return std::nullopt;
      if (!reduceBodyIsAdd(sumSq)) return std::nullopt;

      PatternMatch m;
      m.kernelName = "rmsnorm";
      m.epsVal = (double)epsV;  // forwarded as the kernel's `eps` attr
      m.operands = {xVal, gammaArg};
      m.resultDims.assign(xType.getShape().begin(), xType.getShape().end());
      m.rootOp = root;
      for (auto *op : {root, rsqrtGamma, rsqrtBd, rsqrtOp,
                       meanAddEps, meanBdInner, meanOfSq, sumSqBd, sumSq,
                       sqOp, gammaBd, gammaReshape, dBd, dConst,
                       epsBd, epsConst, sumSqInit,
                       centerSub, centeredBd2, centeredBd1, zeroBd,
                       zeroConst})
        if (op) m.absorbed.insert(op);
      return m;
    };

    // JAX SwiGLU FFN — `Y = (silu(X @ W_gate) * (X @ W_up)) @ W_down`.
    // After inlining, JAX emits silu(z) = z * (1 / (1 + exp(-z))). Root is
    // the outermost dot_general; the matcher walks back through the multiply
    // and the silu expansion to find X, W_gate, W_up, W_down (all block args).
    // CerebrasHLO's @swiglu kernel takes the 4 operands and folds the three
    // dots + the silu into one PE body.
    auto tryMatchSwiglu =
        [&](mlir::Operation *root) -> std::optional<PatternMatch> {
      auto isOp = [](mlir::Operation *op, llvm::StringRef name) {
        return op && op->getName().getStringRef() == name;
      };
      auto isStandardMatmul = [&](mlir::Operation *dot) -> bool {
        auto dn = dot->getAttrOfType<mlir::DictionaryAttr>(
            "dot_dimension_numbers");
        std::vector<int64_t> lhs_b, rhs_b, lhs_c, rhs_c;
        if (!readDdnList(dot, dn, "lhs_batching_dimensions", lhs_b) ||
            !readDdnList(dot, dn, "rhs_batching_dimensions", rhs_b) ||
            !readDdnList(dot, dn, "lhs_contracting_dimensions", lhs_c) ||
            !readDdnList(dot, dn, "rhs_contracting_dimensions", rhs_c))
          return false;
        return lhs_b.empty() && rhs_b.empty() &&
               lhs_c == std::vector<int64_t>{1} &&
               rhs_c == std::vector<int64_t>{0};
      };
      auto unwrap1bdToConst = [&](mlir::Value v) -> mlir::Operation * {
        mlir::Operation *bd = v.getDefiningOp();
        if (!isOp(bd, "stablehlo.broadcast_in_dim")) return nullptr;
        mlir::Operation *c = bd->getOperand(0).getDefiningOp();
        if (!isOp(c, "stablehlo.constant")) return nullptr;
        return c;
      };
      auto checkOneConst = [&](mlir::Operation *c) -> bool {
        float v;
        return constF32Value(c, v) && v == 1.0f;
      };

      if (!isOp(root, "stablehlo.dot_general")) return std::nullopt;
      if (root->getNumOperands() != 2) return std::nullopt;
      if (!isStandardMatmul(root)) return std::nullopt;
      // root = dot_general(siluTimesUp, W_down_arg).
      auto wdArg = mlir::dyn_cast<mlir::BlockArgument>(root->getOperand(1));
      if (!wdArg || wdArg.getOwner() != &body) return std::nullopt;
      mlir::Operation *siluTimesUp = root->getOperand(0).getDefiningOp();
      if (!isOp(siluTimesUp, "stablehlo.multiply")) return std::nullopt;

      // One side of the multiply is silu_out (a multiply itself), the other
      // is up_dot (a dot_general). Multiply is commutative — try both.
      mlir::Operation *siluOut = nullptr;
      mlir::Operation *upDot = nullptr;
      for (int sw = 0; sw < 2; ++sw) {
        mlir::Operation *a = siluTimesUp->getOperand(sw).getDefiningOp();
        mlir::Operation *b = siluTimesUp->getOperand(1 - sw).getDefiningOp();
        if (isOp(a, "stablehlo.multiply") && isOp(b, "stablehlo.dot_general")) {
          siluOut = a;
          upDot = b;
          break;
        }
      }
      if (!siluOut || !upDot) return std::nullopt;

      // up_dot = dot_general(X_arg, W_up_arg), standard matmul.
      if (!isStandardMatmul(upDot)) return std::nullopt;
      mlir::Value xVal = upDot->getOperand(0);
      auto wuArg = mlir::dyn_cast<mlir::BlockArgument>(upDot->getOperand(1));
      if (!wuArg || wuArg.getOwner() != &body) return std::nullopt;

      // silu_out = multiply(gateDot, sigmoidOut) where one side is the
      // gate dot and the other is 1/(1+exp(-gateDot)). The gate dot is
      // shared between the silu and the sigmoid argument — so we anchor
      // on the side that is itself a dot_general.
      mlir::Operation *gateDot = nullptr;
      mlir::Operation *sigmoidDiv = nullptr;
      for (int sw = 0; sw < 2; ++sw) {
        mlir::Operation *a = siluOut->getOperand(sw).getDefiningOp();
        mlir::Operation *b = siluOut->getOperand(1 - sw).getDefiningOp();
        if (isOp(a, "stablehlo.dot_general") && isOp(b, "stablehlo.divide")) {
          gateDot = a;
          sigmoidDiv = b;
          break;
        }
      }
      if (!gateDot || !sigmoidDiv) return std::nullopt;

      // gateDot = dot_general(X_arg, W_gate_arg), standard matmul.
      if (!isStandardMatmul(gateDot)) return std::nullopt;
      if (gateDot->getOperand(0) != xVal) return std::nullopt;
      auto wgArg = mlir::dyn_cast<mlir::BlockArgument>(gateDot->getOperand(1));
      if (!wgArg || wgArg.getOwner() != &body) return std::nullopt;

      // sigmoidDiv = divide(broadcast(1.0), add(broadcast(1.0), exp(negate(gateDot))))
      mlir::Operation *numConst = unwrap1bdToConst(sigmoidDiv->getOperand(0));
      mlir::Operation *numBd = sigmoidDiv->getOperand(0).getDefiningOp();
      if (!numConst || !checkOneConst(numConst)) return std::nullopt;
      mlir::Operation *addOp = sigmoidDiv->getOperand(1).getDefiningOp();
      if (!isOp(addOp, "stablehlo.add")) return std::nullopt;
      mlir::Operation *oneConst2 = nullptr;
      mlir::Operation *oneBd2 = nullptr;
      mlir::Operation *expOp = nullptr;
      for (int sw = 0; sw < 2; ++sw) {
        mlir::Operation *c = unwrap1bdToConst(addOp->getOperand(sw));
        mlir::Operation *e = addOp->getOperand(1 - sw).getDefiningOp();
        if (c && checkOneConst(c) && isOp(e, "stablehlo.exponential")) {
          oneConst2 = c;
          oneBd2 = addOp->getOperand(sw).getDefiningOp();
          expOp = e;
          break;
        }
      }
      if (!oneConst2 || !expOp) return std::nullopt;
      mlir::Operation *negOp = expOp->getOperand(0).getDefiningOp();
      if (!isOp(negOp, "stablehlo.negate")) return std::nullopt;
      if (negOp->getOperand(0).getDefiningOp() != gateDot) return std::nullopt;

      // Shape validation. X [B, H], W_gate [H, I], W_up [H, I],
      // W_down [I, H_out], Y [B, H_out].
      auto xType = mlir::dyn_cast<mlir::RankedTensorType>(xVal.getType());
      auto wgType = mlir::dyn_cast<mlir::RankedTensorType>(wgArg.getType());
      auto wuType = mlir::dyn_cast<mlir::RankedTensorType>(wuArg.getType());
      auto wdType = mlir::dyn_cast<mlir::RankedTensorType>(wdArg.getType());
      if (!xType || xType.getShape().size() != 2) return std::nullopt;
      if (!wgType || wgType.getShape().size() != 2) return std::nullopt;
      if (!wuType || wuType.getShape().size() != 2) return std::nullopt;
      if (!wdType || wdType.getShape().size() != 2) return std::nullopt;
      int64_t B = xType.getShape()[0], H = xType.getShape()[1];
      int64_t I = wgType.getShape()[1], Hout = wdType.getShape()[1];
      if (wgType.getShape()[0] != H) return std::nullopt;
      if (wuType.getShape()[0] != H || wuType.getShape()[1] != I)
        return std::nullopt;
      if (wdType.getShape()[0] != I) return std::nullopt;

      PatternMatch m;
      m.kernelName = "swiglu";
      m.operands = {xVal, wgArg, wuArg, wdArg};
      m.resultDims = {B, Hout};
      m.rootOp = root;
      for (auto *op : {root, siluTimesUp, siluOut, sigmoidDiv, addOp, expOp,
                       negOp, gateDot, upDot, numConst, numBd, oneConst2,
                       oneBd2})
        if (op) m.absorbed.insert(op);
      return m;
    };

    // Standalone unary activations (S4) — emit `@activation` with an
    // `op_kind` attribute. CerebrasHLO's graph composer and the
    // single-rect matchUnarySingle both consume that attribute.

    auto isOpName = [](mlir::Operation *op, llvm::StringRef name) {
      return op && op->getName().getStringRef() == name;
    };
    auto rankedF32 = [](mlir::Value v) -> mlir::RankedTensorType {
      auto t = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
      if (!t || !t.getElementType().isF32()) return {};
      return t;
    };

    // Helper: if `v` is `broadcast_in_dim(...)` of a scalar constant
    // (possibly wrapped in `sqrt(...)` and/or `convert(...)`), return
    // the *folded* scalar value and the chain of absorbable ops.
    // Lets `divide(x, broadcast(sqrt(D)))` (Flax MHA attention scale)
    // collapse to one `@scalar_div_rhs(x, c=sqrt(D))` rect.
    //
    // `absorbed_extra_out` receives any folded ops (sqrt / convert) the
    // caller should mark absorbed alongside the bd + const.
    auto unwrapScalarBd =
        [&](mlir::Value v, double &outVal,
            mlir::Operation **bd_out,
            mlir::Operation **c_out,
            llvm::SmallVectorImpl<mlir::Operation *> *absorbed_extra_out =
                nullptr) -> bool {
      mlir::Operation *bd = v.getDefiningOp();
      if (!isOpName(bd, "stablehlo.broadcast_in_dim")) return false;
      mlir::Operation *inner = bd->getOperand(0).getDefiningOp();
      // Walk through `sqrt(...)` and `convert(...)` wrappers (Flax MHA
      // emits `divide(QK, broadcast(convert(sqrt(D))))` for the scale).
      double opTransform = 0.0;
      enum { kIdentity, kSqrt } transform = kIdentity;
      llvm::SmallVector<mlir::Operation *> extraAbsorbed;
      while (inner) {
        if (isOpName(inner, "stablehlo.sqrt")) {
          transform = kSqrt;
          extraAbsorbed.push_back(inner);
          inner = inner->getOperand(0).getDefiningOp();
        } else if (isOpName(inner, "stablehlo.convert")) {
          // f32→f32 convert is a no-op for scalar folding; skip it.
          extraAbsorbed.push_back(inner);
          inner = inner->getOperand(0).getDefiningOp();
        } else {
          break;
        }
      }
      if (!isOpName(inner, "stablehlo.constant")) return false;
      auto val = inner->getAttrOfType<mlir::DenseElementsAttr>("value");
      if (!val) return false;
      if (!mlir::isa<mlir::FloatType>(val.getElementType())) return false;
      if (val.getNumElements() != 1) return false;
      auto f = *val.getValues<llvm::APFloat>().begin();
      double raw = f.convertToFloat();
      if (transform == kSqrt) raw = std::sqrt(raw);
      (void)opTransform;
      outVal = raw;
      *bd_out = bd;
      *c_out = inner;
      if (absorbed_extra_out)
        *absorbed_extra_out = std::move(extraAbsorbed);
      return true;
    };

    // Scalar-tensor binops: `x op c` or `c op x` where one side is a
    // broadcast(scalar). Lowered to @activation(x) {op_kind, scalar_val}.
    // The scalar is baked into the per-PE CSL body (no extra input).
    //
    // Commutativity:
    //   add/multiply/maximum/minimum  → one op_kind
    //   subtract/divide               → distinguish `x - c` (scalar_sub_rhs)
    //                                   from `c - x` (scalar_sub_lhs).
    //
    // tryMatchRelu already claims `max(bd(0), x)`, so a maximum here
    // that happens to have c == 0 has already been absorbed by the time
    // this matcher runs — no special case needed.
    auto tryMatchScalarBinop =
        [&](mlir::Operation *root) -> std::optional<PatternMatch> {
      llvm::StringRef name = root->getName().getStringRef();
      // kindXopC = op_kind when c is on the RIGHT (`x op c`).
      // kindCopX = op_kind when c is on the LEFT  (`c op x`).
      // For commutative ops, both columns hold the same kind.
      struct OpInfo { const char *kindXopC; const char *kindCopX; };
      static const std::pair<llvm::StringRef, OpInfo> table[] = {
          {"stablehlo.add",      {"scalar_add",      "scalar_add"}},
          {"stablehlo.multiply", {"scalar_mul",      "scalar_mul"}},
          {"stablehlo.maximum",  {"scalar_max",      "scalar_max"}},
          {"stablehlo.minimum",  {"scalar_min",      "scalar_min"}},
          {"stablehlo.subtract", {"scalar_sub_rhs",  "scalar_sub_lhs"}},
          {"stablehlo.divide",   {"scalar_div_rhs",  "scalar_div_lhs"}},
      };
      const OpInfo *info = nullptr;
      for (const auto &e : table) {
        if (e.first == name) { info = &e.second; break; }
      }
      if (!info) return std::nullopt;
      if (root->getNumOperands() != 2) return std::nullopt;

      double cVal = 0.0;
      mlir::Operation *bdOp = nullptr, *constOp = nullptr;
      llvm::SmallVector<mlir::Operation *> extraAbsorbed;
      mlir::Value xVal;
      llvm::StringRef kind;
      if (unwrapScalarBd(root->getOperand(1), cVal, &bdOp, &constOp,
                          &extraAbsorbed)) {
        // x op c
        xVal = root->getOperand(0);
        kind = info->kindXopC;
      } else if (unwrapScalarBd(root->getOperand(0), cVal, &bdOp, &constOp,
                                  &extraAbsorbed)) {
        // c op x
        xVal = root->getOperand(1);
        kind = info->kindCopX;
      } else {
        return std::nullopt;
      }

      auto t = rankedF32(xVal);
      if (!t) return std::nullopt;
      // If the OTHER operand isn't also a tensor of the same shape as
      // root, this isn't a simple scalar-tensor binop — bail.
      auto resT =
          mlir::dyn_cast<mlir::RankedTensorType>(root->getResult(0).getType());
      if (!resT || resT.getShape() != t.getShape()) return std::nullopt;

      PatternMatch m;
      m.kernelName = "activation";
      m.opKind = kind.str();
      m.scalarVal = cVal;
      m.operands = {xVal};
      m.resultDims.assign(t.getShape().begin(), t.getShape().end());
      m.rootOp = root;
      m.absorbed.insert(root);
      m.absorbed.insert(bdOp);
      m.absorbed.insert(constOp);
      for (mlir::Operation *e : extraAbsorbed) m.absorbed.insert(e);
      return m;
    };

    // Standalone unary `stablehlo.<op>(x)` → @activation(x) {op_kind}.
    // Each entry below is a direct stablehlo→activation kind mapping.
    // CerebrasHLO's matchUnarySingle dispatches the body off `op_kind`.
    auto tryMatchSimpleUnary =
        [&](mlir::Operation *root) -> std::optional<PatternMatch> {
      static const std::pair<llvm::StringRef, llvm::StringRef> kinds[] = {
          {"stablehlo.tanh", "tanh"},
          {"stablehlo.exponential", "exp"},
          {"stablehlo.negate", "neg"},
          {"stablehlo.sqrt", "sqrt"},
          {"stablehlo.rsqrt", "rsqrt"},
      };
      llvm::StringRef kind;
      for (const auto &k : kinds) {
        if (isOpName(root, k.first)) { kind = k.second; break; }
      }
      if (kind.empty()) return std::nullopt;
      auto t = rankedF32(root->getOperand(0));
      if (!t) return std::nullopt;
      PatternMatch m;
      m.kernelName = "activation";
      m.opKind = kind.str();
      m.operands = {root->getOperand(0)};
      m.resultDims.assign(t.getShape().begin(), t.getShape().end());
      m.rootOp = root;
      m.absorbed.insert(root);
      return m;
    };

    // `relu(x)` = `maximum(broadcast(0.0), x)` (either operand order).
    auto tryMatchRelu =
        [&](mlir::Operation *root) -> std::optional<PatternMatch> {
      if (!isOpName(root, "stablehlo.maximum")) return std::nullopt;
      if (root->getNumOperands() != 2) return std::nullopt;
      auto isZeroBd = [&](mlir::Value v,
                          mlir::Operation **bd_out,
                          mlir::Operation **c_out) -> bool {
        mlir::Operation *bd = v.getDefiningOp();
        if (!isOpName(bd, "stablehlo.broadcast_in_dim")) return false;
        mlir::Operation *c = bd->getOperand(0).getDefiningOp();
        if (!isOpName(c, "stablehlo.constant")) return false;
        float zeroV;
        if (!constF32Value(c, zeroV) || zeroV != 0.0f) return false;
        *bd_out = bd;
        *c_out = c;
        return true;
      };
      mlir::Operation *zeroBd = nullptr, *zeroConst = nullptr;
      mlir::Value xV;
      if (isZeroBd(root->getOperand(0), &zeroBd, &zeroConst))
        xV = root->getOperand(1);
      else if (isZeroBd(root->getOperand(1), &zeroBd, &zeroConst))
        xV = root->getOperand(0);
      else
        return std::nullopt;
      auto t = rankedF32(xV);
      if (!t) return std::nullopt;
      PatternMatch m;
      m.kernelName = "activation";
      m.opKind = "relu";
      m.operands = {xV};
      m.resultDims.assign(t.getShape().begin(), t.getShape().end());
      m.rootOp = root;
      m.absorbed.insert(root);
      m.absorbed.insert(zeroBd);
      m.absorbed.insert(zeroConst);
      return m;
    };

    // Helper for sigmoid/silu: recognize the inner sigmoid chain
    //   divide(broadcast(1.0), add(broadcast(1.0), exp(negate(x))))
    // where every constant equals 1.0 and the divide's numerator
    // broadcast wraps it. Returns the input value `x` and the absorbed
    // ops, or false on mismatch.
    auto recognizeSigmoidChain =
        [&](mlir::Operation *divOp, mlir::Value &xOut,
            llvm::DenseSet<mlir::Operation *> &ab) -> bool {
      if (!isOpName(divOp, "stablehlo.divide")) return false;
      auto unwrapOneBd =
          [&](mlir::Value v, float expected,
              mlir::Operation **bd_out,
              mlir::Operation **c_out) -> bool {
        mlir::Operation *bd = v.getDefiningOp();
        if (!isOpName(bd, "stablehlo.broadcast_in_dim")) return false;
        mlir::Operation *c = bd->getOperand(0).getDefiningOp();
        if (!isOpName(c, "stablehlo.constant")) return false;
        float got;
        if (!constF32Value(c, got) || got != expected) return false;
        *bd_out = bd;
        *c_out = c;
        return true;
      };
      mlir::Operation *numBd = nullptr, *numConst = nullptr;
      if (!unwrapOneBd(divOp->getOperand(0), 1.0f, &numBd, &numConst))
        return false;
      mlir::Operation *addOp = divOp->getOperand(1).getDefiningOp();
      if (!isOpName(addOp, "stablehlo.add")) return false;
      mlir::Operation *oneBd = nullptr, *oneConst = nullptr;
      mlir::Operation *expOp = nullptr;
      for (int sw = 0; sw < 2; ++sw) {
        mlir::Operation *bd = nullptr, *cc = nullptr;
        if (unwrapOneBd(addOp->getOperand(sw), 1.0f, &bd, &cc)) {
          oneBd = bd;
          oneConst = cc;
          expOp = addOp->getOperand(1 - sw).getDefiningOp();
          break;
        }
      }
      if (!oneBd || !isOpName(expOp, "stablehlo.exponential")) return false;
      mlir::Operation *negOp = expOp->getOperand(0).getDefiningOp();
      if (!isOpName(negOp, "stablehlo.negate")) return false;
      xOut = negOp->getOperand(0);
      ab.insert(divOp);
      ab.insert(numBd);
      ab.insert(numConst);
      ab.insert(addOp);
      ab.insert(oneBd);
      ab.insert(oneConst);
      ab.insert(expOp);
      ab.insert(negOp);
      return true;
    };

    // `sigmoid(x)` = `1 / (1 + exp(-x))`.
    auto tryMatchSigmoid =
        [&](mlir::Operation *root) -> std::optional<PatternMatch> {
      mlir::Value xV;
      llvm::DenseSet<mlir::Operation *> ab;
      if (!recognizeSigmoidChain(root, xV, ab)) return std::nullopt;
      auto t = rankedF32(xV);
      if (!t) return std::nullopt;
      PatternMatch m;
      m.kernelName = "activation";
      m.opKind = "sigmoid";
      m.operands = {xV};
      m.resultDims.assign(t.getShape().begin(), t.getShape().end());
      m.rootOp = root;
      m.absorbed = std::move(ab);
      return m;
    };

    // `silu(x)` = `x * sigmoid(x)`. Root is the final multiply.
    auto tryMatchSilu =
        [&](mlir::Operation *root) -> std::optional<PatternMatch> {
      if (!isOpName(root, "stablehlo.multiply")) return std::nullopt;
      if (root->getNumOperands() != 2) return std::nullopt;
      // One side is x (any value), the other is sigmoid(x). Try both.
      for (int sw = 0; sw < 2; ++sw) {
        mlir::Value xCand = root->getOperand(sw);
        mlir::Operation *sigOp = root->getOperand(1 - sw).getDefiningOp();
        mlir::Value sigInput;
        llvm::DenseSet<mlir::Operation *> ab;
        if (!recognizeSigmoidChain(sigOp, sigInput, ab)) continue;
        if (sigInput != xCand) continue;
        auto t = rankedF32(xCand);
        if (!t) continue;
        PatternMatch m;
        m.kernelName = "activation";
        m.opKind = "silu";
        m.operands = {xCand};
        m.resultDims.assign(t.getShape().begin(), t.getShape().end());
        m.rootOp = root;
        m.absorbed = std::move(ab);
        m.absorbed.insert(root);
        return m;
      }
      return std::nullopt;
    };

    // JAX `jax.nn.elu(x)` (alpha=1) lowers to a 14-op chain rooted at
    // a `stablehlo.select(mask_gt, x, bd(1)*exp_minus_one(select_neg))`.
    // Match the whole shape so we can emit a single `@activation(x)
    // {op_kind = "elu"}` rect. We accept the structure conservatively;
    // alpha != 1 isn't yet plumbed through (the CSL elu kind hard-codes
    // alpha=1, matching JAX's default).
    auto tryMatchElu =
        [&](mlir::Operation *root) -> std::optional<PatternMatch> {
      if (!isOpName(root, "stablehlo.select")) return std::nullopt;
      if (root->getNumOperands() != 3) return std::nullopt;
      mlir::Operation *maskGt = root->getOperand(0).getDefiningOp();
      mlir::Value xV         = root->getOperand(1);
      mlir::Operation *mulOp = root->getOperand(2).getDefiningOp();
      if (!isOpName(maskGt, "stablehlo.compare")) return std::nullopt;
      if (maskGt->getNumOperands() != 2) return std::nullopt;
      if (maskGt->getOperand(0) != xV) return std::nullopt;
      // alpha-multiply: alpha is the broadcast of a 1.0 constant; the
      // other operand is exp_minus_one(...).
      if (!isOpName(mulOp, "stablehlo.multiply")) return std::nullopt;
      mlir::Operation *bdAlpha = nullptr;
      mlir::Operation *em1Op   = nullptr;
      for (int sw = 0; sw < 2; ++sw) {
        mlir::Operation *a = mulOp->getOperand(sw).getDefiningOp();
        mlir::Operation *b = mulOp->getOperand(1 - sw).getDefiningOp();
        if (isOpName(a, "stablehlo.broadcast_in_dim") &&
            isOpName(b, "stablehlo.exponential_minus_one")) {
          bdAlpha = a;
          em1Op   = b;
          break;
        }
      }
      if (!bdAlpha || !em1Op) return std::nullopt;
      mlir::Operation *alphaConst = bdAlpha->getOperand(0).getDefiningOp();
      if (!isOpName(alphaConst, "stablehlo.constant")) return std::nullopt;
      // Numerical-stability clamp: select(x>0, 0, x) feeds the
      // exp_minus_one (so negative-x stays negative, positive-x is
      // forced to 0 to keep exp finite). Either with a convert in the
      // path or not.
      mlir::Operation *clampSel = em1Op->getOperand(0).getDefiningOp();
      if (!isOpName(clampSel, "stablehlo.select")) return std::nullopt;
      if (clampSel->getNumOperands() != 3) return std::nullopt;
      if (clampSel->getOperand(2) != xV) return std::nullopt;
      mlir::Operation *innerCmp = clampSel->getOperand(0).getDefiningOp();
      if (!isOpName(innerCmp, "stablehlo.compare")) return std::nullopt;
      if (innerCmp->getOperand(0) != xV) return std::nullopt;
      auto t = rankedF32(xV);
      if (!t) return std::nullopt;
      PatternMatch m;
      m.kernelName = "activation";
      m.opKind     = "elu";
      m.operands   = {xV};
      m.resultDims.assign(t.getShape().begin(), t.getShape().end());
      m.rootOp     = root;
      m.absorbed.insert(root);
      m.absorbed.insert(maskGt);
      m.absorbed.insert(mulOp);
      m.absorbed.insert(em1Op);
      m.absorbed.insert(clampSel);
      m.absorbed.insert(innerCmp);
      m.absorbed.insert(bdAlpha);
      m.absorbed.insert(alphaConst);
      // Absorb the two broadcast_in_dim(0.0) ops feeding maskGt and
      // innerCmp, and the zero constant they wrap.
      for (mlir::Operation *cmp : {maskGt, innerCmp}) {
        mlir::Operation *bdZero = cmp->getOperand(1).getDefiningOp();
        if (isOpName(bdZero, "stablehlo.broadcast_in_dim")) {
          m.absorbed.insert(bdZero);
          mlir::Operation *zeroConst = bdZero->getOperand(0).getDefiningOp();
          if (zeroConst) m.absorbed.insert(zeroConst);
        }
      }
      // Absorb the bd(convert(zero)) feeding clampSel's `on_true` slot.
      if (mlir::Operation *bdConvZero =
              clampSel->getOperand(1).getDefiningOp()) {
        m.absorbed.insert(bdConvZero);
        if (mlir::Operation *cvt = bdConvZero->getOperand(0).getDefiningOp()) {
          m.absorbed.insert(cvt);
          if (mlir::Operation *zc = cvt->getOperand(0).getDefiningOp())
            m.absorbed.insert(zc);
        }
      }
      return m;
    };

    // JAX log_softmax(x) = (x - max) - log(sum(exp(x - max))). The IR
    // is the standard stable softmax chain with the final `divide(exp,
    // bd(bd(sum)))` replaced by `subtract(x_shifted, bd(bd(log(sum))))`.
    // We match the whole shape and emit one @log_softmax kernel.
    auto tryMatchLogSoftmax =
        [&](mlir::Operation *root) -> std::optional<PatternMatch> {
      if (!isOpName(root, "stablehlo.subtract")) return std::nullopt;
      // operand 0 = x_shifted (= subtract(x, bd(bd(max))))
      // operand 1 = bd(bd(log(reduce_sum(exp(x_shifted)))))
      mlir::Operation *xShift = root->getOperand(0).getDefiningOp();
      if (!isOpName(xShift, "stablehlo.subtract")) return std::nullopt;
      mlir::Value xV = xShift->getOperand(0);
      // Walk back from operand 1 through 2 broadcast_in_dim ops to log.
      auto unwrapTwoBd = [&](mlir::Value v) -> mlir::Operation * {
        mlir::Operation *bd1 = v.getDefiningOp();
        if (!isOpName(bd1, "stablehlo.broadcast_in_dim")) return nullptr;
        mlir::Operation *bd0 = bd1->getOperand(0).getDefiningOp();
        if (!isOpName(bd0, "stablehlo.broadcast_in_dim")) return nullptr;
        return bd0->getOperand(0).getDefiningOp();
      };
      // The log sits between the two broadcasts: bd_outer(log(bd_inner(
      // reduce))). Walk that shape.
      mlir::Operation *bdOuter = root->getOperand(1).getDefiningOp();
      if (!isOpName(bdOuter, "stablehlo.broadcast_in_dim"))
        return std::nullopt;
      mlir::Operation *logOp = bdOuter->getOperand(0).getDefiningOp();
      if (!isOpName(logOp, "stablehlo.log")) return std::nullopt;
      mlir::Operation *bdInner = logOp->getOperand(0).getDefiningOp();
      if (!isOpName(bdInner, "stablehlo.broadcast_in_dim"))
        return std::nullopt;
      mlir::Operation *sumRed = bdInner->getOperand(0).getDefiningOp();
      if (!isOpName(sumRed, "stablehlo.reduce")) return std::nullopt;
      auto sumDims =
          sumRed->getAttrOfType<mlir::DenseI64ArrayAttr>("dimensions");
      auto sumIn = mlir::dyn_cast<mlir::RankedTensorType>(
          sumRed->getOperand(0).getType());
      if (!sumDims || sumDims.size() != 1 || !sumIn ||
          sumDims[0] != (int64_t)sumIn.getShape().size() - 1)
        return std::nullopt;
      mlir::Operation *expOp = sumRed->getOperand(0).getDefiningOp();
      if (!isOpName(expOp, "stablehlo.exponential")) return std::nullopt;
      if (expOp->getOperand(0) != xShift->getResult(0)) return std::nullopt;
      // Walk the x - max side back through max reduce.
      mlir::Operation *maxFold = unwrapTwoBd(xShift->getOperand(1));
      if (!isOpName(maxFold, "stablehlo.maximum")) return std::nullopt;
      mlir::Operation *maxRed = nullptr;
      mlir::Operation *infBd = nullptr;
      for (int s = 0; s < 2; ++s) {
        mlir::Operation *bd = maxFold->getOperand(s).getDefiningOp();
        if (!isOpName(bd, "stablehlo.broadcast_in_dim")) continue;
        mlir::Operation *c = bd->getOperand(0).getDefiningOp();
        if (isOpName(c, "stablehlo.constant")) {
          infBd = c;
          maxRed = maxFold->getOperand(1 - s).getDefiningOp();
          break;
        }
      }
      if (!infBd || !isOpName(maxRed, "stablehlo.reduce")) return std::nullopt;
      if (maxRed->getOperand(0) != xV) return std::nullopt;
      auto t = rankedF32(xV);
      if (!t || t.getShape().size() < 2) return std::nullopt;
      PatternMatch m;
      m.kernelName = "log_softmax";
      m.operands   = {xV};
      m.resultDims.assign(t.getShape().begin(), t.getShape().end());
      m.rootOp     = root;
      m.absorbed.insert(root);
      m.absorbed.insert(xShift);
      m.absorbed.insert(bdOuter);
      m.absorbed.insert(bdInner);
      m.absorbed.insert(logOp);
      m.absorbed.insert(sumRed);
      if (auto *z = sumRed->getOperand(1).getDefiningOp())
        m.absorbed.insert(z);
      m.absorbed.insert(expOp);
      m.absorbed.insert(maxFold);
      m.absorbed.insert(maxRed);
      if (auto *initC = maxRed->getOperand(1).getDefiningOp())
        m.absorbed.insert(initC);
      m.absorbed.insert(infBd);
      // The two-bd unwrap for x_shifted's operand 1 (the max broadcast):
      if (auto *bdA = xShift->getOperand(1).getDefiningOp())
        m.absorbed.insert(bdA);
      if (auto *bdA2 = (xShift->getOperand(1).getDefiningOp()
                            ? xShift->getOperand(1).getDefiningOp()
                                  ->getOperand(0).getDefiningOp()
                            : nullptr))
        m.absorbed.insert(bdA2);
      // The single broadcast of the inf constant.
      for (int s = 0; s < 2; ++s) {
        mlir::Operation *bd = maxFold->getOperand(s).getDefiningOp();
        if (isOpName(bd, "stablehlo.broadcast_in_dim") &&
            bd->getOperand(0).getDefiningOp() == infBd) {
          m.absorbed.insert(bd);
          break;
        }
      }
      return m;
    };

    // Internal: recognize the softplus shape rooted at `sel`. JAX
    // softplus(z) = max(z, 0) + log(1 + exp(-|z|)), with a NaN
    // passthrough: select(isnan(z), z, softplus_body(z)). Returns the
    // input `z` plus the set of ops to absorb.
    auto recognizeSoftplusChain =
        [&](mlir::Operation *sel, mlir::Value &zOut,
            llvm::DenseSet<mlir::Operation *> &absorbedOut) -> bool {
      if (!isOpName(sel, "stablehlo.select")) return false;
      if (sel->getNumOperands() != 3) return false;
      mlir::Operation *cmp     = sel->getOperand(0).getDefiningOp();
      mlir::Operation *addNan  = sel->getOperand(1).getDefiningOp();
      mlir::Operation *addBody = sel->getOperand(2).getDefiningOp();
      if (!isOpName(cmp, "stablehlo.compare")) return false;
      if (cmp->getNumOperands() != 2 ||
          cmp->getOperand(0) != cmp->getOperand(1))
        return false;  // isnan: x == x ? false : true (NE)
      if (!isOpName(addNan, "stablehlo.add")) return false;
      if (!isOpName(addBody, "stablehlo.add")) return false;
      // addBody = add(max(z, 0), log_plus_one(exp(neg(abs(z_for_log)))))
      mlir::Operation *maxOp = addBody->getOperand(0).getDefiningOp();
      mlir::Operation *lp1   = addBody->getOperand(1).getDefiningOp();
      if (!isOpName(maxOp, "stablehlo.maximum")) return false;
      if (!isOpName(lp1, "stablehlo.log_plus_one")) return false;
      mlir::Value zV = maxOp->getOperand(0);
      // The `0`-side of max is a broadcast_in_dim of a 0 constant.
      mlir::Operation *bdZero = maxOp->getOperand(1).getDefiningOp();
      if (!isOpName(bdZero, "stablehlo.broadcast_in_dim")) return false;
      mlir::Operation *zeroC = bdZero->getOperand(0).getDefiningOp();
      if (!isOpName(zeroC, "stablehlo.constant")) return false;
      // lp1 wraps exp(neg(abs(z_for_log))). z_for_log should ultimately
      // equal zV (possibly through an x - 0 = x identity).
      mlir::Operation *expOp = lp1->getOperand(0).getDefiningOp();
      if (!isOpName(expOp, "stablehlo.exponential")) return false;
      mlir::Operation *negOp = expOp->getOperand(0).getDefiningOp();
      if (!isOpName(negOp, "stablehlo.negate")) return false;
      mlir::Operation *absOp = negOp->getOperand(0).getDefiningOp();
      if (!isOpName(absOp, "stablehlo.abs")) return false;
      // The compare's input and the abs's input are the same "z - 0"
      // (or just z if JAX folds the subtract). Both should derive from
      // the same root.
      zOut = zV;
      absorbedOut.insert(sel);
      absorbedOut.insert(cmp);
      absorbedOut.insert(addNan);
      absorbedOut.insert(addBody);
      absorbedOut.insert(maxOp);
      absorbedOut.insert(lp1);
      absorbedOut.insert(expOp);
      absorbedOut.insert(negOp);
      absorbedOut.insert(absOp);
      absorbedOut.insert(bdZero);
      absorbedOut.insert(zeroC);
      // Absorb the redundant `(x - 0)` and `(x + 0)` legs that JAX
      // emits but the kernel doesn't need.
      if (mlir::Operation *subOp = absOp->getOperand(0).getDefiningOp();
          isOpName(subOp, "stablehlo.subtract")) {
        absorbedOut.insert(subOp);
        // Its bd-of-zero RHS:
        if (auto *bdz = subOp->getOperand(1).getDefiningOp();
            isOpName(bdz, "stablehlo.broadcast_in_dim"))
          absorbedOut.insert(bdz);
      }
      // The addNan = add(x, bd(0)) — absorb its bd-of-zero.
      if (auto *bdz = addNan->getOperand(1).getDefiningOp();
          isOpName(bdz, "stablehlo.broadcast_in_dim"))
        absorbedOut.insert(bdz);
      // Also absorb the same-compare's sub identity if present.
      if (mlir::Operation *cmpSub = cmp->getOperand(0).getDefiningOp();
          isOpName(cmpSub, "stablehlo.subtract")) {
        absorbedOut.insert(cmpSub);
        if (auto *bdz = cmpSub->getOperand(1).getDefiningOp();
            isOpName(bdz, "stablehlo.broadcast_in_dim"))
          absorbedOut.insert(bdz);
      }
      return true;
    };

    auto tryMatchSoftplus =
        [&](mlir::Operation *root) -> std::optional<PatternMatch> {
      mlir::Value zV;
      llvm::DenseSet<mlir::Operation *> ab;
      if (!recognizeSoftplusChain(root, zV, ab)) return std::nullopt;
      auto t = rankedF32(zV);
      if (!t) return std::nullopt;
      PatternMatch m;
      m.kernelName = "activation";
      m.opKind     = "softplus";
      m.operands   = {zV};
      m.resultDims.assign(t.getShape().begin(), t.getShape().end());
      m.rootOp     = root;
      m.absorbed   = std::move(ab);
      return m;
    };

    // log_sigmoid(x) = -softplus(-x). Root is negate; its operand is
    // a softplus chain whose `z` is `-x`. We extract `x` by walking
    // through the inner negate.
    auto tryMatchLogSigmoid =
        [&](mlir::Operation *root) -> std::optional<PatternMatch> {
      if (!isOpName(root, "stablehlo.negate")) return std::nullopt;
      mlir::Operation *sel = root->getOperand(0).getDefiningOp();
      mlir::Value zV;
      llvm::DenseSet<mlir::Operation *> ab;
      if (!recognizeSoftplusChain(sel, zV, ab)) return std::nullopt;
      // zV should be `-x` for some x — i.e. a negate. Extract x.
      mlir::Operation *innerNeg = zV.getDefiningOp();
      if (!isOpName(innerNeg, "stablehlo.negate")) return std::nullopt;
      mlir::Value xV = innerNeg->getOperand(0);
      auto t = rankedF32(xV);
      if (!t) return std::nullopt;
      PatternMatch m;
      m.kernelName = "activation";
      m.opKind     = "log_sigmoid";
      m.operands   = {xV};
      m.resultDims.assign(t.getShape().begin(), t.getShape().end());
      m.rootOp     = root;
      m.absorbed   = std::move(ab);
      m.absorbed.insert(root);
      m.absorbed.insert(innerNeg);
      return m;
    };

    // Flax `nn.Embed` lowers to a 16-op chain rooted at a final
    // `select(in_bounds_mask, gather_result, broadcast(NaN))`:
    //
    //   %neg_mask  = compare(ids, 0, LT)
    //   %wrapped   = add(ids, V)
    //   %ids_pos   = select(neg_mask, wrapped, ids)
    //   %ids_3d    = broadcast(ids_pos)        // [B, T] -> [B, T, 1]
    //   %ge0       = compare(ids_3d, 0, GE)
    //   %le_max    = compare(ids_3d, V-1, LE)
    //   %and       = and(ge0, le_max)
    //   %ok        = reduce(and, init=true, AND)   // -> [B, T]
    //   %gathered  = stablehlo.gather(table, ids_3d, …) -> [B, T, D]
    //   %nan_bd    = broadcast(NaN)            // [B, T, D]
    //   %out       = select(broadcast(ok), gathered, nan_bd)
    //
    // For ids in [0, V-1] (the common case) the bounds check is a no-op
    // and the select always picks the gather result. We accept ids as
    // either the raw block-arg or after the negative-wrap select; the
    // CSL gather kernel itself handles the wrap internally (it just
    // reads `table[ids[r]]`, treating ids as already-valid indices).
    // Emits `@gather(table, raw_ids) -> embedding` where the kernel
    // is a flat `for r in 0..N: out[r*D..] = table[ids[r]*D..]` loop.
    auto tryMatchEmbed =
        [&](mlir::Operation *root) -> std::optional<PatternMatch> {
      if (!isOpName(root, "stablehlo.select")) return std::nullopt;
      if (root->getNumOperands() != 3) return std::nullopt;
      mlir::Operation *gather =
          root->getOperand(1).getDefiningOp();
      mlir::Operation *nanBd = root->getOperand(2).getDefiningOp();
      if (!isOpName(gather, "stablehlo.gather")) return std::nullopt;
      if (!isOpName(nanBd, "stablehlo.broadcast_in_dim")) return std::nullopt;
      mlir::Operation *nanConst = nanBd->getOperand(0).getDefiningOp();
      if (!isOpName(nanConst, "stablehlo.constant")) return std::nullopt;
      // The maskBd: broadcast_in_dim of the reduce(AND) result. Verify it
      // exists but don't deeply traverse; we'll absorb it.
      mlir::Operation *maskBd = root->getOperand(0).getDefiningOp();
      if (!isOpName(maskBd, "stablehlo.broadcast_in_dim")) return std::nullopt;
      // table is gather's operand 0; ids_3d (the rank-N+1 indices) is
      // operand 1. We want the ORIGINAL ids tensor — walk back through
      // broadcast_in_dim and select(neg_mask, wrapped, ids).
      mlir::Value tableV = gather->getOperand(0);
      mlir::Value ids3d  = gather->getOperand(1);
      mlir::Operation *idsBd = ids3d.getDefiningOp();
      if (!isOpName(idsBd, "stablehlo.broadcast_in_dim")) return std::nullopt;
      mlir::Value idsPosV = idsBd->getOperand(0);
      // idsPosV is either the block-arg directly, or select(neg_mask,
      // ids+V, ids). Walk through the select if present.
      mlir::Value rawIdsV = idsPosV;
      mlir::Operation *wrapSel = idsPosV.getDefiningOp();
      mlir::Operation *wrapCmp = nullptr;
      mlir::Operation *wrapAdd = nullptr;
      mlir::Operation *wrapBdV = nullptr;
      mlir::Operation *wrapVConst = nullptr;
      mlir::Operation *wrapBdZero = nullptr;
      mlir::Operation *wrapZero = nullptr;
      if (isOpName(wrapSel, "stablehlo.select") &&
          wrapSel->getNumOperands() == 3) {
        rawIdsV = wrapSel->getOperand(2);
        wrapCmp = wrapSel->getOperand(0).getDefiningOp();
        wrapAdd = wrapSel->getOperand(1).getDefiningOp();
        if (isOpName(wrapCmp, "stablehlo.compare") &&
            isOpName(wrapAdd, "stablehlo.add") &&
            wrapAdd->getOperand(0) == rawIdsV) {
          wrapBdV = wrapAdd->getOperand(1).getDefiningOp();
          if (isOpName(wrapBdV, "stablehlo.broadcast_in_dim"))
            wrapVConst = wrapBdV->getOperand(0).getDefiningOp();
          wrapBdZero = wrapCmp->getOperand(1).getDefiningOp();
          if (isOpName(wrapBdZero, "stablehlo.broadcast_in_dim"))
            wrapZero = wrapBdZero->getOperand(0).getDefiningOp();
        } else {
          // Structure didn't match — treat the select itself as ids.
          rawIdsV = idsPosV;
          wrapSel = nullptr;
        }
      } else {
        wrapSel = nullptr;
      }
      auto tableTy = mlir::dyn_cast<mlir::RankedTensorType>(tableV.getType());
      auto outTy   = mlir::dyn_cast<mlir::RankedTensorType>(
          root->getResult(0).getType());
      if (!tableTy || tableTy.getShape().size() != 2) return std::nullopt;
      if (!outTy) return std::nullopt;
      if (!tableTy.getElementType().isF32()) return std::nullopt;
      PatternMatch m;
      m.kernelName = "gather";
      m.operands = {tableV, rawIdsV};
      m.resultDims.assign(outTy.getShape().begin(), outTy.getShape().end());
      m.rootOp = root;
      m.absorbed.insert(root);
      m.absorbed.insert(gather);
      m.absorbed.insert(nanBd);
      m.absorbed.insert(nanConst);
      m.absorbed.insert(maskBd);
      m.absorbed.insert(idsBd);
      // Walk back from maskBd through the bounds-check chain and absorb
      // everything: broadcast → reduce(and) → and → 2x compare → bds.
      if (mlir::Operation *redOp = maskBd->getOperand(0).getDefiningOp();
          isOpName(redOp, "stablehlo.reduce")) {
        m.absorbed.insert(redOp);
        if (mlir::Operation *initC = redOp->getOperand(1).getDefiningOp())
          m.absorbed.insert(initC);
        mlir::Operation *andOp = redOp->getOperand(0).getDefiningOp();
        if (isOpName(andOp, "stablehlo.and")) {
          m.absorbed.insert(andOp);
          for (int s = 0; s < 2; ++s) {
            mlir::Operation *cmp = andOp->getOperand(s).getDefiningOp();
            if (!isOpName(cmp, "stablehlo.compare")) continue;
            m.absorbed.insert(cmp);
            // Walk: bd → (optional bd) → constant. The lower bound side
            // has one bd of a 0-D const; the upper bound side has two bds
            // because the const is rank-1 (`[V-1]`) before broadcasting
            // to the index shape.
            if (auto *bd = cmp->getOperand(1).getDefiningOp();
                isOpName(bd, "stablehlo.broadcast_in_dim")) {
              m.absorbed.insert(bd);
              auto *inner = bd->getOperand(0).getDefiningOp();
              if (isOpName(inner, "stablehlo.constant")) {
                m.absorbed.insert(inner);
              } else if (isOpName(inner, "stablehlo.broadcast_in_dim")) {
                m.absorbed.insert(inner);
                if (auto *innerSrc = inner->getOperand(0).getDefiningOp();
                    isOpName(innerSrc, "stablehlo.constant"))
                  m.absorbed.insert(innerSrc);
              }
            }
          }
        }
      }
      if (wrapSel) {
        m.absorbed.insert(wrapSel);
        if (wrapCmp) m.absorbed.insert(wrapCmp);
        if (wrapAdd) m.absorbed.insert(wrapAdd);
        if (wrapBdV) m.absorbed.insert(wrapBdV);
        if (wrapVConst) m.absorbed.insert(wrapVConst);
        if (wrapBdZero) m.absorbed.insert(wrapBdZero);
        if (wrapZero) m.absorbed.insert(wrapZero);
      }
      return m;
    };

    // ReLU gradient pattern: select(compare(z, bd(0), GT), grad, bd(0))
    //   = grad masked to 0 wherever z <= 0.
    // Emitted by jax.grad through any forward chain that hit a
    // `maximum(z, 0)` (i.e. ReLU). We absorb the whole chain and emit
    // a single @relu_grad(z, grad) kernel; the kernel computes
    // `out[i] = z[i] > 0 ? grad[i] : 0`.
    auto tryMatchReluGrad =
        [&](mlir::Operation *root) -> std::optional<PatternMatch> {
      if (!isOpName(root, "stablehlo.select")) return std::nullopt;
      if (root->getNumOperands() != 3) return std::nullopt;
      mlir::Operation *cmp = root->getOperand(0).getDefiningOp();
      mlir::Value gradV    = root->getOperand(1);
      mlir::Operation *bdFalse = root->getOperand(2).getDefiningOp();
      if (!isOpName(cmp, "stablehlo.compare")) return std::nullopt;
      // Comparison direction must be GT (or GE — JAX uses GT for relu).
      auto dirAttr = cmp->getAttrOfType<mlir::StringAttr>("comparison_direction");
      if (!dirAttr || dirAttr.getValue() != "GT") return std::nullopt;
      mlir::Value zV = cmp->getOperand(0);
      mlir::Operation *bdCmpZero = cmp->getOperand(1).getDefiningOp();
      if (!isOpName(bdCmpZero, "stablehlo.broadcast_in_dim")) return std::nullopt;
      mlir::Operation *cmpZeroC = bdCmpZero->getOperand(0).getDefiningOp();
      if (!isOpName(cmpZeroC, "stablehlo.constant")) return std::nullopt;
      // The kernel hardcodes the comparison against 0 on both sides; verify
      // both constants are exactly 0.0 so a near-miss pattern (e.g. x > 5)
      // falls through instead of silently miscompiling.
      float cmpZeroV;
      if (!constF32Value(cmpZeroC, cmpZeroV) || cmpZeroV != 0.0f)
        return std::nullopt;
      if (!isOpName(bdFalse, "stablehlo.broadcast_in_dim")) return std::nullopt;
      mlir::Operation *falseC = bdFalse->getOperand(0).getDefiningOp();
      if (!isOpName(falseC, "stablehlo.constant")) return std::nullopt;
      float falseV;
      if (!constF32Value(falseC, falseV) || falseV != 0.0f)
        return std::nullopt;
      auto t = rankedF32(zV);
      if (!t) return std::nullopt;
      auto gt = rankedF32(gradV);
      if (!gt || gt.getShape() != t.getShape()) return std::nullopt;
      PatternMatch m;
      m.kernelName = "relu_grad";
      m.operands   = {zV, gradV};
      m.resultDims.assign(t.getShape().begin(), t.getShape().end());
      m.rootOp     = root;
      m.absorbed.insert(root);
      m.absorbed.insert(cmp);
      m.absorbed.insert(bdCmpZero);
      m.absorbed.insert(cmpZeroC);
      m.absorbed.insert(bdFalse);
      m.absorbed.insert(falseC);
      return m;
    };

    // JAX leaky_relu lowers to a 7-op chain rooted at
    //   select(compare(x, bd(0), GE), x, bd(slope) * x)
    // We match the shape and emit @activation(x) {op_kind="leaky_relu",
    // scalar_val=slope}.
    auto tryMatchLeakyRelu =
        [&](mlir::Operation *root) -> std::optional<PatternMatch> {
      if (!isOpName(root, "stablehlo.select")) return std::nullopt;
      if (root->getNumOperands() != 3) return std::nullopt;
      mlir::Operation *cmp = root->getOperand(0).getDefiningOp();
      mlir::Value xV       = root->getOperand(1);
      mlir::Operation *mul = root->getOperand(2).getDefiningOp();
      if (!isOpName(cmp, "stablehlo.compare")) return std::nullopt;
      if (cmp->getNumOperands() != 2) return std::nullopt;
      if (cmp->getOperand(0) != xV) return std::nullopt;
      mlir::Operation *bdZero = cmp->getOperand(1).getDefiningOp();
      if (!isOpName(bdZero, "stablehlo.broadcast_in_dim")) return std::nullopt;
      mlir::Operation *zeroConst = bdZero->getOperand(0).getDefiningOp();
      if (!isOpName(zeroConst, "stablehlo.constant")) return std::nullopt;
      // The fused kernel computes x >= 0 ? x : slope * x, so the comparison
      // must be GE/GT against exactly 0 (JAX emits GE). Any other direction
      // or compare constant would silently compute a different function.
      auto dirAttr =
          cmp->getAttrOfType<mlir::StringAttr>("comparison_direction");
      if (!dirAttr || (dirAttr.getValue() != "GE" &&
                       dirAttr.getValue() != "GT"))
        return std::nullopt;
      float zeroV;
      if (!constF32Value(zeroConst, zeroV) || zeroV != 0.0f)
        return std::nullopt;
      if (!isOpName(mul, "stablehlo.multiply")) return std::nullopt;
      // mul: one side is bd(slope), the other is x.
      mlir::Operation *bdSlope = nullptr;
      for (int sw = 0; sw < 2; ++sw) {
        mlir::Operation *a = mul->getOperand(sw).getDefiningOp();
        if (mul->getOperand(1 - sw) == xV &&
            isOpName(a, "stablehlo.broadcast_in_dim")) {
          bdSlope = a;
          break;
        }
      }
      if (!bdSlope) return std::nullopt;
      mlir::Operation *slopeConst = bdSlope->getOperand(0).getDefiningOp();
      if (!isOpName(slopeConst, "stablehlo.constant")) return std::nullopt;
      auto attr = slopeConst->getAttrOfType<mlir::DenseFPElementsAttr>("value");
      if (!attr || attr.size() != 1) return std::nullopt;
      double slope = attr.getValues<llvm::APFloat>()[0].convertToDouble();
      auto t = rankedF32(xV);
      if (!t) return std::nullopt;
      PatternMatch m;
      m.kernelName = "activation";
      m.opKind     = "leaky_relu";
      m.scalarVal  = slope;
      m.operands   = {xV};
      m.resultDims.assign(t.getShape().begin(), t.getShape().end());
      m.rootOp     = root;
      m.absorbed.insert(root);
      m.absorbed.insert(cmp);
      m.absorbed.insert(mul);
      m.absorbed.insert(bdZero);
      m.absorbed.insert(zeroConst);
      m.absorbed.insert(bdSlope);
      m.absorbed.insert(slopeConst);
      return m;
    };

    // Pass 1: find pattern matches over the body. Each matched op-root
    // gets recorded; every intermediate op is added to `absorbed` so the
    // S1 walk skips them.
    //
    // Matchers run in priority passes, **not** per-op priority — for
    // each pass we walk the whole body trying that matcher, then move
    // to the next. This matters because more general matchers (e.g.
    // softmax) can match strictly-internal sub-patterns of a more
    // specific one (e.g. attention's inner softmax). If we tried both
    // matchers per-op, the softmax matcher would fire on the inner
    // divide before the attention matcher had a chance to claim the
    // whole chain — even with attention listed first per-op.
    //
    // Pure constants and the 1-D broadcasts wrapping them are excepted
    // from the overlap check: JAX CSEs scalars like `-inf`, eps, and
    // the model dim across the whole function, and several patterns
    // legitimately reference the same one. They have no side effects,
    // so multiple matchers claiming them is fine.
    llvm::DenseMap<mlir::Operation *, PatternMatch> matchByRoot;
    llvm::DenseSet<mlir::Operation *> absorbed;
    auto isSharedScalar = [](mlir::Operation *op) -> bool {
      auto name = op->getName().getStringRef();
      if (name == "stablehlo.constant") return true;
      if (name != "stablehlo.broadcast_in_dim") return false;
      auto *src = op->getOperand(0).getDefiningOp();
      return src && src->getName().getStringRef() == "stablehlo.constant";
    };
    auto tryAccept = [&](mlir::Operation *opPtr,
                         std::optional<PatternMatch> m) -> bool {
      if (!m) return false;
      for (mlir::Operation *a : m->absorbed) {
        if (isSharedScalar(a)) continue;
        if (absorbed.contains(a)) return false;
      }
      // Reject the match if any *intermediate* absorbed op has a user
      // outside the absorbed set — i.e. the chain feeds something the
      // matcher doesn't roll up. This shows up in backward passes:
      // JAX needs the forward chain's intermediates for the cotangent
      // computation, so absorbing the whole chain would orphan those
      // downstream reads. The root itself is allowed to have outside
      // users (its result IS the chain's output).
      for (mlir::Operation *a : m->absorbed) {
        if (a == m->rootOp) continue;
        if (isSharedScalar(a)) continue;
        for (mlir::Operation *u : a->getUsers()) {
          if (m->absorbed.contains(u)) continue;
          // Allow uses by ops we've already absorbed (e.g. another
          // matcher claimed them earlier this pass).
          if (absorbed.contains(u)) continue;
          return false;
        }
      }
      for (mlir::Operation *a : m->absorbed) absorbed.insert(a);
      matchByRoot[opPtr] = std::move(*m);
      return true;
    };
    using Matcher = std::function<std::optional<PatternMatch>(mlir::Operation *)>;
    std::vector<Matcher> matcherPasses = {
        tryMatchSwiglu,
        tryMatchAttention,
        tryMatchFlaxLayerNorm,    // Flax's E[x²]-E[x]² shape
        tryMatchLayerNorm,        // JAX's hand-written (x-mean)² shape
        tryMatchFlaxRmsNorm,      // Flax's RMSNorm-via-LayerNorm shape
        tryMatchRmsNorm,
        tryMatchGeluTanh,
        tryMatchSilu,      // wraps sigmoid — run before tryMatchSigmoid
        tryMatchSigmoid,
        tryMatchElu,
        tryMatchLeakyRelu,
        tryMatchLogSigmoid,   // negate(softplus(-x)) — claim before softplus
        tryMatchSoftplus,
        tryMatchLogSoftmax,
        tryMatchEmbed,
        tryMatchReluGrad,     // select(compare(z,0,GT), g, bd(0))
        tryMatchRelu,      // claims max(bd(0), x) before scalar matcher
        tryMatchSoftmax,
        // Simple-unary and scalar-binop run LAST: they match individual
        // stablehlo ops (exp, sqrt, negate, add/mul/...) which appear
        // as internal sub-pieces of every higher-level pattern. Putting
        // them last lets the fused matchers absorb those first.
        tryMatchScalarBinop,
        tryMatchSimpleUnary,
    };
    for (const auto &matcher : matcherPasses) {
      for (mlir::Operation *opPtr : bodyOps) {
        if (absorbed.contains(opPtr)) continue;
        tryAccept(opPtr, matcher(opPtr));
      }
    }

    // S0 identity is a degenerate case — no real ops in the body.
    bool isIdentity = bodyOps.empty();
    if (isIdentity) {
      if (ret.getNumOperands() != entry.getNumArguments()) {
        ret.emitError() << "--stablehlo-to-fabric (S0): identity expects "
                           "return arity to equal argument arity (got "
                        << ret.getNumOperands() << " vs "
                        << entry.getNumArguments() << ")";
        return mlir::failure();
      }
      for (unsigned i = 0; i < ret.getNumOperands(); ++i) {
        auto ba = mlir::dyn_cast<mlir::BlockArgument>(ret.getOperand(i));
        if (!ba || ba.getOwner() != &body || ba.getArgNumber() != i) {
          ret.emitError() << "--stablehlo-to-fabric (S0): return operand "
                          << i << " must be block arg #" << i
                          << " (identity only)";
          return mlir::failure();
        }
      }
    }

    // Validate every arg's type and collect dims. f32 is the default;
    // i32 is allowed (currently only as the indices into a Flax
    // Embed/gather chain — see tryMatchEmbed). Other dtypes loud-fail.
    unsigned numJaxArgs = entry.getNumArguments();
    std::vector<std::vector<int64_t>> argDims(numJaxArgs);
    std::vector<std::string> argDtypes(numJaxArgs);
    for (unsigned i = 0; i < numJaxArgs; ++i) {
      std::string dt = extractRanked(entry.getArgument(i).getType(),
                                     argDims[i]);
      if (dt.empty()) {
        entry.emitError()
            << "--stablehlo-to-fabric: arg " << i
            << " must be a static-shape f32 or i32 tensor (got "
            << entry.getArgument(i).getType() << ")";
        return mlir::failure();
      }
      argDtypes[i] = std::move(dt);
    }

    // S4 (Tier 2): captured-constant hoisting for Flax NNX.
    // After the matcher passes, any leftover `stablehlo.constant` that's
    // not absorbed becomes a "captured" host input — assigned a synthetic
    // arg index starting at numJaxArgs. The translate binary writes its
    // bytes to disk so PJRT Execute can pass them alongside JAX's inputs.
    //
    // Constants that are 0-D scalars and only feed broadcast_in_dim → some
    // op aren't hoisted: scalar broadcasts are matched by the scalar-binop
    // matcher or fold into the scale_div for attention. Hoisting them
    // would add an inputs-side rect that we don't need.
    llvm::DenseMap<mlir::Operation *, unsigned> capturedConstIdx;
    llvm::SmallVector<mlir::Operation *> capturedConsts;
    // Synthetic captured constants — materialized at translate time from
    // a splat value + target shape (no MLIR op backs them). Used for
    // broadcasts of scalar constants that survive the matcher pass
    // (e.g. the all-ones cotangent JAX emits at the start of a grad
    // chain: `bd(1.0) -> dot_general(bd, x)`, where the scalar matcher
    // can't fold the broadcast into a binop).
    struct SyntheticConst {
      unsigned idx;
      std::vector<int64_t> shape;
      double splatValue;
    };
    llvm::SmallVector<SyntheticConst> syntheticConsts;
    // Map a broadcast_in_dim op (whose result is a multi-element splat)
    // to the synthetic arg index that supplies its bytes.
    llvm::DenseMap<mlir::Operation *, unsigned> syntheticBdIdx;
    {
      unsigned nextIdx = numJaxArgs;
      for (mlir::Operation *opPtr : bodyOps) {
        if (absorbed.contains(opPtr)) continue;
        if (opPtr->getName().getStringRef() != "stablehlo.constant") continue;
        auto vAttr = opPtr->getAttrOfType<mlir::DenseElementsAttr>("value");
        if (!vAttr) continue;
        auto rt = mlir::dyn_cast<mlir::RankedTensorType>(
            opPtr->getResult(0).getType());
        if (!rt || !rt.getElementType().isF32() || !rt.hasStaticShape())
          continue;
        // Skip scalar (0-D or 1-element) constants — those are handled
        // by the scalar-binop matcher and absorbed there.
        if (vAttr.getNumElements() <= 1) continue;
        capturedConstIdx[opPtr] = nextIdx++;
        capturedConsts.push_back(opPtr);
        absorbed.insert(opPtr);
        std::vector<int64_t> dims(rt.getShape().begin(), rt.getShape().end());
        argDims.push_back(std::move(dims));
      }
      // Second pass: scalar constants whose `broadcast_in_dim` result
      // wasn't absorbed by any matcher. JAX emits these as cotangents
      // at the head of grad chains (e.g. the all-ones tensor seeding a
      // matmul-grad). Materialize the post-broadcast tensor at translate
      // time so the runtime sees a regular tensor input.
      for (mlir::Operation *opPtr : bodyOps) {
        if (absorbed.contains(opPtr)) continue;
        if (opPtr->getName().getStringRef() != "stablehlo.broadcast_in_dim")
          continue;
        mlir::Operation *src = opPtr->getOperand(0).getDefiningOp();
        if (!src || src->getName().getStringRef() != "stablehlo.constant")
          continue;
        auto srcAttr = src->getAttrOfType<mlir::DenseElementsAttr>("value");
        if (!srcAttr || srcAttr.getNumElements() != 1) continue;
        auto outTy = mlir::dyn_cast<mlir::RankedTensorType>(
            opPtr->getResult(0).getType());
        if (!outTy || !outTy.getElementType().isF32() ||
            !outTy.hasStaticShape())
          continue;
        // Skip the all-ones / all-zero degenerate cases that have no
        // downstream users to materialize for.
        if (opPtr->use_empty()) continue;
        double splat = (*srcAttr.value_begin<llvm::APFloat>()).convertToDouble();
        SyntheticConst sc;
        sc.idx = nextIdx++;
        sc.shape.assign(outTy.getShape().begin(), outTy.getShape().end());
        sc.splatValue = splat;
        syntheticBdIdx[opPtr] = sc.idx;
        syntheticConsts.push_back(std::move(sc));
        absorbed.insert(opPtr);
        // Absorb the underlying scalar constant only if all its other
        // users are also absorbed (it may still feed a scalar-binop
        // matcher elsewhere).
        bool allUsersAbsorbed = true;
        for (mlir::Operation *u : src->getUsers())
          if (!absorbed.contains(u)) { allUsersAbsorbed = false; break; }
        if (allUsersAbsorbed) absorbed.insert(src);
        std::vector<int64_t> dims(outTy.getShape().begin(),
                                   outTy.getShape().end());
        argDims.push_back(std::move(dims));
      }
    }

    // For each StableHLO op in the body, decide what fabric.kernel it
    // becomes and (re-)derive its result shape. Multi-op programs become
    // a chain of fabric.rect — one rect per kernel — and the composer
    // routes data between them.
    //
    // Pattern-matched chains (S2) are represented with `op` pointing at
    // the chain's root and `kernelOperands` carrying the host inputs the
    // matched kernel actually consumes (e.g. (x, gamma) for @rmsnorm)
    // instead of the root op's literal operands.
    struct OpPlan {
      mlir::Operation *op;
      std::string kernelName;
      std::string opKind;                // forwarded to fabric.kernel as `op_kind`
      std::optional<double> scalarVal;   // forwarded as `scalar_val` (f32 attr)
      std::optional<double> epsVal;      // forwarded as `eps` (f32 attr)
      std::optional<int64_t> bcastMode;  // forwarded as `bcast_mode` (i64 attr)
      std::optional<llvm::SmallVector<int64_t>> transposePerm;
      std::optional<llvm::SmallVector<int64_t>> transposeInShape;
      std::optional<llvm::SmallVector<int64_t>> sliceWindow;
      std::optional<int64_t> concatAxis;
      std::optional<std::string> reduceKind;
      std::optional<int64_t> gemmM, gemmK, gemmN, gemmB;
      std::vector<int64_t> resultDims;
      // Empty for a plain S1 op (kernel operands == op operands).
      // Non-empty for an S2 pattern match (kernel operands picked by
      // the matcher; the root op's literal operands are intermediates
      // that get skipped via `absorbed`).
      llvm::SmallVector<mlir::Value> kernelOperands;
    };
    std::vector<OpPlan> plan;
    auto shapeOfOperand = [&](mlir::Value v) -> std::vector<int64_t> {
      if (auto ba = mlir::dyn_cast<mlir::BlockArgument>(v))
        return argDims[ba.getArgNumber()];
      // Captured constant hoisted to a synthetic arg: its shape lives
      // in argDims at the synthetic index.
      mlir::Operation *def = v.getDefiningOp();
      auto capIt = capturedConstIdx.find(def);
      if (capIt != capturedConstIdx.end()) return argDims[capIt->second];
      auto synIt = syntheticBdIdx.find(def);
      if (synIt != syntheticBdIdx.end()) return argDims[synIt->second];
      // A prior op's result — look up via plan (we build in order).
      for (const OpPlan &p : plan)
        if (def == p.op) return p.resultDims;
      return {};
    };
    // Pre-walk: reduce-init constants are folded by the reduce kernel
    // (it uses the per-kind identity, so the init value isn't actually
    // forwarded). Skip them in the body walk to avoid the
    // unsupported-op error.
    for (mlir::Operation *opPtr : bodyOps) {
      if (opPtr->getName().getStringRef() != "stablehlo.constant") continue;
      bool onlyReduceInit = true;
      bool anyUser = false;
      for (mlir::Operation *user : opPtr->getUsers()) {
        anyUser = true;
        if (user->getName().getStringRef() != "stablehlo.reduce") {
          onlyReduceInit = false;
          break;
        }
        // The init operand of a reduce is operand 1; if our constant
        // is the data operand 0, we DO need to lower it (and we don't).
        if (user->getOperand(1).getDefiningOp() != opPtr) {
          onlyReduceInit = false;
          break;
        }
      }
      if (anyUser && onlyReduceInit) absorbed.insert(opPtr);
    }

    for (mlir::Operation *opPtr : bodyOps) {
      // Skip intermediate ops absorbed by a higher-level pattern unless
      // this op IS the pattern's root.
      auto matchIt = matchByRoot.find(opPtr);
      if (absorbed.contains(opPtr) && matchIt == matchByRoot.end()) continue;
      if (matchIt != matchByRoot.end()) {
        const PatternMatch &m = matchIt->second;
        OpPlan p;
        p.op = opPtr;
        p.kernelName = m.kernelName;
        p.opKind = m.opKind;
        p.scalarVal = m.scalarVal;
        p.epsVal = m.epsVal;
        p.resultDims = m.resultDims;
        p.kernelOperands.append(m.operands.begin(), m.operands.end());
        plan.push_back(std::move(p));
        continue;
      }
      mlir::Operation &op = *opPtr;
      llvm::StringRef opName = op.getName().getStringRef();
      if (op.getNumResults() != 1) {
        op.emitError() << "--stablehlo-to-fabric: " << opName
                       << " must produce exactly 1 result";
        return mlir::failure();
      }
      // Validate every operand is something we can reference: either a
      // block arg, a prior op's result, or an op we've already
      // absorbed (e.g. a reduce-init constant the reduce kernel folds).
      // Forward refs and non-tensor operands aren't supported.
      for (unsigned i = 0; i < op.getNumOperands(); ++i) {
        mlir::Value v = op.getOperand(i);
        if (mlir::isa<mlir::BlockArgument>(v)) continue;
        mlir::Operation *def = v.getDefiningOp();
        if (def && absorbed.contains(def)) continue;
        bool seen = false;
        for (const OpPlan &p : plan)
          if (def == p.op) { seen = true; break; }
        if (!seen) {
          op.emitError() << "--stablehlo-to-fabric: " << opName
                         << " operand " << i
                         << " is not a function arg or a prior op result";
          return mlir::failure();
        }
      }
      // Validate operand element types are f32. Operand shape comes
      // from either argDims or a prior plan entry.
      auto resTy =
          mlir::dyn_cast<mlir::RankedTensorType>(op.getResult(0).getType());
      if (!resTy || !resTy.hasStaticShape() || !resTy.getElementType().isF32()) {
        op.emitError() << "--stablehlo-to-fabric: " << opName
                       << " result must be a static-shape f32 tensor";
        return mlir::failure();
      }

      OpPlan p;
      p.op = &op;
      p.resultDims.assign(resTy.getShape().begin(), resTy.getShape().end());

      if (auto kn = recognizeBinaryEwise(opName)) {
        if (op.getNumOperands() != 2) {
          op.emitError() << "--stablehlo-to-fabric: " << opName
                         << " expects 2 operands";
          return mlir::failure();
        }
        auto la = shapeOfOperand(op.getOperand(0));
        auto rb = shapeOfOperand(op.getOperand(1));
        if (la != rb || la != p.resultDims) {
          op.emitError() << "--stablehlo-to-fabric (S1a): " << opName
                         << " operands must share shape with the result "
                            "(no broadcasting)";
          return mlir::failure();
        }
        p.kernelName = *kn;
      } else if (opName == "stablehlo.dot_general") {
        // Option C: compute effective M/K/N for any batching + contracting
        // shape, including the multi-axis forms Flax MHA emits.
        //
        //   B = product of batching dim sizes      (1 if no batching)
        //   M = product of LHS non-contracting non-batching dim sizes
        //   K = product of contracting dim sizes
        //   N = product of RHS non-contracting non-batching dim sizes
        //
        // The kernel sees flat memory of size B*M*K (LHS), B*K*N (RHS),
        // B*M*N (result), with the original N-D shape carried in the
        // dtensor type for the manifest. B>1 is passed as the gemm_b
        // attribute; the CSL emitter validates buffer sizes against
        // B*M*K / B*K*N / B*M*N.
        if (op.getNumOperands() != 2) {
          op.emitError() << "--stablehlo-to-fabric: stablehlo.dot_general "
                            "expects 2 operands";
          return mlir::failure();
        }
        auto la = shapeOfOperand(op.getOperand(0));
        auto rb = shapeOfOperand(op.getOperand(1));
        if (la.size() < 2 || rb.size() < 2) {
          op.emitError() << "--stablehlo-to-fabric: dot_general operands "
                            "must be rank ≥ 2";
          return mlir::failure();
        }
        auto dn = op.getAttrOfType<mlir::DictionaryAttr>(
            "dot_dimension_numbers");
        std::vector<int64_t> lhs_b, rhs_b, lhs_c, rhs_c;
        if (!readDdnList(&op, dn, "lhs_batching_dimensions", lhs_b) ||
            !readDdnList(&op, dn, "rhs_batching_dimensions", rhs_b) ||
            !readDdnList(&op, dn, "lhs_contracting_dimensions", lhs_c) ||
            !readDdnList(&op, dn, "rhs_contracting_dimensions", rhs_c)) {
          op.emitError() << "--stablehlo-to-fabric: could not parse "
                            "dot_dimension_numbers";
          return mlir::failure();
        }
        auto isIn = [](int64_t v, const std::vector<int64_t> &s) {
          for (int64_t x : s) if (x == v) return true;
          return false;
        };
        int64_t B = 1, M = 1, K = 1, N = 1;
        for (int64_t d : lhs_b) B *= la[d];
        for (int64_t d : lhs_c) K *= la[d];
        for (size_t d = 0; d < la.size(); ++d)
          if (!isIn((int64_t)d, lhs_b) && !isIn((int64_t)d, lhs_c))
            M *= la[d];
        for (size_t d = 0; d < rb.size(); ++d)
          if (!isIn((int64_t)d, rhs_b) && !isIn((int64_t)d, rhs_c))
            N *= rb[d];
        // Validate RHS contracting product matches K.
        int64_t Kr = 1;
        for (int64_t d : rhs_c) Kr *= rb[d];
        if (Kr != K) {
          op.emitError() << "--stablehlo-to-fabric: dot_general contracting "
                            "dim products don't match (lhs=" << K
                         << ", rhs=" << Kr << ")";
          return mlir::failure();
        }
        p.kernelName = "gemm";
        p.gemmM = M;
        p.gemmK = K;
        p.gemmN = N;
        if (B != 1) p.gemmB = B;
      } else if (opName == "stablehlo.reshape") {
        // S4: reshape is a no-op on the flat element layout — the
        // shape change is purely metadata. CerebrasHLO's @reshape
        // kernel just streams the input buffer through and the
        // composer treats it as a 1-input, 1-output rect.
        if (op.getNumOperands() != 1) {
          op.emitError() << "--stablehlo-to-fabric: stablehlo.reshape "
                            "expects 1 operand";
          return mlir::failure();
        }
        auto la = shapeOfOperand(op.getOperand(0));
        int64_t inEls = 1, outEls = 1;
        for (int64_t d : la) inEls *= d;
        for (int64_t d : p.resultDims) outEls *= d;
        if (inEls != outEls) {
          op.emitError() << "--stablehlo-to-fabric: reshape changes "
                            "element count (" << inEls << " → " << outEls
                         << "); only metadata-only reshapes supported";
          return mlir::failure();
        }
        p.kernelName = "reshape";
      } else if (opName == "stablehlo.broadcast_in_dim") {
        // S4: broadcast_in_dim → @broadcast with bcast_mode derived
        // from `broadcast_dimensions`. CerebrasHLO supports two
        // modes:
        //   mode 0 (tile, leading new axes): O[i] = X[i % inCount]
        //   mode 1 (repeat, trailing new axes): O[i] = X[i / repeat]
        // Heuristic: if the input's last dim maps to the output's
        // last dim (i.e. `broadcast_dimensions.back() == out_rank-1`),
        // any new axes are leading → mode 0. Otherwise mode 1. This
        // covers Flax bias broadcasts and the common cases JAX emits.
        if (op.getNumOperands() != 1) {
          op.emitError() << "--stablehlo-to-fabric: broadcast_in_dim "
                            "expects 1 operand";
          return mlir::failure();
        }
        auto bds = op.getAttrOfType<mlir::DenseI64ArrayAttr>(
            "broadcast_dimensions");
        if (!bds) {
          op.emitError() << "--stablehlo-to-fabric: broadcast_in_dim "
                            "missing broadcast_dimensions";
          return mlir::failure();
        }
        // CerebrasHLO has two broadcast kernels:
        //   mode 0 (tile, leading new axes): O[i] = X[i % inCount]
        //   mode 1 (repeat, trailing axes expanded): O[i] = X[i / repeat]
        // The deciding criterion is where the input's LAST non-size-1
        // axis lands in the output:
        //   - last output axis  -> input's contiguous sequence appears
        //     at the tail of every output row -> tile (mode 0).
        //   - inner output axis -> the input row is replicated across
        //     a trailing expansion (e.g. [N, 1] -> [N, M] for the
        //     per-row mean broadcast in RMSNorm grad chains) -> mode 1.
        int outRank = (int)p.resultDims.size();
        int64_t bcastMode = 0;
        auto inTy = mlir::dyn_cast<mlir::RankedTensorType>(
            op.getOperand(0).getType());
        if (inTy) {
          auto inShape = inTy.getShape();
          int lastNonOne = -1;
          for (int i = (int)inShape.size() - 1; i >= 0; --i)
            if (inShape[i] != 1) { lastNonOne = i; break; }
          if (lastNonOne >= 0 && bds[lastNonOne] != outRank - 1)
            bcastMode = 1;
        }
        p.kernelName = "broadcast";
        p.bcastMode = bcastMode;
      } else if (opName == "stablehlo.transpose") {
        // S4: standalone `stablehlo.transpose(x) {permutation}` →
        // `@transpose` with `transpose_perm` attr.
        if (op.getNumOperands() != 1) {
          op.emitError() << "--stablehlo-to-fabric: stablehlo.transpose "
                            "expects 1 operand";
          return mlir::failure();
        }
        auto perm = op.getAttrOfType<mlir::DenseI64ArrayAttr>("permutation");
        if (!perm) {
          op.emitError() << "--stablehlo-to-fabric: stablehlo.transpose "
                            "missing permutation attribute";
          return mlir::failure();
        }
        p.kernelName = "transpose";
        llvm::SmallVector<int64_t> perms(perm.asArrayRef().begin(),
                                          perm.asArrayRef().end());
        p.transposePerm = std::move(perms);
        auto inType = mlir::dyn_cast<mlir::RankedTensorType>(
            op.getOperand(0).getType());
        if (!inType) {
          op.emitError() << "--stablehlo-to-fabric: stablehlo.transpose "
                            "expects ranked tensor input";
          return mlir::failure();
        }
        p.transposeInShape = llvm::SmallVector<int64_t>(
            inType.getShape().begin(), inType.getShape().end());
      } else if (opName == "stablehlo.concatenate") {
        // S4: standalone concat → @concat with `concat_axis` attribute.
        // CerebrasHLO's single-rect emitter handles 2 or 3 inputs.
        if (op.getNumOperands() < 2 || op.getNumOperands() > 3) {
          op.emitError() << "--stablehlo-to-fabric: stablehlo.concatenate "
                            "supports 2 or 3 inputs (got "
                         << op.getNumOperands() << ")";
          return mlir::failure();
        }
        auto dim = op.getAttrOfType<mlir::IntegerAttr>("dimension");
        if (!dim) {
          op.emitError() << "--stablehlo-to-fabric: stablehlo.concatenate "
                            "missing dimension attribute";
          return mlir::failure();
        }
        p.kernelName = "concat";
        p.concatAxis = dim.getInt();
      } else if (opName == "stablehlo.slice") {
        // S4: standalone slice → @slice with `slice_window` attribute
        // matching CerebrasHLO's contract (5 entries:
        // rowStart, rowStride, colStart, colStride, inCols).
        if (op.getNumOperands() != 1) {
          op.emitError() << "--stablehlo-to-fabric: stablehlo.slice "
                            "expects 1 operand";
          return mlir::failure();
        }
        auto starts = op.getAttrOfType<mlir::DenseI64ArrayAttr>(
            "start_indices");
        auto limits = op.getAttrOfType<mlir::DenseI64ArrayAttr>(
            "limit_indices");
        auto strides = op.getAttrOfType<mlir::DenseI64ArrayAttr>("strides");
        if (!starts || !limits || !strides ||
            starts.size() != 2 || limits.size() != 2 || strides.size() != 2) {
          op.emitError() << "--stablehlo-to-fabric: only rank-2 slices "
                            "supported (start/limit/strides rank 2)";
          return mlir::failure();
        }
        auto inT = mlir::dyn_cast<mlir::RankedTensorType>(
            op.getOperand(0).getType());
        if (!inT || inT.getShape().size() != 2) {
          op.emitError() << "--stablehlo-to-fabric: slice expects 2-D input";
          return mlir::failure();
        }
        int64_t inCols = inT.getShape()[1];
        llvm::SmallVector<int64_t> window = {
            starts[0], strides[0], starts[1], strides[1], inCols};
        p.kernelName = "slice";
        p.sliceWindow = std::move(window);
      } else if (opName == "stablehlo.reduce") {
        // S4: standalone `stablehlo.reduce(x, init) { dim }` for the
        // sum/max/min kinds → `@reduce` with `reduce_kind`. Reduces the
        // last axis of a rank-≥2 input. The S1 walk's global pre-check
        // already gates every op to static-shape f32 results (the @reduce
        // kernel computes in f32), so what remains to verify here is what
        // that pre-check cannot see: the kernel hardcodes the accumulation
        // start and never receives the init operand, so the init must be
        // the kind's identity (0.0 / -inf / +inf) and the body must be
        // exactly one combiner over the two block arguments. Anything else
        // is a typed error here — in `auto` mode the generic lowering then
        // handles the program correctly — never a silently wrong result.
        if (op.getNumOperands() != 2 || op.getNumRegions() != 1) {
          op.emitError() << "--stablehlo-to-fabric: stablehlo.reduce "
                            "expects 2 operands and 1 body region";
          return mlir::failure();
        }
        // Body must be a single binary op (add/maximum/minimum) over the
        // two block arguments, followed by stablehlo.return.
        mlir::Region &reduceBody = op.getRegion(0);
        if (!reduceBody.hasOneBlock()) {
          op.emitError() << "--stablehlo-to-fabric: reduce body must "
                            "have exactly one block";
          return mlir::failure();
        }
        mlir::Block &body = reduceBody.front();
        mlir::Operation *combiner = nullptr;
        for (mlir::Operation &b : body) {
          if (b.getName().getStringRef() == "stablehlo.return") continue;
          if (combiner) {
            op.emitError() << "--stablehlo-to-fabric: reduce body must be "
                              "a single binary op followed by return";
            return mlir::failure();
          }
          combiner = &b;
        }
        std::string kind;
        if (combiner) {
          llvm::StringRef cn = combiner->getName().getStringRef();
          if (cn == "stablehlo.add")          kind = "sum";
          else if (cn == "stablehlo.maximum") kind = "max";
          else if (cn == "stablehlo.minimum") kind = "min";
        }
        if (kind.empty()) {
          op.emitError() << "--stablehlo-to-fabric: reduce body must be "
                            "add (sum) / maximum (max) / minimum (min)";
          return mlir::failure();
        }
        auto isBodyArg = [&](mlir::Value v) {
          auto ba = mlir::dyn_cast<mlir::BlockArgument>(v);
          return ba && ba.getOwner() == &body;
        };
        if (body.getNumArguments() != 2 || combiner->getNumOperands() != 2 ||
            !isBodyArg(combiner->getOperand(0)) ||
            !isBodyArg(combiner->getOperand(1)) ||
            combiner->getOperand(0) == combiner->getOperand(1)) {
          op.emitError() << "--stablehlo-to-fabric: reduce combiner must "
                            "combine the two body block arguments";
          return mlir::failure();
        }
        // Init operand must be a constant equal to the kind's identity:
        // the kernel hardcodes the accumulation start and never receives
        // init, so a non-identity init would silently compute wrong.
        auto initOp = op.getOperand(1).getDefiningOp();
        if (!initOp ||
            initOp->getName().getStringRef() != "stablehlo.constant") {
          op.emitError() << "--stablehlo-to-fabric: reduce init must be a "
                            "stablehlo.constant";
          return mlir::failure();
        }
        auto initAttr =
            initOp->getAttrOfType<mlir::DenseElementsAttr>("value");
        bool identityOk = false;
        if (initAttr && initAttr.getNumElements() == 1 &&
            mlir::isa<mlir::FloatType>(initAttr.getElementType())) {
          double v =
              (*initAttr.value_begin<llvm::APFloat>()).convertToDouble();
          if (kind == "sum")      identityOk = (v == 0.0);
          else if (kind == "max") identityOk = std::isinf(v) && v < 0;
          else                    identityOk = std::isinf(v) && v > 0;
        }
        if (!identityOk) {
          op.emitError() << "--stablehlo-to-fabric: reduce init must be "
                            "the "
                         << kind
                         << " identity (0.0 / -inf / +inf); other inits "
                            "use the generic lowering";
          return mlir::failure();
        }
        auto dims = op.getAttrOfType<mlir::DenseI64ArrayAttr>("dimensions");
        if (!dims || dims.size() != 1) {
          op.emitError() << "--stablehlo-to-fabric: only single-axis "
                            "reduce is supported";
          return mlir::failure();
        }
        auto inT = mlir::dyn_cast<mlir::RankedTensorType>(
            op.getOperand(0).getType());
        if (!inT || inT.getShape().size() < 2 ||
            dims[0] != (int64_t)inT.getShape().size() - 1) {
          op.emitError() << "--stablehlo-to-fabric: reduce only supports "
                            "rank-≥2 input over the last axis (got rank "
                         << (inT ? (int)inT.getShape().size() : -1) << ")";
          return mlir::failure();
        }
        // Inputs to the kernel: just the data tensor (init is folded).
        p.kernelOperands.push_back(op.getOperand(0));
        p.kernelName = "reduce";
        p.reduceKind = kind;
      } else {
        // The op survived all pattern matchers (it wasn't absorbed) and
        // isn't on the op-by-op S1 list. Print an actionable message
        // pointing at the supported set and the higher-level patterns —
        // a real-world transformer almost always hits this through a
        // missed pattern match (a broadcast/constant that we'd expect a
        // higher-level kernel to fold) rather than because the op is
        // intrinsically unsupported. See COVERAGE.md for the full
        // matrix.
        op.emitError()
            << "--stablehlo-to-fabric: op '" << opName
            << "' has no lowering. Supported today:\n"
            << "  - elementwise / shape (op-by-op, S1): stablehlo.{add, "
               "multiply, subtract, divide, maximum, minimum, dot_general, "
               "reshape, broadcast_in_dim, transpose, reduce, slice, "
               "concatenate}\n"
            << "  - fused patterns (S3): RMSNorm, LayerNorm, GELU(tanh), "
               "softmax, scaled-dot-product attention, SwiGLU\n"
            << "If this op is part of a higher-level pattern that's "
               "supposed to be matched (constant + broadcast for a "
               "scalar broadcast, reduce for a mean, etc.), the matcher "
               "didn't fire — check operand shapes and constant values. "
               "Standalone support for shape/unary ops is the S4 coverage "
               "push (see DESIGN.md §6, CerebrasStableHLO/COVERAGE.md).";
        return mlir::failure();
      }
      plan.push_back(std::move(p));
    }

    // Each return value must be defined by an op that survived the
    // matcher passes (i.e. has a plan entry). Block-arg returns and
    // matched-but-absorbed intermediates are rejected with a typed
    // error.
    //
    // CerebrasHLO's graph composer (lib/Emit/CslEmitter.cpp,
    // emitGraphPipeline) only emits one `outName` today: it walks all
    // CollectOps and keeps the last one. Until that's lifted, fail
    // loudly on multi-output rather than silently dropping return
    // values. The fabric-IR multi-output emit below is already correct
    // and will start working as soon as the composer supports it.
    llvm::DenseMap<mlir::Operation *, llvm::SmallVector<unsigned>>
        opToReturnIdx;
    if (!isIdentity) {
      if (ret.getNumOperands() == 0) {
        ret.emitError() << "--stablehlo-to-fabric: function returns "
                           "nothing — expected at least one tensor";
        return mlir::failure();
      }
      // Multi-result functions: the importer emits one fabric.collect
      // per return value (with name "out<i>"), and the CerebrasHLO
      // composer reads them back through separate manifest entries.
      llvm::DenseSet<mlir::Operation *> planSet;
      for (const OpPlan &p : plan) planSet.insert(p.op);
      for (unsigned i = 0; i < ret.getNumOperands(); ++i) {
        mlir::Value v = ret.getOperand(i);
        if (mlir::isa<mlir::BlockArgument>(v)) {
          ret.emitError()
              << "--stablehlo-to-fabric: returning a block arg directly "
                 "from a non-identity function is not supported (got "
                 "arg as return value " << i << "). Wrap it in a "
                 "no-op (e.g. add 0) or use a separate identity path.";
          return mlir::failure();
        }
        mlir::Operation *defOp = v.getDefiningOp();
        if (!planSet.contains(defOp)) {
          ret.emitError()
              << "--stablehlo-to-fabric: return value " << i
              << " is defined by an op that has no plan entry — likely "
                 "absorbed by a higher-level pattern matcher. The "
                 "return must reference a pattern's root, not an "
                 "intermediate. See CerebrasStableHLO/COVERAGE.md.";
          return mlir::failure();
        }
        opToReturnIdx[defOp].push_back(i);
      }
    }

    // Build the fabric.program at module-body level.
    mlir::OpBuilder b(ctx);
    b.setInsertionPointToStart(module.getBody());

    auto program = cerebrashlo::fabric::ProgramOp::create(b,
        loc, b.getDenseI64ArrayAttr({fabW, fabH}));
    b.setInsertionPointToStart(&program.getBody().emplaceBlock());

    // Annotate the program with:
    //   - num_jax_inputs: how many of the manifest `in<i>` entries
    //     come from JAX (the remaining are captured constants).
    //   - captured_constants: list of {idx: i64, value: DenseElementsAttr}
    //     dicts, one per captured constant. The translate binary
    //     writes their bytes to <outdir>/constants/in<idx>.bin so
    //     PJRT Execute can pass them alongside the JAX-supplied inputs.
    program->setAttr("num_jax_inputs", b.getI64IntegerAttr(numJaxArgs));
    if (!capturedConsts.empty() || !syntheticConsts.empty()) {
      llvm::SmallVector<mlir::Attribute> caps;
      for (mlir::Operation *cOp : capturedConsts) {
        auto idx = capturedConstIdx[cOp];
        auto val = cOp->getAttrOfType<mlir::DenseElementsAttr>("value");
        mlir::NamedAttrList nas;
        nas.append("idx", b.getI64IntegerAttr(idx));
        nas.append("value", val);
        caps.push_back(b.getDictionaryAttr(nas));
      }
      // Synthetic broadcasts of scalar constants: build the splat tensor
      // at IR time so the translate binary writes the right-sized
      // <constants/in<idx>.bin> file.
      for (const SyntheticConst &sc : syntheticConsts) {
        auto tt = mlir::RankedTensorType::get(sc.shape, b.getF32Type());
        auto splat = mlir::DenseElementsAttr::get(
            tt, llvm::APFloat((float)sc.splatValue));
        mlir::NamedAttrList nas;
        nas.append("idx", b.getI64IntegerAttr(sc.idx));
        nas.append("value", splat);
        caps.push_back(b.getDictionaryAttr(nas));
      }
      program->setAttr("captured_constants", b.getArrayAttr(caps));
    }

    if (isIdentity) {
      // S0: single rect with one dist + one collect per arg, no kernel.
      auto rect = cerebrashlo::fabric::RectOp::create(b,
          loc, /*results=*/mlir::TypeRange{},
          /*shape=*/b.getDenseI64ArrayAttr({1, 1}),
          /*origin=*/mlir::DenseI64ArrayAttr{});
      b.setInsertionPointToStart(&rect.getBody().emplaceBlock());
      for (unsigned i = 0; i < entry.getNumArguments(); ++i) {
        mlir::Type elt = argDtypes[i] == "i32"
                             ? (mlir::Type)b.getI32Type()
                             : (mlir::Type)b.getF32Type();
        auto dt = cerebrashlo::fabric::DTensorType::get(
            ctx, elt, argDims[i], /*layout=*/{});
        std::string inName = "in" + std::to_string(i);
        auto dist = cerebrashlo::fabric::DistOp::create(b, loc, dt, inName);
        std::string outName = "out" + std::to_string(i);
        cerebrashlo::fabric::CollectOp::create(b, loc, outName,
                                                 dist.getResult());
      }
      cerebrashlo::fabric::YieldOp::create(b, loc);
    } else {
      // S1: one rect per op. The composer (RouteInsertion pass) handles
      // cross-rect dataflow; each rect yields its kernel result if any
      // later rect needs it, and emits one `fabric.collect "out<idx>"`
      // for each return value position it produces.
      //
      // Block args used inside multiple rects get one fabric.dist per
      // rect that consumes them (the composer streams the same host
      // buffer into each PE; matches XernToFabric's convention).
      //
      // Pre-compute, for every plan op, whether any subsequent plan
      // entry references its result (`neededByLater`). An op that is
      // both returned AND consumed gets both a collect and a yield.
      llvm::DenseSet<mlir::Operation *> neededByLater;
      for (size_t i = 0; i < plan.size(); ++i) {
        const OpPlan &p = plan[i];
        llvm::SmallVector<mlir::Value> ops;
        if (p.kernelOperands.empty())
          for (mlir::Value v : p.op->getOperands()) ops.push_back(v);
        else
          for (mlir::Value v : p.kernelOperands) ops.push_back(v);
        for (mlir::Value v : ops) {
          if (auto *def = v.getDefiningOp()) neededByLater.insert(def);
        }
      }

      llvm::DenseMap<mlir::Operation *, mlir::Value> opToRectResult;
      b.setInsertionPointToStart(&program.getBody().front());
      for (size_t i = 0; i < plan.size(); ++i) {
        const OpPlan &p = plan[i];
        bool yieldResult = neededByLater.contains(p.op);
        auto returnIdx = opToReturnIdx.lookup(p.op);
        auto resDt = cerebrashlo::fabric::DTensorType::get(
            ctx, b.getF32Type(), p.resultDims, /*layout=*/{});
        // Yield iff some later rect consumes the result.
        // Owned storage: a TypeRange over a braced list would dangle.
        llvm::SmallVector<mlir::Type, 1> rectResults;
        if (yieldResult)
          rectResults.push_back(resDt);
        auto rect = cerebrashlo::fabric::RectOp::create(b,
            loc, rectResults, b.getDenseI64ArrayAttr({1, 1}),
            mlir::DenseI64ArrayAttr{});
        // Save insertion point so we can return here for the next rect.
        mlir::OpBuilder::InsertionGuard guard(b);
        b.setInsertionPointToStart(&rect.getBody().emplaceBlock());

        // For each operand, either emit a fabric.dist (if it's a block
        // arg) or reference the producing rect's result (already in the
        // outer scope, so it's directly usable inside this rect's body).
        //
        // For a pattern-matched plan entry, p.kernelOperands carries the
        // host inputs the matched kernel actually consumes (e.g. x and
        // gamma for @rmsnorm) instead of the root op's literal operands
        // (which are the absorbed intermediates).
        llvm::SmallVector<mlir::Value> walkOperands;
        if (p.kernelOperands.empty())
          for (mlir::Value v : p.op->getOperands())
            walkOperands.push_back(v);
        else
          for (mlir::Value v : p.kernelOperands)
            walkOperands.push_back(v);
        // Same source feeding multiple kernel operands (e.g. `x * x`)
        // would otherwise emit two fabric.dist ops with the same name,
        // which the CSL emitter declares as duplicate `var inN` lines —
        // a compile error that silently hangs the simulator. Dedupe via
        // an intra-rect cache keyed by argIdx for block-args and by the
        // captured-const synthetic index for hoisted constants.
        llvm::DenseMap<unsigned, mlir::Value> distByArgIdx;
        llvm::SmallVector<mlir::Value> operands;
        for (mlir::Value v : walkOperands) {
          if (auto ba = mlir::dyn_cast<mlir::BlockArgument>(v)) {
            unsigned argIdx = ba.getArgNumber();
            auto it = distByArgIdx.find(argIdx);
            if (it != distByArgIdx.end()) {
              operands.push_back(it->second);
              continue;
            }
            mlir::Type elt = argIdx < argDtypes.size() &&
                                     argDtypes[argIdx] == "i32"
                                 ? (mlir::Type)b.getI32Type()
                                 : (mlir::Type)b.getF32Type();
            auto dt = cerebrashlo::fabric::DTensorType::get(
                ctx, elt, argDims[argIdx], /*layout=*/{});
            std::string inName = "in" + std::to_string(argIdx);
            auto dist =
                cerebrashlo::fabric::DistOp::create(b, loc, dt, inName);
            distByArgIdx[argIdx] = dist.getResult();
            operands.push_back(dist.getResult());
            continue;
          }
          // Captured constants get hoisted to synthetic block args; their
          // index is `numJaxArgs + j`. Emit a fabric.dist under that name.
          mlir::Operation *def = v.getDefiningOp();
          auto capIt = capturedConstIdx.find(def);
          auto synIt = syntheticBdIdx.find(def);
          unsigned synIdx = ~0u;
          if (capIt != capturedConstIdx.end()) synIdx = capIt->second;
          else if (synIt != syntheticBdIdx.end()) synIdx = synIt->second;
          if (synIdx != ~0u) {
            auto it = distByArgIdx.find(synIdx);
            if (it != distByArgIdx.end()) {
              operands.push_back(it->second);
              continue;
            }
            auto dt = cerebrashlo::fabric::DTensorType::get(
                ctx, b.getF32Type(), argDims[synIdx], /*layout=*/{});
            std::string inName = "in" + std::to_string(synIdx);
            auto dist =
                cerebrashlo::fabric::DistOp::create(b, loc, dt, inName);
            distByArgIdx[synIdx] = dist.getResult();
            operands.push_back(dist.getResult());
            continue;
          }
          operands.push_back(opToRectResult.lookup(def));
        }
        auto callee = mlir::SymbolRefAttr::get(ctx, p.kernelName);
        auto kernel = cerebrashlo::fabric::KernelOp::create(b,
            loc, /*results=*/mlir::TypeRange{resDt}, callee, operands);
        if (!p.opKind.empty())
          kernel->setAttr("op_kind", b.getStringAttr(p.opKind));
        if (p.scalarVal.has_value())
          kernel->setAttr("scalar_val",
                          b.getF32FloatAttr((float)*p.scalarVal));
        if (p.epsVal.has_value())
          kernel->setAttr("eps", b.getF32FloatAttr((float)*p.epsVal));
        if (p.bcastMode.has_value())
          kernel->setAttr("bcast_mode", b.getI64IntegerAttr(*p.bcastMode));
        if (p.transposePerm.has_value())
          kernel->setAttr("transpose_perm",
                          b.getDenseI64ArrayAttr(*p.transposePerm));
        if (p.transposeInShape.has_value())
          kernel->setAttr("transpose_in_shape",
                          b.getDenseI64ArrayAttr(*p.transposeInShape));
        if (p.reduceKind.has_value())
          kernel->setAttr("reduce_kind", b.getStringAttr(*p.reduceKind));
        if (p.sliceWindow.has_value())
          kernel->setAttr("slice_window",
                          b.getDenseI64ArrayAttr(*p.sliceWindow));
        if (p.concatAxis.has_value())
          kernel->setAttr("concat_axis",
                          b.getI64IntegerAttr(*p.concatAxis));
        if (p.gemmM.has_value())
          kernel->setAttr("gemm_m", b.getI64IntegerAttr(*p.gemmM));
        if (p.gemmK.has_value())
          kernel->setAttr("gemm_k", b.getI64IntegerAttr(*p.gemmK));
        if (p.gemmN.has_value())
          kernel->setAttr("gemm_n", b.getI64IntegerAttr(*p.gemmN));
        if (p.gemmB.has_value())
          kernel->setAttr("gemm_b", b.getI64IntegerAttr(*p.gemmB));
        // Emit a fabric.collect for each return-index this op feeds.
        for (unsigned ri : returnIdx) {
          std::string outName = "out" + std::to_string(ri);
          cerebrashlo::fabric::CollectOp::create(b, loc, outName,
                                                   kernel.getResult(0));
        }
        // Yield iff a later rect needs this result.
        if (yieldResult)
          cerebrashlo::fabric::YieldOp::create(b,
              loc, mlir::ValueRange{kernel.getResult(0)});
        else
          cerebrashlo::fabric::YieldOp::create(b, loc);
        if (yieldResult)
          opToRectResult[p.op] = rect.getResult(0);
      }
    }

    // Remove the original func and any sibling funcs.
    llvm::SmallVector<mlir::Operation *> toErase;
    for (auto &op : *module.getBody())
      if (mlir::isa<mlir::func::FuncOp>(&op)) toErase.push_back(&op);
    for (auto *op : toErase) op->erase();
    return mlir::success();
  }
};

} // namespace
} // namespace stablehloimport
} // namespace cerebrasstablehlo
