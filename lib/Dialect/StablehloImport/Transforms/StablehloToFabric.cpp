//===- StablehloToFabric.cpp - StableHLO -> Fabric importer -----*- C++ -*-===//
//
// S0/S1 of the front door (DESIGN.md §3 + §6): turn a parsed StableHLO
// module into a `fabric.program` that CerebrasHLO's existing passes can
// drive through placement → routing → color allocation → CSL emit →
// cslc → SdkRuntime.
//
// Three shapes are recognized today:
//   S0  — pure identity: `func @main(%argN...) -> %argN...`. Lowers to a
//          fabric.rect made entirely of `fabric.dist` + `fabric.collect`
//          pairs (no kernel — the rect does nothing on-device for an
//          identity).
//   S1a — a single binary elementwise op over block args:
//          `f(%a, %b) = stablehlo.{add,multiply,subtract,divide,
//          maximum,minimum}(%a, %b)`. Lowers to `fabric.kernel @op(%a,
//          %b) -> %out`. Both operands must be static-shape f32 tensors
//          with the same shape.
//   S1b — a single 2-D × 2-D `stablehlo.dot_general` (the JAX shape for
//          `a @ b`). Lowers to `fabric.kernel @gemm(%a, %b)` — the
//          battle-tested P1 kernel CerebrasHLO already runs on the
//          simulator. Requires the standard matmul dot_dimension_numbers
//          (lhs_contracting=[1], rhs_contracting=[0], no batching).
//
// Anything richer (multi-op programs, non-f32, broadcasting, batched
// dot_general) is a loud-fail with the op name + source location baked
// in (DESIGN.md C3). Those land in later phases.
//
//===----------------------------------------------------------------------===//

#include "cerebrasstablehlo/Dialect/StablehloImport/Transforms/Passes.h"

#include "cerebrashlo/Dialect/Fabric/IR/FabricDialect.h"
#include "cerebrashlo/Dialect/Fabric/IR/FabricOps.h"
#include "cerebrashlo/Dialect/Fabric/IR/FabricTypes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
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

// Extract (shape, element type) from a ranked tensor; returns false on
// dynamic / unranked / unsupported types. S0 supports f32 only — anything
// else loud-fails. Broader dtype support comes with the elementwise
// allow-list in S1.
bool extractRankedF32(mlir::Type t, std::vector<int64_t> &dims) {
  auto rt = mlir::dyn_cast<mlir::RankedTensorType>(t);
  if (!rt || !rt.hasStaticShape()) return false;
  if (!rt.getElementType().isF32()) return false;
  dims.assign(rt.getShape().begin(), rt.getShape().end());
  return true;
}

struct StablehloToFabricPass
    : public impl::StablehloToFabricBase<StablehloToFabricPass> {
  using impl::StablehloToFabricBase<StablehloToFabricPass>::StablehloToFabricBase;

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();
    mlir::MLIRContext *ctx = module.getContext();
    mlir::Location loc = module.getLoc();

    int64_t fabW = 0, fabH = 0;
    if (!parseFabricDims(fabricDimsStr, fabW, fabH)) {
      module.emitError()
          << "--stablehlo-to-fabric: invalid --fabric-dims='"
          << fabricDimsStr << "' (expected 'W,H' positive integers)";
      return signalPassFailure();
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
      return signalPassFailure();
    }
    if (entry.getBlocks().size() != 1) {
      entry.emitError() << "--stablehlo-to-fabric: entry function must have "
                           "exactly one block (got "
                        << entry.getBlocks().size() << ")";
      return signalPassFailure();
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
      return signalPassFailure();
    }
    auto ret = mlir::cast<mlir::func::ReturnOp>(term);

    // Recognize stablehlo binary elementwise op name → fabric kernel name.
    auto recognizeBinaryEwise =
        [](llvm::StringRef name) -> std::optional<std::string> {
      if (name == "stablehlo.add")      return std::string("add");
      if (name == "stablehlo.multiply") return std::string("multiply");
      if (name == "stablehlo.subtract") return std::string("subtract");
      if (name == "stablehlo.divide")   return std::string("divide");
      if (name == "stablehlo.maximum")  return std::string("maximum");
      if (name == "stablehlo.minimum")  return std::string("minimum");
      return std::nullopt;
    };

    // Read a list-of-i64 attribute from either:
    //   - top-level DenseI64ArrayAttr (`name = array<i64: 1>`), or
    //   - a value inside a sibling `dot_dimension_numbers` DictionaryAttr
    //     stored as either DenseI64ArrayAttr or ArrayAttr<IntegerAttr>.
    // Missing fields default to empty (matches JAX's omitted-when-empty
    // convention inside #stablehlo.dot<…>).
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

    // Classify the body and validate its shape. `kernelOp` is non-null for
    // the S1a/S1b kernel cases; null for S0 identity.
    mlir::Operation *kernelOp = nullptr;
    std::string kernelName;
    bool isGemm = false;
    if (bodyOps.size() == 1) {
      mlir::Operation &op = *bodyOps.front();
      llvm::StringRef opName = op.getName().getStringRef();
      auto kn = recognizeBinaryEwise(opName);
      if (kn) {
        kernelName = *kn;
      } else if (opName == "stablehlo.dot_general") {
        // S1b: a 2-D × 2-D dot_general with the standard matmul
        // dot_dimension_numbers maps onto CerebrasHLO's @gemm kernel.
        kernelName = "gemm";
        isGemm = true;
      } else {
        op.emitError() << "--stablehlo-to-fabric: op '" << opName
                       << "' not supported yet (S1 accepts "
                          "stablehlo.{add, multiply, subtract, divide, "
                          "maximum, minimum, dot_general})";
        return signalPassFailure();
      }
      if (op.getNumOperands() != 2 || op.getNumResults() != 1) {
        op.emitError() << "--stablehlo-to-fabric: " << opName
                       << " expected 2 operands + 1 result";
        return signalPassFailure();
      }
      for (unsigned i = 0; i < 2; ++i) {
        auto ba = mlir::dyn_cast<mlir::BlockArgument>(op.getOperand(i));
        if (!ba || ba.getOwner() != &body) {
          op.emitError() << "--stablehlo-to-fabric (S1): " << opName
                         << " operand " << i
                         << " must be a function argument (no "
                            "intermediate values in v1)";
          return signalPassFailure();
        }
      }
      if (ret.getNumOperands() != 1 ||
          ret.getOperand(0) != op.getResult(0)) {
        ret.emitError() << "--stablehlo-to-fabric (S1): the function "
                           "must return exactly the kernel result";
        return signalPassFailure();
      }
      if (isGemm) {
        // dot_general must be a standard matmul: 2-D × 2-D operands,
        // contracting dim 1 of lhs and 0 of rhs, no batching dims.
        auto dn = op.getAttrOfType<mlir::DictionaryAttr>(
            "dot_dimension_numbers");
        std::vector<int64_t> lhs_b, rhs_b, lhs_c, rhs_c;
        bool ok = readDdnList(&op, dn, "lhs_batching_dimensions", lhs_b) &&
                  readDdnList(&op, dn, "rhs_batching_dimensions", rhs_b) &&
                  readDdnList(&op, dn, "lhs_contracting_dimensions", lhs_c) &&
                  readDdnList(&op, dn, "rhs_contracting_dimensions", rhs_c);
        if (!ok) {
          op.emitError() << "--stablehlo-to-fabric (S1b): could not parse "
                            "dot_dimension_numbers (expected i64-array "
                            "fields, either top-level or inside a "
                            "DictionaryAttr)";
          return signalPassFailure();
        }
        if (!lhs_b.empty() || !rhs_b.empty()) {
          op.emitError() << "--stablehlo-to-fabric (S1b): batched "
                            "dot_general not supported (got batching "
                            "dims)";
          return signalPassFailure();
        }
        if (lhs_c != std::vector<int64_t>{1} ||
            rhs_c != std::vector<int64_t>{0}) {
          op.emitError() << "--stablehlo-to-fabric (S1b): dot_general "
                            "must be a standard 2-D matmul "
                            "(lhs_contracting=[1], rhs_contracting=[0]); "
                            "general contractions arrive in S2";
          return signalPassFailure();
        }
      }
      kernelOp = &op;
    } else if (bodyOps.empty()) {
      // S0 identity — every return value is its matching block arg.
      if (ret.getNumOperands() != entry.getNumArguments()) {
        ret.emitError() << "--stablehlo-to-fabric (S0): identity expects "
                           "return arity to equal argument arity (got "
                        << ret.getNumOperands() << " vs "
                        << entry.getNumArguments() << ")";
        return signalPassFailure();
      }
      for (unsigned i = 0; i < ret.getNumOperands(); ++i) {
        auto ba = mlir::dyn_cast<mlir::BlockArgument>(ret.getOperand(i));
        if (!ba || ba.getOwner() != &body || ba.getArgNumber() != i) {
          ret.emitError() << "--stablehlo-to-fabric (S0): return operand "
                          << i << " must be block arg #" << i
                          << " (identity only)";
          return signalPassFailure();
        }
      }
    } else {
      bodyOps[0]->emitError()
          << "--stablehlo-to-fabric: only single-op programs are "
             "supported (identity or one binary elementwise); got "
          << bodyOps.size() << " ops";
      return signalPassFailure();
    }

    // Validate every arg's type and collect dims. f32 only.
    std::vector<std::vector<int64_t>> argDims(entry.getNumArguments());
    for (unsigned i = 0; i < entry.getNumArguments(); ++i) {
      if (!extractRankedF32(entry.getArgument(i).getType(), argDims[i])) {
        entry.emitError()
            << "--stablehlo-to-fabric: arg " << i
            << " must be a static-shape f32 tensor (got "
            << entry.getArgument(i).getType() << ")";
        return signalPassFailure();
      }
    }
    std::vector<int64_t> resultDims;
    if (kernelOp) {
      if (isGemm) {
        // dot_general: lhs [M, K], rhs [K, N], result [M, N].
        if (argDims[0].size() != 2 || argDims[1].size() != 2) {
          kernelOp->emitError()
              << "--stablehlo-to-fabric (S1b): dot_general operands "
                 "must both be 2-D (got ranks "
              << argDims[0].size() << " and " << argDims[1].size() << ")";
          return signalPassFailure();
        }
        if (argDims[0][1] != argDims[1][0]) {
          kernelOp->emitError()
              << "--stablehlo-to-fabric (S1b): dot_general K dim "
                 "mismatch — lhs[1]=" << argDims[0][1]
              << " vs rhs[0]=" << argDims[1][0];
          return signalPassFailure();
        }
        resultDims = {argDims[0][0], argDims[1][1]};
      } else {
        // Binary elementwise: shape-equal operands, result shape == operand.
        if (argDims[0] != argDims[1]) {
          kernelOp->emitError()
              << "--stablehlo-to-fabric (S1a): binary elementwise "
                 "operands must share shape (no broadcasting); got "
                 "arg shapes differing";
          return signalPassFailure();
        }
        resultDims = argDims[0];
      }
    }

    // Build the fabric.program at module-body level. The IsolatedFromAbove
    // ProgramOp doesn't nest in the func; we erase the func.func afterward.
    mlir::OpBuilder b(ctx);
    b.setInsertionPointToStart(module.getBody());

    auto program = b.create<cerebrashlo::fabric::ProgramOp>(
        loc, b.getDenseI64ArrayAttr({fabW, fabH}));
    b.setInsertionPointToStart(&program.getBody().emplaceBlock());

    auto rect = b.create<cerebrashlo::fabric::RectOp>(
        loc, /*results=*/mlir::TypeRange{},
        /*shape=*/b.getDenseI64ArrayAttr({1, 1}),
        /*origin=*/mlir::DenseI64ArrayAttr{});
    b.setInsertionPointToStart(&rect.getBody().emplaceBlock());

    // Emit one fabric.dist per function argument (named in0, in1, ...).
    llvm::SmallVector<mlir::Value> distValues;
    for (unsigned i = 0; i < entry.getNumArguments(); ++i) {
      const auto &dims = argDims[i];
      auto dt = cerebrashlo::fabric::DTensorType::get(
          ctx, b.getF32Type(), dims, /*layout=*/{});
      std::string inName = "in" + std::to_string(i);
      auto dist = b.create<cerebrashlo::fabric::DistOp>(loc, dt, inName);
      distValues.push_back(dist.getResult());
    }

    if (kernelOp) {
      // S1a / S1b: one fabric.kernel that consumes both dists and
      // produces the single result, collected to host as out0. The
      // result dtype matches lhs (we've already validated f32 only);
      // the shape is computed above (equal to operand for elementwise,
      // [M, N] for dot_general).
      auto resType = cerebrashlo::fabric::DTensorType::get(
          ctx, b.getF32Type(), resultDims, /*layout=*/{});
      auto callee = mlir::SymbolRefAttr::get(ctx, kernelName);
      auto kernel = b.create<cerebrashlo::fabric::KernelOp>(
          loc, /*results=*/mlir::TypeRange{resType},
          callee, /*inputs=*/distValues);
      b.create<cerebrashlo::fabric::CollectOp>(loc, "out0",
                                               kernel.getResult(0));
    } else {
      // S0: each input flows straight to its matching collect.
      for (unsigned i = 0; i < entry.getNumArguments(); ++i) {
        std::string outName = "out" + std::to_string(i);
        b.create<cerebrashlo::fabric::CollectOp>(loc, outName, distValues[i]);
      }
    }
    b.create<cerebrashlo::fabric::YieldOp>(loc);

    // Remove the original func and any sibling funcs.
    llvm::SmallVector<mlir::Operation *> toErase;
    for (auto &op : *module.getBody())
      if (mlir::isa<mlir::func::FuncOp>(&op)) toErase.push_back(&op);
    for (auto *op : toErase) op->erase();
  }
};

} // namespace
} // namespace stablehloimport
} // namespace cerebrasstablehlo
