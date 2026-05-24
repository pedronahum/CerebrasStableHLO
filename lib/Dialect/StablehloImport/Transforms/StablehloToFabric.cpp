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

    // S0 identity is a degenerate case — no real ops in the body.
    bool isIdentity = bodyOps.empty();
    if (isIdentity) {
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

    // For each StableHLO op in the body, decide what fabric.kernel it
    // becomes and (re-)derive its result shape. Multi-op programs become
    // a chain of fabric.rect — one rect per kernel — and the composer
    // routes data between them.
    struct OpPlan {
      mlir::Operation *op;
      std::string kernelName;
      std::vector<int64_t> resultDims;
    };
    llvm::SmallVector<OpPlan> plan;
    auto shapeOfOperand = [&](mlir::Value v) -> std::vector<int64_t> {
      if (auto ba = mlir::dyn_cast<mlir::BlockArgument>(v))
        return argDims[ba.getArgNumber()];
      // A prior op's result — look up via plan (we build in order).
      for (const OpPlan &p : plan)
        if (v.getDefiningOp() == p.op) return p.resultDims;
      return {};
    };
    for (mlir::Operation *opPtr : bodyOps) {
      mlir::Operation &op = *opPtr;
      llvm::StringRef opName = op.getName().getStringRef();
      if (op.getNumResults() != 1) {
        op.emitError() << "--stablehlo-to-fabric: " << opName
                       << " must produce exactly 1 result";
        return signalPassFailure();
      }
      // Validate every operand is something we can reference: either a
      // block arg or a prior op's result. Forward refs and non-tensor
      // operands aren't supported.
      for (unsigned i = 0; i < op.getNumOperands(); ++i) {
        mlir::Value v = op.getOperand(i);
        if (mlir::isa<mlir::BlockArgument>(v)) continue;
        bool seen = false;
        for (const OpPlan &p : plan)
          if (v.getDefiningOp() == p.op) { seen = true; break; }
        if (!seen) {
          op.emitError() << "--stablehlo-to-fabric: " << opName
                         << " operand " << i
                         << " is not a function arg or a prior op result";
          return signalPassFailure();
        }
      }
      // Validate operand element types are f32. Operand shape comes
      // from either argDims or a prior plan entry.
      auto resTy =
          mlir::dyn_cast<mlir::RankedTensorType>(op.getResult(0).getType());
      if (!resTy || !resTy.hasStaticShape() || !resTy.getElementType().isF32()) {
        op.emitError() << "--stablehlo-to-fabric: " << opName
                       << " result must be a static-shape f32 tensor";
        return signalPassFailure();
      }

      OpPlan p;
      p.op = &op;
      p.resultDims.assign(resTy.getShape().begin(), resTy.getShape().end());

      if (auto kn = recognizeBinaryEwise(opName)) {
        if (op.getNumOperands() != 2) {
          op.emitError() << "--stablehlo-to-fabric: " << opName
                         << " expects 2 operands";
          return signalPassFailure();
        }
        auto la = shapeOfOperand(op.getOperand(0));
        auto rb = shapeOfOperand(op.getOperand(1));
        if (la != rb || la != p.resultDims) {
          op.emitError() << "--stablehlo-to-fabric (S1a): " << opName
                         << " operands must share shape with the result "
                            "(no broadcasting)";
          return signalPassFailure();
        }
        p.kernelName = *kn;
      } else if (opName == "stablehlo.dot_general") {
        if (op.getNumOperands() != 2) {
          op.emitError() << "--stablehlo-to-fabric: stablehlo.dot_general "
                            "expects 2 operands";
          return signalPassFailure();
        }
        auto la = shapeOfOperand(op.getOperand(0));
        auto rb = shapeOfOperand(op.getOperand(1));
        if (la.size() != 2 || rb.size() != 2) {
          op.emitError() << "--stablehlo-to-fabric (S1b): dot_general "
                            "operands must both be 2-D";
          return signalPassFailure();
        }
        if (la[1] != rb[0] ||
            p.resultDims != std::vector<int64_t>{la[0], rb[1]}) {
          op.emitError() << "--stablehlo-to-fabric (S1b): dot_general "
                            "shape inconsistency (lhs [M, K], rhs [K, N], "
                            "result must be [M, N])";
          return signalPassFailure();
        }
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
                            "dot_general not supported";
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
        p.kernelName = "gemm";
      } else {
        op.emitError() << "--stablehlo-to-fabric: op '" << opName
                       << "' not supported yet (S1 accepts "
                          "stablehlo.{add, multiply, subtract, divide, "
                          "maximum, minimum, dot_general})";
        return signalPassFailure();
      }
      plan.push_back(std::move(p));
    }

    // The function must return exactly the last op's single result —
    // multi-output chains are S2+ work.
    if (!isIdentity) {
      if (ret.getNumOperands() != 1 ||
          ret.getOperand(0) != plan.back().op->getResult(0)) {
        ret.emitError() << "--stablehlo-to-fabric (S1): the function "
                           "must return exactly the last op's result";
        return signalPassFailure();
      }
    }

    // Build the fabric.program at module-body level.
    mlir::OpBuilder b(ctx);
    b.setInsertionPointToStart(module.getBody());

    auto program = b.create<cerebrashlo::fabric::ProgramOp>(
        loc, b.getDenseI64ArrayAttr({fabW, fabH}));
    b.setInsertionPointToStart(&program.getBody().emplaceBlock());

    if (isIdentity) {
      // S0: single rect with one dist + one collect per arg, no kernel.
      auto rect = b.create<cerebrashlo::fabric::RectOp>(
          loc, /*results=*/mlir::TypeRange{},
          /*shape=*/b.getDenseI64ArrayAttr({1, 1}),
          /*origin=*/mlir::DenseI64ArrayAttr{});
      b.setInsertionPointToStart(&rect.getBody().emplaceBlock());
      for (unsigned i = 0; i < entry.getNumArguments(); ++i) {
        auto dt = cerebrashlo::fabric::DTensorType::get(
            ctx, b.getF32Type(), argDims[i], /*layout=*/{});
        std::string inName = "in" + std::to_string(i);
        auto dist = b.create<cerebrashlo::fabric::DistOp>(loc, dt, inName);
        std::string outName = "out" + std::to_string(i);
        b.create<cerebrashlo::fabric::CollectOp>(loc, outName,
                                                 dist.getResult());
      }
      b.create<cerebrashlo::fabric::YieldOp>(loc);
    } else {
      // S1: one rect per op. The composer (RouteInsertion pass) handles
      // cross-rect dataflow; each rect just yields its kernel result
      // (or, for the final rect, collects it to host and yields nothing).
      // Block args used inside multiple rects get one fabric.dist per
      // rect that consumes them (the composer streams the same host
      // buffer into each PE; matches XernToFabric's convention).
      llvm::DenseMap<mlir::Operation *, mlir::Value> opToRectResult;
      b.setInsertionPointToStart(&program.getBody().front());
      for (size_t i = 0; i < plan.size(); ++i) {
        const OpPlan &p = plan[i];
        bool isLast = (i + 1 == plan.size());
        auto resDt = cerebrashlo::fabric::DTensorType::get(
            ctx, b.getF32Type(), p.resultDims, /*layout=*/{});
        // Intermediate rects produce a single dtensor result; the final
        // rect produces nothing (it collects to host inside its body).
        mlir::TypeRange rectResults = isLast
                                          ? mlir::TypeRange{}
                                          : mlir::TypeRange{resDt};
        auto rect = b.create<cerebrashlo::fabric::RectOp>(
            loc, rectResults, b.getDenseI64ArrayAttr({1, 1}),
            mlir::DenseI64ArrayAttr{});
        // Save insertion point so we can return here for the next rect.
        mlir::OpBuilder::InsertionGuard guard(b);
        b.setInsertionPointToStart(&rect.getBody().emplaceBlock());

        // For each operand, either emit a fabric.dist (if it's a block
        // arg) or reference the producing rect's result (already in the
        // outer scope, so it's directly usable inside this rect's body).
        llvm::SmallVector<mlir::Value> operands;
        for (unsigned k = 0; k < p.op->getNumOperands(); ++k) {
          mlir::Value v = p.op->getOperand(k);
          if (auto ba = mlir::dyn_cast<mlir::BlockArgument>(v)) {
            unsigned argIdx = ba.getArgNumber();
            auto dt = cerebrashlo::fabric::DTensorType::get(
                ctx, b.getF32Type(), argDims[argIdx], /*layout=*/{});
            std::string inName = "in" + std::to_string(argIdx);
            auto dist =
                b.create<cerebrashlo::fabric::DistOp>(loc, dt, inName);
            operands.push_back(dist.getResult());
          } else {
            operands.push_back(opToRectResult.lookup(v.getDefiningOp()));
          }
        }
        auto callee = mlir::SymbolRefAttr::get(ctx, p.kernelName);
        auto kernel = b.create<cerebrashlo::fabric::KernelOp>(
            loc, /*results=*/mlir::TypeRange{resDt}, callee, operands);
        if (isLast) {
          b.create<cerebrashlo::fabric::CollectOp>(loc, "out0",
                                                   kernel.getResult(0));
          b.create<cerebrashlo::fabric::YieldOp>(loc);
        } else {
          b.create<cerebrashlo::fabric::YieldOp>(
              loc, mlir::ValueRange{kernel.getResult(0)});
        }
        // Record this op's outer rect.result so downstream ops can
        // reference it.
        if (!isLast)
          opToRectResult[p.op] = rect.getResult(0);
      }
    }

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
