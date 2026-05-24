//===- StablehloToFabric.cpp - StableHLO -> Fabric importer -----*- C++ -*-===//
//
// S0 of the front door (DESIGN.md §3 + §6): turn a parsed StableHLO module
// into a `fabric.program` that CerebrasHLO's existing passes can drive
// through placement → routing → color allocation → CSL emit → cslc →
// SdkRuntime.
//
// S0 only recognizes the identity function: `func.func @main(%arg0, ...)`
// whose body is `func.return %arg0, ...` straight from block args. There
// is no kernel invocation in the emitted Fabric — each input dist'd onto
// the rectangle is immediately collected back to host under the matching
// output name. This is enough to prove the full toolchain (parse → Fabric
// program → simulator) end-to-end without standing up any pattern matchers.
//
// Anything richer (`stablehlo.add`, dot_general, …) is a loud-fail with
// the op name + source location baked in (DESIGN.md C3). Those land in
// S1+.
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

    // S0 invariant: the function body has zero ops (just a terminator)
    // and the terminator is `func.return` with each operand being the
    // matching block argument in order. Anything else is the load-bearing
    // S1+ work and isn't supported yet.
    int realOps = 0;
    mlir::Operation *term = nullptr;
    for (mlir::Operation &op : body.getOperations()) {
      if (mlir::isa<mlir::func::ReturnOp>(&op)) { term = &op; continue; }
      ++realOps;
      if (realOps == 1) {
        op.emitError() << "--stablehlo-to-fabric (S0): only identity "
                          "functions are supported; got op '"
                       << op.getName().getStringRef()
                       << "' (S1+ adds elementwise + dot_general + the "
                          "pattern matchers — DESIGN.md §3)";
      }
    }
    if (realOps > 0) return signalPassFailure();
    if (!term) {
      entry.emitError() << "--stablehlo-to-fabric: entry function missing "
                           "func.return terminator";
      return signalPassFailure();
    }
    auto ret = mlir::cast<mlir::func::ReturnOp>(term);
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

    // Validate every arg's type and collect dims. S0 = f32 only.
    std::vector<std::vector<int64_t>> argDims(entry.getNumArguments());
    for (unsigned i = 0; i < entry.getNumArguments(); ++i) {
      if (!extractRankedF32(entry.getArgument(i).getType(), argDims[i])) {
        entry.emitError()
            << "--stablehlo-to-fabric (S0): arg " << i
            << " must be a static-shape f32 tensor (got "
            << entry.getArgument(i).getType() << ")";
        return signalPassFailure();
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

    for (unsigned i = 0; i < entry.getNumArguments(); ++i) {
      const auto &dims = argDims[i];
      auto dt = cerebrashlo::fabric::DTensorType::get(
          ctx, b.getF32Type(), dims, /*layout=*/{});
      std::string inName = "in" + std::to_string(i);
      auto dist = b.create<cerebrashlo::fabric::DistOp>(loc, dt, inName);
      std::string outName = "out" + std::to_string(i);
      b.create<cerebrashlo::fabric::CollectOp>(loc, outName, dist.getResult());
    }
    b.create<cerebrashlo::fabric::YieldOp>(loc);

    // Remove the original func and any sibling funcs (S0 doesn't lower
    // helpers; in practice JAX inlines into @main before serialization).
    llvm::SmallVector<mlir::Operation *> toErase;
    for (auto &op : *module.getBody())
      if (mlir::isa<mlir::func::FuncOp>(&op)) toErase.push_back(&op);
    for (auto *op : toErase) op->erase();
  }
};

} // namespace
} // namespace stablehloimport
} // namespace cerebrasstablehlo
