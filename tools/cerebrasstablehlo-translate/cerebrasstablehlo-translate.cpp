//===- cerebrasstablehlo-translate.cpp - StableHLO -> CSL --------*- C++ -*-===//
//
// One-shot translator from a parsed StableHLO MLIR file to the CSL output
// directory CerebrasHLO's cslc driver expects (layout.csl, pe.csl,
// manifest.json, sourcemap.json). Mirrors `cerebras-hlo-translate.cpp`,
// but prepends our `--stablehlo-to-fabric` import pass so the input is
// stablehlo IR rather than fabric IR.
//
// Pipeline (DESIGN.md §3 + CerebrasHLO §12 / §17.5):
//   parse stablehlo MLIR
//     -> --stablehlo-to-fabric            (our pass; identity-only in S0)
//     -> --fabric-assign-layouts          (CerebrasHLO)
//     -> --fabric-redist-legalize
//     -> --fabric-route-insertion
//     -> --fabric-placement
//     -> --fabric-schedule
//     -> --fabric-allocate-colors
//     -> cerebrashlo::emit::emitCsl
//     -> write the four core files (+ any extra emitter files)
//
// `--fabric-dims` is forwarded into our pass; cslc later reads it back
// from manifest.json so the host driver and the device program agree on
// the wafer geometry.
//
//===----------------------------------------------------------------------===//

#include "cerebrashlo/Dialect/Fabric/IR/FabricDialect.h"
#include "cerebrashlo/Dialect/Fabric/IR/FabricOps.h"
#include "cerebrashlo/Dialect/Fabric/Transforms/Passes.h"
#include "cerebrashlo/Emit/CslEmitter.h"
#include "cerebrasstablehlo/Dialect/StablehloImport/IR/StablehloImport.h"
#include "cerebrasstablehlo/Dialect/StablehloImport/Transforms/Passes.h"

#include "mlir/Dialect/Func/Extensions/InlinerExtension.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;
using namespace mlir;

static cl::opt<std::string>
    inputFile(cl::Positional, cl::desc("<input StableHLO .mlir>"),
              cl::Required);
static cl::opt<std::string>
    outDir("o", cl::desc("output directory (CSL files + manifest land here)"),
           cl::value_desc("dir"), cl::Required);
static cl::opt<std::string>
    fabricDims("fabric-dims",
               cl::desc("wafer dims as W,H — passed to --stablehlo-to-fabric "
                        "and ends up on the emitted fabric.program"),
               cl::value_desc("W,H"), cl::init("11,6"));

static LogicalResult writeFile(const Twine &path, StringRef contents) {
  std::error_code ec;
  raw_fd_ostream os(path.str(), ec);
  if (ec) {
    errs() << "error: cannot write " << path << ": " << ec.message() << "\n";
    return failure();
  }
  os << contents;
  return success();
}

int main(int argc, char **argv) {
  cl::ParseCommandLineOptions(
      argc, argv,
      "CerebrasStableHLO StableHLO -> Fabric -> CSL translator\n");

  DialectRegistry registry;
  // The MLIR inliner discovers callable ops via a dialect interface
  // attached to the func dialect — register the extension before the
  // context loads the dialect so `func.call` is inlinable.
  func::registerInlinerExtension(registry);

  MLIRContext context(registry);
  context.allowUnregisteredDialects(true);
  context.getOrLoadDialect<cerebrashlo::fabric::FabricDialect>();
  context.getOrLoadDialect<
      cerebrasstablehlo::stablehloimport::StablehloImportDialect>();
  context.getOrLoadDialect<func::FuncDialect>();

  OwningOpRef<ModuleOp> module =
      parseSourceFile<ModuleOp>(inputFile, &context);
  if (!module) {
    errs() << "error: failed to parse " << inputFile << "\n";
    return 1;
  }

  PassManager pm(&context);
  // 0. Inline `func.call`s into `@main`. JAX serializes things like
  //    `jax.nn.silu` and `jax.nn.gelu` as private helper `func.func`s
  //    and calls them from `@main`. The pattern matchers all look
  //    inside a single function body, so we run the standard MLIR
  //    inliner first.
  pm.addPass(mlir::createInlinerPass());
  // 1. StableHLO import — emits a fabric.program in place of the func.func.
  //    Pass --fabric-dims through so the device side sees the same wafer
  //    geometry the manifest will report to the runtime.
  {
    cerebrasstablehlo::stablehloimport::StablehloToFabricOptions opts;
    opts.fabricDimsStr = fabricDims.getValue();
    pm.addPass(
        cerebrasstablehlo::stablehloimport::createStablehloToFabric(opts));
  }
  // 2. Fabric pipeline — identical to cerebras-hlo-translate's. Each pass is
  //    nested under ProgramOp because that's how CerebrasHLO declared them.
  pm.addNestedPass<cerebrashlo::fabric::ProgramOp>(
      cerebrashlo::fabric::createFabricAssignLayouts());
  pm.addNestedPass<cerebrashlo::fabric::ProgramOp>(
      cerebrashlo::fabric::createFabricRedistLegalize());
  pm.addNestedPass<cerebrashlo::fabric::ProgramOp>(
      cerebrashlo::fabric::createFabricRouteInsertion());
  pm.addNestedPass<cerebrashlo::fabric::ProgramOp>(
      cerebrashlo::fabric::createFabricPlacement());
  pm.addNestedPass<cerebrashlo::fabric::ProgramOp>(
      cerebrashlo::fabric::createFabricSchedule());
  pm.addNestedPass<cerebrashlo::fabric::ProgramOp>(
      cerebrashlo::fabric::createFabricAllocateColors());
  if (failed(pm.run(*module))) {
    errs() << "error: stablehlo->fabric or fabric pipeline failed\n";
    return 1;
  }

  cerebrashlo::fabric::ProgramOp program;
  module->walk([&](cerebrashlo::fabric::ProgramOp p) { program = p; });
  if (!program) {
    errs() << "error: no fabric.program after lowering\n";
    return 1;
  }

  FailureOr<cerebrashlo::emit::EmitResult> result =
      cerebrashlo::emit::emitCsl(program);
  if (failed(result))
    return 1;

  if (std::error_code ec = sys::fs::create_directories(outDir.getValue())) {
    errs() << "error: cannot create " << outDir << ": " << ec.message() << "\n";
    return 1;
  }

  SmallString<128> layoutPath(outDir), pePath(outDir), manifestPath(outDir),
      sourcemapPath(outDir);
  sys::path::append(layoutPath, "layout.csl");
  sys::path::append(pePath, "pe.csl");
  sys::path::append(manifestPath, "manifest.json");
  sys::path::append(sourcemapPath, "sourcemap.json");

  if (failed(writeFile(layoutPath, result->layoutCsl)) ||
      failed(writeFile(pePath, result->peCsl)) ||
      failed(writeFile(manifestPath, result->manifestJson)) ||
      failed(writeFile(sourcemapPath, result->sourcemapJson)))
    return 1;

  outs() << "wrote " << layoutPath << "\n"
         << "wrote " << pePath << "\n"
         << "wrote " << manifestPath << "\n"
         << "wrote " << sourcemapPath << "\n";

  for (const auto &[relPath, contents] : result->extraFiles) {
    SmallString<128> p(outDir);
    sys::path::append(p, relPath);
    SmallString<128> parent(p);
    sys::path::remove_filename(parent);
    if (std::error_code ec = sys::fs::create_directories(parent)) {
      errs() << "error: cannot create " << parent << ": " << ec.message()
             << "\n";
      return 1;
    }
    if (failed(writeFile(p, contents)))
      return 1;
    outs() << "wrote " << p << "\n";
  }
  return 0;
}
