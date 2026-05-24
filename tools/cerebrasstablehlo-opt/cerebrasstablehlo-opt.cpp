//===- cerebrasstablehlo-opt.cpp - CerebrasStableHLO optimizer driver ----===//
//
// Mirrors CerebrasHLO/tools/cerebras-hlo-opt. Registers the Fabric dialect
// (from CerebrasHLO) and our StablehloImport dialect, so .mlir files
// containing stablehlo + fabric can be parsed, verified, transformed, and
// round-tripped. Also registers our own --stablehlo-to-fabric pass plus
// the existing Fabric pass pipeline (assign-layouts → placement → … →
// allocate-colors) so a single tool can drive a module all the way from
// parsed StableHLO to a placed-and-colored fabric.program.
//
//===----------------------------------------------------------------------===//
#include "mlir/Dialect/Func/Extensions/InlinerExtension.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "mlir/Transforms/Passes.h"

#include "cerebrashlo/Dialect/Fabric/IR/FabricDialect.h"
#include "cerebrashlo/Dialect/Fabric/Transforms/Passes.h"
#include "cerebrasstablehlo/Dialect/StablehloImport/IR/StablehloImport.h"
#include "cerebrasstablehlo/Dialect/StablehloImport/Transforms/Passes.h"

int main(int argc, char **argv) {
  mlir::DialectRegistry registry;
  registry.insert<cerebrashlo::fabric::FabricDialect>();
  registry.insert<cerebrasstablehlo::stablehloimport::StablehloImportDialect>();
  registry.insert<mlir::func::FuncDialect>();
  // Match the translate pipeline so `--inline` works in opt too.
  mlir::func::registerInlinerExtension(registry);

  cerebrashlo::fabric::registerFabricPasses();
  cerebrasstablehlo::stablehloimport::registerStablehloImportPasses();
  // --inline is part of the standard MLIR transforms pass family.
  mlir::registerTransformsPasses();

  return mlir::asMainReturnCode(mlir::MlirOptMain(
      argc, argv, "CerebrasStableHLO optimizer driver\n", registry));
}
