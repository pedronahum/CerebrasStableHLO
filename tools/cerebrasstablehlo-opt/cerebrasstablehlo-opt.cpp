//===- cerebrasstablehlo-opt.cpp - CerebrasStableHLO optimizer driver ----===//
//
// Mirrors CerebrasHLO/tools/cerebras-hlo-opt. Registers the Fabric dialect
// (from CerebrasHLO) and our StablehloImport dialect, so .mlir files
// containing stablehlo + fabric can be parsed, verified, transformed, and
// round-tripped. The --stablehlo-to-fabric pass is registered here once
// implemented (DESIGN.md §3, S2+).
//
//===----------------------------------------------------------------------===//
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

#include "cerebrashlo/Dialect/Fabric/IR/FabricDialect.h"
#include "cerebrashlo/Dialect/Fabric/Transforms/Passes.h"
#include "cerebrasstablehlo/Dialect/StablehloImport/IR/StablehloImport.h"

int main(int argc, char **argv) {
  mlir::DialectRegistry registry;
  registry.insert<cerebrashlo::fabric::FabricDialect>();
  registry.insert<cerebrasstablehlo::stablehloimport::StablehloImportDialect>();

  cerebrashlo::fabric::registerFabricPasses();
  // TODO(S2): register --stablehlo-to-fabric here.

  return mlir::asMainReturnCode(mlir::MlirOptMain(
      argc, argv, "CerebrasStableHLO optimizer driver\n", registry));
}
