//===- StablehloImportDialect.cpp - StableHLO import dialect --------------===//
#include "cerebrasstablehlo/Dialect/StablehloImport/IR/StablehloImport.h"

#include "cerebrasstablehlo/Dialect/StablehloImport/IR/StablehloImportDialect.cpp.inc"

using namespace cerebrasstablehlo::stablehloimport;

void StablehloImportDialect::initialize() {
  // StableHLO ops are parsed generically; we mirror only the dialect handle
  // so a textual stablehlo.* op resolves to a name. The --stablehlo-to-fabric
  // pass walks ops by name (DESIGN.md §3).
  allowUnknownOperations();
}
