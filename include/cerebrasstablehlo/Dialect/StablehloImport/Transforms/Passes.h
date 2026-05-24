//===- Passes.h - StablehloImport transforms --------------------*- C++ -*-===//
#ifndef CEREBRASSTABLEHLO_DIALECT_STABLEHLOIMPORT_TRANSFORMS_PASSES_H
#define CEREBRASSTABLEHLO_DIALECT_STABLEHLOIMPORT_TRANSFORMS_PASSES_H

#include "mlir/Pass/Pass.h"

#include "cerebrashlo/Dialect/Fabric/IR/FabricDialect.h"
#include "cerebrashlo/Dialect/Fabric/IR/FabricOps.h"

namespace cerebrasstablehlo {
namespace stablehloimport {

#define GEN_PASS_DECL
#include "cerebrasstablehlo/Dialect/StablehloImport/Transforms/Passes.h.inc"

#define GEN_PASS_REGISTRATION
#include "cerebrasstablehlo/Dialect/StablehloImport/Transforms/Passes.h.inc"

} // namespace stablehloimport
} // namespace cerebrasstablehlo

#endif // CEREBRASSTABLEHLO_DIALECT_STABLEHLOIMPORT_TRANSFORMS_PASSES_H
