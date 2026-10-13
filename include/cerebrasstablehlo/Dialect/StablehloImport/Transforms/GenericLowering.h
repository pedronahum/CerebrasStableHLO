//===- GenericLowering.h - StableHLO -> per-PE CSL regions ------*- C++ -*-===//
//
// The generic lowering of `--stablehlo-to-fabric` (DESIGN.md §3.4): instead
// of mapping each StableHLO op onto a hand-written CerebrasHLO kernel, it
// compiles the whole computation of each function result into straight-line
// CSL that runs on one PE — a `fabric.kernel @fused` carrying the code as
// string attributes. It covers the long tail of small programs (scalars,
// integer and boolean tensors, compare/select, iota, any-axis reduce, the
// elementwise math library, shape ops, general dot_general) that the pattern
// matchers do not.
//
//===----------------------------------------------------------------------===//
#ifndef CEREBRASSTABLEHLO_DIALECT_STABLEHLOIMPORT_TRANSFORMS_GENERICLOWERING_H
#define CEREBRASSTABLEHLO_DIALECT_STABLEHLOIMPORT_TRANSFORMS_GENERICLOWERING_H

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LogicalResult.h"

#include <string>

namespace cerebrasstablehlo {
namespace stablehloimport {

/// Lower `entry` (the module's entry function) to a `fabric.program` built
/// from `@fused` rectangles — one per function result — inserted at the start
/// of `module`. On failure, `err` holds a typed, user-facing message and the
/// module is left untouched. On success the caller erases the function.
mlir::LogicalResult lowerGeneric(mlir::ModuleOp module,
                                 mlir::func::FuncOp entry, int64_t fabW,
                                 int64_t fabH, std::string &err);

/// Replace every `stablehlo.composite` with the chlo op it names when the
/// generic lowering implements that op, else with the body of its
/// decomposition function; inline every `func.call` likewise; erase the
/// private functions nothing refers to any more. Run it before MLIR's
/// inliner, which drops private functions whose only references are a
/// composite's attribute and does not inline bodies holding chlo ops.
/// `--stablehlo-to-fabric` runs it first too.
mlir::LogicalResult inlineComposites(mlir::ModuleOp module);

} // namespace stablehloimport
} // namespace cerebrasstablehlo

#endif // CEREBRASSTABLEHLO_DIALECT_STABLEHLOIMPORT_TRANSFORMS_GENERICLOWERING_H
