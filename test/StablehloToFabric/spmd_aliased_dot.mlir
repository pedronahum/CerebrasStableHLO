// RUN: not env CEREBRASSTABLEHLO_SPMD_RANKS=2 cerebrasstablehlo-opt --stablehlo-to-fabric="lowering=generic" %s 2>&1 | FileCheck %s
//
// Aliased dot_general rejection (commit 582259b): when the same SSA value
// is used as both lhs and rhs of a dot_general on an SPMD group, the
// lowering must reject it loudly. bindOperand deduplicates by value and
// vals[] stores one placement per value, so two different SPMD placements
// for the same value are impossible — silently computing with both
// operands reading the same block would give wrong results.
//
// CEREBRASSTABLEHLO_SPMD_RANKS=2 forces SPMD mode so spmdDot is reached
// even though the tensor is small.

// CHECK: error: --stablehlo-to-fabric: result 0 on an SPMD group of 2 ranks: stablehlo.dot_general: aliased operands (the same value as both lhs and rhs) are not supported on SPMD groups
module {
  func.func @main(%a: tensor<4x4xf32>) -> tensor<4x4xf32> {
    %0 = "stablehlo.dot_general"(%a, %a) {
      dot_dimension_numbers = {
        lhs_batching_dimensions = array<i64>,
        rhs_batching_dimensions = array<i64>,
        lhs_contracting_dimensions = array<i64: 1>,
        rhs_contracting_dimensions = array<i64: 0>
      },
      precision_config = []
    } : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
    return %0 : tensor<4x4xf32>
  }
}
