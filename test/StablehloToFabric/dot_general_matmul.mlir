// RUN: cerebrasstablehlo-opt --stablehlo-to-fabric %s | FileCheck %s
//
// S1b: a `stablehlo.dot_general` with the standard matmul
// dot_dimension_numbers (lhs_contracting=[1], rhs_contracting=[0], no
// batching) lowers to `fabric.kernel @gemm` — the P1 kernel CerebrasHLO
// already runs end-to-end on the simulator. The result shape is
// computed from the operand shapes ([M, N] = [M, K] x [K, N]).

// CHECK-LABEL: fabric.program dims [11, 6]
// CHECK-NEXT:  fabric.rect shape [1, 1]
// CHECK-NEXT:    %[[A:.*]] = fabric.dist "in0" : <f32, [4, 3]>
// CHECK-NEXT:    %[[B:.*]] = fabric.dist "in1" : <f32, [3, 2]>
// CHECK-NEXT:    %[[C:.*]] = fabric.kernel @gemm(%[[A]], %[[B]])
// CHECK-SAME:      -> !fabric.dtensor<f32, [4, 2]>
// CHECK-NEXT:    fabric.collect "out0", %[[C]] : <f32, [4, 2]>
module {
  func.func @main(%a: tensor<4x3xf32>, %b: tensor<3x2xf32>) -> tensor<4x2xf32> {
    %0 = "stablehlo.dot_general"(%a, %b)
        <{dot_dimension_numbers = {lhs_contracting_dimensions = [1],
                                    rhs_contracting_dimensions = [0]}}>
        : (tensor<4x3xf32>, tensor<3x2xf32>) -> tensor<4x2xf32>
    return %0 : tensor<4x2xf32>
  }
}
