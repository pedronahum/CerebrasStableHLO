// RUN: cerebrasstablehlo-opt --stablehlo-to-fabric %s | FileCheck %s
//
// S2: SwiGLU feed-forward
//   Y = (silu(X @ W_gate) * (X @ W_up)) @ W_down,  silu(z) = z * sigmoid(z)
// arrives as 3 dot_generals + the 7-op silu expansion, plus the
// silu/up multiply and the final dot_general. After JAX's helper
// `func.func @silu` is inlined (the cerebrasstablehlo-translate
// pipeline runs --inline first), the matcher recognizes the chain
// and rewrites it to a single `fabric.kernel @swiglu(X, W_gate,
// W_up, W_down)`. CerebrasHLO's @swiglu kernel folds the three
// dots + the silu into one PE body.

// CHECK-LABEL: fabric.program dims [11, 6]
// CHECK-NEXT:  fabric.rect shape [1, 1]
// CHECK-NEXT:    %[[X:.*]] = fabric.dist "in0" : <f32, [4, 8]>
// CHECK-NEXT:    %[[WG:.*]] = fabric.dist "in1" : <f32, [8, 6]>
// CHECK-NEXT:    %[[WU:.*]] = fabric.dist "in2" : <f32, [8, 6]>
// CHECK-NEXT:    %[[WD:.*]] = fabric.dist "in3" : <f32, [6, 8]>
// CHECK-NEXT:    %[[Y:.*]] = fabric.kernel @swiglu(%[[X]], %[[WG]], %[[WU]], %[[WD]])
// CHECK-NEXT:    fabric.collect "out0", %[[Y]] : <f32, [4, 8]>
module {
  func.func @main(%arg0: tensor<4x8xf32>, %arg1: tensor<8x6xf32>,
                  %arg2: tensor<8x6xf32>, %arg3: tensor<6x8xf32>)
      -> tensor<4x8xf32> {
    %0 = "stablehlo.dot_general"(%arg0, %arg1)
        <{dot_dimension_numbers = {lhs_contracting_dimensions = [1],
                                    rhs_contracting_dimensions = [0]}}>
        : (tensor<4x8xf32>, tensor<8x6xf32>) -> tensor<4x6xf32>
    %1 = "stablehlo.negate"(%0) : (tensor<4x6xf32>) -> tensor<4x6xf32>
    %2 = "stablehlo.exponential"(%1) : (tensor<4x6xf32>) -> tensor<4x6xf32>
    %3 = "stablehlo.constant"()
        <{value = dense<1.000000e+00> : tensor<f32>}> : () -> tensor<f32>
    %4 = "stablehlo.broadcast_in_dim"(%3)
        <{broadcast_dimensions = array<i64>}>
        : (tensor<f32>) -> tensor<4x6xf32>
    %5 = "stablehlo.add"(%4, %2)
        : (tensor<4x6xf32>, tensor<4x6xf32>) -> tensor<4x6xf32>
    %6 = "stablehlo.constant"()
        <{value = dense<1.000000e+00> : tensor<f32>}> : () -> tensor<f32>
    %7 = "stablehlo.broadcast_in_dim"(%6)
        <{broadcast_dimensions = array<i64>}>
        : (tensor<f32>) -> tensor<4x6xf32>
    %8 = "stablehlo.divide"(%7, %5)
        : (tensor<4x6xf32>, tensor<4x6xf32>) -> tensor<4x6xf32>
    %9 = "stablehlo.multiply"(%0, %8)
        : (tensor<4x6xf32>, tensor<4x6xf32>) -> tensor<4x6xf32>
    %10 = "stablehlo.dot_general"(%arg0, %arg2)
        <{dot_dimension_numbers = {lhs_contracting_dimensions = [1],
                                    rhs_contracting_dimensions = [0]}}>
        : (tensor<4x8xf32>, tensor<8x6xf32>) -> tensor<4x6xf32>
    %11 = "stablehlo.multiply"(%9, %10)
        : (tensor<4x6xf32>, tensor<4x6xf32>) -> tensor<4x6xf32>
    %12 = "stablehlo.dot_general"(%11, %arg3)
        <{dot_dimension_numbers = {lhs_contracting_dimensions = [1],
                                    rhs_contracting_dimensions = [0]}}>
        : (tensor<4x6xf32>, tensor<6x8xf32>) -> tensor<4x8xf32>
    return %12 : tensor<4x8xf32>
  }
}
