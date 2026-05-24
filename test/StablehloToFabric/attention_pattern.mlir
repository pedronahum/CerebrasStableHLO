// RUN: cerebrasstablehlo-opt --stablehlo-to-fabric %s | FileCheck %s
//
// S2: JAX scaled-dot-product attention `softmax(Q @ K^T / sqrt(D)) @ V`
// arrives as ~21 stablehlo ops (a transpose + two dot_generals + a divide
// scale + the 12-op stable-softmax chain). The pattern matcher collapses
// the whole thing to a single `fabric.kernel @attention(Q, K, V)`.
// CerebrasHLO's @attention kernel applies the default 1/sqrt(D) scale,
// so we don't emit a scale attribute — we only fire when the JAX
// constant under sqrt matches Q's last dim.

// CHECK-LABEL: fabric.program dims [11, 6]
// CHECK-NEXT:  fabric.rect shape [1, 1]
// CHECK-NEXT:    %[[Q:.*]] = fabric.dist "in0" : <f32, [4, 8]>
// CHECK-NEXT:    %[[K:.*]] = fabric.dist "in1" : <f32, [6, 8]>
// CHECK-NEXT:    %[[V:.*]] = fabric.dist "in2" : <f32, [6, 8]>
// CHECK-NEXT:    %[[O:.*]] = fabric.kernel @attention(%[[Q]], %[[K]], %[[V]])
// CHECK-NEXT:    fabric.collect "out0", %[[O]] : <f32, [4, 8]>
module {
  func.func @main(%arg0: tensor<4x8xf32>, %arg1: tensor<6x8xf32>,
                  %arg2: tensor<6x8xf32>) -> tensor<4x8xf32> {
    %0 = "stablehlo.transpose"(%arg1) <{permutation = array<i64: 1, 0>}>
        : (tensor<6x8xf32>) -> tensor<8x6xf32>
    %1 = "stablehlo.dot_general"(%arg0, %0)
        <{dot_dimension_numbers = {lhs_contracting_dimensions = [1],
                                    rhs_contracting_dimensions = [0]}}>
        : (tensor<4x8xf32>, tensor<8x6xf32>) -> tensor<4x6xf32>
    %2 = "stablehlo.constant"()
        <{value = dense<8.000000e+00> : tensor<f32>}> : () -> tensor<f32>
    %3 = "stablehlo.sqrt"(%2) : (tensor<f32>) -> tensor<f32>
    %4 = "stablehlo.broadcast_in_dim"(%3)
        <{broadcast_dimensions = array<i64>}>
        : (tensor<f32>) -> tensor<4x6xf32>
    %5 = "stablehlo.divide"(%1, %4)
        : (tensor<4x6xf32>, tensor<4x6xf32>) -> tensor<4x6xf32>
    %6 = "stablehlo.constant"()
        <{value = dense<0xFF800000> : tensor<f32>}> : () -> tensor<f32>
    %7 = "stablehlo.reduce"(%5, %6) <{dimensions = array<i64: 1>}> ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %r = "stablehlo.maximum"(%a, %b)
          : (tensor<f32>, tensor<f32>) -> tensor<f32>
      "stablehlo.return"(%r) : (tensor<f32>) -> ()
    }) : (tensor<4x6xf32>, tensor<f32>) -> tensor<4xf32>
    %8 = "stablehlo.constant"()
        <{value = dense<0xFF800000> : tensor<f32>}> : () -> tensor<f32>
    %9 = "stablehlo.broadcast_in_dim"(%8)
        <{broadcast_dimensions = array<i64>}>
        : (tensor<f32>) -> tensor<4xf32>
    %10 = "stablehlo.maximum"(%9, %7)
        : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    %11 = "stablehlo.broadcast_in_dim"(%10)
        <{broadcast_dimensions = array<i64: 0>}>
        : (tensor<4xf32>) -> tensor<4x1xf32>
    %12 = "stablehlo.broadcast_in_dim"(%11)
        <{broadcast_dimensions = array<i64: 0, 1>}>
        : (tensor<4x1xf32>) -> tensor<4x6xf32>
    %13 = "stablehlo.subtract"(%5, %12)
        : (tensor<4x6xf32>, tensor<4x6xf32>) -> tensor<4x6xf32>
    %14 = "stablehlo.exponential"(%13)
        : (tensor<4x6xf32>) -> tensor<4x6xf32>
    %15 = "stablehlo.constant"()
        <{value = dense<0.000000e+00> : tensor<f32>}> : () -> tensor<f32>
    %16 = "stablehlo.reduce"(%14, %15) <{dimensions = array<i64: 1>}> ({
    ^bb0(%a2: tensor<f32>, %b2: tensor<f32>):
      %r2 = "stablehlo.add"(%a2, %b2)
          : (tensor<f32>, tensor<f32>) -> tensor<f32>
      "stablehlo.return"(%r2) : (tensor<f32>) -> ()
    }) : (tensor<4x6xf32>, tensor<f32>) -> tensor<4xf32>
    %17 = "stablehlo.broadcast_in_dim"(%16)
        <{broadcast_dimensions = array<i64: 0>}>
        : (tensor<4xf32>) -> tensor<4x1xf32>
    %18 = "stablehlo.broadcast_in_dim"(%17)
        <{broadcast_dimensions = array<i64: 0, 1>}>
        : (tensor<4x1xf32>) -> tensor<4x6xf32>
    %19 = "stablehlo.divide"(%14, %18)
        : (tensor<4x6xf32>, tensor<4x6xf32>) -> tensor<4x6xf32>
    %20 = "stablehlo.dot_general"(%19, %arg2)
        <{dot_dimension_numbers = {lhs_contracting_dimensions = [1],
                                    rhs_contracting_dimensions = [0]}}>
        : (tensor<4x6xf32>, tensor<6x8xf32>) -> tensor<4x8xf32>
    return %20 : tensor<4x8xf32>
  }
}
