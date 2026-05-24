// RUN: cerebrasstablehlo-opt --stablehlo-to-fabric %s | FileCheck %s
//
// S2: a `func @main(x, gamma) = x / sqrt(mean(x*x) + eps) * gamma`
// arrives from JAX as a 15-op stablehlo decomposition. The pattern
// matcher recognizes the chain and replaces it with a single
// `fabric.kernel @rmsnorm(x, gamma)` — CerebrasHLO's hand-tuned
// kernel — so we get one rect instead of 15.

// CHECK-LABEL: fabric.program dims [11, 6]
// CHECK-NEXT:  fabric.rect shape [1, 1]
// CHECK-NEXT:    %[[X:.*]] = fabric.dist "in0" : <f32, [4, 8]>
// CHECK-NEXT:    %[[G:.*]] = fabric.dist "in1" : <f32, [8]>
// CHECK-NEXT:    %[[Y:.*]] = fabric.kernel @rmsnorm(%[[X]], %[[G]])
// CHECK-NEXT:    fabric.collect "out0", %[[Y]] : <f32, [4, 8]>
module {
  func.func @main(%arg0: tensor<4x8xf32>, %arg1: tensor<8xf32>)
      -> tensor<4x8xf32> {
    %0 = "stablehlo.multiply"(%arg0, %arg0)
        : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
    %1 = "stablehlo.constant"()
        <{value = dense<0.000000e+00> : tensor<f32>}> : () -> tensor<f32>
    %2 = "stablehlo.reduce"(%0, %1) <{dimensions = array<i64: 1>}> ({
    ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>):
      %16 = "stablehlo.add"(%arg2, %arg3)
          : (tensor<f32>, tensor<f32>) -> tensor<f32>
      "stablehlo.return"(%16) : (tensor<f32>) -> ()
    }) : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %3 = "stablehlo.broadcast_in_dim"(%2)
        <{broadcast_dimensions = array<i64: 0>}>
        : (tensor<4xf32>) -> tensor<4x1xf32>
    %4 = "stablehlo.constant"()
        <{value = dense<8.000000e+00> : tensor<f32>}> : () -> tensor<f32>
    %5 = "stablehlo.broadcast_in_dim"(%4)
        <{broadcast_dimensions = array<i64>}>
        : (tensor<f32>) -> tensor<4x1xf32>
    %6 = "stablehlo.divide"(%3, %5)
        : (tensor<4x1xf32>, tensor<4x1xf32>) -> tensor<4x1xf32>
    %7 = "stablehlo.constant"()
        <{value = dense<9.99999974E-6> : tensor<f32>}> : () -> tensor<f32>
    %8 = "stablehlo.broadcast_in_dim"(%7)
        <{broadcast_dimensions = array<i64>}>
        : (tensor<f32>) -> tensor<4x1xf32>
    %9 = "stablehlo.add"(%6, %8)
        : (tensor<4x1xf32>, tensor<4x1xf32>) -> tensor<4x1xf32>
    %10 = "stablehlo.sqrt"(%9)
        : (tensor<4x1xf32>) -> tensor<4x1xf32>
    %11 = "stablehlo.broadcast_in_dim"(%10)
        <{broadcast_dimensions = array<i64: 0, 1>}>
        : (tensor<4x1xf32>) -> tensor<4x8xf32>
    %12 = "stablehlo.divide"(%arg0, %11)
        : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
    %13 = "stablehlo.broadcast_in_dim"(%arg1)
        <{broadcast_dimensions = array<i64: 1>}>
        : (tensor<8xf32>) -> tensor<1x8xf32>
    %14 = "stablehlo.broadcast_in_dim"(%13)
        <{broadcast_dimensions = array<i64: 0, 1>}>
        : (tensor<1x8xf32>) -> tensor<4x8xf32>
    %15 = "stablehlo.multiply"(%12, %14)
        : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
    return %15 : tensor<4x8xf32>
  }
}
