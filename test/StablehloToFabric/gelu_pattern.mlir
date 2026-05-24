// RUN: cerebrasstablehlo-opt --stablehlo-to-fabric %s | FileCheck %s
//
// S2: JAX's `jax.nn.gelu(x, approximate=True)` lowers to a 17-op
// stablehlo chain (multiply x*x*x, scale by 0.044715, add x, scale by
// sqrt(2/pi), tanh, add 1, scale by 0.5, multiply x). The pattern
// matcher recognizes the chain and rewrites it to a single
// `fabric.kernel @gelu(x)` — CerebrasHLO's hand-rolled tanh-approx
// kernel.

// CHECK-LABEL: fabric.program dims [11, 6]
// CHECK-NEXT:  fabric.rect shape [1, 1]
// CHECK-NEXT:    %[[X:.*]] = fabric.dist "in0" : <f32, [4, 8]>
// CHECK-NEXT:    %[[Y:.*]] = fabric.kernel @gelu(%[[X]])
// CHECK-NEXT:    fabric.collect "out0", %[[Y]] : <f32, [4, 8]>
module {
  func.func @main(%arg0: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %0 = "stablehlo.multiply"(%arg0, %arg0)
        : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
    %1 = "stablehlo.multiply"(%0, %arg0)
        : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
    %2 = "stablehlo.constant"()
        <{value = dense<4.471500e-02> : tensor<f32>}> : () -> tensor<f32>
    %3 = "stablehlo.broadcast_in_dim"(%2)
        <{broadcast_dimensions = array<i64>}>
        : (tensor<f32>) -> tensor<4x8xf32>
    %4 = "stablehlo.multiply"(%3, %1)
        : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
    %5 = "stablehlo.add"(%arg0, %4)
        : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
    %6 = "stablehlo.constant"()
        <{value = dense<0.797884583> : tensor<f32>}> : () -> tensor<f32>
    %7 = "stablehlo.broadcast_in_dim"(%6)
        <{broadcast_dimensions = array<i64>}>
        : (tensor<f32>) -> tensor<4x8xf32>
    %8 = "stablehlo.multiply"(%7, %5)
        : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
    %9 = "stablehlo.tanh"(%8) : (tensor<4x8xf32>) -> tensor<4x8xf32>
    %10 = "stablehlo.constant"()
        <{value = dense<1.000000e+00> : tensor<f32>}> : () -> tensor<f32>
    %11 = "stablehlo.broadcast_in_dim"(%10)
        <{broadcast_dimensions = array<i64>}>
        : (tensor<f32>) -> tensor<4x8xf32>
    %12 = "stablehlo.add"(%11, %9)
        : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
    %13 = "stablehlo.constant"()
        <{value = dense<5.000000e-01> : tensor<f32>}> : () -> tensor<f32>
    %14 = "stablehlo.broadcast_in_dim"(%13)
        <{broadcast_dimensions = array<i64>}>
        : (tensor<f32>) -> tensor<4x8xf32>
    %15 = "stablehlo.multiply"(%14, %12)
        : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
    %16 = "stablehlo.multiply"(%arg0, %15)
        : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
    return %16 : tensor<4x8xf32>
  }
}
