// RUN: cerebrasstablehlo-opt --stablehlo-to-fabric %s | FileCheck %s
//
// S2: JAX LayerNorm
//   y = (x - mean(x)) / sqrt(var(x) + eps) * gamma + beta
// arrives as ~24 stablehlo ops (two reduces, two divides by D, a
// subtract for mean, a multiply-square for var, a sqrt, the normalize
// divide, the gamma multiply, and the beta add — plus the broadcasts
// to glue them). The pattern matcher collapses the whole chain to one
// `fabric.kernel @layernorm(x, gamma, beta)` — CerebrasHLO already has
// the hand-tuned single-PE kernel and the dispatcher in CslEmitter.

// CHECK-LABEL: fabric.program dims [11, 6]
// CHECK-NEXT:  fabric.rect shape [1, 1]
// CHECK-NEXT:    %[[X:.*]] = fabric.dist "in0" : <f32, [4, 8]>
// CHECK-NEXT:    %[[G:.*]] = fabric.dist "in1" : <f32, [8]>
// CHECK-NEXT:    %[[B:.*]] = fabric.dist "in2" : <f32, [8]>
// CHECK-NEXT:    %[[Y:.*]] = fabric.kernel @layernorm(%[[X]], %[[G]], %[[B]])
// CHECK-NEXT:    fabric.collect "out0", %[[Y]] : <f32, [4, 8]>
module {
  func.func @main(%arg0: tensor<4x8xf32>, %arg1: tensor<8xf32>,
                  %arg2: tensor<8xf32>) -> tensor<4x8xf32> {
    %0 = "stablehlo.constant"() <{value = dense<0.000000e+00> : tensor<f32>}>
        : () -> tensor<f32>
    %1 = "stablehlo.reduce"(%arg0, %0) <{dimensions = array<i64: 1>}> ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %r = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
      "stablehlo.return"(%r) : (tensor<f32>) -> ()
    }) : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %2 = "stablehlo.broadcast_in_dim"(%1)
        <{broadcast_dimensions = array<i64: 0>}>
        : (tensor<4xf32>) -> tensor<4x1xf32>
    %3 = "stablehlo.constant"() <{value = dense<8.000000e+00> : tensor<f32>}>
        : () -> tensor<f32>
    %4 = "stablehlo.broadcast_in_dim"(%3)
        <{broadcast_dimensions = array<i64>}>
        : (tensor<f32>) -> tensor<4x1xf32>
    %5 = "stablehlo.divide"(%2, %4) : (tensor<4x1xf32>, tensor<4x1xf32>)
        -> tensor<4x1xf32>
    %6 = "stablehlo.broadcast_in_dim"(%5)
        <{broadcast_dimensions = array<i64: 0, 1>}>
        : (tensor<4x1xf32>) -> tensor<4x8xf32>
    %7 = "stablehlo.subtract"(%arg0, %6)
        : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
    %8 = "stablehlo.multiply"(%7, %7)
        : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
    %9 = "stablehlo.constant"() <{value = dense<0.000000e+00> : tensor<f32>}>
        : () -> tensor<f32>
    %10 = "stablehlo.reduce"(%8, %9) <{dimensions = array<i64: 1>}> ({
    ^bb0(%a2: tensor<f32>, %b2: tensor<f32>):
      %r2 = "stablehlo.add"(%a2, %b2)
          : (tensor<f32>, tensor<f32>) -> tensor<f32>
      "stablehlo.return"(%r2) : (tensor<f32>) -> ()
    }) : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %11 = "stablehlo.broadcast_in_dim"(%10)
        <{broadcast_dimensions = array<i64: 0>}>
        : (tensor<4xf32>) -> tensor<4x1xf32>
    %12 = "stablehlo.constant"() <{value = dense<8.000000e+00> : tensor<f32>}>
        : () -> tensor<f32>
    %13 = "stablehlo.broadcast_in_dim"(%12)
        <{broadcast_dimensions = array<i64>}>
        : (tensor<f32>) -> tensor<4x1xf32>
    %14 = "stablehlo.divide"(%11, %13)
        : (tensor<4x1xf32>, tensor<4x1xf32>) -> tensor<4x1xf32>
    %15 = "stablehlo.broadcast_in_dim"(%5)
        <{broadcast_dimensions = array<i64: 0, 1>}>
        : (tensor<4x1xf32>) -> tensor<4x8xf32>
    %16 = "stablehlo.subtract"(%arg0, %15)
        : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
    %17 = "stablehlo.constant"()
        <{value = dense<9.99999974E-6> : tensor<f32>}> : () -> tensor<f32>
    %18 = "stablehlo.broadcast_in_dim"(%17)
        <{broadcast_dimensions = array<i64>}>
        : (tensor<f32>) -> tensor<4x1xf32>
    %19 = "stablehlo.add"(%14, %18)
        : (tensor<4x1xf32>, tensor<4x1xf32>) -> tensor<4x1xf32>
    %20 = "stablehlo.sqrt"(%19) : (tensor<4x1xf32>) -> tensor<4x1xf32>
    %21 = "stablehlo.broadcast_in_dim"(%20)
        <{broadcast_dimensions = array<i64: 0, 1>}>
        : (tensor<4x1xf32>) -> tensor<4x8xf32>
    %22 = "stablehlo.divide"(%16, %21)
        : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
    %23 = "stablehlo.broadcast_in_dim"(%arg1)
        <{broadcast_dimensions = array<i64: 1>}>
        : (tensor<8xf32>) -> tensor<1x8xf32>
    %24 = "stablehlo.broadcast_in_dim"(%23)
        <{broadcast_dimensions = array<i64: 0, 1>}>
        : (tensor<1x8xf32>) -> tensor<4x8xf32>
    %25 = "stablehlo.multiply"(%22, %24)
        : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
    %26 = "stablehlo.broadcast_in_dim"(%arg2)
        <{broadcast_dimensions = array<i64: 1>}>
        : (tensor<8xf32>) -> tensor<1x8xf32>
    %27 = "stablehlo.broadcast_in_dim"(%26)
        <{broadcast_dimensions = array<i64: 0, 1>}>
        : (tensor<1x8xf32>) -> tensor<4x8xf32>
    %28 = "stablehlo.add"(%25, %27)
        : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
    return %28 : tensor<4x8xf32>
  }
}
