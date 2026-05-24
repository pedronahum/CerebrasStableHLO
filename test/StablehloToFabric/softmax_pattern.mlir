// RUN: cerebrasstablehlo-opt --stablehlo-to-fabric %s | FileCheck %s
//
// S2: JAX's stable softmax(x) decomposition lowers to a single
// `fabric.kernel @softmax(x)`. The chain is:
//   reduce(max) -> broadcast -> subtract -> exp -> reduce(sum) ->
//   broadcast -> divide
// plus the JAX-side `max(broadcast(-inf), reduce_max)` identity
// guard for empty rows.

// CHECK-LABEL: fabric.program dims [11, 6]
// CHECK-NEXT:  fabric.rect shape [1, 1]
// CHECK-NEXT:    %[[X:.*]] = fabric.dist "in0" : <f32, [4, 8]>
// CHECK-NEXT:    %[[Y:.*]] = fabric.kernel @softmax(%[[X]])
// CHECK-NEXT:    fabric.collect "out0", %[[Y]] : <f32, [4, 8]>
module {
  func.func @main(%arg0: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %0 = "stablehlo.constant"()
        <{value = dense<0xFF800000> : tensor<f32>}> : () -> tensor<f32>
    %1 = "stablehlo.reduce"(%arg0, %0) <{dimensions = array<i64: 1>}> ({
    ^bb0(%arg3: tensor<f32>, %arg4: tensor<f32>):
      %15 = "stablehlo.maximum"(%arg3, %arg4)
          : (tensor<f32>, tensor<f32>) -> tensor<f32>
      "stablehlo.return"(%15) : (tensor<f32>) -> ()
    }) : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %2 = "stablehlo.constant"()
        <{value = dense<0xFF800000> : tensor<f32>}> : () -> tensor<f32>
    %3 = "stablehlo.broadcast_in_dim"(%2)
        <{broadcast_dimensions = array<i64>}>
        : (tensor<f32>) -> tensor<4xf32>
    %4 = "stablehlo.maximum"(%3, %1)
        : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    %5 = "stablehlo.broadcast_in_dim"(%4)
        <{broadcast_dimensions = array<i64: 0>}>
        : (tensor<4xf32>) -> tensor<4x1xf32>
    %6 = "stablehlo.broadcast_in_dim"(%5)
        <{broadcast_dimensions = array<i64: 0, 1>}>
        : (tensor<4x1xf32>) -> tensor<4x8xf32>
    %7 = "stablehlo.subtract"(%arg0, %6)
        : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
    %8 = "stablehlo.exponential"(%7)
        : (tensor<4x8xf32>) -> tensor<4x8xf32>
    %9 = "stablehlo.constant"()
        <{value = dense<0.000000e+00> : tensor<f32>}> : () -> tensor<f32>
    %10 = "stablehlo.reduce"(%8, %9) <{dimensions = array<i64: 1>}> ({
    ^bb0(%arg1: tensor<f32>, %arg2: tensor<f32>):
      %14 = "stablehlo.add"(%arg1, %arg2)
          : (tensor<f32>, tensor<f32>) -> tensor<f32>
      "stablehlo.return"(%14) : (tensor<f32>) -> ()
    }) : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %11 = "stablehlo.broadcast_in_dim"(%10)
        <{broadcast_dimensions = array<i64: 0>}>
        : (tensor<4xf32>) -> tensor<4x1xf32>
    %12 = "stablehlo.broadcast_in_dim"(%11)
        <{broadcast_dimensions = array<i64: 0, 1>}>
        : (tensor<4x1xf32>) -> tensor<4x8xf32>
    %13 = "stablehlo.divide"(%8, %12)
        : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
    return %13 : tensor<4x8xf32>
  }
}
