// RUN: cerebrasstablehlo-opt --stablehlo-to-fabric --split-input-file %s | FileCheck %s
//
// S4: standalone unary activations. Each function in this file matches
// exactly one of the activation matchers and lowers to a single
// `fabric.kernel @activation(x)` carrying an `op_kind` attribute.
// CerebrasHLO's `matchUnarySingle` / graph-composer dispatch reads
// `op_kind` to pick the per-PE CSL body.

// CHECK-LABEL: @tanh_fn
// CHECK: fabric.program
// CHECK: fabric.kernel @activation
// CHECK-SAME: op_kind = "tanh"
module @tanh_fn {
  func.func @main(%arg0: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %0 = "stablehlo.tanh"(%arg0) : (tensor<4x8xf32>) -> tensor<4x8xf32>
    return %0 : tensor<4x8xf32>
  }
}

// -----

// CHECK-LABEL: @relu_fn
// CHECK: fabric.kernel @activation
// CHECK-SAME: op_kind = "relu"
module @relu_fn {
  func.func @main(%arg0: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %0 = "stablehlo.constant"()
        <{value = dense<0.000000e+00> : tensor<f32>}> : () -> tensor<f32>
    %1 = "stablehlo.broadcast_in_dim"(%0)
        <{broadcast_dimensions = array<i64>}>
        : (tensor<f32>) -> tensor<4x8xf32>
    %2 = "stablehlo.maximum"(%1, %arg0)
        : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
    return %2 : tensor<4x8xf32>
  }
}

// -----

// CHECK-LABEL: @sigmoid_fn
// CHECK: fabric.kernel @activation
// CHECK-SAME: op_kind = "sigmoid"
module @sigmoid_fn {
  func.func @main(%arg0: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %0 = "stablehlo.negate"(%arg0) : (tensor<4x8xf32>) -> tensor<4x8xf32>
    %1 = "stablehlo.exponential"(%0) : (tensor<4x8xf32>) -> tensor<4x8xf32>
    %2 = "stablehlo.constant"()
        <{value = dense<1.000000e+00> : tensor<f32>}> : () -> tensor<f32>
    %3 = "stablehlo.broadcast_in_dim"(%2)
        <{broadcast_dimensions = array<i64>}>
        : (tensor<f32>) -> tensor<4x8xf32>
    %4 = "stablehlo.add"(%3, %1)
        : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
    %5 = "stablehlo.constant"()
        <{value = dense<1.000000e+00> : tensor<f32>}> : () -> tensor<f32>
    %6 = "stablehlo.broadcast_in_dim"(%5)
        <{broadcast_dimensions = array<i64>}>
        : (tensor<f32>) -> tensor<4x8xf32>
    %7 = "stablehlo.divide"(%6, %4)
        : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
    return %7 : tensor<4x8xf32>
  }
}

// -----

// CHECK-LABEL: @silu_fn
// CHECK: fabric.kernel @activation
// CHECK-SAME: op_kind = "silu"
module @silu_fn {
  func.func @main(%arg0: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %0 = "stablehlo.negate"(%arg0) : (tensor<4x8xf32>) -> tensor<4x8xf32>
    %1 = "stablehlo.exponential"(%0) : (tensor<4x8xf32>) -> tensor<4x8xf32>
    %2 = "stablehlo.constant"()
        <{value = dense<1.000000e+00> : tensor<f32>}> : () -> tensor<f32>
    %3 = "stablehlo.broadcast_in_dim"(%2)
        <{broadcast_dimensions = array<i64>}>
        : (tensor<f32>) -> tensor<4x8xf32>
    %4 = "stablehlo.add"(%3, %1)
        : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
    %5 = "stablehlo.constant"()
        <{value = dense<1.000000e+00> : tensor<f32>}> : () -> tensor<f32>
    %6 = "stablehlo.broadcast_in_dim"(%5)
        <{broadcast_dimensions = array<i64>}>
        : (tensor<f32>) -> tensor<4x8xf32>
    %7 = "stablehlo.divide"(%6, %4)
        : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
    %8 = "stablehlo.multiply"(%arg0, %7)
        : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
    return %8 : tensor<4x8xf32>
  }
}
