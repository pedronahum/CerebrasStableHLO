// RUN: cerebrasstablehlo-opt --stablehlo-to-fabric --split-input-file %s | FileCheck %s
//
// S4: standalone simple unaries (tanh / exp / neg / sqrt / rsqrt) and
// scalar binops (x op c, c op x for {add, mul, sub, div, max, min}).
// All lower to a single `fabric.kernel @activation(x)` with op_kind +
// optional scalar_val.

// CHECK-LABEL: @exp_fn
// CHECK: fabric.kernel @activation
// CHECK-SAME: op_kind = "exp"
module @exp_fn {
  func.func @main(%a: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %0 = "stablehlo.exponential"(%a) : (tensor<4x8xf32>) -> tensor<4x8xf32>
    return %0 : tensor<4x8xf32>
  }
}

// -----

// CHECK-LABEL: @neg_fn
// CHECK: fabric.kernel @activation
// CHECK-SAME: op_kind = "neg"
module @neg_fn {
  func.func @main(%a: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %0 = "stablehlo.negate"(%a) : (tensor<4x8xf32>) -> tensor<4x8xf32>
    return %0 : tensor<4x8xf32>
  }
}

// -----

// CHECK-LABEL: @sqrt_fn
// CHECK: fabric.kernel @activation
// CHECK-SAME: op_kind = "sqrt"
module @sqrt_fn {
  func.func @main(%a: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %0 = "stablehlo.sqrt"(%a) : (tensor<4x8xf32>) -> tensor<4x8xf32>
    return %0 : tensor<4x8xf32>
  }
}

// -----

// CHECK-LABEL: @scalar_mul_fn
// CHECK: fabric.kernel @activation
// CHECK-SAME: op_kind = "scalar_mul"
// CHECK-SAME: scalar_val = 2.000000e+00
module @scalar_mul_fn {
  func.func @main(%a: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %0 = "stablehlo.constant"()
        <{value = dense<2.000000e+00> : tensor<f32>}> : () -> tensor<f32>
    %1 = "stablehlo.broadcast_in_dim"(%0)
        <{broadcast_dimensions = array<i64>}>
        : (tensor<f32>) -> tensor<4x8xf32>
    %2 = "stablehlo.multiply"(%a, %1)
        : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
    return %2 : tensor<4x8xf32>
  }
}

// -----

// CHECK-LABEL: @scalar_sub_lhs_fn
// `c - x` puts the constant on the left — distinct op_kind from `x - c`.
// CHECK: fabric.kernel @activation
// CHECK-SAME: op_kind = "scalar_sub_lhs"
// CHECK-SAME: scalar_val = 5.000000e-01
module @scalar_sub_lhs_fn {
  func.func @main(%a: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %0 = "stablehlo.constant"()
        <{value = dense<5.000000e-01> : tensor<f32>}> : () -> tensor<f32>
    %1 = "stablehlo.broadcast_in_dim"(%0)
        <{broadcast_dimensions = array<i64>}>
        : (tensor<f32>) -> tensor<4x8xf32>
    %2 = "stablehlo.subtract"(%1, %a)
        : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
    return %2 : tensor<4x8xf32>
  }
}
