// RUN: not cerebrasstablehlo-opt --stablehlo-to-fabric %s 2>&1 | FileCheck %s
//
// Regression: convolution window_strides must be >= 1. A zero or negative
// stride would cause division by zero or negative indexing in the lowered
// CSL. The validation was added in 582259b but had no lit test.

// CHECK: error: --stablehlo-to-fabric: stablehlo.convolution: bad window attributes
module {
  func.func @main(%lhs: tensor<1x4x4x1xf32>, %rhs: tensor<2x2x1x1xf32>) -> tensor<1x2x2x1xf32> {
    %0 = "stablehlo.convolution"(%lhs, %rhs) {
      window_strides = array<i64: 0, 1>,
      padding = dense<0> : tensor<2x2xi64>,
      lhs_dilation = array<i64: 1, 1>,
      rhs_dilation = array<i64: 1, 1>,
      window_reversal = array<i1: false, false>,
      dimension_numbers = {
        input_batch_dimension = 0 : i64,
        input_feature_dimension = 3 : i64,
        input_spatial_dimensions = array<i64: 1, 2>,
        kernel_input_feature_dimension = 2 : i64,
        kernel_output_feature_dimension = 3 : i64,
        kernel_spatial_dimensions = array<i64: 0, 1>,
        output_batch_dimension = 0 : i64,
        output_feature_dimension = 3 : i64,
        output_spatial_dimensions = array<i64: 1, 2>
      },
      feature_group_count = 1 : i64,
      batch_group_count = 1 : i64
    } : (tensor<1x4x4x1xf32>, tensor<2x2x1x1xf32>) -> tensor<1x2x2x1xf32>
    return %0 : tensor<1x2x2x1xf32>
  }
}
