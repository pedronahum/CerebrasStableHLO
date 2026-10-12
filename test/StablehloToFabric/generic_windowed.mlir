// RUN: cerebrasstablehlo-opt --allow-unregistered-dialect --stablehlo-to-fabric %s | FileCheck %s
//
// Generic lowering (DESIGN.md §3.4) of the windowed ops and the CHLO special
// functions:
//  - convolution: one dot product per result element over the kernel's
//    input features and window; a tap in the padding is skipped, a reversed
//    window dimension reads the kernel backwards;
//  - reduce_window: the body folds the window into the init value, taps in
//    the padding are skipped (XLA's behaviour);
//  - chlo.lgamma: a prelude helper (Lanczos, as XLA expands it).

// CHECK-LABEL: fabric.program
// CHECK-SAME:   csl_prelude = "{{.*}}fn sh_lgammaf(x: f32) f32 {
// CHECK:      fabric.kernel @fused
// CHECK-SAME:   csl_body = "{{.*}}// stablehlo.convolution\0A{{.*}}const [[P:xs[0-9]+]]: i16 = xi{{[0-9]+}}*2 + xi{{[0-9]+}} - 1;{{.*}}if ([[P]] >= 0 and {{.*}}) { [[A:xr[0-9]+]] = [[A]] + xa0[{{.*}}] * xa1[{{.*}}(2 - xi{{[0-9]+}})*2{{.*}}]; }
// CHECK:      fabric.kernel @fused
// CHECK-SAME:   csl_body = "{{.*}}// stablehlo.reduce_window\0A{{.*}}var [[R:xr[0-9]+]]: f32 = xs0;{{.*}}if (xs{{[0-9]+}} >= 0 and xs{{[0-9]+}} >= 0) {\0A{{.*}}sh_maxf([[R]], xs{{[0-9]+}});
// CHECK:      fabric.kernel @fused
// CHECK-SAME:   csl_body = "{{.*}}// chlo.lgamma\0A{{.*}}= sh_lgammaf(xa0[xe]);
module {
  func.func @main(%x: tensor<1x2x5x4xf32>, %w: tensor<3x2x3x2xf32>, %p: tensor<1x2x6x6xf32>, %g: tensor<4xf32>) -> (tensor<1x3x2x4xf32>, tensor<1x2x3x3xf32>, tensor<4xf32>) {
    %0 = "stablehlo.convolution"(%x, %w) <{batch_group_count = 1 : i64, input_batch_dimension = 0 : i64, input_feature_dimension = 1 : i64, input_spatial_dimensions = array<i64: 2, 3>, kernel_input_feature_dimension = 1 : i64, kernel_output_feature_dimension = 0 : i64, kernel_spatial_dimensions = array<i64: 2, 3>, output_batch_dimension = 0 : i64, output_feature_dimension = 1 : i64, output_spatial_dimensions = array<i64: 2, 3>, feature_group_count = 1 : i64, lhs_dilation = array<i64: 1, 1>, padding = dense<[[1, 0], [1, 1]]> : tensor<2x2xi64>, rhs_dilation = array<i64: 1, 2>, window_reversal = array<i1: true, false>, window_strides = array<i64: 2, 1>}> : (tensor<1x2x5x4xf32>, tensor<3x2x3x2xf32>) -> tensor<1x3x2x4xf32>
    %c = "stablehlo.constant"() <{value = dense<0xFF800000> : tensor<f32>}> : () -> tensor<f32>
    %1 = "stablehlo.reduce_window"(%p, %c) <{padding = dense<[[0, 0], [0, 0], [1, 0], [1, 0]]> : tensor<4x2xi64>, window_dimensions = array<i64: 1, 1, 3, 3>, window_strides = array<i64: 1, 1, 2, 2>}> ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %m = "stablehlo.maximum"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
      "stablehlo.return"(%m) : (tensor<f32>) -> ()
    }) : (tensor<1x2x6x6xf32>, tensor<f32>) -> tensor<1x2x3x3xf32>
    %2 = "chlo.lgamma"(%g) : (tensor<4xf32>) -> tensor<4xf32>
    return %0, %1, %2 : tensor<1x3x2x4xf32>, tensor<1x2x3x3xf32>, tensor<4xf32>
  }
}
