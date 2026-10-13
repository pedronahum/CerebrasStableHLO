// RUN: cerebrasstablehlo-opt --stablehlo-to-fabric %s | FileCheck %s
// RUN: env CEREBRASSTABLEHLO_F64=error not cerebrasstablehlo-opt --stablehlo-to-fabric %s 2>&1 | FileCheck %s --check-prefix=OFF
//
// f64 is computed in f32 on the wafer (DESIGN.md §3.4): the device keeps f32
// words and the host side keeps the f64 dtype; f64 constants are narrowed at
// import time. CEREBRASSTABLEHLO_F64=error makes f64 a typed error again
// (loud_fail_f64_constant_range.mlir: a constant f32 cannot hold).

// CHECK-LABEL: fabric.program
// CHECK-SAME:    jax_inputs = [{dtype = "f64", shape = array<i64: 2>}]
// CHECK-SAME:    jax_outputs = [{dtype = "f64", shape = array<i64: 2>}]
// CHECK:       fabric.kernel @fused
// CHECK-SAME:    csl_body = "{{.*}}var [[H:xs[0-9]+]]: f32 = @as(f32, 0.5);{{.*}}(xa0[xe] * [[H]])
// OFF: error: --stablehlo-to-fabric: argument element type f64 is not supported
module {
  func.func @main(%a: tensor<2xf64>) -> tensor<2xf64> {
    %h = "stablehlo.constant"() <{value = dense<0.5> : tensor<f64>}> : () -> tensor<f64>
    %hb = "stablehlo.broadcast_in_dim"(%h) <{broadcast_dimensions = array<i64>}> : (tensor<f64>) -> tensor<2xf64>
    %0 = "stablehlo.negate"(%a) : (tensor<2xf64>) -> tensor<2xf64>
    %1 = "stablehlo.multiply"(%0, %hb) : (tensor<2xf64>, tensor<2xf64>) -> tensor<2xf64>
    return %1 : tensor<2xf64>
  }
}
