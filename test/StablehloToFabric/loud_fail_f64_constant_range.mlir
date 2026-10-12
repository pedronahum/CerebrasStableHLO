// RUN: not cerebrasstablehlo-opt --stablehlo-to-fabric %s 2>&1 | FileCheck %s
//
// f64 is computed in f32 on the wafer, but an f64 constant that f32 cannot
// hold (it would become infinite, or zero) is a typed error, never a
// silently changed value.

// CHECK: error: --stablehlo-to-fabric: constant {{.*}}E+300 is outside the f32 range the device computes f64 in
module {
  func.func @main(%a: tensor<2xf64>) -> tensor<2xf64> {
    %c = "stablehlo.constant"() <{value = dense<1.0e300> : tensor<2xf64>}> : () -> tensor<2xf64>
    %0 = "stablehlo.multiply"(%a, %c) : (tensor<2xf64>, tensor<2xf64>) -> tensor<2xf64>
    return %0 : tensor<2xf64>
  }
}
