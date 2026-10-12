// RUN: not cerebrasstablehlo-opt --stablehlo-to-fabric %s 2>&1 | FileCheck %s
//
// The generic lowering keeps f32 / i32 / i1 only; an f64 argument is a typed
// error naming the element type, never a silent narrowing.

// CHECK: error: --stablehlo-to-fabric: argument element type f64 is not supported
module {
  func.func @main(%a: tensor<2xf64>) -> tensor<2xf64> {
    %0 = "stablehlo.negate"(%a) : (tensor<2xf64>) -> tensor<2xf64>
    return %0 : tensor<2xf64>
  }
}
