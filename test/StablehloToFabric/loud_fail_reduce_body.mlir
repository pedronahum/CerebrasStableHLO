// RUN: not cerebrasstablehlo-opt --stablehlo-to-fabric="lowering=patterns" %s 2>&1 | FileCheck %s
//
// The @reduce kernel implements exactly one combiner (add/maximum/minimum)
// over the row; a body with more than one non-return op must not be
// silently mapped to the last combiner seen.

// CHECK: error: --stablehlo-to-fabric: reduce body must be a single binary op followed by return
module {
  func.func @main(%x: tensor<4x8xf32>) -> tensor<4xf32> {
    %zero = "stablehlo.constant"()
        <{value = dense<0.000000e+00> : tensor<f32>}> : () -> tensor<f32>
    %r = "stablehlo.reduce"(%x, %zero) <{dimensions = array<i64: 1>}> ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %s = "stablehlo.add"(%a, %b)
          : (tensor<f32>, tensor<f32>) -> tensor<f32>
      %m = "stablehlo.multiply"(%s, %b)
          : (tensor<f32>, tensor<f32>) -> tensor<f32>
      "stablehlo.return"(%m) : (tensor<f32>) -> ()
    }) : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    return %r : tensor<4xf32>
  }
}
