// RUN: not cerebrasstablehlo-opt --stablehlo-to-fabric %s 2>&1 | FileCheck %s
//
// The import only handles ops on its allow-list. A `stablehlo.constant`
// (host-resident weight materialisation in JAX) isn't in S1's set, so
// it's rejected with a loud-fail naming the offending op + the accepted
// set (DESIGN.md C3). The `not` prefix asserts the tool exits non-zero.

// CHECK: error: --stablehlo-to-fabric: op 'stablehlo.constant' not supported yet
// CHECK-SAME: S1 accepts stablehlo.{add, multiply, subtract, divide,
// CHECK-SAME: maximum, minimum, dot_general}
module {
  func.func @main(%a: tensor<3xf32>) -> tensor<3xf32> {
    %k = "stablehlo.constant"()
        <{value = dense<1.0> : tensor<3xf32>}> : () -> tensor<3xf32>
    %0 = "stablehlo.add"(%a, %k)
        : (tensor<3xf32>, tensor<3xf32>) -> tensor<3xf32>
    return %0 : tensor<3xf32>
  }
}
