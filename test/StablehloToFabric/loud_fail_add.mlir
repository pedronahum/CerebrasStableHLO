// RUN: not cerebrasstablehlo-opt --stablehlo-to-fabric %s 2>&1 | FileCheck %s
//
// S1a accepts a binary elementwise op only when its operands are direct
// block arguments (no intermediates yet). A `stablehlo.add(%a, %b)` of
// a function arg with a constant — anything that introduces a second
// real op — is rejected with a loud-fail (DESIGN.md C3). The `not`
// prefix asserts the tool exits non-zero.

// CHECK: error: --stablehlo-to-fabric: only single-op programs are supported
module {
  func.func @main(%a: tensor<3xf32>) -> tensor<3xf32> {
    %k = "stablehlo.constant"()
        <{value = dense<1.0> : tensor<3xf32>}> : () -> tensor<3xf32>
    %0 = "stablehlo.add"(%a, %k)
        : (tensor<3xf32>, tensor<3xf32>) -> tensor<3xf32>
    return %0 : tensor<3xf32>
  }
}
