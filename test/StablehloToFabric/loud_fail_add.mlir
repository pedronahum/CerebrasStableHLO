// RUN: not cerebrasstablehlo-opt --stablehlo-to-fabric %s 2>&1 | FileCheck %s
//
// DESIGN.md C3: anything richer than identity is a loud-fail in S0. The
// error message names the offending op + cites the phase so the user
// knows whether to wait for S1+ or file a gap. The `not` prefix asserts
// the tool exits non-zero.

// CHECK: error: --stablehlo-to-fabric (S0): only identity functions are supported
// CHECK-SAME: got op 'stablehlo.add'
module {
  func.func @main(%a: tensor<3xf32>, %b: tensor<3xf32>) -> tensor<3xf32> {
    %0 = "stablehlo.add"(%a, %b)
        : (tensor<3xf32>, tensor<3xf32>) -> tensor<3xf32>
    return %0 : tensor<3xf32>
  }
}
