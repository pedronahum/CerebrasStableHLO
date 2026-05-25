// RUN: cerebrasstablehlo-opt --stablehlo-to-fabric %s | FileCheck %s
//
// Captured-constant hoisting (S4 Tier 2): a leftover stablehlo.constant
// in a body that's not absorbed by any pattern matcher gets hoisted to
// a synthetic block-arg `in<numJaxArgs + j>`. The fabric.program gains a
// `captured_constants` attribute listing each hoisted value; the
// translate binary writes their bytes to <outdir>/constants/ for the
// runtime to pick up.

// CHECK: fabric.program
// CHECK-SAME: captured_constants = [{idx = 1
// CHECK-SAME: num_jax_inputs = 1
// CHECK: fabric.dist "in0"
// CHECK: fabric.dist "in1"
// CHECK: fabric.kernel @add
module {
  func.func @main(%a: tensor<3xf32>) -> tensor<3xf32> {
    %k = "stablehlo.constant"()
        <{value = dense<1.0> : tensor<3xf32>}> : () -> tensor<3xf32>
    %0 = "stablehlo.add"(%a, %k)
        : (tensor<3xf32>, tensor<3xf32>) -> tensor<3xf32>
    return %0 : tensor<3xf32>
  }
}
