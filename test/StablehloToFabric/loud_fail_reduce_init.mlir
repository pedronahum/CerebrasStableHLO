// RUN: not cerebrasstablehlo-opt --stablehlo-to-fabric="lowering=patterns" %s 2>&1 | FileCheck %s
// RUN: cerebrasstablehlo-opt --stablehlo-to-fabric %s | FileCheck %s --check-prefix=AUTO
//
// The @reduce kernel hardcodes the accumulation start (the row's first
// element) and never receives the init operand, so a non-identity init must
// not reach it: patterns mode rejects it with a typed error, and auto mode
// falls back to the generic lowering, which honors the init value.

// CHECK: error: --stablehlo-to-fabric: reduce init must be the sum identity
//
// AUTO-NOT: kernel @reduce
// AUTO: fabric.kernel @fused
module {
  func.func @main(%x: tensor<4x8xf32>) -> tensor<4xf32> {
    %five = "stablehlo.constant"()
        <{value = dense<5.000000e+00> : tensor<f32>}> : () -> tensor<f32>
    %r = "stablehlo.reduce"(%x, %five) <{dimensions = array<i64: 1>}> ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %s = "stablehlo.add"(%a, %b)
          : (tensor<f32>, tensor<f32>) -> tensor<f32>
      "stablehlo.return"(%s) : (tensor<f32>) -> ()
    }) : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    return %r : tensor<4xf32>
  }
}
