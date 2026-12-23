// RUN: not cerebrasstablehlo-opt --stablehlo-to-fabric="lowering=patterns" %s 2>&1 | FileCheck %s
// RUN: cerebrasstablehlo-opt --stablehlo-to-fabric %s | FileCheck %s --check-prefix=AUTO
//
// The pattern lowering is f32-only (the S1 walk's global pre-check requires
// static-shape f32 results, and the @reduce kernel computes in f32), so an
// i32 reduce is rejected in patterns mode and falls back to the generic
// lowering in auto mode, which implements integer reduces exactly.

// CHECK: error: --stablehlo-to-fabric: stablehlo.reduce result must be a static-shape f32 tensor
//
// AUTO-NOT: kernel @reduce
// AUTO: fabric.kernel @fused
module {
  func.func @main(%x: tensor<4x8xi32>) -> tensor<4xi32> {
    %zero = "stablehlo.constant"()
        <{value = dense<0> : tensor<i32>}> : () -> tensor<i32>
    %r = "stablehlo.reduce"(%x, %zero) <{dimensions = array<i64: 1>}> ({
    ^bb0(%a: tensor<i32>, %b: tensor<i32>):
      %s = "stablehlo.add"(%a, %b)
          : (tensor<i32>, tensor<i32>) -> tensor<i32>
      "stablehlo.return"(%s) : (tensor<i32>) -> ()
    }) : (tensor<4x8xi32>, tensor<i32>) -> tensor<4xi32>
    return %r : tensor<4xi32>
  }
}
