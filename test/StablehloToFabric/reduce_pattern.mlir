// RUN: cerebrasstablehlo-opt --stablehlo-to-fabric="lowering=patterns" %s | FileCheck %s
// RUN: cerebrasstablehlo-opt --stablehlo-to-fabric %s | FileCheck %s
//
// S1 standalone reduce: an f32 reduce over the last axis whose init is the
// kind's identity and whose body is one combiner over the two block
// arguments lowers to the @reduce kernel. The kernel hardcodes the
// accumulation start and never receives the init operand, so the init value
// and body shape are validated exactly — see loud_fail_reduce_init.mlir,
// loud_fail_reduce_body.mlir and loud_fail_reduce_i32.mlir for the
// rejections (which fall back to the generic lowering in auto mode).

// CHECK-LABEL: fabric.program
// CHECK: fabric.kernel @reduce
// CHECK: reduce_kind = "sum"
module {
  func.func @main(%x: tensor<4x8xf32>) -> tensor<4xf32> {
    %zero = "stablehlo.constant"()
        <{value = dense<0.000000e+00> : tensor<f32>}> : () -> tensor<f32>
    %r = "stablehlo.reduce"(%x, %zero) <{dimensions = array<i64: 1>}> ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %s = "stablehlo.add"(%a, %b)
          : (tensor<f32>, tensor<f32>) -> tensor<f32>
      "stablehlo.return"(%s) : (tensor<f32>) -> ()
    }) : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    return %r : tensor<4xf32>
  }
}
