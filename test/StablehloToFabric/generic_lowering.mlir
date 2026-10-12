// RUN: cerebrasstablehlo-opt --stablehlo-to-fabric %s | FileCheck %s
//
// Generic lowering (DESIGN.md §3.4): a program the pattern lowering rejects
// (rank-0 scalars, i1 / i32 tensors, iota, a two-axis reduce) becomes one
// @fused rectangle per result. Each carries straight-line CSL for its whole
// dependence cone; host-visible dtypes and shapes ride on the program.

// CHECK-LABEL: fabric.program
// CHECK-SAME: jax_inputs = [{dtype = "f32", shape = array<i64>}, {dtype = "i32", shape = array<i64: 2, 3>}]
// CHECK-SAME: jax_outputs = [{dtype = "f32", shape = array<i64>}, {dtype = "pred", shape = array<i64: 2, 3>}]
// CHECK:      fabric.rect shape [1, 1]
// CHECK:        fabric.dist "in0" : <f32, [1]>
// CHECK:        fabric.dist "in1" : <i32, [6]>
// CHECK:        fabric.kernel @fused
// CHECK-SAME:   csl_body = "{{.*}}var xs{{[0-9]+}}: f32 = @as(f32, 2.0);{{.*}}xa0[0] * xs{{[0-9]+}}{{.*}}sh_b(
// CHECK:        fabric.collect "out0"
// CHECK:      fabric.rect shape [1, 1]
// CHECK:        fabric.dist "in1" : <i32, [6]>
// CHECK:        fabric.kernel @fused
// CHECK:        fabric.collect "out1"
module {
  func.func @main(%x: tensor<f32>, %k: tensor<2x3xi32>) -> (tensor<f32>, tensor<2x3xi1>) {
    %two = "stablehlo.constant"() <{value = dense<2.0> : tensor<f32>}> : () -> tensor<f32>
    %m = "stablehlo.multiply"(%x, %two) : (tensor<f32>, tensor<f32>) -> tensor<f32>
    %io = "stablehlo.iota"() <{iota_dimension = 1 : i64}> : () -> tensor<2x3xi32>
    %lt = "stablehlo.compare"(%io, %k) <{compare_type = "SIGNED", comparison_direction = "LT"}> : (tensor<2x3xi32>, tensor<2x3xi32>) -> tensor<2x3xi1>
    %f = "stablehlo.convert"(%k) : (tensor<2x3xi32>) -> tensor<2x3xf32>
    %z = "stablehlo.constant"() <{value = dense<0.0> : tensor<f32>}> : () -> tensor<f32>
    %s = "stablehlo.reduce"(%f, %z) <{dimensions = array<i64: 0, 1>}> ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %t = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
      "stablehlo.return"(%t) : (tensor<f32>) -> ()
    }) : (tensor<2x3xf32>, tensor<f32>) -> tensor<f32>
    %r = "stablehlo.add"(%m, %s) : (tensor<f32>, tensor<f32>) -> tensor<f32>
    %c = "stablehlo.compare"(%r, %z) <{compare_type = "FLOAT", comparison_direction = "GT"}> : (tensor<f32>, tensor<f32>) -> tensor<i1>
    %o = "stablehlo.select"(%c, %r, %z) : (tensor<i1>, tensor<f32>, tensor<f32>) -> tensor<f32>
    return %o, %lt : tensor<f32>, tensor<2x3xi1>
  }
}
