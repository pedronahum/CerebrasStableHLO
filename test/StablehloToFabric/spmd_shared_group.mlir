// RUN: env CEREBRASSTABLEHLO_SPMD_RANKS=4 CEREBRASSTABLEHLO_SPMD_REP_WORDS=8 cerebrasstablehlo-opt --stablehlo-to-fabric="lowering=generic" %s 2>&1 | FileCheck %s
//
// SPMD groups (DESIGN.md §3.5), forced onto 4 ranks with tensors over 8
// words split.
//
// Results 0 and 1 both read the loop: one group computes the pair, the
// loop runs once, and result 1 (10 sums: blocks of 5 on the row digit,
// replicated along the other) leaves through its own array (csl_outs,
// placed as spmd_outs says). Result 2's cone (a triangular_solve) shares
// nothing big with them, so it gets its own group; its rows are split
// (blocks of 4 of 16) and solved by blocked forward substitution: per row
// block the owner solves its diagonal block, then the solved rows go round
// the group (grp_bcast) and the ranks below subtract their part. No rank
// holds the whole 16x16 matrix: a's block is 4x16.
//
// A rank learns its number at run time, so every rank-dependent name is a
// variable set when the stage starts.
//
// CHECK-LABEL: fabric.program
// CHECK: %[[K:.*]]:2 = fabric.kernel @fused
// CHECK-SAME: var xout@@PE@@_1 = @zeros([if (pe_id == @@PE@@) 5 else 1]f32);
// CHECK-SAME: csl_outs = ["xout@@PE@@_1"]
// CHECK-SAME: spmd_outs = [{blocks = array<i64: 5, 3>, counts = array<i64: 2, 2>, dims = array<i64: 0, -1>, shape = array<i64: 10>, words = 1 : i64}]
// CHECK-SAME: spmd_ranks = 4
// CHECK: fabric.collect "out0", %[[K]]#0
// CHECK: fabric.collect "out1", %[[K]]#1
// CHECK: fabric.kernel @fused
// CHECK-SAME: // stablehlo.triangular_solve
// CHECK-SAME: grp_bcast(
// CHECK-SAME: spmd_in = [{blocks = array<i64: 4>, counts = array<i64: 4>, dims = array<i64: 0>, shape = array<i64: 16, 16>, words = 1 : i64}, {blocks = array<i64: 4>, counts = array<i64: 4>, dims = array<i64: 0>, shape = array<i64: 16, 4>
// CHECK-SAME: spmd_ranks = 4
// CHECK: fabric.collect "out2"
module {
  func.func @main(%x: tensor<10x6xf32>, %a: tensor<16x16xf32>, %b: tensor<16x4xf32>) -> (tensor<10x6xf32>, tensor<10xf32>, tensor<16x4xf32>) {
    %i0 = "stablehlo.constant"() <{value = dense<0> : tensor<i32>}> : () -> tensor<i32>
    %w:2 = "stablehlo.while"(%i0, %x) ({
    ^bb0(%i: tensor<i32>, %s: tensor<10x6xf32>):
      %n = "stablehlo.constant"() <{value = dense<3> : tensor<i32>}> : () -> tensor<i32>
      %c = "stablehlo.compare"(%i, %n) <{compare_type = "SIGNED", comparison_direction = "LT"}> : (tensor<i32>, tensor<i32>) -> tensor<i1>
      "stablehlo.return"(%c) : (tensor<i1>) -> ()
    }, {
    ^bb0(%i: tensor<i32>, %s: tensor<10x6xf32>):
      %one = "stablehlo.constant"() <{value = dense<1> : tensor<i32>}> : () -> tensor<i32>
      %i1 = "stablehlo.add"(%i, %one) : (tensor<i32>, tensor<i32>) -> tensor<i32>
      %h = "stablehlo.constant"() <{value = dense<0.5> : tensor<10x6xf32>}> : () -> tensor<10x6xf32>
      %m = "stablehlo.multiply"(%s, %h) : (tensor<10x6xf32>, tensor<10x6xf32>) -> tensor<10x6xf32>
      %s1 = "stablehlo.add"(%m, %x) : (tensor<10x6xf32>, tensor<10x6xf32>) -> tensor<10x6xf32>
      "stablehlo.return"(%i1, %s1) : (tensor<i32>, tensor<10x6xf32>) -> ()
    }) : (tensor<i32>, tensor<10x6xf32>) -> (tensor<i32>, tensor<10x6xf32>)
    %z = "stablehlo.constant"() <{value = dense<0.0> : tensor<f32>}> : () -> tensor<f32>
    %r = "stablehlo.reduce"(%w#1, %z) ({
    ^bb0(%p: tensor<f32>, %q: tensor<f32>):
      %t = "stablehlo.add"(%p, %q) : (tensor<f32>, tensor<f32>) -> tensor<f32>
      "stablehlo.return"(%t) : (tensor<f32>) -> ()
    }) {dimensions = array<i64: 1>} : (tensor<10x6xf32>, tensor<f32>) -> tensor<10xf32>
    %y = "stablehlo.triangular_solve"(%a, %b) {left_side = true, lower = true, unit_diagonal = true, transpose_a = "NO_TRANSPOSE"} : (tensor<16x16xf32>, tensor<16x4xf32>) -> tensor<16x4xf32>
    return %w#1, %r, %y : tensor<10x6xf32>, tensor<10xf32>, tensor<16x4xf32>
  }
}
