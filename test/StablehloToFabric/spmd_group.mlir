// RUN: cerebrasstablehlo-opt --stablehlo-to-fabric="lowering=generic" %s 2>&1 | FileCheck %s
// RUN: env CEREBRASSTABLEHLO_SPMD_RANKS=4 CEREBRASSTABLEHLO_SPMD_REP_WORDS=8 cerebrasstablehlo-opt --stablehlo-to-fabric="lowering=generic" %s 2>&1 | FileCheck %s --check-prefix=FORCED
//
// SPMD groups (DESIGN.md §3.5). The program of loud_fail_pe_memory.mlir:
// neither result fits one PE, so each runs on the smallest group whose ranks
// fit. Result 0 sums 11000 elements on 2 ranks — each sums its block, the
// partial sums are added along the group's chain and the total broadcast
// to every rank; result 1 adds two 10000-element vectors on 4 ranks, blocks
// of 2500 (3 ranks would need blocks of 3334, a partial last one: the
// importer prefers whole blocks while they keep half the ranks busy, and
// 2 blocks of 5000 do not fit), no data moving at all. Every host input
// and the result carry their split for the host (spmd_in / spmd_out).
//
// CHECK-LABEL: fabric.program
// CHECK: grp_recv_prev(
// CHECK: grp_send_next(
// CHECK: grp_bcast(
// CHECK-SAME: spmd_in = [{blocks = array<i64: 5500>, counts = array<i64: 2>, dims = array<i64: 0>, shape = array<i64: 11000>, words = 1 : i64}]
// CHECK-SAME: spmd_out = {blocks = array<i64>, counts = array<i64>, dims = array<i64>, shape = array<i64>, words = 1 : i64}
// CHECK-SAME: spmd_ranks = 2
// CHECK: for (@range(i16, 2500 + sh_z))
// CHECK-SAME: spmd_in = [{blocks = array<i64: 2500>, counts = array<i64: 4>, dims = array<i64: 0>, shape = array<i64: 10000>
// CHECK-SAME: spmd_out = {blocks = array<i64: 2500>, counts = array<i64: 4>, dims = array<i64: 0>, shape = array<i64: 10000>
// CHECK-SAME: spmd_ranks = 4
//
// CEREBRASSTABLEHLO_SPMD_RANKS forces a group size (tests): both results on
// 4 ranks, blocks of 2750 and 2500.
// FORCED-LABEL: fabric.program
// FORCED: spmd_in = [{blocks = array<i64: 2750>, counts = array<i64: 4>
// FORCED-SAME: spmd_ranks = 4
// FORCED: spmd_in = [{blocks = array<i64: 2500>, counts = array<i64: 4>
// FORCED-SAME: spmd_ranks = 4
module {
  func.func @main(%a: tensor<11000xf32>, %b: tensor<10000xf32>, %c: tensor<10000xf32>) -> (tensor<f32>, tensor<10000xf32>) {
    %z = "stablehlo.constant"() <{value = dense<0.0> : tensor<f32>}> : () -> tensor<f32>
    %s = "stablehlo.reduce"(%a, %z) ({
    ^bb0(%x: tensor<f32>, %y: tensor<f32>):
      %t = "stablehlo.add"(%x, %y) : (tensor<f32>, tensor<f32>) -> tensor<f32>
      "stablehlo.return"(%t) : (tensor<f32>) -> ()
    }) {dimensions = array<i64: 0>} : (tensor<11000xf32>, tensor<f32>) -> tensor<f32>
    %d = "stablehlo.add"(%b, %c) : (tensor<10000xf32>, tensor<10000xf32>) -> tensor<10000xf32>
    return %s, %d : tensor<f32>, tensor<10000xf32>
  }
}
