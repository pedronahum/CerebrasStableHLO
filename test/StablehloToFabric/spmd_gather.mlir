// RUN: env CEREBRASSTABLEHLO_SPMD_RANKS=4 CEREBRASSTABLEHLO_SPMD_REP_WORDS=8 cerebrasstablehlo-opt --stablehlo-to-fabric="lowering=generic" %s 2>&1 | FileCheck %s
//
// A gather from a split table in an SPMD group (DESIGN.md §3.5): the 20x4
// table splits into blocks of 5 rows on 4 ranks, the 7x4 result into blocks
// of 2 rows (the last one partial: a per-rank extent set when the stage
// starts). In each of
// the 4 rounds rank s's block goes round the group (grp_bcast) and every
// rank copies the rows its indices select from it; the indices are read
// in the result's frame.
//
// CHECK-LABEL: fabric.program
// CHECK: for (@range(i16, 4 + sh_z))
// CHECK: grp_bcast(
// CHECK: spmd_in = [{blocks = array<i64: 5>, counts = array<i64: 4>, dims = array<i64: 0>, shape = array<i64: 20, 4>
// CHECK-SAME: spmd_out = {blocks = array<i64: 2>, counts = array<i64: 4>, dims = array<i64: 0>, shape = array<i64: 7, 4>
// CHECK-SAME: spmd_ranks = 4
module {
  func.func @main(%t: tensor<20x4xf32>, %i: tensor<7xi32>) -> tensor<7x4xf32> {
    %g = "stablehlo.gather"(%t, %i) <{dimension_numbers = {offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1}, slice_sizes = array<i64: 1, 4>}> : (tensor<20x4xf32>, tensor<7xi32>) -> tensor<7x4xf32>
    return %g : tensor<7x4xf32>
  }
}
