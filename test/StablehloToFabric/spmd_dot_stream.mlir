// RUN: env CEREBRASSTABLEHLO_SPMD_RANKS=4 CEREBRASSTABLEHLO_SPMD_REP_WORDS=8 cerebrasstablehlo-opt --stablehlo-to-fabric="lowering=generic" %s 2>&1 | FileCheck %s
//
// Streamed dot_general operands in an SPMD group (DESIGN.md §3.5), forced
// onto 4 ranks with tensors over 8 words split.
//
// Result 0: a 12x5 by 16x5 product contracting the 5s. Both operands split
// by rows; the result is split like a (blocks of 3 rows) and holds b's 16
// rows whole, so b would be gathered whole (80 words) on every rank.
// Instead b's 4-row blocks go round the group, one grp_bcast per round,
// and each rank fills those 4 columns of its result rows.
//
// Result 1: a 12x16 by 16x3 product, b split along the contraction. The
// partial products would be the whole 12x3 result on every rank; instead
// b's blocks stream past and each rank adds one partial sum per round to
// its 3 result rows.
//
// CHECK-LABEL: fabric.program
// CHECK: fabric.kernel @fused
// CHECK-SAME: // stablehlo.dot_general\0A
// CHECK-SAME: for (@range(i16, 4 + sh_z)) |[[Q:xr[0-9]+]]| {\0A
// CHECK-SAME: grp_bcast(@ptrcast([*]u32, {{[^,]*}}), [[Q]], @ptrcast([*]u32, xgsf@@PE@@), 20);
// CHECK-SAME: spmd_out = {blocks = array<i64: 3>, counts = array<i64: 4>, dims = array<i64: 0>, shape = array<i64: 12, 16>
// CHECK: fabric.kernel @fused
// CHECK-SAME: // stablehlo.dot_general\0A
// CHECK-SAME: grp_bcast(@ptrcast([*]u32, {{[^,]*}}), [[Q2:xr[0-9]+]], @ptrcast([*]u32, xgsf@@PE@@), 12);
// CHECK-SAME: spmd_out = {blocks = array<i64: 3>, counts = array<i64: 4>, dims = array<i64: 0>, shape = array<i64: 12, 3>
module {
  func.func @main(%a: tensor<12x5xf32>, %b: tensor<16x5xf32>, %c: tensor<12x16xf32>, %d: tensor<16x3xf32>) -> (tensor<12x16xf32>, tensor<12x3xf32>) {
    %two = "stablehlo.constant"() <{value = dense<2.0> : tensor<12x5xf32>}> : () -> tensor<12x5xf32>
    %a2 = "stablehlo.multiply"(%a, %two) : (tensor<12x5xf32>, tensor<12x5xf32>) -> tensor<12x5xf32>
    %p = "stablehlo.dot_general"(%a2, %b) <{dot_dimension_numbers = {lhs_contracting_dimensions = array<i64: 1>, rhs_contracting_dimensions = array<i64: 1>}}> : (tensor<12x5xf32>, tensor<16x5xf32>) -> tensor<12x16xf32>
    %three = "stablehlo.constant"() <{value = dense<3.0> : tensor<12x16xf32>}> : () -> tensor<12x16xf32>
    %c3 = "stablehlo.multiply"(%c, %three) : (tensor<12x16xf32>, tensor<12x16xf32>) -> tensor<12x16xf32>
    %q = "stablehlo.dot_general"(%c3, %d) <{dot_dimension_numbers = {lhs_contracting_dimensions = array<i64: 1>, rhs_contracting_dimensions = array<i64: 0>}}> : (tensor<12x16xf32>, tensor<16x3xf32>) -> tensor<12x3xf32>
    return %p, %q : tensor<12x16xf32>, tensor<12x3xf32>
  }
}
