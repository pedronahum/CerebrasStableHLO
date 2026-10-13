// RUN: cerebrasstablehlo-opt --stablehlo-to-fabric %s | FileCheck %s
//
// Generic lowering (DESIGN.md §3.4) of f16 / f8E5M2 / f4E2M1FN (f32 words,
// rounded to nearest even after every op), i16 (an i32 word, wrapped), ui32
// (the bit pattern in an i32 word, read as unsigned where it matters) and
// i64 / ui64 (i64 words; two 32-bit host words per element). Indices of any
// integer type clamp as the spec says (KNOWN_ISSUES §9).

// CHECK-LABEL: fabric.program
// CHECK-SAME:   jax_inputs = [{dtype = "f16", shape = array<i64: 4>}, {dtype = "i16", shape = array<i64: 4>}, {dtype = "u32", shape = array<i64: 4>}, {dtype = "i64", shape = array<i64: 4>}, {dtype = "f32", shape = array<i64: 6, 2>}]
// CHECK-SAME:   jax_outputs = [{dtype = "f16", shape = array<i64: 4>}, {dtype = "f8e5m2", shape = array<i64: 4>}, {dtype = "f4e2m1fn", shape = array<i64: 4>}, {dtype = "i16", shape = array<i64: 4>}, {dtype = "u32", shape = array<i64: 4>}, {dtype = "pred", shape = array<i64: 4>}, {dtype = "i64", shape = array<i64: 4>}, {dtype = "u64", shape = array<i64: 4>}, {dtype = "f32", shape = array<i64: 4, 2>}, {dtype = "f32", shape = array<i64: 2, 2>}]
// CHECK:      fabric.kernel @fused
// CHECK-SAME:   csl_body = "{{.*}}// stablehlo.multiply\0A{{.*}} = sh_rf16((xa0[xe] * xa0[xe]));
// CHECK:      fabric.kernel @fused
// CHECK-SAME:   csl_body = "{{.*}}// stablehlo.convert\0A{{.*}} = sh_rf8e5m2(xa0[xe]);
// CHECK:      fabric.kernel @fused
// CHECK-SAME:   csl_body = "{{.*}}// stablehlo.convert\0A{{.*}} = sh_rf4e2m1(xa0[xe]);
// CHECK:      fabric.kernel @fused
// CHECK-SAME:   csl_body = "{{.*}}// stablehlo.add\0A{{.*}} = sh_wrapi16((xa0[xe] + xa0[xe]));
// CHECK:      fabric.kernel @fused
// CHECK-SAME:   csl_body = "{{.*}}// stablehlo.divide\0A{{.*}} = sh_divu(xa0[xe], xa0[xe]);
// CHECK:      fabric.kernel @fused
// CHECK-SAME:   csl_body = "{{.*}}sh_b(@bitcast(u32, xa0[xe]) < @bitcast(u32, xa0[xe]))
// CHECK:      fabric.dist "in3" : <i32, [8]>
// CHECK:      fabric.kernel @fused
// CHECK-SAME:   csl_body = "  const xa0: [*]i64 = @ptrcast([*]i64, &@@IN0@@);{{.*}}const xo: [*]i64{{.*}} = sh_divl(xa0[xe], xa0[xe]);
// CHECK-SAME:   -> !fabric.dtensor<i32, [8]>
// CHECK:      fabric.kernel @fused
// CHECK-SAME:   csl_body = "{{.*}} = sh_f2ul(xa0[xe]);
// CHECK:      fabric.kernel @fused
// CHECK-SAME:   csl_body = "{{.*}}// stablehlo.gather\0A{{.*}}@as(i16, sh_clampl(xa{{[0-9]}}[xi{{[0-9]+}}], @as(i32, 5)));
// CHECK:      fabric.kernel @fused
// CHECK-SAME:   csl_body = "{{.*}}// stablehlo.dynamic_slice\0A{{.*}}@as(i16, sh_clampu(xa{{[0-9]}}[0], @as(i32, 4)));
module {
  func.func @main(%h: tensor<4xf16>, %s: tensor<4xi16>, %u: tensor<4xui32>, %l: tensor<4xi64>, %t: tensor<6x2xf32>) -> (tensor<4xf16>, tensor<4xf8E5M2>, tensor<4xf4E2M1FN>, tensor<4xi16>, tensor<4xui32>, tensor<4xi1>, tensor<4xi64>, tensor<4xui64>, tensor<4x2xf32>, tensor<2x2xf32>) {
    %0 = "stablehlo.multiply"(%h, %h) : (tensor<4xf16>, tensor<4xf16>) -> tensor<4xf16>
    %1 = "stablehlo.convert"(%h) : (tensor<4xf16>) -> tensor<4xf8E5M2>
    %2 = "stablehlo.convert"(%h) : (tensor<4xf16>) -> tensor<4xf4E2M1FN>
    %3 = "stablehlo.add"(%s, %s) : (tensor<4xi16>, tensor<4xi16>) -> tensor<4xi16>
    %4 = "stablehlo.divide"(%u, %u) : (tensor<4xui32>, tensor<4xui32>) -> tensor<4xui32>
    %5 = "stablehlo.compare"(%u, %u) <{compare_type = "UNSIGNED", comparison_direction = "LT"}> : (tensor<4xui32>, tensor<4xui32>) -> tensor<4xi1>
    %6 = "stablehlo.divide"(%l, %l) : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi64>
    %7 = "stablehlo.convert"(%h) : (tensor<4xf16>) -> tensor<4xui64>
    %8 = "stablehlo.reshape"(%l) : (tensor<4xi64>) -> tensor<4x1xi64>
    %9 = "stablehlo.gather"(%t, %8) <{dimension_numbers = {offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1}, slice_sizes = array<i64: 1, 2>}> : (tensor<6x2xf32>, tensor<4x1xi64>) -> tensor<4x2xf32>
    %10 = "stablehlo.slice"(%u) <{start_indices = array<i64: 0>, limit_indices = array<i64: 1>, strides = array<i64: 1>}> : (tensor<4xui32>) -> tensor<1xui32>
    %11 = "stablehlo.reshape"(%10) : (tensor<1xui32>) -> tensor<ui32>
    %12 = "stablehlo.dynamic_slice"(%t, %11, %11) <{slice_sizes = array<i64: 2, 2>}> : (tensor<6x2xf32>, tensor<ui32>, tensor<ui32>) -> tensor<2x2xf32>
    return %0, %1, %2, %3, %4, %5, %6, %7, %9, %12 : tensor<4xf16>, tensor<4xf8E5M2>, tensor<4xf4E2M1FN>, tensor<4xi16>, tensor<4xui32>, tensor<4xi1>, tensor<4xi64>, tensor<4xui64>, tensor<4x2xf32>, tensor<2x2xf32>
  }
}
