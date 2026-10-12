// RUN: cerebrasstablehlo-opt --stablehlo-to-fabric %s | FileCheck %s
//
// Generic lowering (DESIGN.md §3.4) of narrow element types: bf16 /
// f8E4M3FN computed in f32 words, i8 / ui8 in i32 words, rounded back to the
// type after every op that makes new values. Elementwise ops round inline; a
// dot accumulates in f32 and rounds its result once; a byte bitcasts to
// f8E4M3FN through the decoder; a float converts to i8 saturating. The host
// dtypes go to jax_inputs / jax_outputs.

// CHECK-LABEL: fabric.program
// CHECK-SAME:   jax_inputs = [{dtype = "bf16", shape = array<i64: 2, 3>}, {dtype = "bf16", shape = array<i64: 3, 2>}, {dtype = "u8", shape = array<i64: 4>}, {dtype = "f32", shape = array<i64: 4>}]
// CHECK-SAME:   jax_outputs = [{dtype = "bf16", shape = array<i64: 2, 3>}, {dtype = "bf16", shape = array<i64: 2, 2>}, {dtype = "f8e4m3fn", shape = array<i64: 4>}, {dtype = "i8", shape = array<i64: 4>}]
// CHECK:      fabric.kernel @fused
// CHECK-SAME:   csl_body = "{{.*}}// stablehlo.multiply\0A{{.*}} = sh_rbf16((xa0[xe] * xa0[xe]));
// CHECK:      fabric.kernel @fused
// CHECK-SAME:   csl_body = "{{.*}}// stablehlo.dot_general\0A{{.*}}xo[(xi0*2 + xi1) | sh_z] = xr2;{{.*}}xo[(xe) | sh_z] = sh_rbf16(xo[xe]);
// CHECK:      fabric.kernel @fused
// CHECK-SAME:   csl_body = "{{.*}}// stablehlo.bitcast_convert\0A{{.*}}sh_rf8e4m3(sh_dec_e4m3(xa0[xe]))
// CHECK:      fabric.kernel @fused
// CHECK-SAME:   csl_body = "{{.*}}// stablehlo.convert\0A{{.*}}sh_wrapi8(sh_f2isat(xa0[xe], -128.0, 127.0))
module {
  func.func @main(%a: tensor<2x3xbf16>, %b: tensor<3x2xbf16>, %u: tensor<4xui8>, %f: tensor<4xf32>) -> (tensor<2x3xbf16>, tensor<2x2xbf16>, tensor<4xf8E4M3FN>, tensor<4xi8>) {
    %0 = "stablehlo.multiply"(%a, %a) : (tensor<2x3xbf16>, tensor<2x3xbf16>) -> tensor<2x3xbf16>
    %1 = "stablehlo.dot_general"(%a, %b) <{dot_dimension_numbers = {lhs_contracting_dimensions = array<i64: 1>, rhs_contracting_dimensions = array<i64: 0>}}> : (tensor<2x3xbf16>, tensor<3x2xbf16>) -> tensor<2x2xbf16>
    %2 = "stablehlo.bitcast_convert"(%u) : (tensor<4xui8>) -> tensor<4xf8E4M3FN>
    %3 = "stablehlo.convert"(%f) : (tensor<4xf32>) -> tensor<4xi8>
    return %0, %1, %2, %3 : tensor<2x3xbf16>, tensor<2x2xbf16>, tensor<4xf8E4M3FN>, tensor<4xi8>
  }
}
