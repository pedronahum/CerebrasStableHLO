// RUN: cerebrasstablehlo-opt --stablehlo-to-fabric %s | FileCheck %s
//
// Generic lowering (DESIGN.md §3.4) of the linear-algebra ops:
//  - cholesky: triangular inner loops over a runtime bound, a non-positive
//    or NaN pivot turns the whole matrix NaN;
//  - triangular_solve: substitution written into b's array (b is a host
//    input the solve reads last);
//  - sort: an insertion sort running the comparator as scalar code, with
//    TOTALORDER compared through integer keys.

// CHECK-LABEL: fabric.program
// CHECK:      fabric.kernel @fused
// CHECK-SAME:   csl_body = "{{.*}}// stablehlo.cholesky\0A{{.*}}for (@range(i16, xi{{[0-9]+}})) |{{.*}}if (sh_isnan(xs{{[0-9]+}}) or !(xs{{[0-9]+}} > @as(f32, 0.0))) {{.*}}math.sqrt_f32{{.*}}= sh_nan();
// CHECK:      fabric.kernel @fused
// CHECK-SAME:   csl_body = "{{.*}}// stablehlo.triangular_solve\0A{{.*}}var [[S:xs[0-9]+]]: f32 = xa1[{{.*}}for (@range(i16, xi{{[0-9]+}})) |{{.*}}xa1[({{.*}}) | sh_z] = [[S]] / xa0[
// CHECK:      fabric.kernel @fused
// CHECK-SAME:   csl_body = "{{.*}}// stablehlo.sort\0A{{.*}}while (xs{{[0-9]+}} > 0) {{.*}}sh_b(sh_tokey(xs{{[0-9]+}}) < sh_tokey(xs{{[0-9]+}})){{.*}}== 0) { break; }
module {
  func.func @main(%a: tensor<3x3xf32>, %b: tensor<3x2xf32>, %x: tensor<2x5xf32>) -> (tensor<3x3xf32>, tensor<3x2xf32>, tensor<2x5xf32>) {
    %l = "stablehlo.cholesky"(%a) {lower = true} : (tensor<3x3xf32>) -> tensor<3x3xf32>
    %y = "stablehlo.triangular_solve"(%a, %b) {left_side = true, lower = true, unit_diagonal = false, transpose_a = "NO_TRANSPOSE"} : (tensor<3x3xf32>, tensor<3x2xf32>) -> tensor<3x2xf32>
    %s = "stablehlo.sort"(%x) <{dimension = 1 : i64, is_stable = true}> ({
    ^bb0(%p: tensor<f32>, %q: tensor<f32>):
      %c = "stablehlo.compare"(%p, %q) <{compare_type = "TOTALORDER", comparison_direction = "LT"}> : (tensor<f32>, tensor<f32>) -> tensor<i1>
      "stablehlo.return"(%c) : (tensor<i1>) -> ()
    }) : (tensor<2x5xf32>) -> tensor<2x5xf32>
    return %l, %y, %s : tensor<3x3xf32>, tensor<3x2xf32>, tensor<2x5xf32>
  }
}
