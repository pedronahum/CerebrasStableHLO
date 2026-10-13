// RUN: cerebrasstablehlo-opt --allow-unregistered-dialect --stablehlo-to-fabric %s | FileCheck %s
//
// Generic lowering (DESIGN.md §3.4) of chlo special functions and the
// rounding / bit-count ops: each is a scalar prelude helper (XLA's chlo
// expansion for f32) applied elementwise; a chlo op on a type it does not
// support is a typed error.

// CHECK-LABEL: fabric.program
// CHECK-SAME:   csl_prelude = "{{.*}}fn sh_erff(xx: f32) f32 {{.*}}fn sh_erfinvf(x: f32) f32
// CHECK:      csl_body = "{{.*}}// chlo.erf\0A{{.*}} = sh_erff(xa0[xe]);
// CHECK:      csl_body = "{{.*}}// chlo.erf_inv\0A{{.*}} = sh_erfinvf(xa0[xe]);
// CHECK:      csl_body = "{{.*}}// chlo.erfc\0A{{.*}} = sh_erfcf(xa0[xe]);
// CHECK:      csl_body = "{{.*}}// chlo.asinh\0A{{.*}} = sh_asinhf(xa0[xe]);
// CHECK:      csl_body = "{{.*}}// chlo.atan\0A{{.*}} = sh_atan2f(xa0[xe], @as(f32, 1.0));
// CHECK:      csl_body = "{{.*}}// chlo.next_after\0A{{.*}} = sh_nextafterf(xa0[xe], xa0[xe]);
// CHECK:      csl_body = "{{.*}}// stablehlo.round_nearest_even\0A{{.*}} = sh_roundeven(xa0[xe]);
// CHECK:      csl_body = "{{.*}}// stablehlo.popcnt\0A{{.*}} = @as(i32, sh_popcnt(sh_u32tol(xa0[xe])));
// CHECK:      csl_body = "{{.*}}// chlo.is_neg_inf\0A{{.*}} = sh_b(@bitcast(u32, xa0[xe]) == 0xff800000);
module {
  func.func @main(%x: tensor<4xf32>, %i: tensor<4xi32>) -> (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xi32>, tensor<4xi1>) {
    %0 = "chlo.erf"(%x) : (tensor<4xf32>) -> tensor<4xf32>
    %1 = "chlo.erf_inv"(%x) : (tensor<4xf32>) -> tensor<4xf32>
    %2 = "chlo.erfc"(%x) : (tensor<4xf32>) -> tensor<4xf32>
    %3 = "chlo.asinh"(%x) : (tensor<4xf32>) -> tensor<4xf32>
    %4 = "chlo.atan"(%x) : (tensor<4xf32>) -> tensor<4xf32>
    %5 = "chlo.next_after"(%x, %x) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    %6 = "stablehlo.round_nearest_even"(%x) : (tensor<4xf32>) -> tensor<4xf32>
    %7 = "stablehlo.popcnt"(%i) : (tensor<4xi32>) -> tensor<4xi32>
    %8 = "chlo.is_neg_inf"(%x) : (tensor<4xf32>) -> tensor<4xi1>
    return %0, %1, %2, %3, %4, %5, %6, %7, %8 : tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xi32>, tensor<4xi1>
  }
}
