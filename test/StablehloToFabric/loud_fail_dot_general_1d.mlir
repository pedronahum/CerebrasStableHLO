// RUN: not cerebrasstablehlo-opt --stablehlo-to-fabric="lowering=patterns" %s 2>&1 | FileCheck %s
// RUN: cerebrasstablehlo-opt --stablehlo-to-fabric %s | FileCheck %s --check-prefix=AUTO
//
// 1-D vector-vector dot product (`jnp.dot(v1, v2)`) emits a rank-1
// dot_general. Option C lifted the rank-2 restriction, but rank-1
// operands still fail because the importer needs at least 2-D shape
// information to flatten into the [M, K] / [K, N] memory model.

//
// The default (auto) lowering hands the rejected program to the generic
// lowering, which computes the dot product in a @fused region.

// CHECK: error: --stablehlo-to-fabric: dot_general operands must be rank ≥ 2
// AUTO: fabric.kernel @fused
// AUTO-SAME: xr{{[0-9]+}} = xr{{[0-9]+}} + xa0[xi{{[0-9]+}}] * xa1[xi{{[0-9]+}}]
// AUTO: fabric.collect "out0"
module {
  func.func @main(%a: tensor<8xf32>, %b: tensor<8xf32>) -> tensor<f32> {
    %0 = "stablehlo.dot_general"(%a, %b)
        <{dot_dimension_numbers = {lhs_contracting_dimensions = [0],
                                    rhs_contracting_dimensions = [0]}}>
        : (tensor<8xf32>, tensor<8xf32>) -> tensor<f32>
    return %0 : tensor<f32>
  }
}
