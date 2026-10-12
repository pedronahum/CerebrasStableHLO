// RUN: cerebrasstablehlo-opt --stablehlo-to-fabric %s | FileCheck %s
//
// Generic lowering (DESIGN.md §3.4) of the indexing ops and loops: gather
// clamps its start index, scatter skips an out-of-range window and runs its
// update computation as scalar code, dynamic_update_slice clamps, and a
// while loop keeps its state on the PE (the loop is the last reader of %t,
// so its host array becomes the carried state, and the body updates it in
// place: no copy in, no copy back).

// CHECK-LABEL: fabric.program
// CHECK:      fabric.kernel @fused
// CHECK-SAME:   csl_body = "{{.*}}// stablehlo.gather{{.*}}: i16 = @as(i16, sh_clampi(xa1[{{[a-z0-9]+}}], @as(i32, 5)));
// CHECK:      fabric.kernel @fused
// CHECK-SAME:   csl_body = "{{.*}}// stablehlo.scatter{{.*}}if (xs{{[0-9]+}} >= 0 and xs{{[0-9]+}} <= @as(i32, 5)) {{.*}}(xs{{[0-9]+}} + xs{{[0-9]+}})
// CHECK:      fabric.kernel @fused
// CHECK-SAME:   csl_body = "{{.*}}while (true) {{.*}}== 0) { break; }{{.*}}// stablehlo.dynamic_update_slice{{.*}}sh_clampi({{.*}}xa0[(xs{{[0-9]+}}*4 + xi{{[0-9]+}}) | sh_z]{{.*}}// loop state <- body results\0A }
module {
  func.func @main(%t: tensor<6x4xf32>, %i: tensor<3xi32>, %u: tensor<3x4xf32>) -> (tensor<3x4xf32>, tensor<6x4xf32>, tensor<6x4xf32>) {
    %g = "stablehlo.gather"(%t, %i) <{dimension_numbers = {offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1}, slice_sizes = array<i64: 1, 4>}> : (tensor<6x4xf32>, tensor<3xi32>) -> tensor<3x4xf32>
    %s = "stablehlo.scatter"(%t, %i, %u) <{scatter_dimension_numbers = {update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1}}> ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %r = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
      "stablehlo.return"(%r) : (tensor<f32>) -> ()
    }) : (tensor<6x4xf32>, tensor<3xi32>, tensor<3x4xf32>) -> tensor<6x4xf32>
    %zero = "stablehlo.constant"() <{value = dense<0> : tensor<i32>}> : () -> tensor<i32>
    %w:2 = "stablehlo.while"(%zero, %t) ({
    ^bb0(%k: tensor<i32>, %acc: tensor<6x4xf32>):
      %three = "stablehlo.constant"() <{value = dense<3> : tensor<i32>}> : () -> tensor<i32>
      %c = "stablehlo.compare"(%k, %three) <{compare_type = "SIGNED", comparison_direction = "LT"}> : (tensor<i32>, tensor<i32>) -> tensor<i1>
      "stablehlo.return"(%c) : (tensor<i1>) -> ()
    }, {
    ^bb0(%k: tensor<i32>, %acc: tensor<6x4xf32>):
      %one = "stablehlo.constant"() <{value = dense<1> : tensor<i32>}> : () -> tensor<i32>
      %row = "stablehlo.slice"(%u) <{start_indices = array<i64: 0, 0>, limit_indices = array<i64: 1, 4>, strides = array<i64: 1, 1>}> : (tensor<3x4xf32>) -> tensor<1x4xf32>
      %z = "stablehlo.constant"() <{value = dense<0> : tensor<i32>}> : () -> tensor<i32>
      %d = "stablehlo.dynamic_update_slice"(%acc, %row, %k, %z) : (tensor<6x4xf32>, tensor<1x4xf32>, tensor<i32>, tensor<i32>) -> tensor<6x4xf32>
      %k1 = "stablehlo.add"(%k, %one) : (tensor<i32>, tensor<i32>) -> tensor<i32>
      "stablehlo.return"(%k1, %d) : (tensor<i32>, tensor<6x4xf32>) -> ()
    }) : (tensor<i32>, tensor<6x4xf32>) -> (tensor<i32>, tensor<6x4xf32>)
    return %g, %s, %w#1 : tensor<3x4xf32>, tensor<6x4xf32>, tensor<6x4xf32>
  }
}
