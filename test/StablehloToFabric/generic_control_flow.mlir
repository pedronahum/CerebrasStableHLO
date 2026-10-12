// RUN: cerebrasstablehlo-opt --stablehlo-to-fabric %s | FileCheck %s
//
// Generic lowering (DESIGN.md §3.4) of control flow and strided views:
//  - broadcast_in_dim is a view: the add reads the row vector in place
//    through a loop nest, no broadcast buffer is filled;
//  - a while slot the body returns unchanged (a loop invariant carried
//    along) reads its init directly: no state buffer, no per-iteration copy;
//  - stablehlo.if and stablehlo.case become if / else-if chains; a case
//    index outside [0, N) runs the last branch.

// CHECK-LABEL: fabric.program
// CHECK:      fabric.kernel @fused
// CHECK-SAME:   csl_body = "{{.*}}// stablehlo.broadcast_in_dim\0A // stablehlo.add\0A for {{.*}}xo[(xi{{[0-9]+}}*6 + xi{{[0-9]+}}) | sh_z] = (xa0[xi{{[0-9]+}}*6 + xi{{[0-9]+}}] + xa1[xi{{[0-9]+}}]);
// CHECK-SAME:   csl_decls = ""
// CHECK:      fabric.kernel @fused
// CHECK-SAME:   csl_body = "{{.*}}// stablehlo.while\0A gb@@PE@@_0[0] = xs{{[0-9]+}};\0A while (true) {{.*}}// stablehlo.dot_general{{.*}} * xa1[xi{{[0-9]+}}];{{.*}}// loop state <- body results\0A for (@range(i16, 6 + sh_z)) |xe| {\0A xa1[(xe) | sh_z] = gb@@PE@@_2[xe];\0A }\0A }\0A const xo
// CHECK-NOT:    @range(i16, 36
// CHECK:      fabric.kernel @fused
// CHECK-SAME:   csl_body = "{{.*}}// stablehlo.if\0A var [[P:xs[0-9]+]]: i32 = gb@@PE@@_0[0];\0A if ([[P]] != 0) {\0A // stablehlo.multiply{{.*}}} else {\0A // stablehlo.negate{{.*}}}\0A"
// CHECK:      fabric.kernel @fused
// CHECK-SAME:   csl_body = "{{.*}}// stablehlo.case\0A var [[I:xs[0-9]+]]: i32 = xa1[0];\0A if ([[I]] == 0) {{{.*}}} else if ([[I]] == 1) {\0A // stablehlo.sine{{.*}}} else {\0A // stablehlo.cosine{{.*}}}\0A"
module {
  func.func @main(%a: tensor<4x6xf32>, %v: tensor<6xf32>, %m: tensor<6x6xf32>, %x: tensor<6xf32>, %i: tensor<i32>) -> (tensor<4x6xf32>, tensor<6xf32>, tensor<6xf32>, tensor<6xf32>) {
    %b = "stablehlo.broadcast_in_dim"(%v) <{broadcast_dimensions = array<i64: 1>}> : (tensor<6xf32>) -> tensor<4x6xf32>
    %s = "stablehlo.add"(%a, %b) : (tensor<4x6xf32>, tensor<4x6xf32>) -> tensor<4x6xf32>
    %zero = "stablehlo.constant"() <{value = dense<0> : tensor<i32>}> : () -> tensor<i32>
    %w:3 = "stablehlo.while"(%zero, %m, %x) ({
    ^bb0(%k: tensor<i32>, %mm: tensor<6x6xf32>, %acc: tensor<6xf32>):
      %three = "stablehlo.constant"() <{value = dense<3> : tensor<i32>}> : () -> tensor<i32>
      %c = "stablehlo.compare"(%k, %three) <{compare_type = "SIGNED", comparison_direction = "LT"}> : (tensor<i32>, tensor<i32>) -> tensor<i1>
      "stablehlo.return"(%c) : (tensor<i1>) -> ()
    }, {
    ^bb0(%k: tensor<i32>, %mm: tensor<6x6xf32>, %acc: tensor<6xf32>):
      %one = "stablehlo.constant"() <{value = dense<1> : tensor<i32>}> : () -> tensor<i32>
      %d = "stablehlo.dot_general"(%mm, %acc) <{dot_dimension_numbers = {lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]}}> : (tensor<6x6xf32>, tensor<6xf32>) -> tensor<6xf32>
      %k1 = "stablehlo.add"(%k, %one) : (tensor<i32>, tensor<i32>) -> tensor<i32>
      "stablehlo.return"(%k1, %mm, %d) : (tensor<i32>, tensor<6x6xf32>, tensor<6xf32>) -> ()
    }) : (tensor<i32>, tensor<6x6xf32>, tensor<6xf32>) -> (tensor<i32>, tensor<6x6xf32>, tensor<6xf32>)
    %p = "stablehlo.compare"(%i, %zero) <{compare_type = "SIGNED", comparison_direction = "GT"}> : (tensor<i32>, tensor<i32>) -> tensor<i1>
    %f = "stablehlo.if"(%p) ({
      %y = "stablehlo.multiply"(%x, %x) : (tensor<6xf32>, tensor<6xf32>) -> tensor<6xf32>
      "stablehlo.return"(%y) : (tensor<6xf32>) -> ()
    }, {
      %y = "stablehlo.negate"(%x) : (tensor<6xf32>) -> tensor<6xf32>
      "stablehlo.return"(%y) : (tensor<6xf32>) -> ()
    }) : (tensor<i1>) -> tensor<6xf32>
    %g = "stablehlo.case"(%i) ({
      "stablehlo.return"(%x) : (tensor<6xf32>) -> ()
    }, {
      %y = "stablehlo.sine"(%x) : (tensor<6xf32>) -> tensor<6xf32>
      "stablehlo.return"(%y) : (tensor<6xf32>) -> ()
    }, {
      %y = "stablehlo.cosine"(%x) : (tensor<6xf32>) -> tensor<6xf32>
      "stablehlo.return"(%y) : (tensor<6xf32>) -> ()
    }) : (tensor<i32>) -> tensor<6xf32>
    return %s, %w#2, %f, %g : tensor<4x6xf32>, tensor<6xf32>, tensor<6xf32>, tensor<6xf32>
  }
}
