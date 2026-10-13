// RUN: cerebrasstablehlo-opt --stablehlo-to-fabric %s | FileCheck %s
//
// Generic lowering (DESIGN.md §3.4, "Memory" and "Loops"):
//  - a tensor over 2^15 - 1 elements that is never stored (a broadcast
//    view read by a reduce) gets i32 loop counters and indices, with the
//    i32 exported zero `sh_zw`; other PEs keep i16;
//  - a pass-through while slot backed by a host input is updated in place
//    after the loop: the values inside the loop no longer hold the array;
//  - an elementwise op writes into a host input that dies at it, and the
//    PE's result goes to the stage output.

// CHECK-LABEL: fabric.program
// CHECK:      fabric.kernel @fused
// CHECK-SAME:   csl_body = "{{.*}}// stablehlo.reduce\0A for (@range(i32, 256 + sh_zw)) |[[I:xi[0-9]+]]| {{.*}}for (@range(i32, 160 + sh_zw)) {{.*}}xo[([[I]]) | sh_zw] =
// CHECK:      fabric.kernel @fused
// CHECK-SAME:   csl_body = "{{.*}}// loop state <- body results\0A }\0A // stablehlo.dynamic_update_slice\0A var [[S:xs[0-9]+]]: i16 = {{[^;]*}};\0A for (@range(i16, 6 + sh_z)) |[[J:xi[0-9]+]]| {\0A xa0[([[S]]*6 + [[J]]) | sh_z] = xa1[[[J]]];\0A }\0A const xo
// CHECK-NOT:    @range(i32
// CHECK:      fabric.kernel @fused
// CHECK-SAME:   csl_body = "{{.*}}// stablehlo.exponential\0A for (@range(i16, 24 + sh_z)) |xe| {\0A xa{{[0-9]+}}[(xe) | sh_z] = math.exp_f32(xa{{[0-9]+}}[xe]);\0A }\0A // stablehlo.multiply\0A for (@range(i16, 24 + sh_z)) |xe| {\0A xo[(xe) | sh_z] =
// CHECK-SAME:   csl_decls = ""
module {
  func.func @main(%v: tensor<256xf32>, %c: tensor<4x6xf32>, %r: tensor<1x6xf32>, %d: tensor<4x6xf32>) -> (tensor<256xf32>, tensor<4x6xf32>, tensor<4x6xf32>) {
    %b = "stablehlo.broadcast_in_dim"(%v) <{broadcast_dimensions = array<i64: 1>}> : (tensor<256xf32>) -> tensor<160x256xf32>
    %z = "stablehlo.constant"() <{value = dense<0.0> : tensor<f32>}> : () -> tensor<f32>
    %s = "stablehlo.reduce"(%b, %z) ({
    ^bb0(%x: tensor<f32>, %y: tensor<f32>):
      %a = "stablehlo.add"(%x, %y) : (tensor<f32>, tensor<f32>) -> tensor<f32>
      "stablehlo.return"(%a) : (tensor<f32>) -> ()
    }) {dimensions = array<i64: 0>} : (tensor<160x256xf32>, tensor<f32>) -> tensor<256xf32>
    %c0 = "stablehlo.constant"() <{value = dense<0> : tensor<i32>}> : () -> tensor<i32>
    %c3 = "stablehlo.constant"() <{value = dense<3> : tensor<i32>}> : () -> tensor<i32>
    %zv = "stablehlo.constant"() <{value = dense<0.0> : tensor<6xf32>}> : () -> tensor<6xf32>
    %w:3 = "stablehlo.while"(%c0, %c, %zv) ({
    ^bb0(%k: tensor<i32>, %cc: tensor<4x6xf32>, %acc: tensor<6xf32>):
      %lt = "stablehlo.compare"(%k, %c3) <{compare_type = "SIGNED", comparison_direction = "LT"}> : (tensor<i32>, tensor<i32>) -> tensor<i1>
      "stablehlo.return"(%lt) : (tensor<i1>) -> ()
    }, {
    ^bb0(%k: tensor<i32>, %cc: tensor<4x6xf32>, %acc: tensor<6xf32>):
      %sl = "stablehlo.dynamic_slice"(%cc, %k, %c0) <{slice_sizes = array<i64: 1, 6>}> : (tensor<4x6xf32>, tensor<i32>, tensor<i32>) -> tensor<1x6xf32>
      %row = "stablehlo.reshape"(%sl) : (tensor<1x6xf32>) -> tensor<6xf32>
      %a2 = "stablehlo.add"(%acc, %row) : (tensor<6xf32>, tensor<6xf32>) -> tensor<6xf32>
      %one = "stablehlo.constant"() <{value = dense<1> : tensor<i32>}> : () -> tensor<i32>
      %k1 = "stablehlo.add"(%k, %one) : (tensor<i32>, tensor<i32>) -> tensor<i32>
      "stablehlo.return"(%k1, %cc, %a2) : (tensor<i32>, tensor<4x6xf32>, tensor<6xf32>) -> ()
    }) : (tensor<i32>, tensor<4x6xf32>, tensor<6xf32>) -> (tensor<i32>, tensor<4x6xf32>, tensor<6xf32>)
    %u = "stablehlo.dynamic_update_slice"(%w#1, %r, %c3, %c0) : (tensor<4x6xf32>, tensor<1x6xf32>, tensor<i32>, tensor<i32>) -> tensor<4x6xf32>
    %e = "stablehlo.exponential"(%d) : (tensor<4x6xf32>) -> tensor<4x6xf32>
    %m = "stablehlo.multiply"(%e, %e) : (tensor<4x6xf32>, tensor<4x6xf32>) -> tensor<4x6xf32>
    return %s, %u, %m : tensor<256xf32>, tensor<4x6xf32>, tensor<4x6xf32>
  }
}
