// RUN: env CEREBRASSTABLEHLO_SPMD_MAX_RANKS=1 not cerebrasstablehlo-opt --stablehlo-to-fabric="lowering=generic" %s 2>&1 | FileCheck %s
// RUN: env CEREBRASSTABLEHLO_SPMD_MAX_RANKS=1 CEREBRASSTABLEHLO_PE_MEMORY_CHECK=link not cerebrasstablehlo-opt --stablehlo-to-fabric="lowering=generic" %s 2>&1 | FileCheck %s --check-prefix=LINK
//
// PE memory bounds of the generic lowering on one PE (DESIGN.md §3.4,
// "Memory"; KNOWN_ISSUES §6), with SPMD groups (§3.5) turned off — with them
// both results run split across a few PEs (spmd_group.mlir). Result 0 sums
// an 11000-element input: its 43 KB of
// buffers fit under the 47 KB a PE links with, but code and runtime may not
// (bounds 46..48 KB). By default that is a typed error; with
// CEREBRASSTABLEHLO_PE_MEMORY_CHECK=link (the simulator backend, which runs
// cslc next) it is accepted with a note and cslc's link decides. Result 1
// needs at least 120 KB of buffers: a typed error in both modes.

// CHECK: error: --stablehlo-to-fabric: result 0 may not fit on one PE (46 to {{[0-9]+}} KB: 43 KB of buffers and {{[0-9]+}} KB of code and runtime at most; the PE has 48 KB, 47 KB of it before the task table)
// CHECK-SAME: CEREBRASSTABLEHLO_PE_MEMORY_CHECK=link lets cslc's link decide
// LINK: note: --stablehlo-to-fabric: result 0 needs {{[0-9]+}} to {{[0-9]+}} bytes on one PE (it links up to 48128); cslc's link decides
// LINK: error: --stablehlo-to-fabric: result 1 needs at least 121 KB on one PE (118 KB of buffers; the PE has 48 KB, 47 KB of it before the task table)
module {
  func.func @main(%a: tensor<11000xf32>, %b: tensor<10000xf32>, %c: tensor<10000xf32>) -> (tensor<f32>, tensor<10000xf32>) {
    %z = "stablehlo.constant"() <{value = dense<0.0> : tensor<f32>}> : () -> tensor<f32>
    %s = "stablehlo.reduce"(%a, %z) ({
    ^bb0(%x: tensor<f32>, %y: tensor<f32>):
      %t = "stablehlo.add"(%x, %y) : (tensor<f32>, tensor<f32>) -> tensor<f32>
      "stablehlo.return"(%t) : (tensor<f32>) -> ()
    }) {dimensions = array<i64: 0>} : (tensor<11000xf32>, tensor<f32>) -> tensor<f32>
    %d = "stablehlo.add"(%b, %c) : (tensor<10000xf32>, tensor<10000xf32>) -> tensor<10000xf32>
    return %s, %d : tensor<f32>, tensor<10000xf32>
  }
}
