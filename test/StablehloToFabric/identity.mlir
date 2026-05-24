// RUN: cerebrasstablehlo-opt --stablehlo-to-fabric %s | FileCheck %s
//
// S0: single-arg, single-result identity. The pass turns the entire
// module into a `fabric.program dims [W, H]` with one [1,1] rectangle
// containing a `fabric.dist` → `fabric.collect` pair (no kernel — the
// rectangle does nothing on-device for an identity).

// CHECK-LABEL: fabric.program dims [11, 6]
// CHECK-NEXT:  fabric.rect shape [1, 1]
// CHECK-NEXT:    fabric.dist "in0" : <f32, [8]>
// CHECK-NEXT:    fabric.collect "out0", %0 : <f32, [8]>
module {
  func.func @main(%arg0: tensor<8xf32>) -> tensor<8xf32> {
    return %arg0 : tensor<8xf32>
  }
}
