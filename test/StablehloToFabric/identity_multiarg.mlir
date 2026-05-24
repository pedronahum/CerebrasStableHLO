// RUN: cerebrasstablehlo-opt --stablehlo-to-fabric %s | FileCheck %s
//
// S0: multi-arg identity. Each argument lowers to its own `fabric.dist` /
// `fabric.collect` pair, named `inN` / `outN` to mirror the argument
// position. The shapes / element types are independent per slot.

// CHECK-LABEL: fabric.program dims [11, 6]
// CHECK-NEXT:  fabric.rect shape [1, 1]
// CHECK-NEXT:    %[[A:.*]] = fabric.dist "in0" : <f32, [3]>
// CHECK-NEXT:    fabric.collect "out0", %[[A]] : <f32, [3]>
// CHECK-NEXT:    %[[B:.*]] = fabric.dist "in1" : <f32, [4, 5]>
// CHECK-NEXT:    fabric.collect "out1", %[[B]] : <f32, [4, 5]>
module {
  func.func @main(%a: tensor<3xf32>, %b: tensor<4x5xf32>)
      -> (tensor<3xf32>, tensor<4x5xf32>) {
    return %a, %b : tensor<3xf32>, tensor<4x5xf32>
  }
}
