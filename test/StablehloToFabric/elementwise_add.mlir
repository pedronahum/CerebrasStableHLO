// RUN: cerebrasstablehlo-opt --stablehlo-to-fabric %s | FileCheck %s
//
// S1a: a single `stablehlo.add(%a, %b)` over function args lowers to a
// 1x1 rectangle with two `fabric.dist`s + one `fabric.kernel @add` +
// one `fabric.collect`. CerebrasHLO's single-rect elementwise emitter
// (the new emitElementwiseSingle path) consumes this verbatim.

// CHECK-LABEL: fabric.program dims [11, 6]
// CHECK-NEXT:  fabric.rect shape [1, 1]
// CHECK-NEXT:    %[[A:.*]] = fabric.dist "in0" : <f32, [8]>
// CHECK-NEXT:    %[[B:.*]] = fabric.dist "in1" : <f32, [8]>
// CHECK-NEXT:    %[[C:.*]] = fabric.kernel @add(%[[A]], %[[B]])
// CHECK-NEXT:    fabric.collect "out0", %[[C]] : <f32, [8]>
module {
  func.func @main(%a: tensor<8xf32>, %b: tensor<8xf32>) -> tensor<8xf32> {
    %0 = "stablehlo.add"(%a, %b)
        : (tensor<8xf32>, tensor<8xf32>) -> tensor<8xf32>
    return %0 : tensor<8xf32>
  }
}
