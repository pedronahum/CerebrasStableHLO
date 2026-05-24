// RUN: cerebrasstablehlo-opt --stablehlo-to-fabric %s | FileCheck %s
//
// Multi-op chain: `f(a, b, c) = (a + b) * c`. Each StableHLO op becomes
// its own fabric.rect — block args are dist'd into the consuming rect,
// intermediate results flow between rects as the rect's outer result
// (the composer's RouteInsertion pass turns those into fabric.routes).
// The final rect collects to host as `out0`.

// CHECK-LABEL: fabric.program dims [11, 6]
// CHECK:        %[[T:.*]] = fabric.rect shape [1, 1]
// CHECK:          %[[A:.*]] = fabric.dist "in0"
// CHECK:          %[[B:.*]] = fabric.dist "in1"
// CHECK:          %[[ADD:.*]] = fabric.kernel @add(%[[A]], %[[B]])
// CHECK:          fabric.yield %[[ADD]]
// CHECK:        fabric.rect shape [1, 1]
// CHECK:          %[[C:.*]] = fabric.dist "in2"
// CHECK:          %[[MUL:.*]] = fabric.kernel @mul(%[[T]], %[[C]])
// CHECK:          fabric.collect "out0", %[[MUL]]
module {
  func.func @main(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>,
                  %c: tensor<4x4xf32>) -> tensor<4x4xf32> {
    %0 = "stablehlo.add"(%a, %b)
        : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
    %1 = "stablehlo.multiply"(%0, %c)
        : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
    return %1 : tensor<4x4xf32>
  }
}
