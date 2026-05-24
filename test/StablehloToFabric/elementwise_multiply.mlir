// RUN: cerebrasstablehlo-opt --stablehlo-to-fabric %s | FileCheck %s
//
// S1a coverage for stablehlo.multiply. Same lowering shape as @add — one
// dist + dist + kernel + collect. stablehlo.multiply maps to @mul (the
// composer's short name — see CerebrasHLO Fabric pass allow-list).

// CHECK: fabric.kernel @mul
module {
  func.func @main(%a: tensor<3x4xf32>, %b: tensor<3x4xf32>) -> tensor<3x4xf32> {
    %0 = "stablehlo.multiply"(%a, %b)
        : (tensor<3x4xf32>, tensor<3x4xf32>) -> tensor<3x4xf32>
    return %0 : tensor<3x4xf32>
  }
}
