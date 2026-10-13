// RUN: not cerebrasstablehlo-opt --allow-unregistered-dialect --stablehlo-to-fabric %s 2>&1 | FileCheck %s
//
// A chlo special function on an integer tensor is a typed error naming the
// op, not a silent miscompile.

// CHECK: 'chlo.erf' needs a float operand
module {
  func.func @main(%x: tensor<4xi32>) -> tensor<4xi32> {
    %0 = "chlo.erf"(%x) : (tensor<4xi32>) -> tensor<4xi32>
    return %0 : tensor<4xi32>
  }
}
