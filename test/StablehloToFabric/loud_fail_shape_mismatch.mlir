// RUN: not cerebrasstablehlo-opt --stablehlo-to-fabric="lowering=patterns" %s 2>&1 | FileCheck %s
// RUN: not cerebrasstablehlo-opt --stablehlo-to-fabric %s 2>&1 | FileCheck %s --check-prefix=AUTO
//
// S1a constraint: binary elementwise operands must share shape — no
// broadcasting yet. The error names the phase + the broadcasting
// limitation so the user knows whether to wait for a later phase.

// CHECK: error: --stablehlo-to-fabric (S1a): stablehlo.add operands must
// CHECK-SAME: share shape with the result (no broadcasting)
//
// The generic lowering rejects it too (StableHLO itself requires matching
// shapes); both diagnostics are reported.
// AUTO: error: --stablehlo-to-fabric: 'stablehlo.add' operand 0 shape does not match its result
// AUTO: note: the pattern lowering also rejected the program: --stablehlo-to-fabric (S1a): stablehlo.add operands must
module {
  func.func @main(%a: tensor<4xf32>, %b: tensor<3x4xf32>) -> tensor<3x4xf32> {
    %0 = "stablehlo.add"(%a, %b)
        : (tensor<4xf32>, tensor<3x4xf32>) -> tensor<3x4xf32>
    return %0 : tensor<3x4xf32>
  }
}
