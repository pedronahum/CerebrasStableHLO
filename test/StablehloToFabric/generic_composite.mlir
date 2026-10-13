// RUN: cerebrasstablehlo-opt --allow-unregistered-dialect --stablehlo-to-fabric="lowering=generic" %s | FileCheck %s
//
// stablehlo.composite (how JAX hands a plugin most chlo ops): one named
// after a chlo op the generic lowering implements becomes that op again;
// any other is replaced by the body of its decomposition function. The
// decomposition functions go away.

// CHECK-NOT:  func.func private
// CHECK:      fabric.kernel @fused
// CHECK-SAME:   csl_body = "{{.*}}// stablehlo.multiply\0A{{.*}} = (xa0[xe] * xa0[xe]);{{.*}}// stablehlo.add
// CHECK:      fabric.kernel @fused
// CHECK-SAME:   csl_body = "{{.*}}// chlo.erf\0A{{.*}} = sh_erff(xa0[xe]);
module {
  func.func @main(%x: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
    %0 = "stablehlo.composite"(%x) <{decomposition = @square.impl, name = "my.square", version = 1 : i32}> : (tensor<4xf32>) -> tensor<4xf32>
    %1 = "stablehlo.add"(%0, %x) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    %2 = "stablehlo.composite"(%x) <{decomposition = @erf.impl, name = "chlo.erf", version = 1 : i32}> : (tensor<4xf32>) -> tensor<4xf32>
    return %1, %2 : tensor<4xf32>, tensor<4xf32>
  }
  func.func private @square.impl(%a: tensor<4xf32>) -> tensor<4xf32> {
    %0 = "stablehlo.multiply"(%a, %a) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    return %0 : tensor<4xf32>
  }
  func.func private @erf.impl(%a: tensor<4xf32>) -> tensor<4xf32> {
    return %a : tensor<4xf32>
  }
}
