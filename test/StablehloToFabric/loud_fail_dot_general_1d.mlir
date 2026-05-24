// RUN: not cerebrasstablehlo-opt --stablehlo-to-fabric %s 2>&1 | FileCheck %s
//
// S1b only handles the standard 2-D matmul shape — anything else
// (1-D dot product, batched matmul, transposed contraction) is a
// loud-fail. JAX produces this 1-D shape for `jnp.dot(v1, v2)`; until
// S2 lifts the contraction restriction it has to wait.

// CHECK: error: --stablehlo-to-fabric (S1b): dot_general must be a standard 2-D matmul
module {
  func.func @main(%a: tensor<8xf32>, %b: tensor<8xf32>) -> tensor<f32> {
    %0 = "stablehlo.dot_general"(%a, %b)
        <{dot_dimension_numbers = {lhs_contracting_dimensions = [0],
                                    rhs_contracting_dimensions = [0]}}>
        : (tensor<8xf32>, tensor<8xf32>) -> tensor<f32>
    return %0 : tensor<f32>
  }
}
