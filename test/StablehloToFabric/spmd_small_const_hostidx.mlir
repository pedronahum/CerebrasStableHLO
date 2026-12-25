// RUN: env CEREBRASSTABLEHLO_SPMD_RANKS=2 cerebrasstablehlo-opt --stablehlo-to-fabric="lowering=generic" %s 2>&1 | FileCheck %s
//
// Small non-splat constant hostIdxOf registration (commit 582259b):
// a small non-splat dense constant in SPMD mode is a captured host input.
// lowerOpLocal registers it in ps.captures and operandIdx, and the fix
// also registers it in hostIdxOf — without that, the SPMD metadata
// (spmd_in, built from hostIdxOf via inPlc/inGT) would default-insert
// a zero entry for the constant's host index, producing wrong placement
// metadata and wrong results.
//
// The program has one function argument (host index 0) and one small
// non-splat constant (captured as host index 1). Both are used in an
// SPMD computation forced onto 2 ranks.
//
// CHECK: captured_constants = [{idx = 1 : i64, value = dense<[1.000000e+00, 2.000000e+00, 3.000000e+00, 4.000000e+00]>
// CHECK: num_jax_inputs = 1 : i64
// CHECK: spmd_in = [{blocks = array<i64>, counts = array<i64>, dims = array<i64>, shape = array<i64: 4>, words = 1 : i64}, {blocks = array<i64>, counts = array<i64>, dims = array<i64>, shape = array<i64: 4>, words = 1 : i64}]
// CHECK-SAME: spmd_ranks = 2 : i64

module {
  func.func @main(%a: tensor<4xf32>) -> tensor<4xf32> {
    // Small non-splat constant: 4 elements, not all the same value.
    // This is captured as a host input (like a big constant) in SPMD mode.
    %c = "stablehlo.constant"() <{value = dense<[1.0, 2.0, 3.0, 4.0]> : tensor<4xf32>}> : () -> tensor<4xf32>
    %0 = "stablehlo.add"(%a, %c) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    %1 = "stablehlo.multiply"(%0, %c) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    return %1 : tensor<4xf32>
  }
}
