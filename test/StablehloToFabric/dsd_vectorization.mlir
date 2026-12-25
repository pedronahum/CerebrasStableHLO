// RUN: CEREBRASSTABLEHLO_VECTOR_DSD=1 cerebrasstablehlo-opt --stablehlo-to-fabric="lowering=generic" %s | FileCheck %s --check-prefix=DSD
// RUN: cerebrasstablehlo-opt --stablehlo-to-fabric="lowering=generic" %s | FileCheck %s --check-prefix=SCALAR
//
// DSD vectorization PoC (Item 10, commit 81f7a64): when
// CEREBRASSTABLEHLO_VECTOR_DSD=1, contiguous f32 elementwise binary ops
// (add/multiply) on same-size plain arrays emit one DSD intrinsic
// (@fadds/@fmuls) instead of a scalar loop. Without the env var, the
// scalar loop is used. CSL has @fadds/@fmuls but NOT @fsubs/@fdivs.
// Forced through lowering=generic since the pattern lowering owns simple
// add/multiply via hand-tuned kernels.

// DSD checks: @get_dsd(mem1d_dsd appears and @fadds( is called
// DSD-DAG: @get_dsd(mem1d_dsd
// DSD-DAG: @fadds(

// SCALAR checks: @range( loop is used, no DSD intrinsics
// SCALAR-DAG: @range(
// SCALAR-NOT: @get_dsd(mem1d_dsd
// SCALAR-NOT: @fadds(

module {
  func.func @main(%a: tensor<8xf32>, %b: tensor<8xf32>) -> tensor<8xf32> {
    %0 = "stablehlo.add"(%a, %b) : (tensor<8xf32>, tensor<8xf32>) -> tensor<8xf32>
    return %0 : tensor<8xf32>
  }
}
