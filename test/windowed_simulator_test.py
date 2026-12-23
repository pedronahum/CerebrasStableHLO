#!/usr/bin/env python3
"""Windowed ops in the generic lowering (DESIGN.md §3.4), against XLA:CPU,
on the WSE simulator.

- stablehlo.convolution: strides, padding (positive and negative), lhs and
  rhs dilation, window reversal, feature_group_count, batch_group_count,
  NCHW / NHWC / 1-D / 3-D layouts, i32.
- stablehlo.reduce_window: max / sum / min pooling, SAME padding, base and
  window dilation with a non-identity init value (the padding reads it),
  negative padding, two operands reduced together (an argmax window).

    CerebrasStableHLO/.venv/bin/python test/windowed_simulator_test.py
"""
from __future__ import annotations

import os
import sys

import numpy as np


def main() -> int:
    os.environ["CEREBRASSTABLEHLO_BACKEND"] = "simulator"
    os.environ["CEREBRASSTABLEHLO_LOWERING"] = "generic"
    import jax
    from jax import lax

    wafer = jax.devices()[0]
    if wafer.platform != "cerebrasstablehlo":
        print(f"  BAD: expected cerebrasstablehlo, got {wafer}")
        return 1
    cpu = jax.devices("cpu")[0]
    failures = 0

    def check(name, got, want, rtol):
        nonlocal failures
        got, want = np.asarray(got), np.asarray(want)
        ok = got.shape == want.shape and got.dtype == want.dtype
        if ok and np.issubdtype(want.dtype, np.floating):
            nan_same = np.array_equal(np.isnan(got), np.isnan(want))
            fin = ~np.isnan(want)
            scale = max(float(np.max(np.abs(want[fin]), initial=0.0)), 1.0)
            ok = nan_same and bool(np.all(
                np.abs(got[fin].astype(np.float64) - want[fin]) <=
                rtol * scale))
        elif ok:
            ok = np.array_equal(got, want)
        print(f"  {'OK ' if ok else 'BAD'} {name}")
        if not ok:
            print(f"      got  {got.ravel()[:16]}\n      want {want.ravel()[:16]}")
            failures += 1

    def both(fn, *args):
        got = jax.jit(fn, device=wafer)(*args)
        want = jax.jit(fn, device=cpu)(*[jax.device_put(a, cpu) for a in args])
        return got, want

    def raw(text, *args):
        outs = []
        for dev in (wafer, cpu):
            exe = dev.client.compile_and_load(text, [dev])
            res = exe.execute([jax.device_put(np.asarray(x), dev)
                               for x in args])
            outs.append([np.asarray(r) for r in res])
        return outs

    rng = np.random.default_rng(5)

    def f32(*shape):
        return rng.standard_normal(shape).astype(np.float32)

    # --- convolution --------------------------------------------------------
    print("--- convolution ---")
    nchw = ("NCHW", "OIHW", "NCHW")

    def convs(x, w, xg, wg, xb, wb, xh, wh, x1, w1, x3, w3):
        return (
            # tlaloc's ConvSmoke shape: stride (2,1), asymmetric padding,
            # rhs dilation (1,2).
            lax.conv_general_dilated(x, w, (2, 1), ((1, 0), (1, 1)),
                                     rhs_dilation=(1, 2),
                                     dimension_numbers=nchw),
            # Transposed-conv shape: lhs dilation, negative padding.
            lax.conv_general_dilated(x, w, (1, 1), ((2, -1), (1, 3)),
                                     lhs_dilation=(2, 3),
                                     dimension_numbers=nchw),
            # Grouped: 4 input features in 2 groups.
            lax.conv_general_dilated(xg, wg, (1, 2), ((1, 1), (0, 1)),
                                     feature_group_count=2,
                                     dimension_numbers=nchw),
            # Batch-grouped (the weight-gradient form).
            lax.conv_general_dilated(xb, wb, (1, 1), ((0, 0), (1, 0)),
                                     batch_group_count=2,
                                     dimension_numbers=nchw),
            # NHWC / HWIO, stride and dilation on both sides.
            lax.conv_general_dilated(xh, wh, (2, 2), ((1, 2), (0, 1)),
                                     lhs_dilation=(1, 2), rhs_dilation=(2, 1),
                                     dimension_numbers=("NHWC", "HWIO",
                                                        "NHWC")),
            # 1-D and 3-D.
            lax.conv_general_dilated(x1, w1, (1,), ((2, 2),),
                                     rhs_dilation=(2,),
                                     dimension_numbers=("NCH", "OIH", "NCH")),
            lax.conv_general_dilated(x3, w3, (1, 2, 1), ((1, 0), (0, 0),
                                                         (1, 1)),
                                     dimension_numbers=("NCDHW", "OIDHW",
                                                        "NCDHW")),
        )

    args = (f32(2, 2, 5, 4), f32(3, 2, 3, 2), f32(1, 4, 5, 4), f32(6, 2, 3, 2),
            f32(4, 2, 4, 3), f32(6, 2, 2, 2), f32(2, 5, 4, 2), f32(3, 2, 2, 3),
            f32(2, 3, 7), f32(2, 3, 3), f32(1, 2, 3, 4, 3), f32(2, 2, 2, 2, 2))
    got, want = both(convs, *args)
    for k, (g, w) in enumerate(zip(got, want, strict=True)):
        check(f"conv #{k} {np.shape(w)}", g, w, 1e-5)

    def iconv(x, w):
        return lax.conv_general_dilated(x, w, (1, 1), ((1, 1), (0, 0)),
                                        dimension_numbers=nchw)

    xi = rng.integers(-5, 6, (2, 2, 4, 4)).astype(np.int32)
    wi = rng.integers(-3, 4, (2, 2, 3, 2)).astype(np.int32)
    got, want = both(iconv, xi, wi)
    check("conv i32", got, want, 0.0)

    # window_reversal (tlaloc's conv-transpose gradient emits it; JAX does
    # not), with lhs dilation and rhs dilation.
    rev = """
func.func public @main(%x: tensor<2x3x2x4xf32>, %w: tensor<3x2x3x2xf32>,
                       %y: tensor<1x3x6x6xf32>, %v: tensor<3x2x2x2xf32>)
    -> (tensor<2x2x5x4xf32>, tensor<1x2x5x5xf32>) {
  %0 = "stablehlo.convolution"(%x, %w) <{batch_group_count = 1 : i64, dimension_numbers = #stablehlo.conv<[b, f, 0, 1]x[i, o, 0, 1]->[b, f, 0, 1]>, feature_group_count = 1 : i64, lhs_dilation = array<i64: 2, 1>, padding = dense<[[1, 3], [1, 1]]> : tensor<2x2xi64>, rhs_dilation = array<i64: 1, 2>, window_reversal = array<i1: true, true>, window_strides = array<i64: 1, 1>}> : (tensor<2x3x2x4xf32>, tensor<3x2x3x2xf32>) -> tensor<2x2x5x4xf32>
  %1 = "stablehlo.convolution"(%y, %v) <{batch_group_count = 1 : i64, dimension_numbers = #stablehlo.conv<[b, f, 0, 1]x[i, o, 0, 1]->[b, f, 0, 1]>, feature_group_count = 1 : i64, lhs_dilation = array<i64: 1, 1>, padding = dense<0> : tensor<2x2xi64>, rhs_dilation = array<i64: 1, 1>, window_reversal = array<i1: true, false>, window_strides = array<i64: 1, 1>}> : (tensor<1x3x6x6xf32>, tensor<3x2x2x2xf32>) -> tensor<1x2x5x5xf32>
  return %0, %1 : tensor<2x2x5x4xf32>, tensor<1x2x5x5xf32>
}"""
    got, want = raw(rev, f32(2, 3, 2, 4), f32(3, 2, 3, 2), f32(1, 3, 6, 6),
                    f32(3, 2, 2, 2))
    for k, (g, w) in enumerate(zip(got, want, strict=True)):
        check(f"conv window_reversal #{k}", g, w, 1e-5)

    # --- reduce_window ------------------------------------------------------
    print("\n--- reduce_window ---")

    def pools(x, xi, y):
        return (
            lax.reduce_window(x, -np.inf, lax.max, (1, 1, 2, 2), (1, 1, 2, 2),
                              "VALID"),
            lax.reduce_window(x, 0.0, lax.add, (1, 1, 3, 3), (1, 1, 2, 2),
                              ((0, 0), (0, 0), (1, 0), (1, 0))),
            lax.reduce_window(x, 0.0, lax.add, (1, 1, 3, 2), (1, 1, 1, 1),
                              "SAME"),
            # Base and window dilation; init 1.5 is read at every padded or
            # dilation-hole tap.
            lax.reduce_window(y, np.float32(1.5), lax.add, (2, 3), (1, 2),
                              ((1, 2), (0, 1)), base_dilation=(2, 1),
                              window_dilation=(1, 2)),
            # Negative padding crops.
            lax.reduce_window(y, -np.inf, lax.max, (2, 2), (1, 1),
                              ((-1, 0), (1, -2))),
            lax.reduce_window(xi, np.int32(2**31 - 1), lax.min, (2, 3),
                              (2, 1), ((0, 1), (1, 1))),
        )

    x = f32(2, 3, 6, 6)
    y = f32(5, 7)
    xi = rng.integers(-50, 50, (5, 4)).astype(np.int32)
    got, want = both(pools, x, xi, y)
    for k, (g, w) in enumerate(zip(got, want, strict=True)):
        check(f"reduce_window #{k} {np.shape(w)}", g, w, 1e-6)

    def argmax_window(v):
        idx = lax.broadcasted_iota(np.int32, v.shape, 1)

        def body(a, b):
            av, ai = a
            bv, bi = b
            take = (bv > av) | ((bv == av) & (bi < ai))
            return (lax.select(take, bv, av), lax.select(take, bi, ai))
        return lax.reduce_window((v, idx), (np.float32(-np.inf), np.int32(0)),
                                 body, (1, 3), (1, 2), ((0, 0), (1, 1)))

    got, want = both(argmax_window, f32(3, 8))
    for k, (g, w) in enumerate(zip(got, want, strict=True)):
        check(f"two-operand reduce_window #{k}", g, w, 0.0)

    print(f"\n{'ALL OK' if failures == 0 else f'{failures} FAILED'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
