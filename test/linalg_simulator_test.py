#!/usr/bin/env python3
"""Linear algebra and f64 in the generic lowering (DESIGN.md §3.4), against
XLA:CPU, on the WSE simulator.

- stablehlo.cholesky: lower and upper, batched, 1x1; the unread triangle
  holds NaN (it must not be read); a matrix that is not positive definite
  (negative or zero pivot, NaN) comes out all NaN, as on XLA.
- stablehlo.triangular_solve: every combination of left_side, lower,
  transpose_a and unit_diagonal, batched; NaN in the unread triangle (and on
  the diagonal when it is unit).
- stablehlo.sort: jnp.sort / argsort / lax.sort with several operands
  (JAX's comparators use TOTALORDER), a descending FLOAT comparator, ties
  (the sort is stable), NaN and signed zeros.
- f64: computed in f32 on the device. f64 arguments, results, splat and
  dense constants, a factorization chain in f64; results agree with XLA's
  double-precision ones to f32 accuracy. An f64 constant that f32 cannot
  hold (1e300) is a typed compile error.

    CerebrasStableHLO/.venv/bin/python test/linalg_simulator_test.py
"""
from __future__ import annotations

import os
import sys

import numpy as np


def main() -> int:
    os.environ["CEREBRASSTABLEHLO_BACKEND"] = "simulator"
    os.environ["CEREBRASSTABLEHLO_LOWERING"] = "generic"
    import jax
    import jax.numpy as jnp
    from jax import lax

    wafer = jax.devices()[0]
    if wafer.platform != "cerebrasstablehlo":
        print(f"  BAD: expected cerebrasstablehlo, got {wafer}")
        return 1
    cpu = jax.devices("cpu")[0]
    failures = 0

    def raw(text, *args):
        outs = []
        for dev in (wafer, cpu):
            exe = dev.client.compile_and_load(text, [dev])
            res = exe.execute([jax.device_put(np.asarray(x), dev)
                               for x in args])
            outs.append([np.asarray(r) for r in res])
        return outs

    def check(name, got, want, rtol):
        nonlocal failures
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

    rng = np.random.default_rng(11)

    def spd(n, batch=()):
        m = rng.standard_normal(batch + (n, n)).astype(np.float32)
        return (m @ np.swapaxes(m, -1, -2) +
                n * np.eye(n, dtype=np.float32)).astype(np.float32)

    def poison(a, lower, unit):
        """NaN in the triangle (and diagonal) a solve must not read."""
        a = a.copy()
        n = a.shape[-1]
        r, c = np.indices((n, n))
        bad = (c > r) if lower else (c < r)
        if unit:
            bad |= c == r
        a[..., bad] = np.nan
        return a

    # --- cholesky -----------------------------------------------------------
    print("--- cholesky ---")
    chol = """
func.func public @main(%a: tensor<4x4xf32>, %b: tensor<2x3x3xf32>,
                       %c: tensor<1x1xf32>)
    -> (tensor<4x4xf32>, tensor<4x4xf32>, tensor<2x3x3xf32>,
        tensor<2x3x3xf32>, tensor<1x1xf32>) {
  %0 = "stablehlo.cholesky"(%a) {lower = true} : (tensor<4x4xf32>) -> tensor<4x4xf32>
  %1 = "stablehlo.cholesky"(%a) {lower = false} : (tensor<4x4xf32>) -> tensor<4x4xf32>
  %2 = "stablehlo.cholesky"(%b) {lower = true} : (tensor<2x3x3xf32>) -> tensor<2x3x3xf32>
  %3 = "stablehlo.cholesky"(%b) : (tensor<2x3x3xf32>) -> tensor<2x3x3xf32>
  %4 = "stablehlo.cholesky"(%c) {lower = true} : (tensor<1x1xf32>) -> tensor<1x1xf32>
  return %0, %1, %2, %3, %4 : tensor<4x4xf32>, tensor<4x4xf32>, tensor<2x3x3xf32>, tensor<2x3x3xf32>, tensor<1x1xf32>
}"""
    a = spd(4)
    b = spd(3, (2,))
    b[1, 1, 1] = -4.0  # not positive definite (both triangles)
    for name, args in {
        "spd": (a, b, np.array([[2.25]], np.float32)),
        "zero pivot / NaN": (np.where(np.eye(4) > 0, 0.0, a).astype(np.float32),
                             np.where(np.eye(3) > 0, np.nan, b).astype(np.float32),
                             np.array([[-1.0]], np.float32)),
    }.items():
        got, want = raw(chol, *args)
        for k, (g, w) in enumerate(zip(got, want, strict=True)):
            check(f"cholesky {name} #{k}", g, w, 2e-6)
    # The unread triangle may hold anything.
    lo = """
func.func public @main(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>)
    -> (tensor<4x4xf32>, tensor<4x4xf32>) {
  %0 = "stablehlo.cholesky"(%a) {lower = true} : (tensor<4x4xf32>) -> tensor<4x4xf32>
  %1 = "stablehlo.cholesky"(%b) {lower = false} : (tensor<4x4xf32>) -> tensor<4x4xf32>
  return %0, %1 : tensor<4x4xf32>, tensor<4x4xf32>
}"""
    got, want = raw(lo, poison(a, True, False), poison(a, False, False))
    for k, (g, w) in enumerate(zip(got, want, strict=True)):
        check(f"cholesky unread triangle NaN #{k}", g, w, 2e-6)

    # --- triangular_solve ---------------------------------------------------
    print("\n--- triangular_solve ---")
    combos = [(ls, lo_, tr, u) for ls in (True, False) for lo_ in (True, False)
              for tr in ("NO_TRANSPOSE", "TRANSPOSE", "ADJOINT")
              for u in (False, True)]
    for half in (combos[:12], combos[12:]):
        sig, body, rets, args = [], [], [], []
        for k, (ls, lo_, tr, u) in enumerate(half):
            bt = "tensor<2x4x3xf32>" if ls else "tensor<2x3x4xf32>"
            sig += [f"%a{k}: tensor<2x4x4xf32>", f"%b{k}: {bt}"]
            body.append(
                f'  %x{k} = "stablehlo.triangular_solve"(%a{k}, %b{k}) '
                f'{{left_side = {str(ls).lower()}, lower = {str(lo_).lower()}, '
                f'unit_diagonal = {str(u).lower()}, transpose_a = '
                f'#stablehlo<transpose {tr}>}} : (tensor<2x4x4xf32>, {bt}) '
                f'-> {bt}')
            rets.append((f"%x{k}", bt))
            m = (rng.standard_normal((2, 4, 4)) * 0.3 +
                 np.eye(4) * 2.0).astype(np.float32)
            args += [poison(m, lo_, u),
                     rng.standard_normal((2, 4, 3) if ls else (2, 3, 4))
                     .astype(np.float32)]
        text = ("func.func public @main(" + ", ".join(sig) + ") -> (" +
                ", ".join(t for _, t in rets) + ") {\n" + "\n".join(body) +
                "\n  return " + ", ".join(v for v, _ in rets) + " : " +
                ", ".join(t for _, t in rets) + "\n}")
        got, want = raw(text, *args)
        for (ls, lo_, tr, u), g, w in zip(half, got, want, strict=True):
            check(f"left={ls} lower={lo_} {tr} unit={u}", g, w, 1e-5)

    # --- sort ---------------------------------------------------------------
    print("\n--- sort ---")

    def sorts(x, keys, vals):
        s0 = jnp.sort(x, axis=1)
        s1 = jnp.sort(x, axis=0)
        i2 = jnp.argsort(keys, axis=-1, stable=True)
        k3, v3 = lax.sort((keys, vals), dimension=0, num_keys=1)
        return s0, s1, i2, k3, v3

    x = rng.standard_normal((5, 7)).astype(np.float32)
    x[1, 2] = np.nan
    x[3, 0] = -np.inf
    x[2, 5] = -0.0
    x[2, 6] = 0.0
    keys = rng.integers(0, 3, (4, 6)).astype(np.int32)  # many ties
    vals = rng.standard_normal((4, 6)).astype(np.float32)
    got = jax.jit(sorts, device=wafer)(x, keys, vals)
    want = jax.jit(sorts, device=cpu)(*[jax.device_put(v, cpu)
                                        for v in (x, keys, vals)])
    for k, (g, w) in enumerate(zip(got, want, strict=True)):
        g, w = np.asarray(g), np.asarray(w)
        ok = g.shape == w.shape and np.array_equal(
            g.view(np.uint32) if g.dtype == np.float32 else g,
            w.view(np.uint32) if w.dtype == np.float32 else w)
        print(f"  {'OK ' if ok else 'BAD'} jax sort #{k} (bitwise)")
        if not ok:
            print(f"      got  {g.ravel()[:16]}\n      want {w.ravel()[:16]}")
            failures += 1
    desc = """
func.func public @main(%x: tensor<3x8xf32>, %i: tensor<3x8xi32>)
    -> (tensor<3x8xf32>, tensor<3x8xi32>) {
  %s:2 = "stablehlo.sort"(%x, %i) <{dimension = 1 : i64, is_stable = true}> ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>, %c: tensor<i32>, %d: tensor<i32>):
      %g = stablehlo.compare GT, %a, %b, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %g : tensor<i1>
  }) : (tensor<3x8xf32>, tensor<3x8xi32>) -> (tensor<3x8xf32>, tensor<3x8xi32>)
  return %s#0, %s#1 : tensor<3x8xf32>, tensor<3x8xi32>
}"""
    xs = rng.integers(-2, 3, (3, 8)).astype(np.float32)
    ids = np.tile(np.arange(8, dtype=np.int32), (3, 1))
    got, want = raw(desc, xs, ids)
    for k, (g, w) in enumerate(zip(got, want, strict=True)):
        check(f"descending FLOAT comparator with ties #{k}", g, w, 0.0)

    # --- f64 computed in f32 ------------------------------------------------
    print("\n--- f64 (computed in f32) ---")
    jax.config.update("jax_enable_x64", True)  # f64 host buffers
    f64prog = """
func.func public @main(%a: tensor<3x3xf64>, %b: tensor<3x2xf64>)
    -> (tensor<3x2xf64>, tensor<3x3xf64>, tensor<f64>) {
  %h = stablehlo.constant dense<5.000000e-01> : tensor<3x3xf64>
  %at = stablehlo.transpose %a, dims = [1, 0] : (tensor<3x3xf64>) -> tensor<3x3xf64>
  %s0 = stablehlo.add %a, %at : tensor<3x3xf64>
  %s = stablehlo.multiply %s0, %h : tensor<3x3xf64>
  %l = "stablehlo.cholesky"(%s) {lower = true} : (tensor<3x3xf64>) -> tensor<3x3xf64>
  %y = "stablehlo.triangular_solve"(%l, %b) {left_side = true, lower = true, unit_diagonal = false, transpose_a = #stablehlo<transpose NO_TRANSPOSE>} : (tensor<3x3xf64>, tensor<3x2xf64>) -> tensor<3x2xf64>
  %x = "stablehlo.triangular_solve"(%l, %y) {left_side = true, lower = true, unit_diagonal = false, transpose_a = #stablehlo<transpose TRANSPOSE>} : (tensor<3x3xf64>, tensor<3x2xf64>) -> tensor<3x2xf64>
  %w = stablehlo.constant dense<[[1.5, -0.25, 2.0], [0.125, 3.0, -1.0], [0.1, 0.2, 0.3]]> : tensor<3x3xf64>
  %lw = stablehlo.multiply %l, %w : tensor<3x3xf64>
  %z = stablehlo.constant dense<0.0> : tensor<f64>
  %r = stablehlo.reduce(%lw init: %z) applies stablehlo.add across dimensions = [0, 1] : (tensor<3x3xf64>, tensor<f64>) -> tensor<f64>
  %f = stablehlo.convert %r : (tensor<f64>) -> tensor<f32>
  %g = stablehlo.convert %f : (tensor<f32>) -> tensor<f64>
  return %x, %l, %g : tensor<3x2xf64>, tensor<3x3xf64>, tensor<f64>
}"""
    a64 = spd(3).astype(np.float64)
    b64 = rng.standard_normal((3, 2))
    got, want = raw(f64prog, a64, b64)
    for k, (g, w) in enumerate(zip(got, want, strict=True)):
        check(f"f64 chain #{k}", g, w, 1e-5)

    big = """
func.func public @main(%a: tensor<2xf64>) -> tensor<2xf64> {
  %c = stablehlo.constant dense<1.0e300> : tensor<2xf64>
  %r = stablehlo.multiply %a, %c : tensor<2xf64>
  return %r : tensor<2xf64>
}"""
    try:
        wafer.client.compile_and_load(big, [wafer])
        print("  BAD f64 constant 1e300 compiled")
        failures += 1
    except Exception as e:  # noqa: BLE001 - the plugin's typed error
        ok = "outside the f32 range" in str(e)
        print(f"  {'OK ' if ok else 'BAD'} f64 constant 1e300 is a typed error")
        if not ok:
            print(f"      {str(e)[:300]}")
            failures += 1

    print(f"\n{'ALL OK' if failures == 0 else f'{failures} FAILED'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
