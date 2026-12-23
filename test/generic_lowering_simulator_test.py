#!/usr/bin/env python3
"""The generic lowering (DESIGN.md §3.4) against JAX's CPU backend, on the
WSE simulator.

Forces `CEREBRASSTABLEHLO_LOWERING=generic` so every program below runs as
per-result CSL regions, including the special values (NaN, ±inf, ±0,
integer overflow, division by zero, out-of-range shifts) whose semantics
the region prelude implements by hand. Each case is one jitted function
with many results — one PE per result — compared with the same function
on `jax.devices("cpu")`.

    CerebrasStableHLO/.venv/bin/python test/generic_lowering_simulator_test.py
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

    def run(fn, *args):
        nonlocal failures
        got = jax.jit(fn, device=wafer)(*args)
        want = jax.jit(fn, device=cpu)(*[jax.device_put(np.asarray(a), cpu)
                                         for a in args])
        g = [np.asarray(x) for x in got]
        w = [np.asarray(x) for x in want]
        if len(g) != len(w):
            # A dropped/added output must not be hidden by a truncating zip.
            print(f"  BAD output count: wafer {len(g)} vs cpu {len(w)}")
            failures += 1
        return g, w

    failures = 0

    def check(name, got, want, ulps=0.0):
        nonlocal failures
        ok = got.shape == want.shape and got.dtype == want.dtype
        if ok and np.issubdtype(want.dtype, np.floating):
            nan_ok = np.array_equal(np.isnan(got), np.isnan(want))
            fin = ~np.isnan(want)
            if ulps == 0.0:
                # Exact: bit-for-bit, signed zeros included.
                close = np.array_equal(got[fin].view(np.uint32),
                                       want[fin].view(np.uint32))
            else:
                tol = ulps * np.spacing(np.abs(want[fin]))
                close = np.all((got[fin] == want[fin]) |
                               (np.abs(got[fin] - want[fin]) <= tol))
            ok = nan_ok and bool(close)
        elif ok:
            ok = np.array_equal(got, want)
        print(f"  {'OK ' if ok else 'BAD'} {name}")
        if not ok:
            print(f"      got  {got.ravel()[:16]}\n      want {want.ravel()[:16]}")
            failures += 1

    # --- f32 elementwise math with special values ---------------------
    x = np.array([-np.inf, -2.5, -1.0, -0.0, 0.0, 0.3, 1.0, 2.5, np.inf,
                  np.nan, 1e-30, 40.0], np.float32)
    y = np.array([2.0, -0.75, 0.0, -0.0, 3.0, np.nan, -1.0, 0.4, 2.0, 1.0,
                  -np.inf, 7.0], np.float32)

    def f32_ops(a, b):
        return (jnp.maximum(a, b), jnp.minimum(a, b), a + b, a * b, a / b,
                -a, jnp.abs(a), jnp.sign(a), jnp.floor(a), jnp.ceil(a),
                jnp.isfinite(a), a != b, a < b, a == b,
                jnp.where(a > b, a, b), lax.rem(a, b), jnp.clip(a, -1.0, 1.0),
                jnp.atan2(a, b))

    print("\n--- f32 arithmetic / logic (exact) ---")
    got, want = run(f32_ops, x, y)
    names = ["max", "min", "add", "mul", "div", "neg", "abs", "sign",
             "floor", "ceil", "isfinite", "ne", "lt", "eq", "where", "rem",
             "clip", "atan2"]
    for n, g, w in zip(names, got, want, strict=True):
        check(n, g, w, ulps=4.0 if n == "atan2" else 0.0)

    xm = np.array([-3.0, -0.7, -1e-4, 0.0, 1e-6, 0.3, 0.9, 1.7, 5.0, 12.0],
                  np.float32)

    # (log1p takes |a| directly: XLA:CPU is free to fold (|a| + 0.5) - 0.5.)
    def f32_math(a):
        pos = jnp.abs(a) + 0.5
        return (jnp.exp(a), jnp.log(pos), jnp.sqrt(pos), lax.rsqrt(pos),
                jnp.sin(a), jnp.cos(a), jnp.tan(a * 0.4), jnp.tanh(a),
                jax.nn.sigmoid(a), jnp.expm1(a), jnp.log1p(jnp.abs(a)),
                jnp.power(pos, a), jnp.arctan(a))

    print("\n--- f32 transcendentals (a few ulps) ---")
    got, want = run(f32_math, xm)
    names = ["exp", "log", "sqrt", "rsqrt", "sin", "cos", "tan", "tanh",
             "logistic", "expm1", "log1p", "pow", "atan"]
    for n, g, w in zip(names, got, want, strict=True):
        check(n, g, w, ulps=8.0)

    # --- i32 / i1 ------------------------------------------------------
    ia = np.array([0, 7, -7, 2**31 - 1, -2**31, 5, -1, 100], np.int32)
    ib = np.array([3, -2, 2, 1, -1, 0, 33, 4], np.int32)

    def int_ops(a, b):
        return (a + b, a - b, a * b, lax.div(a, b), lax.rem(a, b),
                jnp.maximum(a, b), -a, jnp.abs(a), jnp.sign(a),
                a & b, a | b, a ^ b, ~a, lax.shift_left(a, b),
                lax.shift_right_logical(a, b),
                lax.shift_right_arithmetic(a, b), a < b,
                (a > 0) & (b > 0), (a > 0) | ~(b > 0),
                a.astype(jnp.float32))

    print("\n--- i32 / i1 (exact; overflow wraps, x/0 and shifts per spec) ---")
    got, want = run(int_ops, ia, ib)
    names = ["add", "sub", "mul", "div", "rem", "max", "neg", "abs", "sign",
             "and", "or", "xor", "not", "shl", "shrl", "shra", "lt",
             "bool and", "bool or/not", "i32->f32"]
    for n, g, w in zip(names, got, want, strict=True):
        check(n, g, w)

    fc = np.array([2.9, -2.9, np.nan, 3e9, -3e9, np.inf, -0.0, 0.5],
                  np.float32)

    def converts(a):
        return (a.astype(jnp.int32), a.astype(jnp.bool_),
                a.astype(jnp.bool_).astype(jnp.float32),
                lax.bitcast_convert_type(a, jnp.int32))

    print("\n--- converts ---")
    got, want = run(converts, fc)
    for n, g, w in zip(["f32->i32", "f32->pred", "pred->f32", "bitcast"],
                       got, want, strict=True):
        check(n, g, w)

    # --- shapes, reductions, contractions --------------------------------
    rng = np.random.default_rng(0)
    t = rng.standard_normal((2, 3, 4)).astype(np.float32)
    m = rng.standard_normal((2, 4, 5)).astype(np.float32)
    s0 = np.float32(1.5)

    def shapes(a, w, s):
        io = lax.broadcasted_iota(jnp.int32, (3, 4), 1)
        return (a.sum(axis=(0, 2)), a.max(axis=1), jnp.argmax(a, axis=2),
                (a > 0).any(axis=0), (a > -2).all(),
                jnp.einsum("bij,bjk->bik", a, w),
                jnp.transpose(a, (2, 0, 1)), a[:, ::2, 1:],
                lax.pad(a, s, [(1, 0, 1), (0, -1, 0), (2, 1, 0)]),
                jnp.concatenate([a, a * 2.0], axis=1), a[::-1, :, ::-1],
                io * 2 + 1, a * s)

    print("\n--- reduce / dot_general / shape ops ---")
    got, want = run(shapes, t, m, s0)
    names = ["sum axes(0,2)", "max axis 1", "argmax", "any", "all",
             "batched dot", "transpose", "strided slice", "pad interior",
             "concatenate", "reverse", "iota", "rank-0 scalar"]
    for n, g, w in zip(names, got, want, strict=True):
        # (No a*s+b here: XLA:CPU contracts it into an FMA, the PE rounds
        # twice, and the two legitimately differ.)
        tol = {"sum axes(0,2)": 16.0, "batched dot": 16.0}.get(n, 0.0)
        check(n, g, w, ulps=tol)

    print(f"\n{'ALL OK' if failures == 0 else f'{failures} FAILED'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
