#!/usr/bin/env python3
"""chlo.lgamma, chlo.digamma and chlo.polygamma in the generic lowering
(DESIGN.md §3.4), against XLA:CPU, on the WSE simulator.

Inputs cover the Lanczos branch, the reflection branch (x < 0.5), negative
non-integers, the poles, ±inf and NaN; polygamma runs n = 0..4 and
non-integer / negative n (NaN).

    CerebrasStableHLO/.venv/bin/python test/special_simulator_test.py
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

    def check(name, got, want, rtol, atol):
        nonlocal failures
        got, want = np.asarray(got), np.asarray(want)
        ok = got.shape == want.shape and got.dtype == want.dtype
        if ok:
            ok = bool(np.all(np.isclose(got, want, rtol=rtol, atol=atol,
                                        equal_nan=True)))
        print(f"  {'OK ' if ok else 'BAD'} {name}")
        if not ok:
            bad = ~np.isclose(got, want, rtol=rtol, atol=atol, equal_nan=True)
            print(f"      at   {np.argwhere(bad)[:6].ravel()}")
            print(f"      got  {got[bad][:8]}\n      want {want[bad][:8]}")
            failures += 1

    def both(fn, *args):
        got = jax.jit(fn, device=wafer)(*args)
        want = jax.jit(fn, device=cpu)(*[jax.device_put(a, cpu) for a in args])
        return got, want

    x = np.array([0.5, 1.3, 2.7, 4.1, 0.9, 3.3, 1.0, 2.0, 0.1, 1e-3,
                  25.0, 120.5, -0.5, -1.25, -3.7, -2.0, 0.0, -0.0,
                  np.inf, -np.inf, np.nan, 7.25, 0.49, 0.51], np.float32)

    got, want = both(lambda v: (lax.lgamma(v), lax.digamma(v)), x)
    check("lgamma", got[0], want[0], 2e-5, 2e-5)
    check("digamma", got[1], want[1], 2e-5, 2e-5)

    xs = np.array([0.6, 1.3, 2.7, 4.1, 0.9, 3.3, 0.25, 10.0, -1.5, -2.0,
                   -0.25, np.nan], np.float32)
    ns = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 1.5, -1.0], np.float32)
    nn, xx = np.meshgrid(ns, xs, indexing="ij")
    got, want = both(lambda n, v: lax.polygamma(n, v), nn, xx)
    check("polygamma", got, want, 1e-4, 1e-4)

    # The tlaloc smoke shape: a loss and its gradient.
    def loss(v):
        return (lax.lgamma(v) * lax.digamma(v)).sum()

    xv = np.array([[0.5, 1.3, 2.7], [4.1, 0.9, 3.3]], np.float32)
    got, want = both(jax.value_and_grad(loss), xv)
    check("lgamma*digamma loss", got[0], want[0], 1e-4, 1e-4)
    check("lgamma*digamma grad", got[1], want[1], 1e-4, 1e-4)

    print(f"\n{'ALL OK' if failures == 0 else f'{failures} FAILED'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
