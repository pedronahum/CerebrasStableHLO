#!/usr/bin/env python3
"""Drive a JAX program through the PJRT plugin's simulator backend.

Set `CEREBRASSTABLEHLO_BACKEND=simulator` before importing JAX so the
plugin routes Compile through cerebrasstablehlo-translate + cslc, and
Execute through `simulator_run.py` inside the cs_sdk Lima VM.

This test exists alongside the host-interpreter tests (default backend)
— both targets the same Python entry, but the env var picks the lowering
path.
"""
from __future__ import annotations

import os
import sys

import numpy as np


def main() -> int:
    os.environ["CEREBRASSTABLEHLO_BACKEND"] = "simulator"
    # Import JAX AFTER the env var is set so the plugin sees it.
    import jax
    import jax.numpy as jnp

    devs = jax.devices()
    print(f"devices: {devs}")
    if not devs or devs[0].platform != "cerebrasstablehlo":
        print(f"  BAD: expected cerebrasstablehlo, got {devs}")
        return 1

    rng = np.random.default_rng(0)
    a = jnp.array(rng.standard_normal((4, 4)).astype(np.float32))
    b = jnp.array(rng.standard_normal((4, 4)).astype(np.float32))
    c = jnp.array(rng.standard_normal((4, 4)).astype(np.float32))

    # @jax.jit(lambda a, b: a + b) — should lower to fabric.kernel @add
    print("\n--- a + b through @add on simulator ---")
    @jax.jit
    def add_fn(x, y):
        return x + y
    got = add_fn(a, b)
    want = np.asarray(a) + np.asarray(b)
    if not np.allclose(np.asarray(got), want, atol=1e-6):
        print(f"  BAD: max|diff|={np.abs(np.asarray(got) - want).max()}")
        return 1
    print(f"  OK  add: max|diff|={np.abs(np.asarray(got) - want).max():.2e}")

    # @jax.jit(lambda a, b: a @ b) — should lower to fabric.kernel @gemm
    print("\n--- a @ b through @gemm on simulator ---")
    @jax.jit
    def matmul_fn(x, y):
        return x @ y
    got = matmul_fn(a, b)
    want = np.asarray(a) @ np.asarray(b)
    if not np.allclose(np.asarray(got), want, atol=1e-5):
        print(f"  BAD: max|diff|={np.abs(np.asarray(got) - want).max()}")
        return 1
    print(f"  OK  matmul: max|diff|={np.abs(np.asarray(got) - want).max():.2e}")

    # Multi-op: a @ b + c (linear layer) — should lower to a 2-rect chain
    print("\n--- (a @ b) + c through @gemm + @add chain ---")
    @jax.jit
    def linear_fn(x, y, z):
        return x @ y + z
    got = linear_fn(a, b, c)
    want = np.asarray(a) @ np.asarray(b) + np.asarray(c)
    if not np.allclose(np.asarray(got), want, atol=1e-5):
        print(f"  BAD: max|diff|={np.abs(np.asarray(got) - want).max()}")
        return 1
    print(f"  OK  linear: max|diff|={np.abs(np.asarray(got) - want).max():.2e}")

    print("\nALL OK — JAX → simulator end-to-end")
    return 0


if __name__ == "__main__":
    sys.exit(main())
