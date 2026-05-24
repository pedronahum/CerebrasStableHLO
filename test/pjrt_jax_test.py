#!/usr/bin/env python3
"""End-to-end JAX integration test for the CerebrasStableHLO PJRT plugin.

Unlike the other `pjrt_*_test.py` files (which exercise the C ABI directly
through ctypes), this test goes through the full JAX stack:

  JAX → StableHLO bytecode → bytecode_to_text.py → MLIR text → our parser
  → host bytecode → Execute → readback to numpy.

Run from the project's `.venv` so JAX 0.10 + jaxlib + the editable plugin
are all importable.

Each `check(...)` compares an op's output against a numpy reference. The
first failure aborts so the missing op / coverage gap is easy to spot.
"""
from __future__ import annotations

import sys

import numpy as np

import jax
import jax.numpy as jnp


def check(name: str, got, want, atol: float = 1e-5, rtol: float = 1e-5) -> None:
    g = np.asarray(got)
    w = np.asarray(want)
    if g.shape != w.shape:
        print(f"  BAD {name}: shape {g.shape} vs {w.shape}")
        sys.exit(1)
    if not np.allclose(g, w, atol=atol, rtol=rtol):
        diff = np.abs(g - w).max()
        print(f"  BAD {name}: max|diff|={diff}")
        sys.exit(1)
    print(f"  OK  {name}")


def main() -> int:
    devs = jax.devices()
    print(f"devices: {devs}")
    if not devs or devs[0].platform != "cerebrasstablehlo":
        print(f"  BAD: expected cerebrasstablehlo, got {devs}")
        return 1

    x = jnp.arange(6, dtype=jnp.float32).reshape(2, 3)
    y = jnp.arange(6, dtype=jnp.float32).reshape(2, 3) + 1
    nx = np.arange(6, dtype=np.float32).reshape(2, 3)
    ny = nx + 1

    # Elementwise / reductions
    check("add",      x + y,                      nx + ny)
    check("sub",      x - y,                      nx - ny)
    check("mul",      x * y,                      nx * ny)
    check("div",      y / (x + 1),                ny / (nx + 1))
    check("relu",     jax.nn.relu(x - 2),         np.maximum(0, nx - 2))
    check("sum",      jnp.sum(x),                 nx.sum())
    check("max",      jnp.max(x),                 nx.max())
    check("min",      jnp.min(x),                 nx.min())

    # Linear algebra
    check("matmul",   jnp.matmul(x, y.T),         nx @ ny.T)

    # JIT'd composition
    @jax.jit
    def f(a, b):
        return jnp.tanh(a @ b)
    rng = np.random.default_rng(0)
    a = jnp.array(rng.standard_normal((3, 4)).astype(np.float32))
    b = jnp.array(rng.standard_normal((4, 5)).astype(np.float32))
    check("jit(tanh(matmul))", f(a, b), np.tanh(np.asarray(a) @ np.asarray(b)))

    # Softmax — full reduce(max)+broadcast+sub+exp+reduce(sum)+broadcast+div
    def softmax(z):
        m = jnp.max(z, axis=-1, keepdims=True)
        e = jnp.exp(z - m)
        return e / jnp.sum(e, axis=-1, keepdims=True)
    z = jnp.array(rng.standard_normal((2, 5)).astype(np.float32))
    np_z = np.asarray(z)
    np_m = np_z.max(axis=-1, keepdims=True)
    np_e = np.exp(np_z - np_m)
    check("softmax", jax.jit(softmax)(z), np_e / np_e.sum(axis=-1, keepdims=True))

    # argmax / argmin — variadic reduce (paired value+index reduction in JAX)
    w = jnp.array(rng.standard_normal((4, 8)).astype(np.float32))
    np_w = np.asarray(w)
    check("argmax", jnp.argmax(w, axis=-1), np_w.argmax(axis=-1).astype(np.int32))
    check("argmin", jnp.argmin(w, axis=-1), np_w.argmin(axis=-1).astype(np.int32))

    print("ALL OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
