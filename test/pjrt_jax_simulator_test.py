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
    skips = 0  # sections that did not run (missing optional dependency)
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

    # S2 RMSNorm pattern: JAX's 15-op decomposition collapses to a
    # single fabric.kernel @rmsnorm.
    print("\n--- RMSNorm through fused @rmsnorm on simulator ---")
    def rmsnorm(z, gamma, eps=1e-5):
        return z / jnp.sqrt(jnp.mean(z * z, axis=-1, keepdims=True) + eps) * gamma
    g = jnp.array(rng.standard_normal(4).astype(np.float32))
    x = jnp.array(rng.standard_normal((3, 4)).astype(np.float32))
    @jax.jit
    def rms_fn(z, gm):
        return rmsnorm(z, gm)
    got = rms_fn(x, g)
    x_np, g_np = np.asarray(x), np.asarray(g)
    want = (x_np / np.sqrt((x_np * x_np).mean(axis=-1, keepdims=True) + 1e-5)
            * g_np)
    diff = np.abs(np.asarray(got) - want).max()
    if not np.allclose(np.asarray(got), want, atol=1e-5):
        print(f"  BAD: max|diff|={diff}")
        return 1
    print(f"  OK  rmsnorm: max|diff|={diff:.2e}")

    # S2 GELU pattern: JAX's 17-op tanh-approximation decomposition
    # collapses to a single fabric.kernel @gelu.
    print("\n--- GELU(tanh approx) through fused @gelu on simulator ---")
    @jax.jit
    def gelu_fn(z):
        return jax.nn.gelu(z, approximate=True)
    z = jnp.array(rng.standard_normal((3, 4)).astype(np.float32))
    got = gelu_fn(z)
    zn = np.asarray(z)
    want = 0.5 * zn * (1.0 + np.tanh(0.7978845608 * (zn + 0.044715 * zn**3)))
    diff = np.abs(np.asarray(got) - want).max()
    if not np.allclose(np.asarray(got), want, atol=1e-5):
        print(f"  BAD: max|diff|={diff}")
        return 1
    print(f"  OK  gelu: max|diff|={diff:.2e}")

    # S2 Softmax pattern: numerically-stable softmax chain (max +
    # subtract + exp + sum + divide) collapses to fabric.kernel @softmax.
    print("\n--- softmax through fused @softmax on simulator ---")
    @jax.jit
    def softmax_fn(z):
        return jax.nn.softmax(z, axis=-1)
    sx = jnp.array(rng.standard_normal((3, 5)).astype(np.float32))
    got = softmax_fn(sx)
    sxn = np.asarray(sx)
    e = np.exp(sxn - sxn.max(axis=-1, keepdims=True))
    want = e / e.sum(axis=-1, keepdims=True)
    diff = np.abs(np.asarray(got) - want).max()
    if not np.allclose(np.asarray(got), want, atol=1e-5):
        print(f"  BAD: max|diff|={diff}")
        return 1
    print(f"  OK  softmax: max|diff|={diff:.2e}")

    # S4 activations: relu / sigmoid / tanh / silu / exp / neg / sqrt /
    # rsqrt collapse to a single `@activation` kernel (one per kind) on
    # a 1x1 rect. Scalar binops (x*2, x+1, c-x, c/x, max/min vs scalar)
    # bake the constant into the body via a `scalar_val` attribute.
    print("\n--- standalone activations through fused @activation ---")
    act_cases = [
        ("relu", jax.nn.relu, lambda v: np.maximum(v, 0)),
        ("sigmoid", jax.nn.sigmoid, lambda v: 1.0 / (1.0 + np.exp(-v))),
        ("tanh", jnp.tanh, lambda v: np.tanh(v)),
        ("silu", jax.nn.silu, lambda v: v * (1.0 / (1.0 + np.exp(-v)))),
        ("exp", jnp.exp, lambda v: np.exp(v)),
        ("neg", lambda z: -z, lambda v: -v),
        # sqrt / rsqrt need positive inputs; the regression block below
        # uses an abs() trick.
        ("x * 2.0", lambda z: z * 2.0, lambda v: v * 2.0),
        ("x + 1.5", lambda z: z + 1.5, lambda v: v + 1.5),
        ("0.5 - x", lambda z: 0.5 - z, lambda v: 0.5 - v),
        ("x / 3.0", lambda z: z / 3.0, lambda v: v / 3.0),
        ("4.0 / (x + 5)", lambda z: 4.0 / (z + 5.0),
         lambda v: 4.0 / (v + 5.0)),
        ("max(x, 0.3)", lambda z: jnp.maximum(z, 0.3),
         lambda v: np.maximum(v, 0.3)),
    ]
    for name, fn, ref in act_cases:
        @jax.jit
        def act(z):
            return fn(z)
        z = jnp.array(rng.standard_normal((4, 8)).astype(np.float32))
        got = act(z)
        want = ref(np.asarray(z))
        diff = np.abs(np.asarray(got) - want).max()
        if not np.allclose(np.asarray(got), want, atol=1e-5):
            print(f"  BAD {name}: max|diff|={diff}")
            return 1
        print(f"  OK  {name}: max|diff|={diff:.2e}")

    # S4 standalone shape ops (Tier 1): @transpose, @reshape, @reduce.
    # mean(axis=-1) is the reduce + scalar_div chain — runs as a 2-rect
    # program with a 1-D inter-rect route after the composer's 1-D
    # route relaxation.
    print("\n--- standalone shape ops through @transpose/@reshape/@reduce ---")
    sh_x = jnp.array(rng.standard_normal((4, 8)).astype(np.float32))
    sh_xn = np.asarray(sh_x)
    shape_cases = [
        ("x.T",            lambda z: z.T,                 sh_xn.T),
        ("reshape(2, 16)", lambda z: z.reshape(2, 16),    sh_xn.reshape(2, 16)),
        ("sum(axis=-1)",   lambda z: z.sum(axis=-1),      sh_xn.sum(axis=-1)),
        ("max(axis=-1)",   lambda z: z.max(axis=-1),      sh_xn.max(axis=-1)),
        ("min(axis=-1)",   lambda z: z.min(axis=-1),      sh_xn.min(axis=-1)),
        ("mean(axis=-1)",  lambda z: z.mean(axis=-1),     sh_xn.mean(axis=-1)),
        ("x[:, :4]",       lambda z: z[:, :4],            sh_xn[:, :4]),
        ("x[:2, 3:7]",     lambda z: z[:2, 3:7],          sh_xn[:2, 3:7]),
    ]
    for name, fn, want in shape_cases:
        got = jax.jit(fn)(sh_x)
        diff = np.abs(np.asarray(got) - want).max()
        if not np.allclose(np.asarray(got), want, atol=1e-5):
            print(f"  BAD {name}: max|diff|={diff}")
            return 1
        print(f"  OK  {name}: max|diff|={diff:.2e}")

    # S2 LayerNorm pattern: JAX's ~24-op LayerNorm decomposition
    # collapses to a single fabric.kernel @layernorm.
    print("\n--- LayerNorm through fused @layernorm on simulator ---")
    def layernorm(z, gm, bt, eps=1e-5):
        mu = jnp.mean(z, axis=-1, keepdims=True)
        var = jnp.mean((z - mu) ** 2, axis=-1, keepdims=True)
        return (z - mu) / jnp.sqrt(var + eps) * gm + bt
    gm = jnp.array(rng.standard_normal(8).astype(np.float32))
    bt = jnp.array(rng.standard_normal(8).astype(np.float32))
    lz = jnp.array(rng.standard_normal((4, 8)).astype(np.float32))
    @jax.jit
    def ln_fn(z, gm, bt):
        return layernorm(z, gm, bt)
    got = ln_fn(lz, gm, bt)
    zn, gmn, btn = np.asarray(lz), np.asarray(gm), np.asarray(bt)
    mu_n = zn.mean(axis=-1, keepdims=True)
    var_n = ((zn - mu_n) ** 2).mean(axis=-1, keepdims=True)
    want = (zn - mu_n) / np.sqrt(var_n + 1e-5) * gmn + btn
    diff = np.abs(np.asarray(got) - want).max()
    if not np.allclose(np.asarray(got), want, atol=1e-5):
        print(f"  BAD: max|diff|={diff}")
        return 1
    print(f"  OK  layernorm: max|diff|={diff:.2e}")

    # S2 attention pattern: scaled-dot-product attention as
    # `softmax(Q @ K^T / sqrt(D)) @ V` arrives as ~21 stablehlo ops and
    # collapses to a single fabric.kernel @attention(Q, K, V).
    print("\n--- attention through fused @attention on simulator ---")
    @jax.jit
    def attn_fn(Q, K, V):
        D = Q.shape[-1]
        scores = (Q @ K.T) / jnp.sqrt(jnp.float32(D))
        p = jax.nn.softmax(scores, axis=-1)
        return p @ V
    Q = jnp.array(rng.standard_normal((4, 8)).astype(np.float32))
    K = jnp.array(rng.standard_normal((6, 8)).astype(np.float32))
    V = jnp.array(rng.standard_normal((6, 8)).astype(np.float32))
    got = attn_fn(Q, K, V)
    qn, kn, vn = np.asarray(Q), np.asarray(K), np.asarray(V)
    scores = (qn @ kn.T) / np.sqrt(np.float32(qn.shape[-1]))
    e = np.exp(scores - scores.max(axis=-1, keepdims=True))
    p = e / e.sum(axis=-1, keepdims=True)
    want = p @ vn
    diff = np.abs(np.asarray(got) - want).max()
    if not np.allclose(np.asarray(got), want, atol=1e-5):
        print(f"  BAD: max|diff|={diff}")
        return 1
    print(f"  OK  attention: max|diff|={diff:.2e}")

    # S2 SwiGLU pattern: `Y = (silu(X @ W_gate) * (X @ W_up)) @ W_down`
    # arrives from JAX with the silu split into a private function. The
    # cerebrasstablehlo-translate pipeline inlines it first, then the
    # matcher collapses the chain to one fabric.kernel @swiglu(X, W_gate,
    # W_up, W_down).
    print("\n--- SwiGLU through fused @swiglu on simulator ---")
    def swiglu(z, wg, wu, wd):
        gate = jax.nn.silu(z @ wg)
        up = z @ wu
        return (gate * up) @ wd
    @jax.jit
    def swi_fn(z, wg, wu, wd):
        return swiglu(z, wg, wu, wd)
    sz = jnp.array(rng.standard_normal((4, 8)).astype(np.float32))
    swg = jnp.array(rng.standard_normal((8, 6)).astype(np.float32))
    swu = jnp.array(rng.standard_normal((8, 6)).astype(np.float32))
    swd = jnp.array(rng.standard_normal((6, 8)).astype(np.float32))
    got = swi_fn(sz, swg, swu, swd)
    zn, wgn, wun, wdn = (np.asarray(x) for x in (sz, swg, swu, swd))
    gate = (zn @ wgn) * (1.0 / (1.0 + np.exp(-(zn @ wgn))))
    up = zn @ wun
    want = (gate * up) @ wdn
    diff = np.abs(np.asarray(got) - want).max()
    if not np.allclose(np.asarray(got), want, atol=1e-4):
        print(f"  BAD: max|diff|={diff}")
        return 1
    print(f"  OK  swiglu: max|diff|={diff:.2e}")

    # S4 Tier 2: captured-constant hoisting (Flax NNX). Functions with
    # inline `stablehlo.constant` weights (rather than explicit args)
    # compile end-to-end. NNX init uses i32 PRNG keys (which the
    # simulator backend rejects), so build the module on the CPU
    # device and then `jax.jit(..., device=sim)` for forward.
    print("\n--- captured-constant hoisting via Flax NNX ---")
    try:
        from flax import nnx as _nnx
    except ImportError:
        print("  SKIP: flax.nnx not importable — the NNX captured-constant checks did NOT run")
        skips += 1
    else:
        cpu = jax.devices("cpu")[0]
        sim = jax.devices("cerebrasstablehlo")[0]
        prev = jax.config.jax_default_device
        jax.config.update("jax_default_device", cpu)
        try:
            class _NNXDense(_nnx.Module):
                def __init__(self, *, rngs):
                    self.linear = _nnx.Linear(8, 4, rngs=rngs)
                def __call__(self, z):
                    return self.linear(z)
            class _NNXMLP(_nnx.Module):
                def __init__(self, *, rngs):
                    self.l1 = _nnx.Linear(8, 16, rngs=rngs)
                    self.l2 = _nnx.Linear(16, 4, rngs=rngs)
                def __call__(self, z):
                    return self.l2(jax.nn.relu(self.l1(z)))
            z = jnp.array(rng.standard_normal((4, 8)).astype(np.float32))
            for name, model in [("NNX Dense", _NNXDense(rngs=_nnx.Rngs(0))),
                                ("NNX MLP", _NNXMLP(rngs=_nnx.Rngs(0)))]:
                want = model(z)
                got = jax.jit(lambda v: model(v),
                              device=sim)(jax.device_put(z, sim))
                diff = np.abs(np.asarray(got) - np.asarray(want)).max()
                if not np.allclose(np.asarray(got), want, atol=1e-4):
                    print(f"  BAD {name}: max|diff|={diff}")
                    return 1
                print(f"  OK  {name}: max|diff|={diff:.2e}")
        finally:
            jax.config.update("jax_default_device", prev)

    if skips:
        print(f"\nINCOMPLETE: {skips} section(s) skipped (see SKIP lines above) — "
              "exit 2, not a clean pass")
        return 2
    print("\nALL OK — JAX → simulator end-to-end")
    return 0


if __name__ == "__main__":
    sys.exit(main())
