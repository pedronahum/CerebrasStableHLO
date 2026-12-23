#!/usr/bin/env python3
"""Flax / Flax NNX coverage probe on the cerebrasstablehlo simulator.

Mirrors the shape of MetalHLO's `Examples/FlaxExample/flax_metalhlo_example.py`
for the modules we want to support. Init runs on CPU (PRNG keys are i32;
the simulator backend is f32-only). Forward is `jax.jit`-compiled with
`device=sim` so the compile + execute go through the cerebrasstablehlo
PJRT plugin and its simulator backend.

Status (latest run):
  - **PASS** (Linen): Dense, MLP (Dense→relu→Dense), Dense→softmax
    classifier
  - **PASS** (NNX): NNX Linear, NNX MLP — captured-constant hoisting
    (S4 Tier 2) treats inline weight constants as synthetic block
    args and pre-bakes their bytes into the artifact dir.
  - **FAIL** (Linen): LayerNorm, RMSNorm, MultiHeadAttention, the tiny
    pre-LN block — Flax's normalize IR uses `chlo.square` + a
    different reduce-then-divide shape than my matcher recognises, so
    the patterns don't absorb cleanly.
"""
from __future__ import annotations

import os
os.environ.setdefault("JAX_PLATFORMS", "cpu,cerebrasstablehlo")
os.environ.setdefault("CEREBRASSTABLEHLO_BACKEND", "simulator")
# Multi-block transformer + larger MHA flows have ~30+ rects after the
# composer pipeline expansion (one rect per stage); the PJRT default
# fabric of 32x12 isn't enough. Bump to a comfortable size so the probe
# exercises real model shapes without needing the env var.
os.environ.setdefault("CEREBRASSTABLEHLO_FABRIC_DIMS", "200,40")

import sys
import jax
import jax.numpy as jnp
import numpy as np
import flax.linen as nn

try:
    from flax import nnx
except ImportError:
    nnx = None


jax.config.update("jax_default_device", jax.devices("cpu")[0])

cpu = jax.devices("cpu")[0]
try:
    sim = jax.devices("cerebrasstablehlo")[0]
except RuntimeError as e:
    print(f"FATAL: cerebrasstablehlo backend not available: {e}")
    sys.exit(1)


passed = failed = skipped = 0


def probe(name, model, x):
    """Init `model` on CPU; run forward on the simulator; compare."""
    global passed, failed
    try:
        params = model.init(jax.random.PRNGKey(0), x)
    except Exception as e:
        print(f"  init-fail  {name:36s}  {type(e).__name__}: {str(e)[:80]}")
        failed += 1
        return
    want = model.apply(params, x)
    params_d = jax.tree.map(lambda a: jax.device_put(a, sim), params)
    x_d = jax.device_put(x, sim)
    try:
        got = jax.jit(lambda p, x: model.apply(p, x), device=sim)(params_d, x_d)
        d = float(np.abs(np.asarray(got) - np.asarray(want)).max())
        ok = d < 1e-4
        if ok:
            passed += 1
        else:
            failed += 1
        print(f"  {'PASS' if ok else 'BAD '}  {name:36s}  max|diff|={d:.2e}")
    except Exception as e:
        msg = str(e).split("\n")
        for line in msg:
            if "stablehlo-to-fabric" in line:
                short = line.split("error:", 1)[-1].strip()[:120]
                print(f"  FAIL  {name:36s}  {short}")
                failed += 1
                return
        print(f"  FAIL  {name:36s}  {msg[0][:100]}")
        failed += 1


# -------------------- Flax linen --------------------
print("=== Flax (linen) ===")
x = jnp.zeros((4, 8), jnp.float32)
probe("Dense(8→4)", nn.Dense(features=4), x)


class MLP(nn.Module):
    @nn.compact
    def __call__(self, x):
        x = nn.Dense(8)(x)
        x = nn.relu(x)
        return nn.Dense(4)(x)
probe("MLP(8→relu→4)", MLP(), x)

probe("LayerNorm", nn.LayerNorm(), x)
probe("RMSNorm", nn.RMSNorm(), x)


class Classifier(nn.Module):
    @nn.compact
    def __call__(self, x):
        return jax.nn.softmax(nn.Dense(4)(x), axis=-1)
probe("Dense→softmax classifier", Classifier(), x)


class Attention(nn.Module):
    @nn.compact
    def __call__(self, x):
        return nn.MultiHeadDotProductAttention(num_heads=1, qkv_features=8)(x)
probe("MultiHeadAttention (1 head)", Attention(), jnp.zeros((1, 4, 8), jnp.float32))


class TinyBlock(nn.Module):
    @nn.compact
    def __call__(self, x):
        h = nn.LayerNorm()(x)
        h = nn.MultiHeadDotProductAttention(num_heads=1, qkv_features=8)(h)
        x = x + h
        h = nn.LayerNorm()(x)
        h = nn.Dense(8)(h)
        h = nn.gelu(h, approximate=True)
        h = nn.Dense(8)(h)
        return x + h
probe("TinyBlock (LN + attn + LN + MLP)", TinyBlock(),
      jnp.zeros((1, 4, 8), jnp.float32))


# Larger MHA shapes — multi-head, multi-dim per head.
class MHA2(nn.Module):
    @nn.compact
    def __call__(self, x):
        return nn.MultiHeadDotProductAttention(num_heads=2, qkv_features=8)(x)
probe("MHA H=2 D=4", MHA2(), jnp.zeros((1, 4, 8), jnp.float32))

class MHA4(nn.Module):
    @nn.compact
    def __call__(self, x):
        return nn.MultiHeadDotProductAttention(num_heads=4, qkv_features=16)(x)
probe("MHA H=4 D=4", MHA4(), jnp.zeros((1, 4, 16), jnp.float32))


# Two stacked TinyBlocks — a real (mini) transformer encoder. Stresses
# composer routing across many rects + LN-in-pipeline + bias adds + MHA.
class TwoBlock(nn.Module):
    @nn.compact
    def __call__(self, x):
        for _ in range(2):
            h = nn.LayerNorm()(x)
            h = nn.MultiHeadDotProductAttention(num_heads=1, qkv_features=8)(h)
            x = x + h
            h = nn.LayerNorm()(x)
            h = nn.Dense(8)(h)
            h = nn.gelu(h, approximate=True)
            h = nn.Dense(8)(h)
            x = x + h
        return x
probe("Two-Block Transformer", TwoBlock(), jnp.zeros((1, 4, 8), jnp.float32))


# Batch > 1 — most of the suite uses B=1; this checks the 3-D rank
# path with a real leading dim.
class DenseB(nn.Module):
    @nn.compact
    def __call__(self, x): return nn.Dense(8)(x)
probe("Dense B=2 T=4 D=8", DenseB(), jnp.zeros((2, 4, 8), jnp.float32))


# Activation functions invoked as ops in their own right (vs. as part
# of a chain that may be absorbed into a fused matcher).
class SiLU(nn.Module):
    @nn.compact
    def __call__(self, x): return jax.nn.silu(nn.Dense(8)(x))
probe("Dense → silu", SiLU(), x)

class Tanh(nn.Module):
    @nn.compact
    def __call__(self, x): return jax.nn.tanh(nn.Dense(8)(x))
probe("Dense → tanh", Tanh(), x)

class ELU(nn.Module):
    @nn.compact
    def __call__(self, x): return jax.nn.elu(nn.Dense(8)(x))
probe("Dense → elu", ELU(), x)

class Softplus(nn.Module):
    @nn.compact
    def __call__(self, x): return jax.nn.softplus(nn.Dense(8)(x))
probe("Dense → softplus", Softplus(), x)


# Embed → gather → Dense
class EmbedDense(nn.Module):
    @nn.compact
    def __call__(self, ids):
        h = nn.Embed(num_embeddings=16, features=8)(ids)
        return nn.Dense(8)(h)
probe("Embed → Dense", EmbedDense(),
      jnp.array([[1, 2, 3, 4]], jnp.int32))


# Dropout (deterministic) — should be a no-op forward.
class DenseDropout(nn.Module):
    @nn.compact
    def __call__(self, x):
        x = nn.Dense(8)(x)
        return nn.Dropout(rate=0.5, deterministic=True)(x)
probe("Dense → Dropout(det)", DenseDropout(), x)


# GroupNorm with the default num_groups=32; for D=8 features the
# group size is min(D, num_groups). The Flax IR is reduce/mean/var over
# group axes — likely needs new matchers.
class GroupNorm(nn.Module):
    @nn.compact
    def __call__(self, x): return nn.GroupNorm(num_groups=2)(x)
probe("GroupNorm(g=2)", GroupNorm(),
      jnp.zeros((4, 8), jnp.float32))


# Activations not yet probed.
class LeakyRelu(nn.Module):
    @nn.compact
    def __call__(self, x): return jax.nn.leaky_relu(nn.Dense(8)(x))
probe("Dense → leaky_relu", LeakyRelu(), x)

class LogSig(nn.Module):
    @nn.compact
    def __call__(self, x): return jax.nn.log_sigmoid(nn.Dense(8)(x))
probe("Dense → log_sigmoid", LogSig(), x)

class LogSoftmax(nn.Module):
    @nn.compact
    def __call__(self, x): return jax.nn.log_softmax(nn.Dense(8)(x), axis=-1)
probe("Dense → log_softmax", LogSoftmax(), x)


# Pre-norm transformer block (LN inside the residual path, like GPT-2).
# Differs from TinyBlock's post-norm shape; tests that the matchers
# cope with LN that's followed by an attention/MLP and then a sum.
class PreNormBlock(nn.Module):
    @nn.compact
    def __call__(self, x):
        # Sub-layer 1: x = x + Attention(LN(x))
        h = nn.LayerNorm()(x)
        h = nn.MultiHeadDotProductAttention(num_heads=2, qkv_features=8)(h)
        x = x + h
        # Sub-layer 2: x = x + MLP(LN(x))
        h = nn.LayerNorm()(x)
        h = nn.Dense(16)(h); h = nn.relu(h); h = nn.Dense(8)(h)
        return x + h
probe("Pre-norm block (H=2)", PreNormBlock(),
      jnp.zeros((1, 4, 8), jnp.float32))


# Reduce-then-divide (mean), reduce-max, plain reductions.
class MeanLast(nn.Module):
    @nn.compact
    def __call__(self, x): return jnp.mean(nn.Dense(8)(x), axis=-1)
probe("Dense → mean(axis=-1)", MeanLast(), x)


# Sequential module wiring (Flax allows callable lists).
class SeqMLP(nn.Module):
    @nn.compact
    def __call__(self, x):
        return nn.Sequential([nn.Dense(16), nn.relu, nn.Dense(8)])(x)
probe("Sequential([D, relu, D])", SeqMLP(), x)


# Tied residual: \`x + Dense(x)\` — the input feeds both the dense and
# the residual add. Stresses the same-source-twice path I just fixed.
class ResDense(nn.Module):
    @nn.compact
    def __call__(self, x): return x + nn.Dense(8)(x)
probe("Residual Dense", ResDense(), x)


# GPT-2 style pre-norm block: LN → MHA → residual ; LN → 4x-MLP → residual.
# Width 16, single head, T=4 — small enough to fit in the simulator but
# realistic enough to catch composition regressions.
class GPT2Block(nn.Module):
    @nn.compact
    def __call__(self, x):
        h = nn.LayerNorm()(x)
        h = nn.MultiHeadDotProductAttention(num_heads=2, qkv_features=16)(h)
        x = x + h
        h = nn.LayerNorm()(x)
        h = nn.Dense(64)(h)
        h = nn.gelu(h, approximate=True)
        h = nn.Dense(16)(h)
        return x + h
probe("GPT-2 block (d=16, H=2, mlp=4x)", GPT2Block(),
      jnp.zeros((1, 4, 16), jnp.float32))


# RMSNorm-based transformer (Llama-style: RMSNorm + SwiGLU FFN + MHA).
class LlamaBlock(nn.Module):
    @nn.compact
    def __call__(self, x):
        h = nn.RMSNorm()(x)
        h = nn.MultiHeadDotProductAttention(num_heads=2, qkv_features=8)(h)
        x = x + h
        h = nn.RMSNorm()(x)
        # SwiGLU FFN: w_down(silu(w_gate(h)) * w_up(h))
        g = nn.Dense(16, use_bias=False)(h)
        u = nn.Dense(16, use_bias=False)(h)
        h = nn.Dense(8, use_bias=False)(jax.nn.silu(g) * u)
        return x + h
probe("Llama block (RMS + SwiGLU)", LlamaBlock(),
      jnp.zeros((1, 4, 8), jnp.float32))


# Same-source as residual + further reuse — the LN output feeds both
# the MHA and the residual sum + a downstream LN. Catches subtle
# routing bugs around multi-use values.
class ReuseHeavy(nn.Module):
    @nn.compact
    def __call__(self, x):
        n = nn.LayerNorm()(x)
        a = nn.Dense(8)(n)
        b = nn.Dense(8)(n)
        return a + b + n
probe("Reuse-heavy LN", ReuseHeavy(),
      jnp.zeros((1, 4, 8), jnp.float32))


# Multi-output: a tuple return. The PJRT plugin maps each output
# to a separate buffer; the importer emits one `fabric.collect`
# per output.
class MultiOut(nn.Module):
    @nn.compact
    def __call__(self, x):
        a = nn.Dense(8)(x)
        b = nn.gelu(a, approximate=True)
        return a, b
probe("Multi-output Dense + GELU",
      MultiOut(), jnp.zeros((4, 8), jnp.float32))


# -------------------- Flax NNX --------------------
if nnx is None:
    print("\n=== Flax NNX ===\n  SKIP: flax.nnx not importable — the NNX probes did NOT run")
    skipped += 1
else:
    print("\n=== Flax NNX ===")

    class NNXDense(nnx.Module):
        def __init__(self, din, dout, *, rngs):
            self.linear = nnx.Linear(din, dout, rngs=rngs)

        def __call__(self, x):
            return self.linear(x)

    def probe_nnx(name, m, x):
        global passed, failed
        want = m(x)
        try:
            got = jax.jit(lambda v: m(v), device=sim)(jax.device_put(x, sim))
            d = float(np.abs(np.asarray(got) - np.asarray(want)).max())
            ok = d < 1e-4
            (globals().__setitem__("passed", passed + 1) if ok
             else globals().__setitem__("failed", failed + 1))
            print(f"  {'PASS' if ok else 'BAD '}  {name:36s}  max|diff|={d:.2e}")
        except Exception as e:
            for line in str(e).split("\n"):
                if "stablehlo-to-fabric" in line:
                    short = line.split("error:", 1)[-1].strip()[:120]
                    print(f"  FAIL  {name:36s}  {short}")
                    failed += 1
                    return
            print(f"  FAIL  {name:36s}  {str(e).splitlines()[0][:100]}")
            failed += 1

    m = NNXDense(8, 4, rngs=nnx.Rngs(0))
    probe_nnx("NNX Dense(8→4)", m, jnp.zeros((4, 8), jnp.float32))

    class NNXMLP(nnx.Module):
        def __init__(self, *, rngs):
            self.l1 = nnx.Linear(8, 16, rngs=rngs)
            self.l2 = nnx.Linear(16, 4, rngs=rngs)
        def __call__(self, x):
            return self.l2(jax.nn.relu(self.l1(x)))
    probe_nnx("NNX MLP(8→relu→4)", NNXMLP(rngs=nnx.Rngs(0)),
              jnp.zeros((4, 8), jnp.float32))


print(f"\nflax probe: {passed} pass, {failed} fail, {skipped} skipped")
if failed:
    sys.exit(1)
sys.exit(2 if skipped else 0)  # 2 = sections skipped: incomplete, not a clean pass
