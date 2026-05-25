#!/usr/bin/env python3
"""Flax / Flax NNX coverage probe on the cerebrasstablehlo simulator.

Mirrors the shape of MetalHLO's `Examples/FlaxExample/flax_metalhlo_example.py`
for the modules we want to support. Init runs on CPU (PRNG keys are i32;
the simulator backend is f32-only). Forward is `jax.jit`-compiled with
`device=sim` so the compile + execute go through the cerebrasstablehlo
PJRT plugin and its simulator backend.

Status (latest run):
  - **PASS**: Dense, MLP (Dense→relu→Dense), Dense→softmax classifier
  - **FAIL**: LayerNorm, RMSNorm, MultiHeadAttention, the tiny pre-LN
    block — the Flax decompositions include sub-patterns (e.g. reduce
    with non-block-arg init, captured weight constants) the importer
    doesn't yet absorb. See COVERAGE.md.
  - **FAIL**: Flax NNX modules — NNX traces with weights captured as
    inline `stablehlo.constant`, not function args. Captured constants
    have no lowering today; the workaround is to use `nnx.split` /
    `nnx.merge` so weights flow through `jax.jit` as explicit args.
"""
from __future__ import annotations

import os
os.environ.setdefault("JAX_PLATFORMS", "cpu,cerebrasstablehlo")
os.environ.setdefault("CEREBRASSTABLEHLO_BACKEND", "simulator")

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


passed = failed = 0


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


# -------------------- Flax NNX --------------------
if nnx is None:
    print("\n=== Flax NNX ===\n  flax.nnx not importable")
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


print(f"\nflax probe: {passed} pass, {failed} fail")
sys.exit(0 if failed == 0 else 1)
