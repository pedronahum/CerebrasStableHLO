#!/usr/bin/env python3
"""Two-layer transformer end-to-end on the simulator.

A real(-ish) GPT-2-style model expressed in Flax linen, compiled by
`jax.jit` through the CerebrasStableHLO PJRT plugin and run on the
simulator backend. The goal is a confidence check: every individual
block + activation + norm + MHA shape already passes the unit probe,
but does a chain of them stay correct under realistic sequence and
hidden dims when wired through Flax module composition?

Architecture (Vaswani-ish, pre-norm):
    one-hot tokens [B, T, vocab]
       │
       ▼  W_embed: vocab → d_model  (a Dense, dodging gather/Embed)
       │
   ┌── │ ── Block × 2 ────────────────────────────────────────────┐
   │   ▼                                                          │
   │   LN → MHA(H heads, d_model) → residual                      │
   │   LN → Dense(4*d_model) → gelu → Dense(d_model) → residual   │
   └── │ ─────────────────────────────────────────────────────────┘
       ▼
       LN
       ▼  W_unembed: d_model → vocab
       ▼
       logits [B, T, vocab]
       ▼  softmax(axis=-1)
       ▼
       probabilities [B, T, vocab]

Defaults (small enough for the simulator, big enough to be representative):
    vocab=16, d_model=16, n_heads=2, T=4, d_ff=64, n_layers=2

f32 throughout. PRNG/Init runs on CPU (PRNGKey is i32); forward runs
on the simulator via `jax.jit(..., device=sim)`.
"""
from __future__ import annotations

import os
os.environ.setdefault("JAX_PLATFORMS", "cpu,cerebrasstablehlo")
os.environ.setdefault("CEREBRASSTABLEHLO_BACKEND", "simulator")
# Big fabric — the 2-layer chain expands to ~60 rects after the
# composer pipeline ramp.
os.environ.setdefault("CEREBRASSTABLEHLO_FABRIC_DIMS", "200,40")

import sys
import jax
import jax.numpy as jnp
import flax.linen as nn
import numpy as np


jax.config.update("jax_default_device", jax.devices("cpu")[0])

try:
    sim = jax.devices("cerebrasstablehlo")[0]
except RuntimeError as e:
    print(f"FATAL: cerebrasstablehlo backend not available: {e}")
    sys.exit(1)


# ----------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------
class Block(nn.Module):
    """Pre-norm transformer block (LN → attn → resid; LN → FFN → resid)."""
    d_model: int
    n_heads: int

    @nn.compact
    def __call__(self, x):
        # Attention sublayer.
        h = nn.LayerNorm()(x)
        h = nn.MultiHeadDotProductAttention(
            num_heads=self.n_heads, qkv_features=self.d_model
        )(h)
        x = x + h
        # FFN sublayer (4x MLP with GELU).
        h = nn.LayerNorm()(x)
        h = nn.Dense(4 * self.d_model)(h)
        h = nn.gelu(h, approximate=True)
        h = nn.Dense(self.d_model)(h)
        return x + h


class TinyGPT(nn.Module):
    vocab: int
    d_model: int
    n_heads: int
    n_layers: int
    use_embed: bool = False  # True: nn.Embed (i32 ids); False: Dense(one_hot)

    @nn.compact
    def __call__(self, ids_or_onehot):
        if self.use_embed:
            x = nn.Embed(num_embeddings=self.vocab,
                         features=self.d_model, name="embed")(ids_or_onehot)
        else:
            x = nn.Dense(self.d_model, name="embed")(ids_or_onehot)
        for i in range(self.n_layers):
            x = Block(d_model=self.d_model, n_heads=self.n_heads,
                      name=f"block_{i}")(x)
        x = nn.LayerNorm(name="final_ln")(x)
        logits = nn.Dense(self.vocab, name="unembed")(x)
        return jax.nn.softmax(logits, axis=-1)


# ----------------------------------------------------------------------
# Test driver
# ----------------------------------------------------------------------
def run_case(*, vocab: int, d_model: int, n_heads: int,
             n_layers: int, T: int, B: int = 1,
             use_embed: bool = False,
             # Per-block GELU-tanh approx gives ~1e-3 in isolation; that
             # compounds through the residual sum, the second LN, and the
             # final softmax. 1e-2 is comfortable for this depth.
             tol: float = 1e-2) -> bool:
    rng = np.random.default_rng(0)
    ids = rng.integers(0, vocab, size=(B, T))
    if use_embed:
        # nn.Embed takes int32 token ids directly.
        x = jnp.array(ids.astype(np.int32))
    else:
        x = jnp.array(np.eye(vocab, dtype=np.float32)[ids])  # one-hot

    model = TinyGPT(
        vocab=vocab, d_model=d_model, n_heads=n_heads, n_layers=n_layers,
        use_embed=use_embed,
    )
    params = model.init(jax.random.PRNGKey(0), x)

    want = np.asarray(model.apply(params, x))
    params_d = jax.tree.map(lambda a: jax.device_put(a, sim), params)
    x_d = jax.device_put(x, sim)
    got = np.asarray(
        jax.jit(lambda p, x: model.apply(p, x), device=sim)(params_d, x_d)
    )

    diff = float(np.abs(got - want).max())
    ok = diff < tol
    print(
        f"  {'PASS' if ok else 'FAIL'}  "
        f"vocab={vocab} d={d_model} H={n_heads} L={n_layers} T={T} "
        f"embed={'nn.Embed' if use_embed else 'one_hot'} "
        f"max|diff|={diff:.2e}"
    )
    if not ok:
        # Print a row-by-row diff snapshot so a regression is debuggable.
        print(f"    got[0,0,:8]  = {got[0,0,:8]}")
        print(f"    want[0,0,:8] = {want[0,0,:8]}")
    return ok


def main() -> int:
    print("=== Tiny GPT (2-layer, pre-norm) on simulator ===")
    cases = [
        # Smallest sanity: 1 layer, 1 head.
        dict(vocab=8,  d_model=8,  n_heads=1, n_layers=1, T=4),
        # Defaults — 2 layers, 2 heads.
        dict(vocab=16, d_model=16, n_heads=2, n_layers=2, T=4),
        # Wider hidden with shallow depth.
        dict(vocab=8,  d_model=16, n_heads=4, n_layers=1, T=4),
        # Longer sequence.
        dict(vocab=8,  d_model=8,  n_heads=1, n_layers=2, T=8),
        # nn.Embed (int32 ids → gather kernel) for the headline shape.
        dict(vocab=16, d_model=16, n_heads=2, n_layers=2, T=4,
             use_embed=True),
    ]
    fails = 0
    for c in cases:
        try:
            if not run_case(**c):
                fails += 1
        except Exception as e:
            print(f"  FAIL  {c}: {type(e).__name__}: {str(e)[:200]}")
            fails += 1
    print(f"\n{len(cases) - fails}/{len(cases)} cases passed")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
