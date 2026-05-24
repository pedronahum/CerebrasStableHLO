#!/usr/bin/env python3
"""S3 exit gate: a tiny 1-layer pre-norm transformer block runs end-to-end
through `jax.jit` on the simulator backend (DESIGN.md §6, v1 / C2 target).

Substitutions vs. the canonical pre-LN block:
- **RMSNorm** instead of LayerNorm — `@rmsnorm` is in CerebrasHLO's graph
  composer allow-list; `@layernorm` is not yet (it works as a standalone
  single-rect kernel, just not inside a multi-rect chain).
- **GELU-MLP** instead of SwiGLU — same reason: `@gelu` composes; `@swiglu`
  is a standalone-only kernel today. The MLP is
  `down(gelu(x @ W_up))`.

The chain that lands on the simulator is:
    @rmsnorm → 3 × @gemm (Q, K, V) → @attention → @gemm (W_out) → @add
    → @rmsnorm → @gemm (W_up) → @gelu → @gemm (W_down) → @add

A 10-rect multi-PE program. This is the smallest test that exercises
every S3 pattern matcher *together* — the matchers chain through
intermediate values produced by earlier rects, the composer routes the
on-fabric dataflow, and CerebrasHLO emits per-PE CSL for each kernel.
"""
from __future__ import annotations

import os
import sys

import numpy as np


def main() -> int:
    os.environ["CEREBRASSTABLEHLO_BACKEND"] = "simulator"
    import jax
    import jax.numpy as jnp

    def block(x, g1, Wq, Wk, Wv, Wo, g2, Wup, Wdown):
        # Attention sublayer (pre-RMSNorm + residual).
        xn = (x / jnp.sqrt(jnp.mean(x * x, axis=-1, keepdims=True) + 1e-5)) * g1
        Q, K, V = xn @ Wq, xn @ Wk, xn @ Wv
        D = Q.shape[-1]
        scores = (Q @ K.T) / jnp.sqrt(jnp.float32(D))
        p = jax.nn.softmax(scores, axis=-1)
        h = x + (p @ V) @ Wo
        # FFN sublayer (pre-RMSNorm + residual). GELU-tanh approx.
        hn = (h / jnp.sqrt(jnp.mean(h * h, axis=-1, keepdims=True) + 1e-5)) * g2
        ffn = jax.nn.gelu(hn @ Wup, approximate=True) @ Wdown
        return h + ffn

    rng = np.random.default_rng(0)
    T, D, I = 4, 8, 6
    sk = lambda *sh: jnp.array(rng.standard_normal(sh).astype(np.float32) * 0.1)
    x = sk(T, D)
    g1, g2 = sk(D), sk(D)
    Wq, Wk, Wv, Wo = sk(D, D), sk(D, D), sk(D, D), sk(D, D)
    Wup, Wd = sk(D, I), sk(I, D)

    print("--- transformer block (RMSNorm + attention + RMSNorm + MLP) ---")
    got = jax.jit(block)(x, g1, Wq, Wk, Wv, Wo, g2, Wup, Wd)

    # numpy reference
    def block_np(x, g1, Wq, Wk, Wv, Wo, g2, Wup, Wd):
        xn = (x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + 1e-5)) * g1
        Q, K, V = xn @ Wq, xn @ Wk, xn @ Wv
        Dq = Q.shape[-1]
        scores = (Q @ K.T) / np.sqrt(np.float32(Dq))
        e = np.exp(scores - scores.max(axis=-1, keepdims=True))
        p = e / e.sum(axis=-1, keepdims=True)
        h = x + (p @ V) @ Wo
        hn = (h / np.sqrt((h * h).mean(axis=-1, keepdims=True) + 1e-5)) * g2
        z = hn @ Wup
        gelu = 0.5 * z * (1.0 + np.tanh(0.7978845608 * (z + 0.044715 * z**3)))
        return h + gelu @ Wd

    want = block_np(*(np.asarray(a) for a in
                      (x, g1, Wq, Wk, Wv, Wo, g2, Wup, Wd)))
    diff = np.abs(np.asarray(got) - want).max()
    if not np.allclose(np.asarray(got), want, atol=1e-4):
        print(f"  BAD: max|diff|={diff}")
        return 1
    print(f"  OK  transformer block: max|diff|={diff:.2e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
