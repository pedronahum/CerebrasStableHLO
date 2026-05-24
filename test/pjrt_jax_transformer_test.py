#!/usr/bin/env python3
"""Run a small GPT-like transformer through the CerebrasStableHLO plugin.

This is the real-program shakeout for JAX-side integration: a tiny
decoder-only transformer block (token embedding + positional embedding +
RMSNorm + causal multi-head self-attention + RMSNorm + FFN + final norm
+ unembed) implemented in pure JAX. The test compiles a single
`@jax.jit` forward pass and compares its output against a numpy
reference, end-to-end through compile → execute → readback.

Run from the project's `.venv` so JAX 0.10 + jaxlib + the editable plugin
are all importable.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass

import numpy as np

import jax
import jax.numpy as jnp


# --- Reference (numpy) implementation ---------------------------------------


def np_softmax(x, axis=-1):
    m = x.max(axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=axis, keepdims=True)


def np_rmsnorm(x, w, eps=1e-6):
    rms = np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps)
    return x / rms * w


def np_attn(x, wq, wk, wv, wo, n_heads):
    # x: [T, D]; mask is causal.
    T, D = x.shape
    H = n_heads
    Dh = D // H
    q = (x @ wq).reshape(T, H, Dh).transpose(1, 0, 2)  # [H, T, Dh]
    k = (x @ wk).reshape(T, H, Dh).transpose(1, 0, 2)
    v = (x @ wv).reshape(T, H, Dh).transpose(1, 0, 2)
    scores = q @ k.transpose(0, 2, 1) / np.sqrt(Dh)  # [H, T, T]
    mask = np.triu(np.ones((T, T), dtype=bool), k=1)  # True above diag
    scores = np.where(mask[None], -1e30, scores)
    attn = np_softmax(scores, axis=-1)  # [H, T, T]
    out = attn @ v  # [H, T, Dh]
    out = out.transpose(1, 0, 2).reshape(T, D)
    return out @ wo


def np_ffn(x, w1, w2):
    # GELU-ish: use tanh-based GELU approximation since exact erf is heavy.
    h = x @ w1
    h = 0.5 * h * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (h + 0.044715 * h ** 3)))
    return h @ w2


def np_forward(tokens, pos, params, cfg):
    # tokens: [T] int32; pos: [T] int32
    emb = params["tok_emb"][tokens] + params["pos_emb"][pos]  # [T, D]
    h = emb
    for layer in params["layers"]:
        h = h + np_attn(np_rmsnorm(h, layer["n1_w"]),
                        layer["wq"], layer["wk"], layer["wv"], layer["wo"],
                        cfg["n_heads"])
        h = h + np_ffn(np_rmsnorm(h, layer["n2_w"]),
                       layer["w1"], layer["w2"])
    h = np_rmsnorm(h, params["nf_w"])
    return h @ params["tok_emb"].T  # tied unembed → logits [T, V]


# --- JAX implementation (mirrors numpy exactly) -----------------------------


def jx_softmax(x, axis=-1):
    m = jnp.max(x, axis=axis, keepdims=True)
    e = jnp.exp(x - m)
    return e / jnp.sum(e, axis=axis, keepdims=True)


def jx_rmsnorm(x, w, eps=1e-6):
    rms = jnp.sqrt(jnp.mean(x * x, axis=-1, keepdims=True) + eps)
    return x / rms * w


def jx_attn(x, wq, wk, wv, wo, n_heads):
    T, D = x.shape
    H = n_heads
    Dh = D // H
    q = jnp.transpose((x @ wq).reshape(T, H, Dh), (1, 0, 2))
    k = jnp.transpose((x @ wk).reshape(T, H, Dh), (1, 0, 2))
    v = jnp.transpose((x @ wv).reshape(T, H, Dh), (1, 0, 2))
    scores = (q @ jnp.transpose(k, (0, 2, 1))) / jnp.sqrt(jnp.float32(Dh))
    causal = jnp.triu(jnp.ones((T, T), dtype=jnp.bool_), k=1)
    scores = jnp.where(causal[None], jnp.float32(-1e30), scores)
    attn = jx_softmax(scores, axis=-1)
    out = attn @ v
    out = jnp.transpose(out, (1, 0, 2)).reshape(T, D)
    return out @ wo


def jx_ffn(x, w1, w2):
    h = x @ w1
    h = 0.5 * h * (1.0 + jnp.tanh(jnp.sqrt(2.0 / jnp.pi) * (h + 0.044715 * h ** 3)))
    return h @ w2


def jx_forward(tokens, pos, params, n_heads, n_layers):
    emb = params["tok_emb"][tokens] + params["pos_emb"][pos]
    h = emb
    for i in range(n_layers):
        layer = params["layers"][i]
        h = h + jx_attn(jx_rmsnorm(h, layer["n1_w"]),
                        layer["wq"], layer["wk"], layer["wv"], layer["wo"],
                        n_heads)
        h = h + jx_ffn(jx_rmsnorm(h, layer["n2_w"]),
                       layer["w1"], layer["w2"])
    h = jx_rmsnorm(h, params["nf_w"])
    return h @ params["tok_emb"].T


def main() -> int:
    devs = jax.devices()
    print(f"devices: {devs}")
    if not devs or devs[0].platform != "cerebrasstablehlo":
        print(f"  BAD: expected cerebrasstablehlo, got {devs}")
        return 1

    cfg = {"V": 32, "T": 6, "D": 16, "n_heads": 4, "Dff": 32, "n_layers": 3}
    rng = np.random.default_rng(0)

    def randn(*shape):
        return rng.standard_normal(shape).astype(np.float32) * 0.02

    def make_layer():
        return {
            "n1_w": np.ones(cfg["D"], dtype=np.float32),
            "n2_w": np.ones(cfg["D"], dtype=np.float32),
            "wq":   randn(cfg["D"], cfg["D"]),
            "wk":   randn(cfg["D"], cfg["D"]),
            "wv":   randn(cfg["D"], cfg["D"]),
            "wo":   randn(cfg["D"], cfg["D"]),
            "w1":   randn(cfg["D"], cfg["Dff"]),
            "w2":   randn(cfg["Dff"], cfg["D"]),
        }

    params_np = {
        "tok_emb": randn(cfg["V"], cfg["D"]),
        "pos_emb": randn(cfg["T"], cfg["D"]),
        "nf_w":    np.ones(cfg["D"], dtype=np.float32),
        "layers":  [make_layer() for _ in range(cfg["n_layers"])],
    }

    tokens_np = rng.integers(0, cfg["V"], size=(cfg["T"],), dtype=np.int32)
    pos_np = np.arange(cfg["T"], dtype=np.int32)

    # Reference output
    want = np_forward(tokens_np, pos_np, params_np, cfg)
    print(f"  reference logits shape: {want.shape}")

    # JAX side. Convert nested params dict (with the layer list of dicts) to
    # jnp arrays preserving structure.
    def to_jax(x):
        if isinstance(x, list):
            return [to_jax(v) for v in x]
        if isinstance(x, dict):
            return {k: to_jax(v) for k, v in x.items()}
        return jnp.array(x)
    params_jax = to_jax(params_np)
    tokens = jnp.array(tokens_np)
    pos = jnp.array(pos_np)
    f = jax.jit(lambda tk, ps: jx_forward(tk, ps, params_jax,
                                          cfg["n_heads"], cfg["n_layers"]))
    got = f(tokens, pos)
    got = np.asarray(got)
    print(f"  plugin logits shape: {got.shape}")

    diff = np.abs(got - want).max()
    rel = diff / (np.abs(want).max() + 1e-8)
    print(f"  max|diff|={diff:.3e}   rel={rel:.3e}")
    if not np.allclose(got, want, atol=1e-4, rtol=1e-4):
        print("  BAD: outputs differ")
        # Print a small slice for debugging
        print(f"  want[0,:5]={want[0,:5]}")
        print(f"  got [0,:5]={got[0,:5]}")
        return 1

    print("ALL OK — transformer forward pass matches numpy reference")

    # Greedy generation — exercise argmax + the full forward pass in one
    # jit'd function. Take the last-step logits, argmax, return the next
    # token id. Reference replicates the same recipe with numpy.
    @jax.jit
    def next_token(tk, ps):
        logits = jx_forward(tk, pos, ps, cfg["n_heads"], cfg["n_layers"])
        return jnp.argmax(logits[-1], axis=-1)
    got_tok = int(np.asarray(next_token(tokens, params_jax)))
    want_tok = int(want[-1].argmax())
    print(f"  next-token argmax: got={got_tok} want={want_tok}")
    if got_tok != want_tok:
        print("  BAD: greedy token mismatch")
        return 1
    print("ALL OK — greedy next-token sampling matches reference")
    return 0


if __name__ == "__main__":
    sys.exit(main())
