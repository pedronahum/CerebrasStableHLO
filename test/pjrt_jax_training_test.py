#!/usr/bin/env python3
"""Train a tiny transformer end-to-end through the CerebrasStableHLO plugin.

Exercises `jax.grad`, `@jax.jit`, multi-layer transformer forward, and a
full SGD step — every primitive needed for backprop has to survive the
plugin's lowering and execution. Loss has to decrease materially over the
training run for the test to pass.
"""
from __future__ import annotations

import sys

import numpy as np

import jax
import jax.numpy as jnp


def main() -> int:
    devs = jax.devices()
    print(f"devices: {devs}")
    if not devs or devs[0].platform != "cerebrasstablehlo":
        print(f"  BAD: expected cerebrasstablehlo, got {devs}")
        return 1

    rng = np.random.default_rng(0)
    cfg = dict(V=16, T=4, D=8, H=2, F=16, n_layers=2)

    def init_layer():
        return {
            "n1": np.ones(cfg["D"], np.float32),
            "n2": np.ones(cfg["D"], np.float32),
            "wq": rng.standard_normal((cfg["D"], cfg["D"])).astype(np.float32) * 0.3,
            "wk": rng.standard_normal((cfg["D"], cfg["D"])).astype(np.float32) * 0.3,
            "wv": rng.standard_normal((cfg["D"], cfg["D"])).astype(np.float32) * 0.3,
            "wo": rng.standard_normal((cfg["D"], cfg["D"])).astype(np.float32) * 0.3,
            "w1": rng.standard_normal((cfg["D"], cfg["F"])).astype(np.float32) * 0.3,
            "w2": rng.standard_normal((cfg["F"], cfg["D"])).astype(np.float32) * 0.3,
        }
    params_np = {
        "tok_emb": rng.standard_normal((cfg["V"], cfg["D"])).astype(np.float32) * 0.2,
        "pos_emb": rng.standard_normal((cfg["T"], cfg["D"])).astype(np.float32) * 0.1,
        "nf":      np.ones(cfg["D"], np.float32),
        "layers":  [init_layer() for _ in range(cfg["n_layers"])],
    }

    def to_jax(x):
        if isinstance(x, list): return [to_jax(v) for v in x]
        if isinstance(x, dict): return {k: to_jax(v) for k, v in x.items()}
        return jnp.array(x)
    params = to_jax(params_np)

    def rmsnorm(x, w, eps=1e-5):
        return x / jnp.sqrt(jnp.mean(x * x, axis=-1, keepdims=True) + eps) * w

    def attn(x, p, h):
        T, D = x.shape
        Dh = D // h
        q = jnp.transpose((x @ p["wq"]).reshape(T, h, Dh), (1, 0, 2))
        k = jnp.transpose((x @ p["wk"]).reshape(T, h, Dh), (1, 0, 2))
        v = jnp.transpose((x @ p["wv"]).reshape(T, h, Dh), (1, 0, 2))
        s = (q @ jnp.transpose(k, (0, 2, 1))) / jnp.sqrt(jnp.float32(Dh))
        causal = jnp.triu(jnp.ones((T, T), dtype=jnp.bool_), k=1)
        s = jnp.where(causal[None], jnp.float32(-1e9), s)
        a = jax.nn.softmax(s, axis=-1)
        out = jnp.transpose(a @ v, (1, 0, 2)).reshape(T, D)
        return out @ p["wo"]

    def ffn(x, p):
        return jax.nn.gelu(x @ p["w1"], approximate=True) @ p["w2"]

    def forward(params, tokens):
        pos = jnp.arange(tokens.shape[0], dtype=jnp.int32)
        h = params["tok_emb"][tokens] + params["pos_emb"][pos]
        for layer in params["layers"]:
            h = h + attn(rmsnorm(h, layer["n1"]), layer, cfg["H"])
            h = h + ffn(rmsnorm(h, layer["n2"]), layer)
        h = rmsnorm(h, params["nf"])
        return h @ params["tok_emb"].T

    def loss_fn(params, tokens, targets):
        logits = forward(params, tokens)
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        return -jnp.mean(
            jnp.take_along_axis(log_probs, targets[:, None], axis=-1))

    @jax.jit
    def step(params, tokens, targets, lr):
        grads = jax.grad(loss_fn)(params, tokens, targets)
        return jax.tree.map(lambda p, g: p - lr * g, params, grads)

    tokens = jnp.array(
        rng.integers(0, cfg["V"], (cfg["T"],), dtype=np.int32))
    targets = jnp.array(np.concatenate(
        [np.asarray(tokens)[1:], np.array([0], dtype=np.int32)]))

    initial_loss = float(loss_fn(params, tokens, targets))
    print(f"initial loss: {initial_loss:.4f}")
    for i in range(100):
        params = step(params, tokens, targets, jnp.float32(0.1))
    final_loss = float(loss_fn(params, tokens, targets))
    print(f"final loss:   {final_loss:.4f}")
    # NaN/inf losses must fail: NaN > x is False, so a NaN final loss would
    # silently pass the decrease check below.
    import math
    if not math.isfinite(initial_loss) or initial_loss <= 0:
        print(f"  BAD: initial loss is not finite and positive: {initial_loss}")
        return 1
    if not math.isfinite(final_loss):
        print(f"  BAD: final loss is not finite: {final_loss}")
        return 1
    if final_loss > initial_loss * 0.1:
        print(f"  BAD: loss didn't decrease enough "
              f"(want <= {initial_loss * 0.1:.4f})")
        return 1
    print("ALL OK — 2-layer transformer trained end-to-end via grad+jit")
    return 0


if __name__ == "__main__":
    sys.exit(main())
