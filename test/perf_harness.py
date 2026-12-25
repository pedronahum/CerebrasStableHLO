#!/usr/bin/env python3
"""Perf harness: compile + execute timings across model sizes.

Measures end-to-end latency through the cerebrasstablehlo PJRT plugin
under the simulator backend, with CPU JAX as the reference. The
simulator dominates wall time (cslc + Apptainer + Lima VM round-trip),
so the numbers here are about *relative* shapes — not absolute device
speed (we're on a software model of WSE3).

For each model we print:
    compile_ms      time for the first jax.jit invocation (warm)
    exec_ms_first   wall time for the first device run
    exec_ms_med     median wall time for N device runs (after warmup)
    cpu_ms_med      median wall time for the same shape on CPU
    speedup         cpu_med / sim_med — strictly informational

The harness disables the execute memo and cslc cache so each measurement
reflects real compile + simulate time, not a cache hit (Tier 7.4). Set
CEREBRASSTABLEHLO_PERF_WARM=1 to measure warm/cache-hit performance
instead.
"""
from __future__ import annotations

import os
os.environ.setdefault("JAX_PLATFORMS", "cpu,cerebrasstablehlo")
if not os.environ.get("CEREBRASSTABLEHLO_PERF_WARM"):
    os.environ["CEREBRASSTABLEHLO_EXEC_MEMO"] = "off"
    os.environ["CEREBRASSTABLEHLO_CSLC_CACHE"] = "off"
os.environ.setdefault("CEREBRASSTABLEHLO_BACKEND", "simulator")
os.environ.setdefault("CEREBRASSTABLEHLO_FABRIC_DIMS", "200,40")

import sys
import time
import statistics
import jax
import jax.numpy as jnp
import flax.linen as nn
import numpy as np


jax.config.update("jax_default_device", jax.devices("cpu")[0])

cpu = jax.devices("cpu")[0]
try:
    sim = jax.devices("cerebrasstablehlo")[0]
except RuntimeError as e:
    print(f"FATAL: cerebrasstablehlo backend not available: {e}")
    sys.exit(1)


# ----------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------
class DenseMLP(nn.Module):
    hidden: int
    out: int
    @nn.compact
    def __call__(self, x):
        x = nn.Dense(self.hidden)(x)
        x = nn.relu(x)
        return nn.Dense(self.out)(x)


class GptBlock(nn.Module):
    d_model: int
    n_heads: int
    @nn.compact
    def __call__(self, x):
        h = nn.LayerNorm()(x)
        h = nn.MultiHeadDotProductAttention(
            num_heads=self.n_heads, qkv_features=self.d_model)(h)
        x = x + h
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
    @nn.compact
    def __call__(self, ids):
        x = nn.Embed(num_embeddings=self.vocab, features=self.d_model)(ids)
        for _ in range(self.n_layers):
            x = GptBlock(d_model=self.d_model, n_heads=self.n_heads)(x)
        x = nn.LayerNorm()(x)
        return nn.Dense(self.vocab)(x)


# ----------------------------------------------------------------------
# Timing helpers
# ----------------------------------------------------------------------
def block_until_ready(out):
    """jax.jit returns lazy tracers; force materialization."""
    if isinstance(out, (tuple, list)):
        for o in out:
            jax.block_until_ready(o)
    else:
        jax.block_until_ready(out)


def measure(jit_fn, args_d, n_iters: int) -> tuple[float, float, list[float]]:
    """Returns (compile_ms, first_exec_ms, all_exec_ms_after_compile)."""
    t0 = time.perf_counter()
    out = jit_fn(*args_d)
    block_until_ready(out)
    t1 = time.perf_counter()
    # First call includes compile + first execute. We can't easily split
    # the two without internal PJRT instrumentation; report the combined
    # number as "compile_ms" and the subsequent calls as "exec_ms".
    compile_plus_exec_ms = (t1 - t0) * 1000.0
    runs = []
    for _ in range(n_iters):
        t = time.perf_counter()
        out = jit_fn(*args_d)
        block_until_ready(out)
        runs.append((time.perf_counter() - t) * 1000.0)
    return compile_plus_exec_ms, runs[0] if runs else 0.0, runs


def run_case(name: str, build_fn, init_args, *,
             n_iters: int = 3, dtype_compat=True) -> None:
    """`build_fn() -> (model, sample_input)`. Init on CPU, run on both."""
    model, x = build_fn()
    params = model.init(jax.random.PRNGKey(0), x)
    apply = lambda p, x: model.apply(p, x)

    # CPU reference + timing.
    j_cpu = jax.jit(apply, device=cpu)
    cpu_first, _, cpu_runs = measure(j_cpu, (params, x), n_iters)
    cpu_med = statistics.median(cpu_runs) if cpu_runs else cpu_first

    # Simulator.
    params_d = jax.tree.map(lambda a: jax.device_put(a, sim), params)
    x_d = jax.device_put(x, sim)
    j_sim = jax.jit(apply, device=sim)
    sim_first, _, sim_runs = measure(j_sim, (params_d, x_d), n_iters)
    sim_med = statistics.median(sim_runs) if sim_runs else sim_first

    # Numerical check (single execution on each, already done in measure).
    want = np.asarray(j_cpu(params, x))
    got = np.asarray(j_sim(params_d, x_d))
    if isinstance(want, np.ndarray):
        max_diff = float(np.abs(got - want).max())
    else:
        max_diff = 0.0

    speedup = (cpu_med / sim_med) if sim_med > 0 else 0.0
    print(f"  {name:42s}  {sim_first:8.0f}  {sim_med:8.0f}  "
          f"{cpu_med:7.2f}  {speedup:7.1e}  {max_diff:.1e}")


# ----------------------------------------------------------------------
# Test matrix
# ----------------------------------------------------------------------
def main() -> int:
    print(f"=== Perf harness on cerebrasstablehlo simulator ===\n"
          f"  (sim wall time includes cslc + Lima VM + Apptainer round-trip)\n"
          f"  N_iters per case = 3 (median of the post-compile runs)\n")
    print(f"  {'case':42s}  {'1st(ms)':>8s}  {'sim(ms)':>8s}  "
          f"{'cpu(ms)':>7s}  {'cpu/sim':>7s}  {'|diff|':>7s}")
    print(f"  {'-'*42}  {'-'*8}  {'-'*8}  {'-'*7}  {'-'*7}  {'-'*7}")

    rng = np.random.default_rng(0)

    run_case(
        "Dense (in=8, out=4)",
        lambda: (nn.Dense(features=4),
                 jnp.array(rng.standard_normal((4, 8)).astype(np.float32))),
        None,
    )

    run_case(
        "MLP (8->16->4)",
        lambda: (DenseMLP(hidden=16, out=4),
                 jnp.array(rng.standard_normal((4, 8)).astype(np.float32))),
        None,
    )

    run_case(
        "LayerNorm (4, 8)",
        lambda: (nn.LayerNorm(),
                 jnp.array(rng.standard_normal((4, 8)).astype(np.float32))),
        None,
    )

    run_case(
        "GPT block d=8 H=1 T=4",
        lambda: (GptBlock(d_model=8, n_heads=1),
                 jnp.array(rng.standard_normal((1, 4, 8)).astype(np.float32))),
        None,
    )

    run_case(
        "GPT block d=16 H=2 T=4",
        lambda: (GptBlock(d_model=16, n_heads=2),
                 jnp.array(rng.standard_normal((1, 4, 16)).astype(np.float32))),
        None,
    )

    run_case(
        "GPT block d=16 H=2 T=8",
        lambda: (GptBlock(d_model=16, n_heads=2),
                 jnp.array(rng.standard_normal((1, 8, 16)).astype(np.float32))),
        None,
    )

    run_case(
        "TinyGPT L=1 vocab=16 d=16 H=2 T=4",
        lambda: (TinyGPT(vocab=16, d_model=16, n_heads=2, n_layers=1),
                 jnp.array(rng.integers(0, 16, size=(1, 4)).astype(np.int32))),
        None,
    )

    run_case(
        "TinyGPT L=2 vocab=16 d=16 H=2 T=4",
        lambda: (TinyGPT(vocab=16, d_model=16, n_heads=2, n_layers=2),
                 jnp.array(rng.integers(0, 16, size=(1, 4)).astype(np.int32))),
        None,
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
