#!/usr/bin/env python3
"""jax.grad over forward models on the simulator (S5: backward pass).

Mirrors the Flax probe but takes gradients. Each case constructs a
scalar loss out of a forward model, then runs `jax.grad` of that loss
on the simulator and compares against CPU JAX.

The pieces that lit up the new infrastructure:

- **Synthetic broadcast hoisting**: JAX seeds the chain-rule with a
  scalar cotangent (1.0 for `jnp.sum`) and broadcasts it to the
  output shape. That broadcast feeds `dot_general` directly — no
  matcher folds the broadcast, so the importer hoists the broadcast
  result as a synthetic captured constant (splat tensor materialized
  at translate time).

- **Axis-0 reduce canonicalization**: bias gradients reduce along
  the leading (batch) axis. The @reduce kernel only handles last-axis
  reductions, so the importer inserts a stablehlo.transpose to bring
  the reduction axis to the trailing position and rewrites the
  reduce's `dimensions` attribute.

Not yet covered (would need new matchers or i1 plumbing): ReLU
gradients (need `select(compare(x, 0, GT), grad, 0)`), softmax
gradients (need scatter), and `nn.MultiHeadDotProductAttention.grad`
(combines several of those).
"""
from __future__ import annotations

import os
os.environ.setdefault("JAX_PLATFORMS", "cpu,cerebrasstablehlo")
os.environ.setdefault("CEREBRASSTABLEHLO_BACKEND", "simulator")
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


passed = failed = 0


def check(name: str, fn, *args, tol: float = 1e-4) -> None:
    """`fn` takes args and returns a leaf or pytree of arrays."""
    global passed, failed
    args_sim = jax.tree.map(
        lambda a: jax.device_put(a, sim) if isinstance(a, jax.Array) else a,
        args,
    )
    try:
        want = fn(*args)
        got = jax.jit(fn, device=sim)(*args_sim)
    except Exception as e:
        msg = str(e).splitlines()
        line = msg[0]
        for ln in msg:
            if "stablehlo-to-fabric" in ln:
                line = ln.split("error:", 1)[-1].strip()
                break
        print(f"  FAIL  {name:42s}  {line[:120]}")
        failed += 1
        return

    got_leaves, _ = jax.tree.flatten(got)
    want_leaves, _ = jax.tree.flatten(want)
    diffs = [
        float(np.abs(np.asarray(g) - np.asarray(w)).max())
        for g, w in zip(got_leaves, want_leaves)
    ]
    max_diff = max(diffs)
    ok = max_diff < tol
    if ok:
        passed += 1
    else:
        failed += 1
    print(f"  {'PASS' if ok else 'BAD '}  {name:42s}  max|diff|={max_diff:.2e}"
          f"  ({len(diffs)} leaf{'s' if len(diffs) > 1 else ''})")


# ----------------------------------------------------------------------
# Test cases
# ----------------------------------------------------------------------
print("=== jax.grad on cerebrasstablehlo simulator ===")
rng = np.random.default_rng(0)

# 1. Linear: grad(sum(x @ W), W)  — matmul gradient
W = jnp.array(rng.standard_normal((8, 8)).astype(np.float32))
x = jnp.array(rng.standard_normal((4, 8)).astype(np.float32))
check("grad(sum(x@W), W)",
      jax.grad(lambda W, x: jnp.sum(x @ W), argnums=0), W, x)

# 2. Linear: grad(sum(x @ W), x)
check("grad(sum(x@W), x)",
      jax.grad(lambda W, x: jnp.sum(x @ W), argnums=1), W, x)

# 3. Squared loss: grad(sum((x@W)^2), W) — chain through multiply
check("grad(sum((x@W)^2), W)",
      jax.grad(lambda W, x: jnp.sum((x @ W) ** 2), argnums=0), W, x)

# 4. Through silu: grad(sum(silu(x@W)), W)
check("grad(sum(silu(x@W)), W)",
      jax.grad(lambda W, x: jnp.sum(jax.nn.silu(x @ W)), argnums=0), W, x)

# 5. Bias gradient: grad(sum(x @ W + b), b) — needs axis-0 reduce
b = jnp.array(rng.standard_normal((8,)).astype(np.float32))
check("grad(sum(x@W + b), b)",
      jax.grad(lambda b, W, x: jnp.sum(x @ W + b), argnums=0), b, W, x)

# 6. Full gradient of (W, b): both kernel and bias
check("grad(sum(x@W + b), (W, b))",
      jax.grad(lambda Wb, x: jnp.sum(x @ Wb[0] + Wb[1]),
               argnums=0), (W, b), x)

# 7. Through tanh: smooth activation
check("grad(sum(tanh(x@W)), W)",
      jax.grad(lambda W, x: jnp.sum(jnp.tanh(x @ W)), argnums=0), W, x)

# 8. RMSNorm gradient — RMSNorm chain in forward, smooth
def loss_rms(g, x):
    h = x / jnp.sqrt(jnp.mean(x * x, axis=-1, keepdims=True) + 1e-5) * g
    return jnp.sum(h ** 2)
g = jnp.array(rng.standard_normal((8,)).astype(np.float32))
check("grad(sum(rms(x)^2), gamma)",
      jax.grad(loss_rms, argnums=0), g, x, tol=1e-3)


# ----------------------------------------------------------------------
# Cases we know fail today (gaps for the next iteration)
# ----------------------------------------------------------------------
print("\n--- known gaps (informational; not counted in pass/fail) ---")

def silent(name, fn, *args):
    try:
        fn(*args)  # CPU run first to validate the test itself
        sim_args = jax.tree.map(
            lambda a: jax.device_put(a, sim) if isinstance(a, jax.Array) else a,
            args,
        )
        jax.jit(fn, device=sim)(*sim_args)
        print(f"  ?? {name:42s}  unexpectedly PASSED — promote to main suite")
    except Exception as e:
        for ln in str(e).splitlines():
            if "stablehlo-to-fabric" in ln or "has no lowering" in ln:
                short = ln.split("error:", 1)[-1].strip()[:120]
                print(f"  GAP {name:42s}  {short}")
                return
        print(f"  GAP {name:42s}  {str(e).splitlines()[0][:120]}")

# ReLU gradient — needs select(compare(x, 0, GT), grad, 0) matcher
silent("grad(sum(relu(x@W)), W)",
       jax.grad(lambda W, x: jnp.sum(jax.nn.relu(x @ W)), argnums=0), W, x)

# Full MLP gradient — combines ReLU mask with everything else
class MLP(nn.Module):
    @nn.compact
    def __call__(self, x):
        x = nn.Dense(8)(x); x = nn.relu(x); return nn.Dense(4)(x)
mlp_x = jnp.array(rng.standard_normal((4, 8)).astype(np.float32))
mlp_params = MLP().init(jax.random.PRNGKey(0), mlp_x)
silent("grad(MLP.loss, params)",
       jax.grad(lambda p, x: jnp.sum(MLP().apply(p, x) ** 2), argnums=0),
       mlp_params, mlp_x)


print(f"\nbackward probe: {passed} pass, {failed} fail")
sys.exit(0 if failed == 0 else 1)
