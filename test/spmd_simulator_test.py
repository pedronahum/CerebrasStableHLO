#!/usr/bin/env python3
"""SPMD groups (DESIGN.md §3.5) against XLA:CPU on the WSE simulator.

A result whose cone does not fit one PE runs on a group of ranks that split
its big values into blocks and exchange them with grp_bcast. Here every
program is forced onto a group (CEREBRASSTABLEHLO_SPMD_RANKS) and tensors
of more than a few words are split (CEREBRASSTABLEHLO_SPMD_REP_WORDS), so
small programs exercise every distributed path:

- elementwise ops on split operands, with replicated operands read in each
  rank's frame, and virtual values (iota / compare / select of replicated
  values, recomputed where they are read);
- views of split values (broadcast_in_dim, transpose, reshape that splits or
  merges a blocked dimension) and moves through the group (a slice, pad or
  concatenate that shifts a split dimension, a reshape no block maps onto);
- reduce over a kept dimension (local) and over a split one (partials
  combined through the group), dot_general split along batch, free and
  contracted dimensions, and with one operand streamed past the other;
- gather and dynamic_slice from a split operand (each rank pulls its windows
  out of the blocks going round the group), dynamic_update_slice into one
  (each rank writes its part), inside while loops whose state is split;
- uneven blocks (a dimension that does not divide by the rank count) and
  idle ranks (more ranks than blocks);
- several results computed by one group (they share a loop), each leaving
  through its own array, and triangular_solve with the rows of its
  matrices split (blocked forward substitution).

    CerebrasStableHLO/.venv/bin/python test/spmd_simulator_test.py [name...]
"""
from __future__ import annotations

import os
import sys

import numpy as np


def main() -> int:
    os.environ["CEREBRASSTABLEHLO_BACKEND"] = "simulator"
    os.environ["CEREBRASSTABLEHLO_LOWERING"] = "generic"
    os.environ.setdefault("CEREBRASSTABLEHLO_SPMD_REP_WORDS", "8")
    import jax
    import jax.numpy as jnp
    from jax import lax

    wafer = jax.devices()[0]
    if wafer.platform != "cerebrasstablehlo":
        print(f"  BAD: expected cerebrasstablehlo, got {wafer}")
        return 1
    cpu = jax.devices("cpu")[0]
    only = set(sys.argv[1:])
    failures = 0
    executed = set()

    def check(name, ranks, fn, *args, rtol=1e-5, text=None):
        nonlocal failures
        if only and name not in only:
            return
        executed.add(name)
        os.environ["CEREBRASSTABLEHLO_SPMD_RANKS"] = str(ranks)
        try:
            if text is not None:
                got, want = [], []
                for dev, out in ((wafer, got), (cpu, want)):
                    exe = dev.client.compile_and_load(text, [dev])
                    res = exe.execute([jax.device_put(np.asarray(x), dev)
                                       for x in args])
                    out.extend(np.asarray(r) for r in res)
            else:
                got = jax.jit(fn, device=wafer)(*args)
                want = jax.jit(fn, device=cpu)(
                    *[jax.device_put(np.asarray(a), cpu) for a in args])
                if not isinstance(got, (tuple, list)):
                    got, want = [got], [want]
                got = [np.asarray(g) for g in got]
                want = [np.asarray(w) for w in want]
        except Exception as e:  # noqa: BLE001
            print(f"  BAD {name} ({ranks} ranks): {str(e)[:2000]}")
            failures += 1
            return
        ok = len(got) == len(want)
        for g, w in zip(got, want, strict=True):
            if g.shape != w.shape or g.dtype != w.dtype:
                ok = False
            elif g.dtype.kind == "f":
                ok &= bool(np.allclose(g, w, rtol=rtol, atol=rtol))
            else:
                ok &= bool(np.array_equal(g, w))
        print(f"  {'OK ' if ok else 'BAD'} {name} ({ranks} ranks)")
        if not ok:
            for g, w in zip(got, want, strict=True):
                if g.shape != w.shape:
                    print(f"      shape {g.shape} vs {w.shape}")
                    continue
                bad = np.flatnonzero(~np.isclose(g, w, rtol=rtol, atol=rtol)
                                     if g.dtype.kind == "f" else g != w)
                print(f"      {bad.size} of {g.size} differ, first at "
                      f"{[np.unravel_index(b, g.shape) for b in bad[:4]]}")
                print(f"      got  {g.ravel()[bad[:6]]}\n"
                      f"      want {w.ravel()[bad[:6]]}")
            failures += 1

    rng = np.random.default_rng(5)
    f32 = lambda *s: rng.standard_normal(s).astype(np.float32)  # noqa: E731
    a10 = f32(10, 6)
    v6 = f32(6)

    print("--- elementwise, views, virtual values ---")
    check("elementwise", 4, lambda a, v: jnp.tanh(a * v[None, :]) + a, a10, v6)
    check("elementwise, idle ranks", 6,
          lambda a, v: jnp.maximum(a, v[None, :]) * 2.0, a10, v6)
    check("transpose and broadcast", 4,
          lambda a: (a.T * 3.0).T + a[:, :1], a10)
    check("iota mask (virtual)", 4,
          lambda a, k: jnp.where(jnp.arange(10)[:, None] < k, a, -a),
          a10, np.int32(6))
    check("reshape split and merge", 4,
          lambda a: (a.reshape(2, 5, 6) * 2.0).reshape(60) + 1.0, a10)
    a12 = f32(12, 4)
    check("reshape to blocks", 4,
          lambda a: (a.reshape(3, 4, 4) + 1.0).sum(axis=1), a12)
    check("slice (local)", 4, lambda a: a[:7, 1:5] * 2.0, a10)
    check("a sliced split dimension, broadcast and reshaped", 4,
          lambda a: (a * a[:, 4:5], a[:, 2:3].reshape(10) + 1.0), a10)
    check("slice (moved)", 4, lambda a: a[3:9] * 2.0, a10)
    check("pad (local and moved)", 4,
          lambda a: (jnp.pad(a, ((0, 3), (1, 0))) * 2.0,
                     jnp.pad(a, ((2, 1), (0, 0)), constant_values=7.0) + 1.0),
          a10)
    check("concatenate", 4,
          lambda a, b: jnp.concatenate([a * 2.0, b], axis=0) + 1.0,
          a10, f32(5, 6))
    check("concatenate (local)", 4,
          lambda a, b: jnp.concatenate([a * 2.0, b * 3.0], axis=1),
          a10, f32(10, 3))

    print("--- reductions and dot_general ---")
    check("reduce over kept and split dimensions", 4,
          lambda a: (a.sum(axis=0), a.max(axis=1), a.min(), a.sum()), a10)
    check("reduce, uneven blocks and idle ranks", 6,
          lambda a: (jnp.sum(a * a, axis=0), jnp.max(a)), a10)
    check("max, idle ranks", 6, lambda a: jnp.max(a), a10)
    check("sum, idle ranks", 6, lambda a: jnp.sum(a), a10)
    check("max, 4 ranks", 4, lambda a: jnp.max(a * 2.0), a10)
    # maximum / minimum are idempotent: any init combines.
    check("max and min with other inits", 4,
          lambda a: (lax.reduce(a, np.float32(0.5), lax.max, (0,)),
                     lax.reduce(a * 3.0, np.float32(-0.25), lax.min, (0, 1))),
          a10)
    check("dot, rows split", 4, lambda a, w: a @ w, a10, f32(6, 5))
    check("dot, contraction split", 4, lambda x, y: x @ y,
          f32(3, 40), f32(40, 2), rtol=1e-4)
    check("dot, batched", 4,
          lambda x, y: jnp.einsum("bij,bjk->bik", x, y),
          f32(4, 5, 6), f32(4, 6, 3), rtol=1e-4)
    check("dot, both split differently", 4,
          lambda x, y: (x * 2.0) @ (y + 1.0), f32(9, 7), f32(7, 8),
          rtol=1e-4)

    check("dot, streamed free operand", 4,
          lambda a, b: jnp.einsum("ik,jk->ij", a * 2.0, b * 3.0),
          f32(12, 5), f32(16, 5), rtol=1e-4)
    # a + a.T ties a's rows and columns to b's rows: all split alike, so b
    # is split along the contraction while the lhs is not.
    check("dot, streamed contraction", 4,
          lambda a, b: (a + a.T) @ (b + 1.0), f32(16, 16), f32(16, 3),
          rtol=1e-4)
    # Scores of a sequence against itself (q k^T): both operands split by
    # the same token blocks, batches matched round by round.
    check("dot, batched, streamed", 4,
          lambda x: jnp.einsum("bik,bjk->bij", x * 2.0, x + 1.0),
          f32(2, 8, 5), rtol=1e-4)
    check("dot, streamed, idle ranks", 6,
          lambda a, b: jnp.einsum("ik,jk->ij", a * 2.0, b * 3.0),
          f32(10, 5), f32(9, 5), rtol=1e-4)

    print("--- gather, dynamic slices, loops ---")
    table = f32(20, 4)
    idx = np.array([3, 19, 0, 7, 7, 12, 5], dtype=np.int32)
    check("gather rows of a split table", 4,
          lambda t, i: jnp.take(t, i, axis=0) * 2.0, table, idx)
    check("gather, idle ranks", 6,
          lambda t, i: jnp.take(t, i, axis=0) + 1.0, table, idx)
    check("dynamic_slice of a split tensor", 4,
          lambda t, s: lax.dynamic_slice(t, (s, 1), (6, 3)) * 2.0,
          table, np.int32(9))
    check("dynamic_update_slice into a split tensor", 4,
          lambda t, r, s: lax.dynamic_update_slice(t * 1.0, r, (s, 0)),
          table, f32(3, 4), np.int32(11))

    def blocks(t):
        def body(i, acc):
            blk = lax.dynamic_slice(t, (i * 5, 0), (5, 4))
            return acc + jnp.sum(blk * blk, axis=0)
        return lax.fori_loop(0, 4, body, jnp.zeros(4, jnp.float32))
    check("while over blocks of a split tensor", 4, blocks, table)

    def scan_write(t, rows):
        def body(i, c):
            r = lax.dynamic_slice(rows, (i, 0), (1, 4))
            return lax.dynamic_update_slice(c, r * 2.0, (i * 3, 0))
        return lax.fori_loop(0, 6, body, t)
    check("while writing a split carry", 4, scan_write, table, f32(6, 4))

    def decay(x, a):
        return lax.fori_loop(0, 3, lambda i, s: s * 0.5 + a, x)
    check("while with split state", 4, decay, a10, a10)

    # A sort along columns splits along its batch dimension; a 1-D sort of
    # a split vector gathers it whole first.
    check("sort along a split dimension", 4,
          lambda a: jnp.sort(a * 2.0, axis=0) + 1.0, a10)
    check("1-D sort of a split vector (gathered whole)", 4,
          lambda v: jnp.sort(v * 2.0) + 1.0, f32(40))

    print("--- several results on one group, triangular_solve by rows ---")

    def two_out(t, x):
        c = lax.fori_loop(0, 3, lambda i, s: s * 0.5 + x, t)
        return c * 2.0, jnp.sum(c, axis=1), c + 1.0
    check("three results sharing a loop", 4, two_out, a10, a10)

    def lower_unit(n, *batch):
        return (0.3 * rng.standard_normal((*batch, n, n))).astype(np.float32)

    def trsm(a, b):
        return lax.linalg.triangular_solve(a, b, left_side=True, lower=True,
                                           unit_diagonal=True)
    check("triangular_solve, rows split", 4, trsm, lower_unit(16),
          f32(16, 4), rtol=1e-4)
    check("triangular_solve, batch and rows split", 6, trsm,
          lower_unit(8, 3), f32(3, 8, 2), rtol=1e-4)
    check("triangular_solve, rows split, non-unit diagonal", 4,
          lambda a, b: lax.linalg.triangular_solve(
              a, b, left_side=True, lower=True),
          lower_unit(16) + 3.0 * np.eye(16, dtype=np.float32), f32(16, 4),
          rtol=1e-4)

    # Fail if any requested name was not executed (typo in the filter).
    missing = only - executed
    if missing:
        print(f"BAD: requested but not executed: {sorted(missing)}")
        failures += 1
    # Fail if a filter was given but zero tests matched.
    if only and not executed:
        print("BAD: filter matched zero tests")
        failures += 1

    print("ALL OK" if failures == 0 else f"{failures} BAD")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
