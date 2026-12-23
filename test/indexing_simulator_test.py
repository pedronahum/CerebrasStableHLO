#!/usr/bin/env python3
"""Indexing ops of the generic lowering (DESIGN.md §3.4) against JAX's CPU
backend, on the WSE simulator: gather, scatter (set / add / max combiners,
dropped out-of-range windows), dynamic_slice and dynamic_update_slice
(clamped starts). Indices are runtime inputs, so every index — including
negative and out-of-range ones — is resolved on the PE.

    CerebrasStableHLO/.venv/bin/python test/indexing_simulator_test.py
"""
from __future__ import annotations

import os
import sys

import numpy as np


def main() -> int:
    os.environ["CEREBRASSTABLEHLO_BACKEND"] = "simulator"
    os.environ["CEREBRASSTABLEHLO_LOWERING"] = "generic"
    import jax
    import jax.numpy as jnp
    from jax import lax

    wafer = jax.devices()[0]
    if wafer.platform != "cerebrasstablehlo":
        print(f"  BAD: expected cerebrasstablehlo, got {wafer}")
        return 1
    cpu = jax.devices("cpu")[0]

    def run(fn, *args):
        got = jax.jit(fn, device=wafer)(*args)
        want = jax.jit(fn, device=cpu)(*[jax.device_put(np.asarray(a), cpu)
                                         for a in args])
        return ([np.asarray(g) for g in got], [np.asarray(w) for w in want])

    failures = 0

    def check(name, got, want, ulps=0.0):
        nonlocal failures
        ok = got.shape == want.shape and got.dtype == want.dtype
        if ok and np.issubdtype(want.dtype, np.floating):
            if ulps == 0.0:
                close = np.array_equal(got.view(np.uint32),
                                       want.view(np.uint32))
            else:
                tol = ulps * np.spacing(np.abs(want))
                close = np.all((got == want) | (np.abs(got - want) <= tol))
            ok = bool(close)
        elif ok:
            ok = np.array_equal(got, want)
        print(f"  {'OK ' if ok else 'BAD'} {name}")
        if not ok:
            print(f"      got  {got.ravel()[:16]}\n      want {want.ravel()[:16]}")
            failures += 1

    rng = np.random.default_rng(1)
    table = rng.standard_normal((6, 5)).astype(np.float32)
    ids = np.array([0, 5, 2, 2, -1, 9, 3], np.int32)
    cube = rng.standard_normal((4, 3, 5)).astype(np.float32)
    pairs = np.array([[1, 0], [3, 2], [0, 4], [7, -3]], np.int32)
    itab = rng.integers(-50, 50, (6, 5)).astype(np.int32)

    # --- gather ----------------------------------------------------------
    def gathers(t, i, c, p, it):
        dn2 = lax.GatherDimensionNumbers(offset_dims=(1, 2),
                                         collapsed_slice_dims=(0,),
                                         start_index_map=(0, 1))
        return (
            t[jnp.clip(i, 0, 5)],                       # embedding rows
            jnp.take(t, i, axis=0, mode="clip"),         # clamped ids
            jnp.take(t, i, axis=0, mode="fill"),         # NaN-filled ids
            jnp.take(t, i, axis=1, mode="clip"),         # columns
            lax.gather(c, p, dn2, (1, 2, 5),
                       mode=lax.GatherScatterMode.CLIP),  # 2-d starts
            jnp.take_along_axis(t, jnp.clip(i[:5], 0, 4)[None, :]
                                .repeat(6, 0), axis=1),  # batched
            it[jnp.clip(i, 0, 5)],                      # i32 table
            (t > 0)[jnp.clip(i, 0, 5)],                 # i1 table
        )

    print("\n--- gather (exact) ---")
    got, want = run(gathers, table, ids, cube, pairs, itab)
    names = ["rows", "take clip", "take fill", "take axis 1", "2-d starts",
             "take_along_axis", "i32 rows", "i1 rows"]
    for n, g, w in zip(names, got, want, strict=True):
        check(n, g, w)

    # --- scatter ---------------------------------------------------------
    upd = rng.standard_normal((7, 5)).astype(np.float32)
    base = rng.standard_normal((6, 5)).astype(np.float32)
    small = np.array([1, 4, 1, 0, 1, 2, 3], np.int32)

    def scatters(b, i, u, s, c, p):
        return (
            jnp.zeros((6, 5), jnp.float32).at[s].add(u),     # duplicates
            b.at[i].add(u, mode="drop"),                     # OOB dropped
            b.at[s[1::2]].set(u[:3]),                     # unique rows
            b.at[s].max(u),
            c.at[p[:, 0], p[:, 1]].add(1.0, mode="drop"),    # 2-d starts
            jnp.zeros((6,), jnp.int32).at[s].add(1),         # histogram
            # in place over an argument whose reshape is still alive
            alias_case(b, s, u),
        )

    def alias_case(b, s, u):
        r = b.reshape(5, 6)
        y = b.at[s].add(u)
        return y.reshape(5, 6) * 2.0 + r

    print("\n--- scatter ---")
    got, want = run(scatters, base, ids, upd, small, cube, pairs)
    names = ["add duplicates", "add drop OOB", "set", "max", "2-d add",
             "i32 histogram", "in place vs live alias"]
    for n, g, w in zip(names, got, want, strict=True):
        check(n, g, w, ulps=0.0 if n in ("set", "max", "i32 histogram") else 4.0)

    # --- dynamic_slice / dynamic_update_slice -----------------------------
    starts = np.array([2, -3, 9, 1], np.int32)

    def dyn(c, s, t):
        u = jnp.full((2, 2, 3), 7.0, jnp.float32)
        return (
            lax.dynamic_slice(c, (s[0], s[3], s[0]), (2, 2, 3)),
            lax.dynamic_slice(c, (s[1], s[2], s[3]), (2, 2, 3)),  # clamped
            lax.dynamic_slice(t, (s[0], 0), (3, 5)),
            lax.dynamic_update_slice(c, u, (s[0], s[3], s[0])),
            lax.dynamic_update_slice(c, u, (s[2], s[1], s[2])),  # clamped
            lax.dynamic_update_slice(t, t[:1] * 2.0, (s[3], 0)),
            lax.dynamic_index_in_dim(c, s[3], axis=1, keepdims=False),
        )

    print("\n--- dynamic_slice / dynamic_update_slice (exact) ---")
    got, want = run(dyn, cube, starts, table)
    names = ["ds", "ds clamped", "ds 2-d", "dus", "dus clamped", "dus row",
             "dynamic index"]
    for n, g, w in zip(names, got, want, strict=True):
        check(n, g, w)

    # --- while (loop state on the PE) ---------------------------------------
    def loops(c, s, t):
        def fill(i, acc):          # dynamic_slice + dynamic_update_slice
            row = lax.dynamic_slice(t, (i, 0), (1, 5))
            return lax.dynamic_update_slice(acc, row * 2.0, (5 - i, 0))
        def swap(_, ab):           # the body returns its state permuted
            a, b = ab
            return b, a + b
        def outer(i, acc):         # nested loops, outer argument in the body
            def inner(j, a2):
                return a2.at[j].add(t[i % 6, j] * (i + 1))
            return lax.fori_loop(0, 4, inner, acc)
        def cond(st):              # data-dependent trip count
            return (st[0].sum() < 1000.0) & (st[1] < 50)
        def grow(st):
            return st[0] * 1.5 + 1.0, st[1] + 1
        return (
            lax.fori_loop(0, 6, fill, jnp.zeros((6, 5), jnp.float32)),
            lax.fori_loop(0, 7, swap, (t[0], t[1]))[0],
            lax.fori_loop(0, 3, outer, jnp.zeros((5,), jnp.float32)),
            lax.while_loop(cond, grow, (jnp.abs(t[2]), jnp.int32(0)))[0],
            lax.while_loop(cond, grow, (jnp.abs(t[2]), jnp.int32(0)))[1],
            lax.fori_loop(0, 4, lambda i, x: jnp.roll(x, s[3]) + c[0, 0, i],
                          t[3]),
        )

    print("\n--- while ---")
    got, want = run(loops, cube, starts, table)
    names = ["ds/dus loop", "permuted state", "nested loops", "while value",
             "while count", "roll loop"]
    for n, g, w in zip(names, got, want, strict=True):
        check(n, g, w, ulps=0.0 if n in ("ds/dus loop", "while count") else 8.0)

    print(f"\n{'ALL OK' if failures == 0 else f'{failures} FAILED'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
