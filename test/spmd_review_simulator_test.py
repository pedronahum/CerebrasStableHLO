#!/usr/bin/env python3
"""SPMD groups (DESIGN.md §3.5): edge cases from the stage's review.

spmd_simulator_test.py checks every distributed path on its main line;
this file aims at the corners a review of the stage found worth checking
against XLA:CPU on the simulator, with every program forced onto a small
group (CEREBRASSTABLEHLO_SPMD_RANKS) and tensors of more than 8 words split:

- reductions over a split dimension whose partials combine through the
  group, for every combine and element type the importer accepts (narrow
  integers wrap, unsigned compares, booleans), and the reductions that must
  gather their input whole instead (an add whose init is not its identity,
  a variadic argmax);
- runtime windows at the edges: dynamic_slice / dynamic_update_slice with a
  start the spec clamps, gather with clipped indices, scatter-add with
  repeated indices;
- moves of a split dimension: reverse, strided slice, interior and negative
  padding, a prefix sum (reduce_window), uneven concatenation;
- a loop whose condition comes from a reduction over split data (every rank
  must take the same trip count).

    CerebrasStableHLO/.venv/bin/python test/spmd_review_simulator_test.py [name...]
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

    def check(name, ranks, fn, *args, rtol=1e-5):
        nonlocal failures
        if only and name not in only:
            return
        executed.add(name)
        os.environ["CEREBRASSTABLEHLO_SPMD_RANKS"] = str(ranks)
        try:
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
                ok &= bool(np.allclose(g, w, rtol=rtol, atol=rtol,
                                       equal_nan=True))
            else:
                ok &= bool(np.array_equal(g, w))
        print(f"  {'OK ' if ok else 'BAD'} {name} ({ranks} ranks)", flush=True)
        if not ok:
            for g, w in zip(got, want, strict=True):
                if g.shape != w.shape or g.dtype != w.dtype:
                    print(f"      {g.shape} {g.dtype} vs {w.shape} {w.dtype}")
                    continue
                bad = np.flatnonzero(~np.isclose(g, w, rtol=rtol, atol=rtol)
                                     if g.dtype.kind == "f" else g != w)
                print(f"      {bad.size} of {g.size} differ, first at "
                      f"{[np.unravel_index(b, g.shape) for b in bad[:4]]}")
                print(f"      got  {g.ravel()[bad[:6]]}\n"
                      f"      want {w.ravel()[bad[:6]]}")
            failures += 1

    rng = np.random.default_rng(11)
    f32 = lambda *s: rng.standard_normal(s).astype(np.float32)  # noqa: E731
    a10 = f32(10, 6)

    print("--- reductions over a split dimension ---", flush=True)
    i8 = rng.integers(60, 127, size=(40,), dtype=np.int8)
    check("int8 sum wraps", 4,
          lambda x: lax.reduce(x, np.int8(0), lax.add, (0,)), i8)
    check("int8 sum wraps, idle ranks", 6,
          lambda x: lax.reduce(x * np.int8(1), np.int8(0), lax.add, (0,)), i8)
    i16 = rng.integers(20000, 32000, size=(12, 4), dtype=np.int16)
    check("int16 product wraps", 4,
          lambda x: lax.reduce(x, np.int16(1), lax.mul, (0,)), i16)
    u8 = rng.integers(0, 255, size=(40,), dtype=np.uint8)
    check("uint8 sum wraps", 4,
          lambda x: lax.reduce(x, np.uint8(0), lax.add, (0,)), u8)
    check("uint8 max and min", 4,
          lambda x: (jnp.max(x), jnp.min(x)), u8)
    u32 = rng.integers(0, 2**32 - 1, size=(40,), dtype=np.uint32)
    check("uint32 max and min", 4,
          lambda x: (jnp.max(x), jnp.min(x)), u32)
    i32 = rng.integers(-1000, 1000, size=(10, 6), dtype=np.int32)
    check("int32 sum, max, product", 4,
          lambda x: (jnp.sum(x, axis=0), jnp.max(x),
                     lax.reduce(x % 3 + 1, np.int32(1), lax.mul, (0,))), i32)
    bl = rng.standard_normal((10, 6)) > 0.3
    check("any and all", 4,
          lambda b: (jnp.any(b, axis=0), jnp.all(b), jnp.any(b)), bl)
    check("xor reduce", 4,
          lambda x: lax.reduce(x, np.int32(0), lax.bitwise_xor, (0,)), i32)
    check("product, f32", 4,
          lambda a: jnp.prod(1.0 + 0.1 * a, axis=0), a10)
    check("add with a non-identity init (gathered)", 4,
          lambda a: lax.reduce(a, np.float32(1.5), lax.add, (0,)), a10)
    check("add with a non-identity init, all dims", 6,
          lambda a: lax.reduce(a, np.float32(-2.0), lax.add, (0, 1)), a10)
    check("argmax over a split dimension", 4,
          lambda a: (jnp.argmax(a, axis=0), jnp.argmin(a)), a10)
    bf = f32(40, 3).astype(jnp.bfloat16)
    check("bf16 sum over a split dimension", 4,
          lambda x: jnp.sum(x, axis=0), bf, rtol=2e-2)
    check("max with NaN", 4,
          lambda a: jnp.max(jnp.where(a > 1.5, jnp.nan, a), axis=0), a10)
    check("int32 dot, contraction split", 4,
          lambda x, y: x @ y,
          rng.integers(-50, 50, (3, 40), dtype=np.int32),
          rng.integers(-50, 50, (40, 2), dtype=np.int32))

    print("--- runtime windows at the edges ---", flush=True)
    table = f32(20, 4)
    for s in (18, -3, 14):
        check(f"dynamic_slice clamped start {s}", 4,
              lambda t, s: lax.dynamic_slice(t, (s, 1), (6, 3)) * 2.0,
              table, np.int32(s))
    check("dynamic_update_slice clamped start", 4,
          lambda t, r, s: lax.dynamic_update_slice(t * 1.0, r, (s, 0)),
          table, f32(3, 4), np.int32(19))
    check("dynamic_update_slice negative start", 6,
          lambda t, r, s: lax.dynamic_update_slice(t * 1.0, r, (s, 0)),
          table, f32(5, 4), np.int32(-7))
    cidx = np.array([25, -4, 0, 19, 7, 30, 3], dtype=np.int32)
    check("gather with clipped indices", 4,
          lambda t, i: jnp.take(t, i, axis=0, mode="clip") * 2.0,
          table, cidx)
    check("gather with filled out-of-bounds indices", 4,
          lambda t, i: jnp.take(t, i, axis=0, mode="fill",
                                fill_value=-1.0) + 1.0,
          table, cidx)
    didx = np.array([3, 17, 3, 0, 17, 3], dtype=np.int32)
    check("scatter-add with repeated indices", 4,
          lambda t, i, r: (t * 1.0).at[i].add(r),
          table, didx, f32(6, 4))
    check("scatter-add with repeated indices, idle ranks", 6,
          lambda t, i, r: (t * 1.0).at[i].add(r),
          table, didx, f32(6, 4))
    check("scatter-max with repeated indices", 4,
          lambda t, i, r: (t * 1.0).at[i].max(r),
          table, didx, f32(6, 4))

    print("--- moves of a split dimension ---", flush=True)
    check("reverse", 4, lambda a: jnp.flip(a * 2.0, axis=0) + a, a10)
    check("reverse, idle ranks", 6, lambda a: jnp.flip(a, axis=(0, 1)) * 3.0,
          a10)
    check("strided slice", 4, lambda a: a[1::3] * 2.0, f32(20, 3))
    check("strided slice along a whole dimension", 4,
          lambda a: (a * 2.0)[:, 1::2] + 1.0, f32(16, 9))
    check("interior padding", 4,
          lambda a: lax.pad(a * 2.0, np.float32(0.5),
                            [(1, 2, 1), (0, 0, 0)]), a10)
    check("negative padding", 4,
          lambda a: lax.pad(a + 1.0, np.float32(0.0),
                            [(-2, 3, 0), (0, -1, 0)]), a10)
    check("prefix sum", 4, lambda a: jnp.cumsum(a, axis=0), a10)
    check("max pool along a split dimension", 4,
          lambda a: lax.reduce_window(a, -jnp.inf, lax.max, (3, 1), (2, 1),
                                      "SAME"), f32(20, 3))
    check("uneven concatenate", 6,
          lambda a, b, c: jnp.concatenate([a, b * 2.0, c], axis=0) - 1.0,
          f32(7, 3), f32(11, 3), f32(2, 3))
    check("transpose of a split value, reduced", 4,
          lambda a: jnp.sum(a.T * 2.0, axis=1), f32(16, 5))
    check("roll", 4, lambda a: jnp.roll(a, 3, axis=0) * 2.0, a10)

    # 11 rows on 4 ranks: blocks of 3, 3, 3 and 2 (a partial last block).
    a11 = f32(11, 5)
    check("local pad, partial last block", 4,
          lambda a: (jnp.pad(a * 2.0, ((0, 1), (0, 0)), constant_values=4.0),
                     lax.pad(a + 1.0, np.float32(0.0),
                             [(0, -1, 0), (0, 0, 0)])), a11)
    check("slices of a partial last block", 4,
          lambda a: (a[:10] * 2.0, a[2:] + 1.0, a[:, 1:4] * 3.0), a11)
    check("dot, streamed, partial blocks", 4,
          lambda a, b: jnp.einsum("ik,jk->ij", a * 2.0, b * 3.0),
          a11, f32(13, 5), rtol=1e-4)
    check("reduce, two split dimensions combined", 6,
          lambda x: (jnp.sum(x * 2.0, axis=(0, 1)), jnp.max(x, axis=(0, 2))),
          f32(6, 8, 5))
    check("reshape of a partial last block", 4,
          lambda a: (a * 2.0).reshape(55) + 1.0, a11)

    print("--- loops ---", flush=True)

    def halve(x):
        def cond(s):
            return jnp.sum(jnp.abs(s)) > 1.0
        return lax.while_loop(cond, lambda s: s * 0.5, x)
    check("while on a reduction of split data", 4, halve, f32(40))
    check("while on a reduction of split data, idle ranks", 6, halve,
          f32(10, 6))

    def edge_slices(t):
        def body(i, acc):
            blk = lax.dynamic_slice(t, (i * 7 - 3, 0), (5, 4))
            return acc + blk
        return lax.fori_loop(0, 5, body, jnp.zeros((5, 4), jnp.float32))
    check("loop of clamped dynamic slices", 4, edge_slices, table)

    # Fail if any requested name was not executed (typo in the filter).
    missing = only - executed
    if missing:
        print(f"BAD: requested but not executed: {sorted(missing)}")
        failures += 1
    if only and not executed:
        print("BAD: filter matched zero tests")
        failures += 1

    print("ALL OK" if failures == 0 else f"{failures} BAD")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
