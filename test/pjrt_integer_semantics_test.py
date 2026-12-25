#!/usr/bin/env python3
"""Host-interpreter integer semantics regression tests (P0-16).

Covers two coupled fixes in lib/PJRT/Plugin.cpp:

1. mlirElementToPjrtType mapped ui8/ui16/ui32/ui64 onto the SIGNED PJRT
   types (isInteger(w) is width-only), silently reinterpreting every
   unsigned buffer — RNG keys, threefry state — as signed.
2. Integer binops/unary/compare/convert/reduce/scatter routed through
   double or f32, which loses every bit above 2^53 (double) or 2^24 (f32)
   and invokes UB on signed overflow. The threefry2x32 RNG (wrapping ui32
   add/mul, ui64 multiply) produced duplicate, wrong values.

References are numpy/Python integers with the same two's-complement
semantics (XLA CPU behavior, verified empirically against jax 0.10).
RNG outputs are cross-checked bit-exactly against the XLA CPU backend in a
subprocess; jax.random.normal additionally passes through erf_inv, a
transcendental where the host libm and XLA's polynomial may differ by a
few ulps, so it is checked with an ulp bound instead.

Batch E adds float→int convert coverage: out-of-range/NaN/inf inputs must
saturate / map to 0 exactly like XLA CPU (a plain C++ cast is UB there and
x86 does not match XLA), cross-checked against the same CPU subprocess
plus hardcoded spot values.

Run: env -u CEREBRASSTABLEHLO_BACKEND .venv/bin/python test/pjrt_integer_semantics_test.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402  (after the x64 config update)

_FAILED: list[str] = []


def check_exact(name: str, got, want) -> None:
    """Dtype-identical AND bit-identical comparison."""
    g = np.asarray(got)
    w = np.asarray(want)
    if g.dtype != w.dtype:
        print(f"  BAD {name}: dtype {g.dtype} vs {w.dtype}")
        _FAILED.append(name)
        return
    if g.shape != w.shape:
        print(f"  BAD {name}: shape {g.shape} vs {w.shape}")
        _FAILED.append(name)
        return
    if g.tobytes() != w.tobytes():
        print(f"  BAD {name}: values differ\n    got  {g.ravel()[:6]}\n    want {w.ravel()[:6]}")
        _FAILED.append(name)
        return
    print(f"  OK  {name}")


def wrap(v: int, w: int, signed: bool) -> int:
    v &= (1 << w) - 1
    if signed and v >= (1 << (w - 1)):
        v -= 1 << w
    return v


def xla_div(a: int, b: int, w: int, signed: bool) -> int:
    """XLA CPU integer divide: truncating; b==0 → all-ones; INT_MIN/-1 wraps."""
    if b == 0:
        return wrap(-1, w, signed)
    if signed and a == -(1 << (w - 1)) and b == -1:
        return wrap(a, w, signed)
    q = abs(a) // abs(b)
    if (a < 0) != (b < 0):
        q = -q
    return wrap(q, w, signed)


def xla_rem(a: int, b: int, w: int, signed: bool) -> int:
    """XLA CPU integer remainder: sign follows dividend; b==0 → a; INT_MIN%-1 → 0."""
    if b == 0:
        return wrap(a, w, signed)
    if signed and b == -1:
        return 0
    r = abs(a) % abs(b)
    if a < 0:
        r = -r
    return wrap(r, w, signed)


def ulps(g: np.ndarray, w: np.ndarray) -> int:
    """Max ulp distance between two same-dtype float arrays."""
    gi = g.view(np.int64) if g.dtype == np.float64 else g.view(np.int32)
    wi = w.view(np.int64) if w.dtype == np.float64 else w.view(np.int32)

    def ordered(v):
        return np.where(v < 0, np.iinfo(v.dtype).min - v, v)

    return int(np.abs(ordered(gi) - ordered(wi)).max())


_CPU_CHILD = r"""
import json
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
out = {}
for seed in (0, 42):
    key = jax.random.PRNGKey(seed)
    for name, fn in (
        ("bits", lambda k: jax.random.bits(k, (8,), dtype=jnp.uint32)),
        ("uniform", lambda k: jax.random.uniform(k, (3, 4))),
        ("normal", lambda k: jax.random.normal(k, (3, 4))),
        ("randint", lambda k: jax.random.randint(k, (3, 4), 0, 100, dtype=jnp.int32)),
        ("bernoulli", lambda k: jax.random.bernoulli(k, 0.3, (3, 4))),
        ("permutation", lambda k: jax.random.permutation(k, 10)),
    ):
        a = np.asarray(fn(key))
        out[f"{name}_{seed}"] = {"dtype": str(a.dtype), "data": a.tolist()}

# float→int convert table (Batch E): saturate + NaN→0, XLA CPU reference.
vals = [1e30, -1e30, float("nan"), float("inf"), float("-inf"), 3.7, -3.7, 0.0,
        127.9, 128.0, -128.9, 255.9, 256.0, 2147483647.0, 2147483648.0,
        -2147483648.9, 9.3e18, -9.3e18, 1.9e19]
for src_dt, tag in ((jnp.float64, "f64"), (jnp.float32, "f32")):
    src = jnp.array(vals, dtype=src_dt)
    for dt in (jnp.int8, jnp.uint8, jnp.int16, jnp.uint16, jnp.int32,
               jnp.uint32, jnp.int64, jnp.uint64):
        a = np.asarray(src.astype(dt))
        out[f"f2i_{tag}_{np.dtype(dt).name}"] = {"dtype": str(a.dtype), "data": a.tolist()}

# int->float convert table (Batch L): i64/u64 -> f32 rounds ONCE from the
# integer (XLA SIToFP); the double-routed path double-rounds. Values are
# the constructed double-rounding edge cases plus boundaries.
i2f = [9007199791611905, 9007200865353727, 9007201939095553, 9007203012837375,
       18014399583223809, 18014399583223810, (1 << 53) + (1 << 29) + 1,
       (1 << 55) + (1 << 31) + 1, (1 << 60) + (1 << 36) + 1,
       (1 << 62) + (1 << 38) + 3, 0, 1, -1, 2**24 - 1, 2**24, 2**24 + 1,
       2**53 - 1, 2**53, 2**53 + 1, 2**63 - 1, -(2**63)]
src = jnp.array([v for v in i2f if -(2**63) <= v < 2**63], dtype=jnp.int64)
a = np.asarray(src.astype(jnp.float32))
out["i2f_s64_f32"] = {"dtype": str(a.dtype), "data": a.tolist()}
usrc = jnp.array([v % (1 << 64) for v in i2f], dtype=jnp.uint64)
a = np.asarray(usrc.astype(jnp.float32))
out["i2f_u64_f32"] = {"dtype": str(a.dtype), "data": a.tolist()}
print(json.dumps(out))
"""


def cpu_rng_reference() -> dict:
    env = dict(os.environ)
    env.pop("CEREBRASSTABLEHLO_BACKEND", None)
    env["JAX_PLATFORMS"] = "cpu"
    r = subprocess.run([sys.executable, "-c", _CPU_CHILD],
                       capture_output=True, text=True, env=env, timeout=300)
    if r.returncode != 0:
        raise RuntimeError(f"CPU reference subprocess failed: {r.stderr[-400:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def main() -> int:
    devs = jax.devices()
    print(f"devices: {devs}")
    if not devs or devs[0].platform != "cerebrasstablehlo":
        print(f"  BAD: expected cerebrasstablehlo, got {devs}")
        return 1

    i8, u8 = jnp.int8, jnp.uint8
    i16, u16 = jnp.int16, jnp.uint16
    i32, u32 = jnp.int32, jnp.uint32
    i64, u64 = jnp.int64, jnp.uint64
    A = lambda v, dt: jnp.array([v], dt)

    # --- unsigned dtype preservation (regression: ui32/ui64 mapped onto
    # S32/S64, so every unsigned buffer came back signed) ---
    check_exact("dtype_u32_add", A(1, u32) + A(2, u32), np.array([3], np.uint32))
    check_exact("dtype_u64_add", A(1, u64) + A(2, u64), np.array([3], np.uint64))
    check_exact("dtype_u16_mul", A(3, u16) * A(3, u16), np.array([9], np.uint16))
    check_exact("dtype_u8_sub", A(3, u8) - A(1, u8), np.array([2], np.uint8))
    check_exact("dtype_u32_identity", jnp.array([1, 2, 3], u32) + 0,
                np.array([1, 2, 3], np.uint32))

    # --- wrapping arithmetic (regression: double routing lost bits above
    # 2^53 and signed overflow through double is UB) ---
    check_exact("wrap_u32_add", A(np.iinfo(np.uint32).max, u32) + A(1, u32),
                np.array([0], np.uint32))
    check_exact("wrap_u64_mul", A(2**63, u64) * A(2, u64), np.array([0], np.uint64))
    check_exact("wrap_s32_add", A(np.iinfo(np.int32).max, i32) + A(1, i32),
                np.array([np.iinfo(np.int32).min], np.int32))
    check_exact("wrap_s32_sub", A(np.iinfo(np.int32).min, i32) - A(1, i32),
                np.array([np.iinfo(np.int32).max], np.int32))
    check_exact("wrap_u8_add", A(200, u8) + A(100, u8), np.array([44], np.uint8))
    check_exact("wrap_s16_mul", A(300, i16) * A(300, i16),
                np.array([wrap(90000, 16, True)], np.int16))

    # --- integer clamp: reversed bounds and >2^53 precision (Tier 1.2
    # regression: sequential min(max(x,lo),hi) on native integer bits;
    # computing both comparisons before updating v gave wrong results for
    # reversed bounds, and the double round-trip lost precision above 2^53) ---
    # Reversed bounds: clamp(min=10, x=-1, max=0) — sequential application
    # gives max(-1,10)=10 then min(10,0)=0. The old parallel-comparison code
    # gave 10 (wrong).
    check_exact("clamp_reversed_s32",
                jnp.clip(jnp.array([-1, 5, 15], i32), 10, 0),
                np.array([0, 0, 0], np.int32))
    # Normal bounds still work
    check_exact("clamp_normal_s32",
                jnp.clip(jnp.array([-5, 5, 15], i32), 0, 10),
                np.array([0, 5, 10], np.int32))
    # >2^53 precision: i64 values above 2^53 must not lose bits through a
    # double round-trip. 2^53+1 is not representable as f64.
    big = (1 << 53) + 1  # 9007199254740993
    check_exact("clamp_big_s64",
                jnp.clip(jnp.array([big, big + 100, 0], i64),
                         big - 10, big + 10),
                np.array([big, big + 10, big - 10], np.int64))
    # Unsigned clamp with reversed bounds
    check_exact("clamp_reversed_u32",
                jnp.clip(jnp.array([5, 100, 200], u32), 150, 50),
                np.array([50, 50, 50], np.uint32))
    check_exact("wrap_u64_add_big",
                A(0xDEADBEEFCAFEF00D, u64) + A(0x1234567890ABCDEF, u64),
                np.array([wrap(0xDEADBEEFCAFEF00D + 0x1234567890ABCDEF, 64, False)], np.uint64))

    # --- divide/remainder edge cases (XLA CPU semantics) ---
    for dt, np_dt, w, signed, nm in (
            (i32, np.int32, 32, True, "s32"), (u32, np.uint32, 32, False, "u32"),
            (i64, np.int64, 64, True, "s64"), (u64, np.uint64, 64, False, "u64")):
        lo = -(1 << (w - 1)) if signed else 0
        hi = (1 << (w - 1)) - 1 if signed else (1 << w) - 1
        cases = [(5, 0), (5, 3), (lo, -1 if signed else 1), (hi, 3)]
        if signed:
            cases += [(-7, 2), (7, -2), (-7, -2), (lo, 1)]
        for a, b in cases:
            av = wrap(a, w, signed)
            bv = wrap(b, w, signed)
            check_exact(f"div_{nm}_{a}_{b}",
                        jax.lax.div(A(av, dt), A(bv, dt)),
                        np.array([xla_div(av, bv, w, signed)], dtype=np_dt))
            check_exact(f"rem_{nm}_{a}_{b}",
                        jax.lax.rem(A(av, dt), A(bv, dt)),
                        np.array([xla_rem(av, bv, w, signed)], dtype=np_dt))

    # --- converts: modular narrowing, sign/zero-extending widening ---
    check_exact("cvt_u64_u32", A(2**32 + 5, u64).astype(u32), np.array([5], np.uint32))
    check_exact("cvt_s32_u64", A(-1, i32).astype(u64),
                np.array([np.iinfo(np.uint64).max], np.uint64))
    check_exact("cvt_u64_s32", A(np.iinfo(np.uint64).max, u64).astype(i32),
                np.array([-1], np.int32))
    check_exact("cvt_s64_u32", A(-1, i64).astype(u32),
                np.array([np.iinfo(np.uint32).max], np.uint32))
    check_exact("cvt_u32_s32", A(np.iinfo(np.uint32).max, u32).astype(i32),
                np.array([-1], np.int32))
    check_exact("cvt_s32_u32", A(-1, i32).astype(u32),
                np.array([np.iinfo(np.uint32).max], np.uint32))
    check_exact("cvt_u8_s32", A(200, u8).astype(i32), np.array([200], np.int32))
    check_exact("cvt_s32_u8", A(-1, i32).astype(u8), np.array([255], np.uint8))
    check_exact("cvt_s16_u16", A(-2, i16).astype(u16), np.array([65534], np.uint16))
    check_exact("cvt_pred_s32", jnp.array([True]).astype(i32), np.array([1], np.int32))
    check_exact("cvt_s32_pred", A(2, i32).astype(jnp.bool_), np.array([True]))
    check_exact("cvt_f32_s32_trunc", A(3.7, jnp.float32).astype(i32), np.array([3], np.int32))
    check_exact("cvt_f32_s32_neg", A(-3.7, jnp.float32).astype(i32), np.array([-3], np.int32))

    # --- unary edges ---
    check_exact("abs_s32_min", jnp.abs(jnp.array([np.iinfo(np.int32).min], i32)),
                np.array([np.iinfo(np.int32).min], np.int32))
    check_exact("neg_u32", -A(3, u32),
                np.array([np.iinfo(np.uint32).max - 2], np.uint32))
    check_exact("neg_s32_min", -A(np.iinfo(np.int32).min, i32),
                np.array([np.iinfo(np.int32).min], np.int32))
    check_exact("sign_s32", jnp.sign(jnp.array([-3, 0, 5], i32)),
                np.array([-1, 0, 1], np.int32))
    check_exact("sign_u32", jnp.sign(jnp.array([0, 5], u32)), np.array([0, 1], np.uint32))

    # --- full-width compares and min/max (regression: double routing lost
    # the low bits of ui64 operands) ---
    check_exact("cmp_u64_gt", A(2**63, u64) > A(5, u64), np.array([True]))
    check_exact("cmp_u64_lt_adjacent", A(2**63, u64) < A(2**63 + 1, u64), np.array([True]))
    check_exact("cmp_u64_ge_adjacent", A(2**63 + 1, u64) >= A(2**63, u64), np.array([True]))
    check_exact("cmp_s64_lt", A(-5, i64) < A(3, i64), np.array([True]))
    check_exact("cmp_u32_eq", A(7, u32) == A(7, u32), np.array([True]))
    check_exact("max_u64_big", jnp.maximum(A(2**63, u64), A(2**63 + 100, u64)),
                np.array([2**63 + 100], np.uint64))
    check_exact("min_s64_big", jnp.minimum(A(-(2**63), i64), A(5, i64)),
                np.array([-(2**63)], np.int64))

    # --- bitwise ops on unsigned ---
    check_exact("and_u32", A(0xF0F0, u32) & A(0x0FF0, u32), np.array([0xF0F0 & 0x0FF0], np.uint32))
    check_exact("or_u32", A(0xF000, u32) | A(0x0FF0, u32), np.array([0xF000 | 0x0FF0], np.uint32))
    check_exact("xor_u32", A(0xFFFF, u32) ^ A(0x0FF0, u32), np.array([0xFFFF ^ 0x0FF0], np.uint32))
    check_exact("not_u32", ~A(0x0F0F, u32), np.array([wrap(~0x0F0F, 32, False)], np.uint32))

    # --- shifts on unsigned (extends the s32 coverage in pjrt_jax_coverage) ---
    check_exact("shl_u32_in_range", jax.lax.shift_left(A(1, u32), A(31, u32)),
                np.array([2**31], np.uint32))
    check_exact("shrl_u32", jax.lax.shift_right_logical(A(np.iinfo(np.uint32).max, u32), A(4, u32)),
                np.array([0x0FFFFFFF], np.uint32))
    check_exact("shl_u32_oob", jax.lax.shift_left(A(1, u32), A(32, u32)),
                np.array([0], np.uint32))

    # --- data movement with values above 2^24/2^53 (regression: several
    # dispatch sites round-tripped through f32, corrupting large integers) ---
    BIG32 = 0xDEADBEEF
    BIG64 = 0xDEADBEEFCAFEF00D
    check_exact("bcast_u64_big", jax.lax.broadcast_in_dim(A(BIG64, u64), (2, 2), (0,)),
                np.full((2, 2), BIG64, np.uint64))
    check_exact("concat_u64_big", jnp.concatenate([A(BIG64, u64), A(7, u64)]),
                np.array([BIG64, 7], np.uint64))
    check_exact("transpose_u64_big", jnp.array([[BIG64, 1], [2, 3]], u64).T,
                np.array([[BIG64, 2], [1, 3]], np.uint64))
    check_exact("reshape_u64_big", jnp.array([BIG64, 1, 2, 3], u64).reshape(2, 2),
                np.array([[BIG64, 1], [2, 3]], np.uint64))
    check_exact("rev_u64_big", jnp.array([BIG64, 1, 2], u64)[::-1],
                np.array([2, 1, BIG64], np.uint64))
    check_exact("select_u64_big",
                jnp.where(jnp.array([True, False]), jnp.array([BIG64, 2], u64),
                          jnp.array([3, 4], u64)),
                np.array([BIG64, 4], np.uint64))
    check_exact("gather_u64_big",
                jnp.array([BIG64, 20, 30, 40], u64)[jnp.array([0, 2], i32)],
                np.array([BIG64, 30], np.uint64))
    check_exact("slice_u64_big", jnp.array([BIG64, 1, 2, 3, 4], u64)[1:4],
                np.array([1, 2, 3], np.uint64))
    check_exact("pad_u64_big", jnp.pad(A(BIG64, u64), (1, 1)),
                np.array([0, BIG64, 0], np.uint64))
    check_exact("dynslice_u64_big",
                jax.lax.dynamic_slice_in_dim(jnp.array([BIG64, 1, 2, 3], u64), 1, 2),
                np.array([1, 2], np.uint64))
    check_exact("dynupdate_u64_big",
                jax.lax.dynamic_update_slice_in_dim(jnp.zeros((4,), u64), A(BIG64, u64), 2, axis=0),
                np.array([0, 0, BIG64, 0], np.uint64))
    check_exact("iota_u32", jax.lax.iota(u32, 5), np.arange(5, dtype=np.uint32))
    check_exact("iota_u64", jax.lax.iota(u64, 4), np.arange(4, dtype=np.uint64))

    # --- scatter with large/unsigned values (regression: the dispatch
    # round-tripped through f32, so u32/u64 scatter-adds silently no-opped
    # or corrupted; the executor itself was also float-typed) ---
    s_dn = jax.lax.ScatterDimensionNumbers(
        update_window_dims=(), inserted_window_dims=(0,),
        scatter_dims_to_operand_dims=(0,))
    s_idx = jnp.array([[0]], i32)
    check_exact("scatter_set_u64_big",
                jax.lax.scatter(jnp.zeros((3,), u64), s_idx, A(BIG64, u64), s_dn),
                np.array([BIG64, 0, 0], np.uint64))
    check_exact("scatter_add_u64_big",
                jax.lax.scatter_add(jnp.full((3,), BIG64, u64), s_idx, A(1, u64), s_dn),
                np.array([wrap(BIG64 + 1, 64, False), BIG64, BIG64], np.uint64))
    check_exact("scatter_add_u64_wrap",
                jax.lax.scatter_add(jnp.full((3,), np.iinfo(np.uint64).max, u64),
                                    s_idx, A(1, u64), s_dn),
                np.array([0, np.iinfo(np.uint64).max, np.iinfo(np.uint64).max], np.uint64))
    check_exact("scatter_add_u32_big",
                jax.lax.scatter_add(jnp.full((3,), BIG32, u32), s_idx, A(1, u32), s_dn),
                np.array([wrap(BIG32 + 1, 32, False), BIG32, BIG32], np.uint32))
    check_exact("scatter_add_s64_neg",
                jax.lax.scatter_add(jnp.full((3,), -5, i64), s_idx, A(-7, i64), s_dn),
                np.array([-12, -5, -5], np.int64))

    # --- reduces with large/unsigned values (regression: integer reduces
    # round-tripped through f32, losing every bit above 2^24). dtype= pins
    # the accumulation dtype (jnp.sum otherwise promotes to 64-bit). ---
    check_exact("reduce_sum_u32_big",
                jnp.sum(jnp.array([BIG32, BIG32], u32), dtype=u32),
                np.array(wrap(2 * BIG32, 32, False), np.uint32))
    check_exact("reduce_sum_u64_big",
                jnp.sum(jnp.array([BIG64, 1], u64), dtype=u64),
                np.array(wrap(BIG64 + 1, 64, False), np.uint64))
    check_exact("reduce_sum_u64_wrap",
                jnp.sum(jnp.array([np.iinfo(np.uint64).max, 2], u64), dtype=u64),
                np.array(1, np.uint64))
    check_exact("reduce_max_u64_big", jnp.max(jnp.array([BIG64, 5], u64)),
                np.array(BIG64, np.uint64))
    check_exact("reduce_min_s64_big", jnp.min(jnp.array([-(2**62), 5], i64)),
                np.array(-(2**62), np.int64))
    check_exact("reduce_prod_u32_wrap",
                jnp.prod(jnp.array([65536, 65536], u32), dtype=u32),
                np.array(0, np.uint32))
    check_exact("reduce_sum_s32_neg", jnp.sum(jnp.array([-5, 2], i32), dtype=i32),
                np.array(-3, np.int32))
    check_exact("reduce_2d_u64", jnp.sum(jnp.array([[BIG64, 1], [2, 3]], u64), axis=0),
                np.array([wrap(BIG64 + 2, 64, False), 4], np.uint64))
    check_exact("reduce_pred_and", jnp.all(jnp.array([True, True, False])),
                np.array(False))
    check_exact("reduce_pred_or", jnp.any(jnp.array([False, False, True])),
                np.array(True))

    # --- reduce_window with large/unsigned values ---
    check_exact("rw_sum_u64_big",
                jax.lax.reduce_window(jnp.array([BIG64, 1, 2, 3], u64), 0,
                                      jax.lax.add, (2,), (1,), "VALID"),
                np.array([wrap(BIG64 + 1, 64, False), 3, 5], np.uint64))
    check_exact("rw_sum_u32_wrap",
                jax.lax.reduce_window(jnp.array([np.iinfo(np.uint32).max, 2], u32), 0,
                                      jax.lax.add, (2,), (1,), "VALID"),
                np.array([1], np.uint32))
    check_exact("rw_max_s32",
                jax.lax.reduce_window(jnp.array([3, 7, 2, 9], i32),
                                      jnp.int32(np.iinfo(np.int32).min), jax.lax.max,
                                      (2,), (1,), "VALID"),
                np.array([7, 7, 9], np.int32))

    # --- float→int converts: saturate to range, NaN→0 (Batch E). Plain C++
    # casts are UB out of range, and x86's cvttsd2si returns the integer
    # indefinite value, which does not match XLA. Cross-checked bit-exactly
    # against XLA CPU, plus hardcoded spot values below. ---
    f2i_vals = [1e30, -1e30, float("nan"), float("inf"), float("-inf"), 3.7, -3.7,
                0.0, 127.9, 128.0, -128.9, 255.9, 256.0, 2147483647.0,
                2147483648.0, -2147483648.9, 9.3e18, -9.3e18, 1.9e19]
    try:
        ref = cpu_rng_reference()
    except Exception as e:
        print(f"  BAD cpu_reference: {e}")
        _FAILED.append("cpu_reference")
        ref = {}
    for tag, src_dt in (("f64", jnp.float64), ("f32", jnp.float32)):
        f2i_src = jnp.array(f2i_vals, dtype=src_dt)
        for dt in (i8, u8, i16, u16, i32, u32, i64, u64):
            name = f"f2i_{tag}_{np.dtype(dt).name}"
            r = ref.get(name)
            if r is None:
                continue
            w = np.array(r["data"], dtype=np.dtype(r["dtype"]))
            check_exact(name, f2i_src.astype(dt), w)
    # Hardcoded spot values (independent of the CPU subprocess): NaN→0,
    # ±inf and out-of-range saturate, negatives clamp to 0 for unsigned,
    # in-range values truncate toward zero.
    check_exact("f2i_nan_s32", jnp.array([float("nan")]).astype(i32),
                np.array([0], np.int32))
    check_exact("f2i_posinf_s32", jnp.array([float("inf")]).astype(i32),
                np.array([np.iinfo(np.int32).max], np.int32))
    check_exact("f2i_neginf_s32", jnp.array([float("-inf")]).astype(i32),
                np.array([np.iinfo(np.int32).min], np.int32))
    check_exact("f2i_huge_u8", jnp.array([1e30, -1e30]).astype(u8),
                np.array([255, 0], np.uint8))
    check_exact("f2i_neg_u64", jnp.array([-3.7]).astype(u64), np.array([0], np.uint64))
    check_exact("f2i_s64_sat", jnp.array([1e30, -1e30]).astype(i64),
                np.array([np.iinfo(np.int64).max, np.iinfo(np.int64).min], np.int64))
    check_exact("f2i_u64_sat", jnp.array([1e30]).astype(u64),
                np.array([np.iinfo(np.uint64).max], np.uint64))

    # --- int->float converts: i64/u64 -> f32 rounds ONCE from the integer
    # (Batch L). The double-routed path double-rounds: 2^54+2^30+1 must
    # give 2^54+2^31 (XLA SIToFP), not 2^54. Cross-checked bit-exactly
    # against the CPU subprocess, plus hardcoded spot values below. ---
    i2f_vals = [9007199791611905, 9007200865353727, 9007201939095553,
                9007203012837375, 18014399583223809, 18014399583223810,
                (1 << 53) + (1 << 29) + 1, (1 << 55) + (1 << 31) + 1,
                (1 << 60) + (1 << 36) + 1, (1 << 62) + (1 << 38) + 3,
                0, 1, -1, 2**24 - 1, 2**24, 2**24 + 1, 2**53 - 1, 2**53,
                2**53 + 1, 2**63 - 1, -(2**63)]
    for name, src_dt, vals in (
            ("i2f_s64_f32", i64, [v for v in i2f_vals if -(2**63) <= v < 2**63]),
            ("i2f_u64_f32", u64, [v % (1 << 64) for v in i2f_vals])):
        r = ref.get(name)
        if r is None:
            continue
        w = np.array(r["data"], dtype=np.float32)
        check_exact(name, jnp.array(vals, src_dt).astype(jnp.float32), w)
    # Hardcoded spot values (independent of the CPU subprocess): the
    # double-routed path gave 2^53 / 2^54 for these; XLA rounds once.
    check_exact("i2f_s64_f32_spot1",
                jnp.array([9007199791611905], i64).astype(jnp.float32),
                np.array([9007200328482816.0], np.float32))
    check_exact("i2f_s64_f32_spot2",
                jnp.array([18014399583223809], i64).astype(jnp.float32),
                np.array([18014400656965632.0], np.float32))
    check_exact("i2f_u64_f32_spot",
                jnp.array([18014399583223809], u64).astype(jnp.float32),
                np.array([18014400656965632.0], np.float32))

    # --- RNG vs XLA CPU (regression: double-routed threefry produced
    # duplicate, wrong values; ui32 keys came back as int32) ---
    # ref was computed above (shared with the float→int convert checks).
    for seed in (0, 42):
        key = jax.random.PRNGKey(seed)
        got = {
            "bits": np.asarray(jax.random.bits(key, (8,), dtype=jnp.uint32)),
            "uniform": np.asarray(jax.random.uniform(key, (3, 4))),
            "normal": np.asarray(jax.random.normal(key, (3, 4))),
            "randint": np.asarray(jax.random.randint(key, (3, 4), 0, 100, dtype=jnp.int32)),
            "bernoulli": np.asarray(jax.random.bernoulli(key, 0.3, (3, 4))),
            "permutation": np.asarray(jax.random.permutation(key, 10)),
        }
        for name, g in got.items():
            r = ref.get(f"{name}_{seed}")
            if r is None:
                continue
            w = np.array(r["data"], dtype=np.dtype(r["dtype"]))
            if name == "normal":
                # erf_inv is transcendental: host libm vs XLA polynomial may
                # differ by a few ulps. The old bug was off by ~2.35 absolute
                # (≈10^16 ulps), so a 64-ulp bound separates the two.
                u = ulps(g, w)
                if g.dtype == w.dtype and g.shape == w.shape and u <= 64:
                    print(f"  OK  rng_{name}_{seed} (max {u} ulps)")
                else:
                    print(f"  BAD rng_{name}_{seed}: max {u} ulps, dtype {g.dtype} vs {w.dtype}")
                    _FAILED.append(f"rng_{name}_{seed}")
            else:
                check_exact(f"rng_{name}_{seed}", g, w)

    print()
    if _FAILED:
        print(f"FAILED: {len(_FAILED)} checks: {_FAILED}")
        return 1
    print("ALL OK — integer semantics match XLA CPU bit-exactly")
    return 0


if __name__ == "__main__":
    sys.exit(main())
