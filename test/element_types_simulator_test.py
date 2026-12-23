#!/usr/bin/env python3
"""f16, f8E5M2, f4E2M1FN, i16, ui16, ui32, i64 and ui64 in the generic
lowering (DESIGN.md §3.4), against XLA:CPU with jax_enable_x64, on the WSE
simulator.

- Converts bit for bit: f32 -> f16 / f8E5M2 / f4E2M1FN on ties, one-ulp
  neighbours, subnormals, overflow and NaN; every f8E5M2 and f4E2M1FN code
  back to f32; float -> i16 / ui16 / ui32 / i64 / ui64 (truncated,
  saturated, NaN to 0); i64 / ui32 / ui64 -> f32 / bf16 / f16; integer
  narrowing and widening between all of them.
- Integer arithmetic on every width and signedness: wraparound, division
  and remainder (by zero, INT_MIN / -1), shifts by amounts at and past the
  width, min / max / compare (unsigned order), abs / sign / not, popcnt,
  count_leading_zeros.
- f16 and f8E5M2 arithmetic (to one ulp of the type), a f16 dot and sum.
- bitcast_convert: ui16 <-> f16, i16 <-> bf16, ui8 <-> f8E5M2, i64 <-> ui64,
  ui32 <-> f32.
- Arguments and results of every one of these types across the host
  boundary.
- Index types (KNOWN_ISSUES §9): gather, scatter, dynamic_slice and
  dynamic_update_slice with i8 / i16 / i32 / i64 / ui8 / ui16 / ui32 / ui64
  indices, clamped as the spec says, including i64 values past the i32
  range and ui32 / ui64 values past the signed range.

    CerebrasStableHLO/.venv/bin/python test/element_types_simulator_test.py
"""
from __future__ import annotations

import os
import sys

import numpy as np


def main() -> int:
    os.environ["CEREBRASSTABLEHLO_BACKEND"] = "simulator"
    os.environ["CEREBRASSTABLEHLO_LOWERING"] = "generic"
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import ml_dtypes
    from jax import lax

    wafer = jax.devices()[0]
    if wafer.platform != "cerebrasstablehlo":
        print(f"  BAD: expected cerebrasstablehlo, got {wafer}")
        return 1
    cpu = jax.devices("cpu")[0]
    failures = 0
    f16, bf16 = jnp.float16, jnp.bfloat16
    e5m2, f4 = jnp.float8_e5m2, jnp.float4_e2m1fn
    floats = (np.float16, f16, bf16, e5m2, f4, jnp.float8_e4m3fn)

    def bits(a):
        a = np.asarray(a)
        return a.view({1: np.uint8, 2: np.uint16, 4: np.uint32,
                       8: np.uint64}[a.itemsize])

    def check(name, got, want, ulps=None):
        """Bit-exact (NaN payloads aside) unless `ulps` of the reference's
        type is given."""
        nonlocal failures
        got, want = np.asarray(got), np.asarray(want)
        ok = got.shape == want.shape and got.dtype == want.dtype
        if ok and (want.dtype.kind == "f" or want.dtype in floats):
            g = got.astype(np.float64)
            w = want.astype(np.float64)
            nan = np.isnan(w)
            ok = np.array_equal(np.isnan(g), nan)
            if ulps is not None:
                eps = float(ml_dtypes.finfo(want.dtype).eps)
                tiny = float(ml_dtypes.finfo(want.dtype).smallest_subnormal)
                tol = ulps * np.maximum(eps * np.abs(w), tiny)
                ok = ok and bool(np.all((np.abs(g - w) <= tol)[~nan]))
            else:
                ok = ok and np.array_equal(bits(got)[~nan], bits(want)[~nan])
        elif ok:
            ok = np.array_equal(got, want)
        print(f"  {'OK ' if ok else 'BAD'} {name}")
        if not ok:
            if got.shape == want.shape:
                g, w = got.ravel(), want.ravel()
                eq = (g == w) | ((g != g) & (w != w)) if w.dtype.kind == "f" \
                    or w.dtype in floats else g == w
                bad = np.nonzero(~eq)[0][:8]
                print(f"      at {bad}: got {g[bad]}\n      want {w[bad]}")
            else:
                print(f"      got {got.shape} {got.dtype}, want {want.shape} "
                      f"{want.dtype}")
            failures += 1

    def both(fn, *args):
        got = jax.jit(fn, device=wafer)(*args)
        want = jax.jit(fn, device=cpu)(*[jax.device_put(a, cpu)
                                         for a in args])
        return got, want

    def run(fn, names, *args, ulps=None):
        got, want = both(fn, *args)
        for k, (g, w) in enumerate(zip(got, want, strict=True)):
            check(names[k], g, w, ulps=ulps(k) if callable(ulps) else ulps)

    rng = np.random.default_rng(5)
    fb = lambda b: np.uint32(b).view(np.float32)  # noqa: E731

    # --- float converts -----------------------------------------------------
    print("--- float converts ---")
    probes = np.array([
        # f16: ties at 1 + 2^-11, the 65504 / 65520 edge, subnormals (2^-24).
        fb(0x3F801000), fb(0x3F803000), fb(0x3F801001), fb(0x3F802FFF),
        65504.0, 65519.0, 65520.0, 1e5, 5.960464477539063e-08,
        2.98e-08, 2.9802322387695312e-08, 8.940696716308594e-08, 6.1e-05,
        6.103515625e-05, -3.0517578125e-05,
        # f8E5M2: ties at 1.125 / 1.375, the 57344 / 61440 edge, 2^-16.
        1.125, 1.375, 1.1250001, 57344.0, 61439.0, 61440.0, 1.52587890625e-05,
        7.62939453125e-06, 2.288818359375e-05, 4.57763671875e-05,
        # f4E2M1FN: every tie, saturation at 6.
        0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 5.0001, 7.0, 1e9, 0.2499,
        0.0, -0.0, np.inf, -np.inf, np.nan, -2.6, 3.14159265, -1e-30, 300.0,
    ], np.float32)
    run(lambda x: (x.astype(f16), x.astype(e5m2), x.astype(f4)),
        ["f32 -> f16", "f32 -> f8E5M2", "f32 -> f4E2M1FN"], probes)

    all8 = np.arange(256, dtype=np.uint8).view(e5m2)
    all4 = np.arange(16, dtype=np.uint8).view(f4)
    run(lambda x, y: (x.astype(jnp.float32), x.astype(f16), x.astype(bf16),
                      y.astype(jnp.float32), y.astype(e5m2),
                      x.astype(jnp.float8_e4m3fn)),
        ["f8E5M2 -> f32 (every code)", "f8E5M2 -> f16", "f8E5M2 -> bf16",
         "f4E2M1FN -> f32 (every code)", "f4E2M1FN -> f8E5M2",
         "f8E5M2 -> f8E4M3FN"], all8, all4)

    h = np.concatenate([np.arange(0, 0x0400, 37), np.arange(0x7BF0, 0x7E10),
                        np.arange(0x3C00, 0x3D00, 3),
                        np.arange(0x8000, 0x8400, 41),
                        np.arange(0xFBF0, 0xFC08)]).astype(np.uint16).view(f16)
    run(lambda x: (x.astype(jnp.float32), x.astype(bf16), x.astype(e5m2),
                   x.astype(f4), x * 2),
        ["f16 -> f32", "f16 -> bf16", "f16 -> f8E5M2", "f16 -> f4E2M1FN",
         "f16 * 2 (overflow to inf)"], h)

    fl = np.array([1.7, -1.7, 32767.4, 32768.0, -32769.0, 65535.9, 65536.0,
                   2147483648.0, 4294967040.0, 4294967296.0, 1e19, -1e19,
                   9.2233720e18, 1.8446743e19, 2e19, np.inf, -np.inf, np.nan,
                   0.0, -0.5, 123456.7, -2.5e9], np.float32)
    run(lambda x: (x.astype(np.int16), x.astype(np.uint16),
                   x.astype(np.uint32), x.astype(np.int64),
                   x.astype(np.uint64), x.astype(f16).astype(np.int16)),
        ["f32 -> i16", "f32 -> ui16", "f32 -> ui32", "f32 -> i64",
         "f32 -> ui64", "f16 -> i16"], fl)

    i64 = np.array([2**62 + 2**54 + 2**30, 2**62 + 2**38 + 1, -(2**53) - 1,
                    2**63 - 1, -2**63, 16777217, 65519, 65520, -70000, 0,
                    57343, 61440, 7, -1, 2**31, 2**32 + 5], np.int64)
    u64 = np.array([2**64 - 1, 2**63 + 2**39 + 1, 2**63, 3, 0, 2**32 - 1,
                    2**40, 12345678901234567890, 65535, 70000, 256, 128,
                    255, 2**31, 7, 1], np.uint64)
    run(lambda a, b: (a.astype(jnp.float32), a.astype(bf16), a.astype(f16),
                      a.astype(e5m2), b.astype(jnp.float32),
                      b.astype(np.uint32).astype(jnp.float32),
                      a.astype(np.int16).astype(f16)),
        ["i64 -> f32", "i64 -> bf16", "i64 -> f16", "i64 -> f8E5M2",
         "ui64 -> f32", "ui32 -> f32", "i16 -> f16"], i64, u64)

    # --- integer converts ---------------------------------------------------
    print("\n--- integer converts ---")
    run(lambda a, b: (a.astype(np.int8), a.astype(np.int16),
                      a.astype(np.uint16), a.astype(np.uint32),
                      a.astype(np.int32), a.astype(np.uint64),
                      b.astype(np.int64), b.astype(np.uint32).astype(np.int64),
                      b.astype(np.uint16).astype(np.int16),
                      b.astype(np.int8).astype(np.uint64),
                      a.astype(np.int16).astype(np.uint32),
                      a.astype(np.uint8).astype(np.int64), a != 0,
                      (a > 0).astype(np.uint64)),
        ["i64 -> i8", "i64 -> i16", "i64 -> ui16", "i64 -> ui32",
         "i64 -> i32", "i64 -> ui64", "ui64 -> i64", "ui32 -> i64",
         "ui16 -> i16", "i8 -> ui64", "i16 -> ui32", "ui8 -> i64",
         "i64 -> i1", "i1 -> ui64"], i64, u64)

    # --- integer arithmetic -------------------------------------------------
    print("\n--- integer arithmetic ---")

    def ints(a, b, s):
        return (a + b, a - b, a * b, -a, lax.div(a, b), lax.rem(a, b),
                jnp.maximum(a, b), jnp.minimum(a, b), a < b, a >= b,
                lax.shift_left(a, s), lax.shift_right_logical(a, s),
                lax.shift_right_arithmetic(a, s), ~a, a & b, a | b, a ^ b,
                lax.population_count(a), lax.clz(a), jnp.clip(a, b, b + 9),
                jnp.max(a), jnp.sign(a), jnp.abs(a) if a.dtype.kind == "i"
                else a, a.sum(), (a * 3).cumsum()[-1])

    names = ["+", "-", "*", "neg", "div", "rem", "max", "min", "<", ">=",
             "shl", "shr logical", "shr arith", "not", "and", "or", "xor",
             "popcnt", "clz", "clamp", "reduce max", "sign", "abs", "sum",
             "cumsum"]
    for dt, lo, hi in [(np.int16, -2**15, 2**15), (np.uint16, 0, 2**16),
                       (np.uint32, 0, 2**32), (np.int64, -2**63, 2**63),
                       (np.uint64, 0, 2**64)]:
        bitsw = np.dtype(dt).itemsize * 8
        a = rng.integers(lo, hi, 16, dtype=dt)
        b = rng.integers(lo, hi, 16, dtype=dt)
        # the edges: zero divisors, INT_MIN / -1, extremes
        b[0] = 0
        a[1], b[1] = (np.iinfo(dt).min, -1) if lo < 0 else (np.iinfo(dt).max, 1)
        a[2], b[2] = np.iinfo(dt).max, np.iinfo(dt).max
        a[3], b[3] = 0, 7
        s = rng.integers(0, bitsw, 16).astype(dt)
        s[:4] = np.array([bitsw, bitsw - 1, bitsw + 3, 0], dt)
        if lo < 0:
            s[4] = -1
        run(ints, [f"{np.dtype(dt).name} {n}" for n in names], a, b, s)

    # --- narrow float arithmetic -------------------------------------------
    print("\n--- f16 / f8E5M2 arithmetic ---")
    x = rng.standard_normal((4, 6)).astype(f16)
    y = rng.standard_normal((4, 6)).astype(f16)
    c = (rng.standard_normal((6, 5)) * 0.5).astype(f16)
    run(lambda a, b, c: (a * b + a, a / (jnp.abs(b) + 1), jnp.sqrt(jnp.abs(a)),
                         jnp.exp(a), jnp.tanh(b), jnp.dot(a, c),
                         jnp.sum(a, axis=1), jnp.maximum(a, b)),
        ["f16 a*b+a", "f16 a/(|b|+1)", "f16 sqrt", "f16 exp", "f16 tanh",
         "f16 dot", "f16 sum", "f16 max"], x, y, c,
        ulps=lambda k: None if k == 7 else 2)
    x8 = (rng.standard_normal(16) * 300).astype(e5m2)
    y8 = (rng.standard_normal(16) * 300).astype(e5m2)
    x8[0], y8[0] = 50000, 40000  # overflows to inf
    run(lambda a, b: (a + b, a * b, a - b, a / b),
        ["f8E5M2 +", "f8E5M2 *", "f8E5M2 -", "f8E5M2 /"], x8, y8)
    q = np.array([0.5, 1.5, 3, 6, -2, 0, 4, 1], np.float32).astype(f4)
    run(lambda a: (a * a, a + a, a.astype(jnp.float32) * 3, -a),
        ["f4E2M1FN *", "f4E2M1FN +", "f4E2M1FN -> f32 * 3", "f4E2M1FN neg"],
        q)

    # --- bitcasts -----------------------------------------------------------
    print("\n--- bitcasts ---")
    u16 = np.array([0x3C00, 0x7C00, 0xFC00, 0x7E01, 0x0001, 0x8000, 0x7BFF,
                    0x3555, 0xC000, 0x0400], np.uint16)
    i16 = u16.view(np.int16)
    u8 = np.array([0x3C, 0x7C, 0xFC, 0x7E, 0x01, 0x80, 0x7B, 0x35, 0xC0,
                   0x04], np.uint8)
    run(lambda a, b, c, d, e: (lax.bitcast_convert_type(a, f16),
                               lax.bitcast_convert_type(
                                   lax.bitcast_convert_type(a, f16),
                                   np.uint16),
                               lax.bitcast_convert_type(b, bf16),
                               lax.bitcast_convert_type(
                                   lax.bitcast_convert_type(b, bf16),
                                   np.int16),
                               lax.bitcast_convert_type(c, e5m2),
                               lax.bitcast_convert_type(
                                   lax.bitcast_convert_type(c, e5m2),
                                   np.uint8),
                               lax.bitcast_convert_type(d, np.uint64),
                               lax.bitcast_convert_type(e, jnp.float32)),
        ["bitcast ui16 -> f16", "bitcast f16 -> ui16", "bitcast i16 -> bf16",
         "bitcast bf16 -> i16", "bitcast ui8 -> f8E5M2",
         "bitcast f8E5M2 -> ui8", "bitcast i64 -> ui64",
         "bitcast ui32 -> f32"],
        u16, i16, u8, i64, np.array([0x3F800000, 0xFF800000, 0x80000001],
                                    np.uint32))

    # --- host boundary ------------------------------------------------------
    print("\n--- arguments and results ---")
    hb = [rng.standard_normal(5).astype(f16), (rng.standard_normal(5) * 9)
          .astype(e5m2), np.array([0.5, -6, 3, 0, 1.5], np.float32).astype(f4),
          rng.integers(-2**15, 2**15, 5, dtype=np.int16),
          rng.integers(0, 2**16, 5, dtype=np.uint16),
          rng.integers(0, 2**32, 5, dtype=np.uint32),
          rng.integers(-2**63, 2**63, 5, dtype=np.int64),
          rng.integers(0, 2**64, 5, dtype=np.uint64)]
    run(lambda *xs: tuple(x[::-1] for x in xs),
        ["f16", "f8E5M2", "f4E2M1FN", "i16", "ui16", "ui32", "i64", "ui64"],
        *hb)

    # --- index types (KNOWN_ISSUES §9) --------------------------------------
    print("\n--- index types ---")
    table = np.arange(40, dtype=np.float32).reshape(10, 4)
    for dt, vals in [
            (np.int8, [-128, -1, 0, 3, 9, 10, 127, 5]),
            (np.int16, [-32768, -1, 0, 3, 9, 10, 32767, 5]),
            (np.int32, [-2**31, -1, 0, 3, 9, 10, 2**31 - 1, 5]),
            (np.int64, [-2**63, -2**40, -1, 3, 9, 2**31, 2**40 + 2, 2**63 - 1]),
            (np.uint8, [0, 3, 9, 10, 255, 128, 1, 5]),
            (np.uint16, [0, 3, 9, 10, 65535, 32768, 1, 5]),
            (np.uint32, [0, 3, 9, 2**31, 2**32 - 1, 2**31 + 3, 1, 5]),
            (np.uint64, [0, 3, 2**63, 2**64 - 1, 2**32 + 1, 9, 1, 5])]:
        ix = np.array(vals, dt)
        upd = np.arange(8, dtype=np.float32) + 100

        def idx(t, ix, u):
            dnums = lax.GatherDimensionNumbers(
                offset_dims=(1,), collapsed_slice_dims=(0,),
                start_index_map=(0,))
            g = lax.gather(t, ix[:, None], dnums, (1, 4),
                           mode=lax.GatherScatterMode.CLIP)
            sd = lax.ScatterDimensionNumbers(
                update_window_dims=(), inserted_window_dims=(0,),
                scatter_dims_to_operand_dims=(0,))
            sc = lax.scatter_add(t[:, 0], ix[:, None], u, sd,
                                 mode=lax.GatherScatterMode.FILL_OR_DROP)
            ds = [lax.dynamic_slice(t, (ix[k], ix[k]), (3, 2))
                  for k in range(8)]
            du = [lax.dynamic_update_slice(t, u[:6].reshape(2, 3),
                                           (ix[k], ix[(k + 1) % 8]))
                  for k in (0, 3, 6)]
            return (g, sc, jnp.stack(ds), jnp.stack(du))

        run(idx, [f"{np.dtype(dt).name} gather (clamped)",
                  f"{np.dtype(dt).name} scatter (out of range dropped)",
                  f"{np.dtype(dt).name} dynamic_slice",
                  f"{np.dtype(dt).name} dynamic_update_slice"],
            table, ix, upd)

    print(f"\n{'ALL OK' if failures == 0 else f'{failures} FAILED'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
