#!/usr/bin/env python3
"""Narrow element types in the generic lowering (DESIGN.md §3.4), against
XLA:CPU, on the WSE simulator.

bf16 and f8E4M3FN are computed in f32 and rounded back after every op;
i8 / ui8 in i32 and wrapped. Checked here:

- f32 -> bf16 and f32 -> f8E4M3FN converts, bit for bit, on ties, one-ulp
  neighbours, signed zeros, infinities, overflow (inf for bf16, NaN for
  f8E4M3FN), subnormals and NaN; the widening converts back.
- bf16 arithmetic chains and transcendental ops (to one bf16 ulp), a bf16
  dot and a bf16 reduction (accumulated in f32, rounded once).
- i8 / ui8 wraparound in add / multiply / subtract / negate / divide /
  shifts, saturating float -> i8 / ui8 converts, i32 -> i8 wrap, i32 ->
  bf16 beyond 2^24 (through f32, as XLA rounds it: twice).
- bitcast_convert: ui8 -> f8E4M3FN, f8E4M3FN -> ui8, ui8 -> 2 x f4E2M1FN.
- bf16 / f8E4M3FN / i8 / ui8 arguments and results across the host
  boundary.

    CerebrasStableHLO/.venv/bin/python test/narrow_types_simulator_test.py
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
    import ml_dtypes
    from jax import lax

    wafer = jax.devices()[0]
    if wafer.platform != "cerebrasstablehlo":
        print(f"  BAD: expected cerebrasstablehlo, got {wafer}")
        return 1
    cpu = jax.devices("cpu")[0]
    failures = 0
    bf16 = jnp.bfloat16
    f8 = jnp.float8_e4m3fn

    def bits(a):
        a = np.asarray(a)
        return a.view({1: np.uint8, 2: np.uint16, 4: np.uint32}[a.itemsize])

    def check(name, got, want, ulps=None, rtol=None):
        """Bit-exact (NaN payloads aside) unless `ulps` (narrow-float ulps of
        the reference) or `rtol` is given."""
        nonlocal failures
        got, want = np.asarray(got), np.asarray(want)
        ok = got.shape == want.shape and got.dtype == want.dtype
        if ok and want.dtype.kind == "f" or want.dtype in (bf16, f8):
            g = got.astype(np.float64)
            w = want.astype(np.float64)
            nan = np.isnan(w)
            ok = ok and np.array_equal(np.isnan(g), nan)
            if ulps is not None:
                eps = float(ml_dtypes.finfo(want.dtype).eps)
                tol = ulps * eps * np.maximum(np.abs(w), 1e-30)
                ok = ok and bool(np.all(np.abs(g - w)[~nan] <= tol[~nan]))
            elif rtol is not None:
                scale = max(float(np.max(np.abs(w[~nan]), initial=0.0)), 1.0)
                ok = ok and bool(np.all(np.abs(g - w)[~nan] <= rtol * scale))
            else:
                ok = ok and np.array_equal(bits(got)[~nan], bits(want)[~nan])
        elif ok:
            ok = np.array_equal(got, want)
        print(f"  {'OK ' if ok else 'BAD'} {name}")
        if not ok:
            print(f"      got  {got.ravel()[:12]}\n      want {want.ravel()[:12]}")
            failures += 1

    def both(fn, *args):
        got = jax.jit(fn, device=wafer)(*args)
        want = jax.jit(fn, device=cpu)(*[jax.device_put(a, cpu) for a in args])
        return got, want

    def raw(text, *args):
        outs = []
        for dev in (wafer, cpu):
            exe = dev.client.compile_and_load(text, [dev])
            res = exe.execute([jax.device_put(np.asarray(x), dev)
                               for x in args])
            outs.append([np.asarray(r) for r in res])
        return outs

    rng = np.random.default_rng(3)
    f = lambda b: np.uint32(b).view(np.float32)  # noqa: E731

    # --- converts -----------------------------------------------------------
    print("--- converts ---")
    probes = np.array([
        f(0x3F808000), f(0x3F818000), f(0x3F808001), f(0x3F817FFF),
        f(0xBF808000), f(0xBF818000), 0.0, -0.0, np.inf, -np.inf,
        np.finfo(np.float32).max, f(0x7F7F7FFF), f(0x00000001), f(0x80000001),
        1.5, 256.0, 1.0078125, 3.14159265, -257.0, np.nan,
        # f8E4M3FN: ties, subnormals (multiples of 2^-9), the 448 edge.
        1.0625, 1.1875, 1.0625001, 0.00390625 * 0.75, 0.0029296875,
        0.0009765625, 0.0009765626, 0.001953125, 0.0146484375, 0.0151367188,
        448.0, 464.0, 463.99, 480.0, -500.0, 1e-8, -3.3, 7.1e-3,
    ], np.float32)

    got, want = both(lambda x: (x.astype(bf16), x.astype(f8)), probes)
    check("f32 -> bf16", got[0], want[0])
    check("f32 -> f8E4M3FN", got[1], want[1])

    allb = np.arange(256, dtype=np.uint8).view(f8)
    got, want = both(lambda x: (x.astype(jnp.float32), x.astype(bf16)), allb)
    check("f8E4M3FN -> f32 (every byte)", got[0], want[0])
    check("f8E4M3FN -> bf16 (every byte)", got[1], want[1])

    big = np.array([2**24 + 1, 2**24 + 3, 16843009, -16843009, 2**31 - 1,
                    -2**31, 33554435, 1 << 30 | 1 << 22 | 1, 123, -7],
                   np.int32)
    got, want = both(lambda x: (x.astype(bf16), x.astype(f8)), big)
    check("i32 -> bf16 beyond 2^24 (through f32)", got[0], want[0])
    check("i32 -> f8E4M3FN", got[1], want[1])

    # --- bf16 arithmetic ----------------------------------------------------
    print("\n--- bf16 arithmetic ---")
    a = rng.standard_normal((4, 6)).astype(bf16)
    b = rng.standard_normal((4, 6)).astype(bf16)
    c = (rng.standard_normal((6, 5)) * 0.5).astype(bf16)

    def arith(a, b, c):
        s = a * b + a
        return (s, a / (jnp.abs(b) + 1), jnp.sqrt(jnp.abs(a)),
                jnp.exp(a), jnp.tanh(b), jnp.maximum(a, b),
                jnp.dot(a, c, preferred_element_type=jnp.float32),
                jnp.dot(a, c), jnp.sum(a, axis=1), a.astype(jnp.float32) * 3)

    got, want = both(arith, a, b, c)
    names = ["a*b+a", "a/(|b|+1)", "sqrt", "exp", "tanh", "max", "dot->f32",
             "dot bf16", "sum", "widen*3"]
    for k, (g, w) in enumerate(zip(got, want)):
        check(f"bf16 {names[k]}", g, w, ulps=None if k in (5, 9) else 2,
              rtol=1e-6 if k == 6 else None)

    # --- f8E4M3FN arithmetic -----------------------------------------------
    x8 = (rng.standard_normal(16) * 20).astype(f8)
    y8 = (rng.standard_normal(16) * 20).astype(f8)
    got, want = both(lambda x, y: (x + y, x * y, x - y), x8, y8)
    for k, (g, w) in enumerate(zip(got, want)):
        check(f"f8E4M3FN arithmetic #{k} (NaN past 448)", g, w)

    # --- i8 / ui8 -----------------------------------------------------------
    print("\n--- i8 / ui8 ---")
    i8a = rng.integers(-128, 128, 24).astype(np.int8)
    i8b = rng.integers(-128, 128, 24).astype(np.int8)
    i8b[i8b == 0] = 3
    u8a = rng.integers(0, 256, 24).astype(np.uint8)
    u8b = rng.integers(1, 256, 24).astype(np.uint8)
    sh = rng.integers(0, 9, 24).astype(np.int8)

    def ints(a, b, ua, ub, s):
        return (a + b, a * b, a - b, -a, a // b, lax.div(a, b), lax.rem(a, b),
                lax.shift_left(a, s), lax.shift_right_logical(a, s),
                lax.shift_right_arithmetic(a, s),
                ua + ub, ua * ub, ua - ub, lax.div(ua, ub), ua > ub,
                lax.shift_right_logical(ua, s.astype(np.uint8)),
                a.astype(np.uint8), ua.astype(np.int8),
                (a.astype(np.int32) * 1000).astype(np.int8))

    got, want = both(ints, i8a, i8b, u8a, u8b, sh)
    for k, (g, w) in enumerate(zip(got, want)):
        check(f"int8 #{k} {np.asarray(w).dtype}", g, w)

    fl = np.array([1.7, -1.7, 127.4, 127.6, 128.0, 300.0, -129.0, -1000.0,
                   255.5, 256.0, np.inf, -np.inf, np.nan, 0.0, -0.5, 99.9],
                  np.float32)
    got, want = both(lambda x: (x.astype(np.int8), x.astype(np.uint8),
                                x.astype(bf16).astype(np.int8)), fl)
    for k, (g, w) in enumerate(zip(got, want)):
        check(f"float -> int8 saturating #{k}", g, w)

    # --- bitcasts -----------------------------------------------------------
    print("\n--- bitcasts ---")
    bytes_ = np.array([0x38, 0x40, 0xB8, 0x7E, 0x01, 0x00, 0x3C, 0x7F, 0xFF,
                       0x80, 0x08, 0x77], np.uint8)
    got, want = both(lambda u: (lax.bitcast_convert_type(u, f8),
                                lax.bitcast_convert_type(
                                    lax.bitcast_convert_type(u, f8),
                                    np.uint8)), bytes_)
    check("bitcast ui8 -> f8E4M3FN", got[0], want[0])
    check("bitcast f8E4M3FN -> ui8", got[1], want[1])

    f4 = """
func.func public @main(%a: tensor<6xi32>) -> tensor<12xf32> {
  %b = stablehlo.convert %a : (tensor<6xi32>) -> tensor<6xui8>
  %c = stablehlo.bitcast_convert %b : (tensor<6xui8>) -> tensor<6x2xf4E2M1FN>
  %d = stablehlo.convert %c : (tensor<6x2xf4E2M1FN>) -> tensor<6x2xf32>
  %e = stablehlo.reshape %d : (tensor<6x2xf32>) -> tensor<12xf32>
  return %e : tensor<12xf32>
}"""
    got, want = raw(f4, np.array([0x21, 0xF7, 0x5A, 0x08, 0x9C, 0x3E],
                                 np.int32))
    check("bitcast ui8 -> 2 x f4E2M1FN (low nibble first)", got[0], want[0])

    # Rounding to f4E2M1FN is a typed error.
    bad = """
func.func public @main(%a: tensor<4xf32>) -> tensor<4xf32> {
  %b = stablehlo.convert %a : (tensor<4xf32>) -> tensor<4xf4E2M1FN>
  %c = stablehlo.convert %b : (tensor<4xf4E2M1FN>) -> tensor<4xf32>
  return %c : tensor<4xf32>
}"""
    try:
        wafer.client.compile_and_load(bad, [wafer])
        print("  BAD convert to f4E2M1FN compiled")
        failures += 1
    except Exception as e:  # noqa: BLE001 - the plugin's typed error
        ok = "f4E2M1FN" in str(e) and "not supported" in str(e)
        print(f"  {'OK ' if ok else 'BAD'} convert to f4E2M1FN is a typed error")
        if not ok:
            print(f"      {str(e)[:300]}")
            failures += 1

    print(f"\n{'ALL OK' if failures == 0 else f'{failures} FAILED'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
