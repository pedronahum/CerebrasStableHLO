#!/usr/bin/env python3
"""chlo special functions and the rounding / bit-count ops in the generic
lowering (DESIGN.md §3.4), against XLA:CPU, on the WSE simulator.

chlo.erf / erfc / erf_inv, asin / acos / atan, sinh / cosh, asinh / acosh /
atanh, tan, square, next_after, zeta, is_inf / is_pos_inf / is_neg_inf,
plus stablehlo.cbrt, round_nearest_even / round_nearest_afz, popcnt and
count_leading_zeros, and chlo.top_k. Transcendentals match to a few f32 ulps (the
expansions are XLA's, the PE's exp / log / sin differ in the last bits);
special values (NaN, +-inf, +-0, the edges of each domain) exactly in
class; the rounding, classification and bit ops bit for bit.

    CerebrasStableHLO/.venv/bin/python test/chlo_simulator_test.py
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
    failures = 0

    def check(name, got, want, ulps=0, atol=0.0):
        nonlocal failures
        got, want = np.asarray(got), np.asarray(want)
        ok = got.shape == want.shape and got.dtype == want.dtype
        if ok and want.dtype.kind == "f":
            g, w = got.astype(np.float64), want.astype(np.float64)
            nan = np.isnan(w)
            ok = np.array_equal(np.isnan(g), nan)
            inf = np.isinf(w)
            ok = ok and np.array_equal(g[inf], w[inf])
            fin = ~nan & ~inf
            # Combined tolerance: ulps*spacing dominates for normal-sized
            # values, atol dominates near zero (where spacing is tiny).
            # This is the standard floating-point comparison — separating
            # them into independent gates would wrongly fail near-zero
            # values on the ULP gate and large values on the atol gate.
            tol = ulps * np.spacing(np.abs(w[fin]).astype(np.float32)) + atol
            err = np.abs(g[fin] - w[fin])
            if ulps == 0 and atol == 0.0:
                ok = ok and np.array_equal(got.view(np.uint32)[fin],
                                           want.view(np.uint32)[fin])
            else:
                ok = ok and bool(np.all(err <= tol))
            worst = 0.0 if not fin.any() else float(np.max(err / np.maximum(
                np.spacing(np.abs(w[fin]).astype(np.float32)), 1e-45)))
            print(f"  {'OK ' if ok else 'BAD'} {name} (worst {worst:.1f} ulp)")
        else:
            ok = ok and np.array_equal(got, want)
            print(f"  {'OK ' if ok else 'BAD'} {name}")
        if not ok:
            if got.shape == want.shape:
                g, w = got.ravel(), want.ravel()
                eq = (g == w) | ((g != g) & (w != w)) if w.dtype.kind == "f" \
                    else g == w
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

    rng = np.random.default_rng(11)
    edge = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 1.0, -1.0, 1e-30,
                     -1e-30, 1e30], np.float32)
    wide = np.concatenate([edge, rng.standard_normal(40).astype(np.float32)
                           * 3, rng.uniform(-30, 30, 20).astype(np.float32)])
    unit = np.concatenate([edge, rng.uniform(-1, 1, 50).astype(np.float32),
                           np.array([0.999, -0.9999, 0.5, 1e-4, 0.99999994],
                                    np.float32)])
    big = np.concatenate([edge, rng.uniform(1, 100, 30).astype(np.float32),
                          np.array([1.0000001, 1e10, 2e19, 3e38], np.float32)])

    def raw(text, *args):
        outs = []
        for dev in (wafer, cpu):
            exe = dev.client.compile_and_load(text, [dev])
            res = exe.execute([jax.device_put(np.asarray(x), dev)
                               for x in args])
            outs.append([np.asarray(r) for r in res])
        return outs

    def unary_program(ops, n):
        t = f"tensor<{n}xf32>"
        body = "\n".join(f"  %r{k} = chlo.{op} %a : {t} -> {t}"
                         for k, op in enumerate(ops))
        rets = ", ".join(f"%r{k}" for k in range(len(ops)))
        return (f"func.func public @main(%a: {t}) -> ({', '.join([t] * len(ops))}) {{\n"
                f"{body}\n  return {rets} : {', '.join([t] * len(ops))}\n}}")

    # The chlo ops from pretty StableHLO text (XLA:CPU legalizes them
    # itself). JAX hands most of them to the plugin as stablehlo.composite
    # ops, which the importer turns back into the chlo op; tlaloc and other
    # frontends send the chlo op directly.
    print("--- chlo ops on [-30, 30] ---")
    ops = ["erf", "erfc", "atan", "sinh", "cosh", "asinh", "tan", "square"]
    got, want = raw(unary_program(ops, wide.size), wide)
    for k, op in enumerate(ops):
        check(f"chlo.{op}", got[k], want[k],
              ulps=0 if op == "square" else 6, atol=1e-7)

    print("\n--- chlo ops on [-1, 1] ---")
    ops = ["erf_inv", "asin", "acos", "atanh"]
    got, want = raw(unary_program(ops, unit.size), unit)
    for k, op in enumerate(ops):
        check(f"chlo.{op}", got[k], want[k], ulps=8, atol=1e-7)

    print("\n--- chlo ops on [1, 3e38] ---")
    got, want = raw(unary_program(["acosh"], big.size), big)
    check("chlo.acosh", got[0], want[0], ulps=6, atol=1e-7)

    print("\n--- chlo.bessel_i1e ---")
    # A frontend hands a chlo op to the plugin as a stablehlo.composite
    # whose name the importer knows: inlineComposites turns it back into
    # the chlo op, which the prelude helper computes (Cephes' i1e,
    # expanded as XLA's chlo-to-stablehlo legalization does for f32).
    # JAX legalizes the decomposition body itself, so XLA:CPU executes
    # that body as the reference; a frontend that sends the raw chlo op
    # (tlaloc) reaches the same helper directly.
    bess = np.concatenate([edge, np.linspace(0, 8, 200, dtype=np.float32),
                           np.linspace(8, 700, 200, dtype=np.float32)[1:],
                           rng.uniform(0, 700, 100).astype(np.float32),
                           -rng.uniform(0, 700, 50).astype(np.float32),
                           np.array([np.nextafter(np.float32(8.0),
                                                  np.float32(0)),
                                     np.nextafter(np.float32(8.0),
                                                  np.float32(100))],
                                    np.float32)])
    nb = bess.size
    tb = f"tensor<{nb}xf32>"
    btext = f'''
"builtin.module"() ({{
  "func.func"() <{{function_type = ({tb}) -> {tb}, sym_name = "impl", sym_visibility = "private"}}> ({{
  ^bb0(%arg0: {tb}):
    %0 = "chlo.bessel_i1e"(%arg0) : ({tb}) -> {tb}
    "func.return"(%0) : ({tb}) -> ()
  }}) : () -> ()
  "func.func"() <{{function_type = ({tb}) -> {tb}, sym_name = "main", sym_visibility = "public"}}> ({{
  ^bb0(%arg0: {tb}):
    %0 = "stablehlo.composite"(%arg0) <{{decomposition = @impl, name = "chlo.bessel_i1e", version = 1 : i32}}> : ({tb}) -> {tb}
    "func.return"(%0) : ({tb}) -> ()
  }}) : () -> ()
}}) : () -> ()
'''
    got, want = raw(btext, bess)
    # COVERAGE.md documents bessel_i1e within 7 ulps of XLA:CPU; the
    # simulator measures 6.0 worst-case. Was ulps=16 (too loose).
    check("chlo.bessel_i1e", got[0], want[0], ulps=7, atol=1e-7)
    got, want = both(lambda x: jax.scipy.special.i1e(x), bess)
    check("jax i1e", got, want, ulps=7, atol=1e-7)

    print("\n--- through jax.jit ---")
    got, want = both(lambda x, u, b: (lax.erf(x), lax.erfc(x), lax.erf_inv(u),
                                      jnp.arcsinh(x), jnp.arccosh(b),
                                      jnp.arctan(x)), wide, unit, big)
    for k, n in enumerate(["erf", "erfc", "erf_inv", "arcsinh", "arccosh",
                           "arctan"]):
        check(f"jax {n}", got[k], want[k], ulps=8, atol=1e-7)

    print("\n--- next_after, zeta, classification ---")
    toward = np.concatenate([edge[::-1], rng.standard_normal(40)
                             .astype(np.float32), np.zeros(20, np.float32)])
    s = np.concatenate([np.array([1.0, 2.0, 0.5, np.nan, 3.0, 1.5, 10.0,
                                  2.0, 4.0, 2.0], np.float32),
                        rng.uniform(1.1, 8, 20).astype(np.float32)])
    qq = np.concatenate([np.array([1.0, 1.0, 1.0, 1.0, 0.0, -1.0, 2.0, -1.5,
                                   0.25, 1e-3], np.float32),
                         rng.uniform(0.2, 9, 20).astype(np.float32)])
    n, m = wide.size, s.size
    text = f"""
func.func public @main(%x: tensor<{n}xf32>, %y: tensor<{n}xf32>, %s: tensor<{m}xf32>, %q: tensor<{m}xf32>) -> (tensor<{n}xf32>, tensor<{m}xf32>, tensor<{n}xi1>, tensor<{n}xi1>, tensor<{n}xi1>) {{
  %0 = chlo.next_after %x, %y : tensor<{n}xf32>, tensor<{n}xf32> -> tensor<{n}xf32>
  %1 = chlo.zeta %s, %q : tensor<{m}xf32>, tensor<{m}xf32> -> tensor<{m}xf32>
  %2 = chlo.is_inf %x : tensor<{n}xf32> -> tensor<{n}xi1>
  %3 = chlo.is_pos_inf %x : tensor<{n}xf32> -> tensor<{n}xi1>
  %4 = chlo.is_neg_inf %x : tensor<{n}xf32> -> tensor<{n}xi1>
  return %0, %1, %2, %3, %4 : tensor<{n}xf32>, tensor<{m}xf32>, tensor<{n}xi1>, tensor<{n}xi1>, tensor<{n}xi1>
}}"""
    got, want = raw(text, wide, toward, s, qq)
    check("chlo.next_after", got[0], want[0])
    check("chlo.zeta", got[1], want[1], ulps=16, atol=1e-6)
    check("chlo.is_inf", got[2], want[2])
    check("chlo.is_pos_inf", got[3], want[3])
    check("chlo.is_neg_inf", got[4], want[4])

    print("\n--- rounding, cbrt, bit counts ---")
    halves = np.concatenate([np.array([0.5, 1.5, 2.5, -0.5, -1.5, -2.5,
                                       0.49999997, 8388607.5, 8388609.0,
                                       -0.0, np.nan, np.inf, 1e20, -3.5],
                                      np.float32), wide])
    ints = np.array([0, 1, -1, 2**31 - 1, -2**31, 255, 256, 12345, -12345,
                     7, 2**20, 3], np.int32)
    got, want = both(lambda x, i: (jnp.round(x), lax.round(
        x, lax.RoundingMethod.AWAY_FROM_ZERO), jnp.cbrt(x),
        lax.population_count(i), lax.clz(i),
        lax.population_count(i.astype(np.int8)),
        lax.clz(i.astype(np.uint16))), halves, ints)
    check("round_nearest_even", got[0], want[0])
    check("round_nearest_afz", got[1], want[1])
    check("cbrt", got[2], want[2], ulps=2)
    check("popcnt i32", got[3], want[3])
    check("count_leading_zeros i32", got[4], want[4])
    check("popcnt i8", got[5], want[5])
    check("count_leading_zeros ui16", got[6], want[6])

    print("\n--- top_k ---")
    tk = np.array([[1.0, np.nan, 3.0, 3.0, -0.0, 0.0, -np.inf, np.inf],
                   [2.0, -1.0, 2.0, 5.0, 5.0, -3.0, 0.5, 2.0]], np.float32)
    ti = np.array([[1, 5, 5, -2, 7, 7], [0, -9, 3, 3, 3, -1]], np.int32)
    tu = np.array([1, 5, 5, 0xFFFFFFFF, 7, 0x80000000], np.uint32)
    got, want = both(lambda f, i, u: (*lax.top_k(f, 5), *lax.top_k(i, 4),
                                      *lax.top_k(u, 3)), tk, ti, tu)
    for k, n in enumerate(["values f32", "indices f32", "values i32",
                           "indices i32", "values ui32", "indices ui32"]):
        check(f"top_k {n}", got[k], want[k])

    print(f"\n{'ALL OK' if failures == 0 else f'{failures} FAILED'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
