#!/usr/bin/env python3
"""Control flow and strided views in the generic lowering (DESIGN.md §3.4),
against JAX's CPU backend, on the WSE simulator.

- Strided views: broadcast_in_dim, transpose and slice are read in place by
  the ops that consume them (elementwise, dot_general, reduce, gather,
  dynamic slices, concatenate, pad, reverse, reshape, while inits, case
  results), including rank-0 slices and views of views.
- while: loop-invariant operands carried through unchanged (pass-through
  slots), inits taken over from host inputs and from scratch buffers, a
  body that returns a view of its own state, an init shared by two slots,
  a pass-through also read after the loop, a zero-trip loop.
- case / if (lax.cond, lax.switch): out-of-range indices run the last
  branch; branches inside loops; loops inside branches.
- Factorization loops shaped like tlaloc's LU / QR emitters: LU with
  partial pivoting (argmax, row swaps by dynamic slices, rank-1 updates)
  and Householder QR, each a fori_loop over the columns.

    CerebrasStableHLO/.venv/bin/python test/control_flow_simulator_test.py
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
                tol = ulps * np.spacing(np.maximum(np.abs(want), 1.0))
                close = np.all((got == want) | (np.abs(got - want) <= tol))
            ok = bool(close)
        elif ok:
            ok = np.array_equal(got, want)
        print(f"  {'OK ' if ok else 'BAD'} {name}")
        if not ok:
            print(f"      got  {got.ravel()[:16]}\n      want {want.ravel()[:16]}")
            failures += 1

    def check_all(names, got, want, ulps):
        assert len(names) == len(got), (len(names), len(got))
        for n, g, w in zip(names, got, want, strict=True):
            check(n, g, w, ulps.get(n, 0.0))

    rng = np.random.default_rng(3)
    a = rng.standard_normal((4, 6)).astype(np.float32)
    b = rng.standard_normal((6, 5)).astype(np.float32)
    v = rng.standard_normal((6,)).astype(np.float32)
    cube = rng.standard_normal((3, 4, 5)).astype(np.float32)
    ids = np.array([2, -1, 7, 0], np.int32)

    # --- strided views ------------------------------------------------------
    def views(a, b, v, c, i):
        at = a.T                                   # 6x4 transpose view
        return (
            a * v[None, :] + v[None, :],           # broadcast rows
            a + a[:, :1],                          # broadcast of a slice view
            at * 2.0 - b[:, :4],                   # transpose with a slice
            at @ a,                                # dot_general on a view
            (a.T @ a.T.T).sum(axis=0),             # transposes of views
            jnp.max(c.transpose(2, 0, 1), axis=1),  # reduce over a view
            jnp.concatenate([a[:, 1:3].T, b[:2, :4]], axis=0),
            jnp.pad(a.T[1:5], ((1, 0), (0, 2))),
            jnp.flip(c.transpose(1, 2, 0)[:, ::2], axis=(0, 2)),
            a.T.reshape(3, 8),                     # reshape of a strided view
            a[1:3].reshape(12),                    # reshape of a contiguous one
            jnp.take(b.T, i, axis=1, mode="clip"),  # gather from a view
            lax.dynamic_slice(c.transpose(2, 1, 0), (i[0], i[1], 0), (2, 2, 3)),
            lax.dynamic_update_slice(a, b[:3, :2].T, (i[3], i[0])),
            a[2, 3] * v + a[0, 0],                 # rank-0 slice views
            jnp.where(a.T > 0, at, -v[:, None]),   # select on views
            jnp.broadcast_to(c[:, :1, :], (3, 4, 5)) * c,
            a[::2, ::3] + 1.0,                     # strided slice
        )

    print("\n--- strided views ---")
    got, want = run(views, a, b, v, cube, ids)
    names = ["bcast row", "bcast of slice", "transpose - slice", "dot T",
             "dot TT", "reduce of transpose", "concat views", "pad view",
             "reverse views", "reshape strided", "reshape contiguous",
             "gather from view", "ds of view", "dus with view update",
             "rank-0 slices", "select views", "bcast slice 3d",
             "strided slice"]
    check_all(names, got, want,
              # XLA:CPU contracts a * v + v into a fused multiply-add.
              {"dot T": 8.0, "dot TT": 16.0, "bcast row": 2.0})

    # --- while: state and invariants ---------------------------------------
    def loops(a, b, v, c, i):
        def acc_body(k, st):
            # Pass-through invariants a, b (carried unchanged by fori_loop's
            # closure conversion only when written explicitly, as here).
            x, aa, bb = st
            return (x + aa[k % 4] * bb[k % 6, 0], aa, bb)
        res1 = lax.fori_loop(0, 5, acc_body, (v, a, b))

        def tr_body(_, m):           # body returns a view of its state
            return m.T * 1.0 + 0.5
        sq = a[:, :4]
        res2 = lax.fori_loop(0, 3, tr_body, sq)

        def two_slots(k, st):        # one init in two slots
            p, q = st
            return (p * 0.5 + q, q - p)
        res3 = lax.fori_loop(0, 4, two_slots, (v, v))

        def zero_trip(st):
            return st[0] < 0
        res4 = lax.while_loop(zero_trip, lambda st: (st[0] + 1, st[1] * 9.0),
                              (jnp.int32(3), b))[1]

        def take_over(k, m):         # init is a fresh scratch value
            return lax.dynamic_update_slice(m, lax.dynamic_slice(m, (k, 0), (1, 6)) * 2.0, (k, 0))
        res5 = lax.fori_loop(0, 4, take_over, a * 1.0 + 1.0)

        def host_state(k, m):        # init is the host argument itself
            return lax.dynamic_update_slice(m, lax.dynamic_slice(m, (0, k), (4, 1)) + 3.0, (0, k))
        res6 = lax.fori_loop(0, 5, host_state, c[0])

        # Pass-through also read after the loop.
        res7 = lax.fori_loop(0, 3, lambda k, st: (st[0] + st[1][k], st[1]),
                             (b[0], b))
        res7 = res7[0] + res7[1][2]

        def view_init(k, m):         # init is a broadcast view
            return m + jnp.float32(k)
        res8 = lax.fori_loop(0, 3, view_init, jnp.broadcast_to(v, (3, 6)))

        def data_dep(st):            # data-dependent trip count
            return st[0].sum() < 40.0
        res9 = lax.while_loop(data_dep, lambda st: (st[0] * 1.25 + 0.5, st[1]),
                              (jnp.abs(v), a))
        return res1[0], res2, res3[0], res3[1], res4, res5, res6, res7, \
            res8, res9[0], res9[1]

    print("\n--- while ---")
    got, want = run(loops, a, b, v, cube, ids)
    names = ["pass-through", "transposed state", "shared init p",
             "shared init q", "zero trip", "scratch takeover",
             "host-input state", "pass-through after loop", "view init",
             "data-dependent", "data-dependent invariant"]
    check_all(names, got, want,
              {"pass-through": 8.0, "transposed state": 8.0,
               "shared init p": 8.0, "shared init q": 8.0,
               "data-dependent": 8.0})

    # --- case / if ----------------------------------------------------------
    def branches(a, b, v, c, i):
        def br(k, x):
            return lax.switch(k, [lambda y: y + 1.0,
                                  lambda y: jnp.sin(y),
                                  lambda y: y.T.reshape(y.shape) * y],
                              x)
        sq = a[:, :4]
        outs = []
        for k in range(4):           # index from the host, incl. -1 and 7
            outs.append(br(i[k], sq))
        outs.append(lax.cond(a[0, 0] > 0, lambda y: y * 2.0,
                             lambda y: y - 1.0, v))
        outs.append(lax.cond(a[0, 0] < 0, lambda y: y * 2.0,
                             lambda y: y - 1.0, v))

        def loop_body(k, x):         # a branch inside a loop
            return lax.cond(k % 2 == 0, lambda y: y * 1.5,
                            lambda y: y - v, x)
        outs.append(lax.fori_loop(0, 5, loop_body, v))
        # A loop inside a branch; both branches return several results.
        def heavy(x):
            y = lax.fori_loop(0, 3, lambda k, z: z * 0.5 + x, x)
            return y, jnp.int32(1)
        def light(x):
            return x, jnp.int32(2)
        r, tag = lax.cond(i[3] == 0, heavy, light, v)
        outs.extend([r, tag])
        # Splat in one branch, buffer in the other.
        outs.append(lax.cond(i[0] > 5, lambda y: jnp.zeros_like(y),
                             lambda y: y * y, b))
        return tuple(outs)

    print("\n--- case / if ---")
    got, want = run(branches, a, b, v, cube, ids)
    names = ["switch 2", "switch -1 (clamped by jax)", "switch 7",
             "switch 0", "cond true", "cond false", "cond in loop",
             "loop in cond", "cond tag", "splat branch"]
    check_all(names, got, want,
              {"switch 2": 8.0, "switch 7": 8.0, "loop in cond": 8.0,
               "cond in loop": 8.0, "switch -1 (clamped by jax)": 8.0})

    # --- factorization loops (the shape of tlaloc's LU / QR emitters) -------
    n = 5
    g = rng.standard_normal((n, n)).astype(np.float32)

    def factor(m):
        rows = jnp.arange(n)

        def lu_step(k, st):          # partial pivoting: argmax, row swap,
            a, perm = st             # rank-1 update below the pivot
            col = jnp.where(rows >= k, jnp.abs(a[:, k]), -1.0)
            p = jnp.argmax(col).astype(jnp.int32)
            rk = lax.dynamic_slice(a, (k, 0), (1, n))
            rp = lax.dynamic_slice(a, (p, 0), (1, n))
            a = lax.dynamic_update_slice(a, rp, (k, 0))
            a = lax.dynamic_update_slice(a, rk, (p, 0))
            pk, pp = perm[k], perm[p]
            perm = perm.at[k].set(pp).at[p].set(pk)
            piv = a[k, k]
            l = jnp.where(rows > k, a[:, k] / piv, 0.0)
            urow = jnp.where(rows >= k, a[k], 0.0)
            a = a - l[:, None] * urow[None, :]
            a = a + jnp.where(rows[None, :] == k, l[:, None], 0.0)
            return a, perm
        lu, perm = lax.fori_loop(0, n, lu_step, (m, rows.astype(jnp.int32)))

        def qr_step(k, st):          # Householder column k
            r, q = st
            x = jnp.where(rows >= k, r[:, k], 0.0)
            alpha = -jnp.sign(x[k] + (x[k] == 0)) * jnp.sqrt(jnp.sum(x * x))
            vv = x - alpha * (rows == k)
            vn = jnp.sum(vv * vv)
            h = jnp.where(vn > 0, 2.0 / jnp.where(vn > 0, vn, 1.0), 0.0)
            r = r - h * vv[:, None] * (vv @ r)[None, :]
            q = q - h * (q @ vv)[:, None] * vv[None, :]
            return r, q
        r, q = lax.fori_loop(0, n - 1, qr_step,
                             (m, jnp.eye(n, dtype=jnp.float32)))
        return lu, perm, r, q

    print("\n--- factorization loops ---")
    got, want = run(factor, g)
    # Pivot choices must agree exactly; the factors to rounding.
    for nm_, gg, ww, tol in zip(["lu", "lu perm", "qr r", "qr q"], got, want,
                                [1e-5, 0, 1e-5, 1e-5], strict=True):
        if tol == 0:
            check(nm_, gg, ww)
            continue
        ok = gg.shape == ww.shape and np.allclose(gg, ww, rtol=tol, atol=tol)
        print(f"  {'OK ' if ok else 'BAD'} {nm_} (max|diff| "
              f"{np.max(np.abs(gg - ww)):.2e})")
        failures += not ok

    # --- hand-written while loops ------------------------------------------
    # Shapes JAX does not emit (it forwards loop invariants and closes over
    # outer values itself) but tlaloc does: pass-through slots, and regions
    # reading a value that is also a loop init.
    def raw(text, *args):
        outs = []
        for dev in (wafer, cpu):
            exe = dev.client.compile_and_load(text, [dev])
            res = exe.execute([jax.device_put(np.asarray(x), dev)
                               for x in args])
            outs.append([np.asarray(r) for r in res])
        return outs

    loop_head = """
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %c3 = stablehlo.constant dense<3> : tensor<i32>"""
    cond3 = """
    %lt = stablehlo.compare LT, %k, %c3, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %lt : tensor<i1>"""
    progs = {
        # The body reads its init (a host argument) as an outer value while
        # the state, initialised from it, changes.
        "init read in body (host)": """
func.func public @main(%x: tensor<6xf32>) -> tensor<6xf32> {""" + loop_head + """
  %w:2 = stablehlo.while(%k = %c0, %s = %x) : tensor<i32>, tensor<6xf32>
  cond {""" + cond3 + """
  } do {
    %n = stablehlo.multiply %s, %x : tensor<6xf32>
    %k1 = stablehlo.add %k, %c1 : tensor<i32>
    stablehlo.return %k1, %n : tensor<i32>, tensor<6xf32>
  }
  return %w#1 : tensor<6xf32>
}""",
        # Same with a scratch init.
        "init read in body (scratch)": """
func.func public @main(%x: tensor<6xf32>) -> tensor<6xf32> {""" + loop_head + """
  %y = stablehlo.add %x, %x : tensor<6xf32>
  %w:2 = stablehlo.while(%k = %c0, %s = %y) : tensor<i32>, tensor<6xf32>
  cond {""" + cond3 + """
  } do {
    %n = stablehlo.subtract %s, %y : tensor<6xf32>
    %m = stablehlo.multiply %n, %n : tensor<6xf32>
    %k1 = stablehlo.add %k, %c1 : tensor<i32>
    stablehlo.return %k1, %m : tensor<i32>, tensor<6xf32>
  }
  return %w#1 : tensor<6xf32>
}""",
        # tlaloc's shape: invariants carried as pass-through slots (a cache
        # and a table), one slot updated in place, the cache also read
        # after the loop.
        "pass-through slots": """
func.func public @main(%cache: tensor<4x3xf32>, %tab: tensor<3xi32>, %acc0: tensor<3xf32>) -> (tensor<3xf32>, tensor<4x3xf32>) {""" + loop_head + """
  %w:4 = stablehlo.while(%k = %c0, %c = %cache, %t = %tab, %a = %acc0) : tensor<i32>, tensor<4x3xf32>, tensor<3xi32>, tensor<3xf32>
  cond {""" + cond3 + """
  } do {
    %row = stablehlo.dynamic_slice %t, %k, sizes = [1] : (tensor<3xi32>, tensor<i32>) -> tensor<1xi32>
    %r = stablehlo.reshape %row : (tensor<1xi32>) -> tensor<i32>
    %line = stablehlo.dynamic_slice %c, %r, %c0, sizes = [1, 3] : (tensor<4x3xf32>, tensor<i32>, tensor<i32>) -> tensor<1x3xf32>
    %l = stablehlo.reshape %line : (tensor<1x3xf32>) -> tensor<3xf32>
    %a2 = stablehlo.add %a, %l : tensor<3xf32>
    %k1 = stablehlo.add %k, %c1 : tensor<i32>
    stablehlo.return %k1, %c, %t, %a2 : tensor<i32>, tensor<4x3xf32>, tensor<3xi32>, tensor<3xf32>
  }
  %after = stablehlo.multiply %w#1, %w#1 : tensor<4x3xf32>
  return %w#3, %after : tensor<3xf32>, tensor<4x3xf32>
}""",
        # The body returns its state transposed (a strided view of the
        # state array itself).
        "state transposed": """
func.func public @main(%x: tensor<3x3xf32>) -> tensor<3x3xf32> {""" + loop_head + """
  %w:2 = stablehlo.while(%k = %c0, %s = %x) : tensor<i32>, tensor<3x3xf32>
  cond {""" + cond3 + """
  } do {
    %d = stablehlo.add %s, %s : tensor<3x3xf32>
    %tr = stablehlo.transpose %d, dims = [1, 0] : (tensor<3x3xf32>) -> tensor<3x3xf32>
    %k1 = stablehlo.add %k, %c1 : tensor<i32>
    stablehlo.return %k1, %tr : tensor<i32>, tensor<3x3xf32>
  }
  return %w#1 : tensor<3x3xf32>
}""",
    }
    vec = rng.standard_normal((6,)).astype(np.float32)
    cache = rng.standard_normal((4, 3)).astype(np.float32)
    tab = np.array([3, 0, 3], np.int32)
    acc0 = rng.standard_normal((3,)).astype(np.float32)
    sq3 = rng.standard_normal((3, 3)).astype(np.float32)
    inputs = {"init read in body (host)": (vec,),
              "init read in body (scratch)": (vec,),
              "pass-through slots": (cache, tab, acc0),
              "state transposed": (sq3,)}

    print("\n--- hand-written while loops ---")
    for name, text in progs.items():
        got, want = raw(text, *inputs[name])
        for k, (g, w) in enumerate(zip(got, want, strict=True)):
            check(f"{name} #{k}", g, w, 4.0)

    print(f"\n{'ALL OK' if failures == 0 else f'{failures} FAILED'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
