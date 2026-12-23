#!/usr/bin/env python3
"""Wide-coverage JAX integration test for CerebrasStableHLO.

Each `check(...)` exercises a JAX idiom that lowers through StableHLO
and compares against a numpy reference. The first failure aborts the
process so the missing op is easy to identify. Add cases here as new
gaps are discovered.
"""
from __future__ import annotations

import math
import sys

import numpy as np

import jax
import jax.numpy as jnp


_FAILED: list[str] = []


def check(name: str, got, want, atol: float = 1e-4, rtol: float = 1e-4) -> None:
    g = np.asarray(got)
    w = np.asarray(want)
    if g.shape != w.shape:
        print(f"  BAD {name}: shape {g.shape} vs {w.shape}")
        _FAILED.append(name)
        return
    if g.dtype.kind != w.dtype.kind:
        # Allow int/uint mixups but not int vs float.
        if not (g.dtype.kind in "iu" and w.dtype.kind in "iu"):
            print(f"  BAD {name}: dtype {g.dtype} vs {w.dtype}")
            _FAILED.append(name)
            return
    if not np.allclose(g, w, atol=atol, rtol=rtol, equal_nan=True):
        diff = np.abs(g.astype(np.float64) - w.astype(np.float64)).max()
        print(f"  BAD {name}: max|diff|={diff}")
        _FAILED.append(name)
        return
    print(f"  OK  {name}")


def main() -> int:
    devs = jax.devices()
    print(f"devices: {devs}")
    if not devs or devs[0].platform != "cerebrasstablehlo":
        print(f"  BAD: expected cerebrasstablehlo, got {devs}")
        return 1
    rng = np.random.default_rng(0)
    x_np = rng.standard_normal((4, 5)).astype(np.float32)
    x = jnp.array(x_np)
    y_np = rng.standard_normal((4, 5)).astype(np.float32)
    y = jnp.array(y_np)

    # --- broadcasting in arithmetic ---
    a = jnp.arange(4, dtype=jnp.float32).reshape(4, 1)
    b = jnp.arange(5, dtype=jnp.float32).reshape(1, 5)
    check("broadcast_add", a + b,
          (np.arange(4).reshape(4,1) + np.arange(5).reshape(1,5)).astype(np.float32))
    check("broadcast_mul", x * jnp.float32(2.5), x_np * 2.5)

    # --- shape ops ---
    check("expand_dims",  jnp.expand_dims(x, 0),  x_np[None, ...])
    check("squeeze",      jnp.squeeze(jnp.expand_dims(x, 0), 0), x_np)
    check("ravel",        jnp.ravel(x),           x_np.ravel())
    check("stack",        jnp.stack([x, y], axis=0), np.stack([x_np, y_np]))
    check("concat0",      jnp.concatenate([x, y], axis=0), np.concatenate([x_np, y_np], 0))
    check("concat1",      jnp.concatenate([x, y], axis=1), np.concatenate([x_np, y_np], 1))
    check("tile",         jnp.tile(x, (1, 2)),    np.tile(x_np, (1, 2)))
    check("repeat",       jnp.repeat(x, 2, axis=0), np.repeat(x_np, 2, axis=0))
    check("split0",       jnp.split(x, 2, axis=0)[0], np.split(x_np, 2, axis=0)[0])
    check("flip0",        jnp.flip(x, axis=0),    np.flip(x_np, 0))

    # --- indexing ---
    check("slice_basic",  x[1:3, :], x_np[1:3, :])
    check("slice_stride", x[::2, ::2], x_np[::2, ::2])
    idx = jnp.array([0, 2, 3], dtype=jnp.int32)
    check("take_axis0",   x[idx],     x_np[np.array([0, 2, 3])])
    check("take_axis1",   jnp.take(x, jnp.array([1,4]), axis=1),
                          x_np[:, [1, 4]])
    along = jnp.array([[0,1,2,3,4],
                       [4,3,2,1,0],
                       [1,1,2,2,3],
                       [0,4,0,4,0]], dtype=jnp.int32)
    check("take_along_axis1", jnp.take_along_axis(x, along, axis=1),
                              np.take_along_axis(x_np, np.array(along), axis=1))

    # --- scatter via .at[].set / .add ---
    z = jnp.zeros((4, 5), dtype=jnp.float32)
    z2 = z.at[jnp.array([0, 2])].set(jnp.array([[1.,1,1,1,1],[2,2,2,2,2]],
                                                dtype=jnp.float32))
    want_z2 = np.zeros((4,5), np.float32)
    want_z2[0] = 1; want_z2[2] = 2
    check("at_set", z2, want_z2)
    z3 = jnp.zeros((4, 5), dtype=jnp.float32).at[jnp.array([0,0,1])].add(
        jnp.ones((3, 5), dtype=jnp.float32))
    want_z3 = np.zeros((4,5), np.float32); want_z3[0] = 2; want_z3[1] = 1
    check("at_add_accum", z3, want_z3)

    # --- gather with indexed non-collapsed window dims (regression: the
    # host interpreter used to skip the window offset on indexed dims, so
    # every output element read the clamped start instead of walking the
    # window) ---
    g_op = jnp.arange(40, dtype=jnp.float32).reshape(10, 4)
    g_si = jnp.array([[2, 1]], dtype=jnp.int32)
    g = jax.lax.gather(g_op, g_si,
                       dimension_numbers=jax.lax.GatherDimensionNumbers(
                           offset_dims=(1, 2), collapsed_slice_dims=(),
                           start_index_map=(0, 1)),
                       slice_sizes=(3, 2))
    check("gather_indexed_window", g,
          np.arange(40, dtype=np.float32).reshape(10, 4)[2:5, 1:3][None])

    # --- scatter drops out-of-bounds update windows (regression: the host
    # interpreter used to clamp the indices into the operand edge, writing
    # the wrong element; XLA and DESIGN.md "Indexing" drop the window) ---
    s_op = jnp.zeros((5,), dtype=jnp.float32)
    s_idx = jnp.array([[1], [7], [-2]], dtype=jnp.int32)
    s_upd = jnp.array([10., 20., 30.], dtype=jnp.float32)
    s_dn = jax.lax.ScatterDimensionNumbers(
        update_window_dims=(), inserted_window_dims=(0,),
        scatter_dims_to_operand_dims=(0,))
    check("scatter_oob_dropped", jax.lax.scatter(s_op, s_idx, s_upd, s_dn),
          np.array([0., 10., 0., 0., 0.], np.float32))
    check("scatter_add_oob_dropped",
          jax.lax.scatter_add(s_op, s_idx, s_upd, s_dn),
          np.array([0., 10., 0., 0., 0.], np.float32))
    check("scatter_in_range",
          jax.lax.scatter(s_op, jnp.array([[1], [3]], dtype=jnp.int32),
                          jnp.array([10., 20.], dtype=jnp.float32), s_dn),
          np.array([0., 10., 0., 20., 0.], np.float32))

    # --- reductions ---
    check("sum_axis", jnp.sum(x, axis=0), x_np.sum(0))
    check("mean_axis", jnp.mean(x, axis=1), x_np.mean(1))
    check("max_axis", jnp.max(x, axis=1), x_np.max(1))
    check("prod_all", jnp.prod(jnp.array([1.,2.,3.,4.])), np.float32(24.))
    check("all_axis", jnp.all(jnp.array([[True,False],[True,True]]), axis=0),
                      np.array([True, False]))
    check("any_axis", jnp.any(jnp.array([[True,False],[False,False]]), axis=0),
                      np.array([True, False]))

    # --- one_hot, log_softmax, softmax (jax.nn) ---
    check("one_hot", jax.nn.one_hot(jnp.array([0,2,1,3]), 4),
                     np.eye(4)[np.array([0,2,1,3])].astype(np.float32))
    check("log_softmax", jax.nn.log_softmax(x, axis=-1),
                         x_np - np.log(np.exp(x_np - x_np.max(-1, keepdims=True)).sum(-1, keepdims=True)) - x_np.max(-1, keepdims=True))
    check("softmax", jax.nn.softmax(x, axis=-1),
                     np.exp(x_np - x_np.max(-1, keepdims=True)) /
                         np.exp(x_np - x_np.max(-1, keepdims=True)).sum(-1, keepdims=True))

    # --- linear algebra extras ---
    check("einsum_ij_jk", jnp.einsum('ij,jk->ik', x, jnp.ones((5,2), dtype=jnp.float32)),
                          np.einsum('ij,jk->ik', x_np, np.ones((5,2), np.float32)))
    A = rng.standard_normal((2,3,4)).astype(np.float32)
    B = rng.standard_normal((2,4,5)).astype(np.float32)
    check("einsum_batched",
        jnp.einsum('bij,bjk->bik', jnp.array(A), jnp.array(B)),
        np.einsum('bij,bjk->bik', A, B))
    check("linalg_norm_l2", jnp.linalg.norm(x), np.linalg.norm(x_np))
    check("linalg_norm_axis", jnp.linalg.norm(x, axis=1),
                              np.linalg.norm(x_np, axis=1))

    # --- where / clip ---
    check("where", jnp.where(x > 0, x, -x), np.abs(x_np))
    check("clip", jnp.clip(x, -0.5, 0.5), np.clip(x_np, -0.5, 0.5))

    # --- bitwise / integer ---
    ii = jnp.array([0b1010, 0b1100, 0b0110], dtype=jnp.int32)
    check("bitwise_and", ii & jnp.int32(0b1100),
                         np.array([0b1010, 0b1100, 0b0110], np.int32) & 0b1100)
    check("bitwise_shl", ii << jnp.int32(1),
                         np.array([0b1010, 0b1100, 0b0110], np.int32) << 1)

    # --- shifts with out-of-range counts (regression: the host interpreter
    # masked the count with & 63 before validating, so a count of 64 became
    # a shift by 0 and negative counts wrapped into range; XLA gives 0 for
    # shl/shrl and the left operand's sign for shra) ---
    sx = jnp.array([1, -8], dtype=jnp.int32)
    check("shl_by_width", jax.lax.shift_left(sx, jnp.array([32, 32], jnp.int32)),
          np.array([0, 0], np.int32))
    check("shl_by_64", jax.lax.shift_left(sx, jnp.array([64, 64], jnp.int32)),
          np.array([0, 0], np.int32))
    check("shl_negative", jax.lax.shift_left(sx, jnp.array([-64, -64], jnp.int32)),
          np.array([0, 0], np.int32))
    check("shrl_by_width",
          jax.lax.shift_right_logical(sx, jnp.array([32, 32], jnp.int32)),
          np.array([0, 0], np.int32))
    check("shra_by_width",
          jax.lax.shift_right_arithmetic(sx, jnp.array([32, 32], jnp.int32)),
          np.array([0, -1], np.int32))
    check("shra_negative",
          jax.lax.shift_right_arithmetic(sx, jnp.array([-1, -1], jnp.int32)),
          np.array([0, -1], np.int32))
    check("shl_in_range",
          jax.lax.shift_left(sx, jnp.array([3, 1], jnp.int32)),
          np.array([8, -16], np.int32))

    # --- while iteration cap reports an error (regression: the host
    # interpreter used to break silently at the 1M-iteration safety cap and
    # return the partial state as a successful result) ---
    try:
        jax.jit(lambda c: jax.lax.while_loop(lambda v: v < 1_000_005,
                                             lambda v: v + 1, 0))(0)
        print("  BAD while_cap_errors: no error raised")
        _FAILED.append("while_cap_errors")
    except Exception as e:
        if "iteration" in str(e):
            print("  OK  while_cap_errors")
        else:
            print(f"  BAD while_cap_errors: unexpected error: {str(e)[:80]}")
            _FAILED.append("while_cap_errors")

    # --- triangular helpers ---
    check("triu", jnp.triu(jnp.ones((4,4), dtype=jnp.float32)),
                  np.triu(np.ones((4,4), np.float32)))
    check("tril", jnp.tril(jnp.ones((4,4), dtype=jnp.float32)),
                  np.tril(np.ones((4,4), np.float32)))

    # --- jax.lax.scan via while ---
    def scan_body(carry, x):
        return carry + x, carry
    final, ys = jax.lax.scan(scan_body, jnp.float32(0.),
                              jnp.arange(5, dtype=jnp.float32))
    check("scan_final", final, np.float32(0+1+2+3+4))
    check("scan_ys", ys, np.array([0., 0., 1., 3., 6.], np.float32))

    # --- vmap, cond, switch, fori_loop ---
    g_vmap = jax.vmap(lambda v: v ** 2 + 1)
    check("vmap", g_vmap(jnp.arange(8, dtype=jnp.float32)),
          np.arange(8, dtype=np.float32) ** 2 + 1)

    check("cond_true",
          jax.lax.cond(True, lambda v: v + 1, lambda v: v * 2,
                       jnp.float32(5.)),
          np.float32(6.))
    check("cond_false",
          jax.lax.cond(False, lambda v: v + 1, lambda v: v * 2,
                       jnp.float32(5.)),
          np.float32(10.))

    branches = [lambda v: v + 1, lambda v: v * 2, lambda v: v - 3]
    check("switch_1", jax.lax.switch(1, branches, jnp.float32(5.)),
          np.float32(10.))

    check("fori_loop",
          jax.lax.fori_loop(0, 10, lambda i, acc: acc + i, jnp.int32(0)),
          np.int32(45))

    check("linspace", jnp.linspace(0., 1., 5),
          np.linspace(0., 1., 5).astype(np.float32))

    check("clamp", jnp.clip(x, -0.5, 0.5),
          np.clip(x_np, -0.5, 0.5))

    # --- jax.grad + jit(grad) ---
    def grad_loss(w, xs):
        return jnp.sum((xs @ w) ** 2)
    w_init = jnp.array(rng.standard_normal((3, 1)).astype(np.float32))
    xs_in = jnp.array(rng.standard_normal((4, 3)).astype(np.float32))
    g_ref = 2 * np.asarray(xs_in).T @ (np.asarray(xs_in) @ np.asarray(w_init))
    check("grad", jax.grad(grad_loss)(w_init, xs_in), g_ref)
    check("jit(grad)", jax.jit(jax.grad(grad_loss))(w_init, xs_in), g_ref)

    # --- sort / argsort / top_k ---
    arr = jnp.array([3., 1, 4, 1, 5, 9, 2, 6])
    arr_np = np.asarray(arr)
    check("sort", jnp.sort(arr), np.sort(arr_np))
    check("argsort", jnp.argsort(arr).astype(np.int32),
          np.argsort(arr_np).astype(np.int32))
    vals, idx = jax.lax.top_k(arr, 3)
    check("top_k_vals", vals, np.array([9., 6, 5], np.float32))
    check("top_k_idx", idx, np.array([5, 7, 4], np.int32))

    # --- linear-algebra extras ---
    check("eye", jnp.eye(3), np.eye(3, dtype=np.float32))
    check("trace", jnp.trace(jnp.array([[1., 2], [3, 4]])), np.float32(5.))
    check("norm_l2", jnp.linalg.norm(jnp.array([3., 4.])), np.float32(5.))
    check("norm_l1", jnp.linalg.norm(jnp.array([3., 4.]), ord=1),
          np.float32(7.))

    # --- jax.random ---
    key = jax.random.PRNGKey(0)
    n = jax.random.normal(key, (4,))
    check("random_normal_shape", n.shape, (4,))
    # Regression (P0-16): ui32 mapped onto S32 and integer binops routed
    # through double, so RNG outputs came back with the wrong (signed) dtype
    # and duplicate values. Bit-exact value checks vs the CPU backend live in
    # pjrt_integer_semantics_test.py; here we assert the dtype survives.
    bits = np.asarray(jax.random.bits(key, (8,), dtype=jnp.uint32))
    if bits.dtype != np.uint32:
        print(f"  BAD random_bits_dtype: got {bits.dtype}, want uint32")
        _FAILED.append("random_bits_dtype")
    else:
        print("  OK  random_bits_dtype")

    # --- 2D convolution with SAME padding (NHWC / HWIO) ---
    rng2 = np.random.default_rng(1)
    conv_x = jnp.array(rng2.standard_normal((1, 4, 4, 2)).astype(np.float32))
    conv_k = jnp.array(rng2.standard_normal((3, 3, 2, 3)).astype(np.float32))
    conv_y = jax.lax.conv_general_dilated(
        conv_x, conv_k, (1, 1), "SAME",
        dimension_numbers=("NHWC", "HWIO", "NHWC"))
    # numpy reference with explicit (1, 1) padding.
    cxnp = np.pad(np.asarray(conv_x), ((0,0), (1,1), (1,1), (0,0)))
    cknp = np.asarray(conv_k)
    conv_ref = np.zeros((1, 4, 4, 3), np.float32)
    for i in range(4):
        for j in range(4):
            for o in range(3):
                acc = 0.0
                for kh in range(3):
                    for kw in range(3):
                        for ci in range(2):
                            acc += cxnp[0, i+kh, j+kw, ci] * cknp[kh, kw, ci, o]
                conv_ref[0, i, j, o] = acc
    check("conv2d_SAME", conv_y, conv_ref)

    # --- round, remainder, batchnorm, integer scatter via .at[].set ---
    check("round_even", jnp.round(jnp.array([1.4, 1.5, 1.6, 2.5])),
          np.array([1., 2, 2, 2]))
    check("remainder", jnp.mod(jnp.array([7., 9, 11]),
                                jnp.array([3., 4, 4])),
          np.array([1., 1, 3]))
    # BatchNorm-style mean/var normalisation.
    bn_x = jnp.array(rng.standard_normal((10, 4)).astype(np.float32))
    m = jnp.mean(bn_x, axis=0, keepdims=True)
    v = jnp.var(bn_x, axis=0, keepdims=True)
    bn_out = (bn_x - m) / jnp.sqrt(v + 1e-5)
    np_bnx = np.asarray(bn_x)
    np_m = np_bnx.mean(0, keepdims=True)
    np_v = np_bnx.var(0, keepdims=True)
    check("batchnorm", bn_out, (np_bnx - np_m) / np.sqrt(np_v + 1e-5))
    # Scatter with a scalar index — exercises the default index_vector_dim
    # path when the dict omits it (JAX does this for at[i].set(v)).
    check("at_set_scalar",
          jnp.arange(10, dtype=jnp.float32).at[5].set(99.),
          np.array([0., 1, 2, 3, 4, 99, 6, 7, 8, 9]))

    # --- VJP / JVP / value_and_grad / hessian ---
    def f_cube(v):
        return jnp.sum(v ** 3)
    vj_x = jnp.array([1., 2, 3])
    _, vj_fn = jax.vjp(f_cube, vj_x)
    (vj_g,) = vj_fn(jnp.float32(1.))
    check("vjp_grad", vj_g, 3 * np.array([1., 2, 3]) ** 2)
    _, jvp_t = jax.jvp(f_cube, (vj_x,), (jnp.ones_like(vj_x),))
    check("jvp_tangent", jvp_t, np.float32(3 * (1 + 4 + 9)))
    val, vg = jax.value_and_grad(f_cube)(vj_x)
    check("value_and_grad_val", val, np.float32(1 + 8 + 27))
    check("value_and_grad_grad", vg, 3 * np.array([1., 2, 3]) ** 2)
    h_fn = jax.jit(jax.hessian(lambda v: jnp.sum(v ** 2)))
    check("hessian", h_fn(jnp.array([1., 2, 3])), 2 * np.eye(3, dtype=np.float32))

    # --- Cross-entropy gradient via take_along_axis → scatter with batching
    # dims (the form JAX produces for label-indexed losses). This was the
    # primary failure mode that broke transformer training.
    def xent_loss(logits, labels):
        log_probs = jax.nn.log_softmax(logits)
        return -jnp.mean(
            jnp.take_along_axis(log_probs, labels[:, None], axis=-1))
    xent_logits = jnp.array([[2., 1, 0], [0, 1, 2]])
    xent_labels = jnp.array([0, 2], dtype=jnp.int32)
    xent_grad = jax.grad(xent_loss)(xent_logits, xent_labels)
    xent_sm = np.asarray(jax.nn.softmax(xent_logits))
    xent_oh = np.zeros_like(xent_sm)
    xent_oh[0, 0] = 1
    xent_oh[1, 2] = 1
    check("xent_grad", xent_grad, (xent_sm - xent_oh) / 2)

    # --- More end-to-end patterns ---
    # value_and_grad with has_aux
    def f_aux(v):
        return jnp.sum(v ** 2), v.shape
    val, g_va = jax.value_and_grad(f_aux, has_aux=True)(jnp.array([1., 2, 3]))
    check("value_and_grad_has_aux_val", val[0], np.float32(14.0))
    check("value_and_grad_has_aux_grad", g_va, np.array([2., 4, 6]))
    # Cumulative max via reduce_window with -inf init.
    check("cummax",
          jax.lax.cummax(jnp.array([3., 1, 4, 1, 5, 9, 2, 6])),
          np.array([3., 3, 4, 4, 5, 9, 9, 9]))
    # Batched matmul through einsum (uses dot_general with batching dims).
    A3 = jnp.array(rng.standard_normal((2, 3, 4)).astype(np.float32))
    B3 = jnp.array(rng.standard_normal((2, 4, 3)).astype(np.float32))
    check("batched_matmul",
          jnp.einsum('bij,bjk->bik', A3, B3),
          np.einsum('bij,bjk->bik', np.asarray(A3), np.asarray(B3)))
    # vmap with multiple in_axes
    def per_ex_loss(xb, wb):
        return jnp.sum((xb @ wb) ** 2)
    xb = jnp.array(rng.standard_normal((3, 2, 4)).astype(np.float32))
    wb = jnp.array(rng.standard_normal((3, 4, 1)).astype(np.float32))
    per_ex = jax.vmap(per_ex_loss)(xb, wb)
    check("vmap_multi_in_axes", per_ex.shape, (3,))
    # Value check (P0-8): shape-only passed even when the batched compute
    # was wrong; compare against a per-example numpy reference.
    xb_np, wb_np = np.asarray(xb), np.asarray(wb)
    vmap_ref = np.array([np.sum((xb_np[i] @ wb_np[i]) ** 2) for i in range(3)],
                        dtype=np.float32)
    check("vmap_multi_in_axes_values", per_ex, vmap_ref)

    print()
    if _FAILED:
        print(f"FAILED ({len(_FAILED)}): {_FAILED}")
        return 1
    print("ALL OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
