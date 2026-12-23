#!/usr/bin/env python3
"""PE memory in the generic lowering (DESIGN.md §3.4, "Memory" and
"Loops"; KNOWN_ISSUES §6, §8), against XLA:CPU, on the WSE simulator.

- In-place updates after loops and branches: a while result held in a host
  input (the state took the input over, or a pass-through slot) is updated
  in place by the first dynamic_update_slice / scatter after the loop,
  values defined inside the regions no longer holding the array.
- Elementwise ops write into a host input that dies at them.
- A dense constant inside a while body is never overwritten in place: the
  next iteration reads it again. (The import pipeline hoists such constants
  out of the loop today; the lowering does not rely on it.)
- PE memory bounds: a sum over an 11000-element input (43 KB of buffers,
  more than the old 40 KB data budget) is left to cslc's link by the
  simulator backend and runs; a program cslc cannot fit (the same sum after power, atan2,
  cosine and sine: about 9 KB more code) is a typed error.
- Wide indices: tensors over 2^15 - 1 elements that are never stored
  whole (broadcast / transposed / sliced views read by reduce, dot_general,
  gather, reduce_window) run with i32 loop counters and flat indices.

    CerebrasStableHLO/.venv/bin/python test/memory_simulator_test.py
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

    def check(name, got, want, rtol=0.0):
        nonlocal failures
        ok = got.shape == want.shape and got.dtype == want.dtype
        if ok and rtol == 0.0:
            ok = bool(np.array_equal(got, want))
        elif ok:
            ok = bool(np.allclose(got, want, rtol=rtol, atol=rtol))
        print(f"  {'OK ' if ok else 'BAD'} {name}")
        if not ok:
            print(f"      got  {got.ravel()[:12]}\n      want {want.ravel()[:12]}")
            failures += 1

    def raw(text, *args):
        outs = []
        for dev in (wafer, cpu):
            exe = dev.client.compile_and_load(text, [dev])
            res = exe.execute([jax.device_put(np.asarray(x), dev)
                               for x in args])
            outs.append([np.asarray(r) for r in res])
        return outs

    def jit(fn, *args):
        got = jax.jit(fn, device=wafer)(*args)
        want = jax.jit(fn, device=cpu)(*[jax.device_put(np.asarray(a), cpu)
                                         for a in args])
        if not isinstance(got, (tuple, list)):
            got, want = [got], [want]
        return [np.asarray(g) for g in got], [np.asarray(w) for w in want]

    rng = np.random.default_rng(11)
    x6 = rng.standard_normal((6,)).astype(np.float32)
    cache = rng.standard_normal((4, 6)).astype(np.float32)
    row1 = rng.standard_normal((1, 6)).astype(np.float32)

    loop_head = """
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %c3 = stablehlo.constant dense<3> : tensor<i32>"""
    cond3 = """
    %lt = stablehlo.compare LT, %k, %c3, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %lt : tensor<i1>"""

    print("--- in place after loops and branches ---")
    progs = {
        # The state takes the host cache over; the update after the loop
        # writes the loop result in place.
        "update after a loop (state from a host input)": ("""
func.func public @main(%c: tensor<4x6xf32>, %r: tensor<1x6xf32>) -> tensor<4x6xf32> {""" + loop_head + """
  %w:2 = stablehlo.while(%k = %c0, %s = %c) : tensor<i32>, tensor<4x6xf32>
  cond {""" + cond3 + """
  } do {
    %h = stablehlo.constant dense<0.5> : tensor<4x6xf32>
    %n = stablehlo.multiply %s, %h : tensor<4x6xf32>
    %k1 = stablehlo.add %k, %c1 : tensor<i32>
    stablehlo.return %k1, %n : tensor<i32>, tensor<4x6xf32>
  }
  %u = stablehlo.dynamic_update_slice %w#1, %r, %c1, %c0 : (tensor<4x6xf32>, tensor<1x6xf32>, tensor<i32>, tensor<i32>) -> tensor<4x6xf32>
  return %u : tensor<4x6xf32>
}""", (cache, row1)),
        # A pass-through slot (the cache carried unchanged), written after
        # the loop; the loop also reads it.
        "update after a loop (pass-through slot)": ("""
func.func public @main(%c: tensor<4x6xf32>, %r: tensor<1x6xf32>) -> (tensor<4x6xf32>, tensor<6xf32>) {""" + loop_head + """
  %z = stablehlo.constant dense<0.0> : tensor<6xf32>
  %w:3 = stablehlo.while(%k = %c0, %cc = %c, %acc = %z) : tensor<i32>, tensor<4x6xf32>, tensor<6xf32>
  cond {""" + cond3 + """
  } do {
    %sl = stablehlo.dynamic_slice %cc, %k, %c0, sizes = [1, 6] : (tensor<4x6xf32>, tensor<i32>, tensor<i32>) -> tensor<1x6xf32>
    %v = stablehlo.reshape %sl : (tensor<1x6xf32>) -> tensor<6xf32>
    %a2 = stablehlo.add %acc, %v : tensor<6xf32>
    %k1 = stablehlo.add %k, %c1 : tensor<i32>
    stablehlo.return %k1, %cc, %a2 : tensor<i32>, tensor<4x6xf32>, tensor<6xf32>
  }
  %u = stablehlo.dynamic_update_slice %w#1, %r, %c3, %c0 : (tensor<4x6xf32>, tensor<1x6xf32>, tensor<i32>, tensor<i32>) -> tensor<4x6xf32>
  return %u, %w#2 : tensor<4x6xf32>, tensor<6xf32>
}""", (cache, row1)),
        # A branch result, updated after the branch.
        "update after a branch": ("""
func.func public @main(%c: tensor<4x6xf32>, %r: tensor<1x6xf32>, %p: tensor<i1>) -> tensor<4x6xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %b = "stablehlo.if"(%p) ({
    %n = stablehlo.negate %c : tensor<4x6xf32>
    "stablehlo.return"(%n) : (tensor<4x6xf32>) -> ()
  }, {
    "stablehlo.return"(%c) : (tensor<4x6xf32>) -> ()
  }) : (tensor<i1>) -> tensor<4x6xf32>
  %u = stablehlo.dynamic_update_slice %b, %r, %c2, %c0 : (tensor<4x6xf32>, tensor<1x6xf32>, tensor<i32>, tensor<i32>) -> tensor<4x6xf32>
  return %u : tensor<4x6xf32>
}""", (cache, row1, np.array(True))),
        # A dense constant inside the loop body, updated in place there:
        # every iteration must see the constant again, not the previous
        # iteration's update.
        "dense constant in a loop body": ("""
func.func public @main(%x: tensor<6xf32>) -> tensor<6xf32> {""" + loop_head + """
  %w:2 = stablehlo.while(%k = %c0, %s = %x) : tensor<i32>, tensor<6xf32>
  cond {""" + cond3 + """
  } do {
    %t = stablehlo.constant dense<[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]> : tensor<6xf32>
    %one = stablehlo.constant dense<100.0> : tensor<1xf32>
    %u = stablehlo.dynamic_update_slice %t, %one, %k : (tensor<6xf32>, tensor<1xf32>, tensor<i32>) -> tensor<6xf32>
    %n = stablehlo.add %s, %u : tensor<6xf32>
    %k1 = stablehlo.add %k, %c1 : tensor<i32>
    stablehlo.return %k1, %n : tensor<i32>, tensor<6xf32>
  }
  return %w#1 : tensor<6xf32>
}""", (x6,)),
        # The same with an elementwise op consuming the constant.
        "dense constant in a loop body (elementwise)": ("""
func.func public @main(%x: tensor<6xf32>) -> tensor<6xf32> {""" + loop_head + """
  %w:2 = stablehlo.while(%k = %c0, %s = %x) : tensor<i32>, tensor<6xf32>
  cond {""" + cond3 + """
  } do {
    %t = stablehlo.constant dense<[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]> : tensor<6xf32>
    %e = stablehlo.multiply %t, %t : tensor<6xf32>
    %n = stablehlo.add %s, %e : tensor<6xf32>
    %k1 = stablehlo.add %k, %c1 : tensor<i32>
    stablehlo.return %k1, %n : tensor<i32>, tensor<6xf32>
  }
  return %w#1 : tensor<6xf32>
}""", (x6,)),
    }
    for name, (text, args) in progs.items():
        got, want = raw(text, *args)
        for k, (g, w) in enumerate(zip(got, want, strict=True)):
            check(f"{name} [{k}]", g, w)

    print("\n--- elementwise into a dying host input ---")
    a = rng.standard_normal((5, 7)).astype(np.float32)
    b = rng.standard_normal((5, 7)).astype(np.float32)
    got, want = jit(lambda a, b: (jnp.tanh(a) * 2.0 + b, jnp.exp(b) - a),
                    a, b)
    check("two results reading both inputs [0]", got[0], want[0], 1e-6)
    check("two results reading both inputs [1]", got[1], want[1], 1e-6)
    got, want = jit(lambda a: jnp.sqrt(jnp.abs(a)) + a.T.sum(), a)
    check("input also read through a view", got[0], want[0], 1e-5)

    print("\n--- PE memory bounds ---")
    big = rng.standard_normal((11000,)).astype(np.float32)
    got, want = raw("""
func.func public @main(%a: tensor<11000xf32>) -> tensor<f32> {
  %z = stablehlo.constant dense<0.0> : tensor<f32>
  %s = stablehlo.reduce(%a init: %z) applies stablehlo.add across dimensions = [0] : (tensor<11000xf32>, tensor<f32>) -> tensor<f32>
  return %s : tensor<f32>
}""", big)
    check("sum of 11000 elements (43 KB of buffers)", got[0], want[0], 1e-4)
    over = """
func.func public @main(%a: tensor<11000xf32>) -> tensor<f32> {
  %h = stablehlo.constant dense<1.5> : tensor<11000xf32>
  %w = stablehlo.power %a, %h : tensor<11000xf32>
  %t = stablehlo.atan2 %w, %h : tensor<11000xf32>
  %c = stablehlo.cosine %t : tensor<11000xf32>
  %p = stablehlo.sine %c : tensor<11000xf32>
  %z = stablehlo.constant dense<0.0> : tensor<f32>
  %s = stablehlo.reduce(%p init: %z) applies stablehlo.add across dimensions = [0] : (tensor<11000xf32>, tensor<f32>) -> tensor<f32>
  return %s : tensor<f32>
}"""
    # With SPMD groups off, the result's one PE does not fit: a typed error.
    os.environ["CEREBRASSTABLEHLO_SPMD_MAX_RANKS"] = "1"
    try:
        wafer.client.compile_and_load(over, [wafer])
        print("  BAD a program over PE memory compiled")
        failures += 1
    except Exception as e:  # noqa: BLE001
        ok = "does not fit in PE memory" in str(e)
        print(f"  {'OK ' if ok else 'BAD'} a PE cslc cannot fit is a typed "
              "error")
        if not ok:
            print(f"      {str(e)[:300]}")
            failures += 1
    finally:
        del os.environ["CEREBRASSTABLEHLO_SPMD_MAX_RANKS"]
    # With groups (the default) it runs on an SPMD group (DESIGN.md §3.5).
    got, want = raw(over, np.abs(big))
    check("the same program on an SPMD group", got[0], want[0], 1e-3)

    print("\n--- wide indices (tensors over 2^15 - 1 elements, never stored) ---")
    # Each reads about 41000 elements: the simulator runs ~50k loop
    # iterations a minute.
    v = rng.standard_normal((256,)).astype(np.float32)
    w = rng.standard_normal((205,)).astype(np.float32)
    m = rng.standard_normal((8, 40)).astype(np.float32)
    got, want = jit(lambda v: jnp.sum(jnp.broadcast_to(v[:160, None],
                                                       (160, 256)), axis=0), v)
    check("reduce over a 160x256 broadcast (axis 0)", got[0], want[0], 1e-5)
    got, want = jit(lambda v: jnp.max(jnp.broadcast_to(v, (4, 40, 256)),
                                      axis=(0, 1)), v)
    check("max over a 4x40x256 broadcast", got[0], want[0])
    got, want = jit(lambda v, w: jnp.broadcast_to(w, (200, 205)) @
                    jnp.broadcast_to(v[:205, None], (205, 1)), v, w)
    check("dot_general of a 200x205 broadcast view", got[0], want[0], 1e-4)
    got, want = jit(lambda m: jnp.sum(
        jnp.transpose(jnp.broadcast_to(m, (128, 8, 40)), (2, 0, 1))[3:37:5],
        axis=(1, 2)), m)
    check("sliced transpose of a 128x8x40 broadcast", got[0], want[0], 1e-4)

    print("ALL OK" if failures == 0 else f"{failures} BAD")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
