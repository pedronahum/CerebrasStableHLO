#!/usr/bin/env python3
"""Run a StableHLO text file on JAX's CPU backend and on the
cerebrasstablehlo device with the same random inputs, and compare.

    CEREBRASSTABLEHLO_BACKEND=simulator \\
        .venv/bin/python -I test/stablehlo_text_compare.py prog.mlir [seed]

Takes the pretty-printed form (what tlaloc emits, or `jax.jit(f).lower(...)
.as_text()`); both sides compile the same text. f32 arguments are standard
normal, square trailing matrices get n·I added so factorizations are well
conditioned; i32 arguments are drawn from {0, 1, 2}, i1 from {false, true}.
Useful for checking a dumped program (e.g. one retyped from f64 to f32)
without the frontend that produced it.
"""
from __future__ import annotations

import re
import sys

import numpy as np


def main() -> int:
    import jax

    text = open(sys.argv[1]).read()
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    sig = (re.search(r'function_type = \(([^)]*)\) ->', text) or
           re.search(r'func\.func[^(]*\(([^)]*)\) ->', text))
    if not sig:
        print("no entry function signature found")
        return 2
    rng = np.random.default_rng(seed)
    args = []
    for ty in re.findall(r'tensor<([^>]*)>', sig.group(1)):
        parts = ty.split('x')
        et, shape = parts[-1], [int(p) for p in parts[:-1]]
        if et == 'f32':
            a = rng.standard_normal(shape).astype(np.float32)
            if len(shape) >= 2 and shape[-1] == shape[-2]:
                a = a + np.eye(shape[-1], dtype=np.float32) * shape[-1]
        elif et == 'i32':
            a = rng.integers(0, 3, shape).astype(np.int32)
        elif et == 'i1':
            a = rng.integers(0, 2, shape).astype(bool)
        else:
            print(f"argument element type {et} is not handled")
            return 2
        args.append(a)

    def run(dev):
        exe = dev.client.compile_and_load(text, [dev])
        outs = exe.execute([jax.device_put(a, dev) for a in args])
        return [np.asarray(o) for o in outs]

    want = run(jax.devices("cpu")[0])
    # Never compare against an unspecified default device: without the plugin that
    # would be CPU-vs-CPU and every program would "pass".
    try:
        cdev = jax.devices("cerebrasstablehlo")[0]
    except (RuntimeError, IndexError) as e:
        print(f"no cerebrasstablehlo device ({e}) — refusing to compare CPU against CPU",
              file=sys.stderr)
        return 2
    if cdev.platform != "cerebrasstablehlo":
        print(f"expected platform 'cerebrasstablehlo', got '{cdev.platform}'",
              file=sys.stderr)
        return 2
    got = run(cdev)
    if len(got) != len(want):
        print(f"BAD: output count differs: cerebrasstablehlo {len(got)} vs cpu {len(want)}")
        return 1
    bad = 0
    for k, (g, w) in enumerate(zip(got, want, strict=True)):
        if g.dtype.kind == 'f':
            d = float(np.max(np.abs(g.astype(np.float64) - w))) if g.size else 0.0
            r = d / max(float(np.max(np.abs(w))), 1e-30) if g.size else 0.0
            ok = g.shape == w.shape and np.allclose(g, w, rtol=1e-4, atol=1e-5)
        else:
            d = r = float(np.sum(g != w))
            ok = g.shape == w.shape and d == 0
        bad += not ok
        print(f"  result {k} {g.shape} {g.dtype}: max|diff| {d:.3g} "
              f"rel {r:.3g} {'OK' if ok else 'BAD'}")
    print("ALL OK" if bad == 0 else f"{bad} BAD")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
