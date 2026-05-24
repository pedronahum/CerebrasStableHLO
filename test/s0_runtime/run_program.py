"""Run a CerebrasStableHLO-compiled artifact on the WSE simulator and
verify the output matches a numpy reference. Supports both the S0
passthrough kernel and the S1a single binary elementwise kernels
(@add, @multiply, @subtract, @divide, @maximum, @minimum) — the
reference is selected from manifest.json's `kernel` field.

Must run inside the cs_sdk Lima VM via `cs_python`. The wrapper that
invokes this script `cd`'s to the common parent of CerebrasHLO and
CerebrasStableHLO so the Apptainer container can see both trees.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


_BINARY_OPS = {
    "add": np.add,
    "multiply": np.multiply,
    "mul": np.multiply,
    "subtract": np.subtract,
    "sub": np.subtract,
    "divide": np.divide,
    "div": np.divide,
    "maximum": np.maximum,
    "minimum": np.minimum,
}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--artifact", required=True,
                   help="path to the cslc output directory (e.g. csl/out)")
    p.add_argument("--manifest", required=True,
                   help="path to manifest.json (typically alongside the CSL)")
    p.add_argument("--cmaddr", default=None,
                   help="optional CM address for real hardware")
    p.add_argument("--reference", default=None,
                   help="for kernel='pipeline' (multi-op chains): a Python "
                        "expression yielding the expected flat output array "
                        "with in0, in1, ... bound to numpy arrays reshaped "
                        "per manifest. e.g. '((in0 + in1) * in2).ravel()'")
    args = p.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    kernel = manifest["kernel"]
    inputs = manifest["inputs"]
    outputs = manifest["outputs"]

    # Apptainer container only binds $PWD; we expect to be `cd`'d to the
    # common parent of CerebrasHLO and CerebrasStableHLO.
    sys.path.insert(0, "CerebrasHLO/runtime")
    from cerebrashlo.sdk_runtime import CerebrasRuntime

    rng = np.random.default_rng(0)
    # Build host inputs for every declared input symbol.
    host_inputs = []
    for spec in inputs:
        elems = int(np.prod(spec["shape"]))
        arr = rng.standard_normal(elems).astype(np.float32)
        host_inputs.append((spec, arr))

    # An explicit --reference always wins — handy for both pipeline
    # programs and one-shot kernels we don't have a built-in formula
    # for (e.g. @rmsnorm). Evaluated with in0/in1/... bound to the
    # host inputs reshaped per manifest.
    if args.reference:
        ns = {f"in{i}": host_inputs[i][1].reshape(host_inputs[i][0]["shape"])
              for i in range(len(host_inputs))}
        ns["np"] = np
        try:
            ref = eval(args.reference, ns)
        except Exception as e:
            print(f"  BAD: --reference '{args.reference}' raised: {e!r}")
            return 1
        ref_arr = np.asarray(ref).astype(np.float32)
        expected = [ref_arr.ravel()]
    # Compute the expected outputs from manifest's kernel.
    elif kernel == "passthrough":
        expected = [arr for _, arr in host_inputs]
    elif kernel in _BINARY_OPS:
        if len(host_inputs) != 2 or len(outputs) != 1:
            print(f"  BAD: @{kernel} expected 2 inputs / 1 output, got "
                  f"{len(host_inputs)} / {len(outputs)}")
            return 1
        a, b = host_inputs[0][1], host_inputs[1][1]
        expected = [_BINARY_OPS[kernel](a, b).astype(np.float32)]
    elif kernel == "gemm":
        # A @ B = C, with the manifest carrying the original 2-D shapes.
        # The flat 1-D arrays we h2d'd represent row-major elements.
        if len(host_inputs) != 2 or len(outputs) != 1:
            print(f"  BAD: @gemm expected 2 inputs / 1 output, got "
                  f"{len(host_inputs)} / {len(outputs)}")
            return 1
        a_spec, a = host_inputs[0]
        b_spec, b = host_inputs[1]
        A = a.reshape(a_spec["shape"])
        B = b.reshape(b_spec["shape"])
        expected = [(A @ B).astype(np.float32).ravel()]
    elif kernel == "pipeline":
        # Multi-rect chain — caller had the chance to pass --reference;
        # without it we can still run and just skip numeric verification.
        print("  WARN: kernel='pipeline' with no --reference; running "
              "without numeric verification")
        expected = None
    else:
        print(f"  BAD: unknown kernel '{kernel}' in manifest (and no "
              f"--reference provided)")
        return 1

    # Read each spec's PE position. For single-rect programs it's [0, 0];
    # for the composer's multi-rect pipeline the manifest annotates each
    # symbol with which PE the buffer lives on (e.g. in2 may be at [1, 0]
    # when it feeds the second rect of a linear chain).
    def pe(spec):
        return tuple(spec.get("pe", [0, 0]))

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        for spec, arr in host_inputs:
            elems = int(np.prod(spec["shape"]))
            x, y = pe(spec)
            rt.h2d(spec["name"], arr, 1, 1, elems, x=x, y=y)
        rt.launch(manifest["launch"])
        for idx, out_spec in enumerate(outputs):
            elems = int(np.prod(out_spec["shape"]))
            x, y = pe(out_spec)
            got = rt.d2h(out_spec["name"], 1, 1, elems,
                         dtype=np.float32, x=x, y=y)
            if expected is None:
                print(f"  ?? {out_spec['name']}: {elems} f32 produced "
                      f"(no reference)")
                continue
            want = expected[idx]
            if not np.allclose(got, want, atol=1e-6, rtol=1e-6):
                diff = np.abs(got - want).max()
                print(f"  BAD {out_spec['name']}: max|diff|={diff}")
                print(f"  expected: {want[:8]}")
                print(f"  got:      {got[:8]}")
                return 1
            print(f"  OK  {out_spec['name']}: {elems} f32 match (@{kernel})")
    print(f"ALL OK — @{kernel} round-trips through WSE simulator")
    return 0


if __name__ == "__main__":
    sys.exit(main())
