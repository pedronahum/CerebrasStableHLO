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
    "subtract": np.subtract,
    "divide": np.divide,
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

    # Compute the expected outputs from manifest's kernel.
    if kernel == "passthrough":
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
    else:
        print(f"  BAD: unknown kernel '{kernel}' in manifest")
        return 1

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        for spec, arr in host_inputs:
            elems = int(np.prod(spec["shape"]))
            rt.h2d(spec["name"], arr, 1, 1, elems)
        rt.launch(manifest["launch"])
        for out_spec, want in zip(outputs, expected):
            elems = int(np.prod(out_spec["shape"]))
            got = rt.d2h(out_spec["name"], 1, 1, elems, dtype=np.float32)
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
