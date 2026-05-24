"""Run the S0 identity artifact on the WSE simulator inside the cs_sdk VM.

Reads `manifest.json` next to the artifact directory, h2d's a host array
under each input symbol, launches main, d2h's each output symbol, and
checks that out0 matches in0 bit-for-bit. Mirrors the simplest existing
CerebrasHLO end-to-end test (examples/p1_gemm/run_p1_gemm.py).

This script must run *inside* the cs_sdk Lima VM via `cs_python`, since
the Cerebras SDK Python bindings only resolve there. The shell wrapper
above handles the cross-VM invocation.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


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
    assert manifest["kernel"] == "passthrough", \
        f"expected passthrough kernel, got {manifest['kernel']!r}"
    inputs = manifest["inputs"]
    outputs = manifest["outputs"]
    assert len(inputs) == len(outputs), \
        "passthrough requires matching input/output counts"

    # The Cerebras SDK Python imports only work inside the cs_sdk VM. The
    # Apptainer container that cs_python spawns only binds $PWD by default;
    # the shell wrapper above runs us from /Users/pedro/programming (the
    # common parent of CerebrasHLO and CerebrasStableHLO) so both directory
    # trees are visible.
    sys.path.insert(0, "CerebrasHLO/runtime")
    from cerebrashlo.sdk_runtime import CerebrasRuntime

    rng = np.random.default_rng(0)
    host_inputs = []
    for spec in inputs:
        elems = int(np.prod(spec["shape"]))
        arr = rng.standard_normal(elems).astype(np.float32)
        host_inputs.append((spec, arr))

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        for spec, arr in host_inputs:
            elems = int(np.prod(spec["shape"]))
            rt.h2d(spec["name"], arr, 1, 1, elems)
        rt.launch(manifest["launch"])
        for (spec, arr), out_spec in zip(host_inputs, outputs):
            elems = int(np.prod(out_spec["shape"]))
            got = rt.d2h(out_spec["name"], 1, 1, elems, dtype=np.float32)
            if not np.array_equal(got, arr):
                bad = np.where(got != arr)[0]
                print(f"  BAD {out_spec['name']}: {bad.size} elements differ; "
                      f"first {bad[:5].tolist()}")
                print(f"  expected: {arr[:8]}")
                print(f"  got:      {got[:8]}")
                return 1
            print(f"  OK  {out_spec['name']}: {elems} f32 round-tripped")
    print("ALL OK — S0 identity round-trips through WSE simulator")
    return 0


if __name__ == "__main__":
    sys.exit(main())
