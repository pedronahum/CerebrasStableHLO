"""Run a CerebrasStableHLO-compiled artifact on the WSE simulator.

Spawned by the PJRT plugin's Execute path under
`CEREBRASSTABLEHLO_BACKEND=simulator`. The C++ side writes each input
tensor as raw f32 bytes to `<input_dir>/<name>.bin`, invokes us under
`cs_python` inside the `cs_sdk` Lima VM, and reads each output back from
`<output_dir>/<name>.bin`. Tensor shapes / dtypes / PE positions come
from the manifest.json the compile step wrote out.

The file layout is intentionally trivial — raw little-endian f32, no
header — so the C++ side can write/read with std::ofstream without
linking numpy. The manifest is the source of truth for shape/dtype/pe.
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
                   help="cslc output directory (contains bin/, out.json, …)")
    p.add_argument("--manifest", required=True,
                   help="manifest.json next to the CSL source")
    p.add_argument("--input-dir", required=True,
                   help="dir with one <name>.bin per manifest input")
    p.add_argument("--output-dir", required=True,
                   help="dir where one <name>.bin per manifest output "
                        "is written")
    p.add_argument("--cmaddr", default=None)
    args = p.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())

    # Apptainer-bound location for the cerebrashlo Python package. The
    # caller is expected to `cd` to the common parent of CerebrasHLO and
    # CerebrasStableHLO so this relative path resolves.
    sys.path.insert(0, "CerebrasHLO/runtime")
    from cerebrashlo.sdk_runtime import CerebrasRuntime

    def pe(spec):
        return tuple(spec.get("pe", [0, 0]))

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load each input from disk into a numpy array. The C++ side wrote
    # raw bytes; the shape and dtype come from the manifest. f32 is the
    # default; i32 inputs land here for `nn.Embed` (the indices into a
    # gather kernel).
    dtype_map = {"f32": np.float32, "i32": np.int32}
    inputs = []
    for spec in manifest["inputs"]:
        elems = int(np.prod(spec["shape"]))
        dtype_str = spec.get("dtype", "f32")
        if dtype_str not in dtype_map:
            print(f"  BAD: simulator backend only supports f32/i32 (got "
                  f"{dtype_str!r} for {spec['name']!r})", file=sys.stderr)
            return 2
        np_dtype = dtype_map[dtype_str]
        path = input_dir / f"{spec['name']}.bin"
        if not path.is_file():
            print(f"  BAD: missing input file {path}", file=sys.stderr)
            return 2
        arr = np.frombuffer(path.read_bytes(), dtype=np_dtype, count=elems)
        if arr.size != elems:
            print(f"  BAD: {path} has {arr.size} elements, expected {elems}",
                  file=sys.stderr)
            return 2
        inputs.append((spec, arr.copy()))

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        for spec, arr in inputs:
            elems = int(np.prod(spec["shape"]))
            x, y = pe(spec)
            rt.h2d(spec["name"], arr, 1, 1, elems, x=x, y=y)
        rt.launch(manifest["launch"])
        for spec in manifest["outputs"]:
            elems = int(np.prod(spec["shape"]))
            x, y = pe(spec)
            arr = rt.d2h(spec["name"], 1, 1, elems,
                         dtype=np.float32, x=x, y=y)
            (output_dir / f"{spec['name']}.bin").write_bytes(arr.tobytes())
    return 0


if __name__ == "__main__":
    sys.exit(main())
