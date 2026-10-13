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
        if "spmd" in spec:
            elems *= spec["spmd"].get("words", 1)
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
            if "spmd" in spec:
                # One memcpy per row segment of the group's PEs (every rank
                # holds the same number of words).
                for (x0, y), n, blocks in _rows(spmd_blocks(spec, arr)):
                    rt.h2d(spec["name"], np.concatenate(blocks), len(blocks),
                           1, n, x=x0, y=y)
                continue
            elems = int(np.prod(spec["shape"]))
            x, y = pe(spec)
            rt.h2d(spec["name"], arr, 1, 1, elems, x=x, y=y)
        rt.launch(manifest["launch"])
        for spec in manifest["outputs"]:
            if "spmd" in spec:
                arr = spmd_gather(rt, spec)
            else:
                elems = int(np.prod(spec["shape"]))
                x, y = pe(spec)
                arr = rt.d2h(spec["name"], 1, 1, elems,
                             dtype=np.float32, x=x, y=y)
            (output_dir / f"{spec['name']}.bin").write_bytes(arr.tobytes())
    return 0


# ---- SPMD groups (CerebrasStableHLO DESIGN.md §3.5) ----------------------
# A tensor of an SPMD group lives on its ranks as a block distribution: rank
# r's number, read as mixed-radix digits over `counts` (the first most
# significant), picks block digit * blocks[k] .. + blocks[k] of dimension
# dims[k] (dims -1: none; those ranks hold the same blocks). Each rank's
# array is its block at full block size (a partial block is zero-padded);
# ranks past the product of the counts hold nothing. No dims: every rank
# holds the whole tensor. Each element is `words` 32-bit words.


def _spmd_boxes(spec):
    sp = spec["spmd"]
    shape = list(spec["shape"])
    dims, blocks, counts = sp["dims"], sp["blocks"], sp["counts"]
    total = int(np.prod(counts)) if counts else 1
    for r, pos in enumerate(sp["ranks"]):
        if dims and r >= total:
            continue
        lo = [0] * len(shape)
        alloc = list(shape)
        valid = list(shape)
        rem = r
        digits = [0] * len(counts)
        for k in range(len(counts) - 1, -1, -1):
            digits[k] = rem % counts[k]
            rem //= counts[k]
        for k, d in enumerate(dims):
            if d < 0:
                continue
            lo[d] = digits[k] * blocks[k]
            alloc[d] = min(blocks[k], shape[d])
            valid[d] = max(0, min(blocks[k], shape[d] - lo[d]))
        yield tuple(pos), lo, alloc, valid


def spmd_blocks(spec, arr):
    w = spec["spmd"].get("words", 1)
    shape = list(spec["shape"])
    g = arr.view(np.uint32).reshape(shape + ([w] if w > 1 else []))
    for pos, lo, alloc, valid in _spmd_boxes(spec):
        block = np.zeros(alloc + ([w] if w > 1 else []), dtype=np.uint32)
        sl = tuple(slice(0, v) for v in valid)
        src = tuple(slice(a, a + v) for a, v in zip(lo, valid))
        block[sl] = g[src]
        yield pos, block.ravel().view(arr.dtype)


def _rows(items):
    """Groups (pos, block) pairs into runs of adjacent PEs of one row:
    ((x0, y), words per PE, [blocks in x order])."""
    by = {}
    for (x, y), b in items:
        by.setdefault(y, {})[x] = b
    for y, row in sorted(by.items()):
        xs = sorted(row)
        start = 0
        for i in range(1, len(xs) + 1):
            if i == len(xs) or xs[i] != xs[i - 1] + 1:
                run = xs[start:i]
                yield (run[0], y), row[run[0]].size, [row[x] for x in run]
                start = i


def spmd_gather(rt, spec):
    w = spec["spmd"].get("words", 1)
    shape = list(spec["shape"])
    out = np.zeros(shape + ([w] if w > 1 else []), dtype=np.uint32)
    boxes = {pos: (lo, alloc, valid)
             for pos, lo, alloc, valid in _spmd_boxes(spec)}
    if not boxes:
        return out.ravel().view(np.float32)
    n = int(np.prod(next(iter(boxes.values()))[1])) * w
    for (x0, y), _, run in _rows((pos, np.zeros(n, dtype=np.uint32))
                                 for pos in boxes):
        a = rt.d2h(spec["name"], len(run), 1, n, dtype=np.uint32, x=x0, y=y)
        for i in range(len(run)):
            lo, alloc, valid = boxes[(x0 + i, y)]
            b = a[i * n:(i + 1) * n].reshape(alloc + ([w] if w > 1 else []))
            sl = tuple(slice(0, v) for v in valid)
            dst = tuple(slice(c, c + v) for c, v in zip(lo, valid))
            out[dst] = b[sl]
    return out.ravel().view(np.float32)


if __name__ == "__main__":
    sys.exit(main())
