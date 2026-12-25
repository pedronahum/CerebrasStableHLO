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

import time

_T_MAIN = time.time()  # before numpy: its import counts as startup

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np


def main(argv=None, t0=None) -> int:
    """One run. `argv`: the command line (default sys.argv[1:]); `t0`: when
    the run started (default this process's start of main), for the phase
    times. simulator_server.py calls it in a forked child per request."""
    # allow_abbrev=False (Tier 2.1): the sim server validates argv option
    # names exactly, but argparse's default allow_abbrev=True would accept
    # `--output-d` as `--output-dir`, bypassing the server's path
    # confinement. Disable abbreviations so validation and parsing agree.
    p = argparse.ArgumentParser(allow_abbrev=False)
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
    p.add_argument("--timing-out", default=None,
                   help="write this run's phase times (JSON) here; the "
                        "plugin sets it under CEREBRASSTABLEHLO_TIMING_LOG")
    p.add_argument("--work-dir", default=None,
                   help="run the simulator here (it writes sim.log, "
                        "simfab_traces/, wio_flows_tmpdir.* into its working "
                        "directory); one per run lets runs go in parallel")
    p.add_argument("--simfab-threads", default="auto",
                   help="simulator worker threads, or 'auto' (default): 1 "
                        "on small fabrics, 4 on large ones (KNOWN_ISSUES §5)")
    args = p.parse_args(argv)
    timing = Phases(t0) if args.timing_out else None
    threads = simfab_threads(args.simfab_threads, manifest_path=args.manifest)
    if threads:
        os.environ["CEREBRASHLO_SIMFAB_THREADS"] = str(threads)

    manifest = json.loads(Path(args.manifest).read_text())

    # Tier 2.2: validate manifest buffer names before using them in paths.
    # The C++ side (Simulator.cpp parseBufferList) validates names too, but
    # this Python runner reads the manifest independently — a name with
    # '../' or '/' would escape input_dir/output_dir.
    def _validate_name(name):
        if not isinstance(name, str) or not name:
            return "empty or non-string"
        if "/" in name or "\\" in name or ".." in name:
            return "contains path separator or '..'"
        return None

    for section in ("inputs", "outputs"):
        for spec in manifest.get(section, []):
            err = _validate_name(spec.get("name", ""))
            if err:
                print(f"  BAD: manifest {section} name {spec.get('name')!r} "
                      f"{err}", file=sys.stderr)
                return 2

    # Apptainer-bound location for the cerebrashlo Python package. The
    # caller is expected to `cd` to the common parent of CerebrasHLO and
    # CerebrasStableHLO so this relative path resolves.
    sys.path.insert(0, os.path.abspath("CerebrasHLO/runtime"))
    if args.work_dir:
        for k in ("artifact", "input_dir", "output_dir", "timing_out"):
            if getattr(args, k):
                setattr(args, k, os.path.abspath(getattr(args, k)))
        os.chdir(args.work_dir)
        args.artifact = private_artifact(args.artifact, args.work_dir)
    from cerebrashlo.sdk_runtime import CerebrasRuntime
    if timing: timing.mark("import_sdk")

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
    if timing: timing.mark("read_inputs")

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        if timing: timing.mark("load")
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
        if timing: timing.mark("h2d")
        rt.launch(manifest["launch"])
        if timing: timing.mark("launch")
        for spec in manifest["outputs"]:
            if "spmd" in spec:
                arr = spmd_gather(rt, spec)
            else:
                elems = int(np.prod(spec["shape"]))
                x, y = pe(spec)
                arr = rt.d2h(spec["name"], 1, 1, elems,
                             dtype=np.float32, x=x, y=y)
            (output_dir / f"{spec['name']}.bin").write_bytes(arr.tobytes())
        if timing: timing.mark("d2h")
    if timing:
        timing.mark("stop")
        timing.write(args.timing_out)
    return 0


def private_artifact(src, work_dir):
    """A view of the artifact directory `src` that this run may write.
    Loading an artifact rewrites its generated/*.elf (MEMCPY_XY_ROUTES,
    coord, default), so two runs of one artifact at once (the shared cslc
    cache, parallel runs) fail ("Unable to map .../generated/default.elf").
    Everything else is linked; generated/ is copied."""
    dst = os.path.join(work_dir, "artifact")
    os.makedirs(dst, exist_ok=True)
    for name in os.listdir(src):
        s, d = os.path.join(src, name), os.path.join(dst, name)
        if os.path.lexists(d):
            continue
        if name == "generated":
            shutil.copytree(s, d)
        else:
            os.symlink(s, d)
    return dst


# Simulator worker threads by fabric size (KNOWN_ISSUES §5). On a 4-vCPU VM
# a 17-tile program simulated in 3.6 s with 1 thread and 14-16 s with 2, 4
# or the SDK's 16 (more threads than free cores spin); a 160-tile one in
# 538 s with 1, 264 s with 4 and 268 s with 16. On 12 vCPUs the 17-tile one
# takes 3.6 s with 1, 4 or 16 and a 94-tile one 97 s with 4, 8 or 12 (145 s
# with 1). One thread for small fabrics leaves the cores to parallel runs.
SMALL_FABRIC_TILES = 64


def simfab_threads(arg, manifest_path):
    """The thread count to ask the simulator for (None: the SDK default)."""
    if arg in (None, "", "default"):
        return None
    if arg != "auto":
        return int(arg)
    try:
        w, h = json.loads(Path(manifest_path).read_text())["fabric_dims"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return 1 if w * h <= SMALL_FABRIC_TILES else 4


class Phases:
    """Wall time of each phase of one run (KNOWN_ISSUES §5), plus the
    simulator's own report from sim.log (simulated cycles and the seconds
    it spent simulating them). Phases: startup (process start to main,
    Apptainer + Python), imports (numpy, ...), import_sdk, read_inputs, load (SdkRuntime
    construct + load + run: the simulator starts), h2d, launch, d2h, stop."""

    def __init__(self, t0=None):
        self.t0 = _T_MAIN if t0 is None else t0
        self.t = {"py_t0": round(self.t0, 3)}
        start = _process_start() if t0 is None else None
        if start is not None:
            self.t["startup"] = round(self.t0 - start, 3)
        self.last = self.t0
        self.mark("imports")

    def mark(self, name):
        now = time.time()
        self.t[name] = round(now - self.last, 3)
        self.last = now

    def write(self, path):
        self.t["py_s"] = round(self.last - self.t0, 3)
        self.t["py_t1"] = round(self.last, 3)
        self.t.update(_sim_log_stats(Path("sim.log")))
        Path(path).write_text(json.dumps(self.t))


def _process_start():
    """Start time (epoch seconds) of this process, from /proc (relative to
    uptime: /proc/stat's btime is whole seconds); None off Linux."""
    try:
        now = time.time()
        stat = Path("/proc/self/stat").read_text()
        ticks = int(stat.rsplit(")", 1)[1].split()[19])
        uptime = float(Path("/proc/uptime").read_text().split()[0])
        return now - (uptime - ticks / os.sysconf("SC_CLK_TCK"))
    except (OSError, ValueError, IndexError):
        return None


def _sim_log_stats(path):
    """The simulator's summary in sim.log (written to the working
    directory; runs are serialized by the plugin's lock, so it is ours)."""
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return {}
    out = {}
    m = re.search(r"Simulation used ([\d.]+) seconds, init-time=([\d.]+), "
                  r"total-time=([\d.]+), cycles=(\d+)", text)
    if m:
        out.update(sim_s=float(m[1]), sim_init_s=float(m[2]),
                   sim_total_s=float(m[3]), cycles=int(m[4]))
    m = re.search(r"tiles=(\d+), simulated_tiles=(\d+)", text)
    if m:
        out.update(tiles=int(m[1]), simulated_tiles=int(m[2]))
    m = re.search(r"dimX=(\d+), dimY=(\d+)", text)
    if m:
        out["fabric"] = f"{m[1]},{m[2]}"
    return out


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
