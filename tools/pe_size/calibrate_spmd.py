#!/usr/bin/env python3
"""Checks the importer's PE memory bounds for SPMD groups against cslc
(DESIGN.md §3.5, "Group size"; KNOWN_ISSUES §1 and §6).

calibrate.py measures one-PE regions only. Group regions carry more index
arithmetic per statement line, the group primitives and the segmented
rotation helper, so their upper bound is fitted separately. Here a set of
corpus programs is imported on SPMD groups (their natural groups, and small
programs forced onto groups of 4 to 48 ranks with tensors over 8 or 64
words split: CEREBRASSTABLEHLO_SPMD_RANKS / _SPMD_REP_WORDS), compiled with
cslc in the cs_sdk VM, and every group region's real footprint (the
largest end of .bss over its ranks' ELFs) is compared with the bounds in
its dump header ("D data bytes, L code lines, H helper bytes, lo..hi PE
bytes"). It prints violations and the per-line envelope the measurements
support.

    CerebrasStableHLO/.venv/bin/python tools/pe_size/calibrate_spmd.py

Compiles go to build/pe_size/spmd/<name>/ and are reused across runs.
Exit status 1 when a bound is violated.
"""
from __future__ import annotations

import json
import os
import struct
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrate import CSLC, LANE, LINK_END, REPO, TRANSLATE, VM, bss_end  # noqa: E402

WORK = REPO / "build" / "pe_size" / "spmd"
HDR = re.compile(r"// ===== kept result ([\d ]+) on (\d+) ranks: (\d+) data bytes, "
                 r"(\d+) code lines, (\d+) helper bytes, (\d+)\.\.(\d+) PE "
                 r"bytes")

# (corpus program glob, forced ranks or 0, replication words or 0)
CASES = [
    ("PjrtGatedDeltaOpsTest_mlir_234_13661.848202041667.txt", 0, 0),
    ("PjrtGatedDeltaOpsTest_mlir_234_13661.542936458334.txt", 6, 8),
    ("PjrtGatedDeltaOpsTest_mlir_234_13661.542936458334.txt", 24, 8),
    ("PjrtGatedDeltaOpsTest_mlir_234_13661.542936458334.txt", 48, 8),
    ("PjrtGatedDeltaOpsTest_mlir_321_13661.477121541668.txt", 12, 8),
    ("PjrtGatedDeltaOpsTest_mlir_169_13661.617266833335.txt", 8, 8),
    ("PjrtBlockwisePagedAttentionTest_mlir_86_13646.502479416667.txt", 0, 0),
    ("PjrtBlockwisePagedAttentionTest_mlir_98_13646.581729875.txt", 0, 0),
    ("PjrtBlockwisePagedAttentionTest_mlir_45_13646.4612825.txt", 0, 0),
    ("PjrtBlockwisePagedAttentionTest_mlir_39_13646.600892416667.txt", 0, 0),
    ("PjrtPagedAttentionSmokeTest_mlir_*", 8, 8),
    ("PjrtLinalgTest_mlir_*", 6, 8),
    ("PjrtConvSmokeTest_mlir_*", 4, 8),
    ("PjrtEmbeddingSmokeTest_mlir_*", 4, 8),
    ("PjrtKvCacheWriteSmokeTest_mlir_*", 4, 8),
    ("PjrtBf16SmokeTest_mlir_*", 4, 8),
    ("PjrtRngSmokeTest_mlir_*", 4, 64),
    ("PjrtVmapTest_mlir_*", 8, 64),
    ("PjrtF64OpsTest_mlir_*", 4, 64),
    ("PjrtPoolingSmokeTest_mlir_*", 4, 8),
]
PER_GLOB = 3

VM_LOOP = r"""
for d in "$@"; do
  [ -f "$d/compiled" ] && continue
  read dims offs < "$d/dims"
  ( cd "$d/csl" && CSLC_CMD --arch=wse3 ./layout.csl \
      --fabric-dims=$dims --fabric-offsets=$offs --memcpy --channels=1 \
      -o out > ../cslc.log 2>&1; echo $? > ../compiled )
done
""".replace("CSLC_CMD", CSLC)


def region_of(elf: Path) -> int:
    """The region (rectangle, pe_id) an ELF runs: every PE declares every
    region's buffers, at full size only where the region runs, so the
    region whose named buffers (gb<k>_*, xgsb<k>, xout<k>_*) take the most
    bytes in the symbol table."""
    d = elf.read_bytes()
    shoff = struct.unpack_from("<Q", d, 0x28)[0]
    shentsize, shnum, _ = struct.unpack_from("<HHH", d, 0x3A)
    secs = [struct.unpack_from("<IIQQQQIIQQ", d, shoff + i * shentsize)
            for i in range(shnum)]
    sym = next(x for x in secs if x[1] == 2)  # SHT_SYMTAB
    strtab = secs[sym[6]]
    sizes = {}
    for off in range(sym[4], sym[4] + sym[5], 24):
        nm, _, _, _, _, size = struct.unpack_from("<IBBHQQ", d, off)
        a = strtab[4] + nm
        name = d[a:d.index(b"\0", a)].decode()
        m = re.match(r"(?:gb|xgsb|xout)(\d+)", name)
        if m:
            k = int(m.group(1))
            sizes[k] = sizes.get(k, 0) + size
    return max(sizes, key=sizes.get) if sizes else -1


def prepare(src: Path, ranks: int, rep: int) -> Path | None:
    d = WORK / f"{src.stem}_{ranks}_{rep}"
    d.mkdir(parents=True, exist_ok=True)
    if (d / "compiled").exists():
        return d
    dump = d / "dump.txt"
    dump.unlink(missing_ok=True)
    env = dict(os.environ, CEREBRASSTABLEHLO_PE_MEMORY_CHECK="link",
               CEREBRASSTABLEHLO_GENERIC_DUMP=str(dump),
               CEREBRASSTABLEHLO_LOWERING="generic")
    if ranks:
        env["CEREBRASSTABLEHLO_SPMD_RANKS"] = str(ranks)
    if rep:
        env["CEREBRASSTABLEHLO_SPMD_REP_WORDS"] = str(rep)
    subprocess.run(["rm", "-rf", str(d / "csl")])
    r = subprocess.run([str(TRANSLATE), str(src), "-o", str(d / "csl"),
                        "--fabric-dims", "32,12"],
                       env=env, capture_output=True, text=True)
    if r.returncode != 0 or not dump.exists():
        return None
    m = json.loads((d / "csl" / "manifest.json").read_text())
    (d / "dims").write_text(",".join(map(str, m["fabric_dims"])) + " " +
                            ",".join(map(str, m["fabric_offsets"])) + "\n")
    return d


def last_headers(dump: str):
    """The header of each region kept (the importer's "kept" lines; the
    search dumps every candidate it tried before them)."""
    seen = {}
    for m in HDR.finditer(dump):
        seen[m.group(1)] = m
    return list(seen.values())


def main() -> int:
    dirs = []
    for pat, ranks, rep in CASES:
        for src in sorted((LANE / "cgenf").glob(pat))[:PER_GLOB]:
            d = prepare(src, ranks, rep)
            if d is not None:
                dirs.append(d)
    todo = [str(d) for d in dirs if not (d / "compiled").exists()]
    print(f"{len(dirs)} imports; {len(todo)} to compile")
    for i in range(0, len(todo), 20):
        subprocess.run(["limactl", "shell", VM, "--", "bash", "-lc",
                        VM_LOOP + "\n", "bash"] + todo[i:i + 20],
                       capture_output=True, text=True)
    rows, fails = [], []
    for d in dirs:
        hdrs = last_headers((d / "dump.txt").read_text())
        rc = (d / "compiled").read_text().strip()
        if not any(int(h.group(2)) > 1 for h in hdrs):
            continue
        if rc != "0":
            log = (d / "cslc.log").read_text()
            fails.append((d.name, "ran out of PE memory" in log,
                          [int(h.group(7)) for h in hdrs]))
            continue
        # Each region is one rectangle; match the ELFs to regions by their
        # buffers and take the largest footprint over a region's ranks.
        byreg = {}
        for e in (d / "csl" / "out").rglob("*.elf"):
            if "MEMCPY" in e.name:
                continue
            k = region_of(e)
            byreg[k] = max(byreg.get(k, 0), bss_end(e))
        order = sorted(hdrs, key=lambda h: int(h.group(1).split()[0]))
        for k, h in enumerate(order):
            if int(h.group(2)) <= 1 or k not in byreg:
                continue
            rows.append(dict(name=d.name, region=k, ranks=int(h.group(2)),
                             data=int(h.group(3)), lines=int(h.group(4)),
                             helpers=int(h.group(5)), lo=int(h.group(6)),
                             hi=int(h.group(7)), end=byreg[k]))
    (WORK.parent / "calibration_spmd.json").write_text(json.dumps(rows,
                                                                  indent=0))
    bad = 0
    for r in rows:
        if r["end"] > r["hi"]:
            print(f"  BAD upper bound below the footprint: {r}")
            bad += 1
        elif r["end"] < r["lo"]:
            print(f"  BAD lower bound above the footprint: {r}")
            bad += 1
    for name, oom, his in fails:
        fits = all(h <= LINK_END for h in his)
        print(f"  {'BAD' if fits else 'ok '} {name}: link failed"
              f"{' (ran out of PE memory)' if oom else ''}; upper bounds "
              f"{his}")
        bad += fits
    single = rows
    print(f"{len(rows)} group regions measured, {len(fails)} programs "
          f"failed to link")
    if single:
        rest = [(r["lines"], r["end"] - r["data"] - r["helpers"])
                for r in single]
        for a in (24, 28, 32, 36, 40):
            b = max(v - a * n for n, v in rest)
            print(f"  envelope {a} B/line: base {b}, median slack "
                  f"{sorted(b + a * n - v for n, v in rest)[len(rest) // 2]}")
        print("  smallest overhead (footprint - data): "
              f"{min(r['end'] - r['data'] for r in single)}")
    print("ALL OK" if bad == 0 else f"{bad} BAD")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
