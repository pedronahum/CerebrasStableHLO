#!/usr/bin/env python3
"""Checks the importer's PE memory bounds against cslc (DESIGN.md §3.4,
"Memory"; KNOWN_ISSUES §6), and fits them.

Every corpus program (tools/tlaloc_lane: the generic text in
$TLALOC_LANE_WORK/cgenf) is imported with CEREBRASSTABLEHLO_PE_MEMORY_CHECK
=link and CEREBRASSTABLEHLO_GENERIC_DUMP, compiled with cslc in the cs_sdk
VM, and each generic PE's real footprint (the end of .bss in its ELF) is
compared with the importer's bounds from the dump header
("D data bytes, L code lines, H helper bytes, lo..hi PE bytes"):

  - lo <= footprint <= hi must hold for every PE (an upper bound below the
    footprint would let the importer accept a PE that fails to link; a
    lower bound above it would reject one that fits);
  - a PE links exactly when footprint <= 48128 (KNOWN_ISSUES §6).

It prints the violations, how tight the bounds are, and the constants
(kPeMinOverhead, kPeBaseBytes, kPeBytesPerLine) that the measured PEs
support: the smallest overhead seen minus a margin, and the per-line slope
and base of the upper envelope of (footprint - data - helpers).

    CerebrasStableHLO/.venv/bin/python tools/pe_size/calibrate.py [--limit N]

Compiles go to build/pe_size/corpus/<hash>/ and are reused across runs
(about 6 s each in the VM, ~25 minutes for the whole corpus). Exit status
1 when a bound is violated.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WORK = REPO / "build" / "pe_size" / "corpus"
LANE = Path(os.environ.get("TLALOC_LANE_WORK",
                           Path.home() / ".cache" / "tlaloc-cerebras-lane"))
TRANSLATE = REPO / "build" / "bin" / "cerebrasstablehlo-translate"
VM = os.environ.get("CEREBRASSTABLEHLO_VM", "cs_sdk")
# cslc runs under cslc_driver.py's watchdog: a cslc that hangs (no CPU)
# is killed and rerun (CerebrasHLO/runtime/cerebrashlo/cslc_driver.py).
CSLC = (f"python3 '{REPO.parent / 'CerebrasHLO' / 'runtime' / 'cerebrashlo' / 'cslc_driver.py'}'"
        " watch --timeout 900 -- cslc")
LINK_END = 48128
HDR = re.compile(r"// ===== result (\d+): (\d+) data bytes, (\d+) code lines, "
                 r"(\d+) helper bytes, (\d+)\.\.(\d+) PE bytes")

VM_LOOP = r"""
for d in "$@"; do
  [ -f "$d/compiled" ] && continue
  read dims offs < "$d/dims"
  ( cd "$d/csl" && CSLC_CMD --arch=wse3 ./layout.csl \
      --fabric-dims=$dims --fabric-offsets=$offs --memcpy --channels=1 \
      -o out > ../cslc.log 2>&1; echo $? > ../compiled )
done
""".replace("CSLC_CMD", CSLC)


def bss_end(elf: Path) -> int:
    d = elf.read_bytes()
    shoff = struct.unpack_from("<Q", d, 0x28)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", d, 0x3A)
    stroff = struct.unpack_from("<IIQQQQ", d, shoff + shstrndx * shentsize)[4]
    for i in range(shnum):
        nm, _, _, addr, _, size = struct.unpack_from(
            "<IIQQQQ", d, shoff + i * shentsize)
        if d[stroff + nm:d.index(b"\0", stroff + nm)] == b".bss":
            return addr + size
    raise RuntimeError(f"{elf}: no .bss")


def prepare(src: Path) -> Path | None:
    """Imports one program; returns its work directory (None if rejected)."""
    h = hashlib.md5(src.read_bytes()).hexdigest()[:12]
    d = WORK / h
    d.mkdir(parents=True, exist_ok=True)
    dump = d / "dump.txt"
    dump.unlink(missing_ok=True)
    env = dict(os.environ, CEREBRASSTABLEHLO_PE_MEMORY_CHECK="link",
               CEREBRASSTABLEHLO_GENERIC_DUMP=str(dump))
    out = d / ("csl" if not (d / "compiled").exists() else "csl.check")
    r = subprocess.run([str(TRANSLATE), str(src), "-o", str(out),
                        "--fabric-dims", "32,12"],
                       env=env, capture_output=True, text=True)
    if r.returncode != 0 or not dump.exists():
        return None
    if out.name == "csl.check":
        # Already compiled: the import must still produce the same PE code.
        same = (out / "pe.csl").read_text() == (d / "csl" / "pe.csl").read_text()
        subprocess.run(["rm", "-rf", str(out)])
        if not same:
            for f in ("compiled", "cslc.log"):
                (d / f).unlink(missing_ok=True)
            subprocess.run(["rm", "-rf", str(d / "csl")])
            return prepare(src)
    m = json.loads((d / "csl" / "manifest.json").read_text())
    (d / "dims").write_text(",".join(map(str, m["fabric_dims"])) + " " +
                            ",".join(map(str, m["fabric_offsets"])) + "\n")
    (d / "src").write_text(src.name + "\n")
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0,
                    help="only the first N programs (0: all)")
    a = ap.parse_args()
    progs = sorted((LANE / "cgenf").glob("*.txt"))
    if a.limit:
        progs = progs[:a.limit]
    dirs = {}
    for p in progs:
        d = prepare(p)
        if d is not None:
            dirs[d] = p
    todo = [str(d) for d in dirs if not (d / "compiled").exists()]
    print(f"{len(dirs)} programs import ({len(progs)} tried); "
          f"{len(todo)} to compile")
    for i in range(0, len(todo), 40):
        subprocess.run(["limactl", "shell", VM, "--", "bash", "-lc",
                        VM_LOOP + "\n", "bash"] + todo[i:i + 40],
                       capture_output=True, text=True)
    rows, link_fail = [], []
    for d in dirs:
        rc = (d / "compiled").read_text().strip() if (d / "compiled").exists() else "?"
        hdrs = HDR.findall((d / "dump.txt").read_text())
        log = (d / "cslc.log").read_text() if (d / "cslc.log").exists() else ""
        if rc != "0":
            link_fail.append((d.name, rc, "ran out of PE memory" in log,
                              [int(h[5]) for h in hdrs]))
            continue
        for res, data, lines, helpers, lo, hi in hdrs:
            # cslc names the ELFs by tile-code order: rectangle k (result
            # k) is out_k_0.elf whatever its place in the snake grid.
            end = bss_end(d / "csl" / "out" / "bin" / f"out_{res}_0.elf")
            rows.append(dict(prog=d.name, res=int(res), data=int(data),
                             lines=int(lines), helpers=int(helpers),
                             lo=int(lo), hi=int(hi), end=end))
    (WORK.parent / "calibration.json").write_text(json.dumps(rows, indent=0))
    bad = 0
    under = [r for r in rows if r["end"] > r["hi"]]
    over = [r for r in rows if r["end"] < r["lo"]]
    print(f"{len(rows)} PEs measured from {len(dirs) - len(link_fail)} "
          f"linked programs")
    for r in under:
        print(f"  BAD upper bound below the footprint: {r}")
    for r in over:
        print(f"  BAD lower bound above the footprint: {r}")
    bad += len(under) + len(over)
    for name, rc, oom, his in link_fail:
        fits = all(h <= LINK_END for h in his)
        print(f"  {'BAD' if fits else 'ok '} {name}: cslc exit {rc}"
              f"{' (ran out of PE memory)' if oom else ''}; upper bounds {his}")
        bad += fits
    if rows:
        slack = sorted(r["hi"] - r["end"] for r in rows)
        lslack = sorted(r["end"] - r["lo"] for r in rows)
        print(f"upper bound - footprint: min {slack[0]}, median "
              f"{slack[len(slack) // 2]}, max {slack[-1]}")
        print(f"footprint - lower bound: min {lslack[0]}, median "
              f"{lslack[len(lslack) // 2]}, max {lslack[-1]}")
        rest = [(r["lines"], r["end"] - r["data"] - r["helpers"]) for r in rows]
        mino = min(r["end"] - r["data"] for r in rows)
        print(f"smallest overhead (footprint - data): {mino}")
        for a_ in (8, 12, 16, 20, 24):
            b_ = max(v - a_ * l for l, v in rest)
            print(f"  envelope {a_} B/line: base {b_}, median slack "
                  f"{sorted(b_ + a_ * l - v for l, v in rest)[len(rest) // 2]}")
        near = [r for r in rows if r["end"] > LINK_END - 8192]
        print(f"PEs within 8 KB of the limit: {len(near)}")
        for r in near:
            print(f"  {r['prog']} result {r['res']}: footprint {r['end']}, "
                  f"bounds {r['lo']}..{r['hi']}")
    print("ALL OK" if bad == 0 else f"{bad} BAD")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
