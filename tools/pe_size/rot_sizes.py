#!/usr/bin/env python3
"""Measures the compiled size of the sh_rot helper (the rotation code a
group region declares when it rotates; KNOWN_ISSUES §1, DESIGN.md §3.5).

The importer's size model counts the helper through PeGen::extraCodeBytes()
(one-PE regions) and through the fitted kPeGroupBaseBytes (group regions);
both need the helper's real cost. cslc keeps sh_rot as an out-of-line
function (sh_dig, sh_inc, sh_skip, sh_seg and the pipelined sh_ag_* inline
into it), so its size is read straight from the ELF symbol tables of the
regions calibrate_spmd.py compiled — no new compiles.

    CerebrasStableHLO/.venv/bin/python tools/pe_size/rot_sizes.py

Prints the sh_rot sizes per compiled program and the overall min/max.
Run calibrate_spmd.py first (its cache under build/pe_size/spmd/ is what
this reads).
"""
from __future__ import annotations

import re
import struct
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WORK = REPO / "build" / "pe_size" / "spmd"


def func_sizes(elf: Path) -> dict[str, int]:
    """{function symbol name: size} from the ELF's .symtab."""
    d = elf.read_bytes()
    shoff = struct.unpack_from("<Q", d, 0x28)[0]
    shentsize, shnum, _ = struct.unpack_from("<HHH", d, 0x3A)
    secs = [struct.unpack_from("<IIQQQQIIQQ", d, shoff + i * shentsize)
            for i in range(shnum)]
    sym = next((x for x in secs if x[1] == 2), None)  # SHT_SYMTAB
    if sym is None:
        return {}
    strtab = secs[sym[6]]
    out = {}
    for off in range(sym[4], sym[4] + sym[5], 24):
        nm, info, _, _, _, size = struct.unpack_from("<IBBHQQ", d, off)
        if nm == 0 or info & 0xF != 2:  # STT_FUNC
            continue
        a = strtab[4] + nm
        out[d[a:d.index(b"\0", a)].decode()] = size
    return out


def main() -> int:
    if not WORK.exists():
        sys.exit(f"{WORK} missing: run tools/pe_size/calibrate_spmd.py first")
    per_prog: dict[str, set[int]] = {}
    for d in sorted(WORK.iterdir()):
        out = d / "csl" / "out"
        if not out.exists():
            continue
        for e in out.rglob("*.elf"):
            if "MEMCPY" in e.name:
                continue
            for name, size in func_sizes(e).items():
                m = re.match(r"sh_rot(@@PE@@)?\d*$", name)
                if m:
                    per_prog.setdefault(d.name, set()).add(size)
    if not per_prog:
        sys.exit("no sh_rot symbols found (no rot-using region compiled?)")
    all_sizes: set[int] = set()
    for prog in sorted(per_prog):
        sizes = sorted(per_prog[prog])
        all_sizes.update(sizes)
        print(f"  {prog[:64]:64s} sh_rot {sizes}")
    lo, hi = min(all_sizes), max(all_sizes)
    print(f"{len(per_prog)} rot-using programs; sh_rot {lo}..{hi} bytes "
          f"(extraCodeBytes() must cover {hi})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
