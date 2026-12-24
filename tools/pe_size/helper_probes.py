#!/usr/bin/env python3
"""Measures the PE memory each generic-lowering prelude helper costs
(DESIGN.md §3.4, "Memory"; KNOWN_ISSUES §6) and writes the table the
importer's size model reads (lib/Dialect/StablehloImport/Transforms/
PeHelperSizes.inc).

One CSL program per call count (1 and 3 call sites): PE k of a row of PEs
calls helper k on runtime inputs (`inp`, so cslc folds nothing), PE 0 calls
nothing. A helper's cost is its PE's footprint (end of .bss, i.e. code,
constants and runtime state) minus PE 0's; the cost of each further call
site is (cost3 - cost1) / 2 (zero when LLVM keeps one out-of-line copy,
the helper's size when it inlines every call). `math.*` functions and the
operators that pull compiler-rt routines (float divide, i32 / i64 divide,
remainder, multiply, shifts, i64 <-> f32 converts) are probed the same way.

    CerebrasStableHLO/.venv/bin/python tools/pe_size/helper_probes.py

Needs the cs_sdk Lima VM (CEREBRASSTABLEHLO_VM, default cs_sdk); scratch
under build/pe_size/ (the VM sees the repository). About two minutes.
"""
from __future__ import annotations

import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "lib/Dialect/StablehloImport/Transforms/GenericLowering.cpp"
OUT = REPO / "lib/Dialect/StablehloImport/Transforms/PeHelperSizes.inc"
WORK = REPO / "build" / "pe_size"
VM = os.environ.get("CEREBRASSTABLEHLO_VM", "cs_sdk")
# cslc runs under cslc_driver.py's watchdog: a cslc that hangs (no CPU)
# is killed and rerun (CerebrasHLO/runtime/cerebrashlo/cslc_driver.py).
CSLC = (f"python3 '{REPO.parent / 'CerebrasHLO' / 'runtime' / 'cerebrashlo' / 'cslc_driver.py'}'"
        " watch -- cslc")

ARG = {"f32": "wf({k})", "i32": "wi({k})", "u32": "wu({k})",
       "i64": "wl({k})", "u64": "@bitcast(u64, wl({k}))",
       "bool": "(inp[{k}] != 0)", "i16": "@as(i16, wi({k}))"}
PUT = {"f32": "pf({k}, {v});", "i32": "pi({k}, {v});",
       "u32": "pi({k}, @bitcast(i32, {v}));", "i64": "pl({k}, {v});",
       "u64": "pl({k}, @bitcast(i64, {v}));",
       "bool": "pi({k}, if ({v}) 1 else 0);", "i16": "pi({k}, @as(i32, {v}));"}
# Operators whose code comes from compiler-rt routines, and the math
# library functions stage code calls directly: (name, arg types, result
# type, expression over a0, a1).
OPS = [
    ("op:f32/", ["f32", "f32"], "f32", "a0 / a1"),
    ("op:i32/", ["i32", "i32"], "i32", "a0 / a1"),
    ("op:i32%", ["i32", "i32"], "i32", "a0 % a1"),
    ("op:i32*", ["i32", "i32"], "i32", "a0 * a1"),
    ("op:i32<<", ["i32", "i32"], "i32", "a0 << @as(u16, @bitcast(u32, a1) & 31)"),
    ("op:i64*", ["i64", "i64"], "i64", "a0 * a1"),
    ("op:i64/", ["i64", "i64"], "i64", "a0 / a1"),
    ("op:i64%", ["i64", "i64"], "i64", "a0 % a1"),
    ("op:i64->f32", ["i64"], "f32", "@as(f32, a0)"),
    ("op:f32->i64", ["f32"], "i64", "@as(i64, a0)"),
    ("math.exp_f32", ["f32"], "f32", "math.exp_f32(a0)"),
    ("math.sqrt_f32", ["f32"], "f32", "math.sqrt_f32(a0)"),
    ("math.floor_f32", ["f32"], "f32", "math.floor_f32(a0)"),
    ("math.ceil_f32", ["f32"], "f32", "math.ceil_f32(a0)"),
]

HEAD = """param memcpy_params;
param which: i16;
const sys_mod = @import_module("<memcpy/memcpy>", memcpy_params);
const math = @import_module("<math>");
var inp = @zeros([64]u32);
var res = @zeros([64]u32);
var inp_ptr: [*]u32 = &inp;
var res_ptr: [*]u32 = &res;
fn wi(k: i16) i32 { return @bitcast(i32, inp[k]); }
fn wu(k: i16) u32 { return inp[k]; }
fn wf(k: i16) f32 { return @bitcast(f32, inp[k]); }
fn wl(k: i16) i64 { return @bitcast(i64, @as(u64, inp[k]) | (@as(u64, inp[k + 1]) << 32)); }
fn pi(k: i16, v: i32) void { res[k] = @bitcast(u32, v); }
fn pf(k: i16, v: f32) void { res[k] = @bitcast(u32, v); }
fn pl(k: i16, v: i64) void {
  const u = @bitcast(u64, v);
  res[k] = @as(u32, u & 0xffffffff);
  res[k + 1] = @as(u32, u >> 32);
}
"""

TAIL = """comptime {
  @export_symbol(inp_ptr, "inp");
  @export_symbol(res_ptr, "res");
  @export_symbol(compute);
}
"""


def prelude() -> str:
    m = re.search(r'kPrelude = R"CSL\((.*?)\)CSL"', SRC.read_text(), re.S)
    return m.group(1)


def probes(pre: str):
    out = []
    for name, args, ret in re.findall(r'^fn (sh_\w+)\(([^)]*)\)\s*(\w*)\s*\{',
                                      pre, re.M):
        tys = [a.split(":")[1].strip() for a in args.split(",") if a.strip()]
        if ret in ("", "void") or any(t not in ARG for t in tys + [ret]):
            continue
        call = name + "(" + ", ".join(f"a{i}" for i in range(len(tys))) + ")"
        out.append((name, tys, ret, call))
    return out + OPS


def stage(ps, calls: int) -> str:
    body = ["fn compute() void {"]
    for k, (name, tys, ret, expr) in enumerate(ps, start=1):
        body.append(f"  if (which == {k}) {{")
        for c in range(calls):
            base = c * 12
            for i, t in enumerate(tys):
                body.append(f"    const a{i}_{c} = " +
                            ARG[t].format(k=base + 2 * i) + ";")
            e = re.sub(r"\ba(\d)\b", lambda m: f"a{m.group(1)}_{c}", expr)
            body.append("    " + PUT[ret].format(k=base + 8, v=e))
        body.append("  }")
    body.append("  sys_mod.unblock_cmd_stream();\n}")
    return "\n".join(body) + "\n"


def layout(n: int) -> str:
    return f"""const memcpy = @import_module("<memcpy/get_params>", .{{ .width = {n}, .height = 1 }});
layout {{
  @set_rectangle({n}, 1);
  var x: i16 = 0;
  while (x < {n}) : (x += 1) {{
    @set_tile_code(x, 0, "pe.csl", .{{ .memcpy_params = memcpy.get_params(x), .which = x }});
  }}
  @export_name("inp", [*]u32, true);
  @export_name("res", [*]u32, true);
  @export_name("compute", fn()void);
}}
"""


def footprint(elf: Path) -> int:
    """End of .bss: the PE's code, constants and runtime state."""
    d = elf.read_bytes()
    shoff = struct.unpack_from("<Q", d, 0x28)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", d, 0x3A)
    so = shoff + shstrndx * shentsize
    stroff = struct.unpack_from("<IIQQQQ", d, so)[4]
    for i in range(shnum):
        nm, _, _, addr, _, size = struct.unpack_from("<IIQQQQ", d, shoff + i * shentsize)
        name = d[stroff + nm:d.index(b"\0", stroff + nm)].decode()
        if name == ".bss":
            return addr + size
    raise RuntimeError(f"{elf}: no .bss")


def build(ps, calls: int, pre: str):
    d = WORK / f"calls{calls}"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    n = len(ps) + 1
    (d / "layout.csl").write_text(layout(n))
    (d / "pe.csl").write_text(HEAD + pre + stage(ps, calls) + TAIL)
    r = subprocess.run(
        ["limactl", "shell", VM, "--", "bash", "-lc",
         f"cd {shlex.quote(str(d))} && {CSLC} --arch=wse3 ./layout.csl "
         f"--fabric-dims={n + 7},3 "
         "--fabric-offsets=4,1 -o out --memcpy --channels=1"],
        capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"cslc failed ({calls} calls):\n{r.stdout[-3000:]}{r.stderr[-3000:]}")
    return [footprint(d / "out" / "bin" / f"out_{x}_0.elf") for x in range(n)]


def main() -> int:
    pre = prelude()
    ps = probes(pre)
    f1 = build(ps, 1, pre)
    f3 = build(ps, 3, pre)
    rows = []
    for k, (name, _, _, _) in enumerate(ps, start=1):
        c1 = max(0, f1[k] - f1[0])
        extra = max(0, (f3[k] - f3[0] - c1 + 1) // 2)
        rows.append((name, c1, extra))
    lines = [
        "// Generated by tools/pe_size/helper_probes.py: PE bytes (code,",
        "// constants) of each prelude helper, math function and compiler-rt",
        "// backed operator at its first call site, and per further call site.",
        "// Measured with cslc (SDK 2.10.0, wse3) against a PE that calls",
        f"// nothing (footprint {f1[0]} bytes). Do not edit by hand.",
    ]
    for name, c1, extra in rows:
        lines.append(f'{{"{name}", {c1}, {extra}}},')
    OUT.write_text("\n".join(lines) + "\n")
    for name, c1, extra in sorted(rows, key=lambda r: -r[1])[:15]:
        print(f"  {name:24s} {c1:6d} +{extra}")
    print(f"wrote {OUT.relative_to(REPO)} ({len(rows)} entries; base {f1[0]} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
