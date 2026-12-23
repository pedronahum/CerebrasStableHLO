#!/usr/bin/env python3
"""PE arithmetic quirks and the cslc behaviours the generic lowering works
around (KNOWN_ISSUES §7, DESIGN.md §3.4), on the WSE simulator.

Each probe in test/pe_probes/ is a one-PE CSL program: the host writes 64
words to `inp`, calls `compute`, reads 64 words from `res`. Inputs come from
the host so cslc cannot fold anything. Checked:

1. PE quirks the prelude's helpers exist for (probe_arith.csl). Each is a
   canary: if the PE stops showing it, the test fails and says which
   workaround may have become unnecessary.
   - float `!=` is false for a NaN operand (sh_nef, sh_isnan);
   - signed i32 `>>` by a runtime amount rounds toward zero (-7 >> 2 is
     -1; sh_shrai);
   - math.sin_f32 / cos_f32 return garbage from |x| ~ 1e5 on (sh_sinf /
     sh_cosf reduce the argument themselves from 1024 on);
   - f32 -> i32 maps NaN to INT_MAX (sh_f2i); f32 -> u32, and f32 -> i64
     from 2^31 to 2^32, saturate at 2^31 - 1 (sh_f2u32, sh_f2l and
     sh_f2ul build those magnitudes from the float's bits).
   Signed `/` and `%` on runtime operands truncate correctly today; that is
   reported, not required (sh_divi / sh_remi also handle x / 0 and
   INT_MIN / -1).
2. The prelude's helpers themselves (probe_helpers_main.csl appended to the
   prelude text from GenericLowering.cpp), against values computed here.
3. sh_z in store indices (probe_memmove_*.csl): a window copied out of an
   array at a runtime offset and copied back at another links against
   `memmove` without it (the PE runtime has none: undefined symbol) and
   runs correctly with it.
4. sh_z in trip counts (probe_unroll_*.csl): 24 small constant-count loop
   nests take at least 25% more PE code without it (LLVM unrolls them).

    CerebrasStableHLO/.venv/bin/python test/pe_quirks_simulator_test.py

Needs the cs_sdk Lima VM (CEREBRASSTABLEHLO_VM, default cs_sdk). Scratch
directories go under build/pe_probes/ (the VM sees the repository).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
PROBES = REPO / "test" / "pe_probes"
WORK = REPO / "build" / "pe_probes"
VM = os.environ.get("CEREBRASSTABLEHLO_VM", "cs_sdk")
# cslc runs under cslc_driver.py's watchdog: a cslc that hangs (no CPU)
# is killed and rerun (CerebrasHLO/runtime/cerebrashlo/cslc_driver.py).
CSLC = (f"python3 '{REPO.parent / 'CerebrasHLO' / 'runtime' / 'cerebrashlo' / 'cslc_driver.py'}'"
        " watch -- cslc")


def f2u(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def u2f(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def s32(u: int) -> int:
    u &= 0xFFFFFFFF
    return u - (1 << 32) if u >> 31 else u


def prelude() -> str:
    src = (REPO / "lib/Dialect/StablehloImport/Transforms/"
           "GenericLowering.cpp").read_text()
    m = re.search(r'kPrelude = R"CSL\((.*?)\)CSL"', src, re.S)
    if not m:
        raise SystemExit("kPrelude not found in GenericLowering.cpp")
    return m.group(1)


def build(name: str, source: str):
    """Compiles a probe; returns (ok, compiler output, code bytes)."""
    d = WORK / name
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    shutil.copy(PROBES / "layout.csl", d / "layout.csl")
    shutil.copy(PROBES / "run.py", d / "run.py")
    (d / "probe.csl").write_text(source)
    r = subprocess.run(
        ["limactl", "shell", VM, "--", "bash", "-lc",
         f"cd '{d}' && {CSLC} --arch=wse3 ./layout.csl --fabric-dims=8,3 "
         "--fabric-offsets=4,1 -o out --memcpy --channels=1"],
        capture_output=True, text=True)
    elf = d / "out" / "bin" / "out_0_0.elf"
    ok = r.returncode == 0 and elf.exists()
    return ok, r.stdout + r.stderr, code_bytes(elf) if ok else 0


def run(name: str, words) -> list[int]:
    d = WORK / name
    r = subprocess.run(
        ["limactl", "shell", VM, "--", "bash", "-lc",
         f"cd '{d}' && cs_python run.py --name out --inp '{json.dumps(words)}'"],
        capture_output=True, text=True)
    m = re.search(r"PROBE_RESULT (\[.*\])", r.stdout)
    if not m:
        raise RuntimeError(f"probe {name} did not run:\n{r.stdout}{r.stderr}")
    return json.loads(m.group(1))


def code_bytes(elf: Path) -> int:
    """Bytes of the ELF's executable sections."""
    d = elf.read_bytes()
    is64 = d[4] == 2
    if is64:
        shoff = struct.unpack_from("<Q", d, 0x28)[0]
        shentsize, shnum = struct.unpack_from("<HH", d, 0x3A)
    else:
        shoff = struct.unpack_from("<I", d, 0x20)[0]
        shentsize, shnum = struct.unpack_from("<HH", d, 0x2E)
    total = 0
    for i in range(shnum):
        o = shoff + i * shentsize
        if is64:
            _, _, flags, _, _, size = struct.unpack_from("<IIQQQQ", d, o)
        else:
            _, _, flags, _, _, size = struct.unpack_from("<IIIIII", d, o)
        if flags & 4:  # SHF_EXECINSTR
            total += size
    return total


def main() -> int:
    if shutil.which("limactl") is None:
        print("  FAIL: no limactl — this suite compiles and runs CSL in the cs_sdk VM, "
              "so nothing was checked (exit 2 = infrastructure missing, not a pass)",
              file=sys.stderr)
        return 2
    failures = 0

    def check(name, ok, detail=""):
        nonlocal failures
        print(f"  {'OK ' if ok else 'BAD'} {name}")
        if not ok:
            if detail:
                print(f"      {detail}")
            failures += 1

    # 1. PE quirks --------------------------------------------------------
    print("--- PE quirks (canaries) ---")
    ok, log, _ = build("arith", (PROBES / "probe_arith.csl").read_text())
    check("probe_arith compiles", ok, log[-400:])
    if ok:
        r = run("arith", [7, 2**32 - 2, 2**32 - 7, 2, 0x7FC00000, f2u(1.0),
                          f2u(1 + 2**-20), f2u(3e9), f2u(1e5), f2u(-64.5)])
        check("NaN != NaN is false on the PE (keep sh_nef / sh_isnan)",
              r[5] == 0, f"got {r[5]}")
        check("-7 >> 2 (runtime amount) is -1 on the PE (keep sh_shrai)",
              s32(r[1]) == -1, f"got {s32(r[1])}")
        check("f32 -> i32 of NaN is INT_MAX on the PE (keep sh_f2i)",
              s32(r[12]) == 2**31 - 1, f"got {s32(r[12])}")
        check("f32 -> u32 of 3e9 is 2^31 - 1 on the PE (keep sh_f2u32)",
              r[19] == 2**31 - 1, f"got {r[19]}")
        check("f32 -> i64 of 3e9 is 2^31 - 1 on the PE (keep sh_f2l / "
              "sh_fbig)", r[20] == 2**31 - 1, f"got {r[20]}")
        check("sin(1e5) is garbage on the PE (keep sh_sinf / sh_cosf)",
              not abs(u2f(r[21])) <= 1.0, f"got {u2f(r[21])}")
        ref = float(np.exp(np.float64(-64.5)))
        print(f"  info: math.exp_f32(-64.5) is "
              f"{abs(u2f(r[22]) - ref) / float(np.spacing(np.float32(ref))):.0f}"
              " ulp off (sh_expf, used by sinh / cosh, is about 1)")
        print(f"  info: 7 % -2 = {s32(r[0])}, -7 / 2 = {s32(r[2])}, "
              f"7 / -2 = {s32(r[3])}, -7 % 2 = {s32(r[4])} "
              "(truncating would be 1, -3, -3, -1)")

    # 2. the prelude's helpers ---------------------------------------------
    print("\n--- prelude helpers ---")
    src = prelude() + "\n" + (PROBES / "probe_helpers_main.csl").read_text()
    ok, log, _ = build("helpers", src)
    check("prelude + probe_helpers_main compile", ok, log[-600:])
    if ok:
        u64 = 2**63 + 2**39 + 1
        inp = [2**32 - 7, 2, 7, 2**32 - 2, 0x7FC00000, f2u(1.0), f2u(3e9),
               f2u(2.0**32), 2**32 - 7, 2**32 - 1, 2**32 - 2, 2**32 - 1,
               f2u(1e19), f2u(1.0000001), f2u(0.7), f2u(70000.5),
               f2u(1.375), f2u(5.0), u64 & 0xFFFFFFFF, u64 >> 32,
               0xFFFFFFF9, 40, f2u(-3e9), 3000000001, 0, f2u(1e30),
               f2u(123456.7), f2u(-1e5), f2u(-64.5)]
        r = run("helpers", inp)
        lo = lambda k: r[k] | (r[k + 1] << 32)  # noqa: E731
        s64 = lambda v: v - (1 << 64) if v >> 63 else v  # noqa: E731
        want = {
            "sh_shrai(-7, 2) = -2": (s32(r[0]), -2),
            "sh_divi(7, -2) = -3": (s32(r[1]), -3),
            "sh_remi(7, -2) = 1": (s32(r[2]), 1),
            "sh_divi(-7, 2) = -3": (s32(r[3]), -3),
            "sh_remi(-7, 2) = -1": (s32(r[4]), -1),
            "sh_nef(NaN, NaN) = true": (r[5], 1),
            "sh_f2i(NaN) = 0": (s32(r[6]), 0),
            "sh_f2i(3e9) = INT_MAX": (s32(r[7]), 2**31 - 1),
            "sh_f2u32(3e9) = 3000000000": (r[8], 3000000000),
            "sh_f2u32(2^32) = 2^32 - 1": (r[9], 2**32 - 1),
            "sh_f2l(1e19) = INT64_MAX": (s64(lo(10)), 2**63 - 1),
            "sh_f2ul(1e19)": (lo(12), int(np.float32(1e19))),
            "sh_divl(-7, -2) = 3": (s64(lo(14)), 3),
            "sh_reml(-7, -2) = -1": (s64(lo(16)), -1),
            "sh_shral(-7, 2) = -2": (s64(lo(18)), -2),
            "sh_rf16(70000.5) = inf": (r[22], 0x7F800000),
            "sh_rf8e5m2(1.375) = 1.5 (tie to even)": (u2f(r[23]), 1.5),
            "sh_rf4e2m1(5.0) = 4 (tie to even)": (u2f(r[24]), 4.0),
            "sh_u64tof(2^63 + 2^39 + 1) rounds up": (
                r[25], f2u(float(np.float32(np.uint64(u64))))),
            "sh_u32tof(0xfffffff9) = 2^32": (r[26], f2u(2.0**32)),
            "sh_divu(0xfffffff9, 2)": (r[27], 0xFFFFFFF9 // 2),
            "sh_clampu(0xfffffff9, 40) = 40": (r[28], 40),
            "sh_clampl(-7, 40) = 0": (r[29], 0),
            "sh_clampul(2^63 + ..., 40) = 40": (r[30], 40),
            "sh_shrli(-7, 2)": (r[33], (2**32 - 7) >> 2),
            "sh_f2l(3e9) = 3000000000": (s64(lo(34)), 3000000000),
            "sh_f2l(-3e9) = -3000000000": (s64(lo(36)), -3000000000),
            "sh_f2ul(3e9) = 3000000000": (lo(38), 3000000000),
            "i64 -> f32 of 3000000001": (r[40], f2u(3000000001.0)),
            "i64 -> f32 of -3000000001": (r[41], f2u(-3000000001.0)),
        }
        for name, (g, w) in want.items():
            check(name, g == w, f"got {g}, want {w}")
        for k, fn, x in ((42, np.sin, 1e30), (43, np.cos, 123456.7),
                         (44, np.sin, -1e5), (45, np.exp, -64.5)):
            ref = fn(np.float64(np.float32(x)))
            ulp = abs(u2f(r[k]) - ref) / float(np.spacing(np.float32(abs(ref))))
            check(f"sh_{fn.__name__}f({x}) within 2 ulp ({ulp:.1f})", ulp <= 2)
        # log near 1: the helper is relatively accurate, the PE's log only
        # absolutely (reported).
        for k, x in ((20, 1.0000001), (21, 0.7)):
            ref = np.log(np.float64(np.float32(x)))
            err = abs(u2f(r[k]) - ref) / abs(ref)
            check(f"sh_logf({x}) relative error {err:.1e} < 4e-7", err < 4e-7)
        for k, x in ((31, 1.0000001), (32, 0.7)):
            ref = np.log(np.float64(np.float32(x)))
            print(f"  info: math.log_f32({x}) relative error "
                  f"{abs(u2f(r[k]) - ref) / abs(ref):.1e}")

    # The PE's log near 1 (sh_logf goes through a series there): reported.
    ok, log, _ = build("log", (PROBES / "probe_log.csl").read_text())
    check("probe_log compiles", ok, log[-400:])
    if ok:
        x = np.concatenate([1 + np.float32(2.0) ** -np.arange(1, 24),
                            1 - np.float32(2.0) ** -np.arange(2, 25),
                            np.linspace(0.6, 1.9, 18)]).astype(np.float32)
        r = np.array(run("log", [int(v) for v in x.view(np.uint32)]),
                     np.uint32).view(np.float32)
        ref = np.log(x.astype(np.float64))
        rel = float(np.max(np.abs(r - ref) / np.abs(ref)))
        print(f"  info: math.log_f32 at 1 +- 2^-k (k = 1..24) and 18 points "
              f"in [0.6, 1.9]: worst relative error {rel:.1e}")

    # 3. memmove ------------------------------------------------------------
    print("\n--- sh_z in store indices (no memmove) ---")
    ok, log, _ = build("memmove_plain",
                       (PROBES / "probe_memmove_plain.csl").read_text())
    check("without sh_z the copies link against memmove (undefined)",
          not ok and "undefined symbol: memmove" in log,
          "compiled" if ok else log[-400:])
    ok, log, _ = build("memmove_shz",
                       (PROBES / "probe_memmove_shz.csl").read_text())
    check("with sh_z it compiles", ok, log[-400:])
    if ok:
        words = list(range(62)) + [2, 5]
        r = run("memmove_shz", words)
        a = list(words)
        a[5:21] = words[2:18]
        check("with sh_z the window lands where it should", r == a,
              f"got {r[:24]}")

    # 4. unrolling ----------------------------------------------------------
    print("\n--- sh_z in trip counts (no unrolling) ---")
    ok1, log1, plain = build("unroll_plain",
                             (PROBES / "probe_unroll_plain.csl").read_text())
    ok2, log2, shz = build("unroll_shz",
                           (PROBES / "probe_unroll_shz.csl").read_text())
    check("both unroll probes compile", ok1 and ok2, (log1 + log2)[-400:])
    if ok1 and ok2:
        print(f"  info: PE code {plain} bytes without sh_z, {shz} with")
        check("without sh_z the loop nests take >= 25% more code",
              plain >= 1.25 * shz, f"{plain} vs {shz}")
        r1 = run("unroll_plain", list(range(1, 57)))
        r2 = run("unroll_shz", list(range(1, 57)))
        check("both compute the same", r1 == r2)

    print(f"\n{'ALL OK' if failures == 0 else f'{failures} FAILED'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
