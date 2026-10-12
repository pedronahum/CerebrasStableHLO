# Known issues: tlaloc on the wafer

The open problems in running [tlaloc](https://github.com/pedronahum/tlaloc)'s
device suite (`runtime-pjrt`, `TLALOC_TEST_PJRT_TARGET=cerebras`) through this
plugin, on the host interpreter and on the WSE simulator
(`CEREBRASSTABLEHLO_BACKEND=simulator`). Each entry says what fails, where the
evidence is, why it happens and what a fix looks like. COVERAGE.md says what
is supported; DESIGN.md §3.4 says how the generic lowering works.

Snapshot: 2026-10-12, after the indexing and control-flow work. f64,
cholesky, triangular_solve and sort were being added at the time of
writing (§2–§3 below); re-measure before relying on the numbers.

## How to measure

The scripts in `tools/tlaloc_lane/` expect sibling checkouts
(`../tlaloc`, and `../MetalHLO` for the corpus dump) and keep their output
under `$TLALOC_LANE_WORK` (default `~/.cache/tlaloc-cerebras-lane`).

| Script | What it does |
|---|---|
| `dump_corpus.sh` | Runs tlaloc's suite on Metal with `METALHLO_DUMP_MLIR` and keeps every program it sends, per test class (281 programs from 67 classes). A copy is already in the work directory. |
| `coverage.sh <out.txt>` | Pretty → generic text, then `cerebrasstablehlo-translate` on every program: OK / total and a first-error histogram. |
| `sim_classes.sh <dir> <Class>...` | tlaloc test classes on the simulator, one Gradle call each, then `results.py`. |
| `results.py <dir>` | Per-class pass/fail/skip of JUnit XMLs, and each failure's first typed error. |
| `regress.sh <dir>` | This repo's Python suites, host then simulator. |

Also: `test/stablehlo_text_compare.py <file> [seed]` runs any pretty-printed
StableHLO on XLA:CPU and on the plugin; `CEREBRASSTABLEHLO_GENERIC_DUMP=<file>`
dumps each PE's CSL and size estimate; `CEREBRASSTABLEHLO_LOWERING=generic`
forces the generic lowering.

Measured so far (simulator, one Gradle call per class):

| After | Importer (281 programs) | tlaloc tests on the simulator |
|---|---|---|
| start | 7 | — (host interpreter: 105 pass, 42 fail) |
| foundations | 73 | 43 pass, 12 fail, 6 skip |
| indexing (gather/scatter/dynamic slices/while) | 97 | + Embedding 2/2, KvCacheWrite 1/1, PagedAttention 3/3, BlockwisePagedAttention 2/4, GatedDeltaOps 1/4 |
| control flow (if/case, views) | 97 | unchanged; Linalg 0/11 |

Every failure is a typed importer error that names the op or limit; none
measured so far is a wrong result.

## 1. Scale: one result's computation runs on one PE

**The biggest structural limit.** The generic lowering
(`lib/Dialect/StablehloImport/Transforms/GenericLowering.cpp`) gives each
result of a program its own PE in the composer's snake grid, with no routes
between PEs, and that PE computes the result's whole cone with scalar loops.

- **Limits:** loop counters and flat indices are `i16`, so a tensor over
  2^15 − 1 elements is rejected (even a splat). A PE has about 48 KB for code
  and data (40 KB data budget). The importer loud-fails at both.
- **Fails today** (about 18 corpus programs):
  - BlockwisePagedAttention: 400×16×2×8 and 300×16×2×8 KV caches.
  - MoeExperts: 16×64×64 expert weights.
  - GatedDeltaOps: states of 3×400×48, 4×64×160, and a 5×6×32×16 conv state (60 KB).
  - CausalLm and Qwen-shaped programs.
- **Also costs performance:** work shared by several results is recomputed on
  each result's PE.
- **Fix:** split a cone, and the data a loop reads, across a rectangle of
  PEs. CerebrasHLO's composer already routes between `@fused` rectangles
  (commit 3562602 on `full-model-milestone`); the lowering doesn't use it yet.
  The hard part is gathers and dynamic slices whose indices are known only at
  run time (paged attention, KV-cache writes). They need either replicated
  tables or a fabric request/response. Widening the counters to `i32` lifts
  the 32767-element cap but not the memory one.

## 2. f64 (about 90 programs)

Programs with f64 arguments or types are rejected. This affects:
F64Ops, F64Grad, Linalg, most of Vmap, and Rng (Box-Muller normal draws use
f64 internally: PjrtRngSmokeTest's 2 failures).

- **Plan, in progress:** compute f64 as f32 on the wafer and convert buffers
  at the plugin boundary (commit 2a35518), with
  `TestBackend.f64IsDouble = false` for Cerebras in tlaloc (7189e746), the
  same policy as MetalHLO. Tests that need true doubles then skip by name.
- **Check when re-measuring:** that every f64 → f32 boundary rounds the way
  tlaloc's Metal lane expects, and that f64 constants outside the f32 range
  fail loudly instead of becoming ±inf (commit db7849a adds a lit test).
- **Evidence the rest works:** with the f64 loop programs from Linalg,
  F64Ops and Vmap retyped as f32 (59 programs), 20 import, and all 20 match
  XLA:CPU on the simulator. The other 39 stopped at triangular_solve (24) or
  sort (15).

## 3. Missing ops

| Op | First errors in the corpus | Blocks | Status |
|---|---|---|---|
| `triangular_solve` | 27 | Linalg, GatedDeltaOps, Vmap, Qwen35Moe | being added (ba83da2) |
| `cholesky` | 7 | Linalg, Vmap | being added (ba83da2) |
| `sort` | 6, plus 15 f64 programs once retyped | Vmap qr/eigh, Linalg eigh, MoE routing | being added (ba83da2) |
| `convolution` | 6 | ConvSmoke, ConvTranspose (1 of 2 fails), GatedDelta conv | planned next |
| `reduce_window` | 4 | Pooling | planned next |
| `chlo.polygamma` / `lgamma` / `digamma` | 4–8 | special-function tests | not planned |

Add any new op as one more case in `PeGen::lowerOp`. Read operands through
`atv()` (or `at()` only on contiguous values: a strided view reaching `at()`
sets `viewMisuse`, which becomes a typed error). Never make a view writable or
hand it over.

## 4. Narrow and integer element types

bf16, f8 (E4M3FN / E5M2), i8 and ui8 are rejected. This blocks Bf16,
NarrowFloat, MixedPrecision, Fp8KvCache, Quant and Qwen35Moe (f8/i8).
**Fix:** the same storage/compute split as MetalHLO: compute in f32 holding
exactly representable values, round in the graph at each convert, and
encode/decode buffers at the plugin boundary (MetalHLO's
`NarrowFloat.swift` has the codecs). Planned for the next stage.

## 5. Simulator time

Each execute costs about 1 s or more on the simulator, plus a `cslc`
compile in the `cs_sdk` VM per new program. Rolled loops simulate more slowly
than the old unrolled code.

- **PjrtBoundedTrainingTest:** 31 programs, 40 SGD steps; about 900–1070 s
  in one Gradle call.
- **Dispatch-rate tests:** tlaloc skips its two dispatch-rate tests on the
  simulator (`TestBackend.isWaferSimulator` / `noFastDispatch`, commit
  d4650844). Before the skip, one measured 1030 ms per call and the other
  timed out at 120 s.
- **Ideas:**
  - Cache compiled ELFs by program hash across Gradle runs (check whether
    the plugin already does).
  - Batch a test class's dispatches.
  - Keep the long training class out of the default simulator run and run it
    nightly.

## 6. Code-size estimate is fitted, not measured

The generic lowering estimates PE code at 30 bytes per CSL line
(`kCodeBytesPerLine`), fitted on 4 compiled PEs. An overestimate rejects
programs that would fit. An underestimate still ends in a loud `cslc` link
error ("ran out of PE memory"), so it is safe but wasteful. **Fix:** fit the
estimate on more PEs, or read the real size back from `cslc` and retry.

## 7. `sh_z` workarounds in the generic prelude

The generic CSL prelude declares `export var sh_z: i16 = 0`. Loop bounds are
written `N + sh_z` and store indices in loops `(idx) | sh_z`, so the compiler
can't turn copies into `memmove` (the PE runtime has `memcpy` but no
`memmove`: undefined-symbol link error) or unroll loops past PE memory. Don't
remove either without re-running real tlaloc programs. The probe sources were
in `build/probe1..7`, which is gitignored and may be gone. Recreate a probe
before changing scalar arithmetic semantics, and test them on the simulator
first.

## 8. Conservative copies after loops

Loop state backed by a host input, and pass-through arguments, are tracked
conservatively, so some in-place updates after a `while` fall back to a copy.
This is correct but costs PE memory, which feeds §1. **Fix:** a precise
liveness analysis over loop regions.

## 9. Index types

gather, scatter, dynamic_slice and dynamic_update_slice take only `i32`
indices; other index types fail at the type check. tlaloc emits `i32` today,
and JAX with x64 would emit `i64`. **Fix:** convert indices to `i32` at
import, clamped.

## 10. Housekeeping

- **Compiler warnings:** the generic lowering prints about 12
  `-Wdeprecated-declarations` warnings for `builder.create<Op>(...)`. MLIR
  now prefers `Op::create(builder, ...)`; `StablehloToFabric.cpp` uses the
  same old style.
- **CerebrasHLO lit:** `check-cerebras-hlo` is 75/76.
  `Dialect/Fabric/row_replicated_graph.mlir` expects manifest shape `[64,24]`
  and gets `[256,24]`. It was failing before this work started (not confirmed
  by building the earlier commit), and may be related to the
  `kGridCap` 8 → 16 change (cbff853).
- **cs_sdk VM:** a filesystem-wide `find` inside the VM once wedged its
  `/Users` mount and `limactl shell`. It needed a VM stop/start (the first
  start attempt failed). Don't run broad finds in the VM.
- **CerebrasHLO untracked files:** `.cache/` and
  `examples/p2_midchain_minimal/` are untracked and left as they were.
