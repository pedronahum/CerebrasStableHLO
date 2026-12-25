# Known issues: tlaloc on the wafer

The open problems in running [tlaloc](https://github.com/pedronahum/tlaloc)'s
device suite (`runtime-pjrt`, `TLALOC_TEST_PJRT_TARGET=cerebras`) through this
plugin, on the host interpreter and on the WSE simulator
(`CEREBRASSTABLEHLO_BACKEND=simulator`). Each entry says what fails, where the
evidence is, why it happens and what a fix looks like. COVERAGE.md says what
is supported; DESIGN.md §3.4 says how the generic lowering works.

Snapshot: 2026-10-14, after the SPMD-groups stage. §2–§4, §6–§10 are
resolved (kept below for the record); §1 (scale) is partly resolved, and
§5 (simulator time; per-execute cost done 2026-10-16, simulated cycles
remain) and §11 remain. Re-measure before relying on the numbers.
The order of the remaining work is in [ROADMAP.md](ROADMAP.md).

## How to measure

The scripts in `tools/tlaloc_lane/` expect sibling checkouts
(`../tlaloc`, and `../MetalHLO` for the corpus dump) and keep their output
under `$TLALOC_LANE_WORK` (default `~/.cache/tlaloc-cerebras-lane`).

| Script | What it does |
|---|---|
| `dump_corpus.sh` | Runs tlaloc's suite on Metal with `METALHLO_DUMP_MLIR` and keeps every program it sends, per test class (281 programs from 67 classes). A copy is already in the work directory. |
| `coverage.sh <out.txt>` | Pretty → generic text, then `cerebrasstablehlo-translate` on every program: OK / total and a first-error histogram. |
| `sim_classes.sh <dir> <Class>...` | tlaloc test classes on the simulator, one Gradle call each, then `results.py`. With `TLALOC_LANE_TIMING=1` also a timing log per class and its `timing.py` summary (§5); with `TLALOC_LANE_PREWARM=1` the class's corpus is compiled in parallel first. |
| `../sim_server.sh start\|stop\|status` | The long-lived simulator runner in the VM; the plugin uses it with `CEREBRASSTABLEHLO_SIM_SERVER=47110` (§5). |
| `prewarm.sh [-j N] <corpus dir>...` | Compiles the corpus programs of the given classes into the cslc cache, N at a time (`build/bin/cerebrasstablehlo-sim-compile`, the plugin's own compile); `sim_classes.sh` does it first with `TLALOC_LANE_PREWARM=1` (§5). |
| `timing.py <log.jsonl>...` | Splits a `CEREBRASSTABLEHLO_TIMING_LOG` log into compile / launch / simulate and lists the slowest programs (§5). |
| `prune_sim_workdirs.py [--days N] [--memo-days N] [--apply]` | Age-based pruning of `build/sim` work dirs and the execute memo's disk entries (dry run unless `--apply`; §5 "Work-directory lifetime"). |
| `results.py <dir>` | Per-class pass/fail/skip of JUnit XMLs, and each failure's first typed error. |
| `regress.sh <dir>` | This repo's Python suites, host then simulator. |
| `test/pe_quirks_simulator_test.py` | The PE arithmetic quirks and the cslc behaviours the generic prelude works around (§7), on one-PE CSL probes in `test/pe_probes/`. |
| `tools/pe_size/helper_probes.py` | Measures each prelude helper's PE bytes with cslc and regenerates `PeHelperSizes.inc` (§6). Re-run after changing the prelude. |
| `tools/pe_size/calibrate.py` | Compiles every corpus program with cslc and checks each PE's real footprint lies inside the importer's bounds (§6). |
| `tools/pe_size/calibrate_spmd.py` | The same for SPMD group regions: corpus programs on their natural groups and small ones forced onto groups, each rank's ELF matched to its region (§1, §6). |
| `test/spmd_simulator_test.py`, `test/spmd_review_simulator_test.py`, `test/spmd_gated_delta_simulator_test.py` | SPMD groups against XLA:CPU on the simulator: every distributed path on forced small groups, the review's edge cases, and tlaloc's GatedDeltaOps small block on 6, 24 and 48 ranks (§1). |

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
| f64 in f32, cholesky, triangular_solve, sort | 217 | + Linalg 8/11 (3 skip), Vmap 10/10, Rng 5/5, F64Grad 2/3 (1 skip) |
| convolution, reduce_window, chlo gamma functions, bf16 / f8E4M3FN / i8 / ui8 | 256 | whole suite: 134 pass, 68 skip, 11 fail (Metal: 147 / 66 / 0) |
| f16 / f8E5M2 / f4E2M1FN / i16 / i64 / unsigned, any index type, chlo ops, sin / cos reduction | 256 (the same 256: no tlaloc program uses the new types or ops) | 19 classes re-run (Rng, Lgamma/Digamma, Polygamma, TanAtan, NarrowFloat, Bf16, Fp8KvCache, MixedPrecision, Embedding, KvCacheWrite, Pooling, Conv, Flip, SessionI32Buffer, ShapePlumbing, F64Grad, F64Ops, PagedAttention, CerebrasSmoke): 37 pass, 1 skip, 0 fail, as before |
| PE memory bounds measured with cslc, in-place updates into dying inputs, i32 indices | 256 (same set; 257 import with `CEREBRASSTABLEHLO_PE_MEMORY_CHECK=link`, and cslc refuses the extra one) | whole suite: 134 pass, 68 skip, 11 fail, as before (one PjrtVmapTest method re-run after a cslc hang was killed) |

Every failure is a typed importer error that names the op or limit; none
measured so far is a wrong result. The 11 remaining failures are all §1
(each needs 118 KB to 3 MB of buffers on one PE):
BlockwisePagedAttention 2, GatedDeltaOps 2, MoeExperts 3, Qwen35MoeParity 2,
CausalLmTraining 2. The 2 extra skips (vs Metal) are the dispatch-rate tests.

## 1. Scale: one result's computation runs on one PE — partly resolved

**Was the biggest structural limit:** the generic lowering gave each result
its own PE, which computed the whole cone with scalar loops; a PE links
only when its code, constants and data end by 47 KB (§6).

- **Done (this stage):** a result that does not fit one PE runs on an
  **SPMD group** of P PEs (DESIGN.md §3.5). CerebrasStableHLO e14fd56,
  b14f61c, cc873af, ff8bf92, 61fd09c, 0d99d25, b748db9, 50421b4;
  CerebrasHLO edd900a, 3231688, 01f5c7f.
  - Every value of the group's region is replicated or block-distributed
    over the ranks; ops run locally where their placement allows, and data
    moves through the composer's group primitives: redistributions,
    partial reductions and contractions, streamed dot operands, window
    pulls for runtime-indexed gather / dynamic_slice, owner writes for
    scatter / dynamic_update_slice, blocked forward substitution for a
    row-split triangular_solve.
  - Rotations whose source and destination share leading digits run in
    independent segments (`grp_bcast_seg`, a new backward chain), every
    segment at once.
  - Results whose cones share a split value or a loop share one group
    (the kernel's further results leave through their own arrays).
  - Ranks learn their number at run time, so cslc compiles a handful of
    distinct PE programs per group (seconds, not hours, for 384 ranks).
  - Group memory bounds are measured with cslc
    (`tools/pe_size/calibrate_spmd.py`, 36 group regions, ALL OK). Under
    the simulator's link check the group candidates are tried in order of
    their upper bound, the plugin retrying the next when cslc runs out of
    PE memory.
  - Results that fit one PE are compiled exactly as before: the
    translator's output is byte-identical on all 255 corpus programs the
    pre-stage importer accepted.
- **Measured:**
  - Corpus: 256 → 270 of 281 with the default bounds, 277 under the
    simulator's link check (the extra seven are left to cslc: GatedDeltaOps'
    64- and 200-token programs link and run, see below; whether the four
    Qwen35MoeParity programs and one CausalLmTraining program link is not
    measured).
  - GatedDeltaOps' 64-token program (4 results, a 4x6-head chunked
    recurrence; its loop on a 384-rank group) matches XLA:CPU on the
    simulator with tlaloc-shaped inputs (max |diff| 2.6e-7) in 52 min
    (importer of 0d99d25); the 200-token program (four chunks; groups of
    24 and 384 ranks, importer of 50421b4) in 3 h 06 min (max |diff|
    2.7e-7). A blockwise paged-attention program (two
    400x16x2x8 caches, 384-entry block table) on 128 ranks matches exactly
    in 10.5 min.
  - `test/spmd_simulator_test.py` (forced groups of 4 and 6 ranks, tensors
    over 8 words split) and `test/spmd_gated_delta_simulator_test.py`
    (tlaloc's GatedDeltaOps small block on 6, 24 and 48 ranks) check every
    distributed path against XLA:CPU.
  - tlaloc on the simulator (importer of 50421b4, plugin's link check):
    PjrtGatedDeltaOpsTest 4 passed, 0 failed, 0 skipped in one Gradle call
    of 4 h 10 min (2 scale failures before); PjrtBlockwisePagedAttentionTest
    4 passed, 0 failed, 1 skipped (its timing test, as on Metal) in one call
    of 11 h 01 min (2 scale failures before). MoeExperts, Qwen35MoeParity
    and CausalLmTraining were not re-run.
- **Review (2026-10-15, ROADMAP step 0):** the stage's independent check.
  - Read: the group primitives (CerebrasHLO `grp_bcast`, `grp_send_next` /
    `grp_recv_prev`, `grp_bcast_seg`, their colors and queues), `sh_rot`,
    the chain combine, the partial-reduce identities, window pulls, owner
    writes, streamed dots, the row-split triangular_solve, reshape
    placements, the group search and the plugin's link retry, and the
    host's block split / assembly. No race found: on every link a sender
    sends exactly in the calls where its receiver reads, in program order;
    the backward chain never crosses a segment, and a segment's first rank
    never reads the forward chain inside `grp_bcast_seg`, so a whole-group
    call that arrives early waits in its queue. Round skips depend only on
    values every rank shares. Narrow integers accumulate in the word and
    wrap once at the end (exact modular arithmetic).
  - Tested: `test/spmd_review_simulator_test.py`, 45 edge cases against
    XLA:CPU on forced groups of 4 and 6 ranks (combines of every element
    type, non-combining reduces, clamped / clipped / filled runtime
    windows, repeated scatter indices, moves of split dimensions, partial
    last blocks, loops conditioned on split data): all pass after the fix
    below (a full run of 44 plus one check re-run alone: its cslc-driver
    hung in `futex_wait` for 30 minutes and was killed, §10).
  - Fixed (a8d2554): a reverse along every split dimension and a strided
    slice along a split dimension of an operand over the replication
    threshold were typed errors; they now gather like sort (up to 4096
    words). Importer output is byte-identical on the 277 programs the link
    check accepted before.
  - Fixed: `test/memory_simulator_test.py` still expected a program over
    one PE's memory to be a typed error; since this stage it runs on a
    group. It now checks the error with groups off
    (`CEREBRASSTABLEHLO_SPMD_MAX_RANKS=1`) and the group result against
    XLA:CPU.
  - Docs corrected: COVERAGE said a sort's operand over the replication
    threshold is an error (the limit is 4096 words) and that reverse moves
    block by block; DESIGN said the row-split triangular_solve needs a unit
    diagonal (either works).
  - Re-measured: `regress.sh` 45 min 47 s, every suite passes but
    memory_simulator's stale check (fixed above); lit 39/39; corpus 270 of
    281, 277 under the link check; `calibrate_spmd.py` 36 group regions
    ALL OK (cslc results reused from its cache, the importer unchanged
    since).
  - **Fixed (Batch H + the per-group retry):** `CEREBRASSTABLEHLO_SPMD_LINK_TRY`
    accepts a comma-separated per-group pick list (`k0,k1,...`: the i-th
    link-decided group uses element i, later groups repeat the last element),
    so a retry can move only the group cslc refused; a single `k` keeps the
    legacy every-group meaning. The importer's notes and the refusal error
    name the link group. The plugin's automatic retry (Simulator.cpp, up to
    4 attempts) now advances ONE group per attempt through the list syntax
    (attempt k moves group k-1 to candidate 1; later attempts fall back to
    the all-together diagonal), so fixing one group's OOM no longer pushes
    the others over the edge — cslc's log still does not identify the group
    (`ld.lld: error: ran out of PE memory for ...` names no PE), so the
    retry explores single-group moves in order instead. Verified: the retry
    fires on a real cslc OOM (GatedDeltaOps 169 with forced REP_WORDS=4096,
    2 link groups) and each attempt's pick list maps to the right groups;
    OOM severity grows with pick height, confirming later candidates are
    bigger. Not exercised: a retry that eventually succeeds — no natural
    program currently OOMs on attempt 0 with a winnable later candidate
    (the fitted bounds prevent it). The compile timing log records the pick
    list used (`linkTry`).
  - **Measured (2026-12-24):** a group rank's upper bound leaves out
    `sh_rot`'s code explicitly; the fitted 6400-byte base absorbs it.
    The helper's compiled size is now measured, not estimated:
    `tools/pe_size/rot_sizes.py` reads the `sh_rot` symbol in the
    compiled ELFs of the 36 `calibrate_spmd.py` regions — 2512..3180
    bytes (sh_dig/sh_inc/sh_skip/sh_seg/sh_ag_* inline into it), so the
    old 2400-byte estimate was 4..26% low. The re-run calibration is
    ALL OK: tightest margin of the upper bound over the real footprint
    726 bytes (a rot-using region), median 5364. Rotations need rank
    digits, so `needRot` never holds on a one-PE region (0 of 456
    dumped one-PE regions emit rot code) — the one-PE branch's
    `extraCodeBytes()` (now 3200, the measured maximum rounded up) is a
    defensive bound only. Residual risk: an unmeasured program whose
    footprint exceeds its upper bound is accepted in the default check
    and fails loudly at cslc's link (the simulator's link check lets
    cslc decide instead); widening `calibrate_spmd.py`'s cases is the
    mitigation.
  - **For the pipelined all-gather (step 3):** `grp_bcast_seg` stores a
    round's block before passing it on (each rank's `@mov32` into memory
    completes before its send), so a round costs about seg · n cycles, not
    n + seg; `grp_bcast`'s relays are fabric to fabric, but its last rank
    stores the block before the broadcast back (about 2n + 2P).
- **Fails today** (corpus, with the default bounds): MoeExperts (3; a 64x64
  product replicated per rank and the routing sort: 76–99 KB per rank on
  384 ranks), Qwen35MoeParity (4) and CausalLmTraining (2) — all typed
  errors naming the per-rank need — and GatedDeltaOps' two big programs,
  which only the link check accepts.
- **Costs simulation time:** a rotation runs up to P rounds; a round's
  `grp_bcast` crosses the whole group, relayed in software by every rank of
  the forward chain. Measured: 48 ranks, 480 rounds of 32 words plus a
  little compute took 1.58M cycles (about 3300 cycles a round, ~70 per
  rank). Segments cut GatedDeltaOps' 64-token program from 1 h 49 min to
  52 min; its 200-token one had 12711 whole-group rounds a pass before
  segments (an execute was stopped after 4 h 26 min) and 3495 after.
  - A hardware bus any rank can inject into is not possible: cslc rejects
    a color with two input directions on wse3 ("expected at most 1 input
    direction(s)").
  - **Step 3 (2026-10-16): pipelined all-gather — built, off by default.**
    `sh_rot` can run a rotation's rounds as one all-gather
    (`sh_ag_start` / `sh_ag_next`, CerebrasStableHLO 0e7dbde): every rank
    posts once an async send from a FIFO down the forward chain, pushes
    its own block into the FIFO and posts an async relay of the blocks of
    the ranks before it into the same FIFO (so its own block goes first
    and no rank's main thread waits on a send); the chain's last rank
    passes each block back (gc2 for the whole group, the backward chain,
    stored and passed on, for a segment); every rank consumes the blocks
    highest source first.
    - Mechanism notes: posting a second async op on a busy microthread
      stalls the caller (with sends ordered that way the chain
      deadlocked); `@block` on an input queue does not hold back an
      async op reading it (the relay overtook the own block); `.unblock`
      takes task ids and input queues, not microthread ids. The FIFO
      (filled by a synchronous push of the own block, then by the async
      relay) is what orders the two without a stall; it costs one block of
      memory per rank.
    - Correct: `spmd_simulator` 39/39 and `spmd_review_simulator` 45/45
      with it on (`CEREBRASSTABLEHLO_SPMD_PIPE_WORDS=256`); standalone
      chain tests (6 and 24 ranks in a row, two adjacent 12-rank groups on
      a snake, 1- to 64-word blocks, skipped and idle sources, mixed with
      plain rounds and segments) all exact.
    - **Not faster**, and one hang: GatedDelta small block forced onto 6
      ranks 121413 → 151650 cycles; on 24 ranks with only segmented
      rotations pipelined 1089601 → 1118589; a 24-rank P=24 microbenchmark
      of 240 rounds of 64 words 697899 (plain) → 666603 cycles. With
      whole-group rotations pipelined the 24-rank GatedDelta program does
      not finish (stopped after 40 min; plain: 97 s). Investigated
      2026-12-24 (repro: `CEREBRASSTABLEHLO_SPMD_PIPE_WORDS=256
      CEREBRASSTABLEHLO_SPMD_PIPE_KINDS=1` on
      `test/spmd_gated_delta_simulator_test.py 24`: killed at 200 s;
      plain: 75 s, ALL OK, max|diff| 1.27e-7). Two methodology traps found
      first: a host-side `timeout` kill does NOT kill the VM-side
      simulation — it survives in the Lima VM, holds the global simulator
      flock and makes every later run time out without executing (clean
      with `limactl shell cs_sdk -- bash -lc 'pkill -9 -f
      "[s]imulator_run.py"'` after each timed-out run), which invalidates
      the earlier seven-parallel-runs bisect; and `PIPE_CALLS=a-b` numbers
      calls PER REGION (one PeGen per region), so "call k" is a different
      rotation in each region. Clean bisect (`PIPE_WORDS` filters by block
      size, `PIPE_CALLS` by per-region call index, VM cleaned after each
      run; 13 configurations, two of them held-out predictions): a
      pipelined WHOLE-GROUP rotation deadlocks iff a segmented broadcast
      (`grp_bcast_seg`) or chain-reduction op (`grp_recv_prev` /
      `grp_send_next`) occurs between it and the next rotation (or program
      end) — 13/13 match. The same rotation (identical p-array, src, dst)
      passes at one program point and hangs at another; pipelined
      SEGMENTED rotations (`PIPE_KINDS=2`) pass in every tested
      configuration; the skip arithmetic (sh_inc odometer vs sh_dig,
      per-rank nb/own, stream lengths) checks out statically, so the
      mechanism is the interaction of the pipelined path's async
      microthread ops (ut 5/6, fabric queues 5/6) with a following
      seg/chain op, not the rotation arithmetic. Pipelining stays off by
      default; a fix likely means fencing those async ops before any
      following seg/chain op, or clearing the pipelined flag where such an
      op follows before the next rotation (emitter post-pass).
    - What a round really cost was the digit arithmetic: `sh_rot`
      recomputed `(s / place) % cnt` per digit and dimension with runtime
      divisors (software division on the PE), twice a round on every rank.
      An odometer (digits advanced per round, no division; 0e7dbde, on by
      default) cut the GatedDelta block from 1089601 to 813943 cycles on
      24 ranks and 2097673 to 1508660 on 48 (6 ranks: 121413 → 119977);
      outputs unchanged (max |diff| 1.27e-7 vs XLA:CPU, as before).
    - tlaloc, after the odometer: PjrtGatedDeltaOpsTest's 64-token method
      (`groupedHeadsOverSixtyFourTokens...`, one Gradle call, through the
      simulator server) ran its two executes in 3172 s (6533702 cycles,
      the 384-rank program) and 190 s (1320527 cycles), 56.5 min in all,
      with a second simulation competing for the VM; Gradle then failed
      with `java.io.EOFException` because a second Gradle build (one
      BlockwisePagedAttention method, started in parallel in the same
      checkout) shared its test-results directory, so the pass is not
      confirmed. That BlockwisePagedAttention method's first execute
      (25x18 fabric) had not finished after 54 min and was stopped. Not
      minutes: the 384-rank program is still about 6.5M cycles.
    - So the chain latency the pipeline removes is small (about 5 cycles
      a rank a round on 24 ranks); a round is dominated by every rank's
      bookkeeping and copy. Next for rotations: skip the rounds a rank
      does not need without the lockstep (a rank whose destination block
      misses a round's source still runs the round), and vector moves
      (step 4) for the consume.
- **Code size is now the binding limit** on the biggest groups: a 384-rank
  rank of GatedDeltaOps' 200-token program holds 16 KB of data and about
  30 KB of code. Smaller replication thresholds trade data for code.

## 2. f64 (about 90 programs) — resolved

Programs with f64 arguments or types are rejected. This affects:
F64Ops, F64Grad, Linalg, most of Vmap, and Rng (Box-Muller normal draws use
f64 internally: PjrtRngSmokeTest's 2 failures).

- **Done:** f64 is computed as f32 on the wafer (DESIGN.md §3.4). Linalg,
  Vmap, F64Grad, F64Ops and Rng pass on the simulator.
- **How:** compute f64 as f32 on the wafer and convert buffers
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

## 3. Missing ops — resolved

| Op | First errors in the corpus | Blocks | Status |
|---|---|---|---|
| `triangular_solve` | 27 | Linalg, GatedDeltaOps, Vmap, Qwen35Moe | done (ba83da2) |
| `cholesky` | 7 | Linalg, Vmap | done (ba83da2) |
| `sort` | 6, plus 15 f64 programs once retyped | Vmap qr/eigh, Linalg eigh, MoE routing | done (ba83da2) |
| `convolution` | 6 | ConvSmoke, ConvTranspose (1 of 2 fails), GatedDelta conv | done (e94682e) |
| `reduce_window` | 4 | Pooling | done (e94682e) |
| `chlo.polygamma` / `lgamma` / `digamma` | 4–8 | special-function tests | done (83db7e2) |

Add any new op as one more case in `PeGen::lowerOp`. Read operands through
`atv()` (or `at()` only on contiguous values: a strided view reaching `at()`
sets `viewMisuse`, which becomes a typed error). Never make a view writable or
hand it over.

## 4. Narrow and integer element types — resolved

bf16, f8 (E4M3FN / E5M2), i8 and ui8 are rejected. This blocks Bf16,
NarrowFloat, MixedPrecision, Fp8KvCache, Quant and Qwen35Moe (f8/i8).
**Fix:** the same storage/compute split as MetalHLO: compute in f32 holding
exactly representable values, round in the graph at each convert, and
encode/decode buffers at the plugin boundary (MetalHLO's
`NarrowFloat.swift` has the codecs).
**Done (dcf5fd5):** bf16, f8E4M3FN, i8 and ui8 (and f4E2M1FN inside a
program) as above, rounded after every op that makes new values, matching
XLA:CPU bit for bit on converts. f8E5M2, f16 and i16 are still typed
errors (no tlaloc program uses them) — **done in 248ccb5** with i16,
ui16, ui32, i64, ui64 and f4E2M1FN as a rounding target and at the host
boundary (bit-exact against XLA:CPU: test/element_types_simulator_test.py,
230 checks). tlaloc's Bf16 gradient probe needed
`TestBackend.foldsConvertPairs = false` (tlaloc 563e0a45): like MetalHLO,
the lowering never elides an f32 → bf16 → f32 pair.

## 5. Simulator time

Measured 2026-10-16 (ROADMAP step 1) with the plugin's timing log:
`CEREBRASSTABLEHLO_TIMING_LOG=<file>` makes every simulator compile and
execute (and the bytecode-to-text helper) append one JSON line: translate
and cslc wall time per compile; per execute the `limactl` call's wall time,
the runner's own phases (`simulator_run.py --timing-out`: Python start,
imports, SDK import, load, h2d, launch, d2h, stop) and the simulator's
report from `sim.log` (simulated cycles, seconds spent simulating, tiles).
`tools/tlaloc_lane/timing.py` sums a log; `sim_classes.sh` writes one per
class with `TLALOC_LANE_TIMING=1`. Off by default; nothing changes without
the variable.

One Gradle call per class (Vmap: one per method, summed), importer and
plugin of 15ed3cc, VM `cs_sdk` with 4 vCPUs and 4 GiB, nothing else
running. Compile = bytecode-to-text helper + translate + cslc; launch =
everything per execute that is not simulation (limactl, Apptainer, Python,
SDK import and load); simulate = the simulator's own seconds. Logs in
`~/.cache/tlaloc-cerebras-lane/step1_timing/`.

| Class | Result | Wall | Compile (cslc) | Launch | Simulate | Programs / executes | Cycles | Dominant |
|---|---|---|---|---|---|---|---|---|
| PjrtLinalgTest | 8 pass, 3 skip | 842 s | 462 s (445 s, 6.4 s each) | 60 s | 306 s | 69 / 71 | 6.4M | compile 55% |
| PjrtBoundedTrainingTest | 1 pass | 828 s | 198 s (191 s, 6.1 s each) | 69 s | 561 s | 31 / 80 | 12.0M | simulate 68% |
| PjrtVmapTest, 10 methods | 10 pass | 2232 s | 276 s (266 s, 6.6 s each) | 34 s | 1910 s | 40 / 40 | 38.3M | simulate 86% |
| — of which batched qr / eigh | pass | 1579 s | 47 s | 5 s | 1526 s | 6 / 6 | 30.5M | simulate 97% |
| — the other 9 methods | pass | 653 s | 229 s | 29 s | 384 s | 34 / 34 | 7.8M | simulate 59% |
| PjrtGatedDeltaOpsTest small block (one PE) | pass | 44 s | 16 s | 2 s | 25 s | 2 / 2 | 0.48M | simulate 57% |
| SPMD: `test/spmd_gated_delta_simulator_test.py` (same block forced onto 6, 24, 48 ranks) | ALL OK | 410 s | 36 s (11.6 s each) | 3 s | 372 s | 3 / 3 | 3.3M | simulate 91% |

The JVM / Gradle side is 0.1–14 s per call. tlaloc's own SPMD methods do
not fit a 40-minute subset (GatedDeltaOps' 64-token program alone took
52 min, §1), so the SPMD row is this repository's test of the same block.

- **Simulation is the dominant cost overall** (2,777 of 3,902 s over the
  table's first three classes; 71%), compile second (936 s, 24%), launch
  last (163 s, 4%).
  - The simulator runs about **20,000 cycles a second** (19–23k) on the
    16–24-tile fabrics of one-PE programs, whatever the tile count: the
    cost is per simulated cycle, not per PE. A 160-tile SPMD fabric (48
    ranks) ran at 7,800 cycles a second. So wall time follows the
    program's cycle count; fewer cycles (vector DSDs, step 4; the pipelined
    all-gather, step 3) is what shortens it, and shrinking the fabric does
    little for one-PE programs.
  - The simulator is one process using about 2 of the VM's 4 vCPUs (14
    threads, ~190% CPU). The Mac has 15 cores and 48 GB; the VM's 4 vCPUs
    / 4 GiB cap any parallel runs.
  - Vmap's qr / eigh method is two programs of 13.6M cycles (679 s each),
    the same CSL run twice (below).
- **Compile: cslc is about 6 s per program however small** (5.8 s for a
  one-PE program run by hand: ~0.9 s Apptainer and the Python wrapper, then
  cslc-driver, cslc-backend and the linker for the program and the memcpy
  infrastructure; 11.6 s for the SPMD fabrics). Translate is 0.01–0.02 s,
  the bytecode-to-text helper 0.23 s.
  - **No cache across runs** (fixed in step 2, below): every compile goes to a new
    `build/sim/compile_<pid>_<n>` directory, so `cslc_driver.py`'s cache
    (keyed by the CSL sources and flags, per output directory) never hits.
    A second run of a class compiles everything again.
  - **The same CSL compiled twice within a run:** the f64 variant of a
    test lowers to the f32 program's CSL (f64 computes in f32 on the
    device; only `jax_meta.json` differs). Linalg: 18 of 69 cslc runs
    (122 s); Vmap: 3 of every 6 in the methods that test both types.
- **Launch: 0.86 s per execute** (0.26 s limactl / bash / flock /
  Apptainer before Python starts, 0.10 s Python start, 0.24 s numpy and
  other imports, 0.25 s the SDK import, 0.12 s SdkRuntime load; stop and
  file I/O a few ms). 4–8% of a class. A long-lived server saves this but
  not more.
- **Repeated executes:** those f64 twins also get the same 32-bit inputs
  (f64 is narrowed to f32 on the way in), so the device runs an identical
  program on identical inputs: Vmap 18 of 40 executes (958 of 1,943 s of
  execute time, 765 s in qr / eigh alone), Linalg 16 of 71 (89 s). A memo
  of (CSL, fabric, input bytes) → outputs would skip them; the simulator
  is deterministic.
- **The global simulator lock** (kept in step 2 only for runs that do not go through the server, below) serializes executes machine-wide: in a
  run that overlapped another test (discarded from the table), each of
  Vmap's matmul-method executes waited 61 s on average, counted as launch.
- **For step 2:** at these numbers a simulator server alone cannot bring
  Linalg, Vmap and BoundedTraining well under 10 minutes. What the table
  says would: a content-addressed cslc cache across runs (Linalg: −445 s on
  a warm run) and one compile per distinct CSL; the execute memo above
  (Vmap −958 s); compiling ahead / in parallel with simulation and running
  several simulations at once, which needs more VM vCPUs (and lifting the
  global lock, each run in its own working directory). BoundedTraining's
  561 s of simulation (12M cycles, 80 executes, none repeated) needs fewer
  cycles or parallel executes.
- **Dispatch-rate tests:** tlaloc skips its two dispatch-rate tests on the
  simulator (`TestBackend.isWaferSimulator` / `noFastDispatch`, commit
  d4650844). Before the skip, one measured 1030 ms per call and the other
  timed out at 120 s.
- Earlier figures (2026-10-13): BoundedTraining 900–1070 s, Linalg about
  900 s, Vmap's qr / eigh method about 2150 s.

### Step 2: per-execute cost (2026-10-16)

What changed (CerebrasStableHLO 476f9ba, 8526c55, 5e55144; CerebrasHLO
dae3a81; README "Simulator speed"):

- **Content-addressed cslc cache.** The artifact is kept under
  `build/cslc_cache/<key>`, the key a SHA-256 of every `.csl` source, the
  cslc flags and the SDK image (name, size, mtime).
  `CEREBRASSTABLEHLO_CSLC_CACHE=<dir>|off`. The f64 twin of a program hits
  its f32 program's artifact, and a second run compiles nothing. The
  bytecode-to-text helper's output is cached the same way (`text/`).
  The execute-time sidecars (`manifest.json`, `jax_meta.json`,
  `constants/`) are kept under `build/cslc_cache/meta/<sidecar-key>` —
  see "Work-directory lifetime" below.
- **Execute memo.** The same artifact on the same input bytes (and
  manifest) reuses the outputs: `CEREBRASSTABLEHLO_EXEC_MEMO=run`
  (default, within one process), `disk` (also across runs), `off`.
- **Simulator threads.** The SDK's default is 16 worker threads. On the
  4-vCPU VM that ran a 17-tile program in 15.7 s against 3.6 s with one
  thread (2 or 4 threads: 14.3 s); a 24-tile one 15.9 s against 5.7 s.
  A 94-tile one took 92 s with 4 threads, 145 s with 1; a 160-tile one
  264 s with 4, 268 s with 16, 538 s with 1. On 12 vCPUs the thread count
  stops mattering for small fabrics (3.6 s with 1, 4 or 16) and 4, 8 and
  12 threads tie on 94 tiles (97 s): the simulator uses about two cores
  however many threads it gets, and more threads than free cores spin.
  `simulator_run.py --simfab-threads auto` (the default,
  `CEREBRASSTABLEHLO_SIMFAB_THREADS`) gives fabrics of up to 64 tiles one
  thread and larger ones 4. Outputs were bit-identical across thread
  counts; simulated cycles vary by a few hundred.
- **Parallel runs.** Each run works in its own exec directory
  (`--work-dir`; sim.log and the simulator's temp files land there) with
  its own copy of the artifact's `generated/`: loading an artifact
  rewrites `generated/*.elf`, so two runs of one cached artifact at once
  failed ("Unable to map .../generated/default.elf"; 1 of 6 concurrent
  runs, 0 of 16 with the copy). Runs through the server (below) need no
  lock: 6 copies of `pjrt_jax_simulator_test.py` at once all pass with
  outputs identical to a lone run. Runs through `limactl shell` keep the
  machine-wide `flock`: separate `cs_python` processes started at once
  trip Rosetta ("assertion failed: Failed to create temporary file
  (ThreadContextFcntl.cpp:85)", exit 133; 3 of 4 concurrent test
  processes failed once). `CEREBRASSTABLEHLO_SIMULATOR_LOCK=0` drops it.
- **Simulator server.** `tools/sim_server.sh start` runs
  `simulator_server.py` under `cs_python` in the VM: numpy and the SDK are
  imported once, each request forks a child that runs one execute. With
  `CEREBRASSTABLEHLO_SIM_SERVER=47110` the plugin sends executes there over
  Lima's forwarded port and falls back to `limactl shell` when nothing
  answers. Launch: 0.85 s → 0.08 s per execute. Restart it after changing
  `simulator_run.py` or the CerebrasHLO runtime.
- **Prewarm.** The corpus programs translate to exactly the CSL the tests
  send (Linalg: 69 of 69 cache hits), so `tools/tlaloc_lane/prewarm.sh -j
  8` (`build/bin/cerebrasstablehlo-sim-compile`, the plugin's own compile)
  fills the cache in parallel before a class runs; `sim_classes.sh` does it
  with `TLALOC_LANE_PREWARM=1`. Under 8 parallel compiles each cslc takes
  ~12 s instead of ~6.5 s, so Linalg's 66 compiles take 106 s instead of
  ~340 s.
- **VM:** `cs_sdk` now has 12 vCPUs and 16 GiB (`limactl edit cs_sdk --cpus
  12 --memory 16`; it had 4 / 4 GiB). A single run is no faster; parallel
  compiles and simulations are.

Measured, one Gradle call per class (Vmap: its 10 methods, one call each,
summed), all tests passing in every run (Linalg 8 pass 3 skip,
BoundedTraining 1 pass, Vmap 10 pass). Logs in
`~/.cache/tlaloc-cerebras-lane/step2_timing/`.

| Class | Step 1 | Cold, 4 vCPU, no server | Cold, server | Cold, server + prewarm | Warm, server |
|---|---|---|---|---|---|
| PjrtLinalgTest | 842 s | 456 s | 427 s | 191 s (106 prewarm) | 70 s |
| PjrtBoundedTrainingTest | 828 s | 420 s | 368 s | 209 s (43 prewarm) | 160 s |
| PjrtVmapTest, 10 methods | 2232 s | 528 s | 516 s | 428 s (66 prewarm) | 353 s |

Cold = empty cslc cache; warm = second run on the same cache (cslc and
text caches hit; the execute memo is per process, so every distinct
execute is simulated again). The 4-vCPU column ran with a stray 1-thread
simulation of an earlier experiment alongside (found afterwards), so it is
a little pessimistic; the other columns ran alone on 12 vCPUs.

Where the time goes now (warm, server):

- **Simulation is nearly everything:** Linalg 62 of 70 s (5.0M cycles),
  BoundedTraining 151 of 160 s (12.0M cycles, 80 executes, none repeated),
  Vmap 342 of 353 s, of which one program is 243 s: batched qr / eigh,
  13.6M cycles on 24 tiles, run once (its f64 twin is a memo hit). The
  simulator now runs these one-PE programs at ~80k cycles/s (qr / eigh
  56k), four times step 1's 20k. Fewer cycles (step 4: vector DSDs) is
  what remains.
- **Cold, without prewarm,** cslc is still ~6.5 s a program (Linalg 342 s
  for 51 distinct programs, BoundedTraining 202 s for 31): most of it is
  cslc itself under Rosetta (5.1–5.9 s when run inside the container
  directly, 6.0 s through the wrapper), so a cslc server would save ~1 s a
  program at most; prewarm hides it instead.
- Launch is 0.08–0.09 s per execute with the server (5–7 s a class).

Correctness: `regress.sh` with the final code (no server, so through
`limactl`): every suite passes, 3,072 s, results identical to step 0's
logs (pjrt_jax_simulator re-run alone: a concurrent experiment broke
it, see "Parallel runs"). A last run of the three classes through the
server with e50f101 (warm): Linalg 70 s, BoundedTraining 160 s, Vmap
349 s, all passing.

Left: cslc per program (prewarm only parallelizes it), the qr / eigh
program's 13.6M cycles, BoundedTraining's 12M (both step 4). Delete
`build/cslc_cache` after changing the SDK image by hand if its name,
size and mtime stay the same.

**Work-directory lifetime (fixed 2026-12-24).** A compile now publishes
everything Execute reads into the cslc cache and deletes its per-run
directory: `out/` goes to `build/cslc_cache/<cslc-key>` as before, and
the sidecars — `manifest.json`, `jax_meta.json`, `constants/` — go to
`build/cslc_cache/meta/<sidecar-key>`, the sidecar key a SHA-256 of
those files. The sidecar key is deliberately separate from the cslc
key: the `.csl` sources do not carry captured-constant values, so
code-identical compiles with different constants share the cslc
artifact while each execute reads its own compile's constants.
`Artifact.cslDir` / `manifestPath` point at the sidecar entry and
`Artifact.execRoot` at the build root, so execute stages constants and
reads the manifest from the cache; with the cache off (`off`, or an
unreadable input) everything stays in the per-run directory as before.
A successful execute deletes its working directory (staged inputs,
outputs, run.log, simfab traces); `CEREBRASSTABLEHLO_SIM_KEEP_EXEC=1`
keeps them, and failed executes always keep theirs. What older versions
left behind (4.2 GB / 14k directories under `build/sim` as of
2026-12-24) is reclaimed with `tools/prune_sim_workdirs.py` — dry run by
default, `--apply` deletes entries older than `--days` plus
`cslc_cache/memo` entries older than `--memo-days`. The cache's `out/`
and `meta/` entries are content-addressed and never pruned
automatically.

## 6. Code-size estimate is fitted, not measured — resolved

The generic lowering estimated PE code at 30 bytes per CSL line
(`kCodeBytesPerLine`), fitted on 4 compiled PEs, with a separate 40 KB
data budget. Measured against cslc on the 418 PEs of the corpus, that
estimate was off both ways: it underestimated code and runtime by up to
11 KB on helper-heavy PEs (polygamma, lgamma, sin / cos) and rejected any
PE with more than 40 KB of buffers however small its code.

- **Done (3e43b23):** what links is now known exactly — a PE links when
  the end of its .bss is at most 48128 bytes (probe: links at 48128, fails
  4 bytes later; the 1 KB task table goes at the next 1 KB boundary). The
  importer computes a lower bound (buffers + 3072 bytes — the minimum a PE
  could need) and an upper bound (buffers + 5120 + 24 per statement line +
  the cslc-measured size of each helper, math function and compiler-rt
  routine called, from `PeHelperSizes.inc` — the maximum). The decision
  rule compares these against the ~47 KB a PE links with:
  - Upper bound fits within available memory → accepted (even the worst
    case fits).
  - Lower bound exceeds available memory → typed error (even the best
    case does not fit).
  - In between (uncertain) → typed error by default; under the simulator
    backend (`CEREBRASSTABLEHLO_PE_MEMORY_CHECK=link`) accepted with a
    note, and cslc's link decides — a failed link is a typed "does not
    fit in PE memory" error. So the simulator path never rejects a PE
    that links and never runs one that does not.
- **Measured:** all 418 corpus PEs lie inside their bounds
  (`tools/pe_size/calibrate.py`: upper bound 620–10064 bytes above the
  footprint, median 2476; lower bound 284–17268 below). An 11000-element
  sum (43 KB of buffers, past the old budget) links and matches XLA:CPU
  on the simulator (memory_simulator_test.py).
- **Corpus:** unchanged at 256/281. The two programs that failed on the
  old budget do not fit: the 41 KB one has another result with 223 KB of
  buffers, and the "48 KB" one, now left to the link, is refused by cslc
  ("ran out of PE memory").
- **Left:** the upper bound is an envelope fitted on the corpus (plus a
  620-byte margin at its tightest point), so a new kind of program could
  exceed it; outside the simulator backend that ends in cslc's own link
  error. Re-run calibrate.py after changing the lowering.
- **SPMD groups (this stage):** the one-PE envelope (24 bytes a line) was
  below the real footprint of two group regions (by 406 and 1010 bytes):
  group code carries more index arithmetic per line. Group ranks now have
  their own envelope, 6400 + 32 bytes a line, fitted with
  `tools/pe_size/calibrate_spmd.py` on 36 group regions (ALL OK; 726 bytes
  of margin at the tightest point). Re-run it after changing the group
  lowering or primitives.

## 7. `sh_z` workarounds and PE quirks — resolved

The generic CSL prelude declares `export var sh_z: i16 = 0`. Loop bounds are
written `N + sh_z` and store indices in loops `(idx) | sh_z`, so the compiler
can't turn copies into `memmove` (the PE runtime has `memcpy` but no
`memmove`: undefined-symbol link error) or unroll loops past PE memory. The
probes behind this, and behind the prelude's scalar helpers, used to live in
the gitignored `build/probe1..7`.

- **Done (a199fb0):** `test/pe_quirks_simulator_test.py` compiles and runs
  one-PE probes from `test/pe_probes/` in the cs_sdk VM (about 5 minutes):
  - Without `sh_z` a window copied out of an array and back at runtime
    offsets fails to link (`undefined symbol: memmove`); with it the result
    is right.
  - 24 small loop nests take 13688 bytes of PE code without `sh_z` in the
    trip counts and 8196 with it.
  - Canaries (the test fails if the PE stops showing them, i.e. a
    workaround may have become unnecessary): float `!=` is false for a NaN;
    signed `>>` by a runtime amount rounds toward zero (−7 >> 2 = −1);
    f32 → i32 of NaN is INT_MAX; f32 → u32 and f32 → i64 saturate at
    2^31 − 1 from 2^31 (found here; fixed in 248ccb5); `sin(1e5)` is
    garbage (found here, see §11).
  - The prelude's helpers on edge cases.
- **Measured, not reproduced:** signed `/` and `%` on runtime operands
  truncate correctly (7 % −2 = 1; the prelude's comment said −1), and
  `math.log_f32` is within 1.7e-7 relative at 1 ± 2^−k and across
  [0.6, 1.9]. The helpers (`sh_divi`, `sh_remi`, `sh_logf`) stay: they also
  carry the spec's x / 0, INT_MIN / −1 and edge cases, and removing them
  would change results without a measured gain. Run the test before
  changing scalar semantics.

## 8. Conservative copies after loops — resolved

Loop state backed by a host input, and pass-through arguments, were
tracked conservatively, so some in-place updates after a `while` fell
back to a copy.

- **Done (88407e6):** values defined inside a while / if / case are dead
  once it ends (SSA scoping), so they no longer hold a host input against
  an in-place update after it. No corpus program had that shape (0 bytes
  there); the lit test generic_memory.mlir and memory_simulator_test.py
  have it. An operand that is a contiguous view at offset 0 (a broadcast
  adding a unit dimension) is now taken over like a plain buffer (4
  triangular_solve right-hand sides in Vmap programs). Every copy left at
  an in-place site in the corpus (16: while inits and triangular_solve
  right-hand sides) is of an array read again later — needed.
- **Also done:** elementwise ops write into a host input that dies at
  them (never a dense constant inside a loop body, nor the PE's final
  result, which can live in the stage output). Measured over the corpus:
  1,035,508 → 1,006,992 bytes of PE buffers with both changes (−28,516,
  2.8%), 101 PEs in 71 programs smaller, none larger; the largest single saving 15104 →
  11008 bytes.
- **Not done:** sharing work between results. Each result is its own
  PE and @fused rectangle with one output buffer, so sharing a cone needs
  either routes between PEs or several results on one PE — the §1 work,
  not a cheap change.

## 9. Index types — resolved

gather, scatter, dynamic_slice and dynamic_update_slice took only `i32`
indices. **Done (248ccb5):** any integer index type (i8 … i64, ui8 …
ui64). The clamp reads ui32 / ui64 words as unsigned and i64 words whole,
so an i64 index past 2^31 (or a ui32 one past 2^31) clamps to the top of
the range as the spec says instead of wrapping; scatter drops such a
window. Checked against XLA:CPU with `jax_enable_x64` for every index type
on in-range, negative, past-the-end and extreme values
(element_types_simulator_test.py).

## 10. Housekeeping

- **Host-interpreter convert correctness — resolved (83ac7ff, 8ffa334,
  89781f9, and the i64/u64→f32 single-rounding fix):** native typed
  integer kernels replaced the double-routed integer arithmetic
  (83ac7ff); float→int converts clamp per XLA instead of UB casts
  (8ffa334); i64/u64→f32 now rounds once from the integer like XLA's
  SIToFP instead of double-rounding through double — pre-fix it
  mismatched XLA:CPU on constructed edge values (e.g. 2^54+2^30+1 gave
  2^54 instead of 2^54+2^31), post-fix bit-exact on 12k+ compared
  values; f16/bf16/f64 destinations verified clean
  (pjrt_integer_semantics_test.py i2f_* checks fail pre-fix, pass post).
- **Compiler warnings — resolved (e2505d3):** the importer uses
  `Op::create(builder, ...)` throughout; the build prints no
  `-Wdeprecated-declarations` (nor the other warnings it had in
  StablehloToFabric.cpp, among them a TypeRange over a temporary braced
  list, `-Wdangling`).
- **CerebrasHLO lit — resolved (CerebrasHLO 1d311aa, on
  `full-model-milestone`):** `Dialect/Fabric/row_replicated_graph.mlir`
  failed because the row-replicated composer multiplied the leading dim of
  an already-global dtensor shape by the tile count (since 546e2b9, N-D
  inputs/outputs), announcing [256,24] for a [64,24] tensor; the host
  splits a "rows" tensor into T slabs of shape[0] / T. kGridCap (cbff853)
  was unrelated. Fixed in the emitter; the test's expectation was right.
  `check-cerebras-hlo` is 76/76, and `examples/p5_tiled_residual` runs on
  the simulator (parity 1.9e-06).
- **cs_sdk VM:** a filesystem-wide `find` inside the VM once wedged its
  `/Users` mount and `limactl shell`. It needed a VM stop/start (the first
  start attempt failed). Don't run broad finds in the VM.
- **CerebrasHLO untracked files:** `.cache/` and
  `examples/p2_midchain_minimal/` are untracked and left as they were.
- **cslc hangs:** a `cslc-driver` in the VM occasionally sits in
  `futex_wait` with no CPU (three times in the element-types stage, once
  in the 4.5-hour suite run of the memory stage). Killing that process
  fails the one compile; rerun the test. Once more in the SPMD stage (a compile
  orphaned by a test killed on a timeout, found after 42 minutes), and once
  in the SPMD review (30 minutes, killed; the check passed when re-run).
  **Handled since ROADMAP step 7 (2026-10-15):** `cslc_driver.py`
  (CerebrasHLO 8f907aa) runs `cslc` in its own session, watches the CPU
  time of the whole process tree (the Apptainer container included), and
  when it has not moved for 180 s (or the compile has run 2 hours) kills the
  tree and compiles again, at most twice more. Every kill is logged on
  stderr and in `~/.cache/cerebrashlo/cslc_retries.log`. The plugin's
  compile path uses the driver and passes `CSLC_DRIVER_IDLE_TIMEOUT`,
  `CSLC_DRIVER_TIMEOUT`, `CSLC_DRIVER_RETRIES` and `CSLC_DRIVER_RETRY_LOG`
  through to the VM; `pe_quirks_simulator_test.py` and the `tools/pe_size`
  scripts run `cslc` under `cslc_driver.py watch`. Measured: the longest
  CPU stall in a real compile (30x23 fabric, 12 s) is under the 0.5 s
  sampling step, against hangs of 30+ minutes; a forced hang (a fake `cslc`
  in `futex_wait`) is killed and retried with no process left behind
  (`CerebrasHLO/runtime/test/cslc_driver_watchdog_test.sh`, 8/8). Not yet
  seen against a real hang: check the retry log after long runs. Still
  open: a test killed on its own timeout can orphan the driver in the VM;
  the watchdog now ends a hung orphan, but a working one runs to the end.
- **Simulator runs share a working directory (stale — superseded):** this
  entry predates the per-run work directories (Batch N, commit 7cfd39b).
  Every execute now works in its own directory under `build/sim/` with its
  own copy of the artifact's `generated/`; runs through the sim server need
  no lock, while direct `limactl` runs keep the machine-wide flock (Rosetta
  trips on concurrent `cs_python` starts). The remaining valid warning:
  a simulator started by hand outside the plugin's lock can still trample
  a running one — run hand-made simulations elsewhere or not at all while
  a suite runs.

## 11. Transcendental accuracy on the PE

- **sin / cos — fixed (248ccb5):** the PE's `math.sin_f32` / `cos_f32`
  return garbage (±1e32, ±inf) from |x| ~ 1e5 on; correct to ~1 ulp up to
  1e4. `sine`, `cosine` and `tan` reduce |x| ≥ 1024 themselves. Below
  1024 nothing changed.
- **exp — open:** `math.exp_f32` drifts to ~54 ulps for large |x| (at
  −64.5); about 2 ulps near 1. `exponential`, `logistic`, `tanh` and
  `expm1` still use it (results within the suites' tolerances); the
  prelude has an exp accurate to about an ulp (`sh_expf`), used by `sinh` /
  `cosh` only. Switching `exponential` to it changes every program that
  uses exp, so it needs a full tlaloc re-run first.
- **chlo accuracy:** against XLA:CPU the chlo helpers are within 3 ulps,
  except erfc (12 ulps), sinh (8 ulps) and bessel_i1e (7 ulps); see
  chlo_simulator_test.py.
- **Still typed errors:** chlo ops outside the supported list (those JAX
  does not emit as such), complex types.
