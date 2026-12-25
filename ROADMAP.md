# Roadmap: making Cerebras a first-class tlaloc target

Plan as of 2026-10-15. Metal is the bar: the whole tlaloc device suite
passes, runs in minutes, installs from public repositories and is tested
regularly. The evidence behind each item is in [KNOWN_ISSUES.md](KNOWN_ISSUES.md).

## Where things stand

- Importer: 270 of tlaloc's 281 StableHLO programs (277 under the link check).
- tlaloc device suite on the simulator: 134 pass, 68 skip, 11 fail at the
  last full run (2026-10-13). Since then GatedDeltaOps (4/4, 4 h 10 min) and
  BlockwisePagedAttention (4 pass, 1 skip, 11 h) pass on SPMD groups.
  MoeExperts, Qwen35MoeParity and CausalLmTraining still fail.
- The SPMD-groups stage (DESIGN.md §3.5) is implemented and reviewed
  (2026-10-15, KNOWN_ISSUES §1: one coverage fix, two open items); the full
  suite has not been re-run since.

## Order of work

Speed first: every later step is verified on the simulator, so making it
faster makes everything after it cheaper.

| # | Step | Estimate | Done when |
|---|---|---|---|
| 0 | Review the SPMD-groups stage (independent check that never ran) — done 2026-10-15 | 2–4 h | Findings fixed or recorded |
| 1 | Measure: split each slow class's time into compile, launch and simulated cycles — done 2026-10-16 (KNOWN_ISSUES §5: simulation 71%, cslc 24%, launch 4%) | 2–4 h | A table in KNOWN_ISSUES §5 |
| 2 | Per-execute cost — done 2026-10-16 (KNOWN_ISSUES §5, "Step 2"): content-addressed cslc cache, memo of identical executes, one simulator thread on small fabrics (the SDK's 16 ran them ~4x slower on 4 vCPUs), parallel runs (no lock through the server), a long-lived simulator server (0.85 → 0.08 s per execute), parallel prewarm of the cache from the corpus, VM at 12 vCPUs / 16 GiB. From step 1 to cold / cold with prewarm / warm: Linalg 842 → 427 / 191 / 70 s, BoundedTraining 828 → 368 / 209 / 160 s, Vmap 2232 → 516 / 428 / 353 s; what is left is simulated cycles (step 4) | ~1 day | Linalg, Vmap and BoundedTraining each well under 10 min |
| 3 | Pipelined all-gather for SPMD groups (KNOWN_ISSUES §1, "Step 3") — partly done 2026-10-16: the all-gather is built (FIFO-ordered async sends, no main-thread waits) but is off by default — not faster on 6/24 ranks and one hang on 24 ranks; the measured cost of a round was digit arithmetic (software division), and an odometer cut the SPMD GatedDelta block by 25–28% on 24/48 ranks. Hang mitigation implemented 2026-12-25 (commits ae7857b, 90a09c5): emitter post-pass clears the pipe flag on pipelined whole-group rotations followed by seg/chain ops. Left: simulator validation of the post-pass, rounds a rank does not need still run in lockstep | 1–2 days | GatedDeltaOps and BlockwisePagedAttention in minutes, not hours |
| 4 | Vector DSD operations instead of scalar loops in the generic lowering — proof-of-concept implemented 2026-12-25 (commit 81f7a64, gated behind `CEREBRASSTABLEHLO_VECTOR_DSD=1`): contiguous f32 add/multiply on single-PE regions emit `@fadds`/`@fmuls` DSD intrinsics. CSL has no `@fsubs`/`@fdivs` DSD ops, so subtract/divide stay scalar. Left: simulator validation, more op types, narrow types, SPMD regions, strided views | 2–4 days | Every regression suite green, measured speed-up |
| 5 | Not started. The last three classes: MoeExperts (77–97 KB per rank on 384 ranks; stop replicating the 64x64 product, distribute the routing sort), Qwen35MoeParity, CausalLmTraining; corpus 281/281 | 2–4 days | All three pass on the simulator |
| 6 | Not started. Full suite on the simulator and the host interpreter, all regression suites, docs (KNOWN_ISSUES, COVERAGE, DESIGN, tlaloc README / GETTING_STARTED / CAPABILITIES) | ~1 day | Numbers recorded, pushed |
| 7 | Reliability: retry `cslc-driver` when it hangs in `futex_wait` (about once an hour) — done 2026-10-15 (KNOWN_ISSUES §10, "cslc hangs") | hours | Long runs survive a hang |

Total: about 1–2 weeks elapsed, mostly simulator time, with the Mac on.

## After parity

- Make CerebrasStableHLO and CerebrasHLO public (tlaloc's README already
  links them as "not public yet"), a short setup guide, ideally a prebuilt
  plugin; Cerebras in a tlaloc release, not only on `main`. CMake
  `install()` rules exist (Batch P, commit 6f56cb7) and a fast host CI
  workflow is in place (.github/workflows/ci.yml). Remaining: the python
  wheel does not carry the dylib — `jax_plugins/cerebrasstablehlo/__init__.py`
  locates it via `CEREBRASSTABLEHLO_PLUGIN_PATH` or build-tree-relative
  paths. The decision this item needs is the bundling layout (dylib,
  `cerebrasstablehlo-translate`, the helper scripts, how the SDK / VM
  dependency is expressed). Nightly simulator CI on a self-hosted runner
  also remains.
- Real hardware: run on a CS-2 / CS-3 and check timing, memory and routing
  assumptions.
- Performance: tile big ops across large PE regions (reuse CerebrasHLO's
  spatial gemm / attention in the generic path), keep weights resident on
  the fabric between calls, share common subcomputations instead of
  recomputing them per result.
- Small open items: `exp` about 54 ulps off near |x| = 64
  (KNOWN_ISSUES §11).

## How to run the work

- Measurement scripts: `tools/tlaloc_lane/` (coverage.sh, sim_classes.sh,
  results.py, regress.sh); corpus copy in `~/.cache/tlaloc-cerebras-lane/`.
- One tlaloc test class per Gradle call; PjrtVmapTest one method per call.
- Everything goes to `main` in all three repositories; no other branches.
