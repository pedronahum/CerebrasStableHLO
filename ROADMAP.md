# Roadmap: making Cerebras a first-class tlaloc target

Plan as of 2026-10-15. Metal is the bar: the whole tlaloc device suite
passes, runs in minutes, installs from public repositories and is tested
regularly. The evidence behind each item is in [KNOWN_ISSUES.md](KNOWN_ISSUES.md).

## Where things stand

- Importer: 271 of tlaloc's 281 StableHLO programs.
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
| 2 | Per-execute cost, in the order step 1 measured them: a content-addressed cslc cache across Gradle runs and one compile per distinct CSL (none today; ~6 s per program), a memo of identical executes (same CSL and input bytes: the f64 twins, Vmap −958 s), drop the global simulator lock and run compiles and simulations in parallel (VM needs more vCPUs), a long-lived simulator server (0.86 s per execute, 4%); fabric size barely matters (~20k cycles/s for 16–24 tiles) | ~1 day | Linalg, Vmap and BoundedTraining each well under 10 min |
| 3 | Pipelined all-gather for SPMD groups (KNOWN_ISSUES §1, "Next"): blocks flow down the chain back to back, sends must not block a rank's main thread | 1–2 days | GatedDeltaOps and BlockwisePagedAttention in minutes, not hours |
| 4 | Vector DSD operations instead of scalar loops in the generic lowering | 2–4 days | Every regression suite green, measured speed-up |
| 5 | The last three classes: MoeExperts (77–97 KB per rank on 384 ranks; stop replicating the 64x64 product, distribute the routing sort), Qwen35MoeParity, CausalLmTraining; corpus 281/281 | 2–4 days | All three pass on the simulator |
| 6 | Full suite on the simulator and the host interpreter, all regression suites, docs (KNOWN_ISSUES, COVERAGE, DESIGN, tlaloc README / GETTING_STARTED / CAPABILITIES) | ~1 day | Numbers recorded, pushed |
| 7 | Reliability: retry `cslc-driver` when it hangs in `futex_wait` (about once an hour) — done 2026-10-15 (KNOWN_ISSUES §10, "cslc hangs") | hours | Long runs survive a hang |

Total: about 1–2 weeks elapsed, mostly simulator time, with the Mac on.

## After parity

- Make CerebrasStableHLO and CerebrasHLO public (tlaloc's README already
  links them as "not public yet"), a short setup guide, ideally a prebuilt
  plugin; Cerebras in a tlaloc release, not only on `main`.
- Regular testing: a self-hosted runner (nightly simulator subset) plus a
  fast host-interpreter check per change; the SDK cannot run on hosted CI.
- Real hardware: run on a CS-2 / CS-3 and check timing, memory and routing
  assumptions.
- Performance: tile big ops across large PE regions (reuse CerebrasHLO's
  spatial gemm / attention in the generic path), keep weights resident on
  the fabric between calls, share common subcomputations instead of
  recomputing them per result.
- Small open items: `exp` about 54 ulps off near |x| = 64, `bessel_i1e`
  (KNOWN_ISSUES §11).

## How to run the work

- Measurement scripts: `tools/tlaloc_lane/` (coverage.sh, sim_classes.sh,
  results.py, regress.sh); corpus copy in `~/.cache/tlaloc-cerebras-lane/`.
- One tlaloc test class per Gradle call; PjrtVmapTest one method per call.
- Everything goes to `main` in all three repositories; no other branches.
