# Onboarding — CerebrasStableHLO

## TL;DR

Read in order:
1. `SCOPING.md` — what this project is and why
2. `DESIGN.md` — architecture and ratified decisions (C1–C7)
3. `../CerebrasHLO/DESIGN.md` §§4–6 and §10 — what we depend on
4. `../MetalHLO/README.md` — the precedent
5. `KNOWN_ISSUES.md` — the live issue tracker (see "Conventions" below)

## Environment

See `README.md` §Requirements for the authoritative list. In short:

- macOS on Apple silicon with Homebrew LLVM/MLIR 22.
- `../CerebrasHLO` checked out next to this repository (built via
  `add_subdirectory`).
- For the simulator backend: the Cerebras SDK 2.10.0 in a Lima VM named
  `cs_sdk` (see `../CerebrasHLO/DESIGN.md` §8). The plugin calls
  `cs_python` there.
- Python 3.10+ with `jax`/`jaxlib` (0.10.x — the plugin imports private
  jax APIs) plus `flax`/`numpy` for the tests:
  `pip install -e 'python/[test]'`.
- For `tools/tlaloc_lane/`: the sibling `../tlaloc` checkout and GNU
  coreutils `timeout` on PATH.

## Building

```sh
cmake -G Ninja -B build \
  -DMLIR_DIR=/opt/homebrew/opt/llvm/lib/cmake/mlir \
  -DLLVM_DIR=/opt/homebrew/opt/llvm/lib/cmake/llvm
cmake --build build
python3 -m venv .venv
.venv/bin/pip install -e 'python/[test]'   # registers the jax_plugins entry point
```

The project keeps **zero compiler warnings in its own files** — match that.
(Sibling CerebrasHLO warnings and the linker's "duplicate libraries" note
are pre-existing and not ours.)

## Testing

There is no single "run everything" target; the layers are:

```sh
# 1. lit suite (39 tests, ~1 s) — importer/lowering unit tests
cmake --build build --target check-cerebrasstablehlo

# 2. Host-interpreter Python suites (10 files in test/, run with the
#    backend env var UNSET so the host interpreter is used)
env -u CEREBRASSTABLEHLO_BACKEND .venv/bin/python test/pjrt_smoke_test.py
env -u CEREBRASSTABLEHLO_BACKEND .venv/bin/python test/pjrt_elementwise_test.py
# ... pjrt_compile, pjrt_roundtrip, pjrt_jax, pjrt_jax_coverage,
#     pjrt_integer_semantics, pjrt_buffer_lifetime, pjrt_jax_training,
#     pjrt_jax_transformer

# 3. Simulator smoke (needs the VM; ~2–4 min)
CEREBRASSTABLEHLO_BACKEND=simulator .venv/bin/python test/pjrt_jax_simulator_test.py

# 4. Full regression — all 30 Python suites (10 host-mode, 19 simulator,
#    plus the Flax probe; ~35–40 min, needs the VM). Run this before
#    committing any compiler/plugin change:
bash tools/tlaloc_lane/regress.sh /tmp/my_regress_logdir
```

`CEREBRASSTABLEHLO_BACKEND=simulator` selects the Fabric → cslc → WSE
simulator chain (in the VM); unset means the host interpreter. The full
env-var reference is in `README.md`.

## Where to look first

- `lib/PJRT/Plugin.cpp` — the PJRT C API implementation: host interpreter
  (`runProgram` + the `exec*` kernels), the simulator backend dispatch,
  buffer/executable lifetime, and the op validator (typed loud-fail lives
  here — DESIGN.md C3).
- `lib/Dialect/StablehloImport/Transforms/GenericLowering.cpp` — the
  generic StableHLO → CSL lowering (what `--stablehlo-to-fabric` became).
- `lib/PJRT/Simulator.cpp` — the simulator chain: compile (translate →
  cslc in the VM), execute, caches/memo, the sim-server client.
- `python/jax_plugins/cerebrasstablehlo/` — the JAX entry point (ported
  from MetalHLO with name swaps) and `simulator_run.py`/`simulator_server.py`.
- `../CerebrasHLO/lib/Dialect/Fabric/Transforms/XernToFabric.cpp` — the
  reference pattern the Fabric lowering follows.

## Decided — don't re-litigate without new evidence

- **Shell out vs embed Python for execute:** shells out to `cs_python`
  (DESIGN.md §9). The long-lived `tools/sim_server.sh` server amortizes
  the startup cost.
- **CMake config upstreaming:** the sibling-directory `add_subdirectory`
  stays for now (DESIGN.md §9).
- **Issue tracking:** no TODO/FIXME comments in code — everything lives in
  `KNOWN_ISSUES.md` (and `ROADMAP.md` for planned work). When you fix an
  issue, update its section; when you find one, file it there.

## Conventions

- Commits go directly to `main`, one logical change each, with the
  verification evidence in the message (what was run, what passed).
- Compiler/plugin changes are not done until the full regress
  (`tools/tlaloc_lane/regress.sh`) passes every suite.
- Wrong results are worse than loud failures: when a case cannot be
  computed correctly, make it a typed compile-time error (DESIGN.md C3)
  rather than silently approximating.
