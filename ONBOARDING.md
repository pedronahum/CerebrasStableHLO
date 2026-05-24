# Onboarding — CerebrasStableHLO

Stub for new contributors. Will be filled in as the implementation lands.

## TL;DR

Read in order:
1. `SCOPING.md` — what this project is and why
2. `DESIGN.md` — architecture and ratified decisions (C1–C7)
3. `../CerebrasHLO/DESIGN.md` §§4–6 and §10 — what we depend on
4. `../MetalHLO/README.md` — the precedent

## Environment

CerebrasStableHLO inherits CerebrasHLO's environment requirements:

- macOS host with Homebrew LLVM/MLIR 22 for compilation of the compiler
  and PJRT plugin.
- A `cs_sdk` Lima VM with the Cerebras SDK 2.10.0 installed (for `cslc` +
  the WSE simulator runtime). See `../CerebrasHLO/DESIGN.md` §8.
- A Python venv with `jax`, `jaxlib`, and `pip install -e python/` from
  this repo.

## Building

```sh
cmake -G Ninja -B build \
  -DMLIR_DIR=/opt/homebrew/opt/llvm/lib/cmake/mlir \
  -DLLVM_DIR=/opt/homebrew/opt/llvm/lib/cmake/llvm
cmake --build build
```

## Where to look first

- `DESIGN.md` §3 — `--stablehlo-to-fabric` pass strategy. This is the load-
  bearing piece of new compiler code.
- `lib/Dialect/StablehloImport/IR/StablehloImportDialect.cpp` — the
  ~5-line dialect that lets us parse stablehlo text without linking OpenXLA.
- `python/jax_plugins/cerebrasstablehlo/` — the JAX entry point (ported
  from MetalHLO with name swaps).
- `../CerebrasHLO/lib/Dialect/Fabric/Transforms/XernToFabric.cpp` — the
  reference pattern for what `--stablehlo-to-fabric` will do.

## Open questions for early contributors

- Whether the PJRT execute path should embed Python in-process or shell
  out to `cs_python` (DESIGN.md §9).
- Whether to upstream a `CerebrasHLOConfig.cmake` to CerebrasHLO so we can
  drop the sibling-directory `add_subdirectory` (DESIGN.md §9).
