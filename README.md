# CerebrasStableHLO

**JAX on the Cerebras Wafer-Scale Engine** — a PJRT plugin that compiles
StableHLO via the existing [CerebrasHLO](../CerebrasHLO) compiler/runtime.

Sibling to:
- `../CerebrasHLO` — the Xern-MLIR-fronted compiler + Fabric dialect + CSL
  emitter + cslc/SdkRuntime runtime. CerebrasStableHLO consumes it as a
  CMake subproject.
- `../MetalHLO` — the precedent (StableHLO → Apple Metal as a JAX PJRT
  plugin). Most of the PJRT layer and the JAX entry point are direct ports.

See [DESIGN.md](DESIGN.md) for the architecture and decisions (C1–C7), and
[SCOPING.md](SCOPING.md) for the initial investigation.

## Status

**Scaffold only — no implementation yet.** Phases per DESIGN.md §6:

| Phase | State |
|---|---|
| Scaffold (CMake, dialect skeleton, opt tool, Python entry) | landed |
| **S0** — plugin loads, identity round-trips through full pipeline | next |
| S1 — elementwise primitives via per-PE generic kernels | |
| S2 — `dot_general → @gemm`, MLP runs on the simulator | |
| S3 — attention + norm + activation pattern matchers; **small transformer end-to-end (v1 target)** | |
| S4 — coverage push + JAX parity tests | |

## Layout

| Path | What |
|---|---|
| `include/cerebrasstablehlo/Dialect/StablehloImport/` | StableHLO import dialect (parses generically; no OpenXLA C++ link) |
| `lib/Dialect/StablehloImport/IR/` | Dialect initialization |
| `lib/Dialect/StablehloImport/Transforms/` | `--stablehlo-to-fabric` pass (S2+) and pattern matchers (S3) |
| `lib/PJRT/` | PJRT plugin (`libPJRTCerebrasStableHLO.so`); ports MetalHLO's PJRTMetalHLO/ to C++ |
| `tools/cerebrasstablehlo-opt/` | The MLIR opt driver (parse Fabric + stablehlo, run passes) |
| `python/jax_plugins/cerebrasstablehlo/` | JAX entry point + VHLO bytecode → MLIR text helper |
| `third_party/` | Vendored `pjrt_c_api.h` (from OpenXLA) |
| `examples/` | `s0_identity`, `s1_elementwise`, `s2_mlp`, `s3_transformer` |
| `test/` | lit suite + JAX parity tests |

## Building

Out-of-tree MLIR; needs Homebrew LLVM/MLIR 22 (same as CerebrasHLO).
CerebrasHLO must be on disk; default location is `../CerebrasHLO`.

```sh
cmake -G Ninja -B build \
  -DMLIR_DIR=/opt/homebrew/opt/llvm/lib/cmake/mlir \
  -DLLVM_DIR=/opt/homebrew/opt/llvm/lib/cmake/llvm
cmake --build build
```

To consume the JAX plugin from a venv:

```sh
pip install -e python/
# JAX's plugin discovery finds the entry_point in pyproject.toml.
python -c "import jax; print(jax.devices('cerebrasstablehlo'))"
```

The PJRT plugin shells out to `cs_python` (the SDK wrapper) for compile+run,
so the WSE simulator path runs inside the `cs_sdk` Lima VM (same model as
CerebrasHLO examples).

## See also

- `DESIGN.md` — architecture, decisions, phased roadmap
- `SCOPING.md` — initial investigation, reusability inventory, MetalHLO mapping
- `../CerebrasHLO/DESIGN.md` — the Fabric dialect, kernel library, runtime
  (everything CerebrasStableHLO consumes)
