# CerebrasStableHLO

**JAX, [tlaloc](https://github.com/pedronahum/tlaloc) and other PJRT clients
on the Cerebras Wafer-Scale Engine.** A PJRT
plugin (`libPJRTCerebrasStableHLO.dylib`) that takes StableHLO, lowers it to
the Fabric dialect of the sibling [CerebrasHLO](https://github.com/pedronahum/CerebrasHLO)
compiler, emits CSL, compiles it with `cslc` and runs it on the WSE
simulator.

```python
import jax, jax.numpy as jnp

@jax.jit
def mlp(x, w1, w2):
    return jax.nn.relu(x @ w1) @ w2

dev = jax.devices("cerebrasstablehlo")[0]
x  = jax.device_put(jnp.ones((4, 8)), dev)
w1 = jax.device_put(jnp.full((8, 16), 0.1), dev)
w2 = jax.device_put(jnp.full((16, 4), 0.2), dev)
print(mlp(x, w1, w2))   # on the wafer simulator with CEREBRASSTABLEHLO_BACKEND=simulator
```

Sibling repositories:
- `../CerebrasHLO`: the Fabric dialect, placement and routing, the CSL
  emitter and graph composer, the kernel library, and the `cslc` /
  SdkRuntime runtime. It is built as a CMake subproject.
- `../MetalHLO`: the same idea for Apple GPUs; the PJRT layer and the JAX
  entry point started as ports of it.

## Which repository do I need?

| You want to… | Use |
|---|---|
| Run a JAX program, or a [tlaloc](https://github.com/pedronahum/tlaloc) model, on the WSE simulator | **CerebrasStableHLO**: install its PJRT plugin and pick the `cerebrasstablehlo` device. You never write CSL or Fabric IR. |
| Add support for a StableHLO op, a data type, or a program that is too big today | **CerebrasStableHLO**: its importer (`--stablehlo-to-fabric`) decides how StableHLO maps onto the wafer. |
| Add or tune a hand-written CSL kernel, change routing, placement or the composers, or work on the `cslc` / simulator runtime | **CerebrasHLO**: the compiler and runtime underneath. |
| Write a wafer program directly in the Fabric dialect | **CerebrasHLO**: its examples start from Fabric IR. |

CerebrasStableHLO is the front door and CerebrasHLO is the engine. To run
anything through CerebrasStableHLO you need both, checked out side by side
(`CerebrasStableHLO/` and `CerebrasHLO/` in the same parent directory):
CerebrasStableHLO builds CerebrasHLO as part of its own build. CerebrasHLO
builds and runs on its own, but has no JAX or StableHLO front end.

## Status

All phases of DESIGN.md §6 (S0–S4) are done. Since then the work has been
driven by [tlaloc](https://github.com/pedronahum/tlaloc)'s device suite (see
below). The JAX and Flax rows were measured when those phases closed; the
tlaloc rows are from October 2026.

| | Result |
|---|---|
| JAX forward programs (`test/pjrt_jax_simulator_test.py` and friends) | 31 / 31 on the simulator |
| `jax.grad` (RMSNorm, MLP and others) | 10 / 10 on the simulator |
| Flax probe (Linen and NNX: Dense, MLP, LayerNorm, RMSNorm, MHA, a tiny transformer block) | 9 / 9 |
| Tiny GPT (2 layers) | end-to-end on the simulator |
| tlaloc corpus (281 StableHLO programs) accepted by the importer | 270 (277 with `CEREBRASSTABLEHLO_PE_MEMORY_CHECK=link`) |
| tlaloc device suite on the simulator | 134 pass, 68 skip, 11 fail at the last full run; since then GatedDeltaOps (4 / 4) and BlockwisePagedAttention (4 pass, 1 skip) pass, which leaves MoeExperts, Qwen35MoeParity and CausalLmTraining |
| Simulator time, tlaloc Linalg / BoundedTraining / Vmap (KNOWN_ISSUES §5) | 842 / 828 / 2232 s before the speed work; 191 / 209 / 428 s on a cold cache with `prewarm.sh`, 70 / 160 / 353 s warm |
| lit | 31 / 31 |

Every failure is a typed compile error naming the op or the limit; none
measured so far is a wrong result. The open problems, with evidence and
next steps, are in [KNOWN_ISSUES.md](KNOWN_ISSUES.md); what is supported,
op by op and type by type, is in [COVERAGE.md](COVERAGE.md).

## tlaloc on the wafer

[tlaloc](https://github.com/pedronahum/tlaloc) (compile-time automatic
differentiation and GPU serving for Kotlin) runs on the Cerebras WSE through
this plugin: `PjrtTarget.Cerebras` in its `runtime-pjrt` module, on tlaloc's
`main` branch. tlaloc finds the plugin in a CerebrasStableHLO checkout next
to its own (or through `CEREBRASSTABLEHLO_PLUGIN_PATH`); its
[GETTING_STARTED](https://github.com/pedronahum/tlaloc/blob/main/docs/GETTING_STARTED.md)
describes the lane and the platform rules its test suite knows about
(f64 computed in f32, bf16 rounded at every narrowing, no dispatch-rate
checks on the simulator).

Run one tlaloc device test class on the simulator, from the tlaloc checkout:

```sh
CEREBRASSTABLEHLO_BACKEND=simulator TLALOC_TEST_PJRT_TARGET=cerebras \
  ./gradlew :runtime-pjrt:jvmTest --tests "io.tlaloc.runtime.pjrt.PjrtCerebrasSmokeTest"
```

Most of what the generic lowering and SPMD groups cover was built for
tlaloc's programs: the importer went from 7 to 271 of the 281 StableHLO
programs tlaloc's suite produces. `tools/tlaloc_lane/` holds the scripts
that measure it (`coverage.sh` for the corpus, `sim_classes.sh` for test
classes on the simulator, `regress.sh` for both), and
[KNOWN_ISSUES.md](KNOWN_ISSUES.md) tracks what is left. tlaloc runs on
Apple GPUs the same way through [MetalHLO](https://github.com/pedronahum/MetalHLO).

## How it works

```
JAX / PJRT client
  │  StableHLO (VHLO portable artifact)
  ▼
PJRT plugin ── bytecode → MLIR text (JAX's own deserializer)
  │
  ▼
--stablehlo-to-fabric
  ├─ pattern lowering: gemm, norms, GELU, softmax, attention, SwiGLU, … → CerebrasHLO kernels
  └─ generic lowering: everything else → per-result CSL regions;
     a result too big for one PE runs on an SPMD group of up to 384 PEs
  ▼
CerebrasHLO: placement, routes, colors, CSL emit → cslc (Lima VM) → WSE simulator
```

- **Pattern lowering** (DESIGN.md §3.1–3.2): matchers recognise the long
  chains JAX emits for RMSNorm, LayerNorm, GELU, softmax, scaled-dot-product
  attention and SwiGLU, plus batched `dot_general`, and map each to one
  hand-written CerebrasHLO kernel.
- **Generic lowering** (§3.4): every other program becomes straight-line
  CSL, one PE per result. It covers the long tail: integer, boolean and
  narrow float types (f64 is computed in f32), compare / select, gather /
  scatter / dynamic slices, while / if / case, sort, cholesky,
  triangular_solve, convolution, reduce_window, RNG and the chlo special
  functions.
- **SPMD groups** (§3.5): a result whose PE would not fit the 48 KB of PE
  memory runs on a group of PEs, each holding a block of every large value.
  Data moves through rotations, streamed dot operands, window pulls for
  runtime-indexed gathers and owner writes for scatters. Programs that fit
  one PE compile exactly as before.
- **`CEREBRASSTABLEHLO_LOWERING`** picks `auto` (default: patterns first,
  generic otherwise), `patterns` or `generic`.

## Execution modes

| `CEREBRASSTABLEHLO_BACKEND` | What runs |
|---|---|
| unset (default) | A host interpreter of the StableHLO program, on the CPU. Fast; used for PJRT conformance and as a reference. |
| `simulator` | The full chain: translate → CSL → `cslc` → WSE simulator, inside the `cs_sdk` Lima VM. Compile results are cached. |

Other useful variables: `CEREBRASSTABLEHLO_FABRIC_DIMS=W,H` (fabric size,
default `32,12`), `CEREBRASSTABLEHLO_PE_MEMORY_CHECK=link` (leave borderline
PE fits to `cslc`'s link), `CEREBRASSTABLEHLO_GENERIC_DUMP=<file>` (write
the generated CSL), `CEREBRASSTABLEHLO_PLUGIN_PATH` (plugin location for
the JAX entry point).

Simulator speed (KNOWN_ISSUES §5): compiled artifacts are kept by content
in `build/cslc_cache` (`CEREBRASSTABLEHLO_CSLC_CACHE=<dir>` or `off`), so
the same CSL is compiled once per machine; an execute of the same artifact
on the same inputs reuses its outputs (`CEREBRASSTABLEHLO_EXEC_MEMO=run`,
the default, within a process; `disk` across runs; `off`). The simulator
gets one worker thread on small fabrics (`CEREBRASSTABLEHLO_SIMFAB_THREADS=
auto|default|<n>`). `tools/sim_server.sh start` starts a long-lived runner
in the VM; with `CEREBRASSTABLEHLO_SIM_SERVER=47110` each execute goes to
it instead of starting `limactl`, Apptainer, Python and the SDK (0.85 s →
0.08 s per execute). Each run works in its own directory with its own
copy of the artifact's `generated/`; runs through the server go in
parallel, while runs through `limactl` keep the machine-wide lock
(Rosetta trips on `cs_python` processes started at once;
`CEREBRASSTABLEHLO_SIMULATOR_LOCK=0` drops it).

## Requirements

- macOS on Apple silicon, Homebrew LLVM / MLIR 22 (the same toolchain as
  CerebrasHLO).
- CerebrasHLO checked out next to this repository (`../CerebrasHLO`).
- For the simulator: the Cerebras SDK 2.10.0 in a Lima VM named `cs_sdk`
  (see `../CerebrasHLO/DESIGN.md` §8). The plugin calls `cs_python` there.
- For JAX: Python 3.10+ with `jax` and `jaxlib`.

## Building

```sh
cmake -G Ninja -B build \
  -DMLIR_DIR=/opt/homebrew/opt/llvm/lib/cmake/mlir \
  -DLLVM_DIR=/opt/homebrew/opt/llvm/lib/cmake/llvm
cmake --build build
```

The plugin lands in `build/lib/PJRT/libPJRTCerebrasStableHLO.dylib`.

To use it from JAX:

```sh
pip install -e python/          # registers the jax_plugins entry point
python -c "import jax; print(jax.devices('cerebrasstablehlo'))"
CEREBRASSTABLEHLO_BACKEND=simulator python my_program.py
```

## Testing

```sh
cmake --build build --target check-cerebrasstablehlo   # lit suite
python test/pjrt_smoke_test.py                         # host interpreter
CEREBRASSTABLEHLO_BACKEND=simulator python test/pjrt_jax_simulator_test.py
```

`test/*_simulator_test.py` compare the simulator against XLA:CPU, one area
each (indexing, control flow, linalg, element types, SPMD groups, …).
`test/stablehlo_text_compare.py <file>` runs any StableHLO text on both.
`tools/tlaloc_lane/` measures tlaloc's corpus coverage and runs its device
suite on the simulator; `tools/pe_size/` measures and checks the PE memory
bounds the importer uses.

## Layout

| Path | What |
|---|---|
| `lib/Dialect/StablehloImport/Transforms/` | `--stablehlo-to-fabric`: pattern matchers (`StablehloToFabric.cpp`), generic lowering and SPMD groups (`GenericLowering.cpp`) |
| `include/cerebrasstablehlo/Dialect/StablehloImport/` | A minimal dialect that parses StableHLO text without linking OpenXLA |
| `lib/PJRT/` | The PJRT plugin: client, buffers, compile / execute, host interpreter, simulator backend |
| `tools/cerebrasstablehlo-opt/`, `tools/cerebrasstablehlo-translate/` | MLIR driver; StableHLO → CSL artifact |
| `tools/pe_size/`, `tools/tlaloc_lane/` | PE memory calibration; tlaloc measurement scripts |
| `python/jax_plugins/cerebrasstablehlo/` | JAX entry point, bytecode → text helper, simulator runner |
| `third_party/` | Vendored `pjrt_c_api.h` (OpenXLA) |
| `test/` | lit suite, PJRT and JAX tests, simulator-vs-XLA:CPU tests |

## Documents

- [DESIGN.md](DESIGN.md): architecture and decisions (C1–C7), the lowerings
  (§3), SPMD groups (§3.5), the PJRT plugin (§4).
- [COVERAGE.md](COVERAGE.md): what is supported.
- [KNOWN_ISSUES.md](KNOWN_ISSUES.md): what is not yet, and how to measure it.
- [ROADMAP.md](ROADMAP.md): the plan to make Cerebras a first-class tlaloc target.
- [SCOPING.md](SCOPING.md): the initial investigation.
