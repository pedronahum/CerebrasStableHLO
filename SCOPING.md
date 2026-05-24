# CerebrasStableHLO — Scoping & Investigation

**Status:** Initial investigation, 2026-05-22
**Sibling repos:** `/Users/pedro/programming/CerebrasHLO/` (Xern MLIR frontend, P0–P5 + composer landed) · `/Users/pedro/programming/MetalHLO/` (StableHLO → Apple Metal, the precedent we mirror)

---

## 1. What this project is

CerebrasStableHLO is the **StableHLO + PJRT front door** to the Cerebras Wafer-Scale Engine. The goal is JAX compatibility: a `jax_plugins.cerebrasstablehlo` entry point that registers a PJRT plugin, takes StableHLO bytecode from JAX, and runs it on the WSE via the existing CerebrasHLO Fabric→CSL→SdkRuntime tower.

This is **the work CerebrasHLO Decision D4 explicitly deferred** (DESIGN.md §0):

> | D4 | StableHLO + PJRT front door | **Out of scope for v1.** Revisit only after the Xern MLIR path runs a real model on hardware | Deferred v0.2 |

With CerebrasHLO at P0–P4 + composer (B) green on the simulator, D4 is the natural next workstream. CerebrasStableHLO is the home for it.

---

## 2. Reusability inventory (the punch line)

| Component | Reusable from CerebrasHLO? | Notes |
|---|---|---|
| Fabric dialect (types, ops, attrs, verifier) | ✅ verbatim | `include/cerebrashlo/Dialect/Fabric/`, `lib/Dialect/Fabric/` — frontend-agnostic by design (D8) |
| Placement / route insertion / color allocation / scheduling passes | ✅ verbatim | `lib/Dialect/Fabric/Transforms/` |
| CSL emitter + composer (linear / fan-out / fan-in / residual / generic graph) | ✅ verbatim | `lib/Emit/`, `tools/cerebras-hlo-translate/` |
| Spatial CSL kernel library (`@gemm`, `@rmsnorm`, `@attention`, `@flash_attention`, `@gelu`, `@add`, `@swiglu`, `@layernorm`) | ✅ verbatim | `kernels/` |
| `cslc` driver + Lima-VM detection + P&R cache | ✅ verbatim | `runtime/cerebrashlo/` |
| SdkRuntime wrapper (host↔fabric memcpy, RPC, output collect) | ✅ verbatim | `runtime/cerebrashlo/` |
| `--xern-to-fabric` pass + `XernImport`/`SdyImport`/`XatImport` dialects | ❌ Xern-specific | Reference design for the new `--stablehlo-to-fabric` pass |
| **StableHLO importer + `--stablehlo-to-fabric` pass** | ⬜ **new work** | The hard part — see §4 |
| **PJRT plugin layer** | ⬜ **new work** | Mirror MetalHLO's `PJRTMetalHLO/` shape |
| **JAX plugin entry point** | ⬜ **new work, but ~tiny** | Mirror MetalHLO's `python/jax_plugins/metalhlo/__init__.py` (a few dozen lines) |

**Bottom line:** the Fabric→CSL→WSE tower (the bulk of CerebrasHLO and the part that took P0–P4) is reusable as-is. Net new work is the StableHLO importer and the PJRT plugin.

---

## 3. Architectural option — repo layout

| Option | Sketch | Pros | Cons |
|---|---|---|---|
| **A. New importer inside CerebrasHLO; CerebrasStableHLO is just the PJRT tool** | Add `lib/Dialect/StablehloImport/` + `--stablehlo-to-fabric` to CerebrasHLO; this repo holds the PJRT plugin + JAX entry point + tests | Single artifact cache, single CI, shared kernels/composer evolve in lockstep; the existing `{Xern,Sdy,Xat}Import` template makes adding a 4th importer trivial | Mixes two frontends in CerebrasHLO; D4 was deliberately deferred and putting it back in-tree dilutes that boundary |
| **B. Sibling repo depending on CerebrasHLO as a CMake subproject** | StableHLO importer + PJRT plugin live entirely in this repo; CerebrasHLO is consumed as a library (kernels, emitter, Fabric passes) | Clean boundary, matches MetalHLO-sibling-of-XLA pattern; CerebrasHLO stays Xern-focused; can be versioned/released independently | Two builds to keep in sync; kernel/composer improvements need a cross-repo workflow |

**Tentative recommendation: B.** The investigator's analysis of `CMakeLists.txt` says it would technically be easier to drop a fourth importer into CerebrasHLO, but the *design intent* of D4 ("revisit only after Xern path runs on hardware") favors keeping CerebrasHLO unmuddied. CerebrasStableHLO as a sibling that consumes CerebrasHLO's libraries mirrors the MetalHLO/XLA relationship and matches the existing naming convention (CerebrasHLO + MetalHLO are already siblings).

This is a real decision to ratify before any code is written. **Open question for the user.**

---

## 4. The hard part — what a StableHLO importer must reconstruct that Xern hands you for free

The CerebrasHLO Xern importer leans on semantics StableHLO does not carry. Each gap is a real piece of work for the new importer:

| Information Xern MLIR carries | StableHLO has? | What we need to do |
|---|---|---|
| Named tensor indices (`!xern.tensor<[("M",2),("N",512),...]>`) — enable shape-polymorphic kernels | No (positional shapes only) | Either accept positional shapes only (lose polymorphism) or invent an attribute-side channel |
| `xat.attention` / `xat.fused_attention` as a *single op* | No — always decomposed into `dot_general + softmax + dot_general` | Pattern-match the triple to dispatch the `@attention` / `@flash_attention` kernel; brittle to JAX-side rewrites — needs a robust matcher |
| Norm ops with `epsilon`, fused matmul with `activation_kind`, batched-heads attribute | No equivalents | Pattern-match → synthesize kernel selection |
| SDY sharding (`sdy.mesh`, `#sdy.sharding`) → classified into data-parallel vs. tensor-parallel intent | No | StableHLO bytecode from `jit` is single-device by default; for now assume single-device (matches MetalHLO's posture) |
| `xern.call` kernel composition (e.g. `megatron_ffn → column_parallel/row_parallel`) | StableHLO `func.call` exists but carries no spatial semantics | Decision: inline everything at the importer, or recognize structured patterns |
| Forward + backward in one graph (XERN's autodiff bakes both in) | JAX runs `grad` *before* lowering — only forward StableHLO reaches us | **Actually a simplification** — matches MetalHLO's "autodiff is JAX's problem" posture |

**Net effect on §6 (kernel selection):** Xern dispatches by op identity. StableHLO must dispatch by **pattern**. The hard kernels are attention and norms. The easy ones (`dot_general → @gemm`, elementwise → per-PE) are straightforward.

---

## 5. The MetalHLO precedent — what to mirror, what won't transfer

MetalHLO at `/Users/pedro/programming/MetalHLO/` is ~85K LOC of Swift. The shape that maps to CerebrasStableHLO:

**Mirror:**
- **PJRT plugin layer.** `Sources/PJRTMetalHLO/` is ~4K LOC and exposes Client/Device/Buffer/Executable/compile/execute. Uses OpenXLA's `pjrt_c_api.h` as-is, defines opaque types for plugin-side handles. CerebrasStableHLO's PJRT layer is the same shape.
- **StableHLO bytecode ingestion path.** MetalHLO uses a Python subprocess that calls JAX's own `_stablehlo.deserialize_portable_artifact()` to turn VHLO bytecode into MLIR text the importer can parse. Same trick will work here — avoids vendoring stablehlo deserialization C++.
- **JAX plugin entry point.** `python/jax_plugins/metalhlo/__init__.py` is ~50 LOC: `jax._src.xla_bridge.register_plugin(priority=500)` + dylib discovery (install dir → build dir → `$METALHLO_PLUGIN_PATH`). One-to-one translation.
- **Single-device posture.** MetalHLO declares one device and ignores `pjit`/`shard_map`. CerebrasStableHLO does the same for v1 (the wafer presents as one device; CerebrasHLO already handles within-wafer spatial distribution).
- **Test surface shape.** MetalHLO has ~130 tests across primitive coverage, dtype matrix, Flax-layer matrix, end-to-end models (ResNet18 on CIFAR-10, atomic GPT). Same outline scales down to "what runs on the simulator" for v1.

**Does NOT transfer:**
- MetalHLO's **5-phase optimizer** (Simplification → Canonicalization → Fusion → Layout → Scheduling, with `CostModel.swift` and `ProfitabilityGuard.swift`). CerebrasHLO already has its own version of this *inside* the Fabric pipeline (placement → route insertion → color allocation → composer scheduling). The StableHLO importer feeds Fabric and stops; it does **not** re-implement the Metal-style fusion stack.
- **MPSGraph fallback.** MetalHLO lowers a long tail of ops through Apple's MPSGraph as a backstop. There is no equivalent on Cerebras — every op must land on a CSL kernel (or the per-PE generic fallback in Fabric). Coverage gaps in the kernel library become coverage gaps for the JAX surface.
- **Heterogeneous CPU/GPU/ANE partitioning** (`Sources/HeterogeneousFusion/`, ~8K LOC). Wafer is one device.
- **Autodiff thinking.** MetalHLO doesn't do autodiff and neither do we; JAX runs `grad` first, we receive forward StableHLO.

---

## 6. Concrete v1 phasing (strawman, to be ratified)

| Phase | Goal | Exit |
|---|---|---|
| **S0** | Repo skeleton, decide repo-layout option (A vs B), wire build against CerebrasHLO libraries, "hello PJRT" (the plugin loads in JAX, enumerates one device, runs the identity function) | `jax.jit(lambda x: x)` on the Cerebras device round-trips through PJRT + Fabric + SdkRuntime on a 1×1 PE on the simulator |
| **S1** | StableHLO primitives via per-PE generic fallback (no kernel patterns yet) — `add`, `mul`, `select`, `broadcast`, `reshape`, small `dot_general` | A handful of small jitted JAX functions return numerically correct results vs. JAX CPU |
| **S2** | First pattern — `dot_general → @gemm`. Wire layout/shape inference end-to-end | An MLP `Dense → relu → Dense` runs on the simulator with parity |
| **S3** | Attention pattern matching (`dot_general → softmax → dot_general` → `@attention` / `@flash_attention`). Norms (`@rmsnorm`, `@layernorm`). GELU | A small transformer block (1 layer, tiny dims) runs end-to-end |
| **S4** | Coverage push to match the MetalHLO primitive surface (subset that can be expressed by current kernels + generic fallback). Test parity vs. JAX CPU | Coverage matrix documented; known gaps explicit |

S0 alone is meaningful — it proves the PJRT-to-Fabric-to-WSE plumbing end-to-end with a trivial program, before any pattern-matching work. Mirrors CerebrasHLO's P0 ("runtime-first" gate).

---

## 7. Open questions for the user

1. **Repo layout (A vs B in §3).** Sibling repo consuming CerebrasHLO as a CMake subproject, or alternative importer inside CerebrasHLO? My lean is B; the existing template would make A slightly cheaper if minimizing code is the goal.
2. **Implementation language.** CerebrasHLO is C++/MLIR. PJRT can be C++ (matching CerebrasHLO) or Rust/another language (PJRT is a C ABI). Match CerebrasHLO?
3. **What's the v1 target workload?** "A small transformer block runs end-to-end on the simulator" matches CerebrasHLO P1 + composer. A more ambitious target (a tiny model trained one step with `jax.grad`) would expose more surface area but is a bigger bite.
4. **Kernel-coverage philosophy.** Refuse-to-compile (loudly) on patterns we don't have a kernel for, vs. silent fallthrough to the generic per-PE path? CerebrasHLO's P4 "color exhaustion is a typed, source-mapped error" suggests the former is the house style.
