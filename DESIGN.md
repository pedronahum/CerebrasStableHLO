# CerebrasStableHLO — Design Document

**Status:** S0–S4 done; generic lowering and SPMD groups (§3.4, §3.5) since. README.md has the measured status.
**Last updated:** 2026-12-25
**Repository:** `/Users/pedro/programming/CerebrasStableHLO` (standalone, sibling to `CerebrasHLO/` and `MetalHLO/`)

CerebrasStableHLO is the **StableHLO + PJRT front door** to the Cerebras Wafer-Scale Engine. It registers as a JAX plugin (`jax_plugins.cerebrasstablehlo`), receives StableHLO bytecode from `jax.jit`, lowers it to the existing CerebrasHLO Fabric dialect, and runs it on the WSE via CerebrasHLO's CSL emitter + cslc driver + SdkRuntime wrapper.

It is **the work that CerebrasHLO Decision D4 deferred** out of v1 (CerebrasHLO/DESIGN.md §0). With CerebrasHLO at P0–P4 + composer green on the simulator, that deferral is satisfied and the work begins here as a sibling repo rather than folded back in-tree.

See `SCOPING.md` for the initial investigation that informed these decisions.

---

## 0. Decision log

| # | Decision | Choice | Status |
|---|----------|--------|--------|
| C1 | Repo layout | **Sibling repo** consuming CerebrasHLO via `add_subdirectory(../CerebrasHLO EXCLUDE_FROM_ALL)`; not a second importer in-tree | Ratified 2026-05-22 |
| C2 | v1 target workload | **Small transformer block on the WSE simulator**, end-to-end from `jax.jit` (forward only — autodiff is JAX's problem, matching MetalHLO) | Ratified 2026-05-22 |
| C3 | Coverage philosophy | **Loud-fail** on unsupported StableHLO ops at compile time, with source-mapped diagnostics. The generic per-PE lowering (§3.4) is the supported fallback for ops it covers (elementwise, reduce, sort, convolution, gather/scatter, control flow, linalg — see COVERAGE.md); ops it does not cover are typed errors. The pattern lowering (§3.1–3.2) is an optimization over the generic path, not a gate: `auto` mode tries patterns first and falls back to generic without failing. | Ratified 2026-05-22; clarified 2026-12-25 |
| C4 | Implementation language | **C++/MLIR** for the importer + PJRT plugin (matches CerebrasHLO); Python for the JAX entry point and the bytecode→text helper (matches MetalHLO) | Implied by C1 |
| C5 | StableHLO ingestion | **VHLO portable artifact in → MLIR text** via a Python subprocess that calls JAX's own `_stablehlo.deserialize_portable_artifact()` (matches MetalHLO `bytecode_to_text.py`) | From MetalHLO precedent |
| C6 | Sharding | **Single device for v1.** The wafer presents as one PJRT device; CerebrasHLO already handles within-wafer spatial distribution. Multi-device sharding semantics (`pjit`/`shard_map` with non-trivial mesh) are not supported in v1 — sharding annotations are stripped and programs lower as single-device (matches MetalHLO posture) | Matches MetalHLO |
| C7 | Build | Out-of-tree MLIR (Homebrew LLVM 22) — same toolchain as CerebrasHLO so `add_subdirectory` is ABI-clean | Inherited from CerebrasHLO |

---

## 1. Architecture

```
   JAX program
       │  jax.jit(...) → VHLO bytecode (StableHLO portable artifact)
       ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │  PJRT plugin  (libPJRTCerebrasStableHLO.dylib)                    │
  │  Client / Device / Buffer / Executable / Compile / Execute         │
  └─────────────────────────┬───────────────────────────────────────┘
                            ▼
       bytecode → MLIR text  (Python subprocess, JAX's own deserializer; C5)
                            ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │  CerebrasStableHLO compiler                                       │
  │  ├─ StablehloImport dialect    (mirrors XernImport — allowUnknown) │
  │  └─ --stablehlo-to-fabric pass (pattern matchers — §3)             │
  └─────────────────────────┬───────────────────────────────────────┘
                            ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │  CerebrasHLO (consumed as a sibling library; C1)                  │
  │  Fabric IR → placement → routes → colors → schedule → CSL emit     │
  │  cslc driver (Lima VM) → WSE artifact → SdkRuntime                 │
  └─────────────────────────┬───────────────────────────────────────┘
                            ▼
                 host outputs back to JAX
```

**What CerebrasStableHLO owns:**

- The PJRT plugin (`lib/PJRT/`, exposes `GetPjrtApi`).
- The StablehloImport dialect (`include/cerebrasstablehlo/Dialect/StablehloImport/IR/`, `lib/Dialect/StablehloImport/IR/`). A minimal MLIR dialect that exists only to *parse* StableHLO text — `allowUnknownOperations()`, plus any types we need to round-trip. We do **not** link OpenXLA's stablehlo C++ libraries.
- The `--stablehlo-to-fabric` pass (`lib/Dialect/StablehloImport/Transforms/`). Walks the imported StableHLO module by op name and synthesizes Fabric IR. Pattern matchers for attention, norms, etc. (§3).
- The `cerebrasstablehlo-opt` tool — registers Fabric + StablehloImport, calls into CerebrasHLO's Fabric passes (mirrors CerebrasHLO's `cerebras-hlo-opt`).
- The JAX plugin entry (`python/jax_plugins/cerebrasstablehlo/`) and pyproject entry_point.
- A loud-fail diagnostic surface: any StableHLO op the generic lowering does not cover fails compilation with a source-mapped error (C3).

**What CerebrasStableHLO consumes from CerebrasHLO (verbatim):**

- `CerebrasHLOFabric` — the Fabric dialect (types, ops, attrs, verifier).
- `CerebrasHLOFabricTransforms` — placement, route insertion, color allocation, scheduling.
- `CerebrasHLOEmit` — the CSL emitter and the composer (linear / fan-out / fan-in / residual / generic graph).
- The kernel library under `CerebrasHLO/kernels/` (referenced by `fabric.kernel_decl` symbols).
- `runtime/cerebrashlo/` — the `cslc` driver (with Lima VM detection and P&R cache) and the SdkRuntime wrapper. Imported as a Python package by the PJRT plugin's execute path, or invoked as a subprocess.

---

## 2. The StablehloImport dialect

Mirrors `CerebrasHLO/include/cerebrashlo/Dialect/XernImport/IR/`. The pattern there:

```
XernImport.td   ←  dialect decl + types + attrs (tablegen)
XernImport.h    ←  generated includes
XernImportDialect.cpp  ←  initialize() with addTypes/addAttributes/allowUnknownOperations()
```

For StablehloImport, the dialect is simpler than XernImport because StableHLO's text form uses the `builtin.tensor` type — we do not need to re-define a tensor type. We do need a dialect handle so `stablehlo.add`, `stablehlo.dot_general`, etc. parse generically. The dialect's `initialize()` calls `allowUnknownOperations()` and that is essentially it.

The `bytecode_to_text.py` helper (mirrored from MetalHLO) strips JAX-specific annotations (`jax.public`, `sdy.sharding`, `precision_config`, …) and rewrites a handful of pretty-form / generic-form mismatches before handing the text to our parser. Most of those rewrites carry over wholesale; we will rev them as we hit new JAX outputs.

---

## 3. The `--stablehlo-to-fabric` pass (the hard part)

The Xern importer in CerebrasHLO works because Xern MLIR carries semantic structure (named indices, attention as a single op, sharding intent, kernel composition metadata). StableHLO carries none of that — it is a *decomposed* IR. So `--stablehlo-to-fabric` is fundamentally a **pattern matcher** that re-recognizes structure JAX threw away.

### 3.1 Op-by-op direct mapping (the easy part)

| StableHLO | Fabric | Notes |
|---|---|---|
| `stablehlo.dot_general` (2D × 2D, contracting dim 1×0) | `fabric.kernel @gemm` | The bread-and-butter case |
| Elementwise `add`, `multiply`, `subtract`, `negate`, `exp`, `log`, `sqrt`, `tanh`, `rsqrt`, `compare`, `select` | per-PE generic kernel | The only path that *isn't* a hand-tuned kernel |
| `stablehlo.broadcast_in_dim`, `stablehlo.reshape`, `stablehlo.transpose`, `stablehlo.slice` | encoded into the consuming kernel's layout, or a `fabric.redist` | Layout-only when possible |
| `stablehlo.reduce` with sum/max/min over an axis | `fabric.kernel @reduce` (new template if not present) | |
| `stablehlo.convert` (dtype cast) | layout note + bridge in §3.4 precision policy | f32/f16/bf16 only for v1 |

### 3.2 Pattern matchers (the load-bearing part)

| Pattern (in StableHLO) | Maps to | Detection |
|---|---|---|
| `dot_general → softmax → dot_general` (with optional scale + mask) | `fabric.kernel @attention` or `@flash_attention` | Match Q·Kᵀ, then a `reduce`+`exp`+normalize chain (the StableHLO lowering of softmax), then a final dot_general |
| `mul·rsqrt(reduce(square) + ε)` chain | `fabric.kernel @rmsnorm` | StableHLO doesn't have an rmsnorm op — the JAX lowering is the canonical decomposition |
| Standard layernorm decomposition (mean, var, normalize, scale-shift) | `fabric.kernel @layernorm` | |
| Exact GELU expansion (erf-based or tanh approximation) | `fabric.kernel @gelu` | Two variants — match both |
| SwiGLU (`silu(x · W_gate) · (x · W_up)`) | `fabric.kernel @swiglu` | Pattern over two `dot_general`s + a `silu` |

These patterns are brittle to JAX-side rewrites (e.g. fp16 promotions that change the cast placement). The matcher should be tolerant — e.g. ignore `stablehlo.convert` nodes when matching the structural shape. A close-but-not-matching attention shape falls back to the generic lowering (correct but slower than the hand-tuned kernel); ops the generic lowering does not cover are typed errors (C3).

### 3.4 The generic lowering (per-result CSL regions)

The pattern lowering (§3.1–3.2) only accepts programs it can tile out of
hand-written CerebrasHLO kernels. Everything it rejects — scalars, integer
and boolean tensors, compare/select, iota, reductions over arbitrary axes,
the long tail of elementwise math — goes to a second lowering
(`lib/Dialect/StablehloImport/Transforms/GenericLowering.cpp`):

- **One PE per function result.** The PE recomputes the result's whole
  dependence cone from the host inputs; there are no routes between them.
  (A result that does not fit one PE runs on a group of PEs, §3.5.)
- **Straight-line CSL.** Each StableHLO op becomes a loop nest over flat
  row-major buffers in the PE's SRAM (rank-0 tensors are one element). The
  code reaches CerebrasHLO as `fabric.kernel @fused` with two string
  attributes, `csl_decls` and `csl_body`; the graph composer splices them
  into pe.csl, resolving `@@PE@@` / `@@IN<k>@@` / `@@OUT@@`. Scalar helpers
  with the exact StableHLO edge-case semantics (NaN-propagating min/max,
  tanh, atan2, expm1, log1p, fmod, the saturating f32→i32 convert, integer
  division by zero, out-of-range shifts) are emitted once from the
  program's `csl_prelude`. `sine` / `cosine` / `tan` reduce arguments of
  magnitude 1024 and up themselves (Payne–Hanek with a 96-bit window of
  2/π): the PE's `sin` / `cos` return garbage (±1e32, ±inf) from about 1e5
  on.
- **Device dtypes.** f32 and i32 as 32-bit words, i64 as 64-bit CSL words
  (two 32-bit words per element on the host side and in the composer's
  buffers, read through an `[*]i64` pointer); i1 as 0/1 words. The
  host-visible dtype and shape of every argument and result ride on the
  program (`jax_inputs` / `jax_outputs` → `jax_meta.json`); the plugin packs
  and unpacks booleans and reports the real shapes.
- **f64 on the wafer is computed in f32.** The PE has no double-precision
  arithmetic, so an f64 tensor lives on the device as f32 words — the same
  platform rule MetalHLO applies on Metal. The plugin advertises f64
  buffers (`jax_meta.json` dtype `f64`), narrows each f64 argument to the
  nearest f32 before the run and widens each f64 result afterwards; `convert`
  between f32 and f64 is the identity on the device. Results therefore
  carry f32 precision (relative error around 1e-7 per operation, more
  through a factorization), and a value outside the f32 range overflows to
  ±inf or underflows to zero as it is narrowed. An f64 *constant* is
  checked at import time instead: one that would become infinite or zero
  in f32 (say `1e300` or `1e-300`) is a typed error rather than a changed
  program, as is a `bitcast_convert` from or to f64 (its bits are not on
  the device). `CEREBRASSTABLEHLO_F64=error` turns the rule off, making f64
  a typed error like any other unsupported element type. tlaloc's device
  suite knows the rule as `TestBackend.f64IsDouble = false` on Cerebras
  (as on Metal): checks that need double precision skip by name and the
  f64 tolerances relax to f32 level.
- **Constants.** Splats become scalar locals (CSL `var`s, so cslc never
  folds constant-only integer arithmetic at comptime — StableHLO integers
  wrap, cslc's comptime overflow is an error); any other dense constant is
  hoisted into a captured host input, loaded only on the PEs that read it.
- **Memory.** Buffers are reused by liveness and sized per tile
  (`[if (pe_id == k) N else 1]`). An elementwise op updates in place when
  an operand dies at it: a pool buffer, or a host input (argument or
  captured constant; the host refills the inputs before every run) whose
  array no live value shares — except a dense constant inside a while
  body, which the next iteration reads again. `scatter`,
  `dynamic_update_slice`, `triangular_solve`, `sort` and while inits take
  over their operand's array the same way when they are its last reader
  (the operand may be a contiguous view at offset 0, e.g. a broadcast
  adding a unit dimension), so a KV-cache write does not copy the cache. Values defined inside a while / if / case are
  dead once it ends (SSA scoping), so a loop result held in a host input
  is updated in place after the loop. When the result's final buffer is a
  pool buffer no larger than the stage output, it lives in the output
  array itself (no final copy, no separate buffer).
- **PE memory bounds.** cslc lays a PE out as code, constants and .bss
  (the region's buffers, the host inputs it reads, the stage output, the
  memcpy runtime's state) from address 0, then the 1 KB task table at the
  next 1 KB boundary, which must end by 48 KB: a PE links exactly when its
  .bss ends at or below 48128 bytes (47 KiB — 48 KB of PE memory minus the
  1 KB task table). The importer bounds each PE from both
  sides: at least its buffers + 3072 bytes, at most its buffers + 5120 +
  24 per statement line + the measured size of every prelude helper, math
  function and compiler-rt routine its code calls (`PeHelperSizes.inc`,
  generated by `tools/pe_size/helper_probes.py` from one-PE probes
  compiled with cslc). A lower bound past 48128 is a typed error; an upper
  bound within it is accepted. In between the importer cannot know: by
  default that is a typed error, and with
  `CEREBRASSTABLEHLO_PE_MEMORY_CHECK=link` — which the plugin's simulator
  backend sets, since it runs cslc next — the region is accepted with a
  note and cslc's link decides; a link that runs out of PE memory is a
  typed "does not fit in PE memory" error. `tools/pe_size/calibrate.py`
  compiles the tlaloc corpus and checks every PE's ELF lies inside its
  bounds (418 PEs: the upper bound is 620 to 10064 bytes above the real
  footprint, median 2476).
- **Loops.** Loop counters and flat indices are i16, the PE's native
  width, unless the PE's cone names a tensor of more than 2^15 - 1
  elements: then they are i32 throughout that PE (trip counts offset by
  the i32 exported zero `sh_zw`). Such a tensor is never stored — its
  elements do not fit in a PE — so it is a view or splat read by a
  reduce, dot, gather or windowed op. Two cslc
  behaviours shape the loops: LLVM fully unrolls small constant-count
  loop nests (a few hundred CSL lines then no longer fit the PE), and
  memcpy forwarding turns a copy A -> B followed by B -> A into a
  `memmove`, which the PE runtime lacks (link error). Every trip count is
  offset by, and every store index in a loop or-ed with, `sh_z` — an
  exported zero cslc cannot see through — so loops stay rolled and no
  copy loop becomes a memcpy. `test/pe_quirks_simulator_test.py` keeps
  both justified: without `sh_z` a window copied out of an array and back
  at runtime offsets fails to link (`undefined symbol: memmove`), and 24
  small loop nests take 67% more PE code (13.7 KB against 8.2 KB).
- **Indexing.** `gather` and `dynamic_slice` clamp their start indices so
  the window stays inside the operand (the spec); `scatter` skips an
  update window that does not fit (XLA's choice — the spec leaves it to
  the implementation) and runs its update computation as scalar code,
  so set / add / max / multi-operand scatters share one path; operand and
  index batching dimensions are supported. Indices may be any integer
  type (i8 … i64, ui8 … ui64): the clamp reads ui32 / ui64 words as
  unsigned and i64 words whole, so an i64 index past 2^31 or a ui32 index
  past 2^31 clamps to the top of the range, as the spec says, instead of
  wrapping.
- **Strided views.** `broadcast_in_dim`, `transpose` and `slice` allocate
  nothing: the result is a view `p[off + Σ i_d·stride_d]` of the
  operand's array (stride 0 on broadcast dimensions), and views of views
  compose. Consumers index views per dimension (elementwise ops switch
  from one flat loop to a loop nest when an operand is strided;
  dot_general, reduce, gather, scatter updates, dynamic slices,
  concatenate, pad, reverse and every copy read through the same
  accessor). A reshape keeps a contiguous view and copies a strided one.
  A view holds a reference on the array it reads, so nothing reuses or
  updates that array in place while the view is alive, and a view is never
  written or handed over as a result buffer. A slice that is its
  operand's last reader still copies its (smaller) window out, so the
  operand's buffer is freed at once. A strided view reaching a flat index
  is an internal typed error, not a silent wrong index.
- **Linear algebra** runs as scalar loops on the PE, one matrix of the
  batch at a time, with triangular inner loops (`@range` over a runtime
  bound):
  - `cholesky` is the unblocked column-by-column factorization. It reads
    only the triangle `lower` names (the other may hold anything, NaN
    included); the result's other triangle is zero. A pivot that is not
    positive, or NaN, makes that whole matrix NaN — what XLA returns (the
    spec leaves non-positive-definite input implementation-defined).
  - `triangular_solve` substitutes one right-hand side at a time:
    `left_side` solves op(a)·x = b column by column, otherwise
    x·op(a) = b row by row (op(a)ᵀ·xᵀ = bᵀ); `ADJOINT` is `TRANSPOSE` for
    real types. Only the named triangle is read, and with `unit_diagonal`
    not the diagonal. The solution is written into b's array when the
    solve is b's last reader. A zero on a read diagonal divides by zero
    (±inf / NaN), as LAPACK's `trsm` does.
  - `sort` is an insertion sort along `dimension`, every operand permuted
    together, the comparator compiled to scalar code on (candidate,
    predecessor) pairs. An element moves only when the comparator says
    so, so the sort is stable whatever `is_stable` asks. `compare` with
    `TOTALORDER` (JAX's float sort comparator) compares integer keys
    ordered like IEEE totalOrder.
  - LU, QR and eigh have no op of their own: tlaloc and JAX emit them as
    `while` loops over the ops above (pivot search by reduce, row swaps by
    dynamic slices, rank-1 updates, Jacobi rotations, a final `sort` of
    the eigenvalues), and they run through the same machinery.
- **Control flow** runs on the PE, in the same straight-line CSL:
  - `stablehlo.while` keeps one array per carried value. Each iteration
    evaluates the condition region, breaks when it is false, runs the body
    (which may read outer values and nest loops), and copies the results
    back into the state; a result held in another carried value's array
    (or a view of one) goes through a temporary first. The body may consume
    its state in place, so a carried cache updated by
    `dynamic_update_slice` is written directly. An init the loop reads
    last — and that neither region reads directly as an outer value —
    hands its array over as the state (a scratch buffer, or a host input
    no live value shares) instead of being copied. A *pass-through*
    slot — the body returns its argument k unchanged as result k, which is
    how tlaloc carries loop invariants such as a KV cache, a block table
    or the projected q/k/v — has no state array at all: condition, body
    and loop result read the init directly, and a reference on its array
    keeps it from being reused while the result is alive.
  - `stablehlo.if` / `stablehlo.case` become an if / else-if chain on the
    predicate or index; a case index outside [0, N) runs the last branch
    (the spec). Result arrays are allocated before the branches; each
    branch computes its values with its own scratch (released at the end
    of the branch, so the branches share it) and copies them in.
  - Loops stay rolled, whether or not their trip count is known at import
    time. Unrolling a static-trip loop multiplies the region's code, and
    code is the scarce resource on a PE (48 KB shared with data; the
    stage-2 tlaloc programs already hit cslc's "ran out of PE memory" when
    LLVM unrolled small loop nests, see **Loops**). A static trip count
    gives no codegen advantage the rolled loop lacks: the condition is a
    handful of scalar instructions per iteration.
  - Data-dependent loops (trip counts from runtime values, e.g. a block
    range from a block table or sequence lengths) run the same way, on the
    device, over device-resident state — the PE evaluates the condition
    itself. A host-driven loop (one launch per iteration, the host reading
    the condition back) was considered and rejected for this lowering: on
    the simulator a launch costs about a second, and it would only help a
    body that does not fit one PE, which needs the cone split across PEs
    anyway (below).
- **Windowed ops.** `convolution` and `reduce_window` are loop nests over
  the result and the window, reading the operand in place:
  - `convolution` computes each result element as one dot product over the
    kernel's input features and spatial window. Every attribute of the
    spec is supported: window strides, padding (negative padding crops),
    lhs (base) and rhs (window) dilation, `window_reversal` (the kernel
    window is read backwards), `feature_group_count` and
    `batch_group_count` (the output feature selects the input-feature or
    input-batch slice), and any dimension layout. A tap in the padding or
    in a dilation hole contributes nothing (the spec pads with zero). Taps
    whose position can leave the operand get a bounds test; the others are
    plain indices. bytecode_to_text.py expands the `#stablehlo.conv`
    dimension numbers into flat attributes; a dictionary works too.
  - `reduce_window` folds each window into the init values with the body
    compiled to scalar code (N operands, base and window dilation,
    padding). A tap in the padding or a dilation hole is skipped. That is
    what XLA does; the spec text pads with the init value instead. The two
    differ only for an init value that is not the body's identity (on
    XLA:CPU an add window with init 1.5 counts the 1.5 once, not once per
    padded tap), and the lowering follows XLA, which every frontend is
    tested against.
- **Special functions.** `chlo.lgamma`, `chlo.digamma` and
  `chlo.polygamma` are prelude helpers that expand them the way XLA (and
  MetalHLO's ChloExpansion) legalizes them: Lanczos (g = 7, nine terms)
  with the reflection formula below 0.5 for lgamma and digamma, and the
  Hurwitz zeta by Euler–Maclaurin (ten terms, then twelve Bernoulli
  corrections) for polygamma n ≥ 1 (and `chlo.zeta` directly). Poles, ±inf
  and NaN follow XLA. Their logs go through the prelude's `sh_logf` /
  `sh_log1pf`, which use a series next to 1.
  - The other chlo ops JAX emits are helpers too, each XLA's f32
    expansion: `erf` (the rational approximation on [-4, 4]), `erfc`
    (1 − erf below 1, then Cephes' two rational fits times exp(−x²)),
    `erf_inv` (Giles' two polynomials), `asin` / `acos` / `atan` through
    `atan2`, `sinh` / `cosh` (through an exp helper accurate to about an
    ulp; the PE's `exp` drifts to ~54 ulps for large |x| — KNOWN_ISSUES §11), `asinh` /
    `acosh` / `atanh` through `log1p`, `tan`, `square`, `conj` (real
    types), `next_after`, and
    `is_inf` / `is_pos_inf` / `is_neg_inf` by bit pattern. They match
    XLA:CPU within 3 f32 ulps, erfc within 12 and sinh within 8 (the PE's
    `exp` / `log` / `sin` differ from the CPU's in the last bits).
  - `chlo.top_k` selects, per row, the largest element below the previous
    pick in (key, −index) order: floats in IEEE totalOrder, unsigned
    integers unsigned, ties by increasing index — XLA's order — with no
    scratch buffer.
  - CHLO ops outside the supported list (those JAX does not emit as
    such) and complex types stay typed errors. `bessel_i1e` is
    implemented (Cephes Clenshaw fits, Batch J) — see COVERAGE.md.
- **Narrow, unsigned and 64-bit element types** are computed in the
  device word of their family and rounded back to the type after every op
  that makes new values:
  - bf16, f16, f8E4M3FN, f8E5M2 and f4E2M1FN live in f32 words holding
    values the type represents exactly; i8 / ui8 / i16 / ui16 in i32 words,
    sign- or zero-extended.
  - ui32 lives in an i32 word and ui64 in an i64 word as the bit pattern:
    add, subtract, multiply, the bit operations and shifts are the signed
    type's, and the ops that differ read the word as unsigned (divide and
    remainder, min / max / clamp, compare without a `compare_type` or with
    `UNSIGNED`, convert, sort / top_k keys, index clamping). i64 is a CSL
    i64; i64 division, remainder and shifts go through helpers with the
    spec's edge cases (x / 0 = −1, x % 0 = x, INT64_MIN / −1 wraps, shifts
    of 64 or more).
  - Elementwise ops round their result in the same expression. Ops that
    accumulate (`dot_general`, `reduce`, `reduce_window`, `convolution`,
    the linear-algebra ops, a `scatter` combiner) and `iota` compute in
    f32 / i32 / i64 and round each result element once at the end: XLA's
    convention for bf16 dots and reductions, and tlaloc's interpreter's
    ("f32 accumulation, bf16 result"); for the integers the result is the
    same as wrapping every step. Ops that only move or select values
    (reshape, transposes, slices, gathers, dynamic slices, pad,
    concatenate, sort, top_k, select, min / max, clamp, loops and branches)
    need no rounding: their inputs are already representable. For +, −, ×,
    ÷ and sqrt, computing in f32 and rounding once gives the correctly
    rounded narrow result: f32's 24-bit significand is at least 2p + 2 for
    f16 (p = 11), bf16 (p = 8) and the f8 / f4 types, so the double
    rounding is innocuous.
  - Rounding follows XLA's `convert`: to nearest, ties to even; bf16, f16
    and f8E5M2 overflow to ±inf; f8E4M3FN has no infinity, so a value
    rounding past 448 (and ±inf) becomes a NaN that keeps its sign;
    f4E2M1FN has neither, so it saturates at ±6 and a NaN becomes −0. A
    float converts to an integer truncated and saturated, NaN to 0;
    integers wrap. An integer converts to a narrow float through f32, as
    XLA does (so an i32 / i64 beyond 2^24 rounds twice into bf16, like
    XLA; for f16 and the f8 / f4 types such values overflow either way).
  - The PE converts f32 to i64 (and to u32 / u64) wrongly from 2^31 to
    2^32 — it saturates at 2^31 − 1 — and f32 to u32 saturates at 2^31 − 1
    above that too (seen at 3e9 and 2^32); the prelude builds those
    magnitudes from the float's bits
    instead (`sh_fbig`), and `test/pe_quirks_simulator_test.py` checks the
    quirk is still there.
  - `bitcast_convert` handles 32-bit (f32 ↔ i32 / ui32), 64-bit
    (i64 ↔ ui64) and 16- and 8-bit pairs through the bit pattern
    (ui16 / i16 ↔ f16 / bf16, ui8 / i8 ↔ f8E4M3FN / f8E5M2), and a byte to
    two f4E2M1FN values (low nibble first, the result gaining a trailing
    dimension of 2).
  - The plugin advertises PJRT BF16 / F16 / F8E4M3FN / F8E5M2 / F4E2M1FN
    (one element per byte, as JAX hands sub-byte arrays over) / S8 / U8 /
    S16 / U16 / U32 / S64 / U64 buffers. The simulator backend converts
    the narrow ones to and from 32-bit words around a run (`jax_meta.json`
    dtypes `bf16`, `f16`, `f8e4m3fn`, `f8e5m2`, `f4e2m1fn`, `i8`, `u8`,
    `i16`, `u16`); `u32`, `i64` and `u64` travel byte for byte. Values come
    back exactly, since the device keeps them representable. Like
    MetalHLO, and unlike XLA's simplifier, the lowering never folds an
    f32 → bf16 → f32 convert pair; tlaloc's suite knows this as
    `TestBackend.foldsConvertPairs = false`.

The pass option `lowering=auto|patterns|generic` (default: the
`CEREBRASSTABLEHLO_LOWERING` env var, else `auto`) selects the lowering.
`auto` runs the pattern lowering on a copy first and falls back to the
generic one; when both reject a program, both diagnostics are reported.
Unsupported ops and element types stay typed errors (C3).

The generic lowering trades throughput for coverage: a result runs on one
PE with scalar loops. A result whose cone outgrows one PE runs on an SPMD
group of PEs instead (§3.5).

### 3.5 SPMD groups: one result across many PEs

§3.4 runs a result's whole cone on one PE, so a program whose cone needs
more than a PE's 48 KB (a KV cache, a chunked recurrence's state, an
attention score matrix) fails there. Such a result instead runs on an
**SPMD group**: P PEs ("ranks", consecutive on the composer's snake,
CerebrasHLO DESIGN.md §12.7) that all execute the same region, each on its
own block of every big value, exchanging blocks over the fabric. A result
that fits one PE keeps the §3.4 path byte for byte (checked over the whole
tlaloc corpus); a group is tried only when the result's upper memory bound
does not fit (`CEREBRASSTABLEHLO_SPMD_RANKS=<n>` forces n ranks for tests,
`CEREBRASSTABLEHLO_SPMD_MAX_RANKS=1` turns groups off).

**Placements.** Every value of a group region has a placement (`Plc`):
held whole by every rank ("replicated"), or a **block distribution**. A
rank's number is read as mixed-radix digits, the first most significant;
digit k has `cnt` values and selects block `digit * blk` .. `+ blk` of
dimension `dim` — or, with `dim` -1, nothing: the ranks along that digit
hold the same blocks (partial replication, GSPMD's "replicate on the last
tile dims"). Ranks past the digits' product hold nothing. A rank stores its
block at full block size (a partial last block leaves padding no loop
reads); the region's code is §3.4's code over the block's shape, the loop
extent of each split dimension a name that differs by rank (`TT::sx`), and
a replicated operand of a split op is read in the op's frame as a view at
the rank's offset (`PV::vx`). Values of at most 1024 words (or a smaller
threshold, see *Group size*; `CEREBRASSTABLEHLO_SPMD_REP_WORDS` fixes it)
are replicated.

**Virtual values.** An iota, and a cheap elementwise op (compare, select,
add, convert, ...) whose operands are replicated, iota or splat values,
have no storage: each reader computes the element it reads from its own
global indices (`PV::vexpr`). The `[.., 2048]` position masks of an
attention block never exist anywhere and need no placement.

**Choosing placements.** Placements follow the data: an op computes its
result in its split operands' placement wherever it is local there
(below), preferring a finer split of the same digits when the result is big
(a *refinement*: moving to it is a view). A value nothing constrains — a
host input (the host then delivers each rank its block), a result of
replicated operands too big to replicate, a loop's carried value — takes
the region's **axis placement**. Dimensions that ops tie together (an
elementwise op's operands and result, a dot's batch, free and contracted
dimensions, a loop's carried values, a reshape's one-to-one dimension
groups, a gather's batch and whole-window dimensions) form classes; each
class weighs the bytes of the values that have it; a class a dynamic slice
or gather indexes counts half, the matrix dimensions of triangular_solve /
cholesky count less, and a sort dimension or a windowed op's dimensions
are never split. The heaviest classes, as many as the group has ranks for,
are the axes: every value splits along the axes it has (a dimension a
reshape merged from an axis and whole inner dimensions splits by the
axis's blocks times the inner extent), so values meet in the same blocks.
Blocks divide the dimension when that keeps at least half the ranks busy
(a reshape then maps them). A split that would leave a big value on fewer
than half the ranks' worth of blocks is replaced; a result held whole along
an axis (a batched op needed its dimension whole) is cut back to its block.

**Local ops.** Elementwise ops; broadcast_in_dim, transpose and reshape (a
reshape whose dimension groups merge or split a blocked dimension with no
partial block) as views; slice and pad that leave split dimensions in place
(start 0, padding only at the high end, room in the blocks); concatenate
and reverse along whole dimensions; reduce and dot_general over unsplit
dimensions; gather and dynamic_slice from a value split only along
dimensions the window takes whole; dynamic_update_slice whose update covers
the split dimensions; sort, cholesky and triangular_solve split along batch
dimensions. A left-side, lower triangular_solve (op(a) = a, unit diagonal
or not) whose rows are split too (whole row blocks) runs as blocked forward substitution: for
each row block in turn its ranks solve their diagonal block and broadcast
the solved rows (one grp_bcast each), and the ranks below in the same
batch block subtract their contribution; no rank holds a whole matrix.
A split dimension of extent 1 (a slice of a split dimension)
holds data on its first block's ranks only, so a broadcast or reshape of it
first replicates it along that digit. An op that needs a split dimension
whole (a sort along it, cholesky / triangular_solve over its matrix
dimensions, a strided slice or a reverse along it) keeps the split
dimensions it can and gathers the others (the operand at most 4096 words,
or the replication threshold if larger; else a typed error), runs locally
and cuts its result back to its blocks.

**Moving data.** Everything else moves blocks through the composer's group
primitives. `grp_bcast(src, s, dst, n)` puts rank s's n words on every
rank (down the forward chain, each rank relaying it, to the last rank,
then back up the broadcast color: pipelined in n, with a latency that
grows linearly with P; measured about 70 cycles per rank per round on 48
ranks). A **rotation** runs one round per source block (one rank per
replication class) and in each round every rank keeps the part of the
incoming block its result needs:

- *Redistribution* to another placement (or to replicated): the box
  intersection of the shifted source block with the rank's block of the
  target; also a slice, pad or concatenate that shifts a split dimension,
  and a reshape whose blocks map only after redistributing its operand
  (else every element moves by its flat index). One generic helper per
  region (`sh_rot`) runs it from a small table of the shapes, so a
  rotation costs one call in the region's code; one staging buffer (a
  round's block) serves every rotation.
- *Partial results*: a reduce over a split dimension and a dot_general that
  contracts one compute each rank's partial and combine the partials of
  every class in rank order — the same order on every rank, so replicated
  results are bit-identical across ranks and loop conditions computed from
  them cannot diverge. When each class is a run of consecutive ranks the
  partials are combined along the forward chain (`grp_send_next` /
  `grp_recv_prev`, one hop at a time) and each class's total is broadcast
  once; otherwise by rotation. Only a body that is one commutative op
  combines: max, min, and, or with any init (they are idempotent, so the
  init in every partial does no harm), add, multiply, xor with their
  identity as init;
  any other reduce over a split dimension first gathers its input whole,
  or is a typed error when that does not fit.
- *Streamed operands*: a dot_general whose one operand S is split along
  dimensions the result's placement holds whole (its free dimensions: S
  would be gathered) or along its contraction while the other operand is
  not (S's partial products would be combined whole) runs with S left in
  place: its blocks go round the group one per round and every rank whose
  batch blocks match the round's adds the products with that block to its
  block of the result (a free block fills those result columns, a
  contracted block adds a partial sum, in round order on every rank). It is
  chosen when it holds less than the gathered operand or the partial
  results would (f32 only); no rank holds more of S than one block.
- *Segments*: when the source and destination placements share leading
  digits (the same dimension and block, not moved by a shift or a runtime
  start, or replicating in both), a rank's sources are the ranks sharing
  its values of those digits: a run of `seg` consecutive ranks (the place
  of the last shared digit). Such a rotation runs every segment's rounds
  at once with `grp_bcast_seg`, which broadcasts down the forward chain
  and up a backward chain inside the segment only: seg rounds over chains
  of seg ranks instead of P rounds over the whole group. sh_rot
  (redistributions, combines), streamed dot operands (matching batch
  digits), dynamic_update_slice owner writes and the row-split
  triangular_solve use it; on GatedDeltaOps' 64-token program (384 ranks)
  that halved the simulation (1 h 49 min to 52 min).
- *Round arithmetic*: sh_rot advances the round's source digits as an
  odometer instead of dividing the rank number by each digit's place
  (the PE divides in software, with runtime divisors that was most of a
  round's cost). `CEREBRASSTABLEHLO_SPMD_PIPE_WORDS=<words>` runs
  rotations whose block is at most that many words as one pipelined
  all-gather (async sends through a FIFO, KNOWN_ISSUES §1 "Step 3"); it
  is off by default: not faster where measured, and one known hang.
- *Window pulls*: gather and dynamic_slice from a split operand. Each rank
  computes, per batch position of its block of the result, the window's
  global start (clamped as the spec says) and copies the part of the window
  inside the round's block. A dynamic_slice is a box move by its clamped
  start: `sh_rot` with the start written into its table at run time, and a
  round whose block the window does not touch is skipped by every rank
  (each agrees from the replicated start).
- *Owner writes*: dynamic_update_slice and scatter into a split operand:
  each rank applies the updates landing in its block (scatter runs its
  update computation there, in update order); a split update goes round.

**Loops and branches.** A while loop's carried value keeps one placement —
its init's, or its axis placement when the init is replicated, virtual or
a splat and too big; a body result in another placement is moved into it
at the end of the body. Conditions are rank-0, hence replicated, so every
rank takes the same branches and trip counts and calls the group
primitives in the same order. An if / case result takes its axis placement
(replicated when small); each branch moves its value into it.

**Ranks share code.** A rank finds its number at run time: `main()` reads
its coordinates (`<layout>`'s `get_x_coord` / `get_y_coord`), turns them
into its snake position and subtracts `grp_base`, rank 0's position (a
param). Every rank-dependent name (a split dimension's block extent, a
block offset, an entry of a rotation table) is a module-scope variable set
from it when the stage starts. The only per-rank params left are the
rank's place in the chain (`grp_pos`: first, middle, last) and its two
chain colors, so cslc compiles a handful of distinct PE programs per
group instead of one per rank.

**Host side.** The kernel carries `spmd_ranks`, and per host input and
for the result the global shape and placement (`spmd_in` / `spmd_out`).
The composer places the ranks, wires the group's colors and writes each
tensor's digits into the manifest; the simulator runner cuts each input
into the ranks' blocks (zero padding) and assembles the result from them,
one memcpy per row of the group's PEs.

**Group size.** The importer tries P = 2, 3, 4, 6, 8, 12, 16, 24, ..., 384
(`CEREBRASSTABLEHLO_SPMD_MAX_RANKS`) and keeps the smallest whose ranks
each fit (the §3.4 bounds plus the group primitives and `sh_rot`): every
rank holds the same code, rotations cost rounds × P latency, and simulator
time grows with the PE count. For each P it first replicates values of up
to 1024 words, then, if the ranks do not fit, up to 256, 128 and 64 words
(more values split, more rotations, less memory per rank). Under the link
check (the simulator backend, §3.4), when no group fits for sure, the
candidates whose lower bound fits are ordered by upper bound and the first
is kept, cslc's link deciding; when cslc runs out of PE memory the plugin
retranslates with the next (`CEREBRASSTABLEHLO_SPMD_LINK_TRY`). A rank's
upper bound is its data, helpers, 6400 bytes and 32 bytes per statement
line — group code carries more index arithmetic per line than one-PE code —
fitted with cslc on 36 group regions (`tools/pe_size/calibrate_spmd.py`).
Results that fit stay single PEs. Results that need a group and whose cones
share a big value (one split across the ranks) or a loop / branch form a
cluster that one group computes, each result leaving through its own array
(the kernel's further results, named in `csl_outs`, with their placements
in `spmd_outs`): a chunked recurrence that returns its outputs and its
final state then runs the loop once, not once per result. A cluster with no
group that fits falls back to one group per result. Groups reuse the same
colors on disjoint stretches of the snake; the composer's rectangle grows
to hold every rank (it is not limited to `--fabric-dims`).

**Correctness rules.** Every op either runs where it is local, or moves
operands with a rotation that copies or combines whole elements (each
element of a result produced by exactly one source block), or is a typed
error ("needs its operand whole on every rank of an SPMD group, and it is
too big to replicate"; "on N ranks each needs X to Y KB"). Measured: a
blockwise paged-attention program (two 400x16x2x8 KV caches gathered
through a 384-entry block table, three key blocks of 2048 with a running
max and sum) now runs on 128 ranks and matches XLA:CPU exactly on the
simulator (635 s for compile and run). `test/spmd_simulator_test.py` forces
small programs onto 4 and 6 ranks (tensors of more than 8 words split) and
checks every path above against XLA:CPU, uneven blocks and idle ranks
included.

### 3.3 Sharding (annotations stripped; multi-device deferred per C6)

For v1, any `sdy.mesh` / `#sdy.sharding` attribute in the input is stripped at `bytecode_to_text.py` (the MetalHLO helper already does this). `pjit` programs lower the same as `jit` programs. Multi-device sharding is a follow-up phase, and the semantic mapping to Cerebras's weight-streaming + pure-data-parallelism model is non-trivial (see CerebrasHLO/DESIGN.md §17.2).

---

## 4. The PJRT plugin

Mirrors MetalHLO's `Sources/PJRTMetalHLO/` — ported to C++ (matches CerebrasHLO's language; the PJRT C ABI is language-agnostic so this is a matter of taste, not a constraint). The plan was one translation unit per concern; in practice the PJRT surface is two:

```
lib/PJRT/
├── Plugin.cpp        — the whole PJRT C API surface: client, device, buffer,
│                       executable, events, error; the host interpreter
│                       (runProgram + the exec* kernels); the op validator
│                       (typed loud-fail, C3); both compile paths
├── Simulator.cpp/.h  — the simulator backend: compile (translate → cslc in
│                       the VM), execute, caches/memo, sim-server client
```

Required PJRT API entry points (~50 of ~150 — the rest return UNIMPLEMENTED, matching MetalHLO). Uses OpenXLA's `pjrt_c_api.h` vendored at `third_party/pjrt_c_api.h` (no other OpenXLA dependency).

---

## 5. The JAX plugin entry

Direct port of MetalHLO's `python/`:

```
python/
├── pyproject.toml           — entry_points.'jax_plugins'.cerebrasstablehlo = "jax_plugins.cerebrasstablehlo"
└── jax_plugins/cerebrasstablehlo/
    ├── __init__.py          — xb.register_plugin("cerebrasstablehlo", priority=500, library_path=...)
    └── bytecode_to_text.py  — VHLO bytecode → MLIR text (JAX's own deserializer)
```

`pip install -e python/` from the repo root puts the entry point on the JAX plugin path; `import jax` then auto-discovers it. The plugin's `library_path` resolves the built `libPJRTCerebrasStableHLO.dylib` from `build/lib/PJRT/` (cmake build dir) or `$CEREBRASSTABLEHLO_PLUGIN_PATH`.

---

## 6. Phased roadmap

| Phase | Goal | Exit |
|---|---|---|
| **S0** | Plumbing only — PJRT plugin loads, enumerates one device, identity function round-trips | `jax.jit(lambda x: x)` runs on `jax.devices("cerebrasstablehlo")[0]` and returns the right answer. No `--stablehlo-to-fabric` pattern matching needed (identity is a trivial parameter return); but the full compile→Fabric→CSL→cslc→SdkRuntime→collect path executes on the simulator. **This is the runtime-first gate, mirroring CerebrasHLO P0.** |
| **S1** | Elementwise allow-list via per-PE generic kernels — `add`, `multiply`, `select`, `broadcast`, `reshape`, small `dot_general` | A handful of small jitted JAX functions return numerically correct results vs. JAX CPU |
| **S2** | First real pattern — `dot_general → @gemm` (CerebrasHLO already has `@gemm`); shape/layout inference end-to-end | An MLP `Dense → relu → Dense` runs on the simulator with parity |
| **S3** | The attention + norm + activation pattern matchers (§3.2). RMSNorm, LayerNorm, GELU, SwiGLU, attention | A small transformer block (1 layer, tiny dims) runs end-to-end — **the v1 target (C2)** |
| **S4** | Coverage push — fill in StableHLO primitives that the small transformer needed but we hand-rolled; add a JAX test suite (subset of MetalHLO's) | A documented coverage matrix; gaps are explicit loud-fail errors |

S0 is the gate. As with CerebrasHLO's P0, doing the plumbing end-to-end before any compiler work proves the runtime independently. Everything after S0 is pattern matching against StableHLO and adding kernels (or relying on CerebrasHLO to add them).

---

## 7. Out of scope for v1

- **Multi-device / sharding** (C6) — multi-device sharding semantics are not supported: `pjit`/`shard_map`/`nn.partitioning` annotations are stripped at `bytecode_to_text.py` and programs lower as single-device (the wafer is one PJRT device). See §3.3.
- **Training** — JAX runs `grad` before producing StableHLO, so the importer "supports training" in the sense that the backward pass is just more forward ops; but the *runtime model* for resident weights and multi-step orchestration is CerebrasHLO P5/§11 work, not ours.
- **Quantization, `custom_vjp`, dynamic shapes.** Mirrors MetalHLO's exclusions.
- **Hardware** — v1 is the WSE simulator only (inherited from CerebrasHLO).

---

## 8. Layout

Standard MLIR conventions, mirroring CerebrasHLO/§9:

```
CerebrasStableHLO/
├── DESIGN.md  SCOPING.md  README.md  ONBOARDING.md
├── CMakeLists.txt                  ← top-level; pulls in ../CerebrasHLO
├── include/cerebrasstablehlo/
│   └── Dialect/StablehloImport/
│       ├── IR/                     ← StablehloImport.{h,td}
│       └── Transforms/             ← Passes.{h,td} for --stablehlo-to-fabric
├── lib/
│   ├── Dialect/StablehloImport/
│   │   ├── IR/                     ← StablehloImportDialect.cpp
│   │   └── Transforms/             ← StablehloToFabric.cpp (pattern matchers),
│   │                                 GenericLowering.cpp (generic path), PeHelperSizes.inc
│   └── PJRT/                       ← Plugin.cpp, Simulator.cpp/.h
├── tools/                          ← cerebrasstablehlo-opt/-translate/-sim-compile,
│                                     sim_server.sh, tlaloc_lane/, pe_size/
├── python/
│   ├── pyproject.toml
│   └── jax_plugins/cerebrasstablehlo/  ← __init__.py, bytecode_to_text.py,
│                                         simulator_run.py, simulator_server.py
├── third_party/                    ← pjrt_c_api.h, pjrt_types.h (vendored from
│                                     OpenXLA; see third_party/README.md)
├── examples/                       ← empty (the S0–S3 example programs live in
│                                     test/ as the Python suites)
└── test/                           ← lit suite + JAX parity tests + simulator suites
```

---

## 9. Follow-ups — status

- **Execute path: DECIDED — shell out to `cs_python`.** The plugin runs the
  simulator through `limactl shell … cs_python simulator_run.py`; the
  long-lived server (`tools/sim_server.sh`, `simulator_server.py`) amortizes
  the per-execute startup. In-process embedding was not pursued.
- **Open:** add a `CerebrasHLOConfig.cmake` export to CerebrasHLO so consumers
  can `find_package(CerebrasHLO)` instead of relying on a sibling-dir
  `add_subdirectory`. Not blocking — the `add_subdirectory(EXCLUDE_FROM_ALL)`
  path is fine for now.
