# CerebrasStableHLO coverage matrix

Status snapshot of what the `--stablehlo-to-fabric` importer (and the
PJRT plugin's simulator backend by extension) accepts today. Phase
labels mirror DESIGN.md §6.

Updated as the importer grows. If you hit an unsupported op in JAX, the
error message points back here.

## Conventions

- **Supported**: `jax.jit(f)(x)` runs end-to-end on the simulator and
  matches a numpy reference within ~1e-5.
- **Loud-fail**: the importer rejects with a typed error pointing at
  this doc; not silently miscompiled.
- **Unknown**: not exercised, no test on file. Likely loud-fail.
- All dtypes are `f32` unless stated; non-f32 is a loud-fail today.

## Elementwise & shape ops (S1, op-by-op)

| op | lowering | notes |
|---|---|---|
| `stablehlo.add` | `@add` | shapes must match (no implicit broadcast) |
| `stablehlo.multiply` | `@mul` | same |
| `stablehlo.subtract` | `@sub` | same |
| `stablehlo.divide` | `@div` | same |
| `stablehlo.maximum` | `@max` | same |
| `stablehlo.minimum` | `@min` | same |
| `stablehlo.dot_general` | `@gemm` | standard matmul only (no batching) |
| `stablehlo.reshape` | `@reshape` | metadata-only (no element-count change); composer streams bytes through |
| `stablehlo.broadcast_in_dim` | `@broadcast` + `bcast_mode` | `bcast_mode` derived from `broadcast_dimensions` — `last(bd) == out_rank-1` → mode 0 (tile/leading), else mode 1 (repeat/trailing). Covers Flax bias broadcasts. |

Operand-shape mismatches (`a [N] + b [M, N]`) trigger a JAX-side
`broadcast_in_dim` which now decomposes; the binop downstream still
needs both operands at the result shape.

## Fused patterns (S3)

JAX decomposes higher-level math into long stablehlo chains. The
matchers in `lib/Dialect/StablehloImport/Transforms/StablehloToFabric.cpp`
recognize these decompositions and collapse them to one
`fabric.kernel @<name>` call.

| pattern | matched chain (shape, rooted at) | lowers to |
|---|---|---|
| **RMSNorm** | 15-op `x / sqrt(mean(x²) + eps) * gamma`, rooted at `multiply` | `@rmsnorm(x, gamma)` |
| **LayerNorm** | 24-op `(x - mean) / sqrt(var + eps) * gamma + beta`, rooted at `add` | `@layernorm(x, gamma, beta)` |
| **GELU (tanh approx)** | 17-op `0.5*x*(1 + tanh(sqrt(2/π) * (x + 0.044715x³)))`, rooted at `multiply` | `@gelu(x)` |
| **softmax (stable)** | 12-op `exp(x - max) / sum`, rooted at `divide` | `@softmax(x)` |
| **scaled-dot-product attention** | 21-op `softmax(Q K^T / sqrt(D)) @ V`, rooted at the final `dot_general` | `@attention(Q, K, V)` |
| **SwiGLU FFN** | 11-op `(silu(X @ Wg) * (X @ Wu)) @ Wd`, rooted at the final `dot_general` (after MLIR inliner flattens JAX's `func.call @silu`) | `@swiglu(X, Wg, Wu, Wd)` |

The matchers run in priority passes (most-specific first) so a general
match doesn't preempt a fused one. Operands can be block args or
intermediate values from earlier kernels — the importer wires
intermediates via the producing rect's result.

## Standalone unaries (S4 — added)

Direct `stablehlo.<op>(x)` → `fabric.kernel @activation(x) {op_kind=<op>}`.
CerebrasHLO's `matchUnarySingle` and graph composer both consume the
`op_kind` attribute, so these work standalone *and* in multi-rect chains.

| op | op_kind | source |
|---|---|---|
| `stablehlo.tanh` | `tanh` | `jnp.tanh`, `jax.nn.tanh` |
| `stablehlo.exponential` | `exp` | `jnp.exp` |
| `stablehlo.negate` | `neg` | unary `-x` |
| `stablehlo.sqrt` | `sqrt` | norms, distances |
| `stablehlo.rsqrt` | `rsqrt` | `jax.lax.rsqrt` |

## Activation patterns (S4 — added)

| pattern | matched chain | op_kind |
|---|---|---|
| `relu(x)` | `maximum(broadcast(0.0), x)` | `relu` |
| `sigmoid(x)` | `1 / (1 + exp(-x))` with broadcast(1.0)s | `sigmoid` |
| `silu(x)` | `x * sigmoid(x)` | `silu` |

## Scalar binops (S4 — added)

Match `binop(broadcast(constant), x)` or `binop(x, broadcast(constant))`.
The constant is baked into the per-PE CSL body via a `scalar_val`
float attribute on the `@activation` kernel.

| pattern | op_kind | example |
|---|---|---|
| `x + c`, `c + x` | `scalar_add` | `x + 1.5` |
| `x * c`, `c * x` | `scalar_mul` | `x * 2.0` |
| `x - c` | `scalar_sub_rhs` | `x - 0.5` |
| `c - x` | `scalar_sub_lhs` | `0.5 - x` |
| `x / c` | `scalar_div_rhs` | `x / 3.0` |
| `c / x` | `scalar_div_lhs` | `4.0 / x` |
| `max(x, c)`, `max(c, x)` (c ≠ 0) | `scalar_max` | `jnp.maximum(x, 0.3)` |
| `min(x, c)`, `min(c, x)` | `scalar_min` | `jnp.minimum(x, 0.7)` |

`max(x, 0)` is claimed first by the `relu` matcher above; only non-zero
constants reach `scalar_max` / `scalar_min`.

## Generic lowering (per-result CSL regions — DESIGN.md §3.4)

Programs the pattern lowering above rejects fall back (lowering `auto`,
the default) to the generic lowering: one PE per function result, running
straight-line CSL for the result's whole computation. Select a lowering
explicitly with `CEREBRASSTABLEHLO_LOWERING=patterns|generic` or the pass
option `--stablehlo-to-fabric="lowering=..."`.

| area | supported | notes |
|---|---|---|
| element types | `f32`, `f64` (computed in f32), `i32`, `i1` | i1 lives on the device as 0/1 words; the plugin packs/unpacks host booleans. f64 is held and computed as f32 on the wafer (DESIGN.md §3.4): arguments narrowed to the nearest f32, results widened; an f64 constant f32 cannot hold (it would become ±inf or 0) and `bitcast_convert` of f64 are typed errors; `CEREBRASSTABLEHLO_F64=error` makes any f64 a typed error. Anything else (bf16, i64, ui8, fp8, …) is a typed error naming the type. |
| shapes | any static rank, rank-0 included | zero-element tensors loud-fail |
| constants | splat and dense, any shape | splats inline as scalars; dense constants become captured host inputs |
| arithmetic | `add` `subtract` `multiply` `divide` `remainder` `maximum` `minimum` `power` `atan2` `negate` `abs` `sign` | integer ops wrap; integer `divide`/`remainder` by 0 give -1 / the dividend; `INT_MIN / -1` wraps; f32 min/max propagate NaN; f32 `remainder` is exact (fmod) |
| bitwise | `and` `or` `xor` `not` `shift_left` `shift_right_logical` `shift_right_arithmetic` | i32 and i1; shifts ≥ 32 follow the spec |
| math | `exponential` `log` `sqrt` `rsqrt` `sine` `cosine` `tan` `tanh` `logistic` `exponential_minus_one` `log_plus_one` `floor` `ceil` `is_finite` | f32; CSL `<math>` plus helpers in the program prelude |
| logic | `compare` (FLOAT / SIGNED / UNSIGNED / TOTALORDER, all six directions) `select` `clamp` | TOTALORDER (f32) compares integer keys in IEEE totalOrder |
| conversion | `convert` between f32 / f64 / i32 / i1, `bitcast_convert` f32 ↔ i32 | f32 → i32 truncates and saturates, NaN → 0; f32 ↔ f64 is the identity on the device |
| shape | `iota` `broadcast_in_dim` `reshape` `transpose` `slice` `pad` (edge, negative, interior) `concatenate` `reverse` | `broadcast_in_dim` / `transpose` / `slice` are strided views read in place (no buffer) |
| reduction | `reduce` over any set of axes, any number of operands | the body is compiled to scalar code (sum / max / min / argmax-style compare+select bodies all work); it may read scalars defined outside it |
| sorting | `sort` along any dimension, any number of operands | stable insertion sort; the comparator runs as scalar code (JAX's TOTALORDER float comparator, FLOAT / SIGNED comparators, descending orders) |
| linear algebra | `cholesky` (lower / upper) `triangular_solve` (left_side, lower, transpose_a NO_TRANSPOSE / TRANSPOSE / ADJOINT, unit_diagonal) | any batch dims; only the named triangle is read; cholesky zeroes the other triangle and returns an all-NaN matrix for a non-positive or NaN pivot (as XLA); LU / QR / eigh arrive as `while` loops over the ops in this table |
| contraction | `dot_general` with any batching and contracting dimensions | f32 or i32, accumulated in the result type |
| indexing | `gather` `scatter` `dynamic_slice` `dynamic_update_slice` | i32 indices. gather / dynamic_slice / dynamic_update_slice clamp the start into the operand; scatter drops an update window that does not fit (as XLA does); any scatter update computation (set, add, max, multi-operand); operand / index batching dims supported |
| control flow | `while` `if` `case` | rolled loops on the PE, static or data-dependent trip count; any condition and body the rest of this table covers, nested loops and branches, outer values read from regions; pass-through (loop-invariant) slots read their init in place; a case index outside [0, N) runs the last branch |

Not yet: `reduce_window`, `convolution`, `chlo.*` special
functions — each a typed error naming the op. A result whose buffers
exceed 40 KB, whose buffers plus estimated code exceed the 48 KB PE, or
that touches a tensor of more than 2^15 - 1 elements is a typed error
too (no cross-PE splitting yet).

### tlaloc device suite on the simulator

`TLALOC_TEST_PJRT_TARGET=cerebras CEREBRASSTABLEHLO_BACKEND=simulator`
(tlaloc's `runtime-pjrt` jvmTest, one class at a time) passes
`PjrtShapePlumbingSmokeTest` (compare/select/slice/pad/concatenate),
`PjrtTanAtanSmokeTest` (tan / atan2 forward and gradient graphs),
`PjrtSessionI32BufferTest` (i32 inputs above 2²⁴), `PjrtSessionSmokeTest`,
`PjrtFlipSmokeTest`, `PjrtMetalSmokeTest`, `PjrtCerebrasSmokeTest`,
`PjrtBoundedTrainingTest` (40 SGD steps over 31 programs),
`PjrtEmbeddingSmokeTest` (gather forward, scatter-add gradient),
`PjrtKvCacheWriteSmokeTest` (scatter into a cache argument, in place),
`PjrtPagedAttentionSmokeTest`, `PjrtRngSmokeTest`, `PjrtLinalgTest` (8
pass; the 3 checks that need double precision skip by name),
`PjrtVmapTest` (all 10, batched cholesky / triangular solves / LU / QR /
eigh included), `PjrtF64GradTest` (2 pass, 1 double-precision skip), and
the f32 cases of `PjrtConvTransposeSmokeTest`,
`PjrtBlockwisePagedAttentionTest`, `PjrtGatedDeltaOpsTest` and
`PjrtSessionConcurrencyTest`. The rest of those classes stop at the typed
errors above: `convolution` (also `PjrtF64OpsTest`), or a KV cache /
state too large for one PE (e.g. a 400x16x2x8 cache). Linear algebra is
slow to simulate — one Gradle call for `PjrtLinalgTest` takes about 15
minutes and the batched QR / eigh case of `PjrtVmapTest` about 36 — since
every result recomputes its whole cone on one PE with scalar loops.
(With the simulator,
tlaloc skips its two dispatch-rate tests by name —
`TestBackend.isWaferSimulator`.)

`test/generic_lowering_simulator_test.py` checks the generic lowering
against JAX's CPU backend on the simulator, special values included;
`test/indexing_simulator_test.py` does the same for gather / scatter /
dynamic slices (negative and out-of-range indices) and `while` loops;
`test/control_flow_simulator_test.py` covers strided views (broadcast /
transpose / slice read in place by every kind of consumer), `while`
state handling (inits handed over, a body returning a view of its state,
an init shared by two slots, zero-trip and data-dependent loops) and
`case` / `if` (`lax.cond`, `lax.switch`, branches in loops and loops in
branches) and LU / QR factorization loops.
`test/linalg_simulator_test.py` covers `cholesky` (both triangles, batched,
NaN in the unread triangle, non-positive-definite input), every
`triangular_solve` attribute combination, `sort` (JAX's comparators, NaN,
signed zeros, ties) and f64 computed in f32, against XLA:CPU.
`test/stablehlo_text_compare.py <file>` runs any StableHLO text file on
XLA:CPU and on the plugin with the same random inputs (e.g. a dumped
tlaloc program retyped from f64 to f32: the 20 such LU / QR / eigh-loop
programs of `PjrtLinalgTest`, `PjrtF64OpsTest` and `PjrtVmapTest` that
import all agree with XLA:CPU on the simulator).

## Flax / Flax NNX coverage

Mirrors MetalHLO's `Examples/FlaxExample/flax_metalhlo_example.py` for
the subset we support. Run `python test/flax_probe.py` to refresh.

| module | status | notes |
|---|---|---|
| `nn.Dense` | ✓ pass | `@gemm + @reshape + @broadcast + @add` chain |
| `nn.Dense → relu → nn.Dense` (MLP) | ✓ pass | 9 rects; chains through composer |
| `nn.Dense → softmax` | ✓ pass | bias add + softmax pattern |
| `nn.LayerNorm` | ✓ pass | a Flax-specific `tryMatchFlaxLayerNorm` recognizes the `E[x²] - E[x]²` variance shape (vs the hand-written `(x-mean)²` form). Both forms now lower to `@layernorm`. |
| `nn.RMSNorm` | ✓ pass | `tryMatchFlaxRmsNorm` recognizes the Flax form (`x * rsqrt(mean(x²) + eps) * gamma`) including the vestigial `subtract(x, broadcast(0))` Flax leaves in to share code with LayerNorm |
| `nn.MultiHeadDotProductAttention` | ✗ fail | emits 4-D tensors `[B, T, H, D]` and uses batched `dot_general` (contracting on dim 2 instead of dim 1). My attention matcher is rank-2 only; would need a multi-head pattern that reshapes/transposes the heads dim through the kernel call. |
| Flax `nnx.Linear`/`nnx.MLP` | ✓ pass | captured-constant hoisting (S4 Tier 2): the importer treats unabsorbed `stablehlo.constant` ops as synthetic block-args `in<N+j>`, the translate binary writes their bytes to `<artifact>/constants/in<N+j>.bin`, and PJRT Execute supplies them alongside JAX's inputs |
| TinyBlock (LN + MHA + LN + MLP) | ✗ fail | uses 3-D tensors `[B, T, D]`; the importer's reduce path is rank-2 only. Also inherits the MHA failure. |

## Still on the S4 push (known loud-fail)

| op | typical source | status |
|---|---|---|
| `stablehlo.reduce` (standalone) | `.sum()`, `.mean()`, `.max()` along axis | pattern lowering: only inside RMSNorm/LayerNorm/softmax; any axes via the generic lowering |
| `stablehlo.cosine` / `stablehlo.sine` | RoPE | generic lowering |
| `stablehlo.compare` + `stablehlo.select` | `jnp.where`, causal masking | generic lowering |
| `stablehlo.gather` / `stablehlo.scatter` | embedding lookup, indexed updates | loud-fail (Flax Embed pattern only) |
| `stablehlo.slice` / `stablehlo.concatenate` | sequence splitting, attention-head extraction | generic lowering (any rank) |
| `stablehlo.iota` | range, mask construction | generic lowering |
| `stablehlo.erf` | exact GELU | loud-fail |
| multi-output return | `f(x) → (y1, y2)` | importer builds the fabric IR (one `fabric.collect` per return); CerebrasHLO's graph composer only emits one host output today. Loud-fail with workaround. |

## Dtype / shape limitations

- **Pattern lowering: f32 only** (i32 only as Embed indices). The
  generic lowering adds i32 and i1 compute, and f64 computed in f32. No
  bf16 or f16 yet.
- **Static shapes only.** Dynamic shape ops (`stablehlo.dynamic_*`)
  loud-fail.
- **No batching dims** on `dot_general`. Standard 2-D matmul only.
- **No sharding.** PJRT exposes one device; `pjit` / `shard_map` /
  `nn.partitioning` are out of scope (DESIGN.md §7, C6).

## Backend

- **`CEREBRASSTABLEHLO_BACKEND=simulator`** (opt-in): full path
  through `cerebrasstablehlo-translate` → CerebrasHLO Fabric pipeline →
  CSL → cslc (inside the cs_sdk Lima VM) → SdkRuntime simulator.
- **Default backend**: a host interpreter that round-trips arguments
  through PJRT for protocol-conformance testing. Doesn't exercise the
  importer or any of the patterns above.

Override the wafer geometry per-test via
`CEREBRASSTABLEHLO_FABRIC_DIMS=W,H`.

## Adding coverage

A new op for the generic lowering is one case in `PeGen::lowerOp` (or, for
an elementwise op, `scalarExpr`) in
`lib/Dialect/StablehloImport/Transforms/GenericLowering.cpp`; add it to
`test/generic_lowering_simulator_test.py`. Check the PE's scalar
semantics on the simulator first — float `!=` with NaN, `abs(-0.0)`,
signed `%` and `>>` on negative operands and `log` next to 1 all differ
from IEEE / two's complement (the prelude works around each).

A new pattern matcher lives entirely in
`lib/Dialect/StablehloImport/Transforms/StablehloToFabric.cpp` — see
`tryMatchRmsNorm` for the minimal template. A new standalone op
lowering also needs a `@<name>` kernel on the CerebrasHLO side (in
`lib/Emit/CslEmitter.cpp`): both the multi-rect graph-composer entry
and, if useful in isolation, a single-rect `matchUnarySingle` branch.
