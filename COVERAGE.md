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
- All dtypes are `f32` unless stated. The pattern lowering is f32-only;
  the generic lowering's types are in its table below.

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
| element types | `f32`, `f64` (computed in f32), `bf16`, `f16`, `f8E4M3FN`, `f8E5M2`, `f4E2M1FN`, `i64`, `i32`, `i16`, `i8`, `ui64`, `ui32`, `ui16`, `ui8`, `i1` | i1 lives on the device as 0/1 words; the plugin packs/unpacks host booleans. f64 is held and computed as f32 on the wafer (DESIGN.md §3.4): arguments narrowed to the nearest f32, results widened; an f64 constant f32 cannot hold (it would become ±inf or 0) and `bitcast_convert` of f64 are typed errors; `CEREBRASSTABLEHLO_F64=error` makes any f64 a typed error. The narrow floats live in f32 words and i8 / ui8 / i16 / ui16 in i32 words, rounded back to the type after every op that makes new values (elementwise inline; dots, reductions and convolutions accumulate wide and round once, as XLA does); ui32 / ui64 hold the bit pattern of an i32 / i64 word and use unsigned divide / remainder / min / max / compare / convert; i64 is a 64-bit CSL word (two host words). Rounding follows XLA's `convert` (ties to even; bf16 / f16 / f8E5M2 overflow → ±inf, f8E4M3FN → NaN, f4E2M1FN saturates at 6 and NaN → −0; float → integer truncates and saturates, NaN → 0). Complex and other types are typed errors naming the type. |
| shapes | any static rank, rank-0 included | zero-element tensors loud-fail |
| constants | splat and dense, any shape | splats inline as scalars; dense constants become captured host inputs |
| arithmetic | `add` `subtract` `multiply` `divide` `remainder` `maximum` `minimum` `power` `atan2` `negate` `abs` `sign` | integer ops wrap; integer `divide`/`remainder` by 0 give -1 / the dividend; `INT_MIN / -1` wraps; f32 min/max propagate NaN; f32 `remainder` is exact (fmod) |
| bitwise | `and` `or` `xor` `not` `shift_left` `shift_right_logical` `shift_right_arithmetic` `popcnt` `count_leading_zeros` | every integer type and i1; shifts by the width or more follow the spec; arithmetic shifts of unsigned types shift the bit pattern (XLA) |
| math | `exponential` `log` `sqrt` `rsqrt` `sine` `cosine` `tan` `tanh` `logistic` `exponential_minus_one` `log_plus_one` `floor` `ceil` `round_nearest_even` `round_nearest_afz` `cbrt` `is_finite` | f32; CSL `<math>` plus helpers in the program prelude |
| special functions | `chlo.lgamma` `chlo.digamma` `chlo.polygamma` `chlo.zeta` `chlo.erf` `chlo.erfc` `chlo.erf_inv` `chlo.asin` `chlo.acos` `chlo.atan` `chlo.sinh` `chlo.cosh` `chlo.asinh` `chlo.acosh` `chlo.atanh` `chlo.tan` `chlo.square` `chlo.conj` `chlo.next_after` `chlo.is_inf` `chlo.is_pos_inf` `chlo.is_neg_inf` `chlo.top_k` | prelude helpers expanded as XLA legalizes them (Lanczos with reflection; Hurwitz zeta by Euler–Maclaurin; erf / erfc rational fits, Giles' erf_inv, inverse trig / hyperbolic through atan2 / log1p / expm1); within a few f32 ulps of XLA:CPU; poles, ±inf and NaN as XLA. top_k orders floats in totalOrder, ties by index, as XLA. `chlo.bessel_i1e` is still a typed error |
| logic | `compare` (FLOAT / SIGNED / UNSIGNED / TOTALORDER, all six directions) `select` `clamp` | TOTALORDER (f32) compares integer keys in IEEE totalOrder |
| conversion | `convert` between every supported type; `bitcast_convert` f32 ↔ i32 / ui32, i64 ↔ ui64, ui16 / i16 ↔ f16 / bf16, ui8 / i8 ↔ f8E4M3FN / f8E5M2, i8 ↔ ui8, ui8 / i8 → 2 × f4E2M1FN | bit-exact with XLA:CPU (test/element_types_simulator_test.py, narrow_types_simulator_test.py); f32 ↔ f64 is the identity on the device |
| shape | `iota` `broadcast_in_dim` `reshape` `transpose` `slice` `pad` (edge, negative, interior) `concatenate` `reverse` | `broadcast_in_dim` / `transpose` / `slice` are strided views read in place (no buffer) |
| reduction | `reduce` over any set of axes, any number of operands | the body is compiled to scalar code (sum / max / min / argmax-style compare+select bodies all work); it may read scalars defined outside it |
| sorting | `sort` along any dimension, any number of operands | stable insertion sort; the comparator runs as scalar code (JAX's TOTALORDER float comparator, FLOAT / SIGNED comparators, descending orders) |
| linear algebra | `cholesky` (lower / upper) `triangular_solve` (left_side, lower, transpose_a NO_TRANSPOSE / TRANSPOSE / ADJOINT, unit_diagonal) | any batch dims; only the named triangle is read; cholesky zeroes the other triangle and returns an all-NaN matrix for a non-positive or NaN pivot (as XLA); LU / QR / eigh arrive as `while` loops over the ops in this table |
| contraction | `dot_general` with any batching and contracting dimensions | float or integer, accumulated in the result's word (narrow floats in f32, rounded once; narrow integers wrapped once) |
| windowed | `convolution` `reduce_window` | convolution: strides, padding (negative crops), lhs / rhs dilation, `window_reversal`, `feature_group_count`, `batch_group_count`, any layout, f32 or i32. reduce_window: N operands, base / window dilation, padding; a tap in the padding or a dilation hole is skipped (XLA's behaviour; the spec text would apply the body to the init value there, which differs only for a non-identity init) |
| indexing | `gather` `scatter` `dynamic_slice` `dynamic_update_slice` | indices of any integer type (i8 … i64, ui8 … ui64; ui32 / ui64 read unsigned, i64 whole). gather / dynamic_slice / dynamic_update_slice clamp the start into the operand; scatter drops an update window that does not fit (as XLA does); any scatter update computation (set, add, max, multi-operand); operand / index batching dims supported |
| control flow | `while` `if` `case` | rolled loops on the PE, static or data-dependent trip count; any condition and body the rest of this table covers, nested loops and branches, outer values read from regions; pass-through (loop-invariant) slots read their init in place; a case index outside [0, N) runs the last branch |

Not yet: ops outside this table (e.g. `fft`, `rng` ops, `custom_call`,
`chlo.bessel_i1e`) are typed errors naming the op. Tensors of more than
2^15 - 1 elements are fine as long as they are never stored on one PE
(views and splats; such PEs use i32 indices).

### Results that do not fit one PE: SPMD groups (DESIGN.md §3.5)

A result whose PE would need more than the 47 KB a PE links with (48 KB of PE memory minus the 1 KB task table) runs on a
group of P PEs (P = 2 … 384, the smallest whose ranks fit), each holding a
block of every big value. Results whose cones share a split value or a
loop share one group. Results that fit one PE are compiled exactly as
before (checked byte for byte over the corpus).

| area | split across the group | otherwise |
|---|---|---|
| elementwise, iota, convert, select, compare | local in the operands' blocks; cheap ops of replicated values are recomputed where read | — |
| broadcast_in_dim, transpose, reshape | views of the block; a reshape that splits / merges a blocked dimension with whole blocks | redistributed through the group |
| slice, pad, concatenate, reverse | local when split dimensions stay in place | moved block by block; a strided slice or a reverse along a split dimension gathers the operand whole (as sort); interior padding of a split operand only within the replication threshold, else a typed error |
| reduce | over unsplit dimensions locally; over a split one: partials combined (max / min / and / or with any init, add / multiply / xor with their identity) | gathered whole when small enough, else a typed error |
| dot_general | batch, free and contracted dimensions split; partial products combined; or one operand streamed past the other a block per round | — |
| gather, dynamic_slice | windows pulled from the blocks as they go round; a dynamic_slice as a box move by its start | — |
| scatter, dynamic_update_slice | each rank applies the updates landing in its block | — |
| sort, cholesky | along batch dimensions | operand gathered whole when small enough, else a typed error |
| triangular_solve | batch dimensions; left / lower / op(a) = a also with rows split (blocked forward substitution) | as sort |
| while, if, case | carried values keep one placement; conditions are replicated | — |

Limits: a group's ranks must each fit (lower bound over 47 KB on every
group size up to 384: typed error naming the size; bounds measured with
cslc, `tools/pe_size/calibrate_spmd.py`). Under the simulator backend a
group whose bounds straddle the limit is left to cslc's link, and the
plugin tries the next candidate when a link runs out of memory. A `sort` (or other op
needing an operand whole) gathers it onto every rank when it holds at most
4096 words (or the replication threshold, if larger); a bigger one is a
typed error ("needs its operand ... whole on every rank").
Simulation time grows with P: a rotation has up to P rounds, each
crossing the whole group (about 70 cycles per rank per round), unless
source and destination share leading digits, when every segment of ranks
sharing them runs its own rounds at once.

### tlaloc device suite on the simulator

Measured 2026-10-13 with `TLALOC_TEST_PJRT_TARGET=cerebras
CEREBRASSTABLEHLO_BACKEND=simulator`, over the whole of tlaloc's
`runtime-pjrt` jvmTest, one Gradle call per class (`PjrtVmapTest` one per
method). There are 213 tests in 66 classes:

| | pass | skip | fail |
|---|---|---|---|
| Cerebras, WSE simulator | 134 | 68 | 11 |
| Metal (MetalHLO), for comparison | 147 | 66 | 0 |

- **Skips.** 66 of the 68 skips are the same tests Metal skips: CUDA-, TPU- and
  KPTX-only tests, benchmarks, and the checks that need double precision.
  The other 2 are tlaloc's dispatch-rate tests, which skip on the
  simulator by name (`TestBackend.isWaferSimulator`).
- **Failures.** All 11 are typed importer errors about scale: a result
  that needs more than one PE's memory (118 KB to 3 MB of buffers). None is
  a wrong result. Re-measured after the PE memory change (same counts).
  They are:
  - `PjrtBlockwisePagedAttentionTest`: 2 of 4 (400x16x2x8 and 300x16x2x8 KV caches).
  - `PjrtGatedDeltaOpsTest`: 2 of 4 (3x400x48 and 4x64x160 states).
  - `PjrtMoeExpertsTest`: 3 of 3 (16x64x64 expert weights).
  - `PjrtQwen35MoeParityTest`: 2 of 2 (236 KB and 298 KB on one PE).
  - `PjrtCausalLmTrainingTest`: 2 of 2 (117 KB and 187 KB on one PE).
- **Every other class with device tests passes all of them.** That includes
  convolutions (`PjrtConvSmokeTest`, `PjrtConvTransposeSmokeTest`), pooling
  (`PjrtPoolingSmokeTest`), the special functions
  (`PjrtLgammaDigammaSmokeTest`, `PjrtPolygammaSmokeTest`), the narrow
  types (`PjrtBf16SmokeTest`, `PjrtMixedPrecisionSmokeTest`,
  `PjrtNarrowFloatTest`, `PjrtFp8KvCacheTest`), `PjrtF64OpsTest`,
  `PjrtLinalgTest` (8 pass, 3 double-precision skips), `PjrtVmapTest`
  (10 of 10), `PjrtRngSmokeTest`, the paged-attention and KV-cache classes,
  and `PjrtBoundedTrainingTest`.
- **Simulation is slow.** Each result recomputes its whole cone on one PE
  with scalar loops, so long classes take a while:
  - `PjrtBoundedTrainingTest`: about 1000 s.
  - `PjrtLinalgTest`: about 900 s.
  - The batched QR / eigh method of `PjrtVmapTest`: about 2150 s.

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
`test/windowed_simulator_test.py` covers `convolution` (every attribute,
several layouts, i32) and `reduce_window` (dilations, padding, a
non-identity init, two operands); `test/special_simulator_test.py` the
CHLO special functions; `test/narrow_types_simulator_test.py` bf16 /
f8E4M3FN / i8 / ui8 (converts bit for bit, arithmetic, wraparound,
saturation, bitcasts, host boundary) — all against XLA:CPU.
`test/linalg_simulator_test.py` covers `cholesky` (both triangles, batched,
NaN in the unread triangle, non-positive-definite input), every
`triangular_solve` attribute combination, `sort` (JAX's comparators, NaN,
signed zeros, ties) and f64 computed in f32, against XLA:CPU.
`test/memory_simulator_test.py` covers in-place updates after loops and
branches and into dying host inputs, the PE memory bounds (a PE with
43 KB of buffers that links, one cslc cannot fit reported as a typed
error) and i32 indices over tensors of more than 2^15 − 1 elements.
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
| `stablehlo.gather` / `stablehlo.scatter` | embedding lookup, indexed updates | pattern lowering: Flax Embed only; generic lowering: any |
| `stablehlo.slice` / `stablehlo.concatenate` | sequence splitting, attention-head extraction | generic lowering (any rank) |
| `stablehlo.iota` | range, mask construction | generic lowering |
| `chlo.erf` | exact GELU | generic lowering |
| multi-output return | `f(x) → (y1, y2)` | pattern lowering loud-fails; the generic lowering supports multiple results — measured: GatedDeltaOps' 64-token program (4 results) matches XLA:CPU on the simulator (KNOWN_ISSUES §1) |

## Dtype / shape limitations

- **Pattern lowering: f32 only** (i32 only as Embed indices). The
  generic lowering adds every integer type up to 64 bits, i1, bf16, f16,
  f8E4M3FN, f8E5M2 and f4E2M1FN compute, and f64 computed in f32.
- **Static tensor shapes only** (no dynamic dimensions). The
  `dynamic_slice` / `dynamic_update_slice` ops are supported (indexing row
  above); other `stablehlo.dynamic_*` ops (e.g. `dynamic_pad`) loud-fail.
- **Pattern lowering: no batching dims** on `dot_general` (standard 2-D
  matmul only); the generic lowering handles any batching (contraction row
  above).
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
semantics on the simulator first — float `!=` with NaN, `abs(-0.0)`, signed `>>` by
a runtime amount, f32 → i32 of NaN, f32 → u32 and f32 → i64 from 2^31
all differ from IEEE / two's complement (the prelude works around each;
`test/pe_quirks_simulator_test.py` checks the quirks are still there and
the helpers right).

A new pattern matcher lives entirely in
`lib/Dialect/StablehloImport/Transforms/StablehloToFabric.cpp` — see
`tryMatchRmsNorm` for the minimal template. A new standalone op
lowering also needs a `@<name>` kernel on the CerebrasHLO side (in
`lib/Emit/CslEmitter.cpp`): both the multi-rect graph-composer entry
and, if useful in isolation, a single-rect `matchUnarySingle` branch.
