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
| `stablehlo.reduce` (standalone) | `.sum()`, `.mean()`, `.max()` along axis | loud-fail (only matched inside RMSNorm/LayerNorm/softmax) |
| `stablehlo.cosine` / `stablehlo.sine` | RoPE | loud-fail |
| `stablehlo.compare` + `stablehlo.select` | `jnp.where`, causal masking | loud-fail |
| `stablehlo.gather` / `stablehlo.scatter` | embedding lookup, indexed updates | loud-fail |
| `stablehlo.slice` / `stablehlo.concatenate` | sequence splitting, attention-head extraction | loud-fail |
| `stablehlo.iota` | range, mask construction | loud-fail |
| `stablehlo.erf` | exact GELU | loud-fail |
| multi-output return | `f(x) → (y1, y2)` | importer builds the fabric IR (one `fabric.collect` per return); CerebrasHLO's graph composer only emits one host output today. Loud-fail with workaround. |

## Dtype / shape limitations

- **f32 only.** No bf16, no f16, no integer compute. JAX emits f32 by
  default for `jnp.float32` inputs; mixed-precision is not supported.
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

A new pattern matcher lives entirely in
`lib/Dialect/StablehloImport/Transforms/StablehloToFabric.cpp` — see
`tryMatchRmsNorm` for the minimal template. A new standalone op
lowering also needs a `@<name>` kernel on the CerebrasHLO side (in
`lib/Emit/CslEmitter.cpp`): both the multi-rect graph-composer entry
and, if useful in isolation, a single-rect `matchUnarySingle` branch.
