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

## Elementwise ops (S1, op-by-op)

| op | lowering | notes |
|---|---|---|
| `stablehlo.add` | `@add` | shapes must match (no implicit broadcast) |
| `stablehlo.multiply` | `@mul` | same |
| `stablehlo.subtract` | `@sub` | same |
| `stablehlo.divide` | `@div` | same |
| `stablehlo.maximum` | `@max` | same |
| `stablehlo.minimum` | `@min` | same |
| `stablehlo.dot_general` | `@gemm` | standard matmul only (no batching) |

Operand-shape mismatches (`a [N] + b [M, N]`) fail; JAX inserts an
explicit `broadcast_in_dim` for these and that op isn't standalone yet.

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

## Known loud-fail ops (S4 push)

Common things JAX emits that we don't yet lower:

| op | typical source | status |
|---|---|---|
| `stablehlo.constant` (standalone) | any `x * 2.0`, `relu`, `sigmoid` | loud-fail; usually expected to be absorbed by a higher-level matcher |
| `stablehlo.broadcast_in_dim` (standalone) | scalar-to-tensor, shape promotion | loud-fail |
| `stablehlo.reshape` | `.reshape()`, multi-head attention | loud-fail |
| `stablehlo.transpose` (standalone) | `.T`, weight transpose | loud-fail (only matched inside attention) |
| `stablehlo.reduce` (standalone) | `.sum()`, `.mean()`, `.max()` along axis | loud-fail (only matched inside RMSNorm/LayerNorm/softmax) |
| `stablehlo.tanh` (standalone) | `jnp.tanh`, `jax.nn.tanh` | loud-fail |
| `stablehlo.exponential` (standalone) | `jnp.exp` | loud-fail |
| `stablehlo.negate` (standalone) | unary `-x` | loud-fail |
| `stablehlo.sqrt` / `stablehlo.rsqrt` (standalone) | norms, RoPE | loud-fail |
| `stablehlo.cosine` / `stablehlo.sine` | RoPE | loud-fail |
| `stablehlo.compare` + `stablehlo.select` | `jnp.where`, causal masking | loud-fail |
| `stablehlo.gather` / `stablehlo.scatter` | embedding lookup, indexed updates | loud-fail |
| `stablehlo.slice` / `stablehlo.concatenate` | sequence splitting, attention-head extraction | loud-fail |
| `stablehlo.iota` | range, mask construction | loud-fail |
| `stablehlo.erf` | exact GELU | loud-fail |

## Functional-form patterns that fail today

| pattern | reason | workaround |
|---|---|---|
| `relu(x)` | `maximum(broadcast(0.0), x)` — no scalar-broadcast matcher | use `jnp.maximum(x, 0.0)` directly (same chain, same fail) |
| `sigmoid(x)` | `1 / (1 + exp(-x))` with broadcast(1.0) — no sigmoid matcher | inline as `1 / (1 + jnp.exp(-x))` (same chain, same fail) |
| `silu(x)` | `x * sigmoid(x)` — no silu matcher (standalone) | works inside `swiglu` decomposition |
| `x * 2.0` (scalar-tensor) | `multiply(x, broadcast(2.0))` — no scalar matcher | broadcast manually to a tensor of `2.0`s as a separate JAX input |
| `f(x) → (y1, y2)` | multi-output return | split into multiple `jax.jit`s |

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
