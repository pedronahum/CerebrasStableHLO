#!/bin/bash
# usage: regress.sh <logdir> — CerebrasStableHLO's Python suites, host mode then simulator, sequential.
source "$(dirname "$0")/env.sh"
logs=$(mkdir -p "$1" && cd "$1" && pwd)
cd "$CSH"
for t in pjrt_smoke pjrt_compile pjrt_elementwise pjrt_roundtrip pjrt_jax pjrt_jax_coverage pjrt_jax_training pjrt_jax_transformer; do
  env -u CEREBRASSTABLEHLO_BACKEND .venv/bin/python test/${t}_test.py > "$logs/$t.log" 2>&1; echo "$t rc=$?"
done
for t in pjrt_jax_simulator backward_pass transformer_block_simulator tiny_gpt_simulator generic_lowering_simulator indexing_simulator control_flow_simulator linalg_simulator windowed_simulator special_simulator narrow_types_simulator element_types_simulator chlo_simulator pe_quirks_simulator memory_simulator spmd_simulator spmd_review_simulator spmd_gated_delta_simulator; do
  [ -f test/${t}_test.py ] || continue
  .venv/bin/python test/${t}_test.py > "$logs/$t.log" 2>&1; echo "$t rc=$? $(tail -1 "$logs/$t.log" | cut -c1-80)"
done
