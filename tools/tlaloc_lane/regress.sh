#!/bin/bash
# usage: regress.sh <logdir> — CerebrasStableHLO's Python suites, host mode then simulator, sequential.
# Exit status: 0 only if every suite ran and passed; 1 if any suite failed, was missing, or
# could not run. Per-suite logs and rc lines go to <logdir> and stdout either way.
source "$(dirname "$0")/env.sh"
logs=$(mkdir -p "$1" && cd "$1" && pwd)
cd "$CSH" || exit 2
failed=0
for t in pjrt_smoke pjrt_compile pjrt_elementwise pjrt_roundtrip pjrt_jax pjrt_jax_coverage pjrt_integer_semantics pjrt_buffer_lifetime pjrt_jax_training pjrt_jax_transformer; do
  if [ ! -f "test/${t}_test.py" ]; then echo "$t MISSING (no test/${t}_test.py)"; failed=1; continue; fi
  env -u CEREBRASSTABLEHLO_BACKEND .venv/bin/python test/${t}_test.py > "$logs/$t.log" 2>&1
  rc=$?
  echo "$t rc=$rc"
  [ "$rc" -eq 0 ] || failed=1
done
for t in pjrt_jax_simulator pjrt_simulator_types backward_pass transformer_block_simulator tiny_gpt_simulator generic_lowering_simulator indexing_simulator control_flow_simulator linalg_simulator windowed_simulator special_simulator narrow_types_simulator element_types_simulator chlo_simulator pe_quirks_simulator memory_simulator spmd_simulator spmd_review_simulator spmd_gated_delta_simulator; do
  if [ ! -f "test/${t}_test.py" ]; then echo "$t MISSING (no test/${t}_test.py)"; failed=1; continue; fi
  .venv/bin/python test/${t}_test.py > "$logs/$t.log" 2>&1
  rc=$?
  echo "$t rc=$rc $(tail -1 "$logs/$t.log" | cut -c1-80)"
  [ "$rc" -eq 0 ] || failed=1
done
# Flax probe (31 cases: Linen + NNX) — a probe script, not a *_test.py file.
if [ ! -f "test/flax_probe.py" ]; then echo "flax_probe MISSING"; failed=1; else
  .venv/bin/python test/flax_probe.py > "$logs/flax_probe.log" 2>&1
  rc=$?
  echo "flax_probe rc=$rc $(tail -1 "$logs/flax_probe.log" | cut -c1-80)"
  [ "$rc" -eq 0 ] || failed=1
fi
if [ "$failed" -ne 0 ]; then
  echo "regress.sh: FAILURES — see $logs"
  exit 1
fi
echo "regress.sh: all suites passed"
