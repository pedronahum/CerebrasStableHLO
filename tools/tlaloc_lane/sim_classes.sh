#!/bin/bash
# usage: sim_classes.sh <outdir> <TestClass>... — run tlaloc runtime-pjrt test classes on the
# wafer simulator, one Gradle call each (sequential: the plugin serializes simulator runs),
# copy the JUnit XMLs to <outdir> and print per-class counts and failures.
# TLALOC_LANE_TIMING=1: also write the plugin's timing log to <outdir>/<TestClass>.timing.jsonl
# and print its summary (timing.py; KNOWN_ISSUES §5). Each class's wall time goes to
# <outdir>/<TestClass>.wall either way. TLALOC_LANE_TIMEOUT (default 1500 s) bounds a class.
source "$(dirname "$0")/env.sh"
out=$(mkdir -p "$1" && cd "$1" && pwd); shift
cd "$TLALOC"
for c in "$@"; do
  # A stale XML from an earlier run must not stand in for a missing one.
  rm -f "runtime-pjrt/build/test-results/jvmTest/TEST-io.tlaloc.runtime.pjrt.$c.xml"
  tlog=; [ "${TLALOC_LANE_TIMING:-0}" = 1 ] && tlog="$out/$c.timing.jsonl" && rm -f "$tlog"
  t0=$(date +%s)
  CEREBRASSTABLEHLO_TIMING_LOG=$tlog CEREBRASSTABLEHLO_BACKEND=simulator TLALOC_TEST_PJRT_TARGET=cerebras \
    timeout "${TLALOC_LANE_TIMEOUT:-1500}" \
    ./gradlew :runtime-pjrt:jvmTest --tests "io.tlaloc.runtime.pjrt.$c" --rerun --console=plain -q > "$out/$c.log" 2>&1
  echo $(( $(date +%s) - t0 )) > "$out/$c.wall"
  cp "runtime-pjrt/build/test-results/jvmTest/TEST-io.tlaloc.runtime.pjrt.$c.xml" "$out/" 2>/dev/null || echo "NOXML $c"
done
python3 "$HERE/results.py" "$out"
if [ "${TLALOC_LANE_TIMING:-0}" = 1 ]; then
  for c in "$@"; do
    [ -s "$out/$c.timing.jsonl" ] || continue
    echo "== $c ($(cat "$out/$c.wall") s wall)"
    python3 "$HERE/timing.py" --wall "$(cat "$out/$c.wall")" "$out/$c.timing.jsonl"
  done
fi
