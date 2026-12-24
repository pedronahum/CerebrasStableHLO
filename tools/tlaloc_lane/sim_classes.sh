#!/bin/bash
# usage: sim_classes.sh <outdir> <TestClass>... — run tlaloc runtime-pjrt test classes on the
# wafer simulator, one Gradle call each (sequential: the plugin serializes simulator runs),
# copy the JUnit XMLs to <outdir> and print per-class counts and failures.
# TLALOC_LANE_TIMING=1: also write the plugin's timing log to <outdir>/<TestClass>.timing.jsonl
# and print its summary (timing.py; KNOWN_ISSUES §5). Each class's wall time goes to
# <outdir>/<TestClass>.wall either way. TLALOC_LANE_TIMEOUT bounds a class
# (default 43200 s = 12 h: the documented passing classes take up to ~11 h
# — KNOWN_ISSUES §5 — so the old 1500 s default killed them mid-run).
# TLALOC_LANE_PREWARM=1: first compile the class's corpus programs ($WORK/corpus_full/<Class>)
# into the cslc cache, TLALOC_LANE_PREWARM_JOBS (default 8) at a time (prewarm.sh); its wall
# time goes to <outdir>/<TestClass>.prewarm and is part of <TestClass>.wall.
# Executes go through the simulator server when CEREBRASSTABLEHLO_SIM_SERVER is set
# (tools/sim_server.sh start).
# Exit status: 0 only if every class's Gradle call succeeded, produced its JUnit XML, and
# results.py found no failures; 1 otherwise (timeout, Gradle error, missing XML, test failure).
source "$(dirname "$0")/env.sh"
out=$(mkdir -p "$1" && cd "$1" && pwd); shift
cd "$TLALOC" || exit 2
failed=0
for c in "$@"; do
  # A stale XML from an earlier run must not stand in for a missing one — neither in
  # tlaloc's build dir nor in this run's outdir.
  rm -f "runtime-pjrt/build/test-results/jvmTest/TEST-io.tlaloc.runtime.pjrt.$c.xml" \
        "$out/TEST-io.tlaloc.runtime.pjrt.$c.xml"
  tlog=; [ "${TLALOC_LANE_TIMING:-0}" = 1 ] && tlog="$out/$c.timing.jsonl" && rm -f "$tlog"
  t0=$(date +%s)
  if [ "${TLALOC_LANE_PREWARM:-0}" = 1 ] && [ -d "$WORK/corpus_full/io.tlaloc.runtime.pjrt.$c" ]; then
    CEREBRASSTABLEHLO_TIMING_LOG= "$HERE/prewarm.sh" -j "${TLALOC_LANE_PREWARM_JOBS:-8}" \
      "$WORK/corpus_full/io.tlaloc.runtime.pjrt.$c" > "$out/$c.prewarm.log" 2>&1 \
      || echo "PREWARM-FAIL $c (rc=$?; tests will compile on demand)"
    echo $(( $(date +%s) - t0 )) > "$out/$c.prewarm"
  fi
  CEREBRASSTABLEHLO_TIMING_LOG=$tlog CEREBRASSTABLEHLO_BACKEND=simulator TLALOC_TEST_PJRT_TARGET=cerebras \
    timeout "${TLALOC_LANE_TIMEOUT:-43200}" \
    ./gradlew :runtime-pjrt:jvmTest --tests "io.tlaloc.runtime.pjrt.$c" --rerun --console=plain -q > "$out/$c.log" 2>&1
  rc=$?
  echo $(( $(date +%s) - t0 )) > "$out/$c.wall"
  if [ "$rc" -eq 124 ]; then
    echo "TIMEOUT $c (killed after ${TLALOC_LANE_TIMEOUT:-43200} s)"; failed=1
  elif [ "$rc" -ne 0 ]; then
    echo "GRADLE-FAIL $c (rc=$rc; see $out/$c.log)"; failed=1
  fi
  # A stale XML from an earlier run must not stand in for a missing one (removed above).
  if ! cp "runtime-pjrt/build/test-results/jvmTest/TEST-io.tlaloc.runtime.pjrt.$c.xml" "$out/" 2>/dev/null; then
    echo "NOXML $c"; failed=1
  fi
done
python3 "$HERE/results.py" "$out" || failed=1
if [ "${TLALOC_LANE_TIMING:-0}" = 1 ]; then
  for c in "$@"; do
    [ -s "$out/$c.timing.jsonl" ] || continue
    echo "== $c ($(cat "$out/$c.wall") s wall$([ -f "$out/$c.prewarm" ] && echo ", of which prewarm $(cat "$out/$c.prewarm") s"))"
    python3 "$HERE/timing.py" --wall "$(cat "$out/$c.wall")" "$out/$c.timing.jsonl"
  done
fi
exit "$failed"
