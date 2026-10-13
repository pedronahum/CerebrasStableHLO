#!/bin/bash
# usage: sim_classes.sh <outdir> <TestClass>... — run tlaloc runtime-pjrt test classes on the
# wafer simulator, one Gradle call each (sequential: the plugin serializes simulator runs),
# copy the JUnit XMLs to <outdir> and print per-class counts and failures.
source "$(dirname "$0")/env.sh"
out=$(mkdir -p "$1" && cd "$1" && pwd); shift
cd "$TLALOC"
for c in "$@"; do
  # A stale XML from an earlier run must not stand in for a missing one.
  rm -f "runtime-pjrt/build/test-results/jvmTest/TEST-io.tlaloc.runtime.pjrt.$c.xml"
  CEREBRASSTABLEHLO_BACKEND=simulator TLALOC_TEST_PJRT_TARGET=cerebras timeout 1500 \
    ./gradlew :runtime-pjrt:jvmTest --tests "io.tlaloc.runtime.pjrt.$c" --rerun --console=plain -q > "$out/$c.log" 2>&1
  cp "runtime-pjrt/build/test-results/jvmTest/TEST-io.tlaloc.runtime.pjrt.$c.xml" "$out/" 2>/dev/null || echo "NOXML $c"
done
python3 "$HERE/results.py" "$out"
