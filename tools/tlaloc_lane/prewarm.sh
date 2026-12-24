#!/bin/bash
# usage: prewarm.sh [-j N] <corpus dir>... — fill the plugin's cslc cache ahead of a
# simulator run (KNOWN_ISSUES §5): every program in the given corpus directories
# (dump_corpus.sh's <Class>/mlir_*.txt, POST dumps skipped) goes through the plugin's
# own compile (bin/cerebrasstablehlo-sim-compile: translate + cslc in the VM), N at a time
# (default 4). Programs the test then sends hit the cache instead of running cslc
# one after another. Same environment as the plugin (CEREBRASSTABLEHLO_CSLC_CACHE, ...).
# Prints one line per program (ok / fail) and a count.
# Exit status: 0 only if the find/xargs pipeline succeeded and no program
# failed; 1 otherwise (a failed prewarm must not look like a success).
set -o pipefail
source "$(dirname "$0")/env.sh"
jobs=4
if [ "${1:-}" = -j ]; then jobs=$2; shift 2; fi
tmp=$(mktemp -d "${TMPDIR:-/tmp}/prewarm.XXXXXX")
one() {  # <program file> <tmp dir>
  local f=$1 g="$2/$(echo "$1" | shasum | cut -c1-16).mlir"
  # The plugin converts pretty-printed StableHLO to the generic form first.
  if grep -qE '= (stablehlo|chlo)\.' "$f"; then
    "$CSH/.venv/bin/python" "$CSH/python/jax_plugins/cerebrasstablehlo/bytecode_to_text.py" < "$f" > "$g" 2>/dev/null || { echo "fail(convert) $f"; return; }
  else
    cp "$f" "$g"
  fi
  if "$CSH/build/bin/cerebrasstablehlo-sim-compile" "$g" > /dev/null 2> "$g.err"; then
    echo "ok $f"
  else
    echo "fail $f: $(grep -m1 . "$g.err" | cut -c1-120)"
  fi
}
export -f one; export CSH
for d in "$@"; do find "$d" -maxdepth 1 -name 'mlir_*.txt' ! -name '*POST*'; done | sort |
  xargs -P "$jobs" -I{} bash -c 'one "$1" "$2"' _ {} "$tmp" | tee "$tmp/results"
pipe_rc=$?
ok=$(grep -c '^ok' "$tmp/results" || true)
fail=$(grep -c '^fail' "$tmp/results" || true)
echo "prewarm: $ok ok, $fail failed"
rm -rf "$tmp"
[ "$pipe_rc" -eq 0 ] && [ "$fail" -eq 0 ]
