#!/bin/bash
# Dump every StableHLO program tlaloc's runtime-pjrt suite sends, per test class, by
# running the suite on Metal with METALHLO_DUMP_MLIR (needs the sibling MetalHLO
# plugin built). Output: $WORK/corpus_full/<Class>/mlir_*.txt and $WORK/corpus_full_xml.
# Needs GNU coreutils `timeout` on PATH (macOS: brew install coreutils; it is
# /opt/homebrew/bin/timeout here).
# Exit status: 0 only if every class's Gradle call succeeded; 1 otherwise.
source "$(dirname "$0")/env.sh"
cd "$TLALOC"
mkdir -p "$WORK/corpus_full" "$WORK/corpus_full_xml"
failed=0
# Process substitution keeps the loop in this shell (so `failed` persists)
# and reads filenames line-by-line; `for f in $(find ...)` word-splits.
while IFS= read -r f; do
  c=$(echo "$f" | sed 's#.*/kotlin/##; s#\.kt$##; s#/#.#g'); b=$(basename "$c")
  mkdir -p "$WORK/corpus_full/$b"
  METALHLO_DUMP_MLIR=$WORK/corpus_full/$b TLALOC_TEST_PJRT_TARGET=metal timeout 1200 \
    ./gradlew :runtime-pjrt:jvmTest --tests "$c" --rerun --console=plain -q > "$WORK/corpus_full/$b.log" 2>&1 \
    || { echo "GRADLE-FAIL $b (rc=$?; see $WORK/corpus_full/$b.log)"; failed=1; }
  cp runtime-pjrt/build/test-results/jvmTest/TEST-*.xml "$WORK/corpus_full_xml/" 2>/dev/null
  echo "$b $(ls "$WORK/corpus_full/$b" | grep -v POST | wc -l)"
done < <(find runtime-pjrt/src/jvmTest/kotlin -name '*Test.kt' ! -name 'Scratch*' | sort)
[ "$failed" -eq 0 ]
