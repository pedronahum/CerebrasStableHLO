#!/bin/bash
# usage: coverage.sh <out.txt> — run the importer on every corpus program (pretty -> generic
# text, then cerebrasstablehlo-translate) and print OK/total plus a first-error histogram.
# Exit status: 0 only if every program imported; 1 if any FAILED.
source "$(dirname "$0")/env.sh"
out=$(cd "$(dirname "$1")" && pwd)/$(basename "$1"); : > "$out"
cd "$WORK"; mkdir -p cgenf
# Process substitution keeps the loop in this shell and reads filenames
# line-by-line; `for f in $(find ...)` word-splits and glob-expands paths
# containing spaces.
while IFS= read -r f; do
  g=cgenf/$(echo "$f" | sed 's#corpus_full/io.tlaloc.runtime.pjrt.##; s#corpus_full/##' | tr '/' '_')
  if [ ! -s "$g" ]; then
    if ! "$CSH/.venv/bin/python" -I "$CSH/python/jax_plugins/cerebrasstablehlo/bytecode_to_text.py" < "$f" > "$g" 2>/dev/null; then
      echo "CONVERT-FAIL $f" >> "$out"; rm -f "$g"; continue; fi
  fi
  tmp=$(mktemp -d "$WORK/cgenf/t.XXXX")
  r=$("$CSH/build/bin/cerebrasstablehlo-translate" "$g" -o "$tmp" --fabric-dims "${DIMS:-32,12}" 2>&1)
  if [ $? -eq 0 ]; then echo "OK $f" >> "$out"; else echo "FAIL $f :: $(echo "$r" | grep -m1 -o 'error: .*' | cut -c1-160)" >> "$out"; fi
  rm -rf "$tmp"
done < <(find corpus_full -name 'mlir_[0-9]*.txt' | sort)
ok=$(grep -c '^OK' "$out" || true)
total=$(wc -l < "$out")
echo "OK: $ok / $total"
grep -v '^OK' "$out" | sed 's/.*:: //' | sed -E "s/op '([^']*)'.*/op '\1'/" | sort | uniq -c | sort -rn | head -"${TOP:-40}"
[ "$ok" -eq "$total" ]
