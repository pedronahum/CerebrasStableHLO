#!/bin/bash
# usage: coverage.sh <out.txt> — run the importer on every corpus program (pretty -> generic
# text, then cerebrasstablehlo-translate) and print OK/total plus a first-error histogram.
source "$(dirname "$0")/env.sh"
out=$(cd "$(dirname "$1")" && pwd)/$(basename "$1"); : > "$out"
cd "$WORK"; mkdir -p cgenf
for f in $(find corpus_full -name 'mlir_[0-9]*.txt' | sort); do
  g=cgenf/$(echo "$f" | sed 's#corpus_full/io.tlaloc.runtime.pjrt.##; s#corpus_full/##' | tr '/' '_')
  if [ ! -s "$g" ]; then
    if ! "$CSH/.venv/bin/python" -I "$CSH/python/jax_plugins/cerebrasstablehlo/bytecode_to_text.py" < "$f" > "$g" 2>/dev/null; then
      echo "CONVERT-FAIL $f" >> "$out"; rm -f "$g"; continue; fi
  fi
  tmp=$(mktemp -d "$WORK/cgenf/t.XXXX")
  r=$("$CSH/build/bin/cerebrasstablehlo-translate" "$g" -o "$tmp" --fabric-dims "${DIMS:-32,12}" 2>&1)
  if [ $? -eq 0 ]; then echo "OK $f" >> "$out"; else echo "FAIL $f :: $(echo "$r" | grep -m1 -o 'error: .*' | cut -c1-160)" >> "$out"; fi
  rm -rf "$tmp"
done
echo "OK: $(grep -c '^OK' "$out") / $(wc -l < "$out")"
grep -v '^OK' "$out" | sed 's/.*:: //' | sed -E "s/op '([^']*)'.*/op '\1'/" | sort | uniq -c | sort -rn | head -"${TOP:-40}"
