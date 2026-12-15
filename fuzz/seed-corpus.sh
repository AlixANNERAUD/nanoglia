#!/bin/sh
# Copies every `.tflite` file of `testdata/` into a corpus directory, to seed the target `load`.
# libFuzzer does not read the sub-directories of a corpus: each file gets a name made of its path.
# Usage: seed-corpus.sh [corpus directory, default corpus/load]
set -eu

destination="${1:-corpus/load}"
testdata="$(cd "$(dirname "$0")/../testdata" && pwd)"

mkdir -p "$destination"
find "$testdata" -name '*.tflite' | while read -r file; do
  name="$(printf '%s' "${file#"$testdata"/}" | tr '/' '-')"
  cp "$file" "$destination/$name"
done
echo "seed-corpus: $(find "$destination" -type f | wc -l) files in $destination"
