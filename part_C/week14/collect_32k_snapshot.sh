#!/usr/bin/env bash
set -euo pipefail

# Run from repository root on the Mac where the successful experiment was executed.
repo_root="$(git rev-parse --show-toplevel)"
cd "$repo_root"
source_dir="part_C/week15_integration"
target_dir="part_C/week14"

for file in run_real_kv_blockwise.py blockwise_attention.py data_bridge.py; do
  if [[ ! -f "$source_dir/$file" ]]; then
    echo "Missing source: $source_dir/$file" >&2
    exit 1
  fi
done

mkdir -p "$target_dir/test" "$target_dir/output"
for file in run_real_kv_blockwise.py blockwise_attention.py data_bridge.py; do
  cp -p "$source_dir/$file" "$target_dir/$file"
  echo "Copied exact Mac source: $source_dir/$file -> $target_dir/$file"
done
if [[ -f "$source_dir/test/test_blockwise_integration.py" ]]; then
  cp -p "$source_dir/test/test_blockwise_integration.py" "$target_dir/test/test_blockwise_integration.py"
fi

old="$source_dir/output/7b_fp16_32k.json"
if [[ -f "$old" ]]; then
  cp -p "$old" "$target_dir/output/7b_fp16_32k.json"
  echo "Copied real result: $old"
else
  echo "WARN: actual 32K JSON not found: $old" >&2
  echo "      The progress document is based on the terminal output only." >&2
fi

echo "Week14 source snapshot is ready. Run tests and inspect git diff before committing."
