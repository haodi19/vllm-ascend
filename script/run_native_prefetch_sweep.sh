#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run from the repository with env.sh already sourced. Preserve every result.
set -u
NPU=${1:?physical NPU required}
OUT=${2:?new absolute output directory required}
mkdir "$OUT" || exit 1
STATUS=0
for ROUND in 01 02; do
  if [ "$ROUND" = 01 ]; then
    VARIANTS=(baseline prefetch2 prefetch3 prefetch4 prefetch6 prefetch8)
  else
    VARIANTS=(prefetch8 prefetch6 prefetch4 prefetch3 prefetch2 baseline)
  fi
  python -u -B script/run_native_overlap_suite.py \
    --npu "$NPU" --tokens 5 128 --variant "${VARIANTS[@]}" \
    --port 8156 --timing-port 18156 --output-root "$OUT/round_$ROUND" || STATUS=1
  python -u -B script/verify_native_prefetch_loads.py --root "$OUT/round_$ROUND" || STATUS=1
done
{
  printf 'PREFETCH_CAP_SWEEP exit=%s; caps=1,2,3,4,6,8; two reversed-order rounds\n' "$STATUS"
  printf 'Primary=unprofiled Decode. Expert counts are from separate profile requests.\n'
  printf 'Select best observed cap per output length; two rounds do not establish a universal optimum.\n'
  for ROUND in 01 02; do
    printf '\n===== ROUND %s =====\n' "$ROUND"
    if [ -f "$OUT/round_$ROUND/summary.txt" ]; then
      cat "$OUT/round_$ROUND/summary.txt"
    else
      printf 'MISSING ROUND SUMMARY\n'
    fi
  done
} > "$OUT/summary.txt"
printf 'SWEEP_EXIT=%s SUMMARY_FILE=%s/summary.txt\n' "$STATUS" "$OUT"
exit "$STATUS"
