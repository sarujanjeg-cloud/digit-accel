#!/usr/bin/env bash
# Builds the chip at 1, 2, 4, 8, 16 and 32 lanes, in both versions, runs
# 5 test digits through each, and records the clock cycles per digit.
#   v1 = one shrink unit per lane     v2 = one shared shrink unit
#   bash tools/sweep.sh        writes results/sweep.csv
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
echo "lanes,version,cycles,result" > results/sweep.csv
printf "%-6s %-8s %-8s %s\n" lanes version cycles result
for L in 1 2 4 8 16 32; do
  for V in 1 2; do
    SH=$((V - 1))
    out=$(make -s -C tb TOP=nn_core LANES=$L SHARE_RQ=$SH NN_IMAGES=5 \
          COCOTB_RESULTS_FILE=results_L${L}_v$V.xml 2>&1 || true)
    cycles=$(echo "$out" | grep -o "took [0-9]* clock" | grep -o "[0-9]*" || echo "?")
    if echo "$out" | grep -q "FAIL=0"; then res=PASS; else res=FAIL; fi
    printf "%-6s %-8s %-8s %s\n" "$L" "v$V" "$cycles" "$res"
    echo "$L,$V,$cycles,$res" >> results/sweep.csv
  done
done
