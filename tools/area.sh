#!/usr/bin/env bash
# Measures how much logic the chip needs, using Yosys (a synthesis tool that
# turns Verilog into basic logic gates and counts them).
#
#   bash tools/area.sh        writes results/area.csv
#
# Part 1 measures the two building blocks on their own:
#   one multiply-add lane (mac_array with 1 lane) and one shrink unit (requant).
# Part 2 measures the whole nn_core at 1 to 32 lanes, for v1 (one shrink unit
# per lane) and v2 (one shared shrink unit). The weight memories are left as
# memory blocks and not counted, because on a real chip they would be
# separate SRAM or ROM, not logic gates.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results build
GATES="AND,NAND,OR,NOR,XOR,XNOR,ANDNOT,ORNOT,MUX"

cells() {   # count every cell in a Yosys report except memory blocks
  awk '/^ +\$/ && !/\$mem/ {s+=$2} END {print s}' "$1"
}

echo "== Part 1: building blocks =="
yosys -q -p "read_verilog rtl/mac_array.v; chparam -set LANES 1 mac_array; \
             synth -top mac_array -flatten; abc -g $GATES; opt_clean; \
             tee -q -o build/stat_one_lane.txt stat"
yosys -q -p "read_verilog rtl/requant.v; synth -top requant -flatten; \
             abc -g $GATES; opt_clean; tee -q -o build/stat_requant.txt stat"
echo "one multiply-add lane: $(cells build/stat_one_lane.txt) cells"
echo "one shrink unit:       $(cells build/stat_requant.txt) cells"

echo
echo "== Part 2: the whole core =="
echo "lanes,v1_cells,v2_cells" > results/area.csv
printf "%-6s %-9s %-9s %s\n" lanes v1 v2 saving
for L in 1 2 4 8 16 32; do
  python3 model/export.py --lanes "$L" > /dev/null
  for SH in 0 1; do
    yosys -q -p "read_verilog -Ibuild/L$L rtl/nn_core.v rtl/mac_array.v rtl/requant.v; \
                 chparam -set SHARE_RQ $SH nn_core; hierarchy -top nn_core; \
                 proc; flatten; opt; memory -nomap; opt; \
                 techmap; opt; abc -g $GATES; opt_clean; \
                 tee -q -o build/stat_core_L${L}_s$SH.txt stat" 2>/dev/null
  done
  C1=$(cells build/stat_core_L${L}_s0.txt)
  C2=$(cells build/stat_core_L${L}_s1.txt)
  SAVE=$(python3 -c "print(f'{100 * (1 - $C2 / $C1):+.0f}%'.replace('+', '-', 1) if $C2 < $C1 else f'+{100 * ($C2 / $C1 - 1):.0f}%')")
  printf "%-6s %-9s %-9s %s\n" "$L" "$C1" "$C2" "$SAVE"
  echo "$L,$C1,$C2" >> results/area.csv
done
python3 model/export.py --lanes 16 > /dev/null
