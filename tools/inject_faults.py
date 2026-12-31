"""Fault injection: break the Verilog on purpose and check the tests notice.

    python3 tools/inject_faults.py

Passing tests only mean something if they would FAIL on a broken design.
This script makes 10 copies of rtl/, puts one deliberate bug in each copy,
runs the nn_core tests on it, and reports whether the tests caught it.

  CAUGHT  = at least one test failed, so the tests noticed the bug (good)
  MISSED  = every test still passed, so the tests have a blind spot

Your real rtl/ folder is never changed: the copies go in build/faults/.
"""

import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# (name, file, exact text to find, what to replace it with, what the bug means)
FAULTS = [
    ("no_rounding", "requant.v",
     "ROUND = 49'sd1 <<< (S - 1);", "ROUND = 49'sd0;",
     "shrink step always rounds down instead of to nearest"),
    ("no_relu", "requant.v",
     "h = 7'd0;                 // ReLU: negative -> 0", "h = shifted[6:0];",
     "negative totals are not set to 0"),
    ("skip_last_input", "nn_core.v",
     "if (idx == n_in - 10'd1)", "if (idx == n_in - 10'd2)",
     "MAC stops one input early"),
    ("no_drain", "nn_core.v",
     "state <= S_DRAIN;", "state <= S_WB;",
     "DRAIN state skipped, so the last input is never added"),
    ("unsigned_weights", "mac_array.v",
     "wire signed [15:0] prod = $signed({1'b0, x}) * w_n;",
     "wire signed [15:0] prod = {1'b0, x} * w[8*n +: 8];",
     "weights treated as unsigned, so negative weights go wrong"),
    ("argmax_ge", "nn_core.v",
     "if (logits[am_k] > logits[class_id])", "if (logits[am_k] >= logits[class_id])",
     "argmax uses >= instead of >, so a tie goes to the higher digit"),
    ("pixel_order", "nn_core.v",
     "2'd0: x_q <= in_word[7:1];", "2'd0: x_q <= in_word[15:9];",
     "first pixel of each word read from the wrong byte"),
    ("no_bias", "mac_array.v",
     "acc[32*n +: 32] <= bias[32*n +: 32];", "acc[32*n +: 32] <= 32'd0;",
     "biases never loaded, every total starts at 0"),
    ("no_pixel_shift", "nn_core.v",
     "2'd1: x_q <= in_word[15:9];", "2'd1: x_q <= in_word[14:8];",
     "pixel >> 1 dropped for one byte of each word"),
    ("v2_skip_last_lane", "nn_core.v",
     "(wb_k == LAST_LANE)", "(wb_k == LAST_LANE - 6'd1)",
     "v2 write-back stops one lane early, last neuron of each group not stored"),
]


def run_tests(rtl_dir, tag):
    """Run the nn_core tests on the Verilog in rtl_dir. Returns (passed, failed)."""
    build = os.path.join(ROOT, "build", "faults", tag)
    out = subprocess.run(
        ["make", "-s", "-C", os.path.join(ROOT, "tb"), "TOP=nn_core", "NN_IMAGES=5",
         f"RTL_DIR={rtl_dir}", f"SIM_BUILD={build}/sim",
         f"COCOTB_RESULTS_FILE={build}/results.xml"],
        capture_output=True, text=True).stdout
    m = re.search(r"TESTS=(\d+) PASS=(\d+) FAIL=(\d+)", out)
    if not m:
        return None, None                  # didn't even compile: counts as caught
    return int(m.group(2)), int(m.group(3))


def main():
    rtl = os.path.join(ROOT, "rtl")

    print("Checking the real design passes first...")
    passed, failed = run_tests(rtl, "original")
    if failed != 0 or passed is None:
        sys.exit("The unmodified design does not pass its tests. Fix that first.")
    print(f"  original design: {passed} tests pass\n")

    caught = 0
    print(f"{'fault':<20} {'result':<8} what the bug does")
    for name, fname, old, new, meaning in FAULTS:
        copy = os.path.join(ROOT, "build", "faults", name, "rtl")
        shutil.rmtree(copy, ignore_errors=True)
        shutil.copytree(rtl, copy)
        path = os.path.join(copy, fname)
        text = open(path).read()
        if old not in text:
            print(f"{name:<20} {'SKIPPED':<8} could not find the line to change in {fname}")
            continue
        open(path, "w").write(text.replace(old, new, 1))
        passed, failed = run_tests(copy, name)
        hit = passed is None or failed > 0
        caught += hit
        print(f"{name:<20} {'CAUGHT' if hit else 'MISSED':<8} {meaning}")

    print(f"\n{caught} of {len(FAULTS)} faults caught")


if __name__ == "__main__":
    main()
