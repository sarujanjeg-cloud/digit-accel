"""Turn model/params.npz into files the Verilog can load.

    python3 model/export.py --lanes 16

Writes build/L16/:
  w1.hex, b1.hex, w2.hex, b2.hex   the weights and biases, one memory word per line
  nn_config.vh                     sizes, M1/S1 and file paths for the Verilog

Each memory word holds one value per lane side by side (lane 0 at the
bottom), so the hardware reads the weights for all lanes in one go.
The Makefile runs this for you before every simulation.
"""

import argparse
import os

import numpy as np

from nn import HERE, N_HID, N_IN, N_OUT, load_params


def pack(values, bits):
    """Numbers side by side in one hex word, element 0 at the bottom."""
    word = 0
    for k, v in enumerate(values):
        word |= (int(v) & ((1 << bits) - 1)) << (k * bits)
    return f"{word:0{(len(values) * bits + 3) // 4}x}"


def layer_images(w, b, lanes):
    """Split a layer into groups of `lanes` neurons. For each group, one line
    per input holding that input's weight for every neuron in the group."""
    n_out, n_in = w.shape
    groups = -(-n_out // lanes)                       # round up
    wpad = np.zeros((groups * lanes, n_in), np.int64)
    bpad = np.zeros(groups * lanes, np.int64)
    wpad[:n_out], bpad[:n_out] = w, b                 # spare lanes get zeros
    wlines, blines = [], []
    for g in range(groups):
        rows = wpad[g * lanes:(g + 1) * lanes]
        for i in range(n_in):
            wlines.append(pack(rows[:, i], 8))
        blines.append(pack(bpad[g * lanes:(g + 1) * lanes], 32))
    return wlines, blines, groups


def export(lanes):
    p = load_params()
    out_dir = os.path.abspath(os.path.join(HERE, "..", "build", f"L{lanes}"))
    os.makedirs(out_dir, exist_ok=True)
    w1, b1, g1 = layer_images(p["w1"], p["b1"], lanes)
    w2, b2, g2 = layer_images(p["w2"], p["b2"], lanes)
    for name, lines in (("w1", w1), ("b1", b1), ("w2", w2), ("b2", b2)):
        with open(os.path.join(out_dir, f"{name}.hex"), "w") as f:
            f.write("\n".join(lines) + "\n")
    with open(os.path.join(out_dir, "nn_config.vh"), "w") as f:
        f.write(f"""// Made by model/export.py - do not edit
`define NN_LANES   {lanes}
`define NN_N_IN    {N_IN}
`define NN_N_HID   {N_HID}
`define NN_N_OUT   {N_OUT}
`define NN_GROUPS1 {g1}
`define NN_GROUPS2 {g2}
`define NN_M1      {int(p['m1'])}
`define NN_S1      {int(p['s1'])}
`define NN_W1_HEX  "{out_dir}/w1.hex"
`define NN_B1_HEX  "{out_dir}/b1.hex"
`define NN_W2_HEX  "{out_dir}/w2.hex"
`define NN_B2_HEX  "{out_dir}/b2.hex"
""")
    return out_dir


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, default=16)
    print(export(ap.parse_args().lanes))
