"""The integer network: shared definitions and the bit-exact reference model.

Every piece of hardware in this project is checked against infer_int() below.
If the Verilog and this function ever disagree on a single number, the
Verilog is wrong.

Network: 784 inputs -> 32 hidden neurons (ReLU) -> 10 outputs

Integer recipe (the hardware does exactly this):
    x      = pixel >> 1                                   0..127  (7 bits)
    acc1   = sum(x * W1) + b1                             W1 int8, acc1 int32
    h      = clamp((acc1 * M1 + 2^(S1-1)) >> S1, 0, 127)  rescale + round + ReLU
    score  = sum(h * W2) + b2                             W2 int8, score int32
    digit  = index of the highest score (lowest index wins a tie)
"""

import os

import numpy as np

N_IN, N_HID, N_OUT = 784, 32, 10
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "mnist_10k.npz")
PARAMS = os.path.join(HERE, "params.npz")
N_TRAIN = 8000                       # first 8,000 train, last 2,000 test


def load_data():
    d = np.load(DATA)
    x, y = d["images"], d["labels"].astype(np.int64)
    return (x[:N_TRAIN], y[:N_TRAIN]), (x[N_TRAIN:], y[N_TRAIN:])


def quantise_input(images):
    """Raw pixels 0..255 -> 0..127. Dropping the lowest bit makes every input
    fit in 7 bits, so with a sign bit added it is a normal int8."""
    return images.astype(np.int64) >> 1


def load_params():
    p = np.load(PARAMS)
    return {k: p[k].astype(np.int64) for k in p.files}


def infer_int(x_q, p):
    """Integer inference on one or many images.

    x_q: (N, 784) array of 0..127 inputs.
    Returns (scores, hidden, digit): (N, 10), (N, 32), (N,).
    """
    x_q = np.atleast_2d(x_q).astype(np.int64)

    # Layer 1: 32 dot products of length 784, plus bias. Sums stay in int32 range.
    acc1 = x_q @ p["w1"].T + p["b1"]

    # Rescale 32-bit sums down to 0..127:
    #   multiply by M1, add half of 2^S1 (so the shift rounds to nearest),
    #   shift right by S1, then clamp. Clamping at 0 is the ReLU.
    m1, s1 = int(p["m1"]), int(p["s1"])
    h = (acc1 * m1 + (1 << (s1 - 1))) >> s1
    h = np.clip(h, 0, 127)

    # Layer 2: 10 dot products of length 32, plus bias. No rescale needed,
    # because we only want to know which score is biggest.
    scores = h @ p["w2"].T + p["b2"]

    # np.argmax returns the first maximum, so the lower digit wins a tie.
    digit = np.argmax(scores, axis=1)
    return scores, h, digit