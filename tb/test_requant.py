"""Tests for requant.v

    make -C tb TOP=requant

The last test feeds in the real layer-1 totals from 100 test digits and
checks the hardware gives exactly the hidden values model/nn.py gives.
"""

import os
import random
import sys

import numpy as np

import cocotb
from cocotb.triggers import Timer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "model"))
from nn import infer_int, load_data, load_params, quantise_input  # noqa: E402

M, S = 22595, 26          # must match the defaults in requant.v


def python_requant(acc):
    """The same formula as model/nn.py, for one number."""
    h = (acc * M + (1 << (S - 1))) >> S
    return max(0, min(127, h))


async def drive(dut, acc):
    """Set the input, wait a moment for the logic to settle, read the output."""
    dut.acc.value = acc
    await Timer(1, unit="ns")
    return int(dut.h.value)


@cocotb.test()
async def test_params_match_training(dut):
    """M and S in requant.v must be the ones train.py worked out."""
    p = load_params()
    assert (int(p["m1"]), int(p["s1"])) == (M, S), (
        f"params.npz has M={int(p['m1'])}, S={int(p['s1'])}: "
        f"update the defaults in rtl/requant.v and M, S in this test")


@cocotb.test()
async def test_by_hand(dut):
    """Easy cases: zero, negatives, too big, and rounding."""
    one_step = (1 << S) / M                  # the total that maps to exactly 1.0
    cases = {
        0: 0,                                 # zero stays zero
        -5000: 0,                             # negative -> 0 (the ReLU)
        -2**31: 0,                            # most negative 32-bit number
        2**31 - 1: 127,                       # most positive -> capped at 127
        int(one_step * 10): 10,               # about 10.0 -> 10
        int(one_step * 10.4): 10,             # 10.4 rounds down to 10
        int(one_step * 10.6): 11,             # 10.6 rounds up to 11
        int(one_step * 200): 127,             # 200 is too big -> 127
    }
    for acc, expected in cases.items():
        got = await drive(dut, acc)
        dut._log.info(f"acc {acc:>12} -> h {got:>3}  (expected {expected})")
        assert got == expected


@cocotb.test()
async def test_random(dut):
    """5,000 random totals across the whole 32-bit range."""
    rng = random.Random(2)
    for _ in range(5000):
        acc = rng.choice([rng.randint(-2**31, 2**31 - 1),   # anything
                          rng.randint(-50000, 500000)])     # realistic range
        assert await drive(dut, acc) == python_requant(acc), f"acc {acc}"


@cocotb.test()
async def test_real_digits(dut):
    """Layer-1 totals from 100 real test digits (3,200 values): the hardware
    must give exactly the hidden values the reference model gives."""
    p = load_params()
    (_, _), (xte, _) = load_data()
    x_q = quantise_input(xte[:100])
    acc1 = x_q @ p["w1"].T + p["b1"]                 # the totals going in
    _, hidden, _ = infer_int(x_q, p)                 # the answers coming out

    zeros = 0
    for img in range(100):
        for n in range(32):
            got = await drive(dut, int(acc1[img, n]))
            assert got == hidden[img, n], f"digit {img}, neuron {n}"
            zeros += got == 0
    dut._log.info(f"all 3,200 match; {zeros} of them were negative and became 0")
    