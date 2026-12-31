"""Tests for nn_core.v - the whole network running on the chip.

    make -C tb TOP=nn_core

For every digit, checks the hardware against model/nn.py on ALL of:
the 32 hidden values, the 10 scores, and the final answer.
"""

import os
import sys

import numpy as np

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge, RisingEdge, Timer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "model"))
from nn import infer_int, load_data, load_params, quantise_input  # noqa: E402

LANES = int(os.environ.get("LANES", "16"))
SHARE_RQ = int(os.environ.get("SHARE_RQ", "1"))      # 1 = v2, 0 = v1
N_IMAGES = int(os.environ.get("NN_IMAGES", "50"))
PARAMS = load_params()
(_, _), (X_TEST, Y_TEST) = load_data()


def s32(v):
    """Read a 32-bit pattern as a signed number."""
    return v - (1 << 32) if v & (1 << 31) else v


def expected_cycles(lanes):
    g1, g2 = -(-32 // lanes), -(-10 // lanes)
    extra = (lanes - 1) if SHARE_RQ else 0      # v2: one lane per clock in WB
    return g1 * (784 + 3 + extra) + g2 * (32 + 3) + 10


async def setup(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.start.value = 0
    dut.in_we.value = 0
    dut.in_addr.value = 0
    dut.in_wdata.value = 0
    dut.logit_sel.value = 0
    dut.rst_n.value = 0
    await ClockCycles(dut.clk, 3)
    dut.rst_n.value = 1
    await FallingEdge(dut.clk)


async def load_image(dut, img):
    """Write 784 pixels as 196 words, 4 pixels per word."""
    img = np.asarray(img, dtype=np.uint8)
    dut.in_we.value = 1
    for j in range(196):
        p = img[4 * j:4 * j + 4]
        dut.in_addr.value = j
        dut.in_wdata.value = int(p[0]) | int(p[1]) << 8 | int(p[2]) << 16 | int(p[3]) << 24
        await FallingEdge(dut.clk)
    dut.in_we.value = 0


async def run(dut, img):
    """Load an image, pulse start, wait for done. Returns everything."""
    await load_image(dut, img)
    dut.start.value = 1
    await FallingEdge(dut.clk)
    dut.start.value = 0
    while True:
        await RisingEdge(dut.clk)
        if int(dut.done.value):
            break
    await FallingEdge(dut.clk)
    logits = []
    for k in range(10):
        dut.logit_sel.value = k
        await Timer(1, unit="ns")
        logits.append(s32(int(dut.logit.value)))
    hidden = [int(dut.hidden[k].value) for k in range(32)]
    return int(dut.class_id.value), logits, hidden, int(dut.cycles.value)


async def check(dut, img, name):
    cls, logits, hidden, cycles = await run(dut, img)
    ref_logits, ref_hidden, ref_cls = infer_int(quantise_input(np.asarray(img)[None]), PARAMS)
    assert hidden == list(ref_hidden[0]), f"{name}: hidden values differ"
    assert logits == list(ref_logits[0]), f"{name}: scores {logits} != {list(ref_logits[0])}"
    assert cls == int(ref_cls[0]), f"{name}: answer {cls} != {int(ref_cls[0])}"
    return cls, logits, cycles


@cocotb.test()
async def test_one_digit(dut):
    """Test digit 0 (a 3): print what the chip did and check it all."""
    await setup(dut)
    cls, logits, cycles = await check(dut, X_TEST[0], "test digit 0")
    dut._log.info(f"version {2 if SHARE_RQ else 1}, {LANES} lanes")
    dut._log.info(f"true digit {Y_TEST[0]}, chip says {cls}")
    dut._log.info(f"scores: {logits}")
    dut._log.info(f"took {cycles} clock cycles (expected {expected_cycles(LANES)})")
    assert cycles == expected_cycles(LANES)


@cocotb.test()
async def test_many_digits(dut):
    """N_IMAGES test digits, every number bit-exact with the model."""
    await setup(dut)
    correct = 0
    for n in range(N_IMAGES):
        cls, _, _ = await check(dut, X_TEST[n], f"test digit {n}")
        correct += int(cls == Y_TEST[n])
    dut._log.info(f"{N_IMAGES} digits all bit-exact; chip got {correct} right "
                  f"({100 * correct / N_IMAGES:.0f}%)")


@cocotb.test()
async def test_odd_images(dut):
    """Images no one would draw, to push the sums to their limits:
    blank, solid black, checkerboard, random noise."""
    await setup(dut)
    rng = np.random.default_rng(7)
    cases = {
        "blank": np.zeros(784),
        "solid black": np.full(784, 255),
        "checkerboard": np.indices((28, 28)).sum(0) % 2 * 255,
        "noise": rng.integers(0, 256, 784),
    }
    for name, img in cases.items():
        cls, _, _ = await check(dut, np.asarray(img).reshape(784).astype(np.uint8), name)
        dut._log.info(f"{name:>12}: matches the model, says {cls}")


@cocotb.test()
async def test_argmax_tie(dut):
    """When two digits get exactly the same top score, the LOWER digit must
    win, the same as Python's argmax. Real digits never tie, so these images
    come from model/find_ties.py."""
    path = os.path.join(os.path.dirname(__file__), "..", "data", "tie_images.npy")
    assert os.path.exists(path), "run python3 model/find_ties.py first"
    await setup(dut)
    for n, img in enumerate(np.load(path)):
        ref_scores = infer_int(quantise_input(img[None]), PARAMS)[0][0]
        top = np.flatnonzero(ref_scores == ref_scores.max())
        assert len(top) >= 2, "this image no longer ties: rerun model/find_ties.py"
        cls, _, _ = await check(dut, img, f"tie image {n}")
        dut._log.info(f"tie image {n}: digits {[int(t) for t in top]} tie, chip says {cls}")
        assert cls == top[0], f"tie between {[int(t) for t in top]}: chip said {cls}, should be {int(top[0])}"
