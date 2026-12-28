"""Tests for mac_array.v

    make -C tb TOP=mac_array

Each test drives the Verilog with numbers, works out the right answer in
Python, and checks the hardware agrees exactly.
"""

import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge

LANES = 16


def pack(values, bits):
    """Put a list of numbers side by side in one wide bus, lane 0 at the
    bottom. -5 in 8 bits is stored as 251 (two's complement)."""
    word = 0
    for n, v in enumerate(values):
        word |= (v & ((1 << bits) - 1)) << (n * bits)
    return word


def unpack_signed(word, bits, count):
    """The reverse of pack: split a wide bus back into signed numbers."""
    out = []
    for n in range(count):
        v = (word >> (n * bits)) & ((1 << bits) - 1)
        out.append(v - (1 << bits) if v >> (bits - 1) else v)
    return out


async def start_clock(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.load.value = 0
    dut.en.value = 0
    dut.x.value = 0
    dut.w.value = 0
    dut.bias.value = 0
    await FallingEdge(dut.clk)


@cocotb.test()
async def test_one_neuron_by_hand(dut):
    """Small numbers you can check in your head.
    Lane 0: bias 10, then 3*4 and 5*(-2)  ->  10 + 12 - 10 = 12"""
    await start_clock(dut)

    weights_step1 = [4] + [0] * (LANES - 1)
    weights_step2 = [-2] + [0] * (LANES - 1)

    # Clock 1: load the bias
    dut.bias.value = pack([10] * LANES, 32)
    dut.load.value = 1
    await FallingEdge(dut.clk)
    dut.load.value = 0

    # Clock 2: x = 3, lane 0 weight = 4
    dut.en.value = 1
    dut.x.value = 3
    dut.w.value = pack(weights_step1, 8)
    await FallingEdge(dut.clk)

    # Clock 3: x = 5, lane 0 weight = -2
    dut.x.value = 5
    dut.w.value = pack(weights_step2, 8)
    await FallingEdge(dut.clk)
    dut.en.value = 0
    await FallingEdge(dut.clk)

    acc = unpack_signed(int(dut.acc.value), 32, LANES)
    dut._log.info(f"lane 0 = {acc[0]}, lane 1 = {acc[1]}")
    assert acc[0] == 12, f"lane 0: got {acc[0]}, expected 12"
    assert acc[1] == 10, f"lane 1 had weight 0, should still be its bias 10, got {acc[1]}"


@cocotb.test()
async def test_full_neuron_random(dut):
    """784 random inputs into all 16 lanes, like a real hidden-layer group,
    checked against Python doing the same sums."""
    await start_clock(dut)
    rng = random.Random(1)

    bias = [rng.randint(-20000, 20000) for _ in range(LANES)]
    expected = list(bias)

    dut.bias.value = pack(bias, 32)
    dut.load.value = 1
    await FallingEdge(dut.clk)
    dut.load.value = 0
    dut.en.value = 1

    for _ in range(784):
        x = rng.randint(0, 127)
        w = [rng.randint(-128, 127) for _ in range(LANES)]
        dut.x.value = x
        dut.w.value = pack(w, 8)
        for n in range(LANES):
            expected[n] += x * w[n]
        await FallingEdge(dut.clk)

    dut.en.value = 0
    await FallingEdge(dut.clk)
    acc = unpack_signed(int(dut.acc.value), 32, LANES)
    dut._log.info(f"after 784 clocks: lane 0 = {acc[0]}, expected {expected[0]}")
    assert acc == expected


@cocotb.test()
async def test_hold_when_idle(dut):
    """With en = 0 the sums must not change, whatever x and w do."""
    await start_clock(dut)
    dut.bias.value = pack(list(range(LANES)), 32)
    dut.load.value = 1
    await FallingEdge(dut.clk)
    dut.load.value = 0
    before = int(dut.acc.value)
    for _ in range(20):
        dut.x.value = 127
        dut.w.value = pack([127] * LANES, 8)
        await FallingEdge(dut.clk)
    assert int(dut.acc.value) == before, "accumulator changed while en = 0"