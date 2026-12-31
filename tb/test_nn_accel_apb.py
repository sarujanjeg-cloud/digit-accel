"""Tests for nn_accel_apb.v - the accelerator used the way a CPU would use it.

    make -C tb TOP=nn_accel_apb

Every test talks to the chip only through APB reads and writes, through
the pretend CPU in apb.py.
"""

import os
import sys

import numpy as np

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge, RisingEdge

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "model"))
from nn import infer_int, load_data, load_params, quantise_input  # noqa: E402

from apb import ApbMaster  # noqa: E402

# Register addresses (the same table as the top of nn_accel_apb.v)
CTRL, STATUS, RESULT, CYCLES, ID = 0x000, 0x004, 0x008, 0x00C, 0x010
LOGIT0, IMAGE0 = 0x040, 0x400

N_IMAGES = int(os.environ.get("NN_IMAGES", "20"))
LANES = int(os.environ.get("LANES", "16"))
SHARE_RQ = int(os.environ.get("SHARE_RQ", "1"))
PARAMS = load_params()
(_, _), (X_TEST, Y_TEST) = load_data()


def s32(v):
    return v - (1 << 32) if v & (1 << 31) else v


async def setup(dut):
    cocotb.start_soon(Clock(dut.PCLK, 10, unit="ns").start())
    cpu = ApbMaster(dut, dut.PCLK)
    dut.PRESETn.value = 0
    await ClockCycles(dut.PCLK, 3)
    dut.PRESETn.value = 1
    await RisingEdge(dut.PCLK)
    return cpu


async def load_image(cpu, img):
    """196 APB writes, 4 pixels packed into each 32-bit word."""
    img = np.asarray(img, dtype=np.uint8)
    for j in range(196):
        p = img[4 * j:4 * j + 4]
        word = int(p[0]) | int(p[1]) << 8 | int(p[2]) << 16 | int(p[3]) << 24
        await cpu.write(IMAGE0 + 4 * j, word)


async def classify(cpu, img):
    """What the C driver will do: load, start, wait for DONE, read."""
    await load_image(cpu, img)
    await cpu.write(CTRL, 1)                       # START
    while not (await cpu.read(STATUS)) & 0b10:     # wait for DONE
        pass
    digit = await cpu.read(RESULT)
    scores = [s32(await cpu.read(LOGIT0 + 4 * k)) for k in range(10)]
    return digit, scores


@cocotb.test()
async def test_id_and_reset(dut):
    """After reset: ID reads 0x4E4E, then the lane count, then the version."""
    cpu = await setup(dut)
    idv = await cpu.read(ID)
    dut._log.info(f"ID = 0x{idv:08X}")
    assert idv == 0x4E4E0000 | (LANES << 8) | (2 if SHARE_RQ else 1)
    for addr in (CTRL, STATUS, RESULT, CYCLES):
        assert await cpu.read(addr) == 0


@cocotb.test()
async def test_digits_over_the_bus(dut):
    """Test digits sent and read back over APB, every score bit-exact."""
    cpu = await setup(dut)
    correct = 0
    for n in range(N_IMAGES):
        digit, scores = await classify(cpu, X_TEST[n])
        ref_scores, _, ref_digit = infer_int(quantise_input(X_TEST[n][None]), PARAMS)
        assert scores == list(ref_scores[0]), f"digit {n}: scores differ"
        assert digit == ref_digit[0], f"digit {n}: answer differs"
        correct += int(digit == Y_TEST[n])
    cycles = await cpu.read(CYCLES)
    dut._log.info(f"{N_IMAGES} digits over APB, all bit-exact, {correct} right, "
                  f"{cycles} cycles each")


@cocotb.test()
async def test_image_reads_back(dut):
    """What the CPU writes into the image buffer it can read back."""
    cpu = await setup(dut)
    for j, word in ((0, 0x12345678), (97, 0xDEADBEEF), (195, 0x00FF00FF)):
        await cpu.write(IMAGE0 + 4 * j, word)
        assert await cpu.read(IMAGE0 + 4 * j) == word


@cocotb.test()
async def test_errors(dut):
    """PSLVERR for: addresses that don't exist, writes to read-only
    registers, and changing the image or starting again while busy."""
    cpu = await setup(dut)
    for addr in (0x014, 0x03C, 0x068, 0x3FC, 0x710, 0xFFC, 0x402):
        await cpu.read(addr, expect_error=True)
    for addr in (RESULT, CYCLES, ID, LOGIT0):
        await cpu.write(addr, 1, expect_error=True)

    await load_image(cpu, X_TEST[5])
    await cpu.write(CTRL, 1)
    assert (await cpu.read(STATUS)) & 1, "should be busy"
    before = await cpu.read(IMAGE0 + 400)
    await cpu.write(IMAGE0 + 400, 0xFFFFFFFF, expect_error=True)
    await cpu.write(CTRL, 1, expect_error=True)
    assert await cpu.read(IMAGE0 + 400) == before, "a refused write changed the image"
    while not (await cpu.read(STATUS)) & 0b10:
        pass
    ref = infer_int(quantise_input(X_TEST[5][None]), PARAMS)[2][0]
    assert await cpu.read(RESULT) == ref, "answer wrong after the refused writes"


@cocotb.test()
async def test_interrupt(dut):
    """With IRQ_EN set, irq goes high when it finishes; writing 1 to
    STATUS bit 1 clears it."""
    cpu = await setup(dut)
    await load_image(cpu, X_TEST[0])
    await cpu.write(CTRL, 0b11)                    # START + IRQ_EN
    for _ in range(40000):                         # enough even for 1 lane
        await FallingEdge(dut.PCLK)
        if int(dut.irq.value):
            break
    else:
        raise AssertionError("no interrupt")
    await cpu.write(STATUS, 0b10)                  # clear DONE
    await FallingEdge(dut.PCLK)
    assert int(dut.irq.value) == 0
