"""Run the network on an emulated Arm Cortex-M4 and count its instructions.

    python3 sw/arm_baseline.py [number_of_digits]

1. Compiles sw/nn_ref.c for Cortex-M4 with arm-none-eabi-gcc -O2
2. Loads the program into Unicorn, an emulator that pretends to be the CPU
3. For each test digit: puts the image in the emulated RAM, calls nn_infer,
   reads back the 10 scores, and checks they match model/nn.py exactly
4. Counts every instruction the CPU executed

Every Cortex-M4 instruction takes at least one clock cycle, so the
instruction count is a LOWER bound on the CPU's clock cycles: a real M4
would need at least this many, probably more.
"""

import os
import subprocess
import sys
import tempfile

import numpy as np
from elftools.elf.elffile import ELFFile
from unicorn import UC_ARCH_ARM, UC_HOOK_CODE, UC_MODE_MCLASS, UC_MODE_THUMB, Uc
from unicorn.arm_const import UC_ARM_REG_LR, UC_ARM_REG_R0, UC_ARM_REG_R1, UC_ARM_REG_SP

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "model"))
from nn import infer_int, load_data, load_params, quantise_input  # noqa: E402

CODE_BASE, CODE_SIZE = 0x00000000, 0x00020000      # program and weights
RAM_BASE, RAM_SIZE = 0x20000000, 0x00010000        # image, scores, stack
IMG_ADDR, SCORES_ADDR = RAM_BASE + 0x1000, RAM_BASE + 0x2000
STACK_TOP = RAM_BASE + RAM_SIZE - 0x10
RETURN_ADDR = 0x0001FFF0                           # where the emulator stops
CFLAGS = ["-mcpu=cortex-m4", "-mthumb", "-O2", "-ffreestanding", "-nostdlib"]


def build():
    """Compile nn_ref.c and return the program bytes and nn_infer's address."""
    subprocess.run([sys.executable, os.path.join(HERE, "gen_weights_h.py")], check=True)
    elf = os.path.join(tempfile.mkdtemp(), "nn_ref.elf")
    subprocess.run(["arm-none-eabi-gcc", *CFLAGS, "-T", os.path.join(HERE, "link.ld"),
                    "-o", elf, os.path.join(HERE, "nn_ref.c"), "-lgcc"], check=True)
    with open(elf, "rb") as f:
        e = ELFFile(f)
        image = bytearray(CODE_SIZE)
        for seg in e.iter_segments():
            if seg["p_type"] == "PT_LOAD":
                data = seg.data()
                image[seg["p_paddr"]:seg["p_paddr"] + len(data)] = data
        entry = e.get_section_by_name(".symtab").get_symbol_by_name("nn_infer")[0]["st_value"]
    return bytes(image), entry


def main():
    n_digits = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    program, entry = build()
    params = load_params()
    (_, _), (xte, yte) = load_data()

    cpu = Uc(UC_ARCH_ARM, UC_MODE_THUMB | UC_MODE_MCLASS)    # a Cortex-M
    cpu.mem_map(CODE_BASE, CODE_SIZE)
    cpu.mem_map(RAM_BASE, RAM_SIZE)
    cpu.mem_write(CODE_BASE, program)

    count = [0]                                      # +1 for every instruction run
    cpu.hook_add(UC_HOOK_CODE, lambda *_: count.__setitem__(0, count[0] + 1))

    counts, correct = [], 0
    for n in range(n_digits):
        cpu.mem_write(IMG_ADDR, bytes(xte[n]))
        cpu.reg_write(UC_ARM_REG_R0, IMG_ADDR)       # 1st argument: the image
        cpu.reg_write(UC_ARM_REG_R1, SCORES_ADDR)    # 2nd argument: where scores go
        cpu.reg_write(UC_ARM_REG_SP, STACK_TOP)
        cpu.reg_write(UC_ARM_REG_LR, RETURN_ADDR | 1)
        count[0] = 0
        cpu.emu_start(entry | 1, RETURN_ADDR)        # run nn_infer
        digit = cpu.reg_read(UC_ARM_REG_R0)          # its return value
        scores = np.frombuffer(cpu.mem_read(SCORES_ADDR, 40), dtype="<i4")
        ref_scores, _, ref_digit = infer_int(quantise_input(xte[n][None]), params)
        assert list(scores) == list(ref_scores[0]), f"digit {n}: scores differ from the model"
        assert digit == ref_digit[0], f"digit {n}: answer differs from the model"
        counts.append(count[0])
        correct += int(digit == yte[n])

    mean = int(np.mean(counts))
    print(f"Cortex-M4 (gcc -O2): {n_digits} digits, scores match the model on all, "
          f"{correct} right")
    print(f"instructions per digit: {mean:,} (min {min(counts):,}, max {max(counts):,})")
    for lanes, cycles in ((16, 1649), (32, 863)):
        print(f"your chip, v2 at {lanes} lanes: {cycles:,} cycles -> "
              f"at least {mean // cycles}x fewer than the CPU")


if __name__ == "__main__":
    main()
