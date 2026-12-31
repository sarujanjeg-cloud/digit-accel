"""Write sw/nn_weights.h: the trained weights as C arrays, for nn_ref.c."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "model"))
from nn import N_HID, N_IN, N_OUT, load_params  # noqa: E402


def arr(values):
    return ", ".join(str(int(v)) for v in values)


def main():
    p = load_params()
    lines = ["/* Made by sw/gen_weights_h.py - do not edit */",
             "#ifndef NN_WEIGHTS_H", "#define NN_WEIGHTS_H", "#include <stdint.h>",
             f"#define NN_IN  {N_IN}", f"#define NN_HID {N_HID}", f"#define NN_OUT {N_OUT}",
             f"#define NN_M1  {int(p['m1'])}LL", f"#define NN_S1  {int(p['s1'])}",
             "static const int8_t  W1[NN_HID][NN_IN] = {"]
    lines += [f"  {{{arr(row)}}}," for row in p["w1"]]
    lines += ["};", f"static const int32_t B1[NN_HID] = {{{arr(p['b1'])}}};",
              "static const int8_t  W2[NN_OUT][NN_HID] = {"]
    lines += [f"  {{{arr(row)}}}," for row in p["w2"]]
    lines += ["};", f"static const int32_t B2[NN_OUT] = {{{arr(p['b2'])}}};", "#endif", ""]
    with open(os.path.join(HERE, "nn_weights.h"), "w") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
