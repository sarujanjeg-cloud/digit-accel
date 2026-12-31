/*
 * nn_ref.c - the same network, in plain C, for a normal CPU.
 *
 * This is the "no accelerator" version: what a Cortex-M4 would have to do
 * on its own. sw/arm_baseline.py compiles it for Cortex-M4, runs it on an
 * emulated Cortex-M4, checks its scores match model/nn.py exactly, and
 * counts how many instructions one digit takes.
 */
#include <stdint.h>
#include "nn_weights.h"   /* made by sw/gen_weights_h.py from model/params.npz */

int nn_infer(const uint8_t *img, int32_t *scores)
{
    uint8_t h[NN_HID];

    /* Layer 1: 32 neurons, one after another, 784 multiply-adds each */
    for (int n = 0; n < NN_HID; n++) {
        int32_t acc = B1[n];
        const int8_t *w = W1[n];
        for (int i = 0; i < NN_IN; i++)
            acc += (int32_t)(img[i] >> 1) * w[i];

        /* the same shrink step as requant.v */
        int64_t s = ((int64_t)acc * NN_M1 + (1LL << (NN_S1 - 1))) >> NN_S1;
        h[n] = (uint8_t)(s < 0 ? 0 : (s > 127 ? 127 : s));
    }

    /* Layer 2: 10 scores, 32 multiply-adds each, and keep the biggest */
    int best = 0;
    for (int k = 0; k < NN_OUT; k++) {
        int32_t acc = B2[k];
        for (int n = 0; n < NN_HID; n++)
            acc += (int32_t)h[n] * W2[k][n];
        scores[k] = acc;
        if (acc > scores[best])
            best = k;
    }
    return best;
}
