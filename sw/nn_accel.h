/*
 * nn_accel.h - C driver for the digit accelerator
 *
 *   0x000  CTRL        bit 0 = START, bit 1 = IRQ_EN
 *   0x004  STATUS      bit 0 = BUSY,  bit 1 = DONE
 *   0x008  RESULT      the answer, 0..9
 *   0x00C  CYCLES      clocks the last digit took
 *   0x010  ID          0x4E4E____
 *   0x040  LOGIT[10]   the 10 scores
 *   0x400  IMAGE[196]  4 pixels per word, first pixel in bits 7:0
 *
 *   #define NN0 ((nn_accel_t *)0x40020000u)
 *   int digit = nn_classify(NN0, image);
 */
#ifndef NN_ACCEL_H
#define NN_ACCEL_H

#include <stdint.h>

#define NN_GAP0_WORDS 11
#define NN_GAP1_WORDS 230

typedef struct {
    volatile uint32_t       CTRL;                      /* 0x000 */
    volatile uint32_t       STATUS;                    /* 0x004 */
    volatile const uint32_t RESULT;                    /* 0x008 */
    volatile const uint32_t CYCLES;                    /* 0x00C */
    volatile const uint32_t ID;                        /* 0x010 */
    uint32_t                _reserved0[NN_GAP0_WORDS]; /* 0x014 - 0x03F */
    volatile const int32_t  LOGIT[10];                 /* 0x040 - 0x067 */
    uint32_t                _reserved1[NN_GAP1_WORDS]; /* 0x068 - 0x3FF */
    volatile uint32_t       IMAGE[196];                /* 0x400 - 0x70F */
} nn_accel_t;

#define NN_CTRL_START   (1u << 0)
#define NN_CTRL_IRQ_EN  (1u << 1)
#define NN_STATUS_BUSY  (1u << 0)
#define NN_STATUS_DONE  (1u << 1)

static inline int nn_check_id(nn_accel_t *nn)
{
    return (nn->ID >> 16) == 0x4E4Eu;
}

static inline void nn_load_image(nn_accel_t *nn, const uint8_t *img)
{
    for (int j = 0; j < 196; j++)
        nn->IMAGE[j] = (uint32_t)img[4 * j]
                     | (uint32_t)img[4 * j + 1] << 8
                     | (uint32_t)img[4 * j + 2] << 16
                     | (uint32_t)img[4 * j + 3] << 24;
}

static inline void nn_start(nn_accel_t *nn)
{
    nn->CTRL = NN_CTRL_START;
}

static inline void nn_wait(nn_accel_t *nn)
{
    while (!(nn->STATUS & NN_STATUS_DONE))
        ;
}

static inline int nn_classify(nn_accel_t *nn, const uint8_t *img)
{
    nn_load_image(nn, img);
    nn_start(nn);
    nn_wait(nn);
    return (int)nn->RESULT;
}

#endif /* NN_ACCEL_H */