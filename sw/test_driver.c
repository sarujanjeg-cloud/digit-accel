/*
 * test_driver.c - checks Part B of nn_accel.h on your Codespace.
 *
 * There is no real chip here, so the test uses a block of ordinary memory
 * laid out like the chip's registers ("fake registers"), runs your
 * functions on it, and checks what they wrote.
 */
#include <stdio.h>
#include <string.h>
#include "nn_accel.h"

#define WORDS (0x710 / 4)

static uint32_t regs[WORDS];                 /* the fake chip */
static nn_accel_t *const nn = (nn_accel_t *)regs;
static int failures = 0;

#define REG(offset) regs[(offset) / 4]
#define CHECK(cond, ...) do { if (cond) { printf("  ok    "); } \
    else { printf("  FAIL  "); failures++; } printf(__VA_ARGS__); printf("\n"); } while (0)

int main(void)
{
    uint8_t img[784];
    for (int i = 0; i < 784; i++)
        img[i] = (uint8_t)(i * 7 + 3);       /* a recognisable pattern */

    printf("B1 nn_check_id\n");
    REG(0x010) = 0x4E4E1001u;
    CHECK(nn_check_id(nn) == 1, "ID 0x4E4E1001 -> 1");
    REG(0x010) = 0x12345678u;
    CHECK(nn_check_id(nn) == 0, "ID 0x12345678 -> 0");

    printf("B2 nn_load_image\n");
    memset(regs, 0, sizeof regs);
    nn_load_image(nn, img);
    int bad = -1;
    for (int j = 0; j < 196; j++) {
        uint32_t want = (uint32_t)img[4 * j] | (uint32_t)img[4 * j + 1] << 8 |
                        (uint32_t)img[4 * j + 2] << 16 | (uint32_t)img[4 * j + 3] << 24;
        if (REG(0x400 + 4 * j) != want) { bad = j; break; }
    }
    CHECK(bad < 0, "all 196 IMAGE words packed correctly");
    if (bad >= 0) {
        uint32_t want = (uint32_t)img[4 * bad] | (uint32_t)img[4 * bad + 1] << 8 |
                        (uint32_t)img[4 * bad + 2] << 16 | (uint32_t)img[4 * bad + 3] << 24;
        printf("        first wrong: IMAGE[%d] = 0x%08X, should be 0x%08X\n",
               bad, REG(0x400 + 4 * bad), want);
    }
    CHECK(REG(0x000) == 0, "loading the image did not touch CTRL");

    printf("B3 nn_start\n");
    memset(regs, 0, sizeof regs);
    nn_start(nn);
    CHECK(REG(0x000) == NN_CTRL_START, "CTRL = 0x%X (should be 0x1)", REG(0x000));

    printf("B4 nn_wait\n");
    REG(0x004) = NN_STATUS_DONE;              /* pretend it has finished */
    nn_wait(nn);
    CHECK(1, "returned once DONE was set");

    printf("B5 nn_classify\n");
    memset(regs, 0, sizeof regs);
    REG(0x004) = NN_STATUS_DONE;
    REG(0x008) = 7;                           /* pretend the answer is 7 */
    int digit = nn_classify(nn, img);
    CHECK(digit == 7, "returned %d (should be 7, the RESULT register)", digit);
    CHECK(REG(0x000) == NN_CTRL_START, "it pressed START");
    CHECK(REG(0x400 + 4 * 195) != 0, "it loaded the image");

    printf("\n%s\n", failures ? "Some checks failed: see FAIL above." : "All driver checks passed.");
    return failures ? 1 : 0;
}
