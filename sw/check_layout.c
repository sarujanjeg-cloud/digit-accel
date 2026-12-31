/*
 * check_layout.c - checks Part A of nn_accel.h at COMPILE time.
 *
 * offsetof(type, field) is how many bytes into the struct a field sits.
 * _Static_assert stops the compiler with the message if it is false,
 * so if this file compiles, every register is at the right address.
 */
#include <stddef.h>
#include "nn_accel.h"

_Static_assert(offsetof(nn_accel_t, CTRL)   == 0x000, "CTRL should be at 0x000");
_Static_assert(offsetof(nn_accel_t, STATUS) == 0x004, "STATUS should be at 0x004");
_Static_assert(offsetof(nn_accel_t, RESULT) == 0x008, "RESULT should be at 0x008");
_Static_assert(offsetof(nn_accel_t, CYCLES) == 0x00C, "CYCLES should be at 0x00C");
_Static_assert(offsetof(nn_accel_t, ID)     == 0x010, "ID should be at 0x010");
_Static_assert(offsetof(nn_accel_t, LOGIT)  == 0x040, "LOGIT should be at 0x040: check NN_GAP0_WORDS");
_Static_assert(offsetof(nn_accel_t, IMAGE)  == 0x400, "IMAGE should be at 0x400: check NN_GAP1_WORDS");
_Static_assert(sizeof(nn_accel_t)           == 0x710, "struct should end at 0x710");

int main(void) { return 0; }
