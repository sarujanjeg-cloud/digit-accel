# Checks your driver, nn_accel.h.
#   make -C sw          all three checks
#
# 1. layout:  compiles check_layout.c - fails if any register is at the wrong offset
# 2. test:    runs test_driver.c - your functions on fake registers
# 3. arm:     compiles the driver for a real Cortex-M4, to show it builds for Arm

CFLAGS = -std=c11 -Wall -Wextra -Werror

all: layout test arm

layout:
	@echo "== 1. register layout =="
	gcc $(CFLAGS) -o /dev/null check_layout.c
	@echo "layout OK"

test:
	@echo "== 2. driver functions =="
	gcc $(CFLAGS) -o /tmp/test_driver test_driver.c
	/tmp/test_driver

arm:
	@echo "== 3. builds for Cortex-M4 =="
	echo '#include "nn_accel.h"' > /tmp/arm_check.c
	echo 'int classify(const uint8_t *img) { return nn_classify((nn_accel_t *)0x40020000u, img); }' >> /tmp/arm_check.c
	arm-none-eabi-gcc -mcpu=cortex-m4 -mthumb -O2 $(CFLAGS) -I. -c -o /tmp/arm_check.o /tmp/arm_check.c
	@echo "Cortex-M4 build OK"

.PHONY: all layout test arm
