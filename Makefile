# Shortcuts for the whole project. Run from the top folder:
#   make test     all hardware tests (16 lanes)
#   make sw       check the C driver
#   make lint     Verilator checks the Verilog for mistakes, at every lane count
#   make sweep    clock cycles per digit at 1 to 32 lanes
#   make area     logic size at 1 to 32 lanes (Yosys)
#   make cpu      the same network on an emulated Cortex-M4, for comparison
#   make all      test + sw + lint

.PHONY: all test sw lint sweep area cpu clean

all: test sw lint

test:
	$(MAKE) -C tb TOP=mac_array
	$(MAKE) -C tb TOP=requant
	$(MAKE) -C tb TOP=nn_core
	$(MAKE) -C tb TOP=nn_accel_apb

sw:
	$(MAKE) -C sw

lint:
	@for L in 1 2 4 8 16 32; do \
	  python3 model/export.py --lanes $$L > /dev/null && \
	  verilator --lint-only -Wall -Ibuild/L$$L --top-module nn_accel_apb \
	    rtl/nn_accel_apb.v rtl/nn_core.v rtl/mac_array.v rtl/requant.v || exit 1; \
	  echo "lint clean at $$L lanes"; done

sweep:
	bash tools/sweep.sh

area:
	bash tools/area.sh

cpu:
	python3 sw/arm_baseline.py 50

clean:
	rm -rf build tb/sim_build* tb/results*.xml tb/__pycache__ model/__pycache__ sw/nn_weights.h
