# Runs the cocotb tests for one Verilog module.
#   make TOP=mac_array          rtl/mac_array.v on its own
#   make TOP=requant            rtl/requant.v on its own
#   make TOP=nn_core            the whole network (50 test digits)
#   make TOP=nn_accel_apb       the network used over the APB bus
#   make TOP=nn_core NN_IMAGES=2000   all 2,000 test digits (about 5 minutes)
#   make TOP=nn_core LANES=4    build it with 4 lanes instead of 16
#   make TOP=nn_core SHARE_RQ=0 version 1 (one shrink unit per lane)
#   add WAVES=1 to save a waveform

TOP ?= nn_core
LANES ?= 16
SHARE_RQ ?= 1
NN_IMAGES ?= 50
export NN_IMAGES LANES SHARE_RQ

SIM ?= icarus
TOPLEVEL_LANG ?= verilog

ROOT := $(abspath $(CURDIR)/..)
SIM_BUILD ?= sim_build_$(TOP)_L$(LANES)_v$(SHARE_RQ)

# Turn model/params.npz into memory files for the Verilog before compiling
_export := $(shell cd $(ROOT) && python3 model/export.py --lanes $(LANES) > /dev/null && echo ok)
ifneq ($(_export),ok)
$(error weight export failed: run "python3 model/export.py" to see why)
endif

RTL_DIR ?= $(ROOT)/rtl
VERILOG_SOURCES += $(RTL_DIR)/mac_array.v $(RTL_DIR)/requant.v $(RTL_DIR)/nn_core.v $(RTL_DIR)/nn_accel_apb.v
COMPILE_ARGS += -I$(ROOT)/build/L$(LANES)
ifneq ($(filter $(TOP),nn_core nn_accel_apb),)
COMPILE_ARGS += -P$(TOP).SHARE_RQ=$(SHARE_RQ)
endif
COCOTB_TOPLEVEL = $(TOP)
COCOTB_TEST_MODULES = test_$(TOP)

include $(shell cocotb-config --makefiles)/Makefile.sim
