# Runs the cocotb tests for one Verilog module.
#   make TOP=mac_array            tests for rtl/mac_array.v
#   make TOP=mac_array WAVES=1    also saves a waveform: sim_build_mac_array/mac_array.fst

TOP ?= mac_array

SIM ?= icarus
TOPLEVEL_LANG ?= verilog

ROOT := $(abspath $(CURDIR)/..)
SIM_BUILD ?= sim_build_$(TOP)

VERILOG_SOURCES += $(ROOT)/rtl/$(TOP).v
COCOTB_TOPLEVEL = $(TOP)
COCOTB_TEST_MODULES = test_$(TOP)

include $(shell cocotb-config --makefiles)/Makefile.sim