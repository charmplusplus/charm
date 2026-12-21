# tests/charm++/cuda/gpumapnone -- +gpumap none with devices selected by the
# program (see gpumapnone.C).
#
# CHARM_DIR defaults to ../../../.. , the Charm++ build root when this
# directory is reached through the build tree; from the source tree spell it
# out, and pick the backend with GPU=cuda (the default) or GPU=hip:
#
#   make CHARM_DIR=../../../../reconverse-linux-x86_64-cuda

-include ../../../common.mk

OPTS = -O2 -g

GPU ?= cuda
ifeq ($(GPU),hip)
  GPU_FLAGS = -D__HIP_PLATFORM_AMD__=ON
else
  GPU_FLAGS =
endif

CHARM_DIR ?= ../../../..
CHARMC = $(CHARM_DIR)/bin/charmc $(OPTS) $(GPU_FLAGS)

TARGET = gpumapnone
all: $(TARGET)

$(TARGET): $(TARGET).o
	$(CHARMC) -language charm++ -o $@ $(TARGET).o

$(TARGET).decl.h $(TARGET).def.h: $(TARGET).ci
	$(CHARMC) $<

$(TARGET).o: $(TARGET).C $(TARGET).decl.h $(TARGET).def.h
	$(CHARMC) -c $<

clean:
	rm -f *.decl.h *.def.h conv-host *.o $(TARGET) charmrun test-*.out

# One process whose PEs select device 1 (with two or more devices), then two
# processes, the second on device 1. check-output.sh reads each run's output.
# Then the refusal of a callback on a stream of a device that is not current.
# Last, PEs that move to another device halfway, with event queries (an event
# of the earlier device cannot be recorded on the new stream) and with flags;
# 32 MB copies, so that a callback run before its copies finished fails the
# data check.
RUN_PROCS = TESTRUN_PROCS=2
ARGS = +gpumap none +gpucompletionstats
SWITCH = -switch -n 8388608 -r 8
test: all
	$(call run, ./$(TARGET) +p2 -shift 1 $(ARGS) ) > test-1proc.out 2>&1; rc=$$?; cat test-1proc.out; test $$rc = 0
	./check-output.sh test-1proc.out
	$(RUN_PROCS) $(call run, ./$(TARGET) +p2 $(ARGS) ) > test-2proc.out 2>&1; rc=$$?; cat test-2proc.out; test $$rc = 0
	./check-output.sh test-2proc.out
	$(call run, ./$(TARGET) +p2 -cross $(ARGS) ) > test-cross.out 2>&1; cat test-cross.out; \
	  grep -q "the event record on the stream failed\|-cross needs two devices" test-cross.out
	$(call run, ./$(TARGET) +p2 $(SWITCH) $(ARGS) +gpueventquery ) > test-switch-ev.out 2>&1; rc=$$?; cat test-switch-ev.out; test $$rc = 0
	./check-output.sh test-switch-ev.out
	$(call run, ./$(TARGET) +p2 $(SWITCH) $(ARGS) ) > test-switch-flag.out 2>&1; rc=$$?; cat test-switch-flag.out; test $$rc = 0
	./check-output.sh test-switch-flag.out
