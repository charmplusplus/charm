# tests/charm++/cuda/gpumapblock -- the PE-to-device mapping of +gpumap block
# and roundrobin as the PEs see it (see gpumapblock.C).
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

TARGET = gpumapblock
all: $(TARGET)

$(TARGET): $(TARGET).o
	$(CHARMC) -language charm++ -o $@ $(TARGET).o

$(TARGET).decl.h $(TARGET).def.h: $(TARGET).ci
	$(CHARMC) $<

$(TARGET).o: $(TARGET).C $(TARGET).decl.h $(TARGET).def.h
	$(CHARMC) -c $<

clean:
	rm -f *.decl.h *.def.h conv-host *.o $(TARGET) charmrun test-*.out

# Two processes of 4 PEs under block, then with +gpushm, then under
# roundrobin; one process of 4 PEs under block. Each run checks the mapping
# itself and prints a PASS line. On a host with 4 devices the two-process
# block runs put each process on two devices of its own.
RUN_PROCS = TESTRUN_PROCS=2
test: all
	$(RUN_PROCS) $(call run, ./$(TARGET) +p8 +gpumap block ) > test-block.out 2>&1; rc=$$?; cat test-block.out; test $$rc = 0
	grep -q "gpumapblock PASS" test-block.out
	$(RUN_PROCS) $(call run, ./$(TARGET) +p8 +gpumap block +gpushm -shm ) > test-block-shm.out 2>&1; rc=$$?; cat test-block-shm.out; test $$rc = 0
	grep -q "gpumapblock PASS" test-block-shm.out
	$(RUN_PROCS) $(call run, ./$(TARGET) +p8 +gpumap roundrobin -rr ) > test-rr.out 2>&1; rc=$$?; cat test-rr.out; test $$rc = 0
	grep -q "gpumapblock PASS" test-rr.out
	$(call run, ./$(TARGET) +p4 +gpumap block ) > test-1proc.out 2>&1; rc=$$?; cat test-1proc.out; test $$rc = 0
	grep -q "gpumapblock PASS" test-1proc.out
