# tests/charm++/cuda/gpumapblock -- the PE-to-device mapping of +gpumap block
# and roundrobin as the PEs see it, and the +gpushm state it sets up (see
# gpumapblock.C).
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

# One target per run; each run checks itself and prints a PASS line. make -k
# test runs them all.
#
# GPUS is the number of devices each process sees on the host (default 4).
# Each run passes -dpp with the devices per process that GPUS implies (GPUS
# divided by the processes, at most the PEs per process, at least 1), so a run
# whose processes saw fewer devices fails instead of testing a smaller shape.
# GPUS= (empty) leaves the shape unchecked.
GPUS ?= 4
# -dpp with $(1) clamped to 1 .. $(2), computed by the shell
dpp = $(if $(GPUS),-dpp $$(( ($(1)) < 1 ? 1 : (($(1)) > $(2) ? $(2) : ($(1))) )))
RUN2 = TESTRUN_PROCS=2
RUN1 = TESTRUN_PROCS=1
PASS = grep -q "gpumapblock PASS"
# A run of two processes under +gpushm: with two or more devices per process it
# must stop at startup with the [combo M130] refusal when the two processes
# share a host, and pass when each has a host of its own (the PASS line says
# "1 per host"); with one device per process it must pass. $(1) is the
# arguments, $(2) and $(3) the devices per process and their cap as for dpp.
# With GPUS= the shape is unknown and either outcome is accepted.
shmrow = $(RUN2) $(call run, ./$(TARGET) $(1) $(call dpp,$(2),$(3)) ) > $@.out 2>&1; rc=$$?; cat $@.out; \
  d=$(if $(GPUS),$$(( ($(2)) < 1 ? 1 : (($(2)) > $(3) ? $(3) : ($(2))) )),0); \
  if [ $$rc != 0 ] && { [ $$d -ge 2 ] || [ $$d = 0 ]; }; then \
    grep -q "combo M130" $@.out; \
  elif [ $$d -ge 2 ]; then \
    test $$rc = 0 && grep -q "gpumapblock PASS.*, 1 per host," $@.out; \
  else test $$rc = 0 && $(PASS) $@.out; fi

TESTS = test-block test-block-shm test-rr test-rr-shm test-block-shm-6 test-rr-shm-6 \
        test-nopeer test-1proc test-1proc-shm
test: all $(TESTS)
.PHONY: test $(TESTS)

# Two processes of 4 PEs. Without +gpushm each representative checks peer
# access. With +gpushm and one device per process, the slices and IPC sends
# between every pair of PEs of the two processes; with two or more, the
# [combo M130] refusal when the processes share a host.
test-block: all
	$(RUN2) $(call run, ./$(TARGET) +p8 +gpumap block $(call dpp,$(GPUS)/2,4) ) > $@.out 2>&1; rc=$$?; cat $@.out; test $$rc = 0
	$(PASS) $@.out
test-block-shm: all
	$(call shmrow,+p8 +gpumap block +gpushm -shm,$(GPUS)/2,4)
test-rr: all
	$(RUN2) $(call run, ./$(TARGET) +p8 +gpumap roundrobin -rr $(call dpp,$(GPUS)/2,4) ) > $@.out 2>&1; rc=$$?; cat $@.out; test $$rc = 0
	$(PASS) $@.out
test-rr-shm: all
	$(call shmrow,+p8 +gpumap roundrobin +gpushm -rr -shm,$(GPUS)/2,4)

# Two processes of 3 PEs: with two devices per process, runs of 2 and 1 PEs,
# which +gpushm refuses [combo M130].
test-block-shm-6: all
	$(call shmrow,+p6 +gpumap block +gpushm -shm,$(GPUS)/2,3)
test-rr-shm-6: all
	$(call shmrow,+p6 +gpumap roundrobin +gpushm -rr -shm,$(GPUS)/2,3)

# No peer access at startup: each of the representatives' enables must succeed.
test-nopeer: all
	$(RUN2) $(call run, ./$(TARGET) +p8 +gpumap block +gpunopeer -nopeer $(call dpp,$(GPUS)/2,4) ) > $@.out 2>&1; rc=$$?; cat $@.out; test $$rc = 0
	$(PASS) $@.out

# One process of 4 PEs, without and with +gpushm.
test-1proc: all
	$(RUN1) $(call run, ./$(TARGET) +p4 +gpumap block $(call dpp,$(GPUS),4) ) > $@.out 2>&1; rc=$$?; cat $@.out; test $$rc = 0
	$(PASS) $@.out
test-1proc-shm: all
	$(RUN1) $(call run, ./$(TARGET) +p4 +gpumap block +gpushm -shm $(call dpp,$(GPUS),4) ) > $@.out 2>&1; rc=$$?; cat $@.out; test $$rc = 0
	$(PASS) $@.out
