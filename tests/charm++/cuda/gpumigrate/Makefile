# tests/charm++/cuda/gpumigrate -- device-state migration test.
#
# No .cu file: the buffers are filled and read back with plain device copies,
# because what is under test is whether device state survives a migration, not
# whether a kernel ran.
#
# CHARM_DIR defaults to ../../../.. , which is the Charm++ build root when this
# directory is reached through the build tree, the same convention the other
# tests use. Building straight out of the source tree needs it spelled out:
#
#   make CHARM_DIR=../../../../multicore-linux-x86_64-cuda

OPTS = -O2 -g

CHARM_DIR ?= ../../../..
CHARMC = $(CHARM_DIR)/bin/charmc $(OPTS)
# Every run goes through testrun, so that TESTRUN_PROCS and TESTRUN_LAUNCHER
# (a site run inside a batch allocation) take effect.
run = $(CHARM_DIR)/bin/testrun $(PRETESTOPTS) $(1) $(TESTOPTS)

TARGET = gpumigrate
all: $(TARGET)

$(TARGET): $(TARGET).o
	$(CHARMC) -language charm++ -module CommonLBs -o $@ $(TARGET).o $(LD_LIBS)

$(TARGET).decl.h $(TARGET).def.h: $(TARGET).ci
	$(CHARMC) $<

$(TARGET).o: $(TARGET).C $(TARGET).decl.h $(TARGET).def.h
	$(CHARMC) -c $<

clean:
	rm -f *.decl.h *.def.h conv-host *.o $(TARGET) charmrun

# A bare `make test` runs two PEs in one process: the same-process transport
# only. TESTRUN_PROCS=2 runs two processes (IPC on one node, RDMA with
# TESTRUN_LAUNCHER placing them on two nodes) -- see README.txt.
#
# RotateLB moves every object one PE onward at each step, which is what makes
# the migration happen at all: no other strategy would move a set of identically
# loaded objects.
test: all
	$(call run, ./$(TARGET) +p2 +balancer RotateLB )
