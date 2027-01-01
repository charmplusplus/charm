# tests/charm++/cuda/chanrestart -- a device channel constructed and exchanged
# again after a restart from a disk checkpoint, as the manual says to do.
#
# Run 1 exchanges a channel, makes two puts and writes a checkpoint to
# chanrestart.log; run 2 restarts from it on the same PEs, constructs the
# channel again (under the same id) and assigns it over the sender's restored
# copy, then makes two more puts. See chanrestart.C. Both runs must print
# "[chanrestart] PASS" or, for run 1, "checkpoint written"; without the reset
# of a restored copy's put count, run 2 aborts with "was assigned again over a
# sender's copy that has made 2 put(s)". The site run's two passes run it in
# one process and in two.
#
# CHARM_DIR defaults to ../../../.., the Charm++ build root when this
# directory is reached through the build tree; from the source tree spell it
# out:
#
#   make CHARM_DIR=../../../../reconverse-linux-x86_64-cuda test

OPTS = -O2 -g

CHARM_DIR ?= ../../../..
CHARMC = $(CHARM_DIR)/bin/charmc $(OPTS)
# Every run goes through testrun, so that TESTRUN_PROCS and TESTRUN_LAUNCHER
# (a site run inside a batch allocation) take effect.
run = $(CHARM_DIR)/bin/testrun $(PRETESTOPTS) $(1) $(TESTOPTS)

TARGET = chanrestart
all: $(TARGET)

$(TARGET): $(TARGET).o
	$(CHARMC) -language charm++ -o $@ $(TARGET).o $(LD_LIBS)

$(TARGET).decl.h: $(TARGET).ci
	$(CHARMC) $<

$(TARGET).o: $(TARGET).C $(TARGET).decl.h
	$(CHARMC) -c $<

clean:
	rm -f *.decl.h *.def.h conv-host *.o $(TARGET) charmrun
	rm -rf chanrestart.log

test: all
	-rm -rf chanrestart.log
	$(call run, ./$(TARGET) +p2 )
	-sync
	$(call run, ./$(TARGET) +p2 +restart chanrestart.log )
	-rm -rf chanrestart.log
