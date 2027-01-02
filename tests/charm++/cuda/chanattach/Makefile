# tests/charm++/cuda/chanattach -- attach() on a device channel holds the
# sending element in place until the answer (cell M132 migrateMeCkChannel).
#
# Three processes of two PEs, so that PE 2 can spin while PE 3, in the same
# process, ends the spin; see chanattach.C for the scenario. Every run must
# print "[chanattach] PASS". Without the hold f[0] migrates with its attach
# unanswered and the run fails with a message naming M132 (variant 2 at its
# check of the element's holds); a run whose request did not wait on the
# spinning PE fails with "did not reach the case". The processes may see one
# GPU each or all of them.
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

TARGET = chanattach
all: $(TARGET)

$(TARGET): $(TARGET).o
	$(CHARMC) -language charm++ -o $@ $(TARGET).o $(LD_LIBS)

$(TARGET).decl.h: $(TARGET).ci
	$(CHARMC) $<

$(TARGET).o: $(TARGET).C $(TARGET).decl.h
	$(CHARMC) -c $<

clean:
	rm -f *.decl.h *.def.h conv-host *.o $(TARGET) charmrun

# -variant 1: the receiver migrates once more before put 3. -variant 2: f[0]
# attaches in ckJustMigrated. -variant 3: the answer to the attach is the news
# of the receiver's destroy (a closing that expects no acknowledgement).
# -variant 4: f[0] replaces its copy in a staged put's done callback while the
# put's lookup is out; -variant 5: f[0] is deleted there. Both must pass.
RUN_PROCS = TESTRUN_PROCS=3
test: all
	$(RUN_PROCS) $(call run, ./$(TARGET) +p6 )
	$(RUN_PROCS) $(call run, ./$(TARGET) +p6 -variant 1 )
	$(RUN_PROCS) $(call run, ./$(TARGET) +p6 -variant 2 )
	$(RUN_PROCS) $(call run, ./$(TARGET) +p6 -variant 3 )
	$(RUN_PROCS) $(call run, ./$(TARGET) +p6 -variant 4 )
	$(RUN_PROCS) $(call run, ./$(TARGET) +p6 -variant 5 )
