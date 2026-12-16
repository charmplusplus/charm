-include ../../common.mk
-include ../../../include/conv-mach-opt.mak
CHARMC=../../../bin/charmc $(OPTS)

all: immigrate_before_array

immigrate_before_array.decl.h immigrate_before_array.def.h: immigrate_before_array.ci
	$(CHARMC) immigrate_before_array.ci

immigrate_before_array: immigrate_before_array.C immigrate_before_array.decl.h immigrate_before_array.def.h
	$(CHARMC) -language charm++ immigrate_before_array.C -o immigrate_before_array

# Six processes of one PE each: process 5 gets a broadcast from process 0
# through process 1. In one process the test prints a skipped line. Not run
# where RUN_PROCS is empty (the Windows job sets RUN_PROCS=).
ifeq ($(CMK_GDIR),reconverse)
RUN_PROCS = TESTRUN_PROCS=6
endif

test: immigrate_before_array
	$(call run, ./immigrate_before_array +p2)
ifneq ($(RUN_PROCS),)
	$(RUN_PROCS) $(call run, ./immigrate_before_array +p6)
endif

smptest: immigrate_before_array
	$(call run, ./immigrate_before_array +p4 ++ppn 4)

clean:
	rm -f *.decl.h *.def.h *.o immigrate_before_array charmrun
