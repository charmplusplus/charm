-include ../../../common.mk
-include ../../../../include/conv-mach-opt.mak
CHARMC = ../../../../bin/charmc $(OPTS)

all: model_load

model_load: model_load.o
	$(CHARMC) -language charm++ -o $@ $< -module CommonLBs

model_load.decl.h model_load.def.h: model_load.ci
	$(CHARMC) $<

model_load.o: model_load.C model_load.decl.h
	$(CHARMC) -c $<

# The three-process lines need lcrun, so they are left out where RUN_PROCS is
# empty (not reconverse, or the Windows job's RUN_PROCS=).
ifeq ($(CMK_GDIR),reconverse)
RUN_PROCS = TESTRUN_PROCS=3
endif

# model_load.C describes the checks. All elements start on PE 0, so the other
# PEs, and in a multi-process run the other processes, have none. The lines
# with three processes fix their process count, so they run in the plain pass
# only.
test: model_load
	$(call run, ./model_load +p4 +balancer ModelLoadProbeLB)
	$(call run, ./model_load -nu 0 +p2 +balancer ModelLoadProbeLB)
	$(call run, ./model_load +p4 +LBAsync +balancer ModelLoadProbeLB)
ifeq ($(filter-out 0 1,$(TESTRUN_PROCS)),)
ifneq ($(RUN_PROCS),)
	$(RUN_PROCS) $(call run, ./model_load +p6 +balancer ModelLoadProbeLB)
endif
endif

smptest: test

clean:
	rm -f *.decl.h *.def.h *.o model_load charmrun
