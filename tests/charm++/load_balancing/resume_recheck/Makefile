-include ../../../common.mk
-include ../../../../include/conv-mach-opt.mak
CHARMC = ../../../../bin/charmc $(OPTS)

all: resume_recheck

resume_recheck: resume_recheck.o
	$(CHARMC) -language charm++ -o $@ $< -module CommonLBs

resume_recheck.decl.h resume_recheck.def.h: resume_recheck.ci
	$(CHARMC) $<

resume_recheck.o: resume_recheck.C resume_recheck.decl.h
	$(CHARMC) -c $<

# resume_recheck.C describes the scenarios: PE 1, held in a step by a buffered
# move, loses every registration it took at the step's fire (destroy: its
# location managers are deleted; bound: an array bound to the only one is
# created and its doneInserting() arrives) and records the next step's kick, or
# (ahead) gets an element that joins the next step there; after its resume it
# must fire that step. PEs resume each on their own: every row passes
# +LBNoSyncResume, since synchronized resume is the default (the test aborts
# under +LBSyncResume or +LBAsync). With TESTRUN_PROCS=2, +p2 puts one PE in each
# process. The lines with three processes (one PE each) fix their process
# count, so they run in the plain pass only, and need lcrun (not on Windows,
# whose job sets RUN_PROCS=).
ifeq ($(CMK_GDIR),reconverse)
RUN_PROCS = TESTRUN_PROCS=3
endif

test: resume_recheck
	$(call run, ./resume_recheck destroy +p2 +balancer RotateLB +LBNoSyncResume)
	$(call run, ./resume_recheck destroy +p4 +balancer RotateLB +randomized_msgq +LBNoSyncResume)
	$(call run, ./resume_recheck bound +p2 +balancer RotateLB +LBNoSyncResume)
	$(call run, ./resume_recheck bound +p4 +balancer RotateLB +randomized_msgq +LBNoSyncResume)
	$(call run, ./resume_recheck ahead +p2 +balancer RotateLB +LBNoSyncResume)
	$(call run, ./resume_recheck ahead +p4 +balancer RotateLB +randomized_msgq +LBNoSyncResume)
ifeq ($(filter-out 0 1,$(TESTRUN_PROCS)),)
ifneq ($(RUN_PROCS),)
	$(RUN_PROCS) $(call run, ./resume_recheck destroy +p3 +balancer RotateLB +LBNoSyncResume)
	$(RUN_PROCS) $(call run, ./resume_recheck bound +p3 +balancer RotateLB +LBNoSyncResume)
	$(RUN_PROCS) $(call run, ./resume_recheck ahead +p3 +balancer RotateLB +LBNoSyncResume)
endif
endif

smptest: test

clean:
	rm -f *.decl.h *.def.h *.o resume_recheck charmrun
