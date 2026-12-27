-include ../../../common.mk
-include ../../../../include/conv-mach-opt.mak
CHARMC = ../../../../bin/charmc $(OPTS)

all: resume_once

resume_once: resume_once.o
	$(CHARMC) -language charm++ -o $@ $< -module CommonLBs

resume_once.decl.h resume_once.def.h: resume_once.ci
	$(CHARMC) $<

resume_once.o: resume_once.C resume_once.decl.h
	$(CHARMC) -c $<

# resume_once.C describes the scenarios. twice: an element handed the first
# step back on PE 0 joins the second step on the last PE before that PE resumes
# the first, then moves to PE 0 in the second step; with 4 PEs in two processes
# the moves cross processes. twicesolo: the same with that element the last
# PE's only AtSync element. twiceasync: that element joins with AtSync(0), as a
# TCharm thread does (not under TreeLB). insert: each element inserts one on its
# own PE from the first step's ResumeFromSync. ResumeOnceLB is a CentralLB,
# ResumeOnceDistLB a DistBaseLB; RotateLB (TreeLB) makes the same moves for
# twicesolo on 2 PEs. The twice rows run with +LBNoSyncResume, since every
# PE resuming each step together is the default. With TESTRUN_PROCS=2 the +p3 lines are skipped (3 PEs do
# not divide into 2 processes), and +p2 puts one PE in each process. The lines
# with three processes (one PE each) fix their process count, so they run in
# the plain pass only, and need lcrun (not on Windows, whose job sets
# RUN_PROCS=).
ifeq ($(CMK_GDIR),reconverse)
RUN_PROCS = TESTRUN_PROCS=3
endif

test: resume_once
	$(call run, ./resume_once twice +p2 +balancer ResumeOnceLB +LBNoSyncResume)
	$(call run, ./resume_once twice +p3 +balancer ResumeOnceLB +LBNoSyncResume)
	$(call run, ./resume_once twice +p3 +balancer ResumeOnceLB +randomized_msgq +LBNoSyncResume)
	$(call run, ./resume_once twice +p4 +balancer ResumeOnceLB +LBNoSyncResume)
	$(call run, ./resume_once twice +p4 +balancer ResumeOnceDistLB +LBNoSyncResume)
	$(call run, ./resume_once twicesolo +p2 +balancer ResumeOnceLB +LBNoSyncResume)
	$(call run, ./resume_once twicesolo +p4 +balancer ResumeOnceLB +LBNoSyncResume)
	$(call run, ./resume_once twicesolo +p2 +balancer RotateLB +LBNoSyncResume)
	$(call run, ./resume_once twicesolo +p2 +balancer ResumeOnceDistLB +LBNoSyncResume)
	$(call run, ./resume_once twicesolo +p4 +balancer ResumeOnceDistLB +LBNoSyncResume)
	$(call run, ./resume_once twiceasync +p3 +balancer ResumeOnceLB +LBNoSyncResume)
	$(call run, ./resume_once twiceasync +p4 +balancer ResumeOnceLB +LBNoSyncResume)
	$(call run, ./resume_once twiceasync +p4 +balancer ResumeOnceDistLB +LBNoSyncResume)
	$(call run, ./resume_once insert +p2 +balancer ResumeOnceLB)
	$(call run, ./resume_once insert +p3 +balancer ResumeOnceLB +randomized_msgq)
	$(call run, ./resume_once insert +p4 +balancer ResumeOnceLB)
	$(call run, ./resume_once insert +p4 +balancer ResumeOnceDistLB)
ifeq ($(filter-out 0 1,$(TESTRUN_PROCS)),)
ifneq ($(RUN_PROCS),)
	$(RUN_PROCS) $(call run, ./resume_once twice +p3 +balancer ResumeOnceLB +LBNoSyncResume)
	$(RUN_PROCS) $(call run, ./resume_once twicesolo +p3 +balancer ResumeOnceLB +LBNoSyncResume)
	$(RUN_PROCS) $(call run, ./resume_once twicesolo +p3 +balancer ResumeOnceDistLB +LBNoSyncResume)
	$(RUN_PROCS) $(call run, ./resume_once twiceasync +p3 +balancer ResumeOnceLB +LBNoSyncResume)
	$(RUN_PROCS) $(call run, ./resume_once insert +p3 +balancer ResumeOnceLB)
endif
endif

smptest: test

clean:
	rm -f *.decl.h *.def.h *.o resume_once charmrun
