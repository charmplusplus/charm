-include ../../../common.mk
-include ../../../../include/conv-mach-opt.mak
CHARMC = ../../../../bin/charmc $(OPTS)

all: array_destroy

array_destroy: array_destroy.o
	$(CHARMC) -language charm++ -o $@ $< -module CommonLBs

array_destroy.decl.h array_destroy.def.h: array_destroy.ci
	$(CHARMC) $<

array_destroy.o: array_destroy.C array_destroy.decl.h
	$(CHARMC) -c $<

# array_destroy.C describes the scenarios. instep: an array destroyed on PE 1
# while PE 1 is in a step (held open by a buffered move), then a second step
# that PE 1 must start. inserting: an array destroyed before its
# doneInserting(), then a step. held: arrays destroyed one by one while E waits
# at a barrier they hold off; only the last release may start the step (also
# under GreedyCentralLB, a CentralLB). With TESTRUN_PROCS=2 the +p3 lines are skipped
# (3 PEs do not divide into 2 processes), and +p2 puts one PE in each process.
# The lines with three processes (one PE each) fix their process count, so they
# run in the plain pass only, and need lcrun (not on Windows, whose job sets
# RUN_PROCS=).
ifeq ($(CMK_GDIR),reconverse)
RUN_PROCS = TESTRUN_PROCS=3
endif

test: array_destroy
	$(call run, ./array_destroy instep +p2 +balancer RotateLB)
	$(call run, ./array_destroy instep +p3 +balancer RotateLB)
	$(call run, ./array_destroy instep +p4 +balancer RotateLB)
	$(call run, ./array_destroy instep +p4 +balancer RotateLB +randomized_msgq)
	$(call run, ./array_destroy inserting +p2 +balancer RotateLB)
	$(call run, ./array_destroy inserting +p4 +balancer RotateLB +randomized_msgq)
	$(call run, ./array_destroy held +p2 +balancer RotateLB)
	$(call run, ./array_destroy held +p4 +balancer RotateLB +randomized_msgq)
	$(call run, ./array_destroy held +p3 +balancer GreedyCentralLB)
	$(call run, ./array_destroy heldlast +p4 +balancer RotateLB +randomized_msgq)
ifeq ($(filter-out 0 1,$(TESTRUN_PROCS)),)
ifneq ($(RUN_PROCS),)
	$(RUN_PROCS) $(call run, ./array_destroy instep +p3 +balancer RotateLB)
	$(RUN_PROCS) $(call run, ./array_destroy inserting +p3 +balancer RotateLB)
	$(RUN_PROCS) $(call run, ./array_destroy held +p3 +balancer RotateLB)
	$(RUN_PROCS) $(call run, ./array_destroy heldlast +p3 +balancer RotateLB)
endif
endif

smptest: test

clean:
	rm -f *.decl.h *.def.h *.o array_destroy charmrun
