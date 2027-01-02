-include ../../../common.mk
-include ../../../../include/conv-mach-opt.mak
CHARMC = ../../../../bin/charmc $(OPTS)

all: quiet_step

quiet_step: quiet_step.o
	$(CHARMC) -language charm++ -o $@ $< -module CommonLBs

quiet_step.decl.h quiet_step.def.h: quiet_step.ci
	$(CHARMC) $<

quiet_step.o: quiet_step.C quiet_step.decl.h
	$(CHARMC) -c $<

# quiet_step.C describes the checks. An expected abort: the run fails and its
# output names $(2).
expect_abort = @$(1) $(call run, ./quiet_step $(2)) > abort.out 2>&1; rc=$$?; cat abort.out; \
	if [ $$rc -eq 0 ] || ! grep -q -e '$(3)' abort.out; then \
	  echo "quiet_step $(2): expected an abort naming $(3)"; exit 1; fi; rm -f abort.out

# The lines with three processes fix their process count, so they run in the
# plain pass only, and need lcrun (not on Windows, whose job sets RUN_PROCS=).
ifeq ($(CMK_GDIR),reconverse)
RUN_PROCS = TESTRUN_PROCS=3
endif

test: quiet_step
	$(call run, ./quiet_step +p1 +balancer GreedyRefineCentralLB)
	$(call run, ./quiet_step +p4 -expect rotate +balancer RotateLB)
	$(call run, ./quiet_step +p4 -start qd -hook 1 +balancer GreedyRefineLB)
	$(call run, ./quiet_step +p4 -hook 1 +balancer GreedyRefineCentralLB)
	$(call run, ./quiet_step +p4 +balancer TreeLB)
	$(call run, ./quiet_step +p4 -pinned 1 -expect rotate +balancer RotateLB)
	$(call run, ./quiet_step +p4 -model 1 -hook 1 +balancer GreedyRefineCentralLB)
	$(call run, ./quiet_step +p4 +balancer DistributedLB)
	$(call run, ./quiet_step +p4 -start qd +balancer DiffusionLB)
	$(call run, ./quiet_step +p6 -expect rotate -hook 1 +balancer RotateLB +randomized_msgq)
	$(call run, ./quiet_step +p4 -done group0 -expect rotate +balancer RotateLB)
	$(call run, ./quiet_step +p4 -done cfn -start qd -expect rotate +balancer RotateLB)
	$(call expect_abort,,+p2 -refuse atsync +balancer GreedyRefineCentralLB,\[combo M136\])
	$(call expect_abort,,+p2 +balancer GreedyRefineCentralLB +LBAsync,\[combo M137\])
	$(call expect_abort,,+p2 +balancer GreedyRefineCentralLB +MetaLB,\[combo M138\])
	$(call expect_abort,,+p2 +balancer GreedyRefineCentralLB +LBPeriod 0.5,\[combo M139\])
	$(call expect_abort,,+p2 +balancer GreedyRefineCentralLB +LBNoSyncResume,\[combo M140\])
	$(call expect_abort,,+p2 -refuse insert +balancer GreedyRefineCentralLB,\[combo M142\])
	$(call expect_abort,,+p2,no balancer is loaded)
	$(call expect_abort,,+p2 -refuse nodone +balancer GreedyRefineCentralLB,does not run on PE 0)
	$(call expect_abort,,+p2 -refuse notpe0 +balancer GreedyRefineCentralLB,does not run on PE 0)
	$(call expect_abort,,+p2 -refuse twice +balancer GreedyRefineCentralLB,CkStartQuietStep)
	@$(call run, ./quiet_step +p2 -refuse deliver +balancer GreedyRefineCentralLB) > deliver.out 2>&1; rc=$$?; cat deliver.out; \
	if ! grep -q 'skipped' deliver.out && { [ $$rc -eq 0 ] || ! grep -q 'delivered to migratable array element' deliver.out; }; then \
	  echo "quiet_step -refuse deliver: expected the runtime's abort 'delivered to migratable array element'"; exit 1; fi; rm -f deliver.out
ifeq ($(filter-out 0 1,$(TESTRUN_PROCS)),)
ifneq ($(RUN_PROCS),)
	$(RUN_PROCS) $(call run, ./quiet_step +p3 -expect rotate +balancer RotateLB)
	$(RUN_PROCS) $(call run, ./quiet_step +p3 -start qd +balancer DiffusionLB)
	$(call expect_abort,$(RUN_PROCS),+p3 -expect rotate -refuse pupbuffer +balancer RotateLB,\[combo M141\])
endif
endif

smptest: test

clean:
	rm -f *.decl.h *.def.h *.o quiet_step charmrun abort.out deliver.out
