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

# model_load $(1) in one process must abort with the message $(2).
define aborts
	@TESTRUN_PROCS=1 $(call run, ./model_load $(1)) > abort.out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then \
	  cat abort.out; echo "model_load $(1): expected a nonzero exit"; exit 1; \
	elif ! grep -q "$(2)" abort.out; then \
	  cat abort.out; echo "model_load $(1): abort message missing"; exit 1; \
	else \
	  echo "model_load $(1) aborted as expected (exit $$rc)"; \
	fi
	rm -f abort.out
endef

# model_load.C describes the checks; none passes or fails on how long something
# took. All elements start on PE 0, so the other PEs, and in a multi-process run
# the other processes, have none.
#  - ModelLoadProbeLB (-probe): the background excludes the time of elements
#    whose load the program sets (-nu 4; -nu 0 is the control) and includes
#    Main's spin; the balancer receives what predictLBLoad returns (-predict)
#    and the set values, unscaled under +LBAsync.
#  - The balancer paths: CentralLB (GreedyCentralLB, GreedyRefineCentralLB,
#    +LBAsync, +MetaLB), TreeLB (GreedyLB) and DistBaseLB (DistributedLB).
#    HybridBaseLB is not built as a balancer module, so it has no line. The
#    GreedyCentralLB line with -flat is the control: when element 0's hook
#    returns what the others' return, element 0 shares its PE.
#  - -charge: a group entry method charges time to elements, which the
#    measured load passed to the hook must include.
#  - -send: hooks send under +LBCommOn while CentralLB builds its statistics.
# The abort lines and the lines with three processes fix their process count,
# so they run in the plain pass only.
test: model_load
	$(call run, ./model_load -nu 4 -steps 3 -probe +p4 +balancer ModelLoadProbeLB)
	$(call run, ./model_load -steps 3 -probe +p2 +balancer ModelLoadProbeLB)
	$(call run, ./model_load -predict -nu 4 -steps 3 -probe +p4 +balancer ModelLoadProbeLB)
	$(call run, ./model_load -predict -nu 4 -steps 3 -probe +p4 +LBAsync +balancer ModelLoadProbeLB)
	$(call run, ./model_load -predict -expect alone +p4 +balancer GreedyCentralLB)
	$(call run, ./model_load -flat -expect shared +p4 +balancer GreedyCentralLB)
	$(call run, ./model_load -predict -nu 4 -expect alone +p4 +balancer GreedyRefineCentralLB)
	$(call run, ./model_load -predict -expect alone -charge +p4 +balancer GreedyLB)
	$(call run, ./model_load -predict -expect stay0 +p4 +balancer DistributedLB)
	$(call run, ./model_load -predict -nu 4 -expect alone +p4 +LBAsync +balancer GreedyCentralLB)
	$(call run, ./model_load -predict -meta -steps 20 -expect alone +p4 +MetaLB +balancer GreedyCentralLB)
	$(call run, ./model_load -predict -send -nu 4 -expect alone +p4 +LBCommOn +balancer GreedyCentralLB)
ifeq ($(filter-out 0 1,$(TESTRUN_PROCS)),)
	$(call aborts,-negative +p2 +balancer GreedyCentralLB,combo M74)
	$(call aborts,-misuse destroy +p2 +balancer GreedyCentralLB,combo M82)
ifneq ($(RUN_PROCS),)
	$(RUN_PROCS) $(call run, ./model_load -predict -nu 4 -steps 3 -probe +p6 +balancer ModelLoadProbeLB)
	$(RUN_PROCS) $(call run, ./model_load -predict -expect alone -charge +p6 +balancer GreedyLB)
	$(RUN_PROCS) $(call run, ./model_load -predict -expect stay0 +p6 +balancer DistributedLB)
	$(RUN_PROCS) $(call run, ./model_load -predict -nu 4 -expect alone +p6 +LBAsync +balancer GreedyCentralLB)
	$(RUN_PROCS) $(call run, ./model_load -predict -meta -steps 20 -expect alone +p6 +MetaLB +balancer GreedyCentralLB)
	$(RUN_PROCS) $(call run, ./model_load -predict -send -nu 4 -expect alone +p6 +LBCommOn +balancer GreedyCentralLB)
endif
endif

smptest: test

clean:
	rm -f *.decl.h *.def.h *.o model_load charmrun abort.out
