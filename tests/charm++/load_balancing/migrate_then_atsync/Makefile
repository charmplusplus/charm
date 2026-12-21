-include ../../../common.mk
-include ../../../../include/conv-mach-opt.mak
CHARMC = ../../../../bin/charmc $(OPTS)

all: migrate_then_atsync

migrate_then_atsync: migrate_then_atsync.o
	$(CHARMC) -language charm++ -o $@ $< -module CommonLBs

migrate_then_atsync.decl.h migrate_then_atsync.def.h: migrate_then_atsync.ci
	$(CHARMC) $<

migrate_then_atsync.o: migrate_then_atsync.C migrate_then_atsync.decl.h
	$(CHARMC) -c $<

# migrate_then_atsync $(1) in one process must abort with the message $(2).
# One process: an abort in one process of a multi-process job may leave the
# other running.
define aborts
	@TESTRUN_PROCS=1 $(call run, ./migrate_then_atsync $(1)) > abort.out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then \
	  cat abort.out; echo "migrate_then_atsync $(1): expected a nonzero exit"; exit 1; \
	elif ! grep -q "$(2)" abort.out; then \
	  cat abort.out; echo "migrate_then_atsync $(1): abort message missing"; exit 1; \
	else \
	  echo "migrate_then_atsync $(1) aborted as expected (exit $$rc)"; \
	fi
	rm -f abort.out
endef

# 4level.json needs two processes, so it is left out where RUN_PROCS is empty.
ifeq ($(CMK_GDIR),reconverse)
RUN_PROCS = TESTRUN_PROCS=2
endif

# Elements migrateMe() to the next PE, then run three AtSync steps (#4195).
# which = 3, 4: a move the balancer ordered is dropped, the element destroyed
# (3) or moved elsewhere with migrateMe (4), under the TreeLB strategies
# GreedyLB and RotateLB (with "late", the drop is the destination's last event
# of the step), a 3-level tree (the decision forwarded through the process
# level), +LBAsync, and across two processes a 4-level tree whose moves between
# processes go through load tokens ("cross": the dropped move must be one of
# those). which = 5: a dropped move of an element that joined with AtSync(0)
# aborts as an asynchronous arrival does. which = 6, 7: the element is
# destroyed (6) or moved elsewhere (7) after its PE sent the step's statistics
# and before the decision, under RotateLB, +LBAsync, and with 4level.json for an
# element whose move goes through load tokens (element 2; +LBNoBackground keeps
# the decision a function of the elements' fixed loads: element 2 is a token only
# while the load moved between the two process groups is between 14 and 20
# units, so a change to those loads or to the strategy can move it off that path).
# The abort (one process) and the 4level.json lines (two processes) fix their
# process count, so they run in the plain pass only; with TESTRUN_PROCS=2 they
# would repeat the same runs. The other lines run in both passes.
test: migrate_then_atsync
	$(call run, ./migrate_then_atsync 0 +p2 +balancer RotateLB)
	$(call run, ./migrate_then_atsync 1 +p2 +balancer RotateLB)
	$(call run, ./migrate_then_atsync 2 +p2 +balancer RotateLB)
	$(call run, ./migrate_then_atsync 1 +p2 +balancer GreedyRefineLB)
	$(call run, ./migrate_then_atsync 2 +p4 +balancer GreedyRefineLB)
	$(call run, ./migrate_then_atsync 2 +p4 +balancer RotateLB)
	$(call run, ./migrate_then_atsync 3 +p4 +balancer GreedyLB)
	$(call run, ./migrate_then_atsync 4 +p4 +balancer GreedyLB)
	$(call run, ./migrate_then_atsync 3 late +p4 +balancer RotateLB)
	$(call run, ./migrate_then_atsync 4 late +p4 +balancer RotateLB)
	$(call run, ./migrate_then_atsync 3 +p4 +balancer TreeLB +TreeLBFile 3level.json)
	$(call run, ./migrate_then_atsync 3 +p4 +LBAsync +balancer GreedyLB)
	$(call run, ./migrate_then_atsync 6 +p4 +balancer RotateLB)
	$(call run, ./migrate_then_atsync 7 +p4 +balancer RotateLB)
	$(call run, ./migrate_then_atsync 6 +p4 +LBAsync +balancer RotateLB)
ifeq ($(filter-out 0 1,$(TESTRUN_PROCS)),)
	$(call aborts,5 +p4 +balancer GreedyLB,TreeLB does not support asynchronous arrivals)
ifneq ($(RUN_PROCS),)
	$(RUN_PROCS) $(call run, ./migrate_then_atsync 3 cross +p4 +balancer TreeLB +TreeLBFile 4level.json)
	$(RUN_PROCS) $(call run, ./migrate_then_atsync 4 cross +p4 +balancer TreeLB +TreeLBFile 4level.json)
	$(RUN_PROCS) $(call run, ./migrate_then_atsync 6 victim=2 +p4 +LBNoBackground +balancer TreeLB +TreeLBFile 4level.json)
endif
endif

smptest: test

clean:
	rm -f *.decl.h *.def.h *.o migrate_then_atsync charmrun abort.out
