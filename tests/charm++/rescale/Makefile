-include ../../common.mk
-include ../../../include/conv-mach-opt.mak
CHARMC = ../../../bin/charmc $(OPTS)

# shrink linked with tracing, where the build has it
ifeq ($(CMK_TRACE_ENABLED),1)
TRACED = shrink_traced
endif

all: rescale lbrescale shrink shrink_other giveup badmap $(TRACED)

rescale: rescale.o
	$(CHARMC) -language charm++ -o $@ $< -module CommonLBs -module CkMulticast

lbrescale: lbrescale.o
	$(CHARMC) -language charm++ -o $@ $< -module CommonLBs

lbrescale.decl.h lbrescale.def.h: lbrescale.ci
	$(CHARMC) $<

lbrescale.o: lbrescale.C lbrescale.decl.h
	$(CHARMC) -c $<

shrink: shrink.o
	$(CHARMC) -language charm++ -o $@ $< -module CommonLBs -module CkMulticast -module CkLoop -module allGather -module CkIO

shrink_other: shrink.o shrink_other.o
	$(CHARMC) -language charm++ -o $@ $^ -module CommonLBs -module CkMulticast -module CkLoop -module allGather -module CkIO

shrink_other.o: shrink_other.C
	$(CHARMC) -c $<

shrink_traced: shrink.o
	$(CHARMC) -language charm++ -o $@ $< -module CommonLBs -module CkMulticast -module CkLoop -module allGather -module CkIO -tracemode projections

shrink.decl.h shrink.def.h: shrink.ci
	$(CHARMC) $<

shrink.o: shrink.C shrink.decl.h
	$(CHARMC) -c $<

giveup: giveup.o
	$(CHARMC) -language charm++ -o $@ $< -module CommonLBs -module CkMulticast

badmap: badmap.o
	$(CHARMC) -language charm++ -o $@ $<

badmap.decl.h badmap.def.h: badmap.ci
	$(CHARMC) $<

badmap.o: badmap.C badmap.decl.h
	$(CHARMC) -c $<

giveup.decl.h giveup.def.h: giveup.ci
	$(CHARMC) $<

giveup.o: giveup.C giveup.decl.h
	$(CHARMC) -c $<

rescale.decl.h rescale.def.h: rescale.ci
	$(CHARMC) $<

rescale.o: rescale.C rescale.decl.h
	$(CHARMC) -c $<

# rescale in $(1) processes, one PE each, with options $(2): exits with
# status 0 and prints $(3), and $(4) if given.
define passes
	@TESTRUN_PROCS=$(1) $(call run, ./rescale +p$(1) +rescalable $(2)) > rescale.out 2>&1; rc=$$?; \
	cat rescale.out; \
	if [ $$rc -ne 0 ]; then \
	  echo "rescale $(2) in $(1) processes: exit $$rc"; exit 1; \
	elif ! grep -q "$(3)" rescale.out; then \
	  echo "rescale $(2) in $(1) processes: '$(3)' missing"; exit 1; \
	elif [ -n "$(4)" ] && ! grep -q "$(4)" rescale.out; then \
	  echo "rescale $(2) in $(1) processes: '$(4)' missing"; exit 1; \
	fi
	rm -f rescale.out
endef

# As passes, and $(4) must come before $(3) in the output.
define passes_after
	@TESTRUN_PROCS=$(1) $(call run, ./rescale +p$(1) +rescalable $(2)) > rescale.out 2>&1; rc=$$?; \
	cat rescale.out; \
	first=$$(grep -n "$(4)" rescale.out | head -1 | cut -d: -f1); \
	last=$$(grep -n "$(3)" rescale.out | head -1 | cut -d: -f1); \
	if [ $$rc -ne 0 ]; then \
	  echo "rescale $(2) in $(1) processes: exit $$rc"; exit 1; \
	elif [ -z "$$last" ]; then \
	  echo "rescale $(2) in $(1) processes: '$(3)' missing"; exit 1; \
	elif [ -z "$$first" ]; then \
	  echo "rescale $(2) in $(1) processes: '$(4)' missing"; exit 1; \
	elif [ $$first -ge $$last ]; then \
	  echo "rescale $(2) in $(1) processes: '$(4)' after '$(3)'"; exit 1; \
	fi
	rm -f rescale.out
endef

# As passes, and $(4) appears exactly $(5) times in the output.
define passes_count
	@TESTRUN_PROCS=$(1) $(call run, ./rescale +p$(1) +rescalable $(2)) > rescale.out 2>&1; rc=$$?; \
	cat rescale.out; \
	n=$$(grep -c "$(4)" rescale.out); \
	if [ $$rc -ne 0 ]; then \
	  echo "rescale $(2) in $(1) processes: exit $$rc"; exit 1; \
	elif ! grep -q "$(3)" rescale.out; then \
	  echo "rescale $(2) in $(1) processes: '$(3)' missing"; exit 1; \
	elif [ "$$n" -ne $(5) ]; then \
	  echo "rescale $(2) in $(1) processes: '$(4)' printed $$n times, expected $(5)"; exit 1; \
	fi
	rm -f rescale.out
endef

# As passes, and $(4) appears at least $(5) times in the output.
define passes_min
	@TESTRUN_PROCS=$(1) $(call run, ./rescale +p$(1) +rescalable $(2)) > rescale.out 2>&1; rc=$$?; \
	cat rescale.out; \
	n=$$(grep -c "$(4)" rescale.out); \
	if [ $$rc -ne 0 ]; then \
	  echo "rescale $(2) in $(1) processes: exit $$rc"; exit 1; \
	elif ! grep -q "$(3)" rescale.out; then \
	  echo "rescale $(2) in $(1) processes: '$(3)' missing"; exit 1; \
	elif [ "$$n" -lt $(5) ]; then \
	  echo "rescale $(2) in $(1) processes: '$(4)' printed $$n times, expected at least $(5)"; exit 1; \
	fi
	rm -f rescale.out
endef

# rescale +p$(1) $(2) in one process exits with a nonzero status and prints
# $(3).
define refused
	@TESTRUN_PROCS=1 $(call run, ./rescale +p$(1) $(2)) > rescale.out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then \
	  cat rescale.out; echo "rescale $(2): expected a nonzero exit"; exit 1; \
	elif ! grep -q "$(3)" rescale.out; then \
	  cat rescale.out; echo "rescale $(2): refusal message missing"; exit 1; \
	else \
	  echo "rescale +p$(1) $(2) refused as expected (exit $$rc)"; \
	fi
	rm -f rescale.out
endef

# rescale in $(1) processes, one PE each, with +rescalable and options $(2):
# exits with a nonzero status and prints $(3).
define aborts
	@TESTRUN_PROCS=$(1) $(call run, ./rescale +p$(1) +rescalable $(2)) > rescale.out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then \
	  cat rescale.out; echo "rescale $(2) in $(1) processes: expected a nonzero exit"; exit 1; \
	elif ! grep -q "$(3)" rescale.out; then \
	  cat rescale.out; echo "rescale $(2) in $(1) processes: abort message missing"; exit 1; \
	else \
	  echo "rescale $(2) in $(1) processes aborted as expected (exit $$rc)"; \
	fi
	rm -f rescale.out
endef

# lbrescale in $(1) processes, one PE each, with options $(2): exits with
# status 0 and prints $(3), and $(4) if given.
define lbpasses
	@TESTRUN_PROCS=$(1) $(call run, ./lbrescale +p$(1) $(2)) > lbrescale.out 2>&1; rc=$$?; \
	cat lbrescale.out; \
	if [ $$rc -ne 0 ]; then \
	  echo "lbrescale $(2) in $(1) processes: exit $$rc"; exit 1; \
	elif ! grep -q "$(3)" lbrescale.out; then \
	  echo "lbrescale $(2) in $(1) processes: '$(3)' missing"; exit 1; \
	elif [ -n "$(4)" ] && ! grep -q "$(4)" lbrescale.out; then \
	  echo "lbrescale $(2) in $(1) processes: '$(4)' missing"; exit 1; \
	fi
	rm -f lbrescale.out
endef

# shrink in $(1) processes, one PE each, with options $(2): PEs leave, and it
# ends with $(3) PEs. LCI can remove a process with its OFI backend only.
# $(4): the program, if not shrink. $(5), $(6): lines it also prints, if given.
define shrinks
	@LCI_ATTR_BACKEND=ofi TESTRUN_PROCS=$(1) $(call run, ./$(or $(4),shrink) +p$(1) $(2)) > shrink.out 2>&1; rc=$$?; \
	cat shrink.out; \
	if [ $$rc -ne 0 ]; then \
	  echo "shrink $(2) in $(1) processes: exit $$rc"; exit 1; \
	elif ! grep -q "shrink: PASSED, $(3) PEs at the end" shrink.out; then \
	  echo "shrink $(2) in $(1) processes: did not pass with $(3) PEs"; exit 1; \
	elif [ -n "$(5)" ] && ! grep -q "$(5)" shrink.out; then \
	  echo "shrink $(2) in $(1) processes: '$(5)' missing"; exit 1; \
	elif [ -n "$(6)" ] && ! grep -q "$(6)" shrink.out; then \
	  echo "shrink $(2) in $(1) processes: '$(6)' missing"; exit 1; \
	fi
	rm -f shrink.out
endef

# shrink in $(1) processes, one PE each, with options $(2): exits with a
# nonzero status and prints $(3). $(4): the program, if not shrink.
define shrinkaborts
	@LCI_ATTR_BACKEND=ofi TESTRUN_PROCS=$(1) $(call run, ./$(or $(4),shrink) +p$(1) $(2)) > shrink.out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then \
	  cat shrink.out; echo "shrink $(2) in $(1) processes: expected a nonzero exit"; exit 1; \
	elif ! grep -q "$(3)" shrink.out; then \
	  cat shrink.out; echo "shrink $(2) in $(1) processes: abort message missing"; exit 1; \
	else \
	  echo "shrink $(2) in $(1) processes aborted as expected (exit $$rc)"; \
	fi
	rm -f shrink.out
endef

# shrink in $(1) processes, one PE each, with options $(3), while $(2) more
# processes wait to join; it ends with $(4) PEs. $(5): environment. $(6): a
# line it also prints, if given.
define expands
	@$(5) LCI_ATTR_BACKEND=ofi sh ./expand.sh $(1) $(2) ./shrink $(3) $(TESTOPTS) > shrink.out 2>&1; rc=$$?; \
	cat shrink.out; \
	if [ $$rc -ne 0 ]; then \
	  echo "shrink $(3) in $(1) processes and $(2) that join: exit $$rc"; exit 1; \
	elif ! grep -q "shrink: PASSED, $(4) PEs at the end" shrink.out; then \
	  echo "shrink $(3) in $(1) processes and $(2) that join: did not pass with $(4) PEs"; exit 1; \
	elif [ -n "$(6)" ] && ! grep -q "$(6)" shrink.out; then \
	  echo "shrink $(3) in $(1) processes and $(2) that join: '$(6)' missing"; exit 1; \
	fi
	rm -f shrink.out
endef

# As expands, with giveup: prints $(4). The processes that join are started without
# the job's arguments.
define expands_giveup
	@JOIN_ARGS=-other LCI_ATTR_BACKEND=ofi sh ./expand.sh $(1) $(2) ./giveup $(3) $(TESTOPTS) > giveup.out 2>&1; rc=$$?; \
	cat giveup.out; \
	if [ $$rc -ne 0 ]; then \
	  echo "giveup $(3) in $(1) processes and $(2) that join: exit $$rc"; exit 1; \
	elif ! grep -q "$(4)" giveup.out; then \
	  echo "giveup $(3) in $(1) processes and $(2) that join: '$(4)' missing"; exit 1; \
	fi
	rm -f giveup.out
endef

# As expands, but exits with a nonzero status and prints $(4).
define expandaborts
	@LCI_ATTR_BACKEND=ofi sh ./expand.sh $(1) $(2) ./shrink $(3) $(TESTOPTS) > shrink.out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then \
	  cat shrink.out; echo "shrink $(3) in $(1) processes and $(2) that join: expected a nonzero exit"; exit 1; \
	elif ! grep -q "$(4)" shrink.out; then \
	  cat shrink.out; echo "shrink $(3) in $(1) processes and $(2) that join: abort message missing"; exit 1; \
	elif grep -q "did not end with the job" shrink.out; then \
	  cat shrink.out; exit 1; \
	else \
	  echo "shrink $(3) in $(1) processes and $(2) that join aborted as expected (exit $$rc)"; \
	fi
	rm -f shrink.out
endef

# giveup in $(1) processes, one PE each, with mode and options $(2): exits with
# status 0 and prints $(3).
define gives_up
	@LCI_ATTR_BACKEND=ofi TESTRUN_PROCS=$(1) $(call run, ./giveup $(2) +p$(1) $(SHRINK_OPTS)) > giveup.out 2>&1; rc=$$?; \
	cat giveup.out; \
	if [ $$rc -ne 0 ]; then \
	  echo "giveup $(2) in $(1) processes: exit $$rc"; exit 1; \
	elif ! grep -q "$(3)" giveup.out; then \
	  echo "giveup $(2) in $(1) processes: '$(3)' missing"; exit 1; \
	fi
	rm -f giveup.out
endef

# giveup, in mode $(2), writes a checkpoint in $(1) processes, of which $(3) are
# left at that time, and is restarted in $(4).
define gives_up_and_restarts
	@rm -rf giveup.ckpt
	$(call gives_up,$(1),$(2) giveup.ckpt,giveup: checkpoint written$(COMMA) $(3) PEs)
	$(call gives_up,$(4),+restart giveup.ckpt,giveup: PASSED after the restart$(COMMA) $(4) PEs)
	@rm -rf giveup.ckpt
endef

# badmap aborts at its send to an element whose home is not a PE (the second
# message: a build with assertions).
define badmap_aborts
	@TESTRUN_PROCS=1 $(call run, ./badmap +p2) > badmap.out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then \
	  cat badmap.out; echo "badmap: expected a nonzero exit"; exit 1; \
	elif ! grep -qE "Destnode [0-9]* out of range|Assertion pe >= 0 && pe < CkNumPes" badmap.out; then \
	  cat badmap.out; echo "badmap: abort message missing"; exit 1; \
	else \
	  echo "badmap aborted as expected (exit $$rc)"; \
	fi
	rm -f badmap.out
endef

# lbrescale in $(1) processes, one PE each, with options $(2): exits with a
# nonzero status and prints $(3).
define lbaborts
	@TESTRUN_PROCS=$(1) $(call run, ./lbrescale +p$(1) $(2)) > lbrescale.out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then \
	  cat lbrescale.out; echo "lbrescale $(2) in $(1) processes: expected a nonzero exit"; exit 1; \
	elif ! grep -q "$(3)" lbrescale.out; then \
	  cat lbrescale.out; echo "lbrescale $(2) in $(1) processes: abort message missing"; exit 1; \
	else \
	  echo "lbrescale $(2) in $(1) processes aborted as expected (exit $$rc)"; \
	fi
	rm -f lbrescale.out
endef

# The lines of more than one process are left out where RUN_PROCS is empty
# (the Windows job sets RUN_PROCS=).
ifeq ($(CMK_GDIR),reconverse)
RUN_PROCS = TESTRUN_PROCS=2
endif

HELD = rescale: held exit ran after rescale 1
POSTPONED = rescale: rescale 1 postponed once, then carried out
POSTPONED_EXIT = rescale: held exit ran after rescale 1 was postponed
POSTPONE_WARNING = Reconverse> Warning: rescale 1 postponed
CKPT_WRITTEN = rescale: checkpoint written after rescale 1
RESTARTED = rescale: restarted after rescale 1
CKPT_LB = +balancer GreedyRefineCentralLB
ANNOUNCED_AFTER_RESTART = rescale: request 1 announced on every PE after the restart
NOT_STARTUP = CkRescaleOrderPoint: called before Charm++ startup finished
NESTED = it was reached in a scheduler run inside an entry method
LB_OPTS = -lb +balancer GreedyRefineCentralLB
LB_DONE = rescale: 3 load balancing steps
WARN_ROUNDS = $(POSTPONE_WARNING): reduction rounds: 1 open
WARN_SECTION = $(POSTPONE_WARNING): section contributions:
WARN_MIGRATION = $(POSTPONE_WARNING): migrations and post messages:
WARN_HOLD = $(POSTPONE_WARNING): migration holds: 1 open
WARN_MESSAGES = $(POSTPONE_WARNING): reduction messages:
WARN_REGION = $(POSTPONE_WARNING): regions and channels: 1 open
DELAY_OPTS = -delaymsg +ckreduction_test_delay_one
HOLD_WARNING = Warning: the migration of Holder(0) to PE 0 has waited [0-9]* s for 1 migration hold (zero-copy post transfers to entry Holder::recv); it proceeds when they are released. Pause zero-copy messages
ALL_DONE = rescale: 3 rescales carried out
LB = +rescalable +balancer GreedyRefineCentralLB
LB_ZC = +rescalable +balancer RescaleNextPeLB -zcpup
LB_ZC_WARN = Reconverse> Warning: rescale 1 postponed: migrations and post messages
LB_ZC_DONE = 3 carried out, 1 postponements, .*all checks passed
LB_PASSED = all checks passed
LB_DEFAULT = 3 carried out, 0 postponements
LB_WITHHOLD = 3 carried out, 3 postponements
LB_HOLD2 = 3 carried out, 6 postponements
LB_SUPERSEDE = 3 carried out, 0 postponements, 3 superseded
LB_REFUSED = lbrescale: request 1 refused:.*
LB_POSTPONED = Charm++> Warning: rescale request 1 postponed at LB step [0-9]* (1 of 10): reduction rounds: 1 open
LB_KBOUND = $(LB_REFUSED)postponed at 3 load balancing steps (+rescale_max_postponements 3)
LB_INLINE = lbrescale: request 2 made inside the reply to request 1
LB_ORDERRETRY = lbrescale: CkRescaleOrderPoint during request 1's rescale point: postponed once, then carried out
LB_ASYNC = Warning: rescale request 1 postponed at LB step 0 (1 of 10): [0-9]* elements that joined with AtSync(0)
LB_NOT_STARTUP = CkRescaleRequest: called before Charm++ startup finished.*\[combo P23\]
LB_EVACUATE = $(LB) +LBNoBackground +rescale_test_evacuate
LB_EVACUATED = evacuate only (host time): moved 7 object(s) off 1 unavailable PE(s)
LB_EMPTIED = lbrescale: PE 2 was empty after step 0, which carried out its request, and held Cells after each of the 2 steps after it
LB_EMPTIED_AT = lbrescale: PE 2 was empty after step $(1), which carried out its request
LB_READYLATE = Warning: rescale request 1 postponed at LB step 0 (1 of 10): 7 moves off an unavailable PE had not left (ReadyMigrate(false)
# The P54 refusal at step $(1), $(2) elements in all, naming Cell(8) on PE 2.
lb_pinned = $(LB_REFUSED)at step $(1), an element is on a PE that is unavailable at the step ($(2) in all): Cell(8) of array [0-9]* on PE 2, which is not migratable \[combo P54\]
COMMA := ,
CKPT_IN_STEP = a disk checkpoint is in progress .* found at the step \[combo P76\]
CKPT_AT_POINT = a disk checkpoint is in progress .* found at the rescale point \[combo P76\]
# started after PE 0 has made its counts for the step, perhaps before the others have
CKPT_LATE = a disk checkpoint is in progress .* found at the .* \[combo P76\]
OTHER_ARGS = started with other arguments than the job
EXPAND_OPTS = +balancer GreedyRefineCentralLB
SHRINK_OPTS = +rescalable $(EXPAND_OPTS)
LB_OFF_PE0 = CkRescaleRequest: called on PE 1 \[combo P23\]
# shrink -done: the Branch of the process renumbered from PE 2 to PE 1 ran its .done callbacks
DONE_RENUMBERED = shrink: -done: PE 1, PE 2 before the rescale, ran the .done callbacks of a CkPut and a CkGet
DONE_POSTPONED = $(POSTPONE_WARNING): held array messages
# shrink -done :1: the round after the rescale that adds the joining process's PE
DONE_JOINED = shrink: -done round 1: a CkPut and a CkGet with .done on each of 3 PEs, 1 rescales carried out

ifeq ($(CMK_SHRINK_EXPAND),1)
test: rescale lbrescale shrink shrink_other giveup badmap $(TRACED)
	$(call badmap_aborts)
	$(call passes,1,-raw,rescale: 3 rescales carried out)
	$(call passes,1,-exit,Reconverse> Rescale 1: continuing)
	$(call passes,1,-exitthreaded,Reconverse> Rescale 1: continuing)
	$(call passes,1,-exitheld,$(HELD))
	$(call passes,1,$(LB_OPTS),rescale: 3 rescales carried out,$(LB_DONE))
	$(call aborts,1,-orderinmain,$(NOT_STARTUP))
	$(call aborts,1,-pollnested,$(NESTED))
	$(call lbpasses,1,$(LB),$(LB_PASSED),$(LB_DEFAULT))
	$(call lbpasses,1,$(LB) -withhold,$(LB_PASSED),$(LB_WITHHOLD))
	$(call lbpasses,1,$(LB) -withhold -holdsteps 2,$(LB_PASSED),$(LB_HOLD2))
	$(call lbpasses,1,$(LB) -withhold -holdsteps 3 +rescale_max_postponements 3 -expectrefused,$(LB_PASSED),$(LB_KBOUND))
	$(call lbpasses,1,$(LB) -sameentry,$(LB_PASSED))
	$(call lbpasses,1,$(LB) -supersede,$(LB_PASSED),$(LB_SUPERSEDE))
	$(call lbpasses,1,$(LB) +LBDebug 1 -supersedestep,$(LB_SUPERSEDE),superseded during step)
	$(call lbpasses,1,$(LB) -supersederefused,$(LB_PASSED),$(LB_DEFAULT))
	$(call lbpasses,1,$(LB) -inlineretry +rescale_max_postponements 1,$(LB_PASSED),$(LB_INLINE))
	$(call lbpasses,1,$(LB) -orderretry,$(LB_PASSED),$(LB_ORDERRETRY))
	$(call lbpasses,1,$(LB) -refuse +MetaLB,$(LB_REFUSED).*+MetaLB.*\[combo M15\])
	$(call lbpasses,1,$(LB) -refuse +LBAsync,$(LB_REFUSED)at the request.*+LBAsync.*\[combo M23\])
	$(call lbpasses,1,$(LB) -refuse +LBPeriod 100,$(LB_REFUSED)at the request.*+LBPeriod 100.*\[combo M37\])
	$(call lbpasses,1,+rescalable -refuse +balancer TreeLB,$(LB_REFUSED).*load balancer TreeLB.*\[combo M55\]; use one.*+balancer GreedyRefineCentralLB)
	$(call lbpasses,1,+rescalable -refuse,$(LB_REFUSED).*needs a load balancer.*\[combo M55\])
	$(call lbpasses,1,$(LB) -refuse -target 2,$(LB_REFUSED)the request asks for 2 PEs.*\[combo P26\])
	$(call lbpasses,1,$(LB) -refuse -keep0,$(LB_REFUSED)the request names PE 0 as leaving \[combo P25\])
	$(call lbpasses,1,$(LB) -refuseregion -expectrefused +rescale_max_postponements 2,$(LB_REFUSED)postponed at 2 load balancing steps.*\[combo M30\]; when the request arrives,$(LB_PASSED))
	$(call lbpasses,1,$(LB) -refuseregion -droplater,$(LB_PASSED),postponed at LB step 0 (1 of 10): 1 .*\[combo M30\])
	$(call lbpasses,1,$(LB) -refusepersistent -expectrefused +rescale_max_postponements 2,$(LB_REFUSED)postponed at 2 load balancing steps.*\[combo M33\]; when the request arrives,$(LB_PASSED))
	$(call lbpasses,1,$(LB) -refusepersistent -droplater,$(LB_PASSED),postponed at LB step 0 (1 of 10): [12] .*\[combo M33\])
	$(call lbpasses,1,+balancer GreedyRefineCentralLB -refuse,$(LB_REFUSED)this run cannot rescale.*start the program with +rescalable)
	$(call lbaborts,1,$(LB) -requestinmain,$(LB_NOT_STARTUP))
	$(call passes,1,-withhold,$(POSTPONED),$(WARN_ROUNDS))
	$(call passes,1,-section,$(POSTPONED),$(WARN_SECTION))
	$(call passes,1,-migratemeearly,$(POSTPONED),$(WARN_MIGRATION))
	$(call passes,1,-hold,$(POSTPONED),$(WARN_HOLD))
	$(call passes,1,-holddestroy,$(POSTPONED),$(WARN_HOLD))
	$(call passes,1,-region,$(POSTPONED),$(WARN_REGION))
	@rm -rf rescale.ckpt
	$(call passes,1,-raw -ckpt rescale.ckpt $(CKPT_LB),$(CKPT_WRITTEN),rescale: 3 rescales carried out)
	$(call passes,1,+restart rescale.ckpt,$(RESTARTED),$(ANNOUNCED_AFTER_RESTART))
	@rm -rf rescale.ckpt
	$(call gives_up_and_restarts,1,refused,1,1)
ifneq ($(RUN_PROCS),)
	$(call passes,2,-raw,rescale: 3 rescales carried out)
	$(call passes,3,-raw -demand,rescale: 3 rescales carried out,rescale: 24 elements created on demand$(COMMA) 48 messages)
	$(call passes,3,-raw -iters 4 -every 1,rescale: 4 rescales carried out)
	$(call passes,2,-exit,Reconverse> Rescale 1: continuing)
	$(call passes,2,-exitthreaded,Reconverse> Rescale 1: continuing)
	$(call passes,2,-exitheld,$(HELD))
	$(call passes,2,$(LB_OPTS),rescale: 3 rescales carried out,$(LB_DONE))
	$(call passes,2,-postpone,$(POSTPONED),$(POSTPONE_WARNING))
	$(call passes,3,-postpone,$(POSTPONED),$(POSTPONE_WARNING))
	$(call passes_after,2,-postponeexit,$(POSTPONED_EXIT),$(POSTPONE_WARNING))
	$(call passes_after,3,-postponeexit,$(POSTPONED_EXIT),$(POSTPONE_WARNING))
	$(call aborts,2,-orderinmain,$(NOT_STARTUP))
	$(call aborts,2,-pollnested,$(NESTED))
	$(call lbpasses,2,$(LB),$(LB_PASSED),$(LB_DEFAULT))
	$(call lbpasses,3,$(LB),$(LB_PASSED),$(LB_DEFAULT))
	# +LBNoSyncResume with two steps without a request after each final reply
	# (-gap 2). Asserted: the requests are carried out and no step counts as
	# resumed together (LBManager::syncResumeSteps() is 0 on every PE). Not
	# asserted: which steps resume per PE and which together; the count
	# cannot tell them apart.
	$(call lbpasses,2,$(LB) -gap 2 +LBNoSyncResume,$(LB_PASSED),$(LB_DEFAULT))
	$(call lbpasses,2,$(LB) -withhold,$(LB_WITHHOLD),$(LB_POSTPONED))
	$(call lbpasses,3,$(LB) -withhold,$(LB_WITHHOLD),$(LB_POSTPONED))
	$(call lbpasses,2,$(LB) -withhold -holdsteps 3 +rescale_max_postponements 3 -expectrefused,$(LB_PASSED),$(LB_KBOUND); at step [0-9]*: reduction rounds: 1 open)
	$(call lbpasses,2,$(LB) -gap 2,$(LB_PASSED),$(LB_DEFAULT))
	$(call lbpasses,3,$(LB) -withhold -gap 2,$(LB_PASSED),$(LB_WITHHOLD))
	$(call lbpasses,2,$(LB) -sameentry,$(LB_PASSED))
	$(call lbpasses,3,$(LB) -sameentry,$(LB_PASSED))
	$(call lbpasses,2,$(LB) -supersede,$(LB_PASSED),$(LB_SUPERSEDE))
	$(call lbpasses,2,$(LB) +LBDebug 1 -supersedestep,$(LB_SUPERSEDE),superseded during step)
	$(call lbpasses,3,$(LB) +LBDebug 1 -supersedestep,$(LB_SUPERSEDE),superseded during step)
	$(call lbpasses,2,$(LB) -supersederefused,$(LB_PASSED),$(LB_DEFAULT))
	$(call lbpasses,2,$(LB) -inlineretry +rescale_max_postponements 1,$(LB_PASSED),$(LB_INLINE))
	$(call lbpasses,2,$(LB) -orderretry,$(LB_PASSED),$(LB_ORDERRETRY))
	$(call lbpasses,2,$(LB) -oneatsync,$(LB_PASSED),$(LB_DEFAULT))
	$(call lbpasses,3,$(LB) -oneatsync,$(LB_PASSED),$(LB_DEFAULT))
	$(call lbpasses,1,$(LB) -quiet,$(LB_PASSED),$(LB_DEFAULT))
	$(call lbpasses,3,$(LB) -quiet,$(LB_PASSED),$(LB_DEFAULT))
	$(call lbpasses,3,$(LB_EVACUATE) -keeplast -quiet,$(LB_PASSED),$(LB_EMPTIED))
	$(call lbpasses,2,$(LB_ZC),$(LB_ZC_WARN),$(LB_ZC_DONE))
	$(call lbpasses,3,$(LB_ZC),$(LB_ZC_WARN),$(LB_ZC_DONE))
	$(call lbpasses,2,$(LB) +LBNoBackground -asyncjoin,$(LB_PASSED),$(LB_ASYNC))
	$(call lbpasses,3,$(LB) +LBNoBackground -asyncjoin,$(LB_PASSED),$(LB_ASYNC))
	$(call lbpasses,3,$(LB) -withhold +LBPeerDecision +LBScatterThreshold 1 +LBForceBatches 2 +LBCentPE 1,$(LB_PASSED),$(LB_WITHHOLD))
	$(call lbpasses,3,$(LB) -withhold +LBPeerDecision +LBScatterThreshold 2,$(LB_PASSED),$(LB_WITHHOLD))
	$(call lbpasses,2,$(LB) +LBGreedyRefineTolerance 0,$(LB_PASSED),$(LB_DEFAULT))
	$(call lbpasses,2,$(LB) -refuseregion -expectrefused +rescale_max_postponements 2,$(LB_REFUSED)postponed at 2 load balancing steps.*\[combo M30\]; when the request arrives,$(LB_PASSED))
	$(call lbpasses,2,$(LB) -refuseregion -droplater,$(LB_PASSED),postponed at LB step 0 (1 of 10): 1 .*\[combo M30\])
	$(call lbpasses,3,$(LB) -refusepersistent -expectrefused +rescale_max_postponements 2,$(LB_REFUSED)postponed at 2 load balancing steps.*\[combo M33\]; when the request arrives,$(LB_PASSED))
	$(call lbpasses,3,$(LB) -refusepersistent -droplater,$(LB_PASSED),postponed at LB step 0 (1 of 10): [12] .*\[combo M33\])
	$(call lbpasses,2,$(LB) -asyncelsewhere,$(LB_REFUSED)at step [0-9]*.*CkLBSetAsync.*\[combo M23\],$(LB_PASSED))
	$(call lbpasses,2,$(LB) -refuse -keeplast,$(LB_REFUSED)the request asks for 2 PEs and keeps 1, and 0 processes wait to join.*\[combo P26\])
	$(call lbpasses,3,$(LB_EVACUATE) +LBDebug 1 -keeplast,$(LB_EVACUATED),$(LB_EMPTIED))
	$(call lbpasses,3,$(LB) +rescale_test_evacuate -keeplast -slowstep,$(LB_PASSED),$(LB_EMPTIED))
	$(call lbpasses,3,$(LB_EVACUATE) -keeplast -pinned,$(LB_PASSED),$(call lb_pinned,0,1))
ifneq ($(TEST_TIER),pr)
	$(call lbpasses,4,$(LB_EVACUATE) +LBDebug 1 -keepmid,$(LB_EVACUATED),$(LB_EMPTIED))
	$(call lbpasses,2,$(LB_EVACUATE) -refuse -keeplast -target 2,$(LB_REFUSED)the request asks for 2 PEs and keeps 1, and 0 processes wait to join.*\[combo P26\])
	$(call lbpasses,2,$(LB_EVACUATE) -refuse -keep0,$(LB_REFUSED)the request names PE 0 as leaving \[combo P25\])
	$(call lbpasses,3,$(LB_EVACUATE) -keeplast -pinnedonly +LBGreedyRefineTolerance 0,$(LB_PASSED),$(call lb_pinned,0,1))
	$(call lbpasses,3,+rescalable +rescale_test_evacuate +balancer GreedyCentralLB -keeplast -pinned,$(LB_PASSED),$(call lb_pinned,0,1))
	$(call lbpasses,3,+rescalable +rescale_test_evacuate +balancer GreedyRefineCentralGPULB -keeplast -pinned,$(LB_PASSED),$(call lb_pinned,0,1))
	$(call lbpasses,3,$(LB_EVACUATE) -keeplast -pinned -withhold,$(LB_PASSED),$(call lb_pinned,1,1))
	$(call lbpasses,4,$(LB_EVACUATE) -keepmid -keeplast -pinned,$(LB_PASSED),$(call lb_pinned,0,2))
	$(call lbpasses,4,$(LB_EVACUATE) -keepmid +LBPeerDecision +LBScatterThreshold 1 +LBCentPE 2,$(LB_PASSED),$(LB_EMPTIED))
	$(call lbpasses,3,$(LB_EVACUATE) -keeplast -oneatsync,$(LB_PASSED),$(LB_EMPTIED))
	$(call lbpasses,3,$(LB_EVACUATE) -keeplast -oneatsync -readylate,$(LB_READYLATE),$(call LB_EMPTIED_AT,1))
	$(call lbpasses,3,$(LB_EVACUATE) -keeplast -asyncjoin,$(call LB_EMPTIED_AT,1),$(LB_ASYNC))
	$(call lbpasses,4,$(LB_EVACUATE) -avail 1 -keeplast -keepall,$(LB_PASSED),lbrescale: PE 1 was empty after each of the 4 steps, and PE 0's vector is the program's)
	$(call lbaborts,2,$(LB_EVACUATE) -avail 0 -keeplast,CkRescaleRequest: request 1 drops every PE that set_avail_vector leaves available.*\[combo P55\])
endif
# These set their own numbers of processes: once is enough.
ifneq ($(TESTRUN_PROCS),2)
	$(call gives_up_and_restarts,3,nostep,3,2)
	$(call gives_up_and_restarts,3,postponed +rescale_max_postponements 1,3,2)
	$(call gives_up_and_restarts,3,second,2,1)
	$(call gives_up_and_restarts,4,middle,3,2)
	@# refused at the step; the restarted run, in as many processes, removes a PE
	@rm -rf giveup.ckpt
	$(call gives_up,3,step giveup.ckpt,giveup: checkpoint written$(COMMA) 3 PEs)
	$(call gives_up,3,+restart giveup.ckpt,giveup: PASSED after the restart$(COMMA) 2 PEs)
	@rm -rf giveup.ckpt
	$(call gives_up,3,intime,giveup: PASSED)
	$(call gives_up,3,replaced,giveup: PASSED$(COMMA) 3 requests$(COMMA) 2 PEs)
	$(call gives_up,3,other,giveup: PASSED$(COMMA) 2 requests$(COMMA) 2 PEs)
	$(call gives_up,3,held,giveup: PASSED$(COMMA) 40 requests$(COMMA) 3 PEs)
	$(call gives_up,3,inpoint,giveup: PASSED)
	@if grep "Warning: rescale request .* postponed" giveup.out; then echo "giveup inpoint: the rescale point was postponed"; exit 1; fi
	$(call shrinks,2,1 $(SHRINK_OPTS),1)
	$(call shrinks,4,3 $(SHRINK_OPTS),3)
	$(call shrinks,4,1 $(SHRINK_OPTS),3)
	$(call shrinks,4,1 -quiet $(SHRINK_OPTS),3)
	$(call shrinks,4,1$(COMMA)3 $(SHRINK_OPTS),2)
	$(call shrinks,4,3 2 1 $(SHRINK_OPTS),1)
	$(call shrinks,4,1 1 1 $(SHRINK_OPTS),1)
	$(call shrinks,4,2 $(SHRINK_OPTS) +LBPeerDecision +LBScatterThreshold 1,3)
	$(call shrinks,4,-early 3 1 $(SHRINK_OPTS),2)
	$(call shrinks,4,-reuse 1 $(SHRINK_OPTS),3)
	$(call shrinks,4,-reuse 3 $(SHRINK_OPTS),3)
	$(call shrinks,3,-section 1 $(SHRINK_OPTS),2)
	$(call shrinks,6,-section 1$(COMMA)4 2 1 $(SHRINK_OPTS),2)
	$(call shrinks,4,-section -client=3 1 $(SHRINK_OPTS),3)
	$(call shrinks,3,-homed=1 1 $(SHRINK_OPTS),2)
	$(call shrinks,3,-homed=2 1 $(SHRINK_OPTS),2)
	$(call shrinks,6,-homed=4 4$(COMMA)5 1 1 $(SHRINK_OPTS),2)
	$(call shrinks,4,-own 3 1 1 $(SHRINK_OPTS),1)
	$(call shrinks,3,-homed=1 -cclient 1 $(SHRINK_OPTS),3)
	$(call shrinks,3,-homed=2 -cclient 1 $(SHRINK_OPTS),2)
	$(call shrinks,3,-homed=1 -cclient=fn 1 $(SHRINK_OPTS),3)
	$(call shrinks,3,-section -client=1 1 $(SHRINK_OPTS),3)
	$(call shrinks,3,-homed=1 -lateclient 1 $(SHRINK_OPTS),2)
	$(call shrinks,5,-homed=3 -lateclient -refusedfirst 3 1$(COMMA)3 2 $(SHRINK_OPTS) +rescale_max_postponements 1,2)
	$(call shrinks,5,-homed=2 -setclient 2 2 2 $(SHRINK_OPTS),2)
	$(call shrinks,4,-own 2 1 $(SHRINK_OPTS) +LBPeerDecision +LBScatterThreshold 1,2)
	$(call shrinks,4,-section -cross -client=3 2 $(SHRINK_OPTS),3)
	$(call shrinks,3,-homed=2 -cross 1 $(SHRINK_OPTS),2)
	$(call shrinks,6,-homed=4 -cross 4$(COMMA)5 1 1 $(SHRINK_OPTS),2)
	$(call shrinks,3,-homed=1 -cross -half 1 $(SHRINK_OPTS),2)
	$(call shrinks,3,-homed=1 -cross -lateclient 1 $(SHRINK_OPTS),2)
	$(call shrinks,5,-homed=2 -cross -setclient 2 2 2 $(SHRINK_OPTS),2)
	$(call shrinks,3,-homed=1 -cross -partclients 1 $(SHRINK_OPTS),2)
	$(call shrinks,3,-section -cross -client=1 1 $(SHRINK_OPTS),3)
	$(call shrinks,3,-dyn 1 $(SHRINK_OPTS),3)
	$(call shrinks,3,-groupsection 1 $(SHRINK_OPTS),3)
	$(call shrinks,3,-section -once 1 $(SHRINK_OPTS),2)
	$(call shrinks,6,-homed=4 -once 4$(COMMA)5 1 1 $(SHRINK_OPTS),2)
	$(call shrinks,4,-own -once 3 1 1 $(SHRINK_OPTS),1)
	$(call shrinks,6,-homed=2 -cross -once 1$(COMMA)4 2 1 $(SHRINK_OPTS),2)
	$(call shrinks,3,-section -copy 1 $(SHRINK_OPTS),2)
	$(call shrinks,3,-deadsection 1 $(SHRINK_OPTS),2)
	$(call shrinks,6,-homed=4 -copy 4$(COMMA)5 1 1 $(SHRINK_OPTS),2)
	$(call shrinkaborts,3,-stale 1 $(SHRINK_OPTS),PE . has no member of its section \[combo P49\])
ifneq ($(TRACED),)
	@# tracing: a request that keeps every PE is carried out, one that drops a PE is refused
	$(call shrinks,2,:0 $(SHRINK_OPTS),2,$(TRACED))
	$(call shrinkaborts,2,1 $(SHRINK_OPTS),request 1 refused: .*tracing.*\[combo P69\],$(TRACED))
	@rm -f $(TRACED).*
endif
	$(call shrinks,3,-fixed 1 $(SHRINK_OPTS),3)
	$(call shrinkaborts,3,2 $(SHRINK_OPTS) +LBCentPE 2,request 1: the request removes PE 2$(COMMA) where the central balancer runs (+LBCentPE) \[combo P26\])
	$(call shrinks,4,-chare=3 1 $(SHRINK_OPTS),4)
	$(call shrinks,4,-chare=0 -by=3 1 $(SHRINK_OPTS),4)
	$(call shrinks,4,-chare=1 3 $(SHRINK_OPTS),3)
	@# a message to a dead chare whose PE left, and with it, or not, the PE that made the chare
	$(call shrinkaborts,4,-deadchare=2 2$(COMMA)3 $(SHRINK_OPTS),id 2:1$(COMMA) which no longer exists: it was deleted)
	$(call shrinkaborts,4,-deadchare=0 2$(COMMA)3 $(SHRINK_OPTS),id 0:1$(COMMA) which no longer exists: it was deleted)
	$(call shrinks,4,-chare=1 2 2 $(SHRINK_OPTS),2)
	$(call shrinks,4,-ckloop 1 $(SHRINK_OPTS),3)
	$(call shrinks,3,1 $(SHRINK_OPTS) +balancer GreedyCentralLB,2)
	@# .done before and after a rescale that renumbers PE 2 to PE 1; with -early also after the postponed rescale point
	$(call shrinks,3,-done 1 $(SHRINK_OPTS),2,,$(DONE_RENUMBERED))
	$(call shrinks,3,-done 1 $(SHRINK_OPTS) +region_messages,2,,$(DONE_RENUMBERED))
	$(call shrinks,3,-done -early 1 $(SHRINK_OPTS) +region_messages,2,,$(DONE_RENUMBERED),$(DONE_POSTPONED))
	$(call shrinks,3,-chare=1 1 $(SHRINK_OPTS),3)
	$(call shrinks,4,-latechare=3 1 $(SHRINK_OPTS),4)
	$(call shrinks,3,-latechare=1 1 $(SHRINK_OPTS),3)
	$(call shrinkaborts,2,-resetgroup 1 $(SHRINK_OPTS),rescaleReset() of the array map CountMap created a group or an array.*\[combo P26\])
	$(call shrinkaborts,2,-allgather 1 $(SHRINK_OPTS),AllGather does not support that: it is made for the PEs at its creation.*\[combo P26\])
	$(call shrinkaborts,2,-iosession 1 $(SHRINK_OPTS),BufferNodeMap does not support that: it maps an open CkIO read session.*\[combo P26\])
	$(call shrinks,6,1$(COMMA)2 1 $(SHRINK_OPTS),3)
	$(call shrinks,4,1$(COMMA)2$(COMMA)3 $(SHRINK_OPTS),1)
	$(call shrinks,4,1 $(SHRINK_OPTS) +LBCentPE 3,3)
	$(call expands,1,1,:1 $(EXPAND_OPTS),2)
	$(call expands,2,1,-quiet :1 $(EXPAND_OPTS),3)
	$(call expands,3,1,1:1 $(EXPAND_OPTS),3)
	$(call expands,3,1,-reuse :1 $(EXPAND_OPTS),4)
	@# a process that joins runs under the job's options, not its own
	$(call expands,2,1,:1 $(EXPAND_OPTS) +region_messages,3,JOIN_ARGS=-other,$(OTHER_ARGS))
	$(call expands,2,1,:1 $(EXPAND_OPTS),3,JOIN_ARGS=+region_messages,$(OTHER_ARGS))
	$(call expands,2,1,:1 $(EXPAND_OPTS) +LBCentPE 1,3,JOIN_ARGS=-other,$(OTHER_ARGS))
	@# the job's file of the topology is not written again by the process that joins
	$(call expands,2,1,:1 $(EXPAND_OPTS) +printTopo rescale.topo,3,JOIN_ARGS=-other,$(OTHER_ARGS))
	@grep -q "NumPes -  2" rescale.topo.0 || { cat rescale.topo.0; exit 1; }
	@rm -f rescale.topo.0
ifeq ($(CMK_REPLAYSYSTEM),1)
	@# a recorded run refuses the request, and the process that waits does not
	@# write the log of the job's PE 0 (a gap or no log otherwise)
	$(call expands,2,1,-refusedfirst :1 $(EXPAND_OPTS) +record +recplay-logsize 129,2,JOIN_ARGS=-other REFUSED=1,request 1: .*\[combo P85\])
	@test -s shrinkckreplay_0.log && tr -d '\000' < shrinkckreplay_0.log | cmp - shrinkckreplay_0.log
	@rm -f shrinkckreplay_*
endif
	@# a job restarted from a checkpoint, whose arguments contain +restart
	@rm -rf giveup.ckpt
	$(call gives_up,2,join giveup.ckpt,giveup: checkpoint written$(COMMA) 2 PEs)
	$(call expands_giveup,2,1,+restart giveup.ckpt $(EXPAND_OPTS),giveup: PASSED after the restart$(COMMA) 3 PEs)
	@rm -rf giveup.ckpt
	$(call expands,4,1,1:1 $(EXPAND_OPTS),4)
	$(call expands,2,1,-run :1 $(EXPAND_OPTS),3)
	@# a process of another program is refused, and the job goes on
	$(call expands,2,1,:1 $(EXPAND_OPTS),3,FOREIGN=SHRINK_OTHER=1)
	@# also one that differs in its code only
	$(call expands,2,1,:1 $(EXPAND_OPTS),3,FOREIGN_PROG=./shrink_other)
	@# singleton chares: PEs join, one with the number of a PE that left; an
	@# initproc routine that makes a chare aborts the job at startup (P86), so
	@# no process joins (one started with it would wait for the job)
	$(call expands,2,2,-chare=1 :2 $(EXPAND_OPTS),4)
	$(call expands,3,2,-chare=1 2:1 2:1 $(EXPAND_OPTS),3)
	$(call expandaborts,2,0,-earlychare $(EXPAND_OPTS),A chare is created in an initproc or initnode routine.*\[combo P86\])
	$(call expands,1,2,:1 :1 $(EXPAND_OPTS),3)
	$(call expands,2,3,:1 1 :2 $(EXPAND_OPTS),4)
	$(call expands,2,3,-section :1 1 :2 $(EXPAND_OPTS),4)
	$(call expands,3,2,-again 1:1 :1 $(EXPAND_OPTS),4)
	$(call expands,4,2,-section 1$(COMMA)2:2 $(EXPAND_OPTS),4)
	$(call expands,2,3,-own 1:2 1:1 1 $(EXPAND_OPTS),2)
	$(call expands,3,2,-homed=2 2:1 1:1 $(EXPAND_OPTS),3)
	$(call expands,3,1,-section -once 1:1 $(EXPAND_OPTS),3)
	$(call expands,3,2,-homed=1 -copy 1:1 :1 $(EXPAND_OPTS) +LBNoSyncResume,4)
	$(call expands,3,3,-own -once 1:1 2:1 1:1 $(EXPAND_OPTS),3)
	$(call expands,2,1,-dyn :1 $(EXPAND_OPTS),3)
	@# the PE that joins resumes a step as the others do
	$(call expands,2,1,-wasasync :1 $(EXPAND_OPTS),3)
	$(call expands,2,1,-wasasync 1:1 $(EXPAND_OPTS) +LBScatterThreshold 1,2)
	$(call expands,2,1,:1 $(EXPAND_OPTS) +LBNoSyncResume,3)
	$(call expands,2,1,-destroygroup 1:1 $(EXPAND_OPTS),2)
	$(call expands,2,1,-livegroup :1 $(EXPAND_OPTS),2,REFUSED=1)
	$(call expands,2,1,-latehandler :1 $(EXPAND_OPTS),2,REFUSED=1)
	$(call expands,2,1,-mainreducer :1 $(EXPAND_OPTS),2,REFUSED=1)
	$(call expandaborts,4,1,-stalemap :1 $(EXPAND_OPTS),^Reason: PE 4 aborted: .*array map CountMap gives index 83 .*\[combo P26\])
	$(call expands,2,1,-early :1 $(EXPAND_OPTS),3)
	$(call expands,2,1,-done :1 $(EXPAND_OPTS) +region_messages,3,,$(DONE_JOINED))
	$(call expands,3,1,-objloads 2:1 $(EXPAND_OPTS),3)
	$(call expands,1,3,:3 1$(COMMA)2$(COMMA)3 $(EXPAND_OPTS),1)
	$(call expands,4,2,1$(COMMA)2:2 $(EXPAND_OPTS),4)
	$(call expands,2,2,:2 +balancer GreedyCentralLB,4)
	$(call expands,2,2,:1 :1 $(EXPAND_OPTS) +balancer GreedyCentralLB,4)
	$(call expands,2,1,-ckloop :1 $(EXPAND_OPTS),3)
	$(call expands,2,2,-next :2 1 $(EXPAND_OPTS),3)
	$(call expands,4,2,-startup :2 $(EXPAND_OPTS),6)
	@# disk checkpoints: one in the step that carries a request aborts; restarts from one written after a rescale
	@rm -rf shrink.ckpt
	$(call expandaborts,2,1,-ckptstep=shrink.ckpt :1 $(EXPAND_OPTS),$(CKPT_IN_STEP))
	$(call shrinkaborts,3,-ckptstep=shrink.ckpt 1 $(SHRINK_OPTS),$(CKPT_IN_STEP))
	$(call shrinkaborts,3,-ckptlate=shrink.ckpt 1 $(SHRINK_OPTS),$(CKPT_LATE))
	$(call expandaborts,1,1,-ckptlate=shrink.ckpt :1 $(EXPAND_OPTS),$(CKPT_AT_POINT))
	@rm -rf shrink.ckpt
	$(call shrinks,4,-ckpt=shrink.ckpt 1 $(SHRINK_OPTS),3)
	$(call shrinks,3,+restart shrink.ckpt $(SHRINK_OPTS),3)
	@rm -rf shrink.ckpt
	$(call expands,2,1,-chare=1 -ckpt=shrink.ckpt :1 $(EXPAND_OPTS),3)
	$(call shrinks,3,+restart shrink.ckpt $(SHRINK_OPTS),3)
	@rm -rf shrink.ckpt
endif
	$(call lbaborts,2,$(LB) -requestinmain,$(LB_NOT_STARTUP))
	$(call lbaborts,2,$(LB) -requestoffpe0,$(LB_OFF_PE0))
	$(call passes,2,-withhold,$(POSTPONED),$(WARN_ROUNDS))
	$(call passes,3,-withhold,$(POSTPONED),$(WARN_ROUNDS))
	$(call passes,2,-section,$(POSTPONED),$(WARN_SECTION))
	$(call passes,3,-section,$(POSTPONED),$(WARN_SECTION))
	$(call passes,2,-migratemeearly,$(POSTPONED),$(WARN_MIGRATION))
	$(call passes,3,-migratemeearly,$(POSTPONED),$(WARN_MIGRATION))
	$(call passes,2,-hold,$(POSTPONED),$(WARN_HOLD))
	$(call passes,3,-hold,$(POSTPONED),$(WARN_HOLD))
	$(call passes,2,-holddestroy,$(POSTPONED),$(WARN_HOLD))
	$(call passes,3,-holddestroy,$(POSTPONED),$(WARN_HOLD))
	$(call passes,2,-region,$(POSTPONED),$(WARN_REGION))
	$(call passes,2,-withholdgroup,$(POSTPONED),$(WARN_ROUNDS))
	$(call passes,3,-withholdgroup,$(POSTPONED),$(WARN_ROUNDS))
	$(call passes,2,-withholdnode,$(POSTPONED),$(WARN_ROUNDS))
	$(call passes,3,-withholdnode,$(POSTPONED),$(WARN_ROUNDS))
	$(call passes,2,-withholdbarrier,$(POSTPONED),$(WARN_ROUNDS))
	$(call passes,3,-withholdbarrier,$(POSTPONED),$(WARN_ROUNDS))
	$(call passes_count,2,-destroyarray,$(ALL_DONE),$(POSTPONE_WARNING),0)
	$(call passes_count,3,-destroyarray,$(ALL_DONE),$(POSTPONE_WARNING),0)
	$(call passes,2,$(DELAY_OPTS),$(POSTPONED),$(WARN_MESSAGES))
	$(call passes,3,$(DELAY_OPTS),$(POSTPONED),$(WARN_MESSAGES))
	$(call passes_min,2,-holdwarn +migration_hold_warn_seconds 1,$(ALL_DONE),$(HOLD_WARNING),2)
	$(call passes,2,-raw -ckpt rescale.ckpt $(CKPT_LB),$(CKPT_WRITTEN),rescale: 3 rescales carried out)
	$(call passes,2,+restart rescale.ckpt,$(RESTARTED),$(ANNOUNCED_AFTER_RESTART))
	@rm -rf rescale.ckpt
endif
	$(call refused,2,+rescalable -raw,needs one PE per process)
	$(call refused,1,+rescalable +randomized_msgq -raw,cannot be combined with +randomized_msgq: drop one of the two options)
	$(call refused,1,-raw,CkRescaleOrderPoint: this run cannot rescale: this run was not started with ConverseInitRescalable (Charm++: +rescalable): start the program with +rescalable)
else
test: rescale lbrescale shrink giveup badmap
	$(call badmap_aborts)
	$(call refused,1,+rescalable -raw,+rescalable: this Charm++ was built without --enable-shrinkexpand: build it with --enable-shrinkexpand)
	$(call refused,1,-raw,CkRescaleOrderPoint: this run cannot rescale: reconverse was built without RECONVERSE_SHRINK_EXPAND.*build it with --enable-shrinkexpand)
	$(call lbpasses,1,+balancer GreedyRefineCentralLB -refuse,lbrescale: request 1 refused: this run cannot rescale: reconverse was built without RECONVERSE_SHRINK_EXPAND.*build it with --enable-shrinkexpand)
endif

# A rescalable run has one PE per process; test checks the refusal of two.
smptest: all

clean:
	rm -rf shrinkckreplay_* rescale.topo.0 rescale rescale.o rescale.decl.h rescale.def.h rescale.out rescale.ckpt charmrun \
	  lbrescale lbrescale.o lbrescale.decl.h lbrescale.def.h lbrescale.out \
	  shrink shrink.o shrink.decl.h shrink.def.h shrink.out shrink.ckpt \
	  shrink_other shrink_other.o shrink_traced shrink_traced.* \
	  badmap badmap.o badmap.decl.h badmap.def.h badmap.out \
	  giveup giveup.o giveup.decl.h giveup.def.h giveup.out giveup.ckpt
