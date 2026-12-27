-include ../../../common.mk
-include ../../../../include/conv-mach-opt.mak
CHARMC = ../../../../bin/charmc $(OPTS)

all: resume_direct_move

resume_direct_move: resume_direct_move.o
	$(CHARMC) -language charm++ -o $@ $< -module CommonLBs

resume_direct_move.decl.h resume_direct_move.def.h: resume_direct_move.ci
	$(CHARMC) $<

resume_direct_move.o: resume_direct_move.C resume_direct_move.decl.h
	$(CHARMC) -c $<

# resume_direct_move $(1) in one process must abort with the message $(2).
define aborts
	@TESTRUN_PROCS=1 $(call run, ./resume_direct_move $(1)) > abort.out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then \
	  cat abort.out; echo "resume_direct_move $(1): expected a nonzero exit"; exit 1; \
	elif ! grep -q "$(2)" abort.out; then \
	  cat abort.out; echo "resume_direct_move $(1): abort message missing"; exit 1; \
	else \
	  echo "resume_direct_move $(1) aborted as expected (exit $$rc)"; \
	fi
	rm -f abort.out
endef

# resume_direct_move.C describes the modes. GreedyCentralLB is a CentralLB,
# DistributedLB a DistBaseLB, TreeLB the default tree; each resumes a PE's
# elements in CkSyncBarrier::resumeClients. The -perpe 1 row has no balancer,
# so the element is handed back by AtSyncWait, outside that loop.
test: resume_direct_move
	$(call run, ./resume_direct_move destroymsg +p2 +balancer GreedyCentralLB)
	$(call run, ./resume_direct_move destroymsg +p4 +balancer DistributedLB)
	$(call run, ./resume_direct_move destroymsg +p4 +balancer TreeLB)
	$(call run, ./resume_direct_move destroylater +p4 +balancer GreedyCentralLB)
	$(call run, ./resume_direct_move exitlater +p2 +balancer GreedyCentralLB)
	$(call aborts,migrate +p2 +balancer GreedyCentralLB,combo M129)
	$(call aborts,destroy +p2 +balancer TreeLB,combo M129.*ckDestroyLater.*later entry method)
	$(call aborts,migrate -perpe 1 +p2,combo M129)

smptest: test

clean:
	rm -f *.decl.h *.def.h *.o resume_direct_move charmrun abort.out
