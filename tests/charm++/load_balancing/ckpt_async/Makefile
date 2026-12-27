-include ../../../common.mk
CHARMC = ../../../../bin/charmc $(OPTS)

all: ckpt_async

ckpt_async: ckpt_async.o
	$(CHARMC) -language charm++ -o $@ $< -module CommonLBs

ckpt_async.decl.h ckpt_async.def.h: ckpt_async.ci
	$(CHARMC) $<

ckpt_async.o: ckpt_async.C ckpt_async.decl.h
	$(CHARMC) -c $<

# A disk checkpoint started while a load balancing step is in flight is written
# after the step ends. Variant A calls AtSyncWait() before the checkpoint
# completes, variant B after; each first run is followed by a restart from its
# checkpoint. The +LBAsync lines use +randomized_msgq, since the order of the
# step's resume, the checkpoint's completion and the moves varies. The
# +LBNoSyncResume pair runs the split calls with per-PE resume. A checkpoint
# taken under +LBAsync must not restart with +LBNoSyncResume (restart_aborts).
RUN = ./ckpt_async
LB = +balancer GreedyRefineCentralGPULB

# A restart from $(2) with $(1) that must exit nonzero and print $(3).
define restart_aborts
	@$(call run, $(RUN) +p4 $(1) $(LB) +restart $(2) ) > restart-abort.out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then \
	  cat restart-abort.out; echo "restart from $(2) with $(1): expected a nonzero exit"; exit 1; \
	elif ! grep -q "$(3)" restart-abort.out; then \
	  cat restart-abort.out; echo "restart from $(2) with $(1): abort message missing"; exit 1; \
	else \
	  echo "restart from $(2) with $(1) aborted as expected (exit $$rc)"; \
	fi
	rm -f restart-abort.out
endef

test: all
	-rm -rf ckptA ckptB ckptAs ckptAn
	$(call run, $(RUN) A ckptA +p4 +LBAsync $(LB) +randomized_msgq )
	-sync
	$(call run, $(RUN) +p4 +LBAsync $(LB) +restart ckptA )
	$(call restart_aborts,+LBNoSyncResume,ckptA,cannot be restarted with +LBNoSyncResume \[combo M93\])
	$(call run, $(RUN) B ckptB +p4 +LBAsync $(LB) +randomized_msgq )
	-sync
	$(call run, $(RUN) +p4 +LBAsync $(LB) +restart ckptB )
	# The split calls without +LBAsync: the barrier waits for every element.
	$(call run, $(RUN) A ckptAs +p4 $(LB) )
	-sync
	$(call run, $(RUN) +p4 $(LB) +restart ckptAs )
	$(call run, $(RUN) A ckptAn +p4 +LBNoSyncResume $(LB) )
	-sync
	$(call run, $(RUN) +p4 +LBNoSyncResume $(LB) +restart ckptAn )
	-rm -rf ckptA ckptB ckptAs ckptAn
	# The DistBaseLB balancers: the restart's step at iteration 8 runs on the
	# state their pup sets, must be the named balancer's step 1 and must move an
	# element (-move8). At 2 PEs the rotating loads leave nothing for DiffusionLB
	# to improve at iteration 8, so those rows load PE 0 instead (-heavy-pe0).
	# The +p4 DistributedLB rows have no -move8: its random picks move nothing
	# there in about 1 run in 1,500 (0.4^8).
	-rm -rf $(DIST_CKPTS)
	$(call run, $(RUN) A ckptD2 +p2 +balancer DistributedLB )
	-sync
	$(call restart_by,+p2 +balancer DistributedLB -heavy-pe0 -move8 +restart ckptD2,DistributedLB)
	$(call run, $(RUN) A ckptD4 +p4 +balancer DistributedLB )
	-sync
	$(call restart_by,+p4 +balancer DistributedLB +restart ckptD4,DistributedLB)
	$(call run, $(RUN) A ckptF2 +p2 +balancer DiffusionLB )
	-sync
	$(call restart_by,+p2 +balancer DiffusionLB -heavy-pe0 -move8 +restart ckptF2,DiffusionLB)
	$(call run, $(RUN) A ckptF4 +p4 +balancer DiffusionLB )
	-sync
	$(call restart_by,+p4 +balancer DiffusionLB -move8 +restart ckptF4,DiffusionLB)
	# Under +LBNoSyncResume a DistBaseLB step ends on arrival counts instead of
	# the move ledger: a restarted DiffusionLB step must still end there and
	# move an element. (LoadBalance zeroes the counts at every step, so this
	# row does not check initLB's reset.)
	$(call run, $(RUN) A ckptFn4 +p4 +LBNoSyncResume +balancer DiffusionLB )
	-sync
	$(call restart_by,+p4 +LBNoSyncResume +balancer DiffusionLB -move8 +restart ckptFn4,DiffusionLB)
	# SFCLB claims the position and key slots again at a restart (initState,
	# from its pup): the restarted step must read every element's position
	# (-pos) from its slot, not fall back to the array index.
	$(call run, $(RUN) A ckptS4 +p4 +balancer SFCLB -pos )
	-sync
	$(call restart_by,+p4 +balancer SFCLB -pos -move8 +restart ckptS4,SFCLB)
	grep "8 position(s), 0 array index(es)" restart-lb.out > /dev/null || \
	{ echo "ckpt_async: the restarted SFCLB step did not read the positions"; exit 1; }
	# Two +balancer entries. The first run's step at iteration 4 is
	# DistributedLB's, which hands over to DiffusionLB. A restart starts the
	# list again at its first entry (LBManager::pup does not save
	# currentLBIndex), so the restarted step is DistributedLB's again, and it
	# hands over through turnOff and turnOn. No row here runs Strategy on a
	# restored balancer with seqno > 0; ckpt_restart's DistributedLB row does.
	$(call run, $(RUN) A ckptC4 +p4 +balancer DistributedLB +balancer DiffusionLB )
	-sync
	$(call restart_by,+p4 +balancer DistributedLB +balancer DiffusionLB +restart ckptC4,DistributedLB)
	-rm -rf $(DIST_CKPTS) restart-lb.out

DIST_CKPTS = ckptD2 ckptD4 ckptF2 ckptF4 ckptFn4 ckptS4 ckptC4

# A restart, $(1) its arguments, whose step 1 must be balancer $(2)'s: under
# +LBDebug 1 PE 0 prints the balancer's name when the step starts and ends.
define restart_by
	$(call run, $(RUN) $(1) +LBDebug 1 ) > restart-lb.out 2>&1; rc=$$?; cat restart-lb.out; \
	if [ $$rc -ne 0 ]; then exit $$rc; fi; \
	grep "\[$(2)\] Load balancing step 1 starting" restart-lb.out > /dev/null && \
	grep "$(2)> step 1 finished" restart-lb.out > /dev/null || \
	{ echo "ckpt_async $(1): no step 1 by $(2) in the output"; exit 1; }
endef

smptest: test

clean:
	rm -f *.decl.h *.def.h *.o ckpt_async charmrun restart-abort.out
	rm -rf ckptA ckptB ckptAs ckptAn $(DIST_CKPTS) restart-lb.out
