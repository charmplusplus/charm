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
	$(call restart_aborts,+LBNoSyncResume,ckptA,cannot be restarted with +LBNoSyncResume \[combo M91\])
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

smptest: test

clean:
	rm -f *.decl.h *.def.h *.o ckpt_async charmrun restart-abort.out
	rm -rf ckptA ckptB ckptAs ckptAn
