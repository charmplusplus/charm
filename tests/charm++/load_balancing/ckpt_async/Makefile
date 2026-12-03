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
# step's resume, the checkpoint's completion and the moves varies.
RUN = ./ckpt_async
LB = +balancer GreedyRefineCentralGPULB

test: all
	-rm -rf ckptA ckptB ckptAs
	$(call run, $(RUN) A ckptA +p4 +LBAsync $(LB) +randomized_msgq )
	-sync
	$(call run, $(RUN) +p4 +LBAsync $(LB) +restart ckptA )
	$(call run, $(RUN) B ckptB +p4 +LBAsync $(LB) +randomized_msgq )
	-sync
	$(call run, $(RUN) +p4 +LBAsync $(LB) +restart ckptB )
	# The split calls without +LBAsync: the barrier waits for every element.
	$(call run, $(RUN) A ckptAs +p4 $(LB) )
	-sync
	$(call run, $(RUN) +p4 $(LB) +restart ckptAs )
	-rm -rf ckptA ckptB ckptAs

smptest: test

clean:
	rm -f *.decl.h *.def.h *.o ckpt_async charmrun
	rm -rf ckptA ckptB ckptAs
