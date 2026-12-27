-include ../../../common.mk
-include ../../../../include/conv-mach-opt.mak
CHARMC = ../../../../bin/charmc $(OPTS)

all: async_arrival

async_arrival: async_arrival.o
	$(CHARMC) -language charm++ -o $@ $< -module CommonLBs

async_arrival.decl.h async_arrival.def.h: async_arrival.ci
	$(CHARMC) $<

async_arrival.o: async_arrival.C async_arrival.decl.h
	$(CHARMC) -c $<

# Arguments: steps, split (0: AtSync, 1: AtSyncStart/AtSyncWait), wait (the
# AtSync argument; 0 is an asynchronous arrival), then optionally sample,
# measure and shuffle (see async_arrival.C). Every run with a balancer must
# migrate elements: half of them are hot and the hot half rotates every step.
# The wait=0 runs without +LBAsync may land elements after their destination
# has resumed the step; under synchronized resume (the default) the resume
# follows a global reduction and this is rare, so the rows with
# +LBNoSyncResume are the ones that reach it. The +LBAsync runs with wait=0
# have moves posted to the source's queue that the step's resume must not
# overtake. The shuffle runs
# move elements onto an empty PE under the GPU trigger's sample stream for
# more samples than its ring has slots, and empty a PE for good, which PE 0's
# stream must carry on without. GreedyRefineCentralGPULB is a
# CentralLB, which counts asynchronous arrivals (TreeLB refuses them), and moves
# objects without a GPU; so are GreedyCentralLB and GreedyRefineCentralLB. +LBScatterThreshold 1 makes +LBPeerDecision (which
# +LBAsync forces) scatter the decision down a tree even at 4 PEs, instead of
# broadcasting it. DistributedLB ends its steps on the move ledger by default
# (and under +LBAsync) and on arrival counts under +LBNoSyncResume; its
# gossip ends by quiescence, so under +LBAsync it runs with AtSync, where the
# elements stop in AtSyncWait and the application goes quiet (an element that
# keeps polling, as split=1 does here, would hold the step open). The
# runs without +balancer have no balancer at all, so a step finishes inside the
# AtSyncStart call that completes a PE's barrier. The runs whose failures
# depend on message order (an arrival racing its destination's resume, a
# posted move racing the source's) use +randomized_msgq. The sample = 2 run has
# an element join its PE's sample stream late, and runs past the 50-slot ring;
# the kill runs destroy elements with a move ordered for them still to be made,
# or (kill < 0) move them elsewhere first; the DistributedLB kill runs do so
# after the source PE has resumed, so the destination stops waiting only
# through BaseLB::MoveDropped. The GreedyLB and RotateLB kill runs do so
# under TreeLB, whose destination counts the dropped move through the same
# BaseLB::MoveDropped.
# The +LBForceBatches runs make each decision in three batches, decided on PE 1
# (+LBCentPE), which holds the batches: held arrivals spread over the batches,
# and asynchronous ones made in the last; with wait = 2 one step has both, and
# those runs fail unless one step shows barrier arrivals in its first two
# batches and asynchronous ones. Each fails unless +LBDebug 1 reports a
# batched step.
# DiffusionLB, also a DistBaseLB balancer, runs the same rows as DistributedLB
# and more: it has no gossip and no quiescence, so under +LBAsync it also runs
# with the elements polling (split = 1) and with asynchronous arrivals
# (wait = 0); its kill runs include one under +LBAsync where the element moves
# itself elsewhere (kill = -2); and +MetaLB picks its steps. Three of them run
# again in three processes of two PEs, in the 2-process run (TESTRUN_PROCS=2)
# where RUN_PROCS is set (not on Windows, whose job sets RUN_PROCS=).
# The +MetaLB runs without the GPU trigger take MetaBalancer's wall-time path,
# which predicts the balancing period from the measured loads; the shuffle = 3
# run has an element leave its PE after a step, before its second sample
# there, and keep its sample count on its new PE. The +MetaLB run with a
# balancer and wait = 0 has elements arrive on PEs that have resumed the step
# that moved them, where they must start the new epoch's count. Under the
# default such an arrival is rare and the run stops at its 60 steps; its
# +LBNoSyncResume companion runs past them until one has happened, and fails
# if none happens (arrival_checked).
# The measure = 0 runs under +LBAsync check the set loads exactly at each join.
# SFCLB runs the same rows as DiffusionLB, in one process and in three; the
# elements' array index is their place on the curve.
# A +MetaLB run with wait = 0 that fails unless an element arrived on a PE
# that had resumed a later step.
define arrival_checked
	$(call run, $(1)) > arrival.out 2>&1 || { cat arrival.out; exit 1; }
	cat arrival.out
	! grep -q "the arrival check did not run" arrival.out
	rm -f arrival.out
endef

# A run whose decisions are executed in 3 batches (+LBForceBatches 3): with
# +LBDebug 1 CentralLB prints each batched step, and the run fails unless one
# was.
define batched
	$(call run, $(1) +LBForceBatches 3 +LBDebug 1) > batched.out 2>&1 || { cat batched.out; exit 1; }
	cat batched.out
	grep -q "in 3 batches" batched.out
	! grep -qE "and [1-9][0-9]* in earlier ones" batched.out
	rm -f batched.out
endef

# The same for a run with both kinds of arrival (wait = 2): it fails unless one
# step put barrier arrivals in its first two batches and made asynchronous
# arrivals, which go only in the last.
define batched_mixed
	$(call run, $(1) +LBForceBatches 3 +LBDebug 1) > batched.out 2>&1 || { cat batched.out; exit 1; }
	cat batched.out
	grep -qE "in 3 batches \([1-9][0-9]*/[1-9][0-9]*/[0-9]+\), [1-9][0-9]* asynchronous arrival\(s\) in the last and 0 in earlier ones" batched.out
	! grep -qE "and [1-9][0-9]* in earlier ones" batched.out
	rm -f batched.out
endef

ifeq ($(CMK_GDIR),reconverse)
RUN_PROCS = TESTRUN_PROCS=3
endif

test: async_arrival
	$(call run, ./async_arrival 4 0 0 +p2 +balancer GreedyRefineCentralGPULB +randomized_msgq)
	$(call run, ./async_arrival 4 0 0 +p4 +balancer GreedyRefineCentralGPULB +randomized_msgq)
	$(call run, ./async_arrival 4 0 0 +p4 +LBNoSyncResume +balancer GreedyRefineCentralGPULB +randomized_msgq)
	$(call run, ./async_arrival 4 1 1 +p4 +balancer GreedyRefineCentralGPULB)
	$(call run, ./async_arrival 4 1 1 +p4 +LBAsync +balancer GreedyRefineCentralGPULB)
	$(call run, ./async_arrival 4 1 0 +p4 +LBAsync +balancer GreedyRefineCentralGPULB)
	$(call run, ./async_arrival 4 0 1 +p4 +LBAsync +balancer GreedyRefineCentralGPULB)
	$(call run, ./async_arrival 4 0 0 +p4 +LBPeerDecision +LBScatterThreshold 1 +balancer GreedyRefineCentralGPULB +randomized_msgq)
	$(call run, ./async_arrival 4 1 1 +p4 +LBAsync +LBScatterThreshold 1 +balancer GreedyRefineCentralGPULB)
	$(call run, ./async_arrival 4 1 1 +p4 +LBAsync +LBScatterThreshold 1 +LBCentPE 1 +balancer GreedyRefineCentralGPULB)
	$(call run, ./async_arrival 6 0 0 +p4 +LBAsync +balancer GreedyRefineCentralGPULB +randomized_msgq)
	$(call run, ./async_arrival 6 0 0 +p8 +LBAsync +LBScatterThreshold 1 +balancer GreedyRefineCentralGPULB +randomized_msgq)
	$(call run, ./async_arrival 6 1 0 +p4 +LBAsync +balancer GreedyRefineCentralGPULB)
	$(call run, ./async_arrival 4 1 1 0 1 +p4 +LBAsync +balancer GreedyRefineCentralGPULB)
	$(call run, ./async_arrival 4 1 1 0 0 0 2 +p4 +balancer GreedyRefineCentralGPULB +randomized_msgq)
	$(call run, ./async_arrival 4 1 1 0 0 0 2 +p4 +LBAsync +balancer GreedyRefineCentralGPULB +randomized_msgq)
	$(call batched, ./async_arrival 4 1 1 +p4 +LBAsync +LBCentPE 1 +balancer GreedyRefineCentralGPULB +randomized_msgq)
	$(call batched, ./async_arrival 4 0 0 +p4 +LBAsync +LBCentPE 1 +balancer GreedyRefineCentralGPULB +randomized_msgq)
	$(call batched, ./async_arrival 4 0 1 +p4 +LBCentPE 1 +balancer MetisLB)
	$(call run, ./async_arrival 4 0 1 +p4 +LBTestDevices 2 +balancer MetisLB +randomized_msgq)
	$(call batched_mixed, ./async_arrival 4 0 2 +p4 +LBCentPE 1 +balancer GreedyRefineCentralGPULB +randomized_msgq)
	$(call batched_mixed, ./async_arrival 4 1 2 +p4 +LBAsync +LBCentPE 1 +balancer GreedyRefineCentralGPULB +randomized_msgq)
	$(call run, ./async_arrival 4 0 0 +p4 +balancer GreedyCentralLB +randomized_msgq)
	$(call run, ./async_arrival 4 1 1 +p4 +LBAsync +balancer GreedyCentralLB)
	$(call run, ./async_arrival 4 0 0 +p4 +balancer GreedyRefineCentralLB +randomized_msgq)
	$(call run, ./async_arrival 4 1 1 +p4 +LBAsync +balancer GreedyRefineCentralLB)
	$(call run, ./async_arrival 4 1 1 +p4 +LBAsync +LBScatterThreshold 1 +LBCentPE 1 +LBGreedyRefineTolerance 0 +balancer GreedyRefineCentralLB)
	$(call batched_mixed, ./async_arrival 4 1 2 +p4 +LBAsync +LBCentPE 1 +LBGreedyRefineTolerance 0 +balancer GreedyRefineCentralLB +randomized_msgq)
	$(call run, ./async_arrival 4 1 1 0 0 0 -2 +p4 +balancer GreedyRefineCentralGPULB +randomized_msgq)
	$(call run, ./async_arrival 4 1 1 0 0 0 -2 +p4 +LBAsync +balancer GreedyRefineCentralGPULB +randomized_msgq)
	$(call run, ./async_arrival 4 1 1 0 0 0 -2 +p4 +LBNoSyncResume +balancer GreedyRefineCentralGPULB +randomized_msgq)
	$(call run, ./async_arrival 4 1 1 0 0 0 2 +p4 +balancer GreedyLB)
	$(call run, ./async_arrival 4 1 1 0 0 0 -2 +p4 +balancer GreedyLB)
	$(call run, ./async_arrival 4 1 1 0 0 0 2 +p4 +LBAsync +balancer RotateLB)
	$(call run, ./async_arrival 4 1 1 0 0 0 -2 +p4 +balancer RotateLB)
	$(call run, ./async_arrival 4 1 1 0 0 0 -2 +p4 +LBNoSyncResume +balancer RotateLB)
	$(call run, ./async_arrival 4 0 1 +p4 +balancer DistributedLB)
	$(call run, ./async_arrival 4 0 1 +p4 +LBNoSyncResume +balancer DistributedLB)
	$(call run, ./async_arrival 4 0 1 +p4 +LBAsync +balancer DistributedLB)
	$(call run, ./async_arrival 4 0 1 0 0 0 1 +p4 +LBNoSyncResume +balancer DistributedLB)
	$(call run, ./async_arrival 4 0 1 0 0 0 -1 +p4 +LBNoSyncResume +balancer DistributedLB)
	$(call run, ./async_arrival 4 0 1 +p4 +balancer DiffusionLB)
	$(call run, ./async_arrival 4 0 1 +p4 +LBNoSyncResume +balancer DiffusionLB)
	$(call run, ./async_arrival 4 0 1 +p4 +LBAsync +balancer DiffusionLB)
	$(call run, ./async_arrival 4 1 1 +p4 +LBAsync +balancer DiffusionLB)
	$(call run, ./async_arrival 4 0 0 +p4 +balancer DiffusionLB +randomized_msgq)
	$(call run, ./async_arrival 6 0 0 +p4 +LBAsync +balancer DiffusionLB +randomized_msgq)
	$(call run, ./async_arrival 4 0 1 0 0 0 1 +p4 +LBNoSyncResume +balancer DiffusionLB)
	$(call run, ./async_arrival 4 0 1 0 0 0 -1 +p4 +LBNoSyncResume +balancer DiffusionLB)
	$(call run, ./async_arrival 4 1 1 0 0 0 -2 +p4 +LBAsync +balancer DiffusionLB +randomized_msgq)
	$(call run, ./async_arrival 60 0 1 0 1 +p4 +MetaLB +balancer DiffusionLB)
	$(call run, ./async_arrival 4 0 1 +p4 +balancer SFCLB)
	$(call run, ./async_arrival 4 0 1 +p4 +LBNoSyncResume +balancer SFCLB)
	$(call run, ./async_arrival 4 0 1 +p4 +LBAsync +balancer SFCLB)
	$(call run, ./async_arrival 4 1 1 +p4 +LBAsync +balancer SFCLB)
	$(call run, ./async_arrival 4 0 0 +p4 +balancer SFCLB +randomized_msgq)
	$(call run, ./async_arrival 6 0 0 +p4 +LBAsync +balancer SFCLB +randomized_msgq)
	$(call run, ./async_arrival 4 0 1 0 0 0 1 +p4 +LBNoSyncResume +balancer SFCLB)
	$(call run, ./async_arrival 4 0 1 0 0 0 -1 +p4 +LBNoSyncResume +balancer SFCLB)
	$(call run, ./async_arrival 4 1 1 0 0 0 -2 +p4 +LBAsync +balancer SFCLB +randomized_msgq)
	$(call run, ./async_arrival 60 0 1 0 1 +p4 +MetaLB +balancer SFCLB)
ifneq ($(RUN_PROCS),)
ifneq ($(filter 2,$(TESTRUN_PROCS)),)
	$(RUN_PROCS) $(call run, ./async_arrival 4 1 1 +p6 +LBAsync +balancer DiffusionLB)
	$(RUN_PROCS) $(call run, ./async_arrival 4 0 1 0 0 0 1 +p6 +LBNoSyncResume +balancer DiffusionLB)
	$(RUN_PROCS) $(call run, ./async_arrival 60 0 1 0 1 +p6 +MetaLB +balancer DiffusionLB)
	$(RUN_PROCS) $(call run, ./async_arrival 4 1 1 +p6 +LBAsync +balancer SFCLB)
	$(RUN_PROCS) $(call run, ./async_arrival 4 0 1 0 0 0 1 +p6 +LBNoSyncResume +balancer SFCLB)
	$(RUN_PROCS) $(call run, ./async_arrival 60 0 1 0 1 +p6 +MetaLB +balancer SFCLB)
endif
endif
	$(call run, ./async_arrival 4 1 1 1 +p4 +LBAsync +MetaLB +MetaLBGpuTrigger +balancer GreedyRefineCentralGPULB)
	$(call run, ./async_arrival 70 1 1 1 0 1 +p2 +LBAsync +MetaLB +MetaLBGpuTrigger +balancer GreedyRefineCentralGPULB)
	$(call run, ./async_arrival 40 1 1 1 0 2 +p2 +LBAsync +MetaLB +MetaLBGpuTrigger +balancer GreedyRefineCentralGPULB)
	$(call run, ./async_arrival 70 1 1 2 +p2 +LBAsync +MetaLB +MetaLBGpuTrigger +balancer GreedyRefineCentralGPULB)
	$(call run, ./async_arrival 60 0 0 0 1 +p4 +MetaLB)
	$(call run, ./async_arrival 60 0 1 0 1 +p4 +MetaLB)
	$(call run, ./async_arrival 60 0 1 0 1 3 +p4 +MetaLB +balancer GreedyRefineCentralGPULB)
	$(call run, ./async_arrival 60 0 0 0 1 +p4 +MetaLB +balancer GreedyRefineCentralGPULB +randomized_msgq)
	$(call arrival_checked, ./async_arrival 60 0 0 0 1 +p4 +MetaLB +LBNoSyncResume +balancer GreedyRefineCentralGPULB +randomized_msgq)
	$(call run, ./async_arrival 3 0 1 +p2)
	$(call run, ./async_arrival 3 1 1 +p2)
	$(call run, ./async_arrival 3 1 1 +p2 +LBAsync)

smptest: test

clean:
	rm -f *.decl.h *.def.h *.o async_arrival charmrun batched.out arrival.out
