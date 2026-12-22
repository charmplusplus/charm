-include ../../../common.mk
-include ../../../../include/conv-mach-opt.mak
CHARMC = ../../../../bin/charmc $(OPTS)

# Every run leaves the PEs' measured background out of the balancers'
# statistics (+LBNoBackground), so that a decision depends on the modelled
# loads only, not on how fast the machine ran the step. The -spin rows, which
# test what a balancer does with measured background, and the rows that give
# the flag themselves run as written.
nobg = $(if $(findstring -spin,$(1))$(findstring +LBNoBackground,$(1) $(TESTOPTS)),,+LBNoBackground)
lbsweep_testrun := $(firstword $(call run,))
run = $(lbsweep_testrun) $(PRETESTOPTS) $(1) $(call nobg,$(1)) $(TESTOPTS)

all: lbsweep

lbsweep: lbsweep.o
	$(CHARMC) -language charm++ -o $@ $< -module CommonLBs

lbsweep.decl.h lbsweep.def.h: lbsweep.ci
	$(CHARMC) $<

lbsweep.o: lbsweep.C lbsweep.decl.h
	$(CHARMC) -c $<

# One entry per balancer: <+balancer arguments>:<lbsweep options>, with commas
# for spaces. lbsweep.C describes the -expect classes and the tolerances.
LBS += GreedyLB:-expect,improve
LBS += GreedyRefineLB:-expect,improve,-maxmig,0.5
LBS += RefineLB:-expect,improve,-tol,1.5,-maxmig,0.5
LBS += RotateLB:-expect,rotate
LBS += DummyLB:-expect,dummy
LBS += RandCentLB:-expect,random
# DistributedLB's choices are random (gossip, receivers): -expect distlb checks
# what it guarantees whatever they are (lbsweep.C). On the ramp profile a PE
# that gives away more than it should is caught at step 0 (on the heavy one at
# step 1). With a target ratio of 4 the busiest PE (3 x avg at every step) is
# within it, and nothing may move.
LBS += DistributedLB:-expect,distlb
LBS += DistributedLB:-expect,distlb,-profile,ramp
LBS += DistributedLB,+DistLBTargetRatio,4:-expect,distlb
LBS += MetisLB:-expect,improve,-tol,1.5
LBS += RecBipartLB:-expect,improve,-tol,1.5
LBS += GreedyRefineCentralGPULB:-expect,improve
LBS += GreedyCentralLB:-expect,improve
LBS += GreedyRefineCentralLB:-expect,improve,-maxmig,0.5
LBS += TreeLB,+TreeLBFile,refineb.json:-expect,improve,-tol,1.5,-maxmig,0.5
LBS += TreeLB,+TreeLBFile,2level.json:-expect,improve,-tol,1.5
LBS += TreeLB,+TreeLBFile,3level.json:-expect,improve,-localfreq,2
LBS += TreeLB,+TreeLBFile,4level.json:-expect,improve
# The parameter search of the GPU greedy-refine balancer (concurrent mode).
LBS += GreedyRefineCentralGPULB,+LBGreedyRefineTolerance,0:-expect,improve
LBS += GreedyRefineCentralLB,+LBGreedyRefineTolerance,0:-expect,improve
# Load predictor of CentralLB: stores 2 steps, builds the model, then updates
# it. The strategy balances the predicted loads of the next step, so the load
# is uniform, where those equal the loads the check uses.
LBS += MetisLB,+LBPredictor,+LBPredictorDelay,2,+LBPredictorWindow,2:-expect,improve,-tol,1.5,-steps,5,-n,16,-nonmig,0,-profile,uniform
# Summary and debug printing of CentralLB and TreeLB.
LBS += GreedyRefineCentralGPULB,+LBPrintSummary,+LBDebug,2:-expect,improve
LBS += GreedyRefineCentralLB,+LBPrintSummary,+LBDebug,2:-expect,improve
LBS += GreedyLB,+LBPrintSummary,+LBDebug,2:-expect,improve
# Several +balancer options: one balancer per step, the last one kept, or in
# turn with +LBLoop.
LBS += GreedyLB,+balancer,RotateLB:-expect,improve/rotate
LBS += MetisLB,+balancer,DummyLB:-expect,improve/dummy,-tol,1.5
LBS += RotateLB,+balancer,DummyLB,+LBLoop:-expect,rotate/dummy/rotate
# Manual load balancing: TurnManualLBOn on every PE, CkStartLB from Main once
# every element has called AtSync.
LBS += GreedyLB:-expect,improve,-manual,1
LBS += MetisLB:-expect,improve,-tol,1.5,-manual,1
# MetisLB with every 16th element fixed, at a tolerance that sees one element
# over on a PE: METIS's partition alone is within its own tolerance there.
LBS += MetisLB:-expect,improve,-tol,1.02,-profile,uniform
LBS += MetisLB:-expect,improve,-tol,1.05,-profile,ramp
# MetisLB over two device groups on a build without GPUs (+LBTestDevices 2):
# level one, the refinement across groups, level two and its refinement, at
# the tolerances of the two lines above. The ramp line, under test below at a
# tolerance of 1.07, also fails unless the refinement across groups moved an
# object.
LBS += MetisLB,+LBTestDevices,2:-expect,improve,-tol,1.02,-profile,uniform
# MetisLB on a 16 x 16 torus of uniform loads measured 8% high on one PE in
# four, a different one each step (-noise): after step 0 the measured
# imbalance is noise, and a step may move a few elements to refine the
# current mapping but not half of them to a new partition. With two device
# groups one noisy PE leaves its group within the band, so the refinement
# within the group moves (-noisegroup below makes the group refinement move).
# Both fail when every step applies METIS's new partition. After step 0 a
# partition cannot win on balance against the refined mapping (within the
# floor of an even spread), and for its cut it needs 20% less cut plus 40% per
# half of the elements it moves beyond the refinement's, more than METIS's
# answers on these loads differ by. The third line has no messages between
# elements (-edges 0): both cuts are zero, and a partition that cuts no less
# is not applied for its cut.
LBS += MetisLB:-expect,improve,-tol,1.1,-profile,uniform,-noise,0.08,-n,256,-grid,16,-steps,4,-maxmig,0.05
LBS += MetisLB,+LBTestDevices,2:-expect,improve,-tol,1.1,-profile,uniform,-noise,0.08,-nonmig,0,-n,256,-grid,16,-steps,4,-maxmig,0.05
LBS += MetisLB:-expect,improve,-tol,1.1,-profile,uniform,-noise,0.08,-n,256,-steps,4,-maxmig,0.05,-edges,0
# The same torus with a block of elements tripled from step 2 on (-profile
# block): step 2 balances again, to within 1.1 of the bound, moving at most a
# tenth of the elements.
LBS += MetisLB:-expect,improve,-tol,1.1,-profile,block,-n,256,-grid,16,-steps,4,-maxmig,0.1
# A GPU build (BUILD_CUDA or BUILD_HIP, from conv-mach-opt.mak) ignores
# +LBTestDevices and groups the PEs by their real GPUs, so the next line and the
# groups and -leave lines under test below depend on the node: with several PEs
# per GPU an unavailable PE's elements are not yet spread (#4390), and with one
# visible GPU there is a single group. They run on builds without GPUs only.
GPU_BUILD := $(filter 1 ON,$(BUILD_CUDA) $(BUILD_HIP))
ifeq ($(GPU_BUILD),)
# MetisLB over two device groups whose measured loads are 12% high in turn
# (-noisegroup 2): the refinement across groups moves a few elements (7-11 of
# 256 per step, depending on the order the statistics arrive in; a new
# partition moves about half); it fails unless the refinement of the current
# mapping refines across groups. The cut rule is off (+LBMetisMinCutGain -1):
# on 4 PEs a few steps of refinement can raise the cut enough for the
# partition to be applied for its cut.
LBS += MetisLB,+LBTestDevices,2,+LBMetisMinCutGain,-1:-expect,improve,-tol,1.1,-profile,uniform,-noise,0.12,-noisegroup,2,-nonmig,0,-n,256,-grid,16,-steps,4,-maxmig,0.1
endif
# GPU builds only: -device 1 makes the loads device time (lbsweep.C), and the
# PEs that share a GPU form a group, so with one visible GPU there is one. The
# check holds the step, the largest group's device time or the busiest PE's
# host time, to the tolerance over its lower bound.
ifneq ($(GPU_BUILD),)
LBS += GreedyCentralLB:-expect,improve,-device,1
LBS += GreedyCentralLB:-expect,improve,-device,1,-hostshare,2
LBS += GreedyRefineCentralLB:-expect,improve,-maxmig,0.5,-device,1
LBS += GreedyRefineCentralLB,+LBGreedyRefineTolerance,0:-expect,improve,-device,1
# Host time twice device time: device time still binds, but a refinement that
# kept each object on its PE would leave PE 0's host time setting the step.
LBS += GreedyRefineCentralLB:-expect,improve,-maxmig,0.5,-device,1,-hostshare,2
LBS += GreedyRefineCentralLB,+LBGreedyRefineTolerance,0:-expect,improve,-device,1,-hostshare,2
# +LBEvacuateOnly where device time binds: at step 1 PE 1's elements go to the
# lightest group, each on its PE with the least host time, and the others stay.
LBS += GreedyRefineCentralLB,+LBEvacuateOnly:-expect,improve,-device,1,-leave,1,-nonmig,0,-evacuate,only,-profile,uniform
LBS += GreedyRefineCentralGPULB:-expect,improve,-device,1
endif
# The greedy CentralLB balancers balance host time here on every build, so
# their lines with a PE that leaves run on GPU builds too. A non-migratable
# element on that PE would abort them, hence -nonmig 0.
LBS += GreedyCentralLB:-expect,improve,-nonmig,0,-leave,1
LBS += GreedyRefineCentralLB:-expect,improve,-maxmig,0.5,-nonmig,0,-leave,1
# Two CentralLB balancers in turn (+LBLoop): the one that runs step 2 did not
# make the decision that evacuated PE 1 and must still keep its load off PE 1.
LBS += GreedyCentralLB,+balancer,GreedyRefineCentralLB,+LBLoop:-expect,improve,-steps,4,-nonmig,0,-leave,1
# +LBEvacuateOnly: at step 1 only PE 1's elements move, and PE 1 ends empty,
# both with one candidate and in the search, the search also with the decision
# on PE 1, the PE that leaves. On the ramp profile the same runs without
# +LBEvacuateOnly move other elements too. Step 2 starts with PE 1 empty and
# balances the other PEs again (-tol 1.15); the first line fails unless
# step 2 moves elements.
LBS += GreedyRefineCentralLB,+LBEvacuateOnly:-expect,improve/random/improve,-tol,1.15,-nonmig,0,-leave,1,-evacuate,only,-profile,ramp
LBS += GreedyRefineCentralLB,+LBEvacuateOnly,+LBGreedyRefineTolerance,0:-expect,improve/random/improve,-tol,1.15,-nonmig,0,-leave,1,-evacuate,only,-profile,ramp
LBS += GreedyRefineCentralLB,+LBEvacuateOnly,+LBGreedyRefineTolerance,0,+LBCentPE,1:-expect,improve/random/improve,-tol,1.15,-nonmig,0,-leave,1,-evacuate,only,-profile,ramp
# Placement of the evacuees: at step 0 the tolerance 4 keeps the packed layout
# (48 elements on PE 0, 16 on PE 1); at step 1 PE 1's 16 must go 8 each to PEs
# 2 and 3. This pins the unit weights of all-zero loads only: equal weights
# leave the objects in PE order, PE 0's first, so it does not test that the
# stayers are placed before the movers (the tail line below does).
LBS += GreedyRefineCentralLB,+LBEvacuateOnly,+LBGreedyRefineTolerance,4:-expect,random,-nonmig,0,-leave,1,-evacuate,only,-profile,zero
# The movers are heavier than the stayers (-profile tail), so this fails unless
# the staying objects are placed before the movers.
LBS += GreedyRefineCentralLB,+LBEvacuateOnly,+LBGreedyRefineTolerance,4:-expect,random,-nonmig,0,-leave,1,-evacuate,only,-profile,tail
# Every object load 0 (-profile zero): the greedy CentralLB balancers count
# each object as 1, and each non-migratable one as 1 of its PE's background,
# and spread the elements by count. PE 0 starts with 3 non-migratable elements
# and PE 1 with 1 (-nonmig 16): greedy reaches 16 elements on every PE, and
# greedy refinement 17 on PE 0 (its target is 1.1 x 16).
LBS += GreedyCentralLB:-expect,improve,-profile,zero,-tol,1.01
LBS += GreedyRefineCentralLB:-expect,improve,-maxmig,0.5,-profile,zero,-tol,1.07
# In unit-weight mode a PE's own busy time counts 0: a group entry method spins
# 1.2 s on PE 1 in step 0, before element 6 calls AtSync (-spin checks that it
# reached PE 1's background); counted, it would leave PE 1 one element and
# PE 0 three, instead of 2 on every PE.
LBS += GreedyCentralLB:-expect,improve,-profile,zero,-n,8,-nonmig,0,-steps,1,-spin,1.2,-tol,1.01
LBS += GreedyRefineCentralLB:-expect,improve,-profile,zero,-n,8,-nonmig,0,-steps,1,-spin,1.2,-tol,1.01
# PE backgrounds under 1 ms that differ: PE 0's non-migratable element reports
# 10 x 2^-16 s and +LBNoBackground drops the measured part. The PE heap of
# greedy refinement must still be ordered, or 2 elements stay on PE 0.
LBS += GreedyRefineCentralLB,+LBNoBackground:-expect,improve,-n,4,-nonmig,4,-profile,uniform,-scale,16,-tol,1.01
# +LBNoBackground leaves PE 1's measured background out, in TreeLB and in
# CentralLB: the Spinner group busy-waits 0.6 s on PE 1 (element 6's PE) in
# step 0, about two element loads at -scale 5, and PE 1 must still get 2 of the
# 8 elements; counted, it gets at most 1 and another PE 3.
LBS += GreedyLB,+LBNoBackground:-expect,improve,-profile,uniform,-n,8,-nonmig,0,-steps,1,-scale,5,-spin,0.6,-tol,1.01
LBS += GreedyCentralLB,+LBNoBackground:-expect,improve,-profile,uniform,-n,8,-nonmig,0,-steps,1,-scale,5,-spin,0.6,-tol,1.01
# SpECTRE's way of starting a step (-trigger 1, lbsweep.C): the elements do
# not call AtSync; after each step Main waits for quiescence and calls AtSync
# on a one-element, non-migratable array on PE 0, the job's only AtSync client.
# The step has to run on the PEs without a client (CkSyncBarrier::kick), move
# the elements that did not call AtSync and resume only that one element; Main
# then sends every element a message, which each answers. 4 steps, so that
# moved elements move again; RotateLB moves every migratable element at every
# step. +LBSyncResume: without it PE 0 resumes the trigger once its own
# arrivals are in, and Main's message can reach an element before its PE has
# moved it (in 2 processes, step 0 of RotateLB, 4 runs in 49). The 2-process
# runs are further down.
LBS += GreedyRefineLB,+LBSyncResume:-expect,improve,-trigger,1,-steps,4
LBS += RotateLB,+LBSyncResume:-expect,rotate,-trigger,1,-steps,4
# DiffusionLB, here and in 2 processes below, once PR #4566 has put it on recharm:
# LBS += DiffusionLB,+LBSyncResume:-expect,improve,-tol,1.5,-trigger,1,-steps,4

comma = ,
lbargs = $(subst $(comma), ,$(word $(1),$(subst :, ,$(2))))
define lbline
	$(call run, ./lbsweep +p4 $(call lbargs,2,$(1)) $(EXTRA) +balancer $(call lbargs,1,$(1)))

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

# lbsweep $(1) with +LBDebug 1, which prints the deciding PE of each step (in
# process order, so sorted by step); they must be $(2): +LBCentPE while it is available in the previous step's
# decision, else the lowest available PE. $(3) sets the process count.
define deciders
	$(3) $(call run, ./lbsweep +p4 +LBDebug 1 $(1)) > decider.out 2>&1 || { cat decider.out; exit 1; }
	cat decider.out
	test "$$(sed -n 's/.*PE \[\([0-9]*\)\] step \([0-9]*\) starting.*/\2 \1/p' decider.out | sort -n | cut -d' ' -f2 | tr '\n' ' ')" = "$(2) "
	rm -f decider.out
endef

# A PE that leaves after step 0 (-leave), evacuated by +LBEvacuateOnly: every
# step keeps the migratable load off it while it is unavailable.
EVAC = -steps 5 -expect improve/random/improve -tol 1.15 -nonmig 0 -evacuate only -profile ramp +LBEvacuateOnly +balancer GreedyRefineCentralLB
define decider
	$(call deciders,$(EVAC) $(1),$(2),$(3))
endef

# lbsweep $(1) in one process must abort with the message $(2). One process:
# an abort in one process of a multi-process job may leave the other running.
define aborts
	@TESTRUN_PROCS=1 $(call run, ./lbsweep +p4 $(1)) > evacuate.out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then \
	  cat evacuate.out; echo "lbsweep $(1): expected a nonzero exit"; exit 1; \
	elif ! grep -q "$(2)" evacuate.out; then \
	  cat evacuate.out; echo "lbsweep $(1): abort message missing"; exit 1; \
	else \
	  echo "lbsweep $(1) aborted as expected (exit $$rc)"; \
	fi
	rm -f evacuate.out
endef

# The LBDump run stops the program (CkExit) right after writing the step 1
# data, and the LBSim run stops after simulating that step, so those two runs
# check that the file was written and read rather than the placement.
#
# 2groups.json splits the processes into two process groups; the root passes
# load tokens between them. It needs two processes, so it is left out where
# RUN_PROCS is empty (the Windows job sets RUN_PROCS=).
ifeq ($(CMK_GDIR),reconverse)
RUN_PROCS = TESTRUN_PROCS=2
endif

test: lbsweep
	$(foreach e,$(LBS),$(call lbline,$(e)))
	# Batches decided off PE 0: on PE 1 (+LBCentPE 1), with and without
	# +LBAsync, and by the concurrent search of the GPU greedy-refine
	# balancer, where the PE with the best solution decides.
	$(call batched, ./lbsweep +p4 -expect improve +LBCentPE 1 +balancer GreedyRefineCentralGPULB)
	$(call batched, ./lbsweep +p4 -expect improve -tol 1.5 +LBCentPE 1 +LBAsync +balancer MetisLB)
	$(call batched, ./lbsweep +p4 -expect improve +LBGreedyRefineTolerance 0 +balancer GreedyRefineCentralGPULB)
	$(call batched, ./lbsweep +p4 -expect improve +LBGreedyRefineTolerance 0 +LBCentPE 1 +balancer GreedyRefineCentralLB)
	# The stay band of greedy refinement's parameter search scales with the
	# loads: every load x 2^-20 must give the same migrations in every
	# candidate of the search (+LBDebug 2 prints them, max_load cut off) and
	# the same step 0. The loads are distinct (-profile distinct): with equal
	# loads the sorted objects keep the order the statistics arrived in, which
	# changes from run to run and changes the candidates.
	$(call run, ./lbsweep +p4 -steps 1 -profile distinct -expect improve +LBNoBackground +LBGreedyRefineTolerance 0 +LBDebug 2 +balancer GreedyRefineCentralLB) > scale0.out 2>&1 || { cat scale0.out; exit 1; }
	$(call run, ./lbsweep +p4 -steps 1 -profile distinct -scale 20 -expect improve +LBNoBackground +LBGreedyRefineTolerance 0 +LBDebug 2 +balancer GreedyRefineCentralLB) > scale20.out 2>&1 || { cat scale20.out; exit 1; }
	grep -E '^(GreedyRefineCentralLB: candidate|lbsweep: step)' scale0.out | sed 's/, max_load .*//' > scale0.steps
	grep -E '^(GreedyRefineCentralLB: candidate|lbsweep: step)' scale20.out | sed 's/, max_load .*//' > scale20.steps
	cat scale0.steps scale20.steps
	grep -q '^GreedyRefineCentralLB: candidate' scale0.steps
	cmp scale0.steps scale20.steps
	rm -f scale0.out scale20.out scale0.steps scale20.steps
ifeq ($(GPU_BUILD),)
	# The ramp loads shift at every step. MetisLB keeps the current mapping
	# while refining it would save less than +LBMetisMinGain (3%) and refines
	# to within 3% of an even spread, so a step can end at 1.03 / 0.97 = 1.062
	# of the bound; in 2 processes the order the statistics arrive in decides
	# where a step starts.
	$(call run, ./lbsweep +p4 -expect improve -tol 1.07 -profile ramp +LBTestDevices 2 +balancer MetisLB +LBDebug 1) > groups.out 2>&1 || { cat groups.out; exit 1; }
	cat groups.out
	grep -q "moved between groups" groups.out
	rm -f groups.out
	# MetisLB with PE 1 no longer available from step 1 on (-leave 1), on a
	# balanced uniform load: its elements leave it and spread over the other
	# PEs. The moves off PE 1 alone scatter its arc of the ring, so by default
	# METIS's partition is applied for its cut; with the cut not counted
	# (+LBMetisMinCutGain -1) nothing else moves.
	$(call run, ./lbsweep +p4 -expect improve -tol 1.05 -profile uniform -nonmig 0 -leave 1 +balancer MetisLB +LBDebug 1) > evacmetis.out 2>&1 || { cat evacmetis.out; exit 1; }
	cat evacmetis.out
	grep -q "applied for its cut, past the moves off unavailable PEs" evacmetis.out
	$(call run, ./lbsweep +p4 -expect improve -tol 1.05 -maxmig 0.25 -profile uniform -nonmig 0 -leave 1 +balancer MetisLB +LBMetisMinCutGain -1 +LBDebug 1) > evacmetis.out 2>&1 || { cat evacmetis.out; exit 1; }
	cat evacmetis.out
	grep -q "below the floor, only the moves off unavailable PEs applied" evacmetis.out
	rm -f evacmetis.out
endif
	# The cut rule of MetisLB: after RandCentLB's random placement the
	# refinement balances in place, and METIS's partition is applied because it
	# cuts far less, not because its bound is lower.
	$(call run, ./lbsweep +p4 -expect random/improve -tol 1.1 -profile uniform -nonmig 0 -n 256 -grid 16 -steps 2 +balancer RandCentLB +balancer MetisLB +LBDebug 1) > cutrule.out 2>&1 || { cat cutrule.out; exit 1; }
	cat cutrule.out
	# [[:space:]]* before the end: on Windows the output's lines end in \r\n.
	grep -q "MetisLB decision.*; applied for its cut[[:space:]]*$$" cutrule.out
	# The fixed part of the cut rule: at +LBMetisMinCutGain 0.4 that partition
	# (about 80% less cut, about 0.7 of the objects moved beyond the
	# refinement's) needs 0.4 + 2 x 0.4 x 0.7 = 96% and is not applied for its
	# cut; without the fixed part it needed 56%.
	$(call run, ./lbsweep +p4 -expect random -profile uniform -nonmig 0 -n 256 -grid 16 -steps 2 +balancer RandCentLB +balancer MetisLB +LBMetisMinCutGain 0.4 +LBDebug 1) > cutrule.out 2>&1 || { cat cutrule.out; exit 1; }
	cat cutrule.out
	grep -q "MetisLB decision" cutrule.out
	! grep -q "applied for its cut" cutrule.out
	rm -f cutrule.out
	# MetisLB with a transfer-cost table (lbcost.cfg, every key): the decision
	# is priced.
	$(call run, ./lbsweep +p4 -expect improve -tol 1.5 +balancer MetisLB +LBCostConfig lbcost.cfg +LBDebug 1) > priced.out 2>&1 || { cat priced.out; exit 1; }
	cat priced.out
	grep -q "transfer-cost model loaded" priced.out
	grep -q "MetisLB priced" priced.out
	rm -f priced.out
	$(call run, ./lbsweep +p4 -profile ramp -nonmig 0 -expect improve +balancer GreedyLB)
	$(call run, ./lbsweep +p4 -profile uniform -nonmig 0 -expect improve -tol 1.5 +balancer RefineLB)
	$(call run, ./lbsweep +p4 -n 3 -nonmig 0 -expect improve +balancer GreedyLB)
	$(call run, ./lbsweep +p4 -n 3 -expect improve +balancer GreedyLB)
	$(call run, ./lbsweep +p1 -expect dummy +balancer GreedyLB)
	$(call run, ./lbsweep +p1 -expect dummy +balancer MetisLB)
	$(call run, ./lbsweep +p1 -expect dummy +balancer DistributedLB)
	$(call run, ./lbsweep +p1 -expect dummy +balancer GreedyCentralLB)
	$(call run, ./lbsweep +p1 -expect dummy +LBGreedyRefineTolerance 0 +balancer GreedyRefineCentralLB)
	$(call run, ./lbsweep +p4 -n 3 -expect improve +balancer GreedyCentralLB)
	$(call run, ./lbsweep +p4 -n 3 -nonmig 0 -expect improve +balancer GreedyRefineCentralLB)
	# +LBEvacuateOnly with a non-migratable element on PE 1 (element 48): the
	# migratable elements still leave PE 1, element 48 stays, and the balancer
	# warns in step 1, the step that evacuates, and not in step 2, with one
	# candidate and in the search.
	$(call run, ./lbsweep +p4 -expect improve/random -leave 1 -evacuate only +LBEvacuateOnly +balancer GreedyRefineCentralLB) > evacuate.out 2>&1 || { cat evacuate.out; exit 1; }
	cat evacuate.out
	grep -qE "1 non-migratable object\(s\) stay on unavailable PE\(s\) 1([^0-9]|$$)" evacuate.out
	test "$$(grep -c 'stay on unavailable PE' evacuate.out)" -eq 1
	$(call run, ./lbsweep +p4 -expect improve/random -leave 1 -evacuate only +LBEvacuateOnly +LBGreedyRefineTolerance 0 +balancer GreedyRefineCentralLB) > evacuate.out 2>&1 || { cat evacuate.out; exit 1; }
	cat evacuate.out
	grep -qE "1 non-migratable object\(s\) stay on unavailable PE\(s\) 1([^0-9]|$$)" evacuate.out
	test "$$(grep -c 'stay on unavailable PE' evacuate.out)" -eq 1
	# Another balancer ignores +LBEvacuateOnly and says so.
	$(call run, ./lbsweep +p4 -steps 1 -expect improve +LBEvacuateOnly +balancer GreedyRefineLB) > evacuate.out 2>&1 || { cat evacuate.out; exit 1; }
	cat evacuate.out
	grep -q "+LBEvacuateOnly has no effect on TreeLB (GreedyRefine)" evacuate.out
	# set_avail_vector aborts for a vector shorter than the PE count (-availlen
	# 3 on 4 PEs), for a vector with no available PE and for a call on a PE
	# other than 0.
	$(call aborts,-expect improve -nonmig 0 -leave 1 -availlen 3 +balancer GreedyRefineCentralLB,set_avail_vector: the vector has 3 entries$(comma) fewer than the 4 PEs)
	$(call aborts,-expect improve -nonmig 0 -leave 1 -availnone 1 +balancer GreedyRefineCentralLB,set_avail_vector: at least one PE must be available)
	$(call aborts,-expect improve -nonmig 0 -leave 1 -availpe 1 +balancer GreedyRefineCentralLB,set_avail_vector must be called on PE 0)
	# The decision on a PE that leaves or stays; broadcast, scattered (threshold
	# 2 reaches the copy loop of ScatterMigrationResults), in the search; and
	# the vector changed twice (-return 3).
	$(call decider,-leave 3 +LBCentPE 2,2 2 2 2 2)
	$(call decider,-leave 1 +LBCentPE 1,1 1 0 0 0)
	$(call decider,-leave 1 +LBCentPE 1 +LBPeerDecision +LBScatterThreshold 1,1 1 0 0 0)
	$(call decider,-leave 1 +LBCentPE 1 +LBPeerDecision +LBScatterThreshold 2,1 1 0 0 0)
	$(call decider,-leave 1 +LBCentPE 1 +LBForceBatches 3 +LBPeerDecision +LBScatterThreshold 1,1 1 0 0 0)
	$(call decider,-leave 3 +LBCentPE 2 +LBGreedyRefineTolerance 0,2 2 2 2 2)
	$(call decider,-leave 1 +LBCentPE 1 +LBGreedyRefineTolerance 0,1 1 0 0 0)
	$(call decider,-leave 1 -return 3 +LBCentPE 1,1 1 0 0 1)
	$(call decider,-leave 1 -return 3 +LBCentPE 1 +LBPeerDecision +LBScatterThreshold 2,1 1 0 0 1)
	# Two balancers in turn: the deciding PE follows the vector across them.
	$(call deciders,-expect improve -steps 4 -nonmig 0 -leave 1 +LBCentPE 1 +balancer GreedyCentralLB +balancer GreedyRefineCentralLB +LBLoop,1 1 0 0)
	rm -f lbdump.* lbsim.out
	$(call run, ./lbsweep +p4 -expect improve -tol 1.5 +balancer MetisLB +LBDump 1 +LBDumpSteps 1 +LBDumpFile lbdump)
	test -s lbdump.1
	$(call run, ./lbsweep +p4 -expect improve -tol 1.5 +balancer MetisLB +LBSim 1 +LBSimSteps 1 +LBDumpFile lbdump) > lbsim.out 2>&1 || { cat lbsim.out; exit 1; }
	cat lbsim.out
	grep -q "LBSim: Simulation of load balancing step 1 done" lbsim.out
	rm -f lbdump.* lbsim.out
ifneq ($(RUN_PROCS),)
	$(RUN_PROCS) $(call run, ./lbsweep +p4 -expect improve -tol 1.5 -localfreq 2 +balancer TreeLB +TreeLBFile 2groups.json +LBDebug 1)
	# The vector set on PE 0, in the other process than the deciding PE 2 or 3;
	# PE 3 leaves and returns; broadcast and scattered; in the search, with the
	# deciding PE moving within a process and across processes; two balancers
	# in turn.
	$(call decider,-leave 1 +LBCentPE 2,2 2 2 2 2,$(RUN_PROCS))
	$(call decider,-leave 3 +LBCentPE 3,3 3 0 0 0,$(RUN_PROCS))
	$(call decider,-leave 3 -return 3 +LBCentPE 3,3 3 0 0 3,$(RUN_PROCS))
	$(call decider,-leave 1 +LBCentPE 2 +LBPeerDecision +LBScatterThreshold 1,2 2 2 2 2,$(RUN_PROCS))
	$(call decider,-leave 3 +LBCentPE 3 +LBForceBatches 3 +LBPeerDecision +LBScatterThreshold 1,3 3 0 0 0,$(RUN_PROCS))
	$(call decider,-leave 3 -return 3 +LBCentPE 3 +LBPeerDecision +LBScatterThreshold 2,3 3 0 0 3,$(RUN_PROCS))
	$(call decider,-leave 1 +LBCentPE 1 +LBGreedyRefineTolerance 0,1 1 0 0 0,$(RUN_PROCS))
	$(call decider,-leave 3 +LBCentPE 3 +LBGreedyRefineTolerance 0,3 3 0 0 0,$(RUN_PROCS))
	$(call deciders,-expect improve -steps 4 -nonmig 0 -leave 3 +LBCentPE 3 +balancer GreedyCentralLB +balancer GreedyRefineCentralLB +LBLoop,3 3 0 0,$(RUN_PROCS))
	# -trigger 1 (SpECTRE's way of starting a step): the second process has
	# no AtSync client at all.
	$(RUN_PROCS) $(call run, ./lbsweep +p4 -expect improve -trigger 1 -steps 4 +balancer GreedyRefineLB +LBSyncResume)
	$(RUN_PROCS) $(call run, ./lbsweep +p4 -expect rotate -trigger 1 -steps 4 +balancer RotateLB +LBSyncResume)
# DiffusionLB, once PR #4566 has put it on recharm (see LBS above):
#	$(RUN_PROCS) $(call run, ./lbsweep +p4 -expect improve -tol 1.5 -trigger 1 -steps 4 +balancer DiffusionLB +LBSyncResume)
endif

smptest: all

clean:
	rm -f *.decl.h *.def.h *.o lbsweep charmrun lbdump.* lbsim.out batched.out groups.out \
	  evacuate.out decider.out scale0.* scale20.* evacmetis.out cutrule.out priced.out
