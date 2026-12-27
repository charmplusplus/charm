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

all: lbsweep sync_resume_check

lbsweep: lbsweep.o
	$(CHARMC) -language charm++ -o $@ $< -module CommonLBs

lbsweep.decl.h lbsweep.def.h: lbsweep.ci
	$(CHARMC) $<

lbsweep.o: lbsweep.C lbsweep.decl.h
	$(CHARMC) -c $<

sync_resume_check: sync_resume_check.o
	$(CHARMC) -language charm++ -o $@ $< -module CommonLBs

sync_resume_check.decl.h sync_resume_check.def.h: sync_resume_check.ci
	$(CHARMC) $<

sync_resume_check.o: sync_resume_check.C sync_resume_check.decl.h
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
# A chain that starts with a DistBaseLB balancer: DistributedLB hands over
# once its step's arrivals have landed (on the move ledger by default, and on
# arrival counts with +LBNoSyncResume), to a TreeLB balancer (which aborts on an
# arrival it did not order) or to a CentralLB one; with +LBLoop it comes back
# (the loopback line under test).
LBS += DistributedLB,+balancer,RotateLB:-expect,distlb/rotate
LBS += DistributedLB,+balancer,RotateLB,+LBNoSyncResume:-expect,distlb/rotate
LBS += DistributedLB,+balancer,GreedyRefineCentralLB:-expect,distlb/improve,-tol,2.0
# Manual load balancing: TurnManualLBOn on every PE, CkStartLB from Main once
# every element has called AtSync; for the distributed balancers, which start
# the step only on the PE that calls it, on every PE (-manual 2).
LBS += GreedyLB:-expect,improve,-manual,1
LBS += MetisLB:-expect,improve,-tol,1.5,-manual,1
LBS += DistributedLB:-expect,distlb,-manual,2
LBS += DiffusionLB:-expect,improve,-tol,1.5,-manual,2
LBS += SFCLB:-expect,sfc,-tol,1.3,-manual,2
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
# DiffusionLB: in one process it places the objects on the PEs of the process
# only; in two (CI's lcrun step) it also diffuses load between the processes.
# The rows: the default (move ledger); +LBDebug 2; arrival counts
# (+LBNoSyncResume); momentum
# and the per-step cap; no communication at all (-ghosts 0), where every
# object that leaves is a piece of its own, and objects that talk in pairs
# only (-ghosts 2), where every pair is a piece; a cost table whose moves pay for
# themselves; one whose migration costs more than any element carries, and
# one in which only communication between processes costs (costcomm.cfg), so
# that no element changes process (-inprocess 1); processes already even
# against each other with every element on the first PE of its process
# (-map process), where only moves inside a process may be made, the first
# step must make them and the later ones none (-maxmig 0), and must spread them
# evenly (-tol 1.01: 16 per PE, under the within-process tolerance, default
# 0.03); processes even against each other and the PEs of each process uneven
# by 8% (-map spread -skew 2: 27 and 23 elements on the first two PEs of each
# process, 25 on average), which the default within-process tolerance evens in
# the first step and +LBDiffusionWithinTolerance 0.10 leaves alone; MetisLB for
# step 0, DiffusionLB after it; and chains that start with DiffusionLB (with
# +LBLoop in the loopback line under test).
LBS += DiffusionLB:-expect,improve,-tol,1.5
LBS += DiffusionLB,+LBDebug,2:-expect,improve,-tol,1.5
LBS += DiffusionLB,+LBNoSyncResume:-expect,improve,-tol,1.5
LBS += DiffusionLB,+LBDiffusionBeta,1.5,+LBDiffusionMaxMoveFrac,0.5:-expect,improve,-tol,1.5
LBS += DiffusionLB:-expect,improve,-tol,1.5,-ghosts,0
LBS += DiffusionLB:-expect,improve,-tol,1.5,-ghosts,2
LBS += DiffusionLB,+LBCostConfig,costs.cfg:-expect,improve,-tol,1.5
LBS += DiffusionLB,+LBCostConfig,costly.cfg:-expect,random,-inprocess,1
LBS += DiffusionLB,+LBCostConfig,costcomm.cfg:-expect,random,-inprocess,1
LBS += DiffusionLB:-expect,improve,-tol,1.01,-maxmig,0,-map,process,-inprocess,1,-profile,uniform,-nonmig,0
LBS += DiffusionLB:-expect,improve,-tol,1.01,-maxmig,0,-n,100,-map,spread,-skew,2,-inprocess,1,-profile,uniform,-nonmig,0
LBS += DiffusionLB,+LBDiffusionWithinTolerance,0.10:-expect,dummy,-n,100,-map,spread,-skew,2,-inprocess,1,-profile,uniform,-nonmig,0
LBS += MetisLB,+balancer,DiffusionLB:-expect,improve,-tol,1.5
LBS += DiffusionLB,+balancer,RotateLB:-expect,improve/rotate,-tol,1.5
LBS += DiffusionLB,+balancer,GreedyRefineCentralLB:-expect,improve/improve,-tol,1.5
LBS += DiffusionLB,+balancer,RotateLB,+LBNoSyncResume:-expect,improve/rotate,-tol,1.5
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
# The step runs on the PEs without a client (CkSyncBarrier::kick), moves the
# elements that did not call AtSync, resumes every PE together by default, and
# resumes only that one element; Main then sends every element a message, which
# each answers. The multi-process runs are further down.
LBS += GreedyRefineLB:-expect,improve,-trigger,1,-steps,4
LBS += RotateLB:-expect,rotate,-trigger,1,-steps,4
LBS += DiffusionLB:-expect,improve,-tol,1.5,-trigger,1,-steps,4

# SFCLB (doc/internals/sfc-lb.md). -expect sfc checks the balance against the
# lower bound, that each PE's and each process's migratable elements form one
# range of the curve, and that a step on unchanged loads (uniform, zero, tail)
# moves nothing. The place on the curve is the array index (1-D); with -cells
# 4x4x4 each element gives a 3-D position through lbPosition, and with
# -sfckey 1 a key of its own through lbSfcKey, two elements per key (the
# position and key slots SFCLB claims). -trigger 1 as above. -n 24 leaves 6
# elements per PE, where one element is a large part of a PE's load.
# Non-migratable load counts within a process but not between processes,
# which the check's process-share bound allows for. The -map process
# -inprocess 1 row pins the relabel between processes: the keys of -sfckey 1
# run against the index, so chunk c of the curve holds the objects of process
# C-1-c, and without the relabel every object would change process (in 2
# processes; in one process the row only balances). The +LBNoSyncResume row
# ends its steps on arrival counts, the others on the move ledger. The rows in
# 2, 3 and 4 processes are further down.
LBS += SFCLB:-expect,sfc,-tol,1.3
LBS += SFCLB:-expect,sfc,-tol,1.05,-profile,uniform,-steps,4
LBS += SFCLB:-expect,sfc,-tol,1.3,-trigger,1,-steps,4
LBS += SFCLB:-expect,sfc,-tol,1.7,-n,24
LBS += SFCLB:-expect,sfc,-tol,1.1,-nonmig,0,-leave,1,-profile,tail,-steps,4
LBS += SFCLB:-expect,sfc,-tol,1.3,-profile,zero
LBS += SFCLB,+LBNoSyncResume:-expect,sfc,-tol,1.3
LBS += SFCLB:-expect,sfc,-tol,1.3,-cells,4x4x4
LBS += SFCLB:-expect,sfc,-tol,1.05,-cells,4x4x4,-profile,uniform,-steps,4
LBS += SFCLB:-expect,sfc,-tol,1.3,-sfckey,1
LBS += SFCLB,+balancer,DistributedLB:-expect,sfc/distlb,-tol,1.3
LBS += SFCLB,+balancer,GreedyRefineCentralLB:-expect,sfc/improve,-tol,1.3
LBS += SFCLB:-expect,sfc,-tol,1.05,-sfckey,1,-map,process,-profile,uniform,-nonmig,0,-inprocess,1,-steps,2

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

# lbsweep $(1) with +LBDebug 1 and +LBLoop: the DistBaseLB balancer $(2), first
# in the list, must start steps 0 and 2 ("[$(2)] Load balancing step N
# starting"), so the chain came back to it.
define loopback
	$(call run, ./lbsweep +p4 +LBDebug 1 $(1)) > loop.out 2>&1 || { cat loop.out; exit 1; }
	cat loop.out
	grep -q "^\[$(2)\] Load balancing step 0 starting" loop.out
	grep -q "^\[$(2)\] Load balancing step 2 starting" loop.out
	rm -f loop.out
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

# The same for sync_resume_check.
define src_aborts
	@TESTRUN_PROCS=1 $(call run, ./sync_resume_check +p4 $(1)) > srcabort.out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then \
	  cat srcabort.out; echo "sync_resume_check $(1): expected a nonzero exit"; exit 1; \
	elif ! grep -q "$(2)" srcabort.out; then \
	  cat srcabort.out; echo "sync_resume_check $(1): abort message missing"; exit 1; \
	else \
	  echo "sync_resume_check $(1) aborted as expected (exit $$rc)"; \
	fi
	rm -f srcabort.out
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
RUN_PROCS3 = TESTRUN_PROCS=3
RUN_PROCS4 = TESTRUN_PROCS=4
RUN_PROCS6 = TESTRUN_PROCS=6
RUN_PROCS8 = TESTRUN_PROCS=8
endif

test: lbsweep sync_resume_check
	$(foreach e,$(LBS),$(call lbline,$(e)))
	# Deterministic check of LBManager::syncResumeSteps() across element modes
	# (0=atsync, 1=pinned, 2=aux, 3=bound, 4=trigger, 5=trigpin, 6=toggle, 7=manual).
	# Under the default every mode resumes every step together; under +LBNoSyncResume
	# every all-AtSync/pinned/bound/manual mode resumes 0 steps together. Each run
	# also counts the moves that started and landed: in one process a resume of
	# a synchronized step with a move in transit fails, and a run that moved
	# nothing fails (except mode 5 and -needmove 0, DistributedLB). -setasync 1
	# calls CkLBSetAsync(true), which aborts under +LBNoSyncResume [combo M93].
	for m in 0 1 2 3 4 5 6 7; do \
	  $(call run, ./sync_resume_check +p4 -mode $$m -steps 4 -expectsync 4 +balancer RotateLB) || exit 1; \
	done
	for m in 0 1 3 5 7; do \
	  $(call run, ./sync_resume_check +p4 -mode $$m -steps 4 -expectsync 0 +LBNoSyncResume +balancer RotateLB) || exit 1; \
	done
	$(call run, ./sync_resume_check +p4 -mode 4 -steps 4 -expectsync 4 +balancer TreeLB +TreeLBFile 3level.json)
	$(call run, ./sync_resume_check +p4 -mode 0 -steps 4 -expectsync 0 +LBNoSyncResume +balancer TreeLB +TreeLBFile 3level.json)
	$(call run, ./sync_resume_check +p4 -mode 4 -steps 4 -expectsync 4 +balancer GreedyCentralLB)
	$(call run, ./sync_resume_check +p4 -mode 0 -steps 4 -expectsync 0 +LBNoSyncResume +balancer GreedyCentralLB)
	$(call run, ./sync_resume_check +p4 -mode 4 -steps 4 -expectsync 4 +LBPeerDecision +LBScatterThreshold 2 +balancer GreedyCentralLB)
	$(call run, ./sync_resume_check +p4 -mode 4 -steps 4 -expectsync 4 +LBForceBatches 3 +balancer GreedyCentralLB)
	$(call run, ./sync_resume_check +p4 -mode 0 -steps 4 -expectsync 0 +LBNoSyncResume +LBPeerDecision +LBScatterThreshold 2 +balancer GreedyCentralLB)
	$(call run, ./sync_resume_check +p4 -mode 0 -steps 4 -expectsync 0 +LBNoSyncResume +LBForceBatches 3 +balancer GreedyCentralLB)
	$(call run, ./sync_resume_check +p4 -mode 7 -steps 4 -expectsync 4 +balancer GreedyCentralLB)
	$(call run, ./sync_resume_check +p4 -mode 7 -steps 4 -expectsync 0 +LBNoSyncResume +balancer GreedyCentralLB)
	$(call run, ./sync_resume_check +p4 -mode 4 -steps 4 -expectsync 4 -needmove 0 +balancer DistributedLB)
	$(call run, ./sync_resume_check +p4 -mode 0 -steps 4 -expectsync 0 -needmove 0 +LBNoSyncResume +balancer DistributedLB)
	$(call run, ./sync_resume_check +p4 -mode 4 -steps 4 -expectsync 4 +balancer DiffusionLB)
	$(call run, ./sync_resume_check +p4 -mode 0 -steps 4 -expectsync 0 +LBNoSyncResume +balancer DiffusionLB)
	$(call run, ./sync_resume_check +p4 -mode 4 -steps 4 -expectsync 4 +balancer SFCLB)
	$(call run, ./sync_resume_check +p4 -mode 0 -steps 4 -expectsync 0 +LBNoSyncResume +balancer SFCLB)
	$(call run, ./sync_resume_check +p4 -mode 0 -steps 4 -expectsync 4 +LBSyncResume +balancer RotateLB)
	$(call run, ./sync_resume_check +p4 -mode 0 -steps 4 -expectsync 4 -setasync 1 +balancer GreedyCentralLB)
	$(call src_aborts,-mode 0 -steps 4 -setasync 1 +LBNoSyncResume +balancer GreedyCentralLB,CkLBSetAsync(true) cannot be combined with +LBNoSyncResume \[combo M93\])
	# -hold 0: the Work elements on PE 0 hold the moves of step 0 with
	# ReadyMigrate(false). At quiescence some element on PE 0 must hold a move,
	# the destination of each held move must not have resumed step 0, and no
	# PE may have; under +LBNoSyncResume some PE must have. One process x 4 PEs
	# in the one-process run, 2 x 2 in the two-process run (where TreeLB's
	# default tree balances step 0 within each process). CentralLB with the
	# single trigger (mode 4) and with every element calling AtSync; TreeLB;
	# DiffusionLB and SFCLB, whose steps end on DistBaseLB's move ledger by
	# default and on arrival counts under +LBNoSyncResume. DistributedLB cannot
	# use -hold: it starts its own CkStartQD in the step, and one detection runs
	# every pending callback (qd.C), the test's too.
	$(call run, ./sync_resume_check +p4 -mode 4 -steps 3 -expectsync 3 -hold 0 +balancer GreedyCentralLB)
	$(call run, ./sync_resume_check +p4 -mode 0 -steps 3 -expectsync 3 -hold 0 +balancer GreedyCentralLB)
	$(call run, ./sync_resume_check +p4 -mode 0 -steps 3 -expectsync 0 -hold 0 +LBNoSyncResume +balancer GreedyCentralLB)
	$(call run, ./sync_resume_check +p4 -mode 0 -steps 3 -expectsync 3 -hold 0 +balancer TreeLB)
	$(call run, ./sync_resume_check +p4 -mode 0 -steps 3 -expectsync 0 -hold 0 +LBNoSyncResume +balancer TreeLB)
	$(call run, ./sync_resume_check +p4 -mode 0 -steps 3 -expectsync 3 -hold 0 +balancer DiffusionLB)
	$(call run, ./sync_resume_check +p4 -mode 0 -steps 3 -expectsync 0 -hold 0 +LBNoSyncResume +balancer DiffusionLB)
	$(call run, ./sync_resume_check +p4 -mode 0 -steps 3 -expectsync 3 -hold 0 +balancer SFCLB)
	$(call run, ./sync_resume_check +p4 -mode 0 -steps 3 -expectsync 0 -hold 0 +LBNoSyncResume +balancer SFCLB)
ifeq ($(filter-out 0 1,$(TESTRUN_PROCS)),)
	# -stall 1: element 0 holds its move with ReadyMigrate(false); the stall
	# reports of PE 0 (the held move) and PE 1 (the missing arrival) must print.
	# Each PE's arrival count is taken when its report prints, so arrivals may
	# still be in flight then: PE 0's line may count any number of them, PE 1's
	# one or more.
	$(call run, ./sync_resume_check +p4 -mode 0 -steps 2 -expectsync 2 -stall 1 +LBStallReportDelay 0 +balancer RotateLB) > stall.out 2>&1 || { cat stall.out; exit 1; }
	cat stall.out
	grep -qF "[0] LBManager: step 0 has not resumed" stall.out
	grep -qE "^\[0\] LBManager: step 0 has not resumed .* waits for [0-9]+ arrival\(s\) and holds 1 move\(s\)" stall.out
	grep -qE "^\[1\] LBManager: step 0 has not resumed .* waits for [1-9][0-9]* arrival\(s\) and holds 0 move\(s\)" stall.out
	grep -qF -- "-> PE 1: its migration window is closed" stall.out
	grep -qF "+LBNoSyncResume gives per-PE resume" stall.out
	rm -f stall.out
endif
	$(call aborts,-expect improve +LBAsync +LBNoSyncResume +balancer GreedyCentralLB,+LBAsync cannot be combined with +LBNoSyncResume \[combo M93\])
	$(call aborts,-expect improve +LBSyncResume +LBNoSyncResume +balancer GreedyCentralLB,+LBSyncResume and +LBNoSyncResume cannot both be specified)
	# +LBLoop back to a DistBaseLB balancer.
	$(call loopback,-expect distlb/rotate/distlb/rotate -steps 4 +balancer DistributedLB +balancer RotateLB +LBLoop,DistributedLB)
	$(call loopback,-expect improve/rotate/improve/rotate -steps 4 -tol 1.5 +balancer DiffusionLB +balancer RotateLB +LBLoop,DiffusionLB)
	$(call loopback,-expect sfc/rotate/sfc/rotate -steps 4 -tol 1.3 +balancer SFCLB +balancer RotateLB +LBLoop,SFCLB)
	# SFCLB's relabel within a process: RotateLB moves every element to the
	# next PE, and the SFCLB step after it, on unchanged loads, must give each
	# PE range to the PE that now holds it and move nothing. One process, in
	# the 1-process run only.
ifeq ($(filter 2,$(TESTRUN_PROCS)),)
	TESTRUN_PROCS=1 $(call run, ./lbsweep +p4 -expect sfc/rotate/sfc -steps 3 -tol 1.05 -profile uniform -nonmig 0 +balancer SFCLB +balancer RotateLB +LBLoop)
endif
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
	$(call run, ./lbsweep +p1 -expect dummy +balancer SFCLB)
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
	# DiffusionLB refuses a PE marked unavailable.
	$(call aborts,-expect improve -nonmig 0 -leave 1 +balancer DiffusionLB,combo M88)
	# DiffusionLB's graph builder on fixed inputs: two groups of processes
	# with no bytes between them, processes that send nothing (with and
	# without room around them), a process whose partner has no room left
	# (-graphcheck in lbsweep.C).
	TESTRUN_PROCS=1 $(call run, ./lbsweep +p1 -graphcheck 1)
	# DiffusionLB's placement within a process on fixed inputs (-withincheck in
	# lbsweep.C): an object moves to another PE only when the move lowers the
	# larger of the two PEs' loads.
	TESTRUN_PROCS=1 $(call run, ./lbsweep +p1 -withincheck 1)
	# DiffusionLB with fewer elements than PEs, or one per PE: after step 0
	# every element has a PE of its own, no placement is better, and nothing
	# may move (-maxmig 0). Uniform loads that the elements on every fourth PE
	# report 5% high, on PEs that change at every step (-noise), in one
	# process of 8 PEs and in two of 4; loads that
	# differ and change at every step (-profile ramp) in one process (in
	# several, the process loads change too, and moves between them are due).
	TESTRUN_PROCS=1 $(call run, ./lbsweep +p8 -n 7 -steps 6 -profile uniform -nonmig 0 -noise 0.05 -expect improve -tol 1.01 -maxmig 0 +balancer DiffusionLB)
	$(RUN_PROCS) $(call run, ./lbsweep +p8 -n 7 -steps 6 -profile uniform -nonmig 0 -noise 0.05 -expect improve -tol 1.01 -maxmig 0 +balancer DiffusionLB)
	TESTRUN_PROCS=1 $(call run, ./lbsweep +p8 -n 8 -steps 6 -profile ramp -nonmig 0 -expect improve -tol 1.01 -maxmig 0 +balancer DiffusionLB)
	# SFCLB: elements of a 4-D index give no place on the curve; keys from
	# lbSfcKey on the even elements only leave the odd ones' array index, a
	# position, and keys and positions cannot be ordered on one curve.
	$(call aborts,-expect sfc -nokey 1 +balancer SFCLB,no place on the space-filling curve.*combo M115)
	$(call aborts,-expect sfc -sfckey 2 +balancer SFCLB,cannot be ordered on one curve.*combo M115)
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
	# no AtSync client at all. Runs with default synchronized resume.
	$(RUN_PROCS) $(call run, ./lbsweep +p4 -expect improve -trigger 1 -steps 4 +balancer GreedyRefineLB)
	$(RUN_PROCS) $(call run, ./lbsweep +p4 -expect rotate -trigger 1 -steps 4 +balancer RotateLB)
	$(RUN_PROCS) $(call run, ./lbsweep +p4 -expect improve -tol 1.5 -trigger 1 -steps 4 +balancer DiffusionLB)
	# Default TreeLB 3-level tree (2 processes x 2 PEs) resumes all 4 steps
	# together, including subtree steps.
	$(RUN_PROCS) $(call run, ./sync_resume_check +p4 -mode 4 -steps 4 -expectsync 4 +balancer TreeLB)
	$(RUN_PROCS) $(call run, ./sync_resume_check +p4 -mode 0 -steps 4 -expectsync 0 +LBNoSyncResume +balancer TreeLB)
ifeq ($(filter-out 0 1,$(TESTRUN_PROCS)),)
	for m in 0 1 2 3 4 5 6 7; do \
	  $(RUN_PROCS) $(call run, ./sync_resume_check +p4 -mode $$m -steps 4 -expectsync 4 +balancer RotateLB) || exit 1; \
	done
endif
	# SFCLB across processes: the histogram rounds between the process roots,
	# objects that change process sent to the root of their new process. Two
	# processes, in the 1-process run only (the 2-process run runs the LBS
	# rows above in two); three and four in the 2-process run below.
ifeq ($(filter 2,$(TESTRUN_PROCS)),)
	$(RUN_PROCS) $(call run, ./lbsweep +p4 -expect sfc -tol 1.3 +balancer SFCLB)
	$(RUN_PROCS) $(call run, ./lbsweep +p4 -expect sfc -tol 1.05 -profile uniform -steps 4 +balancer SFCLB)
	$(RUN_PROCS) $(call run, ./lbsweep +p4 -expect sfc -tol 1.3 -trigger 1 -steps 4 +balancer SFCLB)
	$(RUN_PROCS) $(call run, ./lbsweep +p4 -expect sfc -tol 1.1 -nonmig 0 -leave 1 -profile tail -steps 4 +balancer SFCLB)
	$(RUN_PROCS) $(call run, ./lbsweep +p4 -expect sfc -tol 1.7 -n 24 +balancer SFCLB)
	$(RUN_PROCS) $(call run, ./lbsweep +p4 -expect sfc -tol 1.3 -cells 4x4x4 +balancer SFCLB)
	$(RUN_PROCS) $(call run, ./lbsweep +p4 -expect sfc -tol 1.3 -sfckey 1 +balancer SFCLB)
	$(RUN_PROCS) $(call run, ./lbsweep +p4 -expect sfc/distlb -tol 1.3 +balancer SFCLB +balancer DistributedLB)
	$(RUN_PROCS) $(call run, ./lbsweep +p4 -expect sfc -tol 1.05 -sfckey 1 -map process -profile uniform -nonmig 0 -inprocess 1 -steps 2 +balancer SFCLB)
endif
ifneq ($(filter 2,$(TESTRUN_PROCS)),)
	# 3-process shape: process 2 starts with no elements at all.
	$(RUN_PROCS3) $(call run, ./sync_resume_check +p6 -mode 4 -steps 4 -expectsync 4 +balancer RotateLB)
	$(RUN_PROCS3) $(call run, ./sync_resume_check +p6 -mode 0 -steps 4 -expectsync 0 +LBNoSyncResume +balancer RotateLB)
	$(RUN_PROCS3) $(call run, ./sync_resume_check +p6 -mode 6 -steps 4 -expectsync 4 +balancer GreedyCentralLB)
	$(RUN_PROCS3) $(call run, ./lbsweep +p6 -expect rotate -trigger 1 -steps 4 +balancer RotateLB)
	# DiffusionLB in more processes, in the 2-process run only. Three processes
	# of two PEs: one process holds no element at the start; and the processes
	# even against each other, as above.
	$(RUN_PROCS3) $(call run, ./lbsweep +p6 -expect improve -tol 1.5 +balancer DiffusionLB)
	$(RUN_PROCS3) $(call run, ./lbsweep +p6 -expect improve -maxmig 0 -map process -inprocess 1 -profile uniform -nonmig 0 +balancer DiffusionLB)
	# Four processes of two PEs: the tree of roots has depth 2 and process k's
	# root is PE 2k, not PE k, so a message of the tree sent to a process id
	# instead of its root's PE hangs.
	$(RUN_PROCS4) $(call run, ./lbsweep +p8 -expect improve -maxmig 0 -map process -inprocess 1 -profile uniform -nonmig 0 +balancer DiffusionLB)
	# Four processes of one PE, +LBDiffusionNumNbors 1. PackedMap leaves
	# processes 2 and 3 empty: the graph is 0-1 by communication, 2-3 (process
	# 2 has no candidates and room for one neighbour) and 1-2 to connect it,
	# a path: load reaches process 3 through two added edges, open at step 0
	# because processes 2 and 3 hold no objects (step 0 ends at 1.731).
	$(RUN_PROCS4) $(call run, ./lbsweep +p4 -steps 6 -expect improve -tol 1.8 +LBDiffusionNumNbors 1 +balancer DiffusionLB)
	# Two groups of two processes whose elements form one ring per group
	# (-clusters 2), so no bytes go between the groups, and all the load in the
	# first group (weights 1.9, 1.9, 0.1, 0.1): the graph is 0-1 and 2-3 by
	# communication and 1-2 added to connect it. Step 0 must move load across
	# 1-2 (ends at 1.292; without it 1.9 stays).
	$(RUN_PROCS4) $(call run, ./lbsweep +p4 -n 200 -map process -clusters 2 -profile uniform -nonmig 0 -blockweights 1.9/1.9/0.1/0.1 -steps 3 -expect improve -tol 1.35 +balancer DiffusionLB)
	# The neighbour graph (nbors.awk checks the lists +LBDebug 2 prints): four
	# processes even against each other, each talking to its two ring
	# neighbours only, with +LBDiffusionNumNbors 3: those two each; six and
	# eight processes from PackedMap, which leaves half of them empty: the
	# processes with elements by communication, each empty one linked to
	# p+1, p-1, p+2, ... up to +LBDiffusionNumNbors on both ends. Six with
	# +LBDiffusionNumNbors 4: four each, step 0 ends at 1.385 against a bound
	# of 1.038. Eight at the default (+LBDiffusionNumNbors 6), 20 elements
	# each: four to six each and at least one with six, so the graph is not
	# complete; step 0 ends at the bound, 1.477.
	$(RUN_PROCS4) $(call run, ./lbsweep +p4 -expect improve -map process -inprocess 1 -profile uniform -nonmig 0 +LBDiffusionNumNbors 3 +LBDebug 2 +balancer DiffusionLB) > nbors.out 2>&1 || { cat nbors.out; exit 1; }
	cat nbors.out
	awk -v procs=4 -v least=2 -v most=2 -f nbors.awk nbors.out
	$(RUN_PROCS6) $(call run, ./lbsweep +p6 -steps 4 -expect improve -tol 1.6 +LBDiffusionNumNbors 4 +LBDebug 2 +balancer DiffusionLB) > nbors.out 2>&1 || { cat nbors.out; exit 1; }
	cat nbors.out
	awk -v procs=6 -v least=4 -v most=4 -f nbors.awk nbors.out
	$(RUN_PROCS8) $(call run, ./lbsweep +p8 -n 160 -steps 4 -expect improve -tol 1.4 +LBDebug 2 +balancer DiffusionLB) > nbors.out 2>&1 || { cat nbors.out; exit 1; }
	cat nbors.out
	awk -v procs=8 -v least=4 -v most=6 -v reach=1 -f nbors.awk nbors.out
	rm -f nbors.out
	# Six processes of one PE whose elements form one ring, so each talks to
	# its two ring neighbours and +LBDiffusionNumNbors 2 makes the graph that
	# ring; the processes' loads 1.15, 1.06, 0.97, 0.90, 0.97 and 1.06 times a
	# uniform element: the first is 1.13 times the mean, above the target (1.1
	# times the mean), and every process is within the threshold (10%) of its
	# ring neighbours. The first must send to its lighter neighbours in step 0
	# (-tol 1.10), and nothing may move after it (-maxmig 0).
	$(RUN_PROCS6) $(call run, ./lbsweep +p6 -n 600 -map process -profile uniform -nonmig 0 -blockweights 1.15/1.06/0.97/0.90/0.97/1.06 -expect improve -tol 1.10 -maxmig 0 +LBDiffusionNumNbors 2 +balancer DiffusionLB)
	# SFCLB in three processes of two PEs (one holds no element at the start),
	# four of one PE (two hold none) and four of two PEs.
	$(RUN_PROCS3) $(call run, ./lbsweep +p6 -expect sfc -tol 1.3 +balancer SFCLB)
	$(RUN_PROCS3) $(call run, ./lbsweep +p6 -expect sfc -tol 1.3 -trigger 1 -steps 4 +balancer SFCLB)
	$(RUN_PROCS3) $(call run, ./lbsweep +p6 -expect sfc -tol 1.1 -nonmig 0 -leave 3 -profile tail -steps 4 +balancer SFCLB)
	$(RUN_PROCS3) $(call run, ./lbsweep +p6 -expect sfc/improve -tol 1.3 +balancer SFCLB +balancer GreedyRefineCentralLB)
	$(RUN_PROCS4) $(call run, ./lbsweep +p4 -expect sfc -tol 1.3 +balancer SFCLB)
	$(RUN_PROCS4) $(call run, ./lbsweep +p4 -expect sfc -tol 1.3 -trigger 1 -steps 4 +balancer SFCLB)
	$(RUN_PROCS4) $(call run, ./lbsweep +p4 -expect sfc -tol 1.1 -nonmig 0 -leave 1 -profile tail -steps 4 +balancer SFCLB)
	$(RUN_PROCS4) $(call run, ./lbsweep +p8 -expect sfc -tol 1.7 -n 48 +balancer SFCLB)
	$(RUN_PROCS4) $(call run, ./lbsweep +p8 -expect sfc -tol 1.3 -cells 4x4x4 +balancer SFCLB)
	$(RUN_PROCS4) $(call run, ./lbsweep +p8 -expect sfc -tol 1.05 -sfckey 1 -map process -profile uniform -nonmig 0 -inprocess 1 -steps 2 +balancer SFCLB)
	# SFCLB from an interleaved start (-map rr: element i on PE i % P), where
	# every process holds objects all along the curve: the histogram rounds
	# must reach the cuts within the round cap, or a cut is placed at the
	# closer side of its bracket, the step ends above -tol 1.05, and the next
	# step, on the same loads, moves objects. The first two rows fail when no
	# root samples at its own phase; the third, with the cap at 3, fails when
	# either the round-1 samples or the later rounds' samples lose their phase.
	$(RUN_PROCS4) $(call run, ./lbsweep +p4 -n 256 -map rr -profile uniform -nonmig 0 -expect sfc -tol 1.05 -steps 3 +balancer SFCLB +LBSFCRounds 4 +LBDebug 1)
	$(RUN_PROCS4) $(call run, ./lbsweep +p8 -n 1024 -map rr -profile uniform -nonmig 0 -expect sfc -tol 1.05 -steps 3 +balancer SFCLB +LBSFCRounds 4 +LBDebug 1)
	$(RUN_PROCS4) $(call run, ./lbsweep +p8 -n 1024 -map rr -profile uniform -nonmig 0 -expect sfc -tol 1.05 -steps 3 +balancer SFCLB +LBSFCRounds 3 +LBDebug 1)
endif
endif

smptest: all

clean:
	rm -f *.decl.h *.def.h *.o lbsweep sync_resume_check charmrun lbdump.* lbsim.out batched.out groups.out srcabort.out stall.out \
	  evacuate.out decider.out scale0.* scale20.* nbors.out loop.out evacmetis.out cutrule.out \
	  priced.out
