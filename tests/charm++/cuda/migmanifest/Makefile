# tests/charm++/cuda/migmanifest -- the device migration manifest.
#
# CHARM_DIR defaults to ../../../.. , the Charm++ build root when this
# directory is reached through the build tree; from the source tree spell it
# out, as for gpumigrate:
#
#   make CHARM_DIR=../../../../multicore-linux-x86_64-cuda

OPTS = -O2 -g

CHARM_DIR ?= ../../../..
CHARMC = $(CHARM_DIR)/bin/charmc $(OPTS)
# Every run goes through testrun, so that TESTRUN_PROCS and TESTRUN_LAUNCHER
# (a site run inside a batch allocation) take effect.
run = $(CHARM_DIR)/bin/testrun $(PRETESTOPTS) $(1) $(TESTOPTS)

LD_LIBS = -module CommonLBs

TARGET = migmanifest
all: $(TARGET)

$(TARGET): $(TARGET).o
	$(CHARMC) -language charm++ -o $@ $(TARGET).o $(LD_LIBS)

$(TARGET).decl.h: $(TARGET).ci
	$(CHARMC) $<

$(TARGET).o: $(TARGET).C $(TARGET).decl.h
	$(CHARMC) -c $<

clean:
	rm -f *.decl.h *.def.h conv-host *.o $(TARGET) charmrun

# Two PEs in one process, with and without the device pool (+gpupool: the
# payload is received into an arena the buffers are rebound into; without it
# they are allocated and copied): RotateLB moves every element each step; -kb 0
# moves elements whose device buffers are all empty; the central balancer goes
# through the memory contract, with a pool small enough that the arrivals'
# admission has to grow it. -migrateme 1 moves every element with migrateMe
# and checks at quiescence that none is missing; with -leave the devices are
# first filled until LEAVE_MB megabytes are free, so arrivals wait in the
# admission check, and -oneway 1 moves only one PE's elements per round, so the
# destination sends nothing and the two devices cannot wait on each other;
# -release 2000 frees the ballast 2 s into round 0, so the held arrivals are
# then admitted (quiescence detected during the hold fails the run).
# -kb 65536 -leave 290 with -n 2 -oneway 1 and the default 256 MB arena leaves
# PE 1's device room for the arrival (a 128 MB receive block and the element's
# 64 MB and 32 MB blocks, 160 MB free in the pool) only after one pool growth,
# and -roundlimit 60 fails the run if the admission check holds it anyway until
# its 120 s timeout: it is admitted from about 256 MB free and was held below
# 320 MB before 5b1b85947c, so 290 is 30 MB from either edge. That needs the
# two PEs on two GPUs; on one GPU the line only checks that the round finishes
# in time.
# -dropmove 1 starts every element on PE 0 and holds the balancer's moves
# until the elements' safe point; -leave 4 fills the devices before that point,
# so every move must be dropped and every element stay on PE 0 (the same
# command with -leave 0 makes the moves); a second step with every window open
# must then finish within 30 s, which it does not if a drop was not reported to
# the balancer, and that step must move elements. -chan 1 adds a device channel
# to every element and checks that each ordered move closes its channel for one
# put only, dropped or made. -putback 1 (with -chan 1, without -leave) holds
# the channels' closing acks on PE 1 while every element closes its window
# again, so each ordered move is put back for the next safe point; four rounds
# of puts with every window closed must then find one closed put per ordered
# move, and the moves are made when the windows open. The injection runs,
# which pass by aborting with the right message, and the -rebuild run, which
# needs two processes with one GPU each, are by hand; see migmanifest.C.
# -chan 1 with RotateLB and no -dropmove puts into every element's channel
# before each step, so every move the balancer orders waits for its channel's
# closing ack; no element may get the step back on the PE it is leaving. Under
# synchronized resume (the default) no PE resumes before the move lands, so
# that order cannot occur; one row runs it. Under +LBNoSyncResume the kick
# that drives such a move runs before the PE's resume in the default message
# order, so the step handed back on the source PE shows only under
# +randomized_msgq: the CHANROT rows run that, 32 elements for 8 steps, in one
# process and, through testrun, in two. -window 1 checks inside that window
# in any order: from a put's source-done, called right after the kick is
# posted, the element's ordered migration must still count as waiting.
# Every line but one is written for one process (two PEs, on two GPUs where the
# node has them), whatever TESTRUN_PROCS the caller sets.
ONE_PROC = TESTRUN_PROCS=1
RUN_PROCS = TESTRUN_PROCS=2
CHANROT = -n 32 -rounds 8 -chan 1 -expectmoves 1 +balancer RotateLB +randomized_msgq +LBNoSyncResume
LEAVE_MB = 128
test: all
	$(ONE_PROC) $(call run, ./$(TARGET) +p2 -expectmoves 1 +balancer RotateLB )
	$(ONE_PROC) $(call run, ./$(TARGET) +p2 -expectmoves 1 +balancer RotateLB +gpupool )
	$(ONE_PROC) $(call run, ./$(TARGET) +p2 -kb 0 -expectmoves 1 +balancer RotateLB )
	$(ONE_PROC) $(call run, ./$(TARGET) +p2 -kb 0 -expectmoves 1 +balancer RotateLB +gpupool )
	$(ONE_PROC) $(call run, ./$(TARGET) +p2 -n 16 -chan 1 -expectmoves 1 +balancer RotateLB )
	$(ONE_PROC) $(call run, ./$(TARGET) +p2 -n 16 -chan 1 -expectmoves 1 +balancer RotateLB +LBNoSyncResume )
	$(ONE_PROC) $(call run, ./$(TARGET) +p2 $(CHANROT) )
	$(RUN_PROCS) $(call run, ./$(TARGET) +p2 $(CHANROT) )
	$(ONE_PROC) $(call run, ./$(TARGET) +p2 -n 8 -window 1 -expectmoves 1 +balancer RotateLB )
	$(ONE_PROC) $(call run, ./$(TARGET) +p2 -n 16 -kb 8192 +balancer GreedyRefineCentralGPULB )
	$(ONE_PROC) $(call run, ./$(TARGET) +p2 -n 16 -kb 8192 +balancer GreedyRefineCentralGPULB +gpupool +gpupoolsize 16 )
	$(ONE_PROC) $(call run, ./$(TARGET) +p2 -n 16 -kb 8192 -migrateme 1 +gpupool +gpupoolsize 16 )
	$(ONE_PROC) $(call run, ./$(TARGET) +p2 -n 16 -kb 8192 -migrateme 1 -oneway 1 -rounds 1 -leave $(LEAVE_MB) -release 2000 +gpupool +gpupoolsize 16 )
	$(ONE_PROC) $(call run, ./$(TARGET) +p2 -n 2 -kb 65536 -migrateme 1 -oneway 1 -rounds 1 -leave 290 -roundlimit 60 +gpupool )
	$(ONE_PROC) $(call run, ./$(TARGET) +p2 -n 16 -kb 8192 -dropmove 1 -leave 4 +balancer GreedyRefineCentralGPULB +gpupool +gpupoolsize 16 )
	$(ONE_PROC) $(call run, ./$(TARGET) +p2 -n 16 -kb 8192 -dropmove 1 -chan 1 -leave 4 +balancer GreedyRefineCentralGPULB +gpupool +gpupoolsize 16 )
	$(ONE_PROC) $(call run, ./$(TARGET) +p2 -n 16 -kb 8192 -dropmove 1 -chan 1 -putback 1 +balancer GreedyRefineCentralGPULB +gpupool +gpupoolsize 16 )
