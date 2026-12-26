-include ../../common.mk
CHARMC=../../../bin/charmc $(OPTS)

all: ckpt_restart ckpt_plain_main ckpt_singleton
	rm -rf log/

# GreedyLB comes from CommonLBs; RotateLB is built into the load balancing manager.
ckpt_restart: ckpt_restart.decl.h ckpt_restart.C
	$(CHARMC) -language charm++ ckpt_restart.C -o ckpt_restart -module CommonLBs

ckpt_restart.decl.h: ckpt_restart.ci
	$(CHARMC) ckpt_restart.ci

ckpt_plain_main: ckpt_plain_main.decl.h ckpt_plain_main.C
	$(CHARMC) -language charm++ ckpt_plain_main.C -o ckpt_plain_main

ckpt_plain_main.decl.h: ckpt_plain_main.ci
	$(CHARMC) ckpt_plain_main.ci

ckpt_singleton: ckpt_singleton.decl.h ckpt_singleton.C
	$(CHARMC) -language charm++ ckpt_singleton.C -o ckpt_singleton

ckpt_singleton.decl.h: ckpt_singleton.ci
	$(CHARMC) ckpt_singleton.ci

# Windows CI sets RUN_PROCS= (no multi-process runs there), which makes the
# two-process lines single-process ones.
RUN_PROCS = TESTRUN_PROCS=2

RUN = ./ckpt_restart -steps 16
CKPT = $(RUN) -ckpt-at 6

# Every checkpoint run checkpoints to log/ after step 6 (one load balancing step,
# at step 4, has moved the ring elements) and every restart must end with the
# summary of the uninterrupted reference run (ref.chk).
#
# CI runs make test twice, plain and with TESTRUN_PROCS=2. The lines that set
# their own process count (TESTRUN_PROCS=1 or 2 in front of the run) are the
# point of this test, the checkpoint written by one number of processes and
# restarted in another; they run in the plain pass only, as running them again
# with TESTRUN_PROCS=2 would repeat the same runs (and the plain pass is the one
# a local make test runs). The other lines run in both
# passes: one process in the plain pass, two processes with TESTRUN_PROCS=2.
test: all
	-rm -rf log ref.chk
	# Reference: no checkpoint, at 1 PE.
	$(call run, $(RUN) +p1 -write-check ref.chk )
ifeq ($(filter-out 0 1,$(TESTRUN_PROCS)),)
	# Checkpoint in 2 processes, restart in 1 process on fewer and the same PEs.
	$(RUN_PROCS) $(call run, $(CKPT) +p4 +balancer RotateLB -expect-check ref.chk )
	-sync
	TESTRUN_PROCS=1 $(call run, ./ckpt_restart +p3 +restart log -expect-check ref.chk )
	TESTRUN_PROCS=1 $(call run, ./ckpt_restart +p4 +restart log -expect-check ref.chk )
	-rm -rf log
	# Checkpoint in 1 process, restart in 2 processes on more PEs.
	TESTRUN_PROCS=1 $(call run, $(CKPT) +p2 +balancer RotateLB -expect-check ref.chk )
	-sync
	$(RUN_PROCS) $(call run, ./ckpt_restart +p4 +restart log -expect-check ref.chk )
	$(RUN_PROCS) $(call run, ./ckpt_restart +p6 +restart log -expect-check ref.chk )
	-rm -rf log
	# Two DistBaseLB balancers: checkpoint in 1 process on 2 PEs, restart in 2
	# processes on 6, whose PEs 2 to 5 have no AtSync element (Ring) at first;
	# they hold some of the UbElem inserted after the restart. A restart starts
	# the +balancer list again at its first entry, so step 1 is DistributedLB's;
	# it hands over to the restored DiffusionLB (seqno 1), whose Strategy runs
	# steps 2 and 3.
	TESTRUN_PROCS=1 $(call run, $(CKPT) +p2 +balancer DistributedLB +balancer DiffusionLB -expect-check ref.chk )
	-sync
	$(RUN_PROCS) $(call run, ./ckpt_restart +p6 +restart log +LBDebug 1 -expect-check ref.chk ) > distlb-restart.out 2>&1; \
	rc=$$?; cat distlb-restart.out; if [ $$rc -ne 0 ]; then exit $$rc; fi; \
	grep "\[DistributedLB\] Load balancing step 1 starting" distlb-restart.out > /dev/null && \
	grep "\[DiffusionLB\] Load balancing step 2 starting" distlb-restart.out > /dev/null && \
	grep "DiffusionLB> step 3 finished" distlb-restart.out > /dev/null || \
	  { echo "ckpt_restart: the restart did not run DistributedLB's step 1 and DiffusionLB's steps 2 and 3"; exit 1; }
	-rm -rf log distlb-restart.out
endif
	# The same process count, with GreedyLB: restart on the same and on fewer PEs.
	$(call run, $(CKPT) +p4 +balancer GreedyLB +LBDebug 1 -expect-check ref.chk )
	-sync
	$(call run, ./ckpt_restart +p4 +restart log +LBDebug 1 -expect-check ref.chk )
	$(call run, ./ckpt_restart +p2 +restart log +LBDebug 1 -expect-check ref.chk )
	-rm -rf log
	# No balancer; restart on more PEs.
	$(call run, $(CKPT) +p2 -expect-check ref.chk )
	-sync
	$(call run, ./ckpt_restart +p4 +restart log -expect-check ref.chk )
	$(call run, ./ckpt_restart +p1 +restart log -expect-check ref.chk )
	-rm -rf log
	# One checkpoint writer per process: the other PEs write in turn.
	$(call run, $(CKPT) +p4 -writers 1 -expect-check ref.chk )
	-sync
	$(call run, ./ckpt_restart +p4 +restart log -expect-check ref.chk )
	-rm -rf log
	# A chain of three restarts, each from the checkpoint the previous one wrote (-c).
	$(call run, $(CKPT) +p4 +balancer RotateLB -expect-check ref.chk )
	$(call run, ./ckpt_restart +p4 +restart log -c -expect-check ref.chk )
	$(call run, ./ckpt_restart +p4 +restart log -c -expect-check ref.chk )
	$(call run, ./ckpt_restart +p4 +restart log -expect-check ref.chk )
	-rm -rf log ref.chk
	$(MAKE) test-plain-main
	$(MAKE) test-singleton

# charm#4468: ckpt_plain_main's mainchare is not [migratable], so the restart
# does not restore it, and the checkpoint callback then targets a mainchare
# that does not exist. The restart must exit nonzero with PLAIN_MAIN_MSG (it
# crashed, or ran the entry on a null or garbage object, before the fix). One
# process: an abort in one process of an lcrun job may leave the other running.
PLAIN_MAIN_MSG = which was not restored by the restart
test-plain-main: ckpt_plain_main
	-rm -rf plain_main.log
	TESTRUN_PROCS=1 $(call run, ./ckpt_plain_main +p2 )
	-sync
	@TESTRUN_PROCS=1 $(call run, ./ckpt_plain_main +p2 +restart plain_main.log ) > abort-plain-main.out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then \
	  cat abort-plain-main.out; echo "ckpt_plain_main restart: expected a nonzero exit"; exit 1; \
	elif ! grep "$(PLAIN_MAIN_MSG)" abort-plain-main.out > /dev/null; then \
	  cat abort-plain-main.out; echo "ckpt_plain_main restart: abort message missing"; exit 1; \
	else \
	  echo "ckpt_plain_main restart passed (exit $$rc)"; \
	fi
	-rm -rf plain_main.log abort-plain-main.out

# Singleton (plain) chares, some deleted before a checkpoint: the restart on the
# same PE count must restore the surviving chares under their ids and nothing
# else (also when the directory held an earlier checkpoint), deliver what they
# send each other during the restore, and give the chares it creates other ids
# (also one created by a chare's migration constructor while the others are
# restored, and after a second restart). A message to a deleted chare (by its own
# handle, or by the one ckNew returned, from PE 0 or from PE 1), a message to a
# singleton chare after a restart on a different PE count (which does not restore
# singleton chares), and an older version's file must abort with the runtime's
# message. The abort runs use one process: an abort in one process of an lcrun
# job may leave the other running.
SINGLETON_DELETED_MSG = id 0:3, home PE 0, which no longer exists
SINGLETON_OLD_MSG = were written by an older Charm++ build
SINGLETON_PES_MSG = singleton chares are not restored by a restart on a different number of PEs
# $(1): arguments of a run that must abort; $(2): text its output must contain.
define singleton_abort
	@TESTRUN_PROCS=1 $(call run, ./ckpt_singleton $(1) ) > abort-singleton.out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then \
	  cat abort-singleton.out; echo "ckpt_singleton $(1): expected a nonzero exit"; exit 1; \
	elif ! grep "$(2)" abort-singleton.out > /dev/null; then \
	  cat abort-singleton.out; echo "ckpt_singleton $(1): abort message missing"; exit 1; \
	else \
	  echo "ckpt_singleton $(1) passed (exit $$rc)"; \
	fi
endef
test-singleton: ckpt_singleton
	-rm -rf singleton.log singleton2.log
	$(call run, ./ckpt_singleton +p2 )
	-sync
	$(call run, ./ckpt_singleton +p2 +restart singleton.log )
	$(call run, ./ckpt_singleton +p2 +restart singleton.log -nested )
	$(call run, ./ckpt_singleton +p2 +restart singleton.log -greet )
	$(call run, ./ckpt_singleton +p2 +restart singleton.log -again )
	-sync
	$(call run, ./ckpt_singleton +p2 +restart singleton2.log )
ifeq ($(filter-out 0 1,$(TESTRUN_PROCS)),)
	$(call singleton_abort,+p2 +restart singleton.log -send-deleted,$(SINGLETON_DELETED_MSG))
	$(call singleton_abort,+p2 +restart singleton.log -send-deleted-new,$(SINGLETON_DELETED_MSG))
	$(call singleton_abort,+p2 +restart singleton.log -relay-deleted-new,$(SINGLETON_DELETED_MSG))
	$(call singleton_abort,+p3 +restart singleton.log,$(SINGLETON_PES_MSG))
	$(call singleton_abort,+p3 +restart singleton.log -own-ids,$(SINGLETON_PES_MSG))
	-rm -rf singleton2.log
	# Two restarts in a row on another PE count: 3 is not a multiple of 2. One
	# process only: 3 PEs do not divide into 2.
	$(call run, ./ckpt_singleton +p3 +restart singleton.log -fresh-only -again )
	-sync
	$(call run, ./ckpt_singleton +p3 +restart singleton2.log -fresh-only )
	# A version without ids wrote the size of a table first.
	printf '\005\000\000\000' | dd of=singleton.log/sub0/Chares_0.dat bs=1 conv=notrunc 2>/dev/null
	$(call singleton_abort,+p2 +restart singleton.log,$(SINGLETON_OLD_MSG))
endif
	# A second checkpoint into one directory, when PE 1 has no chares any more.
	-rm -rf singleton.log singleton2.log
	$(call run, ./ckpt_singleton +p2 -twice )
	-sync
	$(call run, ./ckpt_singleton +p2 +restart singleton.log -twice )
	# A creation message, or a death notice, that arrives only when the
	# checkpoint waits for it.
	for w in -late-creation -late-notice; do \
	  rm -rf singleton.log; \
	  $(call run, ./ckpt_singleton +p2 $$w ) || exit 1; \
	  sync; \
	  $(call run, ./ckpt_singleton +p2 +restart singleton.log ) || exit 1; \
	done
	-rm -rf singleton.log abort-singleton.out

# Checkpoint on $(P) PEs, restart on $(P) and $(P)/2 PEs; then on $(P)/2, restart on $(P).
testp: all
	-rm -rf log ref.chk
	$(call run, $(RUN) +p1 -write-check ref.chk )
	$(call run, $(CKPT) +p$(P) +balancer RotateLB -expect-check ref.chk )
	-sync
	$(call run, ./ckpt_restart +p$(P) +restart log -expect-check ref.chk )
	$(call run, ./ckpt_restart +p$$(( $(P) / 2 )) +restart log -expect-check ref.chk )
	-rm -rf log
	$(call run, $(CKPT) +p$$(( $(P) / 2 )) -expect-check ref.chk )
	-sync
	$(call run, ./ckpt_restart +p$(P) +restart log -expect-check ref.chk )
	-rm -rf log ref.chk

# A chain of nine restarts. Before 2026-10-10 every restart spent 1/8 of the
# allocator's pool of unique numbers and the ninth aborted ("has used all 2^U
# unique element ids"); the "Generation N: the previous restart consumed" lines
# show what each restart costs now.
testchain: all
	-rm -rf log ref.chk
	$(call run, $(RUN) +p1 -write-check ref.chk )
	$(call run, $(CKPT) +p4 -expect-check ref.chk )
	for i in 1 2 3 4 5 6 7 8; do \
	  $(call run, ./ckpt_restart +p4 +restart log -c -expect-check ref.chk ) || exit 1; \
	done
	$(call run, ./ckpt_restart +p4 +restart log -expect-check ref.chk )
	-rm -rf log ref.chk

# A chain under a narrow pool: +objid_expand 2^24 leaves U = 25 unique bits, so
# the allocator's cap on 1 process is 2^21 and the first grant after a restart
# is cap / 64 = 2^15, not the flat 2^16 (see the "Generation N" lines).
testnarrow: all
	-rm -rf log ref.chk
	$(call run, $(RUN) +p1 -write-check ref.chk )
	$(call run, $(CKPT) +p4 +objid_expand 16777216 -expect-check ref.chk )
	$(call run, ./ckpt_restart +p4 +restart log -c -expect-check ref.chk )
	$(call run, ./ckpt_restart +p4 +restart log -c -expect-check ref.chk )
	$(call run, ./ckpt_restart +p4 +restart log -c -expect-check ref.chk )
	$(call run, ./ckpt_restart +p2 +restart log -c -expect-check ref.chk )
	-rm -rf log ref.chk

# tests/charm++/Makefile runs smptest in every directory on SMP builds. On
# reconverse testrun drops ++ppn, so an SMP variant of the runs above would only
# repeat them; the process-count changes are what test runs instead.
smptest:
	@echo "ckpt_restart: no separate smptest (make test covers 1 and 2 processes)"

clean:
	rm -f *.decl.h *.def.h *.o ckpt_restart ckpt_plain_main ckpt_singleton charmrun ref.chk \
	  abort-plain-main.out abort-singleton.out distlb-restart.out
	rm -rf log/ plain_main.log singleton.log singleton2.log
