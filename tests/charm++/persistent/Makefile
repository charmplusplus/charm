-include ../../common.mk
-include ../../../include/conv-mach-opt.mak
CHARMC = ../../../bin/charmc $(OPTS)

# A CUDA or HIP build (BUILD_CUDA or BUILD_HIP, from conv-mach-opt.mak) skips
# the region_errors modes that check a build without one or that run under the
# mock device operations.
GPU_BUILD := $(filter 1 ON,$(BUILD_CUDA) $(BUILD_HIP))

PROGS = region_basic region_teardown region_sdag region_qd region_errors region_ckpt region_bound \
	region_arraygone region_migrate region_contents region_holds region_ready region_device region_async \
	region_msgdestroy region_pairs region_safepoint

all: $(PROGS)

# CommonLBs: a balancer that collects the communication graph (+LBCommOn)
region_basic: region_basic.o
	$(CHARMC) -language charm++ -o $@ region_basic.o -module CommonLBs

region_basic.decl.h: region_basic.ci
	$(CHARMC) region_basic.ci

region_basic.o: region_basic.C region_basic.decl.h
	$(CHARMC) -c region_basic.C

region_teardown: region_teardown.o
	$(CHARMC) -language charm++ -o $@ region_teardown.o -module CommonLBs

region_teardown.decl.h: region_teardown.ci
	$(CHARMC) region_teardown.ci

region_teardown.o: region_teardown.C region_teardown.decl.h
	$(CHARMC) -c region_teardown.C

region_sdag: region_sdag.o
	$(CHARMC) -language charm++ -o $@ region_sdag.o

region_sdag.decl.h: region_sdag.ci
	$(CHARMC) region_sdag.ci

region_sdag.o: region_sdag.C region_sdag.decl.h
	$(CHARMC) -c region_sdag.C

region_qd: region_qd.o
	$(CHARMC) -language charm++ -o $@ region_qd.o

region_qd.decl.h: region_qd.ci
	$(CHARMC) region_qd.ci

region_qd.o: region_qd.C region_qd.decl.h
	$(CHARMC) -c region_qd.C

region_errors: region_errors.o
	$(CHARMC) -language charm++ -o $@ region_errors.o -module CommonLBs

region_errors.decl.h: region_errors.ci
	$(CHARMC) region_errors.ci

region_errors.o: region_errors.C region_errors.decl.h
	$(CHARMC) -c region_errors.C

region_ckpt: region_ckpt.o
	$(CHARMC) -language charm++ -o $@ region_ckpt.o

region_ckpt.decl.h: region_ckpt.ci
	$(CHARMC) region_ckpt.ci

region_ckpt.o: region_ckpt.C region_ckpt.decl.h
	$(CHARMC) -c region_ckpt.C

region_bound: region_bound.o
	$(CHARMC) -language charm++ -o $@ region_bound.o -module CommonLBs

region_bound.decl.h: region_bound.ci
	$(CHARMC) region_bound.ci

region_bound.o: region_bound.C region_bound.decl.h
	$(CHARMC) -c region_bound.C

region_arraygone: region_arraygone.o
	$(CHARMC) -language charm++ -o $@ region_arraygone.o -module CommonLBs

region_arraygone.decl.h: region_arraygone.ci
	$(CHARMC) region_arraygone.ci

region_arraygone.o: region_arraygone.C region_arraygone.decl.h
	$(CHARMC) -c region_arraygone.C

region_migrate: region_migrate.o
	$(CHARMC) -language charm++ -o $@ region_migrate.o -module CommonLBs

region_migrate.decl.h: region_migrate.ci
	$(CHARMC) region_migrate.ci

region_migrate.o: region_migrate.C region_migrate.decl.h
	$(CHARMC) -c region_migrate.C

region_contents: region_contents.o
	$(CHARMC) -language charm++ -o $@ region_contents.o -module CommonLBs

region_contents.decl.h: region_contents.ci
	$(CHARMC) region_contents.ci

region_contents.o: region_contents.C region_contents.decl.h
	$(CHARMC) -c region_contents.C

region_holds: region_holds.o
	$(CHARMC) -language charm++ -o $@ region_holds.o -module CommonLBs

region_holds.decl.h: region_holds.ci
	$(CHARMC) region_holds.ci

region_holds.o: region_holds.C region_holds.decl.h
	$(CHARMC) -c region_holds.C

region_async: region_async.o
	$(CHARMC) -language charm++ -o $@ region_async.o -module CommonLBs

region_async.decl.h: region_async.ci
	$(CHARMC) region_async.ci

region_async.o: region_async.C region_async.decl.h
	$(CHARMC) -c region_async.C

region_ready: region_ready.o
	$(CHARMC) -language charm++ -o $@ region_ready.o -module CommonLBs

region_ready.decl.h: region_ready.ci
	$(CHARMC) region_ready.ci

region_ready.o: region_ready.C region_ready.decl.h
	$(CHARMC) -c region_ready.C

region_device: region_device.o
	$(CHARMC) -language charm++ -o $@ region_device.o -module CommonLBs

region_device.decl.h: region_device.ci
	$(CHARMC) region_device.ci

region_device.o: region_device.C region_device.decl.h
	$(CHARMC) -c region_device.C

region_msgdestroy: region_msgdestroy.o
	$(CHARMC) -language charm++ -o $@ region_msgdestroy.o

region_msgdestroy.decl.h: region_msgdestroy.ci
	$(CHARMC) region_msgdestroy.ci

region_msgdestroy.o: region_msgdestroy.C region_msgdestroy.decl.h
	$(CHARMC) -c region_msgdestroy.C

region_pairs: region_pairs.o
	$(CHARMC) -language charm++ -o $@ region_pairs.o -module CommonLBs

region_pairs.decl.h: region_pairs.ci
	$(CHARMC) region_pairs.ci

region_pairs.o: region_pairs.C region_pairs.decl.h
	$(CHARMC) -c region_pairs.C

region_safepoint: region_safepoint.o
	$(CHARMC) -language charm++ -o $@ region_safepoint.o -module CommonLBs

region_safepoint.decl.h: region_safepoint.ci
	$(CHARMC) region_safepoint.ci

region_safepoint.o: region_safepoint.C region_safepoint.decl.h
	$(CHARMC) -c region_safepoint.C

REOPEN_MSG = was not reopened; call r.reopen(buf) in pup
ABOUT_MSG = made in ckAboutToMigrate, or a target first used there, cannot migrate.*\[combo P3/M24/M40\]
MIGRATE_MSG = migrates only at a load-balancing step it joined with AtSync().*\[combo P3/M24/M40\]
# a load-balancing step that moves every element (TreeLB's RotateLB); every
# load-balancing step resumes every PE together by default, so no object uses
# an owner's targets before its origins have the new access
STEP = +balancer RotateLB
NOSYNC_MSG = persistent regions and counters cannot be used with +LBNoSyncResume.*\[combo P62\]
SIZE_MSG = bytes do not fit in one message under +region_messages \[combo M121\]
REINSERT_GET_MSG = deleted, and a new element made at its index, before the get reached it (+region_messages) \[combo M120\]
GROUP_DIRECT_MSG = does not cover it: it holds attachments of direct targets
MSG_DEVICE_PTR_MSG = with a host region, device memory needs a stream, and under +region_messages .*\[combo P35\]
# P35: a stream with a host region of another process; under +region_messages
# (an array element's host region) its own remedies
ifeq ($(MSGMODE),)
STREAM_HOST_MSG = a stream with a host region of another process.*\[combo P35\]; give no stream
else
STREAM_HOST_MSG = a stream with a host region of an array element under +region_messages.*\[combo P35\]; give no stream and a host source
endif
# a destroy in progress at a step, waiting for a device copy: the destroy's text
DESTROY_STEP_MSG = a destroy is in progress (of one of its regions or counters) \[combo M4\]
ORIGIN_GONE_MSG = have not completed \[combo M123\]: their .local or .done had not fired
REMEDY_M122_MSG = \[combo P3/M24/M40\]. .*at a step it did not join (it did not call AtSync) leaves only from its own ReadyMigrate(true) \[combo M122\]
UNJOINED_DEVICE_MSG = which owns a region of device memory, at a load-balancing step it did not join .* \[combo M122\]
NEVER_INSERTED_MSG = issued by 1 of its origin objects have not come, among them array [0-9]* element (5)
NEVER_ACKED_MSG = has waited [0-9]* s for 1 origin object(s) to acknowledge its new access, among them array [0-9]* element (5)
ORIGIN_MSG = a target can be used only by the origin object it was made for
CHARE_MSG = name a chare origin by the chare's own thisProxy
NG_PE_MSG = the owner, nodegroup
NG_ORIGIN_MSG = a nodegroup cannot be a target's origin
DELETED_MSG = which holds targets of live regions or counters of
DELETED_HOME_MSG = was deleted while it held a target of a live region or counter
ARRIVING_MSG = has not reached its ResumeFromSync. An owner destroys no region or counter
# Q36 in the owner's unpacking pup: message mode's text (any migration, cell P3)
MSG_PUP_ARRIVING_MSG = before its arrival completed (in its unpacking pup, .*), at a load-balancing step or outside one (Q36) \[combo P3\]
ifeq ($(MSGMODE),)
PUP_ARRIVING_MSG = $(ARRIVING_MSG)
else
PUP_ARRIVING_MSG = $(MSG_PUP_ARRIVING_MSG)
endif
READY_OFF_MSG = ReadyMigrate(false) called by an element of array [0-9]* element (0) between its AtSync and its ResumeFromSync
NOT_READY_MSG = and ResumeFromSync) and before its new access came
BOUND_ABSENT_MSG = bound to it, did not join the step with a blocking AtSync.*\[combo M40\]
DELETE_ARRIVING_MSG = an owner is not deleted between its arrival at the step and its ResumeFromSync
DEFERRED_NEVER_MSG = destroy(s) of regions or counters of array [0-9]* element (0), whose array was destroyed, have waited [0-9]* s for 1 origin object(s) to acknowledge its new access, among them array [0-9]* element (5)

# $(1) $(2): a program and a mode that must exit nonzero and print $(3); $(4):
# more arguments. One process: an abort in one process of an lcrun job may
# leave the other running.
define expect_abort
	@TESTRUN_PROCS=1 $(call run, ./$(1) +p2 $(2) $(4) ) > abort-$(2).out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then \
	  cat abort-$(2).out; echo "$(1) $(2): expected a nonzero exit"; exit 1; \
	elif ! grep "$(3)" abort-$(2).out > /dev/null; then \
	  cat abort-$(2).out; echo "$(1) $(2): abort message missing"; exit 1; \
	else \
	  echo "$(1) $(2) passed (exit $$rc)"; \
	fi
endef

# As expect_abort, in two processes, for a mode that needs another process;
# the abort is in the process of the PE that detects it.
define expect_abort2
	@TESTRUN_PROCS=2 $(call run, ./$(1) +p2 $(2) $(4) ) > abort-$(2).out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then \
	  cat abort-$(2).out; echo "$(1) $(2): expected a nonzero exit"; exit 1; \
	elif ! grep "$(3)" abort-$(2).out > /dev/null; then \
	  cat abort-$(2).out; echo "$(1) $(2): abort message missing"; exit 1; \
	else \
	  echo "$(1) $(2) passed (exit $$rc)"; \
	fi
endef

# region_device between two processes through one path: $(1) the path
# (expect=), $(2) the flags that choose it, $(3) reconverse's +region_verbose
# line for it. A CUDA or HIP build prints "skipped:" and passes.
define device_path
	@TESTRUN_PROCS=2 $(call run, ./region_device +p4 procs=2 expect=$(1) $(2) +region_verbose ) > path-$(1).out 2>&1; rc=$$?; \
	if [ $$rc -ne 0 ]; then \
	  cat path-$(1).out; echo "region_device $(1): exit $$rc"; exit 1; \
	elif grep "region_device: skipped:" path-$(1).out > /dev/null; then \
	  echo "region_device $(1) skipped"; \
	elif ! grep "region_device: PASS" path-$(1).out > /dev/null || ! grep "$(3)" path-$(1).out > /dev/null; then \
	  cat path-$(1).out; echo "region_device $(1): not passed through that path"; exit 1; \
	else \
	  echo "region_device $(1) passed"; \
	fi
endef

CKPT_MSG = restored from a checkpoint cannot be used

# region_basic done and get on +p2 with +counter_table just above the per-PE
# peak of Converse counters, for at least 50 times the table in .done
# transfers per PE (done: 8 per round, get: 4): a .done counter that is not
# given back fills the table. +p2 holds 4 of the 8 elements on each PE.
# done: each element's CkCounter of 2 and the .done puts of its round, 2 per
# element, all issued in start's broadcast before any of their actions runs;
# a round's puts follow only after both callbacks of the last one ran
# (tryNextLD): peak 4 + 8 = 12. get: each element's .local counter (getCtr)
# and its one .done get (fetch slot 0), whose next follows only after the
# owner saw both gets: peak at most 4 + 4 = 8. Regions without a counter use
# none. Margin 2.
DONE_TABLE = 14
DONE_ROUNDS = 100
GET_TABLE = 10
GET_ROUNDS = 150

# $(1): a mode run after a restart from region_ckpt.log, which must exit
# nonzero and print CKPT_MSG. Written and restarted in one process (an abort
# in one process of an lcrun job may leave the other running).
define expect_restart_abort
	@TESTRUN_PROCS=1 $(call run, ./region_ckpt +p2 +restart region_ckpt.log $(1) ) > abort-$(1).out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then \
	  cat abort-$(1).out; echo "region_ckpt $(1): expected a nonzero exit"; exit 1; \
	elif ! grep "$(CKPT_MSG)" abort-$(1).out > /dev/null; then \
	  cat abort-$(1).out; echo "region_ckpt $(1): abort message missing"; exit 1; \
	else \
	  echo "region_ckpt $(1) passed (exit $$rc)"; \
	fi
endef

# test-full's lines that set their own number of processes (2 or 3) run where
# RUN_PROCS is not empty (the Windows job, a one-process build, sets
# RUN_PROCS=), and once: in the job that runs the others in one process
# (TESTRUN_PROCS unset, 0 or 1), not again in the two-process job.
RUN_PROCS = TESTRUN_PROCS=2
ifneq ($(RUN_PROCS),)
ifeq ($(filter-out 0 1,$(TESTRUN_PROCS)),)
MULTI_PROCS = yes
endif
endif

# +region_messages for the lines of make test that run in message mode, unless
# TESTOPTS has it already (make test-messages): most programs take it once.
ifeq ($(MSGMODE),)
MSGOPT = +region_messages
endif

# Lines that make test runs with +region_messages, and lines whose run with it
# make test already has, are inside ifeq ($(MSGMODE),) blocks: make
# test-messages, which CI runs in the same jobs as make test, does not run
# them again.

# make test runs every line: test-pr's, then test-full's. With TEST_TIER=pr
# (CI on a pull request, doc/internals/ci-tiers.md) it runs test-pr's only;
# with TEST_TIER unset or full, all of them. +p4 spreads owners and origins
# over PEs, and over processes when TESTRUN_PROCS=2.
ifeq ($(TEST_TIER),pr)
test: test-pr
else
test: test-full
endif

# test-pr: one or two lines for each kind of region, owner and origin, each
# hold at a step, and each class of refusal, about a quarter of make test's
# time (the three never-ending holds wait 20 s each; one is kept).
#   region_basic +p4 all      every basic pattern: regions of own and alloc
#                             memory, counters, gets, group and chare origins
#   region_basic +p2 done, get with +counter_table, direct and with
#                             +region_messages: every .done counter is given
#                             back (DONE_TABLE, GET_TABLE)
#   region_teardown +p4 all   destroy(cb) with work pending, deleted owners
#                             and origins, arrays destroyed whole, .local
#   region_sdag +p4 all       SDAG, [threaded] and prioritized actions; group,
#                             nodegroup and main-chare owners (owners mode:
#                             the nodegroup destroy count fixed in #4420)
#   region_qd, region_bound +p4 all   quiescence; bound arrays
#   region_bound bound_step   a bound pair migrating at a step
#   region_arraygone +p4 all  arrays destroyed during a region's teardown,
#                             each mode ending in quiescence (#4399)
#   region_migrate -d         a forwarded expedited message
#   region_migrate origin_sync owner_sync, and owner_sync -anylb with
#                             GreedyRefineCentralLB, DiffusionLB and TreeLB
#                             (tree3-cutoff.json: subtree steps): origins and
#                             owners migrating at RotateLB steps and at a
#                             balancer that need not move every element; every
#                             step resumes on all PEs together (DiffusionLB's
#                             on its move ledger)
#   region_migrate late_target   a target made for another object after both
#                             called AtSync, its owner moving at the step
#   region_contents +p4 all   which alloc regions' contents a migration carries
#   region_holds queued -exact, inflight, halo: the three step holds;
#                             halo -nocounter -get -deferred: a count reply
#                             waiting for a get (#4470); each get checked at
#                             its .done, the owner's piece rewritten only after
#                             its getter's signal (Q219)
#   region_ready -split, -element   whenReady across steps, a round partly
#                             filled at the step, an array origin
#   region_device +p4, -step, -live   device regions under the mock device
#                             operations; their contents across steps (-live
#                             also with +region_messages)
#   region_basic, region_migrate, region_bound bound_absent with
#                             +region_messages: message mode in the PR tier
#   region_msgdestroy         +region_messages: a counter and its region
#                             destroyed in either order, and a destroy with
#                             messages in flight after an origin's array was
#                             destroyed; a destroy after an origin deleted
#                             with its messages in flight, before and after
#                             the owner migrates; an origin array destroyed
#                             after its messages were applied, whose balance
#                             goes, the owner then migrating twice (-device:
#                             applied after it, at device copies' end); with two
#                             processes, an origin array destroyed with its
#                             messages in flight while the owner migrates
#   region_sdag priority, region_async -reinsert with +region_messages:
#                             puts at their action's priority, a put to a
#                             re-inserted owner; region_async -local-get-msgs:
#                             a counter's destroy waits for a .local get when
#                             messages were applied to the counter; the
#                             refusal of M120 (a get that cannot be answered);
#                             a device source or destination through a host
#                             region (error-checking builds)
#   region_errors migrate_owner_device, region_async -device, -nostop
#                             -device, -gate (owner, ownerget, origin,
#                             origin-done, get, delete, streamorder,
#                             origin-gone) and -async-held, region_bound
#                             bound_owner_absent_device and
#                             bound_absent_device: device regions of array
#                             elements under +region_messages, an owner of one
#                             migrating mid-round or at a step it keeps
#                             computing through (M42; -gate nostop: an origin's
#                             migration at such a step held for its device
#                             put's copy; -gate destroy-step: a destroy in
#                             progress at a step, waiting for a device copy,
#                             aborts with its own text), each hold on its device
#                             copies (the test gate), a put's wait for its
#                             stream, M123's abort for an origin array
#                             destroyed early, M122's refusal and the cases it
#                             must let pass; and a group's device region
#                             staying direct (migrate_origin_group_device)
#   region_device -simple -live   a simple-form device region
#                             (CkRegion(buf, bytes, CkMem::Device, dev, cb)),
#                             puts with and without a stream, its owner
#                             migrating at each step
#   region_pairs +p2 all      a counter's destroy completes after its
#                             regions' when the owner migrated after its
#                             origins' array was destroyed; -device: the
#                             region is a device region (mock device)
#   region_safepoint +p2      (+region_messages) an owner of a device region
#                             that did not join the step leaves from its own
#                             ReadyMigrate(true) (M122): its migration parked
#                             at the order, by a posted migration (-posted),
#                             after a hold (-hold), or held after it left
#                             (-hold-after)
#   refusals: a target used by another origin, a chare origin named by
#     ckNew, migration outside a step, a region made in ckAboutToMigrate, a
#     nodegroup origin, every use after a checkpoint restart (and a new setup
#     after it), transfers past a piece, a missing counter, use after and a
#     second destroy, an early re-arm, .local with .done, a pup that drops or
#     does not reopen a region, ReadyMigrate(false), an action pending at the
#     pack, destroy and delete at arrival, a bound partner absent, a held
#     arrival that never ends, deleted holders of targets, a region and a
#     counter-only owner under
#     +LBNoSyncResume (P62); and the modes that must pass at a step
#     (partly_filled, held_owner_gone).
test-pr: all
ifeq ($(MSGMODE),)
	$(call run, ./region_basic +p4 all )
	TESTRUN_PROCS=1 $(call run, ./region_basic +p2 done -r $(DONE_ROUNDS) +counter_table $(DONE_TABLE) )
	TESTRUN_PROCS=1 $(call run, ./region_basic +p2 done -r $(DONE_ROUNDS) +counter_table $(DONE_TABLE) $(MSGOPT) )
	TESTRUN_PROCS=1 $(call run, ./region_basic +p2 get -r $(GET_ROUNDS) +counter_table $(GET_TABLE) )
	TESTRUN_PROCS=1 $(call run, ./region_basic +p2 get -r $(GET_ROUNDS) +counter_table $(GET_TABLE) $(MSGOPT) )
endif
	$(call run, ./region_teardown +p4 all )
	$(call run, ./region_sdag +p4 all )
	$(call run, ./region_qd +p4 all )
	$(call run, ./region_bound +p4 all )
	$(call run, ./region_bound +p4 bound_step $(STEP) )
	$(call run, ./region_arraygone +p4 all )
	$(call run, ./region_migrate +p4 -d 400 )
ifeq ($(MSGMODE),)
	$(call run, ./region_migrate +p4 origin_sync owner_sync $(STEP) )
endif
	$(call run, ./region_migrate +p4 owner_sync -anylb -cells 12 +balancer GreedyRefineCentralLB )
	$(call run, ./region_migrate +p4 owner_sync -anylb -cells 12 +balancer DiffusionLB )
	$(call run, ./region_migrate +p4 owner_sync -anylb -cells 12 +balancer TreeLB +TreeLBFile tree3-cutoff.json )
	$(call run, ./region_migrate +p2 late_target $(STEP) )
	$(call expect_abort,region_migrate,owner_sync,CkRegion: $(NOSYNC_MSG),$(STEP) +LBNoSyncResume)
	@TESTRUN_PROCS=1 $(call run, ./region_migrate +p2 -flip 2 $(STEP) +LBNoSyncResume ) > abort-flip.out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then \
	  cat abort-flip.out; echo "region_migrate -flip 2: expected a nonzero exit"; exit 1; \
	elif ! grep "CkCounter: $(NOSYNC_MSG)" abort-flip.out > /dev/null; then \
	  cat abort-flip.out; echo "region_migrate -flip 2: abort message missing"; exit 1; \
	else \
	  echo "region_migrate -flip 2 passed (exit $$rc)"; \
	fi
	$(call run, ./region_contents +p4 all $(STEP) )
	$(call run, ./region_holds +p4 queued -exact $(STEP) )
	$(call run, ./region_holds +p4 inflight -mayhold -delay 500 $(STEP) )
	$(call run, ./region_holds +p4 halo -mayhold -delay 500 +nordma $(STEP) )
	$(call run, ./region_holds +p4 halo -nocounter -get -deferred -delay 0 +nordma $(STEP) )
	$(call run, ./region_ready +p4 -split $(STEP) )
	$(call run, ./region_ready +p4 -element $(STEP) )
	$(call run, ./region_device +p4 )
	$(call run, ./region_device +p4 -step $(STEP) )
	$(call run, ./region_device +p4 -simple -live $(STEP) )
ifeq ($(MSGMODE),)
	$(call run, ./region_device +p4 -live $(STEP) )
	$(call run, ./region_async +p4 -delete +region_messages )
	$(call run, ./region_basic +p4 all $(MSGOPT) )
	$(call run, ./region_migrate +p4 origin_sync owner_sync $(STEP) $(MSGOPT) )
	TESTRUN_PROCS=1 $(call run, ./region_bound +p2 bound_absent $(STEP) $(MSGOPT) )
	TESTRUN_PROCS=1 $(call run, ./region_msgdestroy +p2 counter_first -fifo +region_messages )
	TESTRUN_PROCS=1 $(call run, ./region_msgdestroy +p2 region_first -fifo +region_messages )
	TESTRUN_PROCS=1 $(call run, ./region_msgdestroy +p3 counter_first_migrated -fifo +region_messages )
	TESTRUN_PROCS=1 $(call run, ./region_msgdestroy +p3 origins_gone_migrated -fifo +region_messages )
	TESTRUN_PROCS=1 $(call run, ./region_msgdestroy +p4 lost_count -fifo +region_messages )
	TESTRUN_PROCS=1 $(call run, ./region_msgdestroy +p2 origin_deleted -fifo +region_messages )
	TESTRUN_PROCS=1 $(call run, ./region_msgdestroy +p3 origin_deleted_migrated -fifo +region_messages )
	TESTRUN_PROCS=1 $(call run, ./region_msgdestroy +p3 origin_deleted_applied -fifo +region_messages )
	$(call run, ./region_sdag +p4 priority $(MSGOPT) )
	$(call run, ./region_async +p2 -reinsert +region_messages )
	TESTRUN_PROCS=1 $(call run, ./region_async +p4 -local-get-msgs +region_messages )
	$(call expect_abort,region_async,-delete-get,deleted before the get reached it (+region_messages) \[combo M120\],+region_messages)
	$(call expect_abort,region_async,-destroy-get,whose array was destroyed before the get completed (+region_messages) \[combo M120\],+region_messages)
	$(call expect_abort,region_async,-reinsert-get,$(REINSERT_GET_MSG),+region_messages)
	$(call expect_abort,region_async,-gone-get,whose array is destroyed where the get is issued (+region_messages) \[combo M120\],+region_messages)
ifeq ($(GPU_BUILD),)
	TESTRUN_PROCS=1 $(call run, ./region_errors +p2 migrate_owner_device $(MSGOPT) )
	$(call expect_abort,region_errors,migrate_origin_group_device,$(GROUP_DIRECT_MSG),$(MSGOPT))
	$(call run, ./region_device +p4 -live $(STEP) +region_messages )
	$(call run, ./region_async +p4 -device +region_messages )
	$(call run, ./region_async +p4 -nostop -device +balancer RotateLB +region_messages )
	TESTRUN_PROCS=1 $(call run, ./region_async +p2 -gate owner +region_messages )
	TESTRUN_PROCS=1 $(call run, ./region_async +p2 -gate origin +region_messages )
	TESTRUN_PROCS=1 $(call run, ./region_async +p2 -gate get +region_messages )
	TESTRUN_PROCS=1 $(call run, ./region_async +p2 -gate delete +region_messages )
	TESTRUN_PROCS=1 $(call run, ./region_async +p2 -gate ownerget +region_messages )
	TESTRUN_PROCS=1 $(call run, ./region_async +p2 -gate origin-done +region_messages )
	TESTRUN_PROCS=1 $(call run, ./region_async +p2 -gate streamorder +region_messages )
	$(call run, ./region_async +p4 -gate streamorder +region_messages )
	TESTRUN_PROCS=1 $(call run, ./region_async +p2 -gate nostop +balancer RotateLB +region_messages )
	$(call expect_abort,region_async,-gate=destroy-step,$(DESTROY_STEP_MSG),$(STEP) +region_messages)
	TESTRUN_PROCS=1 $(call run, ./region_msgdestroy +p3 origin_deleted_applied -device -fifo +region_messages )
	$(call expect_abort,region_async,-gate=origin-gone,$(ORIGIN_GONE_MSG),+region_messages)
	$(call expect_abort,region_bound,bound_owner_absent_device,$(UNJOINED_DEVICE_MSG),$(STEP) $(MSGOPT))
	TESTRUN_PROCS=1 $(call run, ./region_bound +p2 bound_absent_device $(STEP) $(MSGOPT) )
	TESTRUN_PROCS=1 $(call run, ./region_async +p2 -async-held +balancer GreedyCentralLB +region_messages )
ifneq ($(MULTI_PROCS),)
	TESTRUN_PROCS=1 $(call run, ./region_async +p2 -async-held -late +balancer GreedyCentralLB +region_messages )
	TESTRUN_PROCS=1 $(call run, ./region_async +p2 -gate origin-after +region_messages )
	$(call expect_abort,region_async,-gate=origin-gone-get,$(ORIGIN_GONE_MSG),+region_messages)
	$(call expect_abort,region_async,-gate=self-gone,$(ORIGIN_GONE_MSG),+region_messages)
	TESTRUN_PROCS=1 $(call run, ./region_safepoint +p2 $(STEP) $(MSGOPT) )
	TESTRUN_PROCS=1 $(call run, ./region_safepoint +p2 -posted $(STEP) +LBAsync $(MSGOPT) )
	TESTRUN_PROCS=1 $(call run, ./region_safepoint +p2 -hold $(STEP) $(MSGOPT) )
	TESTRUN_PROCS=1 $(call run, ./region_safepoint +p2 -hold-after $(STEP) $(MSGOPT) )
ifeq ($(MSGMODE),)
	$(call expect_abort,region_bound,bound_owner_absent_device,$(REMEDY_M122_MSG),$(STEP) +LBAsync)
endif
endif
	$(call expect_abort,region_errors,msg_device_src,$(MSG_DEVICE_PTR_MSG),$(MSGOPT))
	$(call expect_abort,region_errors,msg_device_dst,$(MSG_DEVICE_PTR_MSG),$(MSGOPT))
endif
ifneq ($(MULTI_PROCS),)
	TESTRUN_PROCS=2 $(call run, ./region_msgdestroy +p4 array_gone_migrated +region_messages )
endif
	$(call expect_abort,region_errors,destroy_in_pup_migrateme,CkCounter::destroy: .*$(MSG_PUP_ARRIVING_MSG),$(MSGOPT))
endif
	$(call run, ./region_pairs +p2 all $(STEP) )
	$(call run, ./region_pairs +p2 all -device $(STEP) )
	$(call expect_abort,region_basic,wrong_origin,$(ORIGIN_MSG))
	$(call expect_abort,region_basic,chare_cknew,$(CHARE_MSG))
ifeq ($(MSGMODE),)
	$(call expect_abort,region_teardown,migrate_resumed,$(MIGRATE_MSG))
	$(call expect_abort,region_teardown,about_migrate,$(ABOUT_MSG))
else
	TESTRUN_PROCS=1 $(call run, ./region_teardown +p2 migrate_resumed )
	TESTRUN_PROCS=1 $(call run, ./region_teardown +p2 about_migrate )
endif
	$(call expect_abort,region_sdag,ng_origin,$(NG_ORIGIN_MSG))
	-rm -rf region_ckpt.log
	TESTRUN_PROCS=1 $(call run, ./region_ckpt +p2 write )
	$(call expect_restart_abort,use_target)
	$(call expect_restart_abort,use_region)
	$(call expect_restart_abort,use_counter)
	$(call expect_restart_abort,send_target)
	$(call expect_restart_abort,send_target_new)
	$(call expect_restart_abort,migrate_target)
	-rm -rf region_ckpt.log region_ckpt_teardown.log
	TESTRUN_PROCS=1 $(call run, ./region_ckpt +p2 write teardown )
	TESTRUN_PROCS=1 $(call run, ./region_ckpt +p2 +restart region_ckpt_teardown.log setup_again )
	-rm -rf region_ckpt_teardown.log
	$(call expect_abort,region_errors,past_piece,do not fit in the target's piece)
	$(call expect_abort,region_errors,get_past,do not fit in the target's piece)
	$(call expect_abort,region_errors,no_counter,with no counter)
	$(call expect_abort,region_errors,after_destroy,destroyed its region or counter)
	$(call expect_abort,region_errors,rearm_early,re-armed before the round's action started)
	$(call expect_abort,region_errors,destroy_twice,is destroyed)
	$(call expect_abort,region_errors,local_and_done,give .local or .done)
	$(call expect_abort,region_errors,not_pupped,did not arrive; pup every CkRegion,$(STEP))
	$(call expect_abort,region_errors,not_reopened,$(REOPEN_MSG),$(STEP))
	TESTRUN_PROCS=1 $(call run, ./region_errors +p2 partly_filled $(STEP) )
ifeq ($(MSGMODE),)
	$(call expect_abort,region_errors,ready_migrate_off,$(READY_OFF_MSG),$(STEP))
else
	@echo "region_errors ready_migrate_off skipped under +region_messages: Q63 protects the count request"
endif
	$(call expect_abort,region_errors,action_pending,has fired and its action has not started,$(STEP))
ifeq ($(MSGMODE),)
	$(call expect_abort,region_errors,destroy_justmigrated,$(ARRIVING_MSG),$(STEP))
else
	@echo "region_errors destroy_justmigrated skipped under +region_messages: Q36 protects the access update"
endif
	$(call expect_abort,region_errors,destroy_in_pup,CkCounter::destroy: .*$(PUP_ARRIVING_MSG),$(STEP))
ifeq ($(MSGMODE),)
	$(call expect_abort,region_errors,delete_justmigrated,$(DELETE_ARRIVING_MSG),$(STEP))
else
	@echo "region_errors delete_justmigrated skipped under +region_messages: Q41 protects the access update"
endif
ifeq ($(MSGMODE),)
	TESTRUN_PROCS=1 $(call run, ./region_errors +p2 held_owner_gone $(STEP) +persistent_test_no_count_hold )
else
	@echo "region_errors held_owner_gone skipped under +region_messages: no arrival is held"
endif
ifeq ($(MSGMODE),)
	$(call expect_abort,region_bound,bound_absent,$(BOUND_ABSENT_MSG),$(STEP))
endif
ifeq ($(MSGMODE),)
	$(call expect_abort,region_bound,bound_owner_absent,$(MIGRATE_MSG),$(STEP))
else
	TESTRUN_PROCS=1 $(call run, ./region_bound +p2 bound_owner_absent $(STEP) )
endif
ifeq ($(MSGMODE),)
	$(call expect_abort,region_errors,never_inserted,$(NEVER_INSERTED_MSG),$(STEP))
else
	@echo "region_errors never_inserted skipped under +region_messages: no count request or access update"
endif
ifeq ($(MSGMODE),)
	$(call expect_abort,region_errors,migrate_owner,$(MIGRATE_MSG))
else
	TESTRUN_PROCS=1 $(call run, ./region_errors +p2 migrate_owner )
endif
	$(call expect_abort,region_errors,deleted_used,$(DELETED_MSG))
	$(call expect_abort,region_errors,deleted_unused,$(DELETED_HOME_MSG))

# The lines test-pr leaves out; test-pr runs first.
test-full: test-pr
	$(call run, ./region_basic +p1 all )
	$(call run, ./region_basic +p2 all -lbcheck +balancer GreedyLB +LBCommOn )
	$(call run, ./region_teardown +p1 all )
	$(call run, ./region_teardown +p4 uncounted +region_test_completion_delay 20000 )
	$(call run, ./region_teardown +p4 gets +region_test_completion_delay 20000 )
	$(call run, ./region_teardown +p4 resync +balancer RotateLB )
	$(call run, ./region_teardown +p4 local )
	$(call run, ./region_sdag +p1 all )
	$(call run, ./region_qd +p1 all )
	$(call run, ./region_bound +p2 all )
	$(call run, ./region_bound +p2 bound_step $(STEP) )
	$(call run, ./region_bound +p4 bound_array_gone $(STEP) )
	$(call run, ./region_arraygone +p2 owner_gone +balancer GreedyLB +LBCommOn )
	$(call run, ./region_teardown +p4 gets +region_test_registration_delay 500 )
	$(call run, ./region_migrate +p4 -d 400 -unordered +randomized_msgq )
	$(call run, ./region_migrate +p1 origin_sync owner_sync $(STEP) )
	$(call run, ./region_migrate +p4 origin_sync owner_sync $(STEP) +randomized_msgq )
	$(call run, ./region_migrate +p4 origin_sync owner_sync $(STEP) +LBSyncResume )
	$(call run, ./region_migrate +p6 origin_sync owner_sync $(STEP) )
	$(call run, ./region_migrate +p4 -flip 2 $(STEP) )
	$(call run, ./region_migrate +p4 late_target $(STEP) +randomized_msgq )
	$(call run, ./region_migrate +p4 -flip 2 +balancer GreedyRefineCentralLB )
	$(call run, ./region_migrate +p4 -flip 2 +balancer DistributedLB )
	$(call run, ./region_migrate +p4 owner_sync -anylb -cells 12 +balancer GreedyRefineCentralLB +randomized_msgq )
	$(call run, ./region_migrate +p4 owner_sync -anylb -cells 12 +balancer DistributedLB )
	$(call run, ./region_migrate +p4 owner_sync -anylb -cells 12 -r 40 $(STEP) +MetaLB )
	$(call run, ./region_migrate +p4 owner_sync -anylb -cells 12 +balancer TreeLB +TreeLBFile tree3.json )
	CHARM_PERSISTENT_STATS=1 $(call run, ./region_migrate +p4 -measure -migs 6 -every 3 $(STEP) )
	$(call run, ./region_contents +p1 all $(STEP) )
	$(call run, ./region_contents +p4 all $(STEP) +randomized_msgq )
	$(call run, ./region_contents +p6 all $(STEP) )
	$(call run, ./region_holds +p4 queued -mayhold $(STEP) +randomized_msgq )
	$(call run, ./region_holds +p4 queued -anylb +balancer GreedyRefineCentralLB )
	$(call run, ./region_holds +p4 inflight -anylb -mayhold -delay 500 +balancer GreedyRefineCentralLB )
	$(call run, ./region_holds +p4 inflight -anylb -mayhold -delay 500 +balancer TreeLB +TreeLBFile tree3.json )
	$(call run, ./region_holds +p4 queued -anylb +balancer TreeLB +TreeLBFile tree3.json )
	$(call run, ./region_holds +p4 queued -anylb -r 40 $(STEP) +MetaLB )
	$(call run, ./region_holds +p4 queued -anylb -mayhold -spinms 200 -n 12 +balancer DistributedLB )
	$(call run, ./region_holds +p4 halo -mayhold -delay 500 $(STEP) )
	$(call run, ./region_holds +p4 halo -mayhold -delay 500 +nordma $(STEP) +randomized_msgq )
	$(call run, ./region_holds +p4 halo -anylb -mayhold -delay 500 +nordma +balancer GreedyRefineCentralLB )
	$(call run, ./region_holds +p4 halo -nocounter -delay 500 +nordma $(STEP) )
	$(call run, ./region_holds +p4 halo -nocounter -delay 0 +nordma $(STEP) )
	$(call run, ./region_holds +p4 halo -nocounter -get -delay 0 $(STEP) )
	$(call run, ./region_holds +p4 halo -nocounter -delay 0 +nordma $(STEP) +randomized_msgq )
	$(call run, ./region_holds +p4 halo -nocounter -get -delay 0 $(STEP) +randomized_msgq )
	$(call run, ./region_holds +p4 halo -nocounter -anylb -delay 500 +nordma +balancer GreedyRefineCentralLB )
	$(call run, ./region_holds +p4 halo -nocounter -anylb -delay 0 -r 12 $(STEP) +MetaLB )
	$(call run, ./region_holds +p4 halo -nocounter -get -anylb -delay 0 +balancer GreedyRefineCentralLB )
	$(call run, ./region_holds +p4 halo -origins 2 -delay 500 +nordma $(STEP) )
	$(call run, ./region_holds +p4 halo -nocounter -origins 2 -delay 500 +nordma $(STEP) )
	$(call run, ./region_holds +p4 halo -prior -delay 500 +nordma $(STEP) )
	$(call run, ./region_ready +p4 $(STEP) )
	$(call run, ./region_ready +p4 $(STEP) +randomized_msgq )
	$(call run, ./region_ready +p4 -split $(STEP) +randomized_msgq )
	$(call run, ./region_ready +p4 -late $(STEP) )
	$(call run, ./region_ready +p4 -chare $(STEP) )
	$(call run, ./region_ready +p4 -split -chare $(STEP) )
	$(call run, ./region_ready +p4 -split -element $(STEP) +randomized_msgq )
	$(call run, ./region_device +p1 )
	$(call run, ./region_device +p4 +randomized_msgq )
	$(call run, ./region_device +p2 -step $(STEP) )
	$(call run, ./region_device +p2 -live $(STEP) )
	$(call run, ./region_device +p4 -live $(STEP) +randomized_msgq )
	$(call run, ./region_device +p4 -elems 4 -live $(STEP) )
	$(call run, ./region_device +p1 -simple )
	$(call run, ./region_device +p4 -simple -step $(STEP) +randomized_msgq )
ifeq ($(MSGMODE),)
	$(call run, ./region_async +p2 +region_messages )
	$(call run, ./region_async +p4 -n 3 -r 9 +region_messages )
	$(call run, ./region_async +p4 -prio +randomized_msgq +region_messages )
	$(call run, ./region_async +p4 -lbasync +LBAsync +balancer RotateLB +region_messages )
	$(call run, ./region_async +p4 -nostop +balancer RotateLB +region_messages )
	TESTRUN_PROCS=1 $(call run, ./region_msgdestroy +p2 counter_first +region_messages +randomized_msgq )
	TESTRUN_PROCS=1 $(call run, ./region_msgdestroy +p2 region_first +region_messages +randomized_msgq )
	TESTRUN_PROCS=1 $(call run, ./region_msgdestroy +p3 counter_first_migrated +region_messages +randomized_msgq )
	TESTRUN_PROCS=1 $(call run, ./region_msgdestroy +p3 origins_gone_migrated +region_messages +randomized_msgq )
	TESTRUN_PROCS=1 $(call run, ./region_msgdestroy +p4 lost_count +region_messages +randomized_msgq )
	TESTRUN_PROCS=1 $(call run, ./region_msgdestroy +p2 origin_deleted +region_messages +randomized_msgq )
	TESTRUN_PROCS=1 $(call run, ./region_msgdestroy +p3 origin_deleted_migrated +region_messages +randomized_msgq )
	TESTRUN_PROCS=1 $(call run, ./region_msgdestroy +p3 origin_deleted_applied +region_messages +randomized_msgq )
	TESTRUN_PROCS=1 $(call run, ./region_async +p4 -delete-origin-get +region_messages )
	TESTRUN_PROCS=1 $(call run, ./region_async +p4 -delete-origin-get-local +region_messages )
	TESTRUN_PROCS=1 $(call run, ./region_async +p4 -local-get-msgs +region_messages +randomized_msgq )
ifeq ($(GPU_BUILD),)
	$(call run, ./region_async +p2 -device +region_messages )
	$(call run, ./region_async +p4 -n 3 -r 9 -device +region_messages )
	$(call run, ./region_async +p4 -prio -device +randomized_msgq +region_messages )
	$(call run, ./region_async +p4 -lbasync -device +LBAsync +balancer RotateLB +region_messages )
	$(call expect_abort,region_bound,bound_owner_absent_device,$(UNJOINED_DEVICE_MSG),$(STEP) +LBAsync $(MSGOPT))
endif
	$(call expect_abort,region_errors,msg_too_big,$(SIZE_MSG),+region_messages)
	$(call expect_abort,region_errors,msg_too_big_get,$(SIZE_MSG),+region_messages)
endif
	$(call run, ./region_pairs +p4 all $(STEP) )
	$(call run, ./region_pairs +p4 all -unordered $(STEP) +randomized_msgq )
ifneq ($(MULTI_PROCS),)
ifeq ($(MSGMODE),)
	TESTRUN_PROCS=2 $(call run, ./region_msgdestroy +p4 array_gone_migrated +region_messages +randomized_msgq )
	TESTRUN_PROCS=2 $(call run, ./region_msgdestroy +p6 detach_gone_migrated +region_messages )
	TESTRUN_PROCS=2 $(call run, ./region_msgdestroy +p6 detach_gone_migrated +region_messages +randomized_msgq )
	TESTRUN_PROCS=2 $(call run, ./region_msgdestroy +p6 teardown_gone_migrated +region_messages )
	TESTRUN_PROCS=2 $(call run, ./region_msgdestroy +p6 teardown_gone_migrated +region_messages +randomized_msgq )
	TESTRUN_PROCS=2 $(call run, ./region_async +p4 -prio -delete +region_messages )
	TESTRUN_PROCS=3 $(call run, ./region_async +p3 -n 4 +region_messages )
ifeq ($(GPU_BUILD),)
	TESTRUN_PROCS=3 $(call run, ./region_async +p3 -n 4 -device +region_messages )
endif
endif
	TESTRUN_PROCS=2 $(call run, ./region_device +p4 -live procs=2 $(STEP) )
	TESTRUN_PROCS=2 $(call run, ./region_device +p4 -simple -live procs=2 $(STEP) )
	TESTRUN_PROCS=3 $(call run, ./region_device +p3 -elems 3 -live procs=3 $(STEP) )
ifeq ($(MSGMODE),)
	TESTRUN_PROCS=3 $(call run, ./region_device +p6 -elems 5 -step procs=3 expect=network $(STEP) )
else
	TESTRUN_PROCS=3 $(call run, ./region_device +p6 -elems 5 -step procs=3 $(STEP) )
endif
	$(call device_path,ipc,+ipc,copies through a CUDA or HIP IPC mapping)
	$(call device_path,network,,travels as a put with signal into device memory)
	$(call device_path,staged,+nordma,is staged through host memory)
endif
	$(call expect_abort,region_basic,wrong_group,$(ORIGIN_MSG))
	$(call expect_abort,region_basic,wrong_chare,$(ORIGIN_MSG))
	$(call expect_abort,region_sdag,ng_wrong_pe,$(NG_PE_MSG))
	$(call expect_abort,region_errors,past_offset,do not fit in the target's piece)
	$(call expect_abort,region_errors,no_region,with no region)
	$(call expect_abort,region_errors,two_objects,must belong to one object)
	$(call expect_abort,region_errors,rearm_auto,re-arms itself)
	$(call expect_abort,region_errors,destroyed_use,is destroyed)
ifeq ($(GPU_BUILD),)
	$(call expect_abort,region_errors,device,device regions need a CUDA or HIP build \[combo P34\])
	$(call expect_abort,region_errors,device_no_device,an owner of a device region migrates only to PEs with a device.*\[combo P36\]: map and balance,$(STEP))
	$(call expect_abort,region_errors,device_inflight,2 of its transfers are in flight when it is packed,$(STEP))
ifneq ($(MSGMODE),)
	@echo "region_errors device_noreg skipped under +region_messages: an array element's device regions are reached by messages, and no device memory is registered with the network for them"
endif
ifneq ($(MULTI_PROCS),)
	$(call expect_abort2,region_errors,stream_host_remote,$(STREAM_HOST_MSG))
ifeq ($(MSGMODE),)
	$(call expect_abort2,region_errors,device_noreg,the device transfer cannot be carried \[combo P37\]; see the notice above)
	@grep "cannot be registered with the network: the device operations. allocationId failed" abort-device_noreg.out > /dev/null || \
	  { cat abort-device_noreg.out; echo "region_errors device_noreg: reconverse's notice missing"; exit 1; }
endif
endif
else
	@echo "region_errors device, device_no_device, device_inflight, stream_host_remote, device_noreg skipped (a CUDA or HIP build)"
endif
	$(call expect_abort,region_errors,not_simple,only for a region made with a callback)
	$(call expect_abort,region_errors,bad_action,must take no parameters)
	$(call expect_abort,region_errors,wrong_object,called outside the owner object)
	$(call expect_abort,region_errors,value_destroyed,CkCounter::value: the counter of)
	$(call expect_abort,region_errors,after_owner_array,destroyed its region or counter)
	$(call expect_abort,region_errors,helper_pe,run on the origin object's own PE thread)
	$(call expect_abort,region_errors,reopen_twice,is not waiting for a buffer,$(STEP))
	$(call expect_abort,region_errors,destroy_about,a destroy is in progress,$(STEP))
ifeq ($(MSGMODE),)
	$(call expect_abort,region_errors,not_ready_put,$(NOT_READY_MSG),$(STEP))
else
	@echo "region_errors not_ready_put skipped under +region_messages: no count request; targets are always ready"
endif
ifeq ($(MSGMODE),)
	$(call expect_abort,region_errors,release_justmigrated,$(ARRIVING_MSG),$(STEP))
else
	@echo "region_errors release_justmigrated skipped under +region_messages: Q36 protects the access update"
endif
	$(call expect_abort,region_errors,release_in_pup,CkCounter (its handle released: assigned over or destroyed): .*$(PUP_ARRIVING_MSG),$(STEP))
	TESTRUN_PROCS=1 $(call run, ./region_errors +p2 destroy_resumed $(STEP) )
ifeq ($(MSGMODE),)
	TESTRUN_PROCS=1 $(call run, ./region_errors +p3 delete_array_justmigrated $(STEP) )
else
	@echo "region_errors delete_array_justmigrated skipped under +region_messages: no arrival is held"
endif
ifeq ($(MSGMODE),)
	$(call expect_abort,region_errors,deferred_never_acked,$(DEFERRED_NEVER_MSG),$(STEP) +persistent_test_no_count_hold)
else
	@echo "region_errors deferred_never_acked skipped under +region_messages: no access update is acknowledged"
endif
ifeq ($(MSGMODE),)
	TESTRUN_PROCS=1 $(call run, ./region_errors +p2 held_origin_gone $(STEP) +persistent_test_no_count_hold )
else
	@echo "region_errors held_origin_gone skipped under +region_messages: no arrival is held"
endif
ifeq ($(MSGMODE),)
	$(call expect_abort,region_bound,bound_async,$(BOUND_ABSENT_MSG),$(STEP))
	$(call expect_abort,region_bound,bound_async_rev,$(BOUND_ABSENT_MSG),$(STEP))
else
	@echo "region_bound bound_async, bound_async_rev skipped under +region_messages: the pair may migrate, and TreeLB refuses the arrival of an element that joined with AtSync(0)"
endif
ifeq ($(MSGMODE),)
	$(call expect_abort,region_errors,never_inserted,$(NEVER_ACKED_MSG),$(STEP) +persistent_test_no_count_hold)
else
	@echo "region_errors never_inserted skipped under +region_messages: no count request or access update"
endif
ifeq ($(MSGMODE),)
	$(call expect_abort,region_errors,migrate_origin,$(MIGRATE_MSG))
	$(call expect_abort,region_errors,atsync_async,$(MIGRATE_MSG),$(STEP))
else
	TESTRUN_PROCS=1 $(call run, ./region_errors +p2 migrate_origin )
	$(call expect_abort,region_errors,migrate_origin_group,$(GROUP_DIRECT_MSG))
	@echo "region_errors atsync_async skipped under +region_messages: element 0 may migrate, and TreeLB refuses the arrival of an element that joined with AtSyncStart(0)"
endif
	$(call expect_abort,region_errors,deleted_kept,$(DELETED_MSG))
	$(call expect_abort,region_errors,deleted_unused_hashed,$(DELETED_HOME_MSG))
ifneq ($(filter-out 0 1,$(TESTRUN_PROCS)),)
	$(call expect_inflight)
endif

testp: all
	$(call run, ./region_basic +p$(P) all )
	$(call run, ./region_teardown +p$(P) all )
	$(call run, ./region_sdag +p$(P) all )
	$(call run, ./region_qd +p$(P) all )
	$(call run, ./region_bound +p$(P) all )
	$(call run, ./region_arraygone +p$(P) all )
	$(call run, ./region_migrate +p$(P) -d 400 origin_sync owner_sync $(STEP) )
	$(call run, ./region_contents +p$(P) all $(STEP) )
	$(call run, ./region_device +p$(P) )

# An origin's transfer in flight when the step packs it: two processes (in
# one, a get completes in CkGet). Part of test when TESTRUN_PROCS is 2 or more.
define expect_inflight
	@TESTRUN_PROCS=2 $(call run, ./region_errors +p2 inflight $(STEP) ) > abort-inflight.out 2>&1; rc=$$?; \
	if [ $$rc -ne 0 ] && grep "transfers are in flight" abort-inflight.out > /dev/null; then \
	  echo "region_errors inflight passed (exit $$rc)"; else cat abort-inflight.out; echo "region_errors inflight: no abort"; exit 1; fi
endef

test-inflight: region_errors
	$(call expect_inflight)

HALO_MSG = is packed in round [0-9]* before its action ran

# Holds that depend on timing, in two processes: a put still in flight at the
# step (inflight), and an owner's contribution in flight with nothing of its
# round landed (halo; with the wait for it turned off, the owner is packed
# before its round completes).
# Not part of test: whether a hold is raised depends on the transport's speed.
test-holds-timing: region_holds
	TESTRUN_PROCS=2 $(call run, ./region_holds +p4 inflight -delay 500 $(STEP) )
	TESTRUN_PROCS=2 $(call run, ./region_holds +p4 halo -delay 500 +nordma $(STEP) )
	@TESTRUN_PROCS=2 $(call run, ./region_holds +p4 halo -delay 500 -watchdog 30 +nordma $(STEP) \
	  +persistent_test_no_count_hold ) > abort-halo.out 2>&1; rc=$$?; \
	if [ $$rc -ne 0 ] && grep "$(HALO_MSG)" abort-halo.out > /dev/null; then \
	  echo "region_holds halo without the wait passed (exit $$rc)"; else cat abort-halo.out; \
	  echo "region_holds halo without the wait: no abort"; exit 1; fi

# make test-messages: every line of make test again with +region_messages
# (doc/internals/persistent-family.md, Message mode), except those that make
# test runs with it already: the targets of array elements' host regions and
# counters go by messages; device regions and the regions of groups,
# nodegroups and chares stay direct. The refusals of a migration outside a
# step that the mode lifts (P3, M24, M40) become passes, each checking its
# result; MSGMODE says which lines change.
test-messages:
	$(MAKE) test MSGMODE=1 TESTOPTS="$(TESTOPTS) +region_messages"

smptest: all
	$(call run, ./region_basic +p4 ++ppn 2 all )

clean:
	rm -rf *.decl.h *.def.h *.o $(PROGS) charmrun abort-*.out path-*.out region_ckpt.log region_ckpt_teardown.log
