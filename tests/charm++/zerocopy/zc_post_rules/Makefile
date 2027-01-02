-include ../../../common.mk
-include ../../../../include/conv-mach-opt.mak
CHARMC = ../../../../bin/charmc $(OPTS)

all: zc_post_rules

zc_post_rules.decl.h zc_post_rules.def.h: zc_post_rules.ci
	$(CHARMC) zc_post_rules.ci

zc_post_rules: zc_post_rules.C zc_post_rules.decl.h zc_post_rules.def.h
	$(CHARMC) -language charm++ zc_post_rules.C -o zc_post_rules -module CommonLBs

# Windows CI sets RUN_PROCS= (no multi-process runs there).
RUN_PROCS = TESTRUN_PROCS=2
STEP = +balancer RotateLB
# stale_resume -lb_*: a stay drops a balancer's move, and its destination counts
# the drop, under a CentralLB balancer (STAY_LB) and under TreeLB (STAY_TREELB).
# -lb_buffered_here joins the step with AtSync(0), which TreeLB refuses: STAY_LB only.
STAY_LB = +balancer GreedyCentralLB
STAY_TREELB = +balancer RotateLB

# $(1): a mode that must exit nonzero and print $(2); $(3): more arguments.
# One process: an abort in one process of an lcrun job may leave the other running.
define expect_abort
	@TESTRUN_PROCS=1 $(call run, ./zc_post_rules $(1) $(3) ) > abort-$(1).out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then cat abort-$(1).out; echo "$(1): expected a nonzero exit"; exit 1; \
	elif ! grep "$(2)" abort-$(1).out > /dev/null; then cat abort-$(1).out; echo "$(1): abort message missing"; exit 1; \
	else echo "zc_post_rules $(1) passed (exit $$rc)"; fi
endef

# $(1): a mode that must pass and print the warning $(2); $(3): more arguments.
define expect_warning
	@$(call run, ./zc_post_rules $(1) $(3) ) > warn-$(1).out 2>&1 || { cat warn-$(1).out; exit 1; }; \
	if ! grep "$(2)" warn-$(1).out > /dev/null; then cat warn-$(1).out; echo "$(1): warning missing"; exit 1; \
	else echo "zc_post_rules $(1) passed"; fi
endef

WAIT_MSG = has waited [0-9]* s for its buffer: tag 9 has no CkPostBuffer from that object. A migration drops
PARTIAL_MSG = (entry method recv2) has waited [0-9]* s for the buffer of tag 8 while its other buffers are being filled
HOLD_MSG = Warning: the migration of Recv([0-9]*) to PE [0-9]* has waited [0-9]* s for 1 migration hold (zero-copy post transfers to entry Recv::recv); it proceeds when they are released. Pause zero-copy messages to an element before its AtSync() or migrateMe()
WHOLE_STARTED_MSG = Destruction of the whole array of array [0-9]* element (.*) (Recv) while the transfer of a zero-copy post message to that element is in flight
ROLLBACK_MSG = Removal of array elements (in-memory checkpoint rollback) with a zero-copy post transfer to array [0-9]* element (.*) (Recv) in flight is not supported
DESTROY_MSG = ckDestroy of array [0-9]* element (0) .* while the transfer of a zero-copy post message
CHARE_DESTROY_MSG = Deletion of chare .*(Victim) (ckDestroy or delete) while the transfer of a zero-copy post message
ABOUT_MSG = started in ckAboutToMigrate, after the migration's wait for transfers in flight. Post buffers in ckJustMigrated
NOOBJ_MSG = CkPostBuffer: called with no current object (tag 3)
# a late post: $(1): the entry; $(2): the operation and its tag (the source is 1048576 bytes)
SIZE_MSG = Zero-copy post to PostSize::$(1): the buffer posted for operation $(2) is 1048575 bytes and the source is 1048576 bytes; the posted size must be at least the source size
# huge_*: $(1): the operation and, for a late post, its tag
HUGE_MSG = Zero-copy post to PostSize::recvHuge: the source of operation $(1) is 2147483656 bytes; posts of 2 GiB or more are not supported
# an inline post that wrote its length: $(1): the entry; $(2): the operation; $(3): the posted bytes
LENGTH_MSG = Zero-copy post: the post entry method changed the length parameter of PostSize::$(1), operation $(2): posted $(3) bytes, sent 1048576; set only the pointer; to post a larger buffer use CkPostBuffer with an explicit size

test: all xi-errors
	$(call run, ./zc_post_rules +p2 hold_me -start pre )
	$(call run, ./zc_post_rules +p2 hold_me -start post )
	$(call run, ./zc_post_rules +p2 hold_me -start obj )
	$(call run, ./zc_post_rules +p2 hold_me -start inline )
	$(call run, ./zc_post_rules +p2 hold_me -near )
	$(call run, ./zc_post_rules +p4 hold_lb $(STEP) )
	$(call run, ./zc_post_rules +p4 hold_lb $(STEP) +LBAsync )
	$(call run, ./zc_post_rules +p4 hold_lb $(STEP) +MetaLB )
	$(call run, ./zc_post_rules +p4 held_back )
	$(call run, ./zc_post_rules +p4 held_back -thr )
	$(call run, ./zc_post_rules +p4 stay )
	$(call run, ./zc_post_rules +p2 two_ops )
	$(call run, ./zc_post_rules +p4 two_ops -mixed )
	$(call run, ./zc_post_rules +p4 pair_pending )
	$(call run, ./zc_post_rules +p4 carry )
	$(call run, ./zc_post_rules +p2 whole_array )
	$(call run, ./zc_post_rules +p2 order )
	$(call run, ./zc_post_rules +p1 scoped )
	$(call run, ./zc_post_rules +p2 scoped_group )
	$(call run, ./zc_post_rules +p1 threaded )
	$(call run, ./zc_post_rules +p2 larger_late )
	$(call run, ./zc_post_rules +p2 larger_wrap )
	$(call run, ./zc_post_rules +p4 stale_resume )
	$(call run, ./zc_post_rules +p4 stale_resume -stay )
	$(call run, ./zc_post_rules +p4 stale_resume -early )
	$(call run, ./zc_post_rules +p4 stale_resume -buffered )
	$(call run, ./zc_post_rules +p4 stale_resume -here )
	$(call run, ./zc_post_rules +p4 stale_resume -lb_here $(STAY_LB) )
	$(call run, ./zc_post_rules +p4 stale_resume -lb_user_here $(STAY_LB) )
	$(call run, ./zc_post_rules +p4 stale_resume -lb_here $(STAY_LB) +LBNoSyncResume )
	$(call run, ./zc_post_rules +p4 stale_resume -lb_buffered_here $(STAY_LB) )
	$(call run, ./zc_post_rules +p4 stale_resume -lb_here $(STAY_TREELB) )
	$(call run, ./zc_post_rules +p4 stale_resume -lb_user_here $(STAY_TREELB) )
	$(call run, ./zc_post_rules +p4 stale_resume -lb_here $(STAY_TREELB) +LBNoSyncResume )
	-rm -rf zc_post_rules.ckpt
	$(call run, ./zc_post_rules +p2 ckpt )
	-sync
	$(call run, ./zc_post_rules +p2 +restart zc_post_rules.ckpt )
	-rm -rf zc_post_rules.ckpt
	$(call run, ./zc_post_rules +p2 ckpt_qd )
	-sync
	$(call run, ./zc_post_rules +p2 +restart zc_post_rules.ckpt )
	-rm -rf zc_post_rules.ckpt
ifeq ($(filter-out 0 1,$(TESTRUN_PROCS)),)
	# the transfers are gets between processes; -near: a copy, then a migration to the other process
	$(RUN_PROCS) $(call run, ./zc_post_rules +p4 hold_me -start obj )
	$(RUN_PROCS) $(call run, ./zc_post_rules +p4 hold_me -start inline )
	$(RUN_PROCS) $(call run, ./zc_post_rules +p4 hold_me -near )
	$(RUN_PROCS) $(call run, ./zc_post_rules +p4 hold_lb $(STEP) )
	$(RUN_PROCS) $(call run, ./zc_post_rules +p4 hold_lb $(STEP) +LBAsync )
	$(RUN_PROCS) $(call run, ./zc_post_rules +p4 hold_lb $(STEP) +MetaLB )
	$(RUN_PROCS) $(call run, ./zc_post_rules +p4 held_back )
	$(RUN_PROCS) $(call run, ./zc_post_rules +p4 held_back -thr )
	$(RUN_PROCS) $(call run, ./zc_post_rules +p4 stay )
	$(RUN_PROCS) $(call run, ./zc_post_rules +p4 two_ops )
	$(RUN_PROCS) $(call run, ./zc_post_rules +p4 two_ops -mixed )
	$(RUN_PROCS) $(call run, ./zc_post_rules +p4 pair_pending )
	$(RUN_PROCS) $(call run, ./zc_post_rules +p4 carry )
	$(RUN_PROCS) $(call run, ./zc_post_rules +p2 whole_array )
	$(RUN_PROCS) $(call run, ./zc_post_rules +p4 order )
	$(RUN_PROCS) $(call run, ./zc_post_rules +p2 larger_late )
	$(RUN_PROCS) $(call run, ./zc_post_rules +p2 larger_wrap )
endif
	$(call expect_warning,wait_warn,$(WAIT_MSG),+p2 +zc_post_warn_seconds 1)
	$(call expect_warning,partial,$(PARTIAL_MSG),+p2 +zc_post_warn_seconds 1 +migration_hold_warn_seconds 1)
	$(call expect_warning,hold_warn,$(HOLD_MSG),+p2 +migration_hold_warn_seconds 1)
	$(call expect_abort,destroy,$(DESTROY_MSG),+p2)
	$(call expect_abort,chare_destroy,$(CHARE_DESTROY_MSG),+p2)
	$(call expect_abort,chare_delete_this,$(CHARE_DESTROY_MSG),+p2)
	$(call expect_abort,about_to_migrate,$(ABOUT_MSG),+p2)
	$(call expect_abort,rollback_remove,$(ROLLBACK_MSG),+p2)
	$(call expect_abort,whole_array_started,$(WHOLE_STARTED_MSG),+p2)
	$(call expect_abort,noobj,$(NOOBJ_MSG),+p1)
	$(call expect_abort,smaller_late,$(call SIZE_MSG,recv,0 (tag 5)),+p2)
	$(call expect_abort,smaller_inline,$(call LENGTH_MSG,recv,0,1048575),+p2)
	$(call expect_abort,larger_inline,$(call LENGTH_MSG,recv,0,1048640),+p2)
	$(call expect_abort,smaller_second,$(call LENGTH_MSG,recv2,1,1048575),+p2)
	$(call expect_abort,huge_inline,$(call HUGE_MSG,0),+p2)
	$(call expect_abort,huge_late,$(call HUGE_MSG,0 (tag 5)),+p2)

# Zero-copy parameters that charmxi rejects: the first line of each file in
# xi_errors gives part of the error charmxi must print.
xi-errors:
	@for f in xi_errors/*.ci; do \
	  [ -f $$f ] || { echo "no files in xi_errors"; exit 1; }; \
	  want=$$(sed -n '1s|^// error: ||p' $$f); \
	  out=$$($(CHARMC) $$f 2>&1); \
	  if [ $$? -eq 0 ]; then echo "$$f: charmxi accepted it"; exit 1; fi; \
	  case "$$out" in \
	    *"$$want"*) echo "$$f: rejected as expected" ;; \
	    *) echo "$$f: expected \"$$want\"; charmxi printed:"; echo "$$out"; exit 1 ;; \
	  esac; \
	done

testp: all
	$(call run, ./zc_post_rules +p$(P) held_back )

smptest: all
	$(call run, ./zc_post_rules +p4 held_back )

clean:
	rm -rf *.decl.h *.def.h *.o zc_post_rules charmrun *.out zc_post_rules.ckpt
