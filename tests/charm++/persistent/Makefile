-include ../../common.mk
CHARMC = ../../../bin/charmc $(OPTS)

PROGS = region_basic region_teardown region_sdag region_qd region_errors region_gone region_ckpt region_bound \
	region_arraygone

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
	$(CHARMC) -language charm++ -o $@ region_errors.o

region_errors.decl.h: region_errors.ci
	$(CHARMC) region_errors.ci

region_errors.o: region_errors.C region_errors.decl.h
	$(CHARMC) -c region_errors.C

region_gone: region_gone.o
	$(CHARMC) -language charm++ -o $@ region_gone.o

region_gone.decl.h: region_gone.ci
	$(CHARMC) region_gone.ci

region_gone.o: region_gone.C region_gone.decl.h
	$(CHARMC) -c region_gone.C

region_ckpt: region_ckpt.o
	$(CHARMC) -language charm++ -o $@ region_ckpt.o

region_ckpt.decl.h: region_ckpt.ci
	$(CHARMC) region_ckpt.ci

region_ckpt.o: region_ckpt.C region_ckpt.decl.h
	$(CHARMC) -c region_ckpt.C

region_bound: region_bound.o
	$(CHARMC) -language charm++ -o $@ region_bound.o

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

MIGRATE_MSG = regions migrate with milestone 2 of phase 4
ORIGIN_MSG = a target can be used only by the origin object it was made for
CHARE_MSG = name a chare origin by the chare's own thisProxy
NG_PE_MSG = the owner, nodegroup
NG_ORIGIN_MSG = a nodegroup cannot be a target's origin

# $(1) $(2): a program and a mode that must exit nonzero and print $(3). One
# process: an abort in one process of an lcrun job may leave the other running.
define expect_abort
	@TESTRUN_PROCS=1 $(call run, ./$(1) +p2 $(2) ) > abort-$(2).out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then \
	  cat abort-$(2).out; echo "$(1) $(2): expected a nonzero exit"; exit 1; \
	elif ! grep "$(3)" abort-$(2).out > /dev/null; then \
	  cat abort-$(2).out; echo "$(1) $(2): abort message missing"; exit 1; \
	else \
	  echo "$(1) $(2) passed (exit $$rc)"; \
	fi
endef

CKPT_MSG = restored from a checkpoint cannot be used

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

# Every mode in one run; +p4 spreads owners and origins over PEs, and over
# processes when TESTRUN_PROCS=2.
test: all
	$(call run, ./region_basic +p1 all )
	$(call run, ./region_basic +p4 all )
	$(call run, ./region_basic +p2 all -lbcheck +balancer GreedyLB +LBCommOn )
	$(call run, ./region_teardown +p1 all )
	$(call run, ./region_teardown +p4 all )
	$(call run, ./region_teardown +p4 uncounted +region_test_completion_delay 20000 )
	$(call run, ./region_teardown +p4 gets +region_test_completion_delay 20000 )
	$(call run, ./region_teardown +p4 resync +balancer RotateLB )
	$(call run, ./region_sdag +p1 all )
	$(call run, ./region_sdag +p4 all )
	$(call run, ./region_qd +p1 all )
	$(call run, ./region_qd +p4 all )
	$(call run, ./region_gone +p1 all )
	$(call run, ./region_gone +p2 all )
	$(call run, ./region_gone +p2 split_gone -regdelay 1500 +region_test_registration_delay 1500 )
	$(call run, ./region_bound +p2 all )
	$(call run, ./region_bound +p4 all )
	$(call run, ./region_arraygone +p4 all )
# owner_gone in one process: in two, quiescence after its owner array's
# destroy does not always come (an open defect, independent of this test)
	TESTRUN_PROCS=1 $(call run, ./region_arraygone +p2 owner_gone +balancer GreedyLB +LBCommOn )
	$(call run, ./region_teardown +p4 gets +region_test_registration_delay 500 )
	$(call expect_abort,region_basic,migrate_owner,$(MIGRATE_MSG))
	$(call expect_abort,region_basic,migrate_origin,$(MIGRATE_MSG))
	$(call expect_abort,region_basic,wrong_origin,$(ORIGIN_MSG))
	$(call expect_abort,region_basic,wrong_group,$(ORIGIN_MSG))
	$(call expect_abort,region_basic,wrong_chare,$(ORIGIN_MSG))
	$(call expect_abort,region_basic,chare_cknew,$(CHARE_MSG))
	$(call expect_abort,region_teardown,migrate_resumed,$(MIGRATE_MSG))
	$(call expect_abort,region_teardown,about_migrate,$(MIGRATE_MSG))
	$(call expect_abort,region_sdag,ng_wrong_pe,$(NG_PE_MSG))
	$(call expect_abort,region_sdag,ng_origin,$(NG_ORIGIN_MSG))
	-rm -rf region_ckpt.log
	TESTRUN_PROCS=1 $(call run, ./region_ckpt +p2 write )
	$(call expect_restart_abort,use_target)
	$(call expect_restart_abort,use_region)
	$(call expect_restart_abort,use_counter)
	$(call expect_restart_abort,send_target)
	$(call expect_restart_abort,send_target_new)
	$(call expect_restart_abort,migrate_target)
	-rm -rf region_ckpt.log
	$(call expect_abort,region_errors,past_piece,do not fit in the target's piece)
	$(call expect_abort,region_errors,past_offset,do not fit in the target's piece)
	$(call expect_abort,region_errors,get_past,do not fit in the target's piece)
	$(call expect_abort,region_errors,no_region,with no region)
	$(call expect_abort,region_errors,no_counter,with no counter)
	$(call expect_abort,region_errors,two_objects,must belong to one object)
	$(call expect_abort,region_errors,after_destroy,destroyed its region or counter)
	$(call expect_abort,region_errors,rearm_early,re-armed before the round's action started)
	$(call expect_abort,region_errors,rearm_auto,re-arms itself)
	$(call expect_abort,region_errors,destroyed_use,is destroyed)
	$(call expect_abort,region_errors,destroy_twice,is destroyed)
	$(call expect_abort,region_errors,device,device regions come with phase 6)
	$(call expect_abort,region_errors,local_and_done,give .local or .done)
	$(call expect_abort,region_errors,not_simple,only for a region made with a callback)
	$(call expect_abort,region_errors,bad_action,must take no parameters)
	$(call expect_abort,region_errors,wrong_object,called outside the owner object)
	$(call expect_abort,region_errors,value_destroyed,CkCounter::value: the counter of)
	$(call expect_abort,region_errors,after_owner_array,destroyed its region or counter)
	$(call expect_abort,region_errors,helper_pe,run on the origin object's own PE thread)

testp: all
	$(call run, ./region_basic +p$(P) all )
	$(call run, ./region_teardown +p$(P) all )
	$(call run, ./region_sdag +p$(P) all )
	$(call run, ./region_qd +p$(P) all )
	$(call run, ./region_gone +p$(P) all )
	$(call run, ./region_bound +p$(P) all )
	$(call run, ./region_arraygone +p$(P) all )

smptest: all
	$(call run, ./region_basic +p4 ++ppn 2 all )

clean:
	rm -rf *.decl.h *.def.h *.o $(PROGS) charmrun abort-*.out region_ckpt.log
