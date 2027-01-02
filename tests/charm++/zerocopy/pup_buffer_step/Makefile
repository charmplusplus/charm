-include ../../../common.mk
-include ../../../../include/conv-mach-opt.mak
CHARMC = ../../../../bin/charmc $(OPTS)

all: pup_buffer_step

pup_buffer_step.decl.h pup_buffer_step.def.h: pup_buffer_step.ci
	$(CHARMC) pup_buffer_step.ci

pup_buffer_step: pup_buffer_step.C pup_buffer_step.decl.h pup_buffer_step.def.h
	$(CHARMC) -language charm++ pup_buffer_step.C -o pup_buffer_step -module CommonLBs

STEP = +balancer RotateLB
NEXT_STEP = +balancer NextPeLB
DIST_STEP = +balancer NextPeDistLB +LBSyncResume
# Windows CI sets RUN_PROCS= (no multi-process runs there).
RUN_PROCS = TESTRUN_PROCS=3
ARRIVING_MSG = Migration of .* while its zero-copy pup (pup_buffer) data is still arriving here: .*\[combo M124\]
PARKED_MSG = Migration of .* while the ResumeFromSync of the load balancing step it migrated here in .*\[combo M124\]

# $(1) processes, $(2) PEs, mode $(3) with options $(4): must exit nonzero and
# print $(5) (the abort is in the process of the element's new PE).
define expect_abort
	@TESTRUN_PROCS=$(1) $(call run, +p$(2) ./pup_buffer_step $(3) $(4) ) > abort-$(3)-$(1).out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then cat abort-$(3)-$(1).out; echo "pup_buffer_step $(3): expected a nonzero exit"; exit 1; \
	elif ! grep "$(5)" abort-$(3)-$(1).out > /dev/null; then \
	  cat abort-$(3)-$(1).out; echo "pup_buffer_step $(3): abort message missing"; exit 1; \
	else echo "pup_buffer_step $(3) ($(1) processes) aborted as expected (exit $$rc)"; fi
endef

# With one process the element needs no gets (a check of that path); with
# TESTRUN_PROCS=2 (CI's two-process step) +p4 is 2 processes x 2 PEs and the
# first move is from PE 1 to PE 2, into the other process. The modes that
# abort with gets, and the +p3 runs in 3 processes of one PE each, run in
# the one-process job. migrateme runs with a balancer loaded: the arrival of
# a migrateMe is one the balancer does not count.
test: all
	$(call run, +p4 ./pup_buffer_step migrateme $(STEP) )
	$(call run, +p4 ./pup_buffer_step justmigrated )
	$(call run, +p4 ./pup_buffer_step dist $(DIST_STEP) )
	$(call run, +p4 ./pup_buffer_step bound_resume $(NEXT_STEP) )
	$(call run, +p4 ./pup_buffer_step resume_migrate $(NEXT_STEP) )
ifneq ($(RUN_PROCS),)
ifeq ($(filter-out 0 1,$(TESTRUN_PROCS)),)
	$(RUN_PROCS) $(call run, +p3 ./pup_buffer_step migrateme $(STEP) )
	$(RUN_PROCS) $(call run, +p3 ./pup_buffer_step justmigrated )
	$(RUN_PROCS) $(call run, +p3 ./pup_buffer_step dist $(DIST_STEP) )
	$(RUN_PROCS) $(call run, +p3 ./pup_buffer_step bound_resume $(NEXT_STEP) )
	$(RUN_PROCS) $(call run, +p3 ./pup_buffer_step resume_migrate $(NEXT_STEP) )
	TESTRUN_PROCS=4 $(call run, +p4 ./pup_buffer_step dist $(DIST_STEP) )
	TESTRUN_PROCS=1 $(call run, +p4 ./pup_buffer_step period $(STEP) )
	TESTRUN_PROCS=1 $(call run, +p4 ./pup_buffer_step atsync0 $(NEXT_STEP) )
	TESTRUN_PROCS=1 $(call run, +p4 ./pup_buffer_step inline_migrate )
	TESTRUN_PROCS=1 $(call run, +p4 ./pup_buffer_step justmigrated_step $(NEXT_STEP) )
	TESTRUN_PROCS=1 $(call run, +p4 ./pup_buffer_step resume_migrate_bound $(NEXT_STEP) )
	$(call expect_abort,2,2,period,$(STEP),$(ARRIVING_MSG))
	$(call expect_abort,3,3,period,$(STEP),$(ARRIVING_MSG))
	$(call expect_abort,2,2,atsync0,$(NEXT_STEP),$(PARKED_MSG))
	$(call expect_abort,3,3,atsync0,$(NEXT_STEP),$(PARKED_MSG))
	$(call expect_abort,2,2,atsync0,$(NEXT_STEP) +LBNoSyncResume,$(ARRIVING_MSG))
	$(call expect_abort,3,3,atsync0,$(NEXT_STEP) +LBNoSyncResume,$(ARRIVING_MSG))
	$(call expect_abort,2,2,inline_migrate,,$(ARRIVING_MSG))
	$(call expect_abort,3,3,inline_migrate,,$(ARRIVING_MSG))
	$(call expect_abort,2,2,justmigrated_step,$(NEXT_STEP),$(PARKED_MSG))
	$(call expect_abort,3,3,justmigrated_step,$(NEXT_STEP),$(PARKED_MSG))
	$(call expect_abort,2,2,resume_migrate_bound,$(NEXT_STEP),$(PARKED_MSG))
	$(call expect_abort,3,3,resume_migrate_bound,$(NEXT_STEP),$(PARKED_MSG))
endif
endif

testp: all
	$(call run, +p$(P) ./pup_buffer_step migrateme $(STEP) )

smptest: all
	$(call run, +p4 ./pup_buffer_step migrateme $(STEP) ++ppn 2 )

clean:
	rm -f *.decl.h *.def.h *.o pup_buffer_step charmrun abort-*.out
