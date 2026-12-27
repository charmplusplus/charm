-include ../../../common.mk
-include ../../../../include/conv-mach-opt.mak
CHARMC = ../../../../bin/charmc $(OPTS)

all: pup_buffer_destroy

pup_buffer_destroy.decl.h pup_buffer_destroy.def.h: pup_buffer_destroy.ci
	$(CHARMC) pup_buffer_destroy.ci

pup_buffer_destroy: pup_buffer_destroy.C pup_buffer_destroy.decl.h pup_buffer_destroy.def.h
	$(CHARMC) -language charm++ pup_buffer_destroy.C -o pup_buffer_destroy -module CommonLBs

STEP = +balancer RotateLB
# Windows CI sets RUN_PROCS= (no multi-process runs there).
RUN_PROCS = TESTRUN_PROCS=3
DESTROY_MSG = Destroy of the array of A (group [0-9]*) on PE [0-9]* while elements that migrated here with zero-copy pup (pup_buffer) data are still arriving (1 of this array): .*\[combo M124\]
INLINE_MSG = ckDestroy of .* by a direct call .* while its migration's zero-copy pup data is still arriving here: .*\[combo M124\]
INSERT_MSG = The insertion of element .* of a bound array.* by insert() or by a .createhere. or .createhome. message that creates it.* was handled on PE [0-9]* while the element it is bound to.* is still arriving with zero-copy pup data.*\[combo M95\]

# $(1) processes, $(2) PEs, mode $(3) with options $(4): must exit nonzero and
# print $(5) (the abort is in the process of the element's new PE).
define expect_abort
	@TESTRUN_PROCS=$(1) $(call run, +p$(2) ./pup_buffer_destroy $(3) $(4) ) > abort-$(3)-$(1).out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then cat abort-$(3)-$(1).out; echo "pup_buffer_destroy $(3): expected a nonzero exit"; exit 1; \
	elif ! grep "$(5)" abort-$(3)-$(1).out > /dev/null; then \
	  cat abort-$(3)-$(1).out; echo "pup_buffer_destroy $(3): abort message missing"; exit 1; \
	else echo "pup_buffer_destroy $(3) ($(1) processes) aborted as expected (exit $$rc)"; fi
endef

# With one process the element needs no gets (a check of that path); with
# TESTRUN_PROCS=2 (CI's two-process step) +p4 is 2 processes x 2 PEs and the
# element moves from PE 1 to PE 2, into the other process. The modes that
# abort with gets, and the +p3 runs in 3 processes of one PE each (the
# issue's layout), run in the one-process job.
test: all
	$(call run, +p4 ./pup_buffer_destroy element )
	$(call run, +p4 ./pup_buffer_destroy justmigrated )
	$(call run, +p4 ./pup_buffer_destroy quiet )
	$(call run, +p4 ./pup_buffer_destroy resumed $(STEP) )
	$(call run, +p4 ./pup_buffer_destroy resumed_exit $(STEP) )
ifneq ($(RUN_PROCS),)
ifeq ($(filter-out 0 1,$(TESTRUN_PROCS)),)
	$(RUN_PROCS) $(call run, +p3 ./pup_buffer_destroy element )
	$(RUN_PROCS) $(call run, +p3 ./pup_buffer_destroy justmigrated )
	$(RUN_PROCS) $(call run, +p3 ./pup_buffer_destroy quiet )
	$(RUN_PROCS) $(call run, +p3 ./pup_buffer_destroy resumed $(STEP) )
	$(RUN_PROCS) $(call run, +p3 ./pup_buffer_destroy resumed_exit $(STEP) )
	TESTRUN_PROCS=1 $(call run, +p4 ./pup_buffer_destroy plain )
	TESTRUN_PROCS=1 $(call run, +p4 ./pup_buffer_destroy owner $(STEP) )
	TESTRUN_PROCS=1 $(call run, +p4 ./pup_buffer_destroy inline )
	TESTRUN_PROCS=1 $(call run, +p4 ./pup_buffer_destroy inline-bound )
	TESTRUN_PROCS=1 $(call run, +p4 ./pup_buffer_destroy insert-bound )
	TESTRUN_PROCS=1 $(call run, +p4 ./pup_buffer_destroy create-bound )
	$(call expect_abort,2,2,plain,,$(DESTROY_MSG))
	$(call expect_abort,3,3,plain,,$(DESTROY_MSG))
	$(call expect_abort,3,3,owner,$(STEP),$(DESTROY_MSG))
	$(call expect_abort,2,2,inline,,$(INLINE_MSG))
	$(call expect_abort,3,3,inline,,$(INLINE_MSG))
	$(call expect_abort,2,2,inline-bound,,$(INLINE_MSG))
	$(call expect_abort,3,3,inline-bound,,$(INLINE_MSG))
	$(call expect_abort,2,2,insert-bound,,$(INSERT_MSG))
	$(call expect_abort,3,3,insert-bound,,$(INSERT_MSG))
	$(call expect_abort,2,2,create-bound,,$(INSERT_MSG))
	$(call expect_abort,3,3,create-bound,,$(INSERT_MSG))
endif
endif

testp: all
	$(call run, +p$(P) ./pup_buffer_destroy element )
	$(call run, +p$(P) ./pup_buffer_destroy quiet )

smptest: all
	$(call run, +p4 ./pup_buffer_destroy element ++ppn 2 )
	$(call run, +p4 ./pup_buffer_destroy quiet ++ppn 2 )

clean:
	rm -f *.decl.h *.def.h *.o pup_buffer_destroy charmrun abort-*.out
