-include ../../common.mk
CHARMC=../../../bin/charmc $(OPTS)

all: section_restart

section_restart.decl.h section_restart.def.h: section_restart.ci
	$(CHARMC) section_restart.ci

section_restart: section_restart.C section_restart.decl.h section_restart.def.h
	$(CHARMC) -language charm++ section_restart.C -o section_restart -module CkMulticast

# A restart that breaks a rule must exit nonzero with the rule's message,
# which carries its feature-combinations id. $(1): its arguments; $(2): the
# text to find in the output. One process: an abort in one process of an
# lcrun job may leave the other running.
define expect_abort
	@TESTRUN_PROCS=1 $(call run, ./section_restart $(1) ) > abort-stale.out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then \
	  cat abort-stale.out; echo "section_restart $(1): expected a nonzero exit"; exit 1; \
	elif ! grep -F "$(2)" abort-stale.out > /dev/null; then \
	  cat abort-stale.out; echo "section_restart $(1): abort message missing"; exit 1; \
	else \
	  echo "section_restart $(1) passed (exit $$rc)"; \
	fi
endef

# An empty cookie used after a restart: the message of the call that met it.
EMPTY = the section cookie is empty [combo P45]
# ckAutoDelegate while Main is restored, before the array's branch exists.
NOBRANCH = the section's array has no branch on this PE yet [combo P46]

# CI runs make test twice, plain and with TESTRUN_PROCS=2. The restart on 3
# PEs and the abort runs are in the plain pass only: testrun skips +p3 with 2
# processes, and the abort runs use one process in either pass.
test: section_restart
	-rm -rf section_restart.log
	$(call run, ./section_restart +p4 )
	-sync
	$(call run, ./section_restart +p4 +restart section_restart.log )
	$(call run, ./section_restart +p4 +restart section_restart.log -copy )
ifeq ($(filter-out 0 1,$(TESTRUN_PROCS)),)
	$(call run, ./section_restart +p3 +restart section_restart.log )
	$(call expect_abort,+p4 +restart section_restart.log -stale,CkMulticastMgr multicast: $(EMPTY))
	$(call expect_abort,+p4 +restart section_restart.log -stale -root,CkMulticastMgr multicast: $(EMPTY))
	$(call expect_abort,+p4 +restart section_restart.log -member,CkMulticastMgr contribute: $(EMPTY))
endif
	-rm -rf section_restart.log
	$(call run, ./section_restart +p4 -auto )
	-sync
	$(call run, ./section_restart +p4 +restart section_restart.log )
ifeq ($(filter-out 0 1,$(TESTRUN_PROCS)),)
	$(call expect_abort,+p4 +restart section_restart.log -autoinpup,ckAutoDelegate on PE 0: $(NOBRANCH))
endif
	-rm -rf section_restart.log abort-stale.out

smptest:
	@echo "section_restart: no separate smptest (make test covers 1 and 2 processes)"

clean:
	rm -f *.decl.h *.def.h *.o section_restart charmrun abort-stale.out
	rm -rf section_restart.log
