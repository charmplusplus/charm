-include ../../common.mk
CHARMC=../../../bin/charmc $(OPTS)

all: section_restart

section_restart.decl.h section_restart.def.h: section_restart.ci
	$(CHARMC) section_restart.ci

section_restart: section_restart.C section_restart.decl.h section_restart.def.h
	$(CHARMC) -language charm++ section_restart.C -o section_restart -module CkMulticast

# A restart that uses an empty cookie must exit nonzero with the message of
# the call that met it. $(1): its arguments; $(2): CkMulticastMgr's name for
# the call. One process: an abort in one process of an lcrun job may leave
# the other running.
define stale_abort
	@TESTRUN_PROCS=1 $(call run, ./section_restart $(1) ) > abort-stale.out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then \
	  cat abort-stale.out; echo "section_restart $(1): expected a nonzero exit"; exit 1; \
	elif ! grep "CkMulticastMgr $(2): the section cookie is empty" abort-stale.out > /dev/null; then \
	  cat abort-stale.out; echo "section_restart $(1): abort message missing"; exit 1; \
	else \
	  echo "section_restart $(1) passed (exit $$rc)"; \
	fi
endef

# CI runs make test twice, plain and with TESTRUN_PROCS=2. The restart on 3
# PEs and the abort runs are in the plain pass only: testrun skips +p3 with 2
# processes, and the abort runs use one process in either pass.
test: section_restart
	-rm -rf section_restart.log
	$(call run, ./section_restart +p4 )
	-sync
	$(call run, ./section_restart +p4 +restart section_restart.log )
ifeq ($(filter-out 0 1,$(TESTRUN_PROCS)),)
	$(call run, ./section_restart +p3 +restart section_restart.log )
	$(call stale_abort,+p4 +restart section_restart.log -stale,multicast)
	$(call stale_abort,+p4 +restart section_restart.log -stale -root,multicast)
	$(call stale_abort,+p4 +restart section_restart.log -member,contribute)
endif
	-rm -rf section_restart.log
	$(call run, ./section_restart +p4 -auto )
	-sync
	$(call run, ./section_restart +p4 +restart section_restart.log )
	-rm -rf section_restart.log abort-stale.out

smptest:
	@echo "section_restart: no separate smptest (make test covers 1 and 2 processes)"

clean:
	rm -f *.decl.h *.def.h *.o section_restart charmrun abort-stale.out
	rm -rf section_restart.log
