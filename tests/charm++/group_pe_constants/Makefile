-include ../../common.mk
-include ../../../include/conv-mach-opt.mak
CHARMC = ../../../bin/charmc $(OPTS)

all: group_pe_constants

group_pe_constants.decl.h group_pe_constants.def.h: group_pe_constants.ci
	$(CHARMC) group_pe_constants.ci

group_pe_constants: group_pe_constants.C group_pe_constants.decl.h group_pe_constants.def.h
	$(CHARMC) -language charm++ group_pe_constants.C -o group_pe_constants

# $(1): the entry method, $(2): group or nodegroup, $(3): the index
ABORT_MSG = A send to the entry method $(1) through a $(2) element proxy (or callback) with index $(3)
# $(1): group or nodegroup, $(2): the index, $(3): the receivers a [sync] call accepts
SYNC_MSG = A [sync] call to the entry method $(if $(filter group,$(1)),Grp,NodeGrp)::where through a $(1) element proxy with index $(2). A [sync] entry method needs one receiver: $(3).

# $(1): a mode that must exit nonzero and print $(2). The sender aborts before
# any message is sent, so one process is enough.
define expect_abort
	@TESTRUN_PROCS=1 $(call run, +p2 ./group_pe_constants $(1) ) > abort-$(1).out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then \
	  cat abort-$(1).out; echo "group_pe_constants $(1): expected a nonzero exit"; exit 1; \
	elif ! grep -F "$(2)" abort-$(1).out > /dev/null; then \
	  cat abort-$(1).out; echo "group_pe_constants $(1): abort message missing"; exit 1; \
	else \
	  echo "group_pe_constants $(1) passed (exit $$rc)"; \
	fi
endef

# With TESTRUN_PROCS=2, +p4 is two processes of two PEs (testrun skips +p1).
test: all
	$(call run, +p1 ./group_pe_constants pass )
	$(call run, +p4 ./group_pe_constants pass )
	$(call expect_abort,group_any,$(call ABORT_MSG,Grp::m,group,-1))
	$(call expect_abort,group_neg4,$(call ABORT_MSG,Grp::m,group,-4))
	$(call expect_abort,nodegroup_neg4,$(call ABORT_MSG,NodeGrp::m,nodegroup,-4))
	$(call expect_abort,group_sync_all,$(call SYNC_MSG,group,CK_PE_ALL,a PE number))
	$(call expect_abort,group_sync_others,$(call SYNC_MSG,group,CK_PE_ALL_BUT_ME,a PE number))
	$(call expect_abort,nodegroup_sync_all,$(call SYNC_MSG,nodegroup,CK_PE_ALL,a node number or CK_PE_ANY))
	$(call expect_abort,nodegroup_sync_others,$(call SYNC_MSG,nodegroup,CK_PE_ALL_BUT_ME,a node number or CK_PE_ANY))

testp: all
	$(call run, +p$(P) ./group_pe_constants pass )

smptest: all
	$(call run, +p4 ./group_pe_constants pass )

clean:
	rm -f *.decl.h *.def.h *.o group_pe_constants charmrun abort-*.out
