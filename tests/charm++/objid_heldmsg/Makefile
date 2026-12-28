-include ../../common.mk
-include ../../../include/conv-mach-opt.mak
CHARMC=../../../bin/charmc $(OPTS)

all: heldmsg

heldmsg: heldmsg.decl.h heldmsg.C
	$(CHARMC) heldmsg.C -o heldmsg

heldmsg.decl.h: heldmsg.ci
	$(CHARMC) heldmsg.ci

# Needs 3 PEs, two of them in process 0. "early" needs messages out of order
# (+randomized_msgq). "refusedlocal" and "refused" must abort with the messages of
# combos M96 and M95; "refused" needs two processes, and runs where RUN_PROCS is set
# (not on Windows, whose job sets RUN_PROCS=).
ifeq ($(CMK_GDIR),reconverse)
RUN_PROCS = TESTRUN_PROCS=2
endif

# Arguments: the case, its combo, a setting for the run
define refuse
	@$(3) $(call run, ./heldmsg +p4 $(1) ) > abort-refused.out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ] && grep -F "in process 0; skipped" abort-refused.out; then \
	  :; \
	elif [ $$rc -eq 0 ]; then \
	  cat abort-refused.out; echo "heldmsg $(1): expected a nonzero exit"; exit 1; \
	elif ! grep -F "[combo $(2)]" abort-refused.out > /dev/null; then \
	  cat abort-refused.out; echo "heldmsg $(1): abort message missing"; exit 1; \
	else \
	  echo "heldmsg $(1) passed (exit $$rc)"; \
	fi
endef

test: heldmsg
	$(call run, ./heldmsg +p4)
	$(call run, ./heldmsg early +p4 +randomized_msgq +randomized_seed 1)
	$(call refuse,refusedlocal,M96,)
ifneq ($(strip $(RUN_PROCS)),)
	$(call refuse,refused,M95,$(RUN_PROCS))
endif

smptest: heldmsg
	$(call run, ./heldmsg +p4)

clean:
	rm -rf *.decl.h *.def.h heldmsg charmrun abort-*.out
