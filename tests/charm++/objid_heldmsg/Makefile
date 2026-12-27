-include ../../common.mk
-include ../../../include/conv-mach-opt.mak
CHARMC=../../../bin/charmc $(OPTS)

all: heldmsg

heldmsg: heldmsg.decl.h heldmsg.C
	$(CHARMC) heldmsg.C -o heldmsg

heldmsg.decl.h: heldmsg.ci
	$(CHARMC) heldmsg.ci

# Needs 3 PEs, two of them in process 0. "early" needs messages out of order
# (+randomized_msgq). "refused" needs two processes and must abort
# with the message of combo M95; it runs where RUN_PROCS is set (not on Windows, whose
# job sets RUN_PROCS=).
ifeq ($(CMK_GDIR),reconverse)
RUN_PROCS = TESTRUN_PROCS=2
endif

test: heldmsg
	$(call run, ./heldmsg +p4)
	$(call run, ./heldmsg early +p4 +randomized_msgq +randomized_seed 1)
ifneq ($(strip $(RUN_PROCS)),)
	@$(RUN_PROCS) $(call run, ./heldmsg +p4 refused ) > abort-refused.out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then \
	  cat abort-refused.out; echo "heldmsg refused: expected a nonzero exit"; exit 1; \
	elif ! grep -F "[combo M95]" abort-refused.out > /dev/null; then \
	  cat abort-refused.out; echo "heldmsg refused: abort message missing"; exit 1; \
	else \
	  echo "heldmsg refused passed (exit $$rc)"; \
	fi
endif

smptest: heldmsg
	$(call run, ./heldmsg +p4)

clean:
	rm -rf *.decl.h *.def.h heldmsg charmrun abort-*.out
