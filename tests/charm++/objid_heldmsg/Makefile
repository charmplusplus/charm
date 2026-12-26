-include ../../common.mk
CHARMC=../../../bin/charmc $(OPTS)

all: heldmsg

heldmsg: heldmsg.decl.h heldmsg.C
	$(CHARMC) heldmsg.C -o heldmsg

heldmsg.decl.h: heldmsg.ci
	$(CHARMC) heldmsg.ci

# Needs 3 PEs, two of them in process 0. "refused" needs two processes and must abort
# with the message of combo M95.
test: heldmsg
	$(call run, ./heldmsg +p4)
	TESTRUN_PROCS=3 $(call run, ./heldmsg +p6)
	@TESTRUN_PROCS=2 $(call run, ./heldmsg +p4 refused ) > abort-refused.out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then \
	  cat abort-refused.out; echo "heldmsg refused: expected a nonzero exit"; exit 1; \
	elif ! grep -F "[combo M95]" abort-refused.out > /dev/null; then \
	  cat abort-refused.out; echo "heldmsg refused: abort message missing"; exit 1; \
	else \
	  echo "heldmsg refused passed (exit $$rc)"; \
	fi

smptest: heldmsg
	$(call run, ./heldmsg +p4)

clean:
	rm -rf *.decl.h *.def.h heldmsg charmrun abort-*.out
