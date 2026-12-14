-include ../../common.mk
CHARMC=../../../bin/charmc $(OPTS)

all: serveread

serveread: serveread.ci serveread.C
	$(CHARMC) serveread.ci
	$(CHARMC) serveread.C -o $@ -module CkIO

# Arguments: readers, session offset, session bytes, reads as offset:bytes from the
# session start (issue #4494).
CONTROL = 4 0 100 0:10 50:10 90:10 0:100
# session offset above 0: no posts for readers to the right of the read
OFFSET = 4 100 100 0:10 50:10 90:10 0:100
# reads that start in the last reader's extra bytes (stride 1, extra 3)
EXTRA = 4 0 7 4:3 5:1 6:1 5:2 2:5
EXTRA_OFFSET = 4 100 7 4:3 5:1 6:1 5:2 2:5
# 64 readers, 1000 bytes: stride 15, extra 40
EXTRA64 = 64 0 1000 990:5 974:20 0:1000

ABORT_MSG = CkIO: a read session of 3 bytes with 4 readers; a read session needs at least one byte per reader

test: serveread
	$(call run, ./serveread +p2 $(CONTROL) )
	$(call run, ./serveread +p2 $(OFFSET) )
	$(call run, ./serveread +p4 $(OFFSET) )
	$(call run, ./serveread +p2 $(EXTRA) )
	$(call run, ./serveread +p4 $(EXTRA_OFFSET) )
	$(call run, ./serveread +p4 $(EXTRA64) )
	@TESTRUN_PROCS=1 $(call run, ./serveread +p2 4 0 3 0:3 ) > abort-small.out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then cat abort-small.out; echo "small session: expected a nonzero exit"; exit 1; \
	elif ! grep "$(ABORT_MSG)" abort-small.out > /dev/null; then cat abort-small.out; echo "small session: abort message missing"; exit 1; \
	else echo "serveread small session passed (exit $$rc)"; fi

smptest: serveread
	$(call run, ./serveread +p4 $(OFFSET) )
	$(call run, ./serveread +p4 $(EXTRA64) )

clean:
	rm -f *.o *.decl.h *.def.h serveread serveread_test.dat abort-small.out charmrun
