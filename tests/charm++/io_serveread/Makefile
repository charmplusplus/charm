-include ../../common.mk
CHARMC=../../../bin/charmc $(OPTS)

all: serveread

# Two processes where the platform runs them; Windows CI sets RUN_PROCS empty.
RUN_PROCS = TESTRUN_PROCS=2

serveread: serveread.ci serveread.C
	$(CHARMC) serveread.ci
	$(CHARMC) serveread.C -o $@ -module CkIO

# Arguments: readers, session offset, session bytes, reads as offset:bytes from the
# session start (issue #4494). With q = bytes / readers and E = bytes % readers,
# readers 0..E-1 own q+1 bytes and the others, starting at byte b = E*(q+1), own q.
CONTROL = 4 0 100 0:10 50:10 90:10 0:100
# session offset above 0: no posts for readers to the right of the read
OFFSET = 4 100 100 0:10 50:10 90:10 0:100
# reads at the end of a session whose size is not a multiple of the readers
EXTRA = 4 0 7 4:3 5:1 6:1 5:2 2:5
EXTRA_OFFSET = 4 100 7 4:3 5:1 6:1 5:2 2:5
EXTRA64 = 64 0 1000 990:5 974:20 0:1000
# reader sizes 2,2,2,1 (b = 6): every start offset, lengths 1 to 3
SPLIT7 = 4 0 7 0:1 0:2 0:3 1:1 1:2 1:3 2:1 2:2 2:3 3:1 3:2 3:3 4:1 4:2 4:3 5:1 5:2 6:1
SPLIT7_OFFSET = 4 100 7 0:1 0:2 0:3 1:1 1:2 1:3 2:1 2:2 2:3 3:1 3:2 3:3 4:1 4:2 4:3 5:1 5:2 6:1
# q = 15, E = 40, b = 640: reads on both sides of b and across it
SPLIT64 = 64 0 1000 0:5 630:20 639:2 640:1 990:10 0:1000
# empty reads complete without asking any reader
EMPTY = 4 100 7 0:0 2:0 6:0 7:0
# the io_read shape: 3 readers of 41, 40, 40 bytes; 11 reads of 11 bytes
IOREAD = 3 0 121 0:11 11:11 22:11 33:11 44:11 55:11 66:11 77:11 88:11 99:11 110:11 40:2 80:2 0:121

# sessions with fewer bytes than readers: one reader per byte
SMALL = 4 0 3 0:3 0:1 1:1 2:1 1:2 0:0
SMALL64 = 64 0 10 0:10 3:4 9:1
SMALL_OFFSET = 4 100 1 0:1
# a 1-byte session with the default reader count (2 in 2 processes)
SMALL_DEFAULT = 0 0 1 0:1

# a read that starts before the session start
ABORT_MSG = CkIO: a read of 20 bytes at offset 90 is outside the read session of 100 bytes at offset 100

test: serveread
	$(call run, ./serveread +p2 $(CONTROL) )
	$(call run, ./serveread +p2 $(OFFSET) )
	$(call run, ./serveread +p4 $(OFFSET) )
	$(call run, ./serveread +p2 $(EXTRA) )
	$(call run, ./serveread +p4 $(EXTRA_OFFSET) )
	$(call run, ./serveread +p4 $(EXTRA64) )
	$(call run, ./serveread +p2 $(SPLIT7) )
	$(call run, ./serveread +p4 $(SPLIT7_OFFSET) )
	$(call run, ./serveread +p4 $(SPLIT64) )
	$(call run, ./serveread +p2 $(IOREAD) )
	$(call run, ./serveread +p2 $(EMPTY) )
	$(call run, ./serveread +p2 $(SMALL) )
	$(call run, ./serveread +p4 $(SMALL64) )
	$(call run, ./serveread +p2 $(SMALL_OFFSET) )
	$(RUN_PROCS) $(call run, ./serveread +p2 $(SMALL_DEFAULT) )
	@TESTRUN_PROCS=1 $(call run, ./serveread +p2 4 100 100 -10:20 ) > abort-before.out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then cat abort-before.out; echo "read before the session: expected a nonzero exit"; exit 1; \
	elif ! grep "$(ABORT_MSG)" abort-before.out > /dev/null; then cat abort-before.out; echo "read before the session: abort message missing"; exit 1; \
	else echo "serveread read before the session passed (exit $$rc)"; fi

smptest: serveread
	$(call run, ./serveread +p4 $(OFFSET) )
	$(call run, ./serveread +p4 $(EXTRA64) )
	$(call run, ./serveread +p4 $(SPLIT64) )

clean:
	rm -f *.o *.decl.h *.def.h serveread serveread_test.dat abort-before.out charmrun
