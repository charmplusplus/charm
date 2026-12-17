-include ../../../common.mk
-include ../../../../include/conv-mach-opt.mak
CHARMDIR = ../../../..
CHARMC = $(CHARMDIR)/bin/charmc $(OPTS)

all: nocopy_empty

OBJS = nocopy_empty.o

nocopy_empty: $(OBJS)
	$(CHARMC) -language charm++ -o nocopy_empty $(OBJS)

cifiles: nocopy_empty.ci
	$(CHARMC)  nocopy_empty.ci
	touch cifiles

nocopy_empty.o: nocopy_empty.C cifiles
	$(CHARMC) -c nocopy_empty.C

# The receiver is in another process. Windows CI sets RUN_PROCS=
# (no multi-process runs there); the runs then stay in one process.
RUN_PROCS = TESTRUN_PROCS=2

test: all
	$(RUN_PROCS) $(call run, +p2 ./nocopy_empty)
	$(RUN_PROCS) $(call run, +p4 ./nocopy_empty)

testp: all
	$(call run, +p$(P) ./nocopy_empty)

smptest: all
	$(call run, +p4 ./nocopy_empty ++ppn 2)

clean:
	rm -f *.decl.h *.def.h *.o
	rm -f nocopy_empty charmrun cifiles
