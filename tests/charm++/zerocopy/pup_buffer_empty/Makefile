-include ../../../common.mk
-include ../../../../include/conv-mach-opt.mak
CHARMDIR = ../../../..
CHARMC = $(CHARMDIR)/bin/charmc $(OPTS)

all: pup_buffer_empty

OBJS = pup_buffer_empty.o

pup_buffer_empty: $(OBJS)
	$(CHARMC) -language charm++ -o pup_buffer_empty $(OBJS)

cifiles: pup_buffer_empty.ci
	$(CHARMC)  pup_buffer_empty.ci
	touch cifiles

pup_buffer_empty.o: pup_buffer_empty.C cifiles
	$(CHARMC) -c pup_buffer_empty.C

# The migrations that matter go to another process. Windows CI sets RUN_PROCS=
# (no multi-process runs there); the runs then stay in one process.
RUN_PROCS = TESTRUN_PROCS=2

test: all
	$(RUN_PROCS) $(call run, +p2 ./pup_buffer_empty)
	$(RUN_PROCS) $(call run, +p4 ./pup_buffer_empty)

testp: all
	$(call run, +p$(P) ./pup_buffer_empty)

smptest: all
	$(call run, +p4 ./pup_buffer_empty ++ppn 2)

clean:
	rm -f *.decl.h *.def.h *.o
	rm -f pup_buffer_empty charmrun cifiles
