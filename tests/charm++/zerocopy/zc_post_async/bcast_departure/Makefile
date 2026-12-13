-include ../../../../common.mk
-include ../../../../../include/conv-mach-opt.mak
CHARMC = ../../../../../bin/charmc $(OPTS)

all: bcast_departure

bcast_departure.decl.h bcast_departure.def.h: bcast_departure.ci
	$(CHARMC) bcast_departure.ci

bcast_departure: bcast_departure.C bcast_departure.decl.h bcast_departure.def.h
	$(CHARMC) -language charm++ bcast_departure.C -o bcast_departure

# One PE per process. The inline mode needs two processes (TESTRUN_PROCS=2);
# in one process with two PEs it prints a note and exits, and so does
# "async +p2".
test: all
	TESTRUN_PROCS=1 $(call run, +p1 ./bcast_departure async)
	$(call run, +p2 ./bcast_departure async)
	$(call run, +p2 ./bcast_departure inline)

testp: test

smptest: test

clean:
	rm -f *.decl.h *.def.h *.o bcast_departure charmrun
