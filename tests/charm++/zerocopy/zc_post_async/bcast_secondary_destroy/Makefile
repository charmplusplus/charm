-include ../../../../common.mk
-include ../../../../../include/conv-mach-opt.mak
CHARMC = ../../../../../bin/charmc $(OPTS)

all: bcast_secondary_destroy

bcast_secondary_destroy.decl.h bcast_secondary_destroy.def.h: bcast_secondary_destroy.ci
	$(CHARMC) bcast_secondary_destroy.ci

bcast_secondary_destroy: bcast_secondary_destroy.C bcast_secondary_destroy.decl.h bcast_secondary_destroy.def.h
	$(CHARMC) -language charm++ bcast_secondary_destroy.C -o bcast_secondary_destroy

# One PE, one process: the test needs both elements on the same PE.
test: all
	TESTRUN_PROCS=1 $(call run, +p1 ./bcast_secondary_destroy 2)
	TESTRUN_PROCS=1 $(call run, +p1 ./bcast_secondary_destroy 3)
	TESTRUN_PROCS=1 $(call run, +p1 ./bcast_secondary_destroy 5)

testp: test

smptest: test

clean:
	rm -f *.decl.h *.def.h *.o bcast_secondary_destroy charmrun
