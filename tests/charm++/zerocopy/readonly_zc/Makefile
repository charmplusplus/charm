-include ../../../common.mk
-include ../../../../include/conv-mach-opt.mak
CHARMC=../../../../bin/charmc $(OPTS)

all: readonly_zc

readonly_zc: readonly_zc.o
	$(CHARMC) -language charm++ -o readonly_zc readonly_zc.o

cifiles: readonly_zc.ci
	$(CHARMC) readonly_zc.ci
	touch cifiles

readonly_zc.o: readonly_zc.C cifiles
	$(CHARMC) -c readonly_zc.C

# With six processes the node spanning tree has an intermediate node, which
# gets the readonlies from node 0 and serves its own children; +p12 puts two
# PEs in each process, +nordma uses the copy-based transfers, and
# +roZcSizesLast makes every node handle the sizes after the descriptors. Two
# and three processes run the prepare pass next to the readonly Box, whose pup
# dereferences what it allocates on unpacking. Not run where RUN_PROCS is
# empty (the Windows job sets RUN_PROCS=).
ifeq ($(CMK_GDIR),reconverse)
RUN_PROCS = TESTRUN_PROCS=6
RUN_PROCS2 = TESTRUN_PROCS=2
RUN_PROCS3 = TESTRUN_PROCS=3
endif

test: all
	$(call run, ./readonly_zc +p1)
	$(call run, ./readonly_zc +p2)
	$(call run, ./readonly_zc +p4)
ifneq ($(RUN_PROCS),)
	$(RUN_PROCS) $(call run, ./readonly_zc +p6)
	$(RUN_PROCS) $(call run, ./readonly_zc +p12)
	$(RUN_PROCS) $(call run, ./readonly_zc +p6 +nordma)
	$(RUN_PROCS) $(call run, ./readonly_zc +p6 +roZcSizesLast)
	$(RUN_PROCS2) $(call run, ./readonly_zc +p2)
	$(RUN_PROCS3) $(call run, ./readonly_zc +p6)
endif

testp: all
	$(call run, ./readonly_zc +p$(P))

smptest: all
	$(call run, ./readonly_zc +p4 ++ppn 2)
	$(call run, ./readonly_zc +p4 ++ppn 4)

clean:
	rm -f *.decl.h *.def.h conv-host *.o readonly_zc charmrun cifiles
