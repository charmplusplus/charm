-include ../../../common.mk
-include ../../../../include/conv-mach-opt.mak
CHARMDIR = ../../../..
CHARMC = $(CHARMDIR)/bin/charmc $(OPTS)

all: bcast_nonzero_root

OBJS = bcast_nonzero_root.o

bcast_nonzero_root: $(OBJS)
	$(CHARMC) -language charm++ -o bcast_nonzero_root $(OBJS)

cifiles: bcast_nonzero_root.ci
	$(CHARMC)  bcast_nonzero_root.ci
	touch cifiles

bcast_nonzero_root.o: bcast_nonzero_root.C cifiles
	$(CHARMC) -c bcast_nonzero_root.C

# With six processes the node spanning tree (at most four children per node)
# has an intermediate node, which forwards the zerocopy broadcast to its
# children; with two PEs in each process, the intermediate node also forwards
# it to its peer PE once its children have acknowledged
# (CkRdmaEMBcastAckHandler). Not run where RUN_PROCS is empty (the Windows job
# sets RUN_PROCS=).
ifeq ($(CMK_GDIR),reconverse)
RUN_PROCS = TESTRUN_PROCS=6
endif

test: all
	$(call run, +p1 ./bcast_nonzero_root)
	$(call run, +p2 ./bcast_nonzero_root)
	$(call run, +p4 ./bcast_nonzero_root)
	$(call run, +p6 ./bcast_nonzero_root)
ifneq ($(RUN_PROCS),)
	$(RUN_PROCS) $(call run, +p6 ./bcast_nonzero_root)
	$(RUN_PROCS) $(call run, +p12 ./bcast_nonzero_root)
endif
ifeq ($(CMK_USE_CMA),1)
	$(call run, +p2 ./bcast_nonzero_root +noCMAForZC)
	$(call run, +p4 ./bcast_nonzero_root +noCMAForZC)
	$(call run, +p6 ./bcast_nonzero_root +noCMAForZC)
endif

testp: all
	$(call run, +p$(P) ./bcast_nonzero_root )
ifeq ($(CMK_USE_CMA),1)
	$(call run, +p$(P) ./bcast_nonzero_root +noCMAForZC)
endif

smptest: all
	$(call run, +p4 ./bcast_nonzero_root ++ppn 4)
	$(call run, +p6 ./bcast_nonzero_root ++ppn 3)
ifeq ($(CMK_USE_CMA),1)
	$(call run, +p4 ./bcast_nonzero_root +noCMAForZC ++ppn 4)
	$(call run, +p6 ./bcast_nonzero_root +noCMAForZC ++ppn 3)
endif

clean:
	rm -f *.decl.h *.def.h *.o
	rm -f bcast_nonzero_root charmrun cifiles
