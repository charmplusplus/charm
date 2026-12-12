-include ../../../../common.mk
-include ../../../../../include/conv-mach-opt.mak
CHARMDIR = ../../../../../
CHARMC = $(CHARMDIR)/bin/charmc $(OPTS)

all: bcast_subset_async_delayed bcast_subset_async_early bcast_subset_async_late bcast_subset_async_small

cifiles: bcast_subset_async.ci
	$(CHARMC)  bcast_subset_async.ci
	touch cifiles

bcast_subset_async_delayed.o: bcast_subset_async.C cifiles
	$(CHARMC) -DDELAYED_POST=1 -c bcast_subset_async.C -o bcast_subset_async_delayed.o

bcast_subset_async_delayed: bcast_subset_async_delayed.o
	$(CHARMC) -language charm++ -o bcast_subset_async_delayed bcast_subset_async_delayed.o

bcast_subset_async_early: bcast_subset_async_early.o
	$(CHARMC) -language charm++ -o bcast_subset_async_early bcast_subset_async_early.o

bcast_subset_async_early.o: bcast_subset_async.C cifiles
	$(CHARMC) -DEARLY_POST=1 -c bcast_subset_async.C -o bcast_subset_async_early.o

bcast_subset_async_late: bcast_subset_async_late.o
	$(CHARMC) -language charm++ -o bcast_subset_async_late bcast_subset_async_late.o

bcast_subset_async_late.o: bcast_subset_async.C cifiles
	$(CHARMC) -DLATE_POST=1 -c bcast_subset_async.C -o bcast_subset_async_late.o

bcast_subset_async_small: bcast_subset_async_small.o
	$(CHARMC) -language charm++ -o bcast_subset_async_small bcast_subset_async_small.o

bcast_subset_async_small.o: bcast_subset_async.C cifiles
	$(CHARMC) -DLATE_POST=1 -DSMALL_POST=1 -c bcast_subset_async.C -o bcast_subset_async_small.o

test: all
	$(call run, +p1 ./bcast_subset_async_delayed)
	$(call run, +p4 ./bcast_subset_async_delayed)
	$(call run, +p6 ./bcast_subset_async_delayed)
	$(call run, +p12 ./bcast_subset_async_delayed)
	$(call run, +p23 ./bcast_subset_async_delayed)
	$(call run, +p1 ./bcast_subset_async_early)
	$(call run, +p4 ./bcast_subset_async_early)
	$(call run, +p6 ./bcast_subset_async_early)
	$(call run, +p12 ./bcast_subset_async_early)
	$(call run, +p23 ./bcast_subset_async_early)
	$(call run, +p1 ./bcast_subset_async_late)
	$(call run, +p4 ./bcast_subset_async_late)
	$(call run, +p6 ./bcast_subset_async_late)
	$(call run, +p1 ./bcast_subset_async_small)
	$(call run, +p4 ./bcast_subset_async_small)
ifeq ($(CMK_USE_CMA),1)
	$(call run, +p4 ./bcast_subset_async_delayed +noCMAForZC)
	$(call run, +p6 ./bcast_subset_async_delayed +noCMAForZC)
	$(call run, +p4 ./bcast_subset_async_early +noCMAForZC)
	$(call run, +p6 ./bcast_subset_async_early +noCMAForZC)
	$(call run, +p4 ./bcast_subset_async_late +noCMAForZC)
endif

testp: all
	$(call run, +p$(P) ./bcast_subset_async_delayed )
	$(call run, +p$(P) ./bcast_subset_async_early )
	$(call run, +p$(P) ./bcast_subset_async_late )
	$(call run, +p$(P) ./bcast_subset_async_small )
ifeq ($(CMK_USE_CMA),1)
	$(call run, +p$(P) ./bcast_subset_async_delayed +noCMAForZC)
	$(call run, +p$(P) ./bcast_subset_async_early +noCMAForZC)
endif

smptest: all
	$(call run, +p2 ./bcast_subset_async_delayed ++ppn 2)
	$(call run, +p4 ./bcast_subset_async_delayed ++ppn 2)
	$(call run, +p2 ./bcast_subset_async_early ++ppn 2)
	$(call run, +p4 ./bcast_subset_async_early ++ppn 2)
	$(call run, +p4 ./bcast_subset_async_late ++ppn 2)
	$(call run, +p4 ./bcast_subset_async_small ++ppn 2)
ifeq ($(CMK_USE_CMA),1)
	$(call run, +p2 ./bcast_subset_async_delayed +noCMAForZC ++ppn 2)
	$(call run, +p4 ./bcast_subset_async_delayed +noCMAForZC ++ppn 2)
	$(call run, +p2 ./bcast_subset_async_early +noCMAForZC ++ppn 2)
	$(call run, +p4 ./bcast_subset_async_early +noCMAForZC ++ppn 2)
endif

clean:
	rm -f *.decl.h *.def.h *.o
	rm -f bcast_subset_async_early bcast_subset_async_delayed bcast_subset_async_late bcast_subset_async_small charmrun cifiles
