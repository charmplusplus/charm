-include ../../../../common.mk
-include ../../../../../include/conv-mach-opt.mak
CHARMDIR = ../../../../../
CHARMC = $(CHARMDIR)/bin/charmc $(OPTS)

all: post_early_late_delayed post_early_late_early post_early_late_late post_early_late_small

cifiles: post_early_late.ci
	$(CHARMC)  post_early_late.ci
	touch cifiles

post_early_late_delayed.o: post_early_late.C cifiles
	$(CHARMC) -DDELAYED_POST=1 -c post_early_late.C -o post_early_late_delayed.o

post_early_late_delayed: post_early_late_delayed.o
	$(CHARMC) -language charm++ -o post_early_late_delayed post_early_late_delayed.o

post_early_late_early: post_early_late_early.o
	$(CHARMC) -language charm++ -o post_early_late_early post_early_late_early.o

post_early_late_early.o: post_early_late.C cifiles
	$(CHARMC) -DEARLY_POST=1 -c post_early_late.C -o post_early_late_early.o

post_early_late_late: post_early_late_late.o
	$(CHARMC) -language charm++ -o post_early_late_late post_early_late_late.o

post_early_late_late.o: post_early_late.C cifiles
	$(CHARMC) -DLATE_POST=1 -c post_early_late.C -o post_early_late_late.o

post_early_late_small: post_early_late_small.o
	$(CHARMC) -language charm++ -o post_early_late_small post_early_late_small.o

post_early_late_small.o: post_early_late.C cifiles
	$(CHARMC) -DLATE_POST=1 -DSMALL_POST=1 -c post_early_late.C -o post_early_late_small.o

test: all
	$(call run, +p1 ./post_early_late_delayed)
	$(call run, +p4 ./post_early_late_delayed)
	$(call run, +p6 ./post_early_late_delayed)
	$(call run, +p12 ./post_early_late_delayed)
	$(call run, +p23 ./post_early_late_delayed)
	$(call run, +p1 ./post_early_late_early)
	$(call run, +p4 ./post_early_late_early)
	$(call run, +p6 ./post_early_late_early)
	$(call run, +p12 ./post_early_late_early)
	$(call run, +p23 ./post_early_late_early)
	$(call run, +p1 ./post_early_late_late)
	$(call run, +p4 ./post_early_late_late)
	$(call run, +p6 ./post_early_late_late)
	$(call run, +p1 ./post_early_late_small)
	$(call run, +p4 ./post_early_late_small)
ifeq ($(CMK_USE_CMA),1)
	$(call run, +p4 ./post_early_late_delayed +noCMAForZC)
	$(call run, +p6 ./post_early_late_delayed +noCMAForZC)
	$(call run, +p4 ./post_early_late_early +noCMAForZC)
	$(call run, +p6 ./post_early_late_early +noCMAForZC)
	$(call run, +p4 ./post_early_late_late +noCMAForZC)
endif

testp: all
	$(call run, +p$(P) ./post_early_late_delayed )
	$(call run, +p$(P) ./post_early_late_early )
	$(call run, +p$(P) ./post_early_late_late )
	$(call run, +p$(P) ./post_early_late_small )
ifeq ($(CMK_USE_CMA),1)
	$(call run, +p$(P) ./post_early_late_delayed +noCMAForZC)
	$(call run, +p$(P) ./post_early_late_early +noCMAForZC)
endif

smptest: all
	$(call run, +p2 ./post_early_late_delayed ++ppn 2)
	$(call run, +p4 ./post_early_late_delayed ++ppn 2)
	$(call run, +p2 ./post_early_late_early ++ppn 2)
	$(call run, +p4 ./post_early_late_early ++ppn 2)
	$(call run, +p4 ./post_early_late_late ++ppn 2)
	$(call run, +p4 ./post_early_late_small ++ppn 2)
ifeq ($(CMK_USE_CMA),1)
	$(call run, +p2 ./post_early_late_delayed +noCMAForZC ++ppn 2)
	$(call run, +p4 ./post_early_late_delayed +noCMAForZC ++ppn 2)
	$(call run, +p2 ./post_early_late_early +noCMAForZC ++ppn 2)
	$(call run, +p4 ./post_early_late_early +noCMAForZC ++ppn 2)
endif

clean:
	rm -f *.decl.h *.def.h *.o
	rm -f post_early_late_early post_early_late_delayed post_early_late_late post_early_late_small charmrun cifiles
