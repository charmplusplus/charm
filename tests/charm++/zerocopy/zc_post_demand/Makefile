-include ../../../common.mk
-include ../../../../include/conv-mach-opt.mak
CHARMDIR = ../../../..
CHARMC = $(CHARMDIR)/bin/charmc $(OPTS)

all: zc_post_demand

zc_post_demand: zc_post_demand.C zc_post_demand.decl.h
	$(CHARMC) -language charm++ -o zc_post_demand zc_post_demand.C

zc_post_demand.decl.h: zc_post_demand.ci
	$(CHARMC) zc_post_demand.ci

# The first message to each B[i] demand-creates it; with more PEs than one,
# the elements sit on every PE, and with TESTRUN_PROCS=2 on both processes.
# With -next, A[i] sends to B[i+1], from another PE; with TESTRUN_PROCS=2 the
# messages to the even-numbered B[j] cross processes.
test: all
	$(call run, +p1 ./zc_post_demand 4 3)
	$(call run, +p4 ./zc_post_demand 16 3)
	$(call run, +p4 ./zc_post_demand 16 3 16)
	$(call run, +p4 ./zc_post_demand -next 16 3)

testp: all
	$(call run, +p$(P) ./zc_post_demand $$(( 4 * $(P) )) 3)

smptest: all
	$(call run, +p4 ./zc_post_demand 16 3 ++ppn 2)

clean:
	rm -f *.decl.h *.def.h *.o zc_post_demand charmrun
