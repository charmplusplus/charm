-include ../../../common.mk
-include ../../../../include/conv-mach-opt.mak
CHARMDIR = ../../../..
CHARMC = $(CHARMDIR)/bin/charmc $(OPTS)

all: zc_post_migrate

OBJS = zc_post_migrate.o

zc_post_migrate: $(OBJS)
	$(CHARMC) -language charm++ -o zc_post_migrate $(OBJS) -module CommonLBs

cifiles: zc_post_migrate.ci
	$(CHARMC)  zc_post_migrate.ci
	touch cifiles

zc_post_migrate.o: zc_post_migrate.C cifiles
	$(CHARMC) -c zc_post_migrate.C

# Two processes: the element moves between processes, and the transfers are
# CMA or RDMA gets instead of copies. Not run where RUN_PROCS is empty.
ifeq ($(CMK_GDIR),reconverse)
RUN_PROCS = TESTRUN_PROCS=2
endif

# "lb" adds a phase in which a load balancer orders the move.
test: all
	$(call run, +p2 ./zc_post_migrate 4)
	$(call run, +p2 ./zc_post_migrate 2 lb +balancer RotateLB)
ifneq ($(RUN_PROCS),)
	$(RUN_PROCS) $(call run, +p2 ./zc_post_migrate 4)
	$(RUN_PROCS) $(call run, +p2 ./zc_post_migrate 2 lb +balancer RotateLB)
endif

testp: all
	$(call run, +p$(P) ./zc_post_migrate 4)

smptest: all
	$(call run, +p2 ./zc_post_migrate 4 ++ppn 2)

clean:
	rm -f *.decl.h *.def.h *.o
	rm -f zc_post_migrate charmrun cifiles
