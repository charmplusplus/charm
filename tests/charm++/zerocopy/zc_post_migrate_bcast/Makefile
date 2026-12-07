-include ../../../common.mk
-include ../../../../include/conv-mach-opt.mak
CHARMDIR = ../../../..
CHARMC = $(CHARMDIR)/bin/charmc $(OPTS)

all: zc_post_migrate_bcast

OBJS = zc_post_migrate_bcast.o

zc_post_migrate_bcast: $(OBJS)
	$(CHARMC) -language charm++ -o zc_post_migrate_bcast $(OBJS)

cifiles: zc_post_migrate_bcast.ci
	$(CHARMC)  zc_post_migrate_bcast.ci
	touch cifiles

zc_post_migrate_bcast.o: zc_post_migrate_bcast.C cifiles
	$(CHARMC) -c zc_post_migrate_bcast.C

# Two processes: elements move between processes, and the transfers are CMA or
# RDMA gets instead of copies. Not run where RUN_PROCS is empty.
ifeq ($(CMK_GDIR),reconverse)
RUN_PROCS = TESTRUN_PROCS=2
endif

# Arguments: scenario (see zc_post_migrate_bcast.C), iterations.
test: all
	$(call run, +p2 ./zc_post_migrate_bcast bcastmove 3)
	$(call run, +p4 ./zc_post_migrate_bcast bcastmove 3)
	$(call run, +p2 ./zc_post_migrate_bcast p2pheld 3)
	$(call run, +p4 ./zc_post_migrate_bcast p2pheld 3)
	$(call run, +p2 ./zc_post_migrate_bcast two 2)
	$(call run, +p2 ./zc_post_migrate_bcast arrive-xz 2)
	$(call run, +p2 ./zc_post_migrate_bcast arrive-zx 2)
	$(call run, +p2 ./zc_post_migrate_bcast insert 2)
	$(call run, +p2 ./zc_post_migrate_bcast keep 3)
	$(call run, +p2 ./zc_post_migrate_bcast relay 3)
	$(call run, +p4 ./zc_post_migrate_bcast relay 3)
ifneq ($(RUN_PROCS),)
	$(RUN_PROCS) $(call run, +p2 ./zc_post_migrate_bcast bcastmove 3)
	$(RUN_PROCS) $(call run, +p4 ./zc_post_migrate_bcast bcastmove 3)
	$(RUN_PROCS) $(call run, +p2 ./zc_post_migrate_bcast p2pheld 3)
	$(RUN_PROCS) $(call run, +p4 ./zc_post_migrate_bcast p2pheld 3)
	$(RUN_PROCS) $(call run, +p2 ./zc_post_migrate_bcast two 2)
	$(RUN_PROCS) $(call run, +p2 ./zc_post_migrate_bcast arrive-xz 2)
	$(RUN_PROCS) $(call run, +p2 ./zc_post_migrate_bcast arrive-zx 2)
	$(RUN_PROCS) $(call run, +p2 ./zc_post_migrate_bcast insert 2)
	$(RUN_PROCS) $(call run, +p2 ./zc_post_migrate_bcast keep 3)
	$(RUN_PROCS) $(call run, +p4 ./zc_post_migrate_bcast relay 3)
endif

testp: all
	$(call run, +p$(P) ./zc_post_migrate_bcast bcastmove 3)
	$(call run, +p$(P) ./zc_post_migrate_bcast p2pheld 3)

smptest: all
	$(call run, +p2 ./zc_post_migrate_bcast bcastmove 3 ++ppn 2)
	$(call run, +p4 ./zc_post_migrate_bcast p2pheld 3 ++ppn 2)

clean:
	rm -f *.decl.h *.def.h *.o
	rm -f zc_post_migrate_bcast charmrun cifiles
