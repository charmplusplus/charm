-include ../../../common.mk
-include ../../../../include/conv-mach-opt.mak
CHARMDIR = ../../../..
CHARMC = $(CHARMDIR)/bin/charmc $(OPTS)

all: zc_post_exclusive

OBJS = zc_post_exclusive.o

zc_post_exclusive: $(OBJS)
	$(CHARMC) -language charm++ -o zc_post_exclusive $(OBJS)

cifiles: zc_post_exclusive.ci
	$(CHARMC)  zc_post_exclusive.ci
	touch cifiles

zc_post_exclusive.o: zc_post_exclusive.C cifiles
	$(CHARMC) -c zc_post_exclusive.C

# The test needs two PEs in process 0; with one PE per process it says so and
# passes.
test: all
	$(call run, +p2 ./zc_post_exclusive)
	$(call run, +p4 ./zc_post_exclusive)

testp: all
	$(call run, +p$(P) ./zc_post_exclusive)

smptest: all
	$(call run, +p4 ./zc_post_exclusive ++ppn 2)

clean:
	rm -f *.decl.h *.def.h *.o
	rm -f zc_post_exclusive charmrun cifiles
