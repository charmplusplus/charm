-include ../../../common.mk
-include ../../../../include/conv-mach-opt.mak
CHARMDIR = ../../../..
CHARMC = $(CHARMDIR)/bin/charmc $(OPTS)

all: bcast_post_many

OBJS = bcast_post_many.o

bcast_post_many: $(OBJS)
	$(CHARMC) -language charm++ -o bcast_post_many $(OBJS)

cifiles: bcast_post_many.ci
	$(CHARMC)  bcast_post_many.ci
	touch cifiles

bcast_post_many.o: bcast_post_many.C cifiles
	$(CHARMC) -c bcast_post_many.C

test: all
	$(call run, +p2 ./bcast_post_many d 50)
	$(call run, +p4 ./bcast_post_many d 50)
	$(call run, +p2 ./bcast_post_many s 50)
	$(call run, +p4 ./bcast_post_many s 50)
	$(call run, +p2 ./bcast_post_many e 20)
	$(call run, +p4 ./bcast_post_many e 20)
	$(call run, +p1 ./bcast_post_many h 20)
	$(call run, +p6 ./bcast_post_many d 50)
	$(call run, +p1 ./bcast_post_many l 20)
	$(call run, +p4 ./bcast_post_many l 20)
	$(call run, +p1 ./bcast_post_many l 20 x)
	$(call run, +p4 ./bcast_post_many l 20 x)
	$(call run, +p2 ./bcast_post_many l 20 g)
	$(call run, +p4 ./bcast_post_many l 20 g)
	$(call run, +p2 ./bcast_post_many l 20 m)

testp: all

smptest: all

clean:
	rm -f *.decl.h *.def.h *.o
	rm -f bcast_post_many charmrun cifiles
