-include ../../../common.mk
-include ../../../../include/conv-mach-opt.mak
CHARMDIR = ../../../..
CHARMC = $(CHARMDIR)/bin/charmc $(OPTS)

all: bcast_post_migrate

OBJS = bcast_post_migrate.o

bcast_post_migrate: $(OBJS)
	$(CHARMC) -language charm++ -o bcast_post_migrate $(OBJS)

cifiles: bcast_post_migrate.ci
	$(CHARMC)  bcast_post_migrate.ci
	touch cifiles

bcast_post_migrate.o: bcast_post_migrate.C cifiles
	$(CHARMC) -c bcast_post_migrate.C

test: all
	$(call run, +p2 ./bcast_post_migrate a +bcastEpochBits 8)
	$(call run, +p2 ./bcast_post_migrate b +bcastEpochBits 8)
	$(call run, +p3 ./bcast_post_migrate c +bcastEpochBits 8)

testp: all

smptest: all

clean:
	rm -f *.decl.h *.def.h *.o
	rm -f bcast_post_migrate charmrun cifiles
