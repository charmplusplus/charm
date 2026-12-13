-include ../../../../common.mk
-include ../../../../../include/conv-mach-opt.mak
CHARMC = ../../../../../bin/charmc $(OPTS)

all: bcast_one_elem

bcast_one_elem.decl.h bcast_one_elem.def.h: bcast_one_elem.ci
	$(CHARMC) bcast_one_elem.ci

bcast_one_elem: bcast_one_elem.C bcast_one_elem.decl.h bcast_one_elem.def.h
	$(CHARMC) -language charm++ bcast_one_elem.C -o bcast_one_elem

# +bcastEpochBits 8 cleans the array's stored broadcasts every 32 broadcasts,
# which the memory check needs (see bcast_one_elem.C).
test: all
	$(call run, +p1 ./bcast_one_elem +bcastEpochBits 8)
	$(call run, +p2 ./bcast_one_elem +bcastEpochBits 8)
	$(call run, +p4 ./bcast_one_elem +bcastEpochBits 8)

testp: all
	$(call run, +p$(P) ./bcast_one_elem +bcastEpochBits 8)

smptest: all
	$(call run, +p2 ./bcast_one_elem +bcastEpochBits 8 ++ppn 1)

clean:
	rm -f *.decl.h *.def.h *.o bcast_one_elem charmrun
