-include ../../../../common.mk
-include ../../../../../include/conv-mach-opt.mak
CHARMC = ../../../../../bin/charmc $(OPTS)

all: bcast_sdag_post

bcast_sdag_post.decl.h bcast_sdag_post.def.h: bcast_sdag_post.ci
	$(CHARMC) bcast_sdag_post.ci

bcast_sdag_post: bcast_sdag_post.C bcast_sdag_post.decl.h bcast_sdag_post.def.h
	$(CHARMC) -language charm++ bcast_sdag_post.C -o bcast_sdag_post

# +bcastEpochBits 8 cleans the array's stored broadcasts every 32 broadcasts,
# which the memory check needs (see bcast_sdag_post.C).
test: all
	$(call run, +p1 ./bcast_sdag_post +bcastEpochBits 8)
	$(call run, +p2 ./bcast_sdag_post +bcastEpochBits 8)
	$(call run, +p4 ./bcast_sdag_post +bcastEpochBits 8)

testp: all
	$(call run, +p$(P) ./bcast_sdag_post +bcastEpochBits 8)

smptest: all
	$(call run, +p4 ./bcast_sdag_post +bcastEpochBits 8 ++ppn 2)

clean:
	rm -f *.decl.h *.def.h *.o bcast_sdag_post charmrun
