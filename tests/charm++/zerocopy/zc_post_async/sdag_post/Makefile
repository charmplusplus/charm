-include ../../../../common.mk
-include ../../../../../include/conv-mach-opt.mak
CHARMC = ../../../../../bin/charmc $(OPTS)

all: sdag_post

sdag_post.decl.h sdag_post.def.h: sdag_post.ci
	$(CHARMC) sdag_post.ci

sdag_post: sdag_post.C sdag_post.decl.h sdag_post.def.h
	$(CHARMC) -language charm++ sdag_post.C -o sdag_post

# +bcastEpochBits 8 cleans the array's stored broadcasts every 32 broadcasts,
# which the memory check needs (see sdag_post.C).
test: all
	$(call run, +p1 ./sdag_post +bcastEpochBits 8)
	$(call run, +p2 ./sdag_post +bcastEpochBits 8)
	$(call run, +p4 ./sdag_post +bcastEpochBits 8)

testp: all
	$(call run, +p$(P) ./sdag_post +bcastEpochBits 8)

smptest: all
	$(call run, +p4 ./sdag_post +bcastEpochBits 8 ++ppn 2)

clean:
	rm -f *.decl.h *.def.h *.o sdag_post charmrun
