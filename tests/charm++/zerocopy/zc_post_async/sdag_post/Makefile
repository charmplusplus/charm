-include ../../../../common.mk
-include ../../../../../include/conv-mach-opt.mak
CHARMC = ../../../../../bin/charmc $(OPTS)

all: sdag_post

sdag_post.decl.h sdag_post.def.h: sdag_post.ci
	$(CHARMC) sdag_post.ci

sdag_post: sdag_post.C sdag_post.decl.h sdag_post.def.h
	$(CHARMC) -language charm++ sdag_post.C -o sdag_post

# -writelen must abort with this message. One process: an abort in one
# process of an lcrun job may leave the other running.
WRITELEN_MSG = Zero-copy post: the post entry method changed the length parameter of Elem::recv, operation 0: posted 1028 bytes, sent 1024

# +bcastEpochBits 8 cleans the array's stored broadcasts every 32 broadcasts,
# which the memory check needs (see sdag_post.C).
test: all
	$(call run, +p1 ./sdag_post +bcastEpochBits 8)
	$(call run, +p2 ./sdag_post +bcastEpochBits 8)
	$(call run, +p4 ./sdag_post +bcastEpochBits 8)
	@TESTRUN_PROCS=1 $(call run, +p2 ./sdag_post -writelen) > abort-writelen.out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then cat abort-writelen.out; echo "sdag_post -writelen: expected a nonzero exit"; exit 1; \
	elif ! grep "$(WRITELEN_MSG)" abort-writelen.out > /dev/null; then cat abort-writelen.out; echo "sdag_post -writelen: abort message missing"; exit 1; \
	else echo "sdag_post -writelen passed (exit $$rc)"; fi

testp: all
	$(call run, +p$(P) ./sdag_post +bcastEpochBits 8)

smptest: all
	$(call run, +p4 ./sdag_post +bcastEpochBits 8 ++ppn 2)

clean:
	rm -f *.decl.h *.def.h *.o sdag_post charmrun *.out
