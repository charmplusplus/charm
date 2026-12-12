-include ../../../../common.mk
-include ../../../../../include/conv-mach-opt.mak
CHARMC = ../../../../../bin/charmc $(OPTS)

all: bcast_partial_post

bcast_partial_post.decl.h bcast_partial_post.def.h: bcast_partial_post.ci
	$(CHARMC) bcast_partial_post.ci

bcast_partial_post: bcast_partial_post.C bcast_partial_post.decl.h bcast_partial_post.def.h
	$(CHARMC) -language charm++ bcast_partial_post.C -o bcast_partial_post

PARTIAL_MSG = Partial async posting of buffers is currently not supported

# The run must exit nonzero and print PARTIAL_MSG. One PE, one process: the
# test needs two elements on the same PE.
test: all
	@TESTRUN_PROCS=1 $(call run, +p1 ./bcast_partial_post ) > partial.out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then \
	  cat partial.out; echo "bcast_partial_post: expected a nonzero exit"; exit 1; \
	elif ! grep "$(PARTIAL_MSG)" partial.out > /dev/null; then \
	  cat partial.out; echo "bcast_partial_post: abort message missing"; exit 1; \
	else \
	  echo "bcast_partial_post passed (exit $$rc)"; \
	fi

testp: test

smptest: test

clean:
	rm -f *.decl.h *.def.h *.o bcast_partial_post charmrun partial.out
