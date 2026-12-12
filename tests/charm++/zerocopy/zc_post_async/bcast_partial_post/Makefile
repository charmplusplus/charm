-include ../../../../common.mk
-include ../../../../../include/conv-mach-opt.mak
CHARMC = ../../../../../bin/charmc $(OPTS)

all: bcast_partial_post

bcast_partial_post.decl.h bcast_partial_post.def.h: bcast_partial_post.ci
	$(CHARMC) bcast_partial_post.ci

bcast_partial_post: bcast_partial_post.C bcast_partial_post.decl.h bcast_partial_post.def.h
	$(CHARMC) -language charm++ bcast_partial_post.C -o bcast_partial_post

PARTIAL_MSG = Partial async posting of buffers is currently not supported
LARGER_INLINE_MSG = Posted buffer for [ab] is larger than the buffer the first receiver of the broadcast posted
LARGER_LATE_MSG = larger than the [0-9]* bytes the first receiver of the broadcast posted

# $(1): a mode that must exit nonzero and print $(2). One PE, one process: the
# test needs two elements on the same PE.
define expect_abort
	@TESTRUN_PROCS=1 $(call run, +p1 ./bcast_partial_post $(1) ) > abort-$(1).out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then \
	  cat abort-$(1).out; echo "bcast_partial_post $(1): expected a nonzero exit"; exit 1; \
	elif ! grep "$(2)" abort-$(1).out > /dev/null; then \
	  cat abort-$(1).out; echo "bcast_partial_post $(1): abort message missing"; exit 1; \
	else \
	  echo "bcast_partial_post $(1) passed (exit $$rc)"; \
	fi
endef

test: all
	$(call expect_abort,partial,$(PARTIAL_MSG))
	$(call expect_abort,larger-inline,$(LARGER_INLINE_MSG))
	$(call expect_abort,larger-late,$(LARGER_LATE_MSG))

testp: test

smptest: test

clean:
	rm -f *.decl.h *.def.h *.o bcast_partial_post charmrun abort-*.out
