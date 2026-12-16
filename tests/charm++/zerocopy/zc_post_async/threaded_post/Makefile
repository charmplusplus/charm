-include ../../../../common.mk
-include ../../../../../include/conv-mach-opt.mak
CHARMC = ../../../../../bin/charmc $(OPTS)

all: threaded_post

threaded_post.decl.h threaded_post.def.h: threaded_post.ci
	$(CHARMC) threaded_post.ci

threaded_post: threaded_post.C threaded_post.decl.h threaded_post.def.h
	$(CHARMC) -language charm++ threaded_post.C -o threaded_post

SUSPEND_MSG = The post entry method of the \[threaded\] entry method Solo::recv
BCAST_MSG = A broadcast, section multicast, or group send to a list of PEs or a CmiGroup to the entry method

# $(1) is a case that must exit nonzero and print $(2). Only suspend-in-post
# depends on error checking; without it the program says it skipped.
define expect_abort
	@TESTRUN_PROCS=1 $(call run, +p1 ./threaded_post $(1) ) > abort-$(1).out 2>&1; rc=$$?; \
	if grep "skipped" abort-$(1).out > /dev/null; then \
	  cat abort-$(1).out; \
	elif [ $$rc -eq 0 ]; then \
	  cat abort-$(1).out; echo "threaded_post $(1): expected a nonzero exit"; exit 1; \
	elif ! grep "$(2)" abort-$(1).out > /dev/null; then \
	  cat abort-$(1).out; echo "threaded_post $(1): abort message missing"; exit 1; \
	else \
	  echo "threaded_post $(1) passed (exit $$rc)"; \
	fi
endef

test: all
	$(call run, +p1 ./threaded_post )
	$(call run, +p2 ./threaded_post )
	$(call run, +p4 ./threaded_post )
	$(call expect_abort,suspend-in-post,$(SUSPEND_MSG))
	$(call expect_abort,bcast-array,$(BCAST_MSG) Elem::recv)
	$(call expect_abort,bcast-group,$(BCAST_MSG) Grp::recv)
	$(call expect_abort,bcast-nodegroup,$(BCAST_MSG) NGrp::recv)

testp: all
	$(call run, +p$(P) ./threaded_post )

smptest: all
	$(call run, +p4 ./threaded_post ++ppn 2)

clean:
	rm -f *.decl.h *.def.h *.o threaded_post charmrun abort-*.out
