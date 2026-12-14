-include ../../../common.mk
-include ../../../../include/conv-mach-opt.mak
CHARMC = ../../../../bin/charmc $(OPTS)

all: zc_bcast_abort

zc_bcast_abort.decl.h zc_bcast_abort.def.h: zc_bcast_abort.ci
	$(CHARMC) zc_bcast_abort.ci

zc_bcast_abort: zc_bcast_abort.C zc_bcast_abort.decl.h zc_bcast_abort.def.h
	$(CHARMC) -language charm++ zc_bcast_abort.C -o zc_bcast_abort

POST_MSG = A broadcast, section multicast, or group send to a list of PEs or a CmiGroup to the entry method $(1)::recv, which has nocopypost parameters
NOCOPY_MSG = A section multicast to the entry method $(1)::recvNocopy, which has nocopy parameters
MULTI_MSG = A group send to a list of PEs or a CmiGroup to the entry method Grp::recvNocopy, which has nocopy parameters
# $(1): the entry method, $(2): group or nodegroup, $(3): the index, $(4): the advice
ELEM_MSG = A send to the entry method $(1) through a $(2) element proxy with index $(3): zero-copy parameters (nocopy, nocopypost, nocopydevice) need a single receiver. $(4)
# $(1): group or nodegroup
POST_ADVICE = For a broadcast, call an entry method without nocopypost or nocopydevice parameters on the $(1) proxy.
NOCOPY_ADVICE = For a broadcast, call the same entry method on the $(1) proxy.

# $(1): a mode that must exit nonzero and print $(2). The sender aborts before
# any message is sent, so one process is enough.
define expect_abort
	@TESTRUN_PROCS=1 $(call run, +p2 ./zc_bcast_abort $(1) ) > abort-$(1).out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then \
	  cat abort-$(1).out; echo "zc_bcast_abort $(1): expected a nonzero exit"; exit 1; \
	elif ! grep "$(2)" abort-$(1).out > /dev/null; then \
	  cat abort-$(1).out; echo "zc_bcast_abort $(1): abort message missing"; exit 1; \
	else \
	  echo "zc_bcast_abort $(1) passed (exit $$rc)"; \
	fi
endef

# $(1): an element mode, $(2): its entry method, $(3): group or nodegroup, $(4): the advice.
# Every negative index: CK_PE_ALL (-3), CK_PE_ALL_BUT_ME (-2), CK_PE_ANY (-1), -4.
define expect_abort_elem
	@for i in -3 -2 -1 -4; do \
	  TESTRUN_PROCS=1 $(call run, +p2 ./zc_bcast_abort $(1) $$i ) > abort-$(1)$$i.out 2>&1; rc=$$?; \
	  if [ $$rc -eq 0 ]; then \
	    cat abort-$(1)$$i.out; echo "zc_bcast_abort $(1) $$i: expected a nonzero exit"; exit 1; \
	  elif ! grep "$(call ELEM_MSG,$(2),$(3),$$i,$(4))" abort-$(1)$$i.out > /dev/null; then \
	    cat abort-$(1)$$i.out; echo "zc_bcast_abort $(1) $$i: abort message missing"; exit 1; \
	  else \
	    echo "zc_bcast_abort $(1) $$i passed (exit $$rc)"; \
	  fi; \
	done
endef

test: all
	$(call run, +p1 ./zc_bcast_abort pass )
	$(call run, +p4 ./zc_bcast_abort pass )
	$(call expect_abort,array,$(call POST_MSG,Arr))
	$(call expect_abort,group,$(call POST_MSG,Grp))
	$(call expect_abort,nodegroup,$(call POST_MSG,NodeGrp))
	$(call expect_abort,group_pes,$(call POST_MSG,Grp))
	$(call expect_abort,cmigroup,$(call POST_MSG,Grp))
	$(call expect_abort,section_post,$(call POST_MSG,Arr))
	$(call expect_abort,section_nocopy,$(call NOCOPY_MSG,Arr))
	$(call expect_abort,group_section_post,$(call POST_MSG,Grp))
	$(call expect_abort,group_section_nocopy,$(call NOCOPY_MSG,Grp))
	$(call expect_abort,nodegroup_section_post,$(call POST_MSG,NodeGrp))
	$(call expect_abort,nodegroup_section_nocopy,$(call NOCOPY_MSG,NodeGrp))
	$(call expect_abort,group_pes_nocopy,$(MULTI_MSG))
	$(call expect_abort,cmigroup_nocopy,$(MULTI_MSG))
	$(call expect_abort_elem,group_elem_post,Grp::recv,group,$(call POST_ADVICE,group))
	$(call expect_abort_elem,group_elem_nocopy,Grp::recvNocopy,group,$(call NOCOPY_ADVICE,group))
	$(call expect_abort_elem,nodegroup_elem_post,NodeGrp::recv,nodegroup,$(call POST_ADVICE,nodegroup))
	$(call expect_abort_elem,nodegroup_elem_nocopy,NodeGrp::recvNocopy,nodegroup,$(call NOCOPY_ADVICE,nodegroup))

testp: all
	$(call run, +p$(P) ./zc_bcast_abort pass )

smptest: all
	$(call run, +p4 ./zc_bcast_abort pass )

clean:
	rm -f *.decl.h *.def.h *.o zc_bcast_abort charmrun abort-*.out
