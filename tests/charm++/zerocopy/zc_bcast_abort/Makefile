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
# $(1): the entry method, $(2): group or nodegroup, $(3): the index
ELEM_MSG = A send to the entry method $(1) through a $(2) element proxy (or callback) with index $(3)
NOREG_MSG = The source of parameter d of the entry method Arr::$(1) was made with CK_BUFFER_NOREG, which cannot be used for zerocopy; use CK_BUFFER_REG, CK_BUFFER_UNREG or CK_BUFFER_PREREG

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
	$(call expect_abort,group_elem_all_post,$(call ELEM_MSG,Grp::recv,group,-3))
	$(call expect_abort,group_elem_all_nocopy,$(call ELEM_MSG,Grp::recvNocopy,group,-3))
	$(call expect_abort,nodegroup_elem_all_post,$(call ELEM_MSG,NodeGrp::recv,nodegroup,-3))
	$(call expect_abort,nodegroup_elem_all_nocopy,$(call ELEM_MSG,NodeGrp::recvNocopy,nodegroup,-3))
	$(call expect_abort,group_elem_others_post,$(call ELEM_MSG,Grp::recv,group,-2))
	$(call expect_abort,group_elem_all_plain,$(call ELEM_MSG,Grp::plain,group,-3))
	$(call expect_abort,nodegroup_elem_all_plain,$(call ELEM_MSG,NodeGrp::plain,nodegroup,-3))
	$(call expect_abort,noreg_post,$(call NOREG_MSG,recv))
	$(call expect_abort,noreg_nocopy,$(call NOREG_MSG,recvNocopy))
	$(call expect_abort,noreg_bcast,$(call NOREG_MSG,recvNocopy))

testp: all
	$(call run, +p$(P) ./zc_bcast_abort pass )

smptest: all
	$(call run, +p4 ./zc_bcast_abort pass )

clean:
	rm -f *.decl.h *.def.h *.o zc_bcast_abort charmrun abort-*.out
