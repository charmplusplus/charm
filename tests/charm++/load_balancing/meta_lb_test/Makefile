-include ../../../common.mk
CHARMC	= ../../../../bin/charmc $(OPTS)

# Found from this Makefile's real location, so a build directory's copy (a
# symlink into the source tree) finds the model files too.
RF_MODEL ?= $(dir $(realpath $(firstword $(MAKEFILE_LIST))))../../../../src/ck-ldb/rf_model
# The model reader needs zlib; builds without it (Windows) skip the model run.
HAVE_ZLIB := $(shell grep -c '^\#define CMK_USE_ZLIB 1' ../../../../include/conv-autoconfig.h 2>/dev/null)

all: period_selection contributors

# A run that must abort with a message matching $(2).
define aborts
	@TESTRUN_PROCS=1 $(call run, $(1)) > abort.out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then \
	  cat abort.out; echo "meta_lb_test $(1): expected a nonzero exit"; exit 1; \
	elif ! grep -q "$(2)" abort.out; then \
	  cat abort.out; echo "meta_lb_test $(1): abort message missing"; exit 1; \
	else \
	  echo "meta_lb_test $(1) aborted as expected (exit $$rc)"; rm -f abort.out; \
	fi
endef

period_selection: period_selection.decl.h period_selection.C
	$(CHARMC) period_selection.C -o period_selection -module TreeLB

period_selection.decl.h: period_selection.ci
	$(CHARMC) period_selection.ci

contributors: contributors.decl.h contributors.C
	$(CHARMC) contributors.C -o contributors -module TreeLB

contributors.decl.h: contributors.ci
	$(CHARMC) contributors.ci

# The -emptype lines leave one PE without objects, which MetaBalancer handles
# separately. The -move lines move an element in mid-epoch, which must keep its
# sample count: before its destination has sampled the index the element just
# sampled (first), at startup and after a step, onto a PE with elements and onto
# one without; after the iteration (after) onto a PE without elements, which
# has then contributed the next index empty. The -alone lines then move it off
# a PE it is alone on, which must go on contributing: one listed with PE 0 as
# empty earlier in the epoch, one not; one that has contributed nothing in the
# epoch (it contributes index 1 empty), and one whose registration reaches PE 0
# before the statistics of its index. The -insert line moves an element
# inserted after a step, which must keep the count it started with. The -ahead
# line moves an element onto a PE that has not resumed the step it has; with
# far it runs there past that PE's old period, with ring until it stops at the
# end of the PE's sample ring, with ringmove it then moves to a PE that has
# resumed and must be handed back there. The -destroy lines destroy the array, at the end
# and right after a resume: no more than one empty sample may follow. The
# -single lines have one element, which moves onto a PE that has contributed
# the next index empty (in epoch 0, and after a step before its PE has
# contributed index 1), or is destroyed and replaced on its PE: the other PEs
# must be asked for the indices after it. The -insert resume lines insert an
# element during a resume, with and without MetaBalancer. The -idle lines add
# one element per PE that does not use AtSync: with -emptype the PE that holds
# only that element must be handled as a PE without objects.
# The model lines have MetaBalancer pick the strategy with its
# random forest model (src/ck-ldb/rf_model).
# The contributors lines put elements that are non-migratable for a while
# (-pin), non-migratable throughout (-pinall) or without AtSync (-idle) beside
# the AtSync elements; a PE must close an index once its AtSync elements have
# sampled it, with and without +LBObjOnly. With -drop a pinned element leaves
# while the index waits for it, and with -extra elements with and without
# AtSync are inserted then. A barrier client added with
# LBManager::AddLocalBarrierClient is refused under +MetaLB [combo M150].
test: period_selection contributors
	$(call run, +p1 ./period_selection +balancer RotateLB +MetaLB +LBObjOnly)
	$(call run, +p2 ./period_selection +balancer RotateLB +MetaLB +LBObjOnly)
	$(call run, +p4 ./period_selection +balancer RotateLB +MetaLB +LBObjOnly)
	$(call run, +p4 ./period_selection -emptype -steps 3 +balancer RotateLB +MetaLB +LBObjOnly)
	$(call run, +p4 ./period_selection -emptype -steps 3 +balancer RotateLB +MetaLB +LBObjOnly +randomized_msgq)
	$(call run, +p4 ./period_selection -anylb -steps 3 -move 0 1 first full +balancer RotateLB +MetaLB +LBObjOnly)
	$(call run, +p4 ./period_selection -anylb -steps 3 -move 1 1 first full +balancer RotateLB +MetaLB +LBObjOnly)
	$(call run, +p4 ./period_selection -emptype -anylb -steps 3 -move 0 1 first empty +balancer RotateLB +MetaLB +LBObjOnly)
	$(call run, +p4 ./period_selection -emptype -anylb -steps 3 -move 0 1 after empty +balancer RotateLB +MetaLB +LBObjOnly)
	$(call run, +p4 ./period_selection -emptype -anylb -steps 3 -move 1 0 after empty +balancer RotateLB +MetaLB +LBObjOnly)
	$(call run, +p4 ./period_selection -emptype -anylb -steps 3 -move 1 1 after empty +balancer RotateLB +MetaLB +LBObjOnly)
	$(call run, +p4 ./period_selection -emptype -anylb -steps 3 -move 1 0 after empty -move 1 2 after full -alone +balancer RotateLB +MetaLB +LBObjOnly)
	$(call run, +p4 ./period_selection -emptype -anylb -steps 3 -move 1 0 after empty -move 2 1 after full -alone +balancer RotateLB +MetaLB +LBObjOnly)
	$(call run, +p4 ./period_selection -emptype -anylb -steps 3 -move 1 0 after empty -move 2 0 first full -alone +balancer RotateLB +MetaLB +LBObjOnly)
	$(call run, +p4 ./period_selection -emptype -anylb -steps 3 -move 1 0 after empty -move 2 1 first full -alone +balancer RotateLB +MetaLB +LBObjOnly)
	$(call run, +p4 ./period_selection -anylb -steps 3 -insert 1 1 -move 1 3 after full +balancer RotateLB +MetaLB +LBObjOnly)
	$(call run, +p4 ./period_selection -anylb -steps 3 -ahead +balancer RotateLB +MetaLB +LBObjOnly +LBNoSyncResume)
	$(call run, +p4 ./period_selection -destroy end +balancer RotateLB +MetaLB +LBObjOnly)
	$(call run, +p4 ./period_selection -emptype -anylb -steps 3 -destroy end +balancer RotateLB +MetaLB +LBObjOnly)
	$(call run, +p4 ./period_selection -destroy resume +balancer RotateLB +MetaLB +LBObjOnly)
	$(call run, +p4 ./period_selection -anylb -steps 3 -ahead far +balancer RotateLB +MetaLB +LBObjOnly +LBNoSyncResume)
	$(call run, +p4 ./period_selection -anylb -steps 3 -ahead ring +balancer RotateLB +MetaLB +LBObjOnly +LBNoSyncResume)
	$(call run, +p4 ./period_selection -anylb -steps 3 -ahead ringmove +balancer RotateLB +MetaLB +LBObjOnly +LBNoSyncResume)
	$(call run, +p4 ./period_selection -emptype -single -anylb -steps 1 -move 0 2 after empty +balancer RotateLB +MetaLB +LBObjOnly)
	$(call run, +p4 ./period_selection -emptype -single -anylb -steps 2 -move 1 0 after empty +balancer RotateLB +MetaLB +LBObjOnly)
	$(call run, +p4 ./period_selection -emptype -single -anylb -steps 2 -insert 1 2 -replace +balancer RotateLB +MetaLB +LBObjOnly)
	$(call run, +p4 ./period_selection -anylb -steps 3 -insert resume +balancer RotateLB +MetaLB +LBObjOnly)
	$(call run, +p4 ./period_selection -anylb -steps 3 -insert resume +balancer RotateLB +LBObjOnly)
	$(call run, +p4 ./period_selection -emptype -steps 3 -idle +balancer RotateLB +MetaLB +LBObjOnly)
	$(call run, +p4 ./period_selection -emptype -anylb -steps 3 -move 0 1 first empty -idle +balancer RotateLB +MetaLB +LBObjOnly)
	$(call run, +p4 ./period_selection -emptype -anylb -steps 3 -move 1 0 after empty -move 2 1 after full -alone -idle +balancer RotateLB +MetaLB +LBObjOnly)
	$(call run, +p1 ./contributors -pin 1 +balancer RotateLB +MetaLB +LBObjOnly)
	$(call run, +p2 ./contributors -pin 1 +balancer RotateLB +MetaLB +LBObjOnly)
	$(call run, +p4 ./contributors -pin 1 +balancer RotateLB +MetaLB +LBObjOnly)
	$(call run, +p4 ./contributors -pin 1 +balancer RotateLB +MetaLB)
	$(call run, +p4 ./contributors -pinall +balancer RotateLB +MetaLB +LBObjOnly)
	$(call run, +p1 ./contributors -idle +balancer RotateLB +MetaLB)
	$(call run, +p4 ./contributors -idle +balancer RotateLB +MetaLB)
	$(call run, +p4 ./contributors -pin 2 -drop +balancer RotateLB +MetaLB +LBObjOnly)
	$(call run, +p4 ./contributors -pin 2 -extra +balancer RotateLB +MetaLB)
ifeq ($(filter-out 0 1,$(TESTRUN_PROCS)),)
	$(call aborts,+p2 ./contributors -localclient +balancer RotateLB +MetaLB,AddLocalBarrierClient \[combo M150\])
endif
ifeq ($(HAVE_ZLIB),1)
	# The model's features need the recording of communication.
	$(call run, +p4 ./period_selection -steps 3 -anylb +MetaLB +MetaLBModelDir $(RF_MODEL) +LBObjOnly) > model.out 2>&1 || { cat model.out; exit 1; }
	cat model.out
	! grep "instrumentation for communication is off" model.out
	rm -f model.out
	$(call run, +p4 ./period_selection -emptype -steps 3 -anylb +MetaLB +MetaLBModelDir $(RF_MODEL) +LBObjOnly)
else
	@echo "meta_lb_test: skipping the random forest model run: Charm++ was built without zlib"
endif

testp: period_selection
	$(call run, +p$(P) ./period_selection +balancer RotateLB +MetaLB +LBObjOnly)

smptest: period_selection
	$(call run, +p2 ./period_selection +balancer RotateLB +MetaLB +LBObjOnly ++ppn 2)
	$(call run, +p4 ./period_selection +balancer RotateLB +MetaLB +LBObjOnly ++ppn 2)

clean:
	rm -rf *.decl.h *.def.h period_selection contributors charmrun abort.out

