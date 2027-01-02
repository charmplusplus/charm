-include ../../common.mk
CHARMDIR = ../../..
CHARMC = $(CHARMDIR)/bin/charmc $(OPTS)
# The build directory: the tree's bin is a link into it.
BUILDDIR = $(realpath $(CHARMDIR)/bin/..)

OBJS = driver.o side.o converse_cases.o plain.o zerocopy.o direct.o region.o patterns.o

all: commbench

commbench: $(OBJS)
	$(CHARMC) -language charm++ -o commbench $(OBJS)

commbench.decl.h commbench.def.h: commbench.ci
	$(CHARMC) commbench.ci

# Commits and the build target, embedded in every run record. Rewritten on
# each make, but only touched when the contents change.
build_info.h: FORCE
	@{ \
	  echo '#define COMMBENCH_CHARM_COMMIT "'$$(git -C $(CHARMDIR) rev-parse --short=9 HEAD 2>/dev/null || echo unknown)'"'; \
	  echo '#define COMMBENCH_CHARM_DIRTY '$$(git -C $(CHARMDIR) diff --quiet HEAD -- src contrib 2>/dev/null && echo 0 || echo 1); \
	  echo '#define COMMBENCH_RECONVERSE_COMMIT "'$$(git -C $(CHARMDIR)/contrib/reconverse rev-parse --short=7 HEAD 2>/dev/null || echo unknown)'"'; \
	  echo '#define COMMBENCH_LCI_COMMIT "'$$(git -C $(BUILDDIR)/_deps/lci-src rev-parse --short=8 HEAD 2>/dev/null || echo unknown)'"'; \
	  echo '#define COMMBENCH_BUILD_TARGET "'$(notdir $(BUILDDIR))'"'; \
	  echo '#define COMMBENCH_LCI_PACKET_SIZE '$$(sed -n 's/^LCI_PACKET_SIZE_DEFAULT:STRING=//p' $(BUILDDIR)/CMakeCache.txt 2>/dev/null | grep . || echo 0); \
	  echo '#define COMMBENCH_LCI_WITH_SHM '$$(sed -n 's/^LCI_WITH_SHM:BOOL=//p' $(BUILDDIR)/CMakeCache.txt 2>/dev/null | grep -qix on && echo 1 || echo 0); \
	} > build_info.h.tmp
	@cmp -s build_info.h.tmp build_info.h || mv build_info.h.tmp build_info.h
	@rm -f build_info.h.tmp

FORCE:

HEADERS = commbench.h commbench.decl.h

driver.o: driver.C endpoints.h patterns.h build_info.h commbench.def.h $(HEADERS)
	$(CHARMC) -c driver.C

side.o: side.C build_info.h $(HEADERS)
	$(CHARMC) -c side.C

converse_cases.o: converse_cases.C $(HEADERS)
	$(CHARMC) -c converse_cases.C

plain.o: cases/plain.C $(HEADERS)
	$(CHARMC) -I. -c cases/plain.C -o plain.o

zerocopy.o: cases/zerocopy.C $(HEADERS)
	$(CHARMC) -I. -c cases/zerocopy.C -o zerocopy.o

direct.o: cases/direct.C $(HEADERS)
	$(CHARMC) -I. -c cases/direct.C -o direct.o

region.o: cases/region.C $(HEADERS)
	$(CHARMC) -I. -c cases/region.C -o region.o

patterns.o: patterns.C $(HEADERS)
	$(CHARMC) -c patterns.C

# A short smoke run: every case, two sizes, one repeat; then array-element
# regions under +region_messages, whose puts must go as messages (path
# charm_message, region_msgs_sent counted); then both patterns on 6 PEs (a
# 3x2x1 grid: 3 wide, where a piece sent to the wrong neighbor shows; 6 also
# divides into 2 processes, so the rows run with TESTRUN_PROCS=2 as well),
# every method, one size. A run exits 1 if validation fails. commbench is not
# in CI's TEST_DIRS. (No commas inside $(call run, ...): make would split the
# argument there.)
test: all
	$(call run, ./commbench +p2 --sizes 8 --extra-sizes 8097 --reps 1 --sample-time 0.001 --out test-run.jsonl)
	$(call run, ./commbench +p2 --entities array --methods region --sizes 8 --reps 1 --sample-time 0.001 --out test-msg.jsonl +region_messages)
	@grep -q '"region_path":"charm_message"' test-msg.jsonl && grep -q '"region_msgs_sent":[1-9]' test-msg.jsonl || \
	  { cat test-msg.jsonl; echo "commbench +region_messages: no sample on path charm_message with puts sent as messages"; exit 1; }
	$(call run, ./commbench +p6 --pattern halo3d --sizes 8 --reps 1 --sample-time 0.001 --out test-halo3d.jsonl)
	$(call run, ./commbench +p6 --pattern transpose --sizes 8 --reps 1 --sample-time 0.001 --out test-transpose.jsonl)

clean:
	rm -f *.decl.h *.def.h *.o commbench charmrun build_info.h build_info.h.tmp test-run.jsonl test-msg.jsonl test-halo3d.jsonl test-transpose.jsonl

.PHONY: all test clean FORCE
