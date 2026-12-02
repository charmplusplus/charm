-include ../../common.mk
CHARMC = ../../../bin/charmc $(OPTS)

PROGS = region_basic

all: $(PROGS)

# CommonLBs: a balancer that collects the communication graph (+LBCommOn)
region_basic: region_basic.o
	$(CHARMC) -language charm++ -o $@ region_basic.o -module CommonLBs

region_basic.decl.h: region_basic.ci
	$(CHARMC) region_basic.ci

region_basic.o: region_basic.C region_basic.decl.h
	$(CHARMC) -c region_basic.C

MIGRATE_MSG = regions migrate with milestone 2 of phase 4
ORIGIN_MSG = a target can be used only by the origin object it was made for

# $(1): a mode that must exit nonzero and print $(2). One process: an abort
# in one process of an lcrun job may leave the other running.
define expect_abort
	@TESTRUN_PROCS=1 $(call run, ./region_basic +p2 $(1) ) > abort-$(1).out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then \
	  cat abort-$(1).out; echo "region_basic $(1): expected a nonzero exit"; exit 1; \
	elif ! grep "$(2)" abort-$(1).out > /dev/null; then \
	  cat abort-$(1).out; echo "region_basic $(1): abort message missing"; exit 1; \
	else \
	  echo "region_basic $(1) passed (exit $$rc)"; \
	fi
endef

# Every mode in one run; +p4 spreads owners and origins over PEs, and over
# processes when TESTRUN_PROCS=2.
test: all
	$(call run, ./region_basic +p1 all )
	$(call run, ./region_basic +p4 all )
	$(call run, ./region_basic +p2 all +balancer GreedyLB +LBCommOn )
	$(call expect_abort,migrate_owner,$(MIGRATE_MSG))
	$(call expect_abort,migrate_origin,$(MIGRATE_MSG))
	$(call expect_abort,wrong_origin,$(ORIGIN_MSG))

testp: all
	$(call run, ./region_basic +p$(P) all )

smptest: all
	$(call run, ./region_basic +p4 ++ppn 2 all )

clean:
	rm -f *.decl.h *.def.h *.o $(PROGS) charmrun abort-*.out
