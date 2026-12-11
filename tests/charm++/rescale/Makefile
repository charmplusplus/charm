-include ../../common.mk
-include ../../../include/conv-mach-opt.mak
CHARMC = ../../../bin/charmc $(OPTS)

all: rescale

rescale: rescale.o
	$(CHARMC) -language charm++ -o $@ $<

rescale.decl.h rescale.def.h: rescale.ci
	$(CHARMC) $<

rescale.o: rescale.C rescale.decl.h
	$(CHARMC) -c $<

# rescale in $(1) processes, one PE each, with options $(2): exits with
# status 0 and prints $(3).
define passes
	@TESTRUN_PROCS=$(1) $(call run, ./rescale +p$(1) +rescalable $(2)) > rescale.out 2>&1; rc=$$?; \
	cat rescale.out; \
	if [ $$rc -ne 0 ]; then \
	  echo "rescale $(2) in $(1) processes: exit $$rc"; exit 1; \
	elif ! grep -q "$(3)" rescale.out; then \
	  echo "rescale $(2) in $(1) processes: '$(3)' missing"; exit 1; \
	fi
	rm -f rescale.out
endef

# rescale +p$(1) $(2) in one process exits with a nonzero status and prints
# $(3).
define refused
	@TESTRUN_PROCS=1 $(call run, ./rescale +p$(1) $(2)) > rescale.out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then \
	  cat rescale.out; echo "rescale $(2): expected a nonzero exit"; exit 1; \
	elif ! grep -q "$(3)" rescale.out; then \
	  cat rescale.out; echo "rescale $(2): refusal message missing"; exit 1; \
	else \
	  echo "rescale +p$(1) $(2) refused as expected (exit $$rc)"; \
	fi
	rm -f rescale.out
endef

# The lines of more than one process are left out where RUN_PROCS is empty
# (the Windows job sets RUN_PROCS=).
ifeq ($(CMK_GDIR),reconverse)
RUN_PROCS = TESTRUN_PROCS=2
endif

ifeq ($(CMK_SHRINK_EXPAND),1)
test: rescale
	$(call passes,1,-raw,rescale: 3 rescales carried out)
	$(call passes,1,-exit,Reconverse> Rescale 1: continuing)
	$(call passes,1,-exitthreaded,Reconverse> Rescale 1: continuing)
ifneq ($(RUN_PROCS),)
	$(call passes,2,-raw,rescale: 3 rescales carried out)
	$(call passes,3,-raw -iters 4 -every 1,rescale: 4 rescales carried out)
	$(call passes,2,-exit,Reconverse> Rescale 1: continuing)
	$(call passes,2,-exitthreaded,Reconverse> Rescale 1: continuing)
endif
	$(call refused,2,+rescalable -raw,needs one PE per process)
	$(call refused,1,-raw,CkRescaleOrderPoint: +rescalable was not given: start the program with +rescalable)
else
test: rescale
	$(call refused,1,+rescalable -raw,+rescalable: this Charm++ was built without --enable-shrinkexpand: build it with --enable-shrinkexpand)
	$(call refused,1,-raw,CkRescaleOrderPoint: this Charm++ was built without --enable-shrinkexpand: build it with --enable-shrinkexpand)
endif

# A rescalable run has one PE per process; test checks the refusal of two.
smptest: all

clean:
	rm -f rescale rescale.o rescale.decl.h rescale.def.h rescale.out charmrun
