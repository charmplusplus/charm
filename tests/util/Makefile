-include ../common.mk
CHARMC=../../bin/charmc $(OPTS)

LINKLINE=$(CHARMC) -o check check.o -language converse++

all: check
	$(MAKE) -C rangeheap all
	$(MAKE) -C gpumap all

check: check.o
	$(LINKLINE)

check.o: check.C
	$(CHARMC) -c check.C

headerpad: headerpad.o
	$(CHARMC) -language charm++ -o headerpad headerpad.o -tracemode recordreplay

headerpad.decl.h: headerpad.ci
	$(CHARMC)  headerpad.ci

headerpad.o: headerpad.C headerpad.decl.h headerpad.h
	$(CHARMC) -c headerpad.C

test: check
	$(call run, +p4 ./check 4)
	@echo tests if MACHINE_DEBUG is enabled in machine.h and fails if it is set
	@if test -f "debugLog.0"; then echo "MACHINE_DEBUG is enabled"; false; fi
	$(MAKE) -C rangeheap test
	$(MAKE) -C gpumap test

testp: check
	$(call run, +p$(P) ./check $(P))
	@echo tests if MACHINE_DEBUG is enabled in machine.h and fails if it is set
	@if test -f "debugLog.0"; then echo "MACHINE_DEBUG is enabled"; false; fi
	$(MAKE) -C rangeheap testp
	$(MAKE) -C gpumap testp

clean:
	$(MAKE) -C rangeheap clean
	$(MAKE) -C gpumap clean
	rm -f conv-host *.o *.bak *.log check.sts *~ charmrun charmrun.exe check check.exe check.pdb check.ilk debugLog.*
