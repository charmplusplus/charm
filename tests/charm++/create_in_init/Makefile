-include ../../common.mk
CHARMC=../../../bin/charmc $(OPTS)

all: create_in_init

create_in_init: create_in_init.decl.h create_in_init.C
	$(CHARMC) -language charm++ create_in_init.C -o create_in_init

create_in_init.decl.h: create_in_init.ci
	$(CHARMC) create_in_init.ci

# $(1): where and kind; $(2): the kind's name in the message. One process: an
# abort in one process of an lcrun job may leave the other running.
define aborts
	@TESTRUN_PROCS=1 $(call run, ./create_in_init +p2 $(1) ) > init.out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ] || ! grep "A $(2) is created in an initproc or initnode routine.*\[combo P86\]" init.out > /dev/null; then \
	  cat init.out; echo "create_in_init $(1): expected an abort"; exit 1; \
	else \
	  echo "create_in_init $(1) passed (exit $$rc)"; rm -f init.out; \
	fi
endef

test: all
	$(call run, ./create_in_init +p2 )
ifeq ($(filter-out 0 1,$(TESTRUN_PROCS)),)
	$(call aborts,proc plain,chare)
	$(call aborts,proc witharg,chare)
	$(call aborts,proc group,group)
	$(call aborts,proc map,group)
	$(call aborts,proc nodegroup,nodegroup)
	$(call aborts,proc array,chare array)
	$(call aborts,proc1 plain,chare)
	$(call aborts,node plain,chare)
	$(call aborts,node witharg,chare)
endif

smptest: all
	$(call run, ./create_in_init +p2 ++ppn 2)

clean:
	rm -f *.decl.h *.def.h *.o create_in_init charmrun init.out
