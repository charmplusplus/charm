-include ../../common.mk
CHARMC=../../../bin/charmc $(OPTS)

all: singleton_ids

singleton_ids: singleton_ids.decl.h singleton_ids.C
	$(CHARMC) singleton_ids.C -o singleton_ids

singleton_ids.decl.h: singleton_ids.ci
	$(CHARMC) singleton_ids.ci

# The randomized queue brings notices, creations and messages in other orders:
# death notices ahead of location notices, for example.
test: singleton_ids
	$(call run, ./singleton_ids +p1)
	$(call run, ./singleton_ids +p2)
	$(call run, ./singleton_ids +p4)
	for s in 1 2 3 4; do \
	  $(call run, ./singleton_ids +p4 -churn 5 +randomized_msgq +randomized_seed $$s ) || exit 1; \
	done
ifeq ($(filter-out 0 1,$(TESTRUN_PROCS)),)
	# One process in either pass of CI, so once.
	$(call aborts,+p1 -late,$(GONE))
	$(call aborts,+p2 -late,$(GONE))
	$(call aborts,+p2 -late -own,$(GONE))
	$(call aborts,+p1 -late -mixed,$(GONE))
	$(call aborts,+p2 -late -mixed,$(GONE))
	$(call aborts,+p2 -badhandle -1,$(NO_ID))
	$(call aborts,+p2 -badhandle -2,$(NO_ID))
	$(call aborts,+p2 -badhandle 2,$(NO_ID))
	$(call aborts,+p2 -badhandle 1,$(NO_ID_THERE))
	$(call aborts,+p1 -deadheld,$(GONE))
	$(call aborts,+p1 -depgone,$(DEP_GONE))
	$(call aborts,+p2 -depgone,$(DEP_GONE))
endif

GONE = no longer exists: it was deleted
NO_ID = through a handle that holds no chare.s id and names PE
DEP_GONE = A chare Target cannot be created .*\[combo P87\]
NO_ID_THERE = through a handle that holds no chare.s id (0x3)

# $(1): arguments of a run that must abort; $(2): text it must print. A message
# to a deleted chare, or through a handle that a checkpoint of an older version
# or an unassigned proxy can hold, must abort and say so. One process: an abort in
# one process of an lcrun job may leave the other running.
define aborts
	@TESTRUN_PROCS=1 $(call run, ./singleton_ids $(1) ) > late.out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ] || ! grep "$(2)" late.out > /dev/null; then \
	  cat late.out; echo "singleton_ids $(1): expected an abort"; exit 1; \
	else \
	  echo "singleton_ids $(1) passed (exit $$rc)"; rm -f late.out; \
	fi
endef

smptest: singleton_ids
	$(call run, ./singleton_ids +p4 ++ppn 2)

clean:
	rm -f *.decl.h *.def.h *.o singleton_ids charmrun late.out
