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
	$(call late,+p1 -late)
	$(call late,+p2 -late)
	$(call late,+p2 -late -own)

# A message to a deleted chare must abort and say so. One process: an abort in
# one process of an lcrun job may leave the other running.
define late
	@TESTRUN_PROCS=1 $(call run, ./singleton_ids $(1) ) > late.out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ] || ! grep "no longer exists: it was deleted" late.out > /dev/null; then \
	  cat late.out; echo "singleton_ids $(1): expected an abort"; exit 1; \
	else \
	  echo "singleton_ids $(1) passed (exit $$rc)"; rm -f late.out; \
	fi
endef

smptest: singleton_ids
	$(call run, ./singleton_ids +p4 ++ppn 2)

clean:
	rm -f *.decl.h *.def.h *.o singleton_ids charmrun late.out
