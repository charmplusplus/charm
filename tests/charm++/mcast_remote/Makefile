-include ../../common.mk
-include ../../../include/conv-mach-opt.mak
CHARMC=../../../bin/charmc $(OPTS)

all: mcast_remote

mcast_remote.decl.h mcast_remote.def.h: mcast_remote.ci
	$(CHARMC) mcast_remote.ci

mcast_remote: mcast_remote.C mcast_remote.decl.h mcast_remote.def.h
	$(CHARMC) -language charm++ mcast_remote.C -o mcast_remote -module CkMulticast -module CommonLBs

# -readonly: with TESTRUN_PROCS=2 the sender is in the process that did not set
# the readonly proxy. -ckpt and the restart: the restarted mainchare's proxy
# works once delegated again; with -stale it is not, and the run must exit
# nonzero with STALE_MSG. That run uses one process: an abort in one process of
# an lcrun job may leave the other running.
STALE_MSG = must be delegated again
test: mcast_remote
	$(call run, ./mcast_remote +p2 +balancer RotateLB +LBCommOn)
	$(call run, ./mcast_remote +p4 +balancer RotateLB +LBCommOn)
	$(call run, ./mcast_remote +p4 +balancer RotateLB +LBCommOn +randomized_msgq +randomized_seed 1)
	$(call run, ./mcast_remote +p2 -readonly)
	$(call run, ./mcast_remote +p4 -readonly)
	-rm -rf mcast_remote.log
	$(call run, ./mcast_remote +p4 -ckpt)
	-sync
	$(call run, ./mcast_remote +p4 +restart mcast_remote.log)
	@TESTRUN_PROCS=1 $(call run, ./mcast_remote +p4 +restart mcast_remote.log -stale) > abort-stale.out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then \
	  cat abort-stale.out; echo "mcast_remote -stale: expected a nonzero exit"; exit 1; \
	elif ! grep "$(STALE_MSG)" abort-stale.out > /dev/null; then \
	  cat abort-stale.out; echo "mcast_remote -stale: abort message missing"; exit 1; \
	else \
	  echo "mcast_remote -stale passed (exit $$rc)"; \
	fi
	-rm -rf mcast_remote.log abort-stale.out
	$(call run, ./mcast_remote +p4 -ckpt-auto)
	-sync
	$(call run, ./mcast_remote +p4 +restart mcast_remote.log)
	-rm -rf mcast_remote.log

smptest: mcast_remote

clean:
	rm -f *.decl.h *.def.h *.o mcast_remote charmrun abort-stale.out
	rm -rf mcast_remote.log
