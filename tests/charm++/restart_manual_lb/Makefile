-include ../../common.mk
CHARMC=../../../bin/charmc $(OPTS)

all: restart_manual_lb
	rm -rf log/

restart_manual_lb: restart_manual_lb.decl.h restart_manual_lb.C
	$(CHARMC) -language charm++ restart_manual_lb.C -o restart_manual_lb -module CommonLBs

restart_manual_lb.decl.h: restart_manual_lb.ci
	$(CHARMC) restart_manual_lb.ci

# Each pair checkpoints to log/ after step 4 and exits, then restarts from log/
# on the same PEs and must reach step 8.
test: all
	-rm -rf log
	$(call run, ./restart_manual_lb +p1 )
	-sync
	$(call run, ./restart_manual_lb +p1 +restart log )
	-rm -rf log
	$(call run, ./restart_manual_lb +p4 )
	-sync
	$(call run, ./restart_manual_lb +p4 +restart log )
	-rm -rf log
	$(call run, ./restart_manual_lb +p4 +balancer RotateLB )
	-sync
	$(call run, ./restart_manual_lb +p4 +balancer RotateLB +restart log )
	-rm -rf log
	# Manual mode kept on, every PE calls CkStartLB: the DistBaseLB balancers'
	# start function must be registered again by the restart.
	$(call run, ./restart_manual_lb +p4 -manual +balancer DistributedLB )
	-sync
	$(call run, ./restart_manual_lb +p4 -manual +balancer DistributedLB +restart log )
	-rm -rf log
	$(call run, ./restart_manual_lb +p4 -manual +balancer DiffusionLB )
	-sync
	$(call run, ./restart_manual_lb +p4 -manual +balancer DiffusionLB +restart log )
	-rm -rf log
	# Two DistBaseLB balancers in manual mode: the first run's step 0 is
	# DistributedLB's, steps 1 and 2 DiffusionLB's. A restart starts the list
	# again at its first entry, so CkStartLB must run only DistributedLB at step
	# 3 (DiffusionLB, seqno 1, is off) and, after the hand-over, only DiffusionLB
	# at steps 4 and 5.
	$(call run, ./restart_manual_lb +p4 -manual +balancer DistributedLB +balancer DiffusionLB )
	-sync
	@$(call run, ./restart_manual_lb +p4 -manual +balancer DistributedLB +balancer DiffusionLB +LBDebug 1 +restart log ) > manual-list.out 2>&1; \
	rc=$$?; cat manual-list.out; if [ $$rc -ne 0 ]; then exit $$rc; fi; \
	grep "\[DistributedLB\] Load balancing step 3 starting" manual-list.out > /dev/null && \
	grep "\[DiffusionLB\] Load balancing step 4 starting" manual-list.out > /dev/null && \
	grep "DiffusionLB> step 5 finished" manual-list.out > /dev/null && \
	! grep -E "\[DiffusionLB\] Load balancing step 3 starting|\[DistributedLB\] Load balancing step (4|5) starting" manual-list.out > /dev/null || \
	  { echo "restart_manual_lb: the manual +balancer list after the restart ran the wrong balancer"; exit 1; }
	-rm -rf log manual-list.out

testp: all
	-rm -rf log
	$(call run, ./restart_manual_lb +p$(P) )
	-sync
	$(call run, ./restart_manual_lb +p$(P) +restart log )
	-rm -rf log

# make test already covers SMP builds; see ckpt_restart.
smptest:
	@echo "restart_manual_lb: no separate smptest"

clean:
	rm -f *.decl.h *.def.h *.o restart_manual_lb charmrun manual-list.out
	rm -rf log/
