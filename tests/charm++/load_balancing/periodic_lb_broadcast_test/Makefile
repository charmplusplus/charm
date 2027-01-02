-include ../../../common.mk
CHARMC	= ../../../../bin/charmc $(OPTS)

all: ping

ping: ping.decl.h ping.C
	$(CHARMC) ping.C -o ping -module CommonLBs

ping.decl.h: ping.ci
	$(CHARMC) ping.ci

# The balancer runs every 0.1 s (+LBPeriod) while the Pingers broadcast and
# until the exit. The Pingers keep their PEs busy for 0.2 s (+p2) or 0.12 s
# (+p4), longer than the period, so a step migrates the Pingee before the
# check; with 8 PEs the check can come first. With TESTRUN_PROCS=2, +p2 puts
# one PE in each process, so the Pingee migrates between the processes at
# every step, and +p4 puts two PEs in each.
test: ping
	$(call run, ./ping +p2 +balancer RotateLB +LBPeriod 0.1)
	$(call run, ./ping +p4 +balancer RotateLB +LBPeriod 0.1)
	$(call run, ./ping +p4 +balancer RotateLB +LBPeriod 0.1 +randomized_msgq)

testp: ping
	$(call run, ./ping +p$(P) +balancer RotateLB +LBPeriod 0.1)

smptest: ping
	$(call run, ./ping +p2 +balancer RotateLB +LBPeriod 0.1 ++ppn 2)
	$(call run, ./ping +p4 +balancer RotateLB +LBPeriod 0.1 ++ppn 2)

clean:
	rm -rf *.decl.h *.def.h ping charmrun
