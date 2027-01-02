-include ../../common.mk
CHARMC=../../../bin/charmc $(OPTS)

all: atsync_step

atsync_step: atsync_step.o
	$(CHARMC) -language charm++ -o atsync_step atsync_step.o -module CommonLBs

atsync_step.decl.h atsync_step.def.h: atsync_step.ci
	$(CHARMC) atsync_step.ci

atsync_step.o: atsync_step.C atsync_step.decl.h
	$(CHARMC) -c atsync_step.C

test: all
	$(call run, ./atsync_step +p1 -e 16 -steps 10 -warmup 2 +balancer GreedyRefineCentralLB )
	$(call run, ./atsync_step +p2 -e 4 -steps 4 -warmup 1 -iters 3 -regions +balancer RotateLB )
	$(call run, ./atsync_step +p2 -e 4 -steps 4 -warmup 1 -iters 3 -regions +balancer RotateLB +region_messages )

testp: all
	$(call run, ./atsync_step +p$(P) -e 16 -steps 10 -warmup 2 +balancer GreedyRefineCentralLB )

clean:
	rm -f *.decl.h *.def.h *.o atsync_step charmrun
