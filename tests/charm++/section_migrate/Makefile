-include ../../common.mk
-include ../../../include/conv-mach-opt.mak
CHARMC=../../../bin/charmc $(OPTS)

all: section_migrate

section_migrate.decl.h section_migrate.def.h: section_migrate.ci
	$(CHARMC) section_migrate.ci

section_migrate: section_migrate.C section_migrate.decl.h section_migrate.def.h
	$(CHARMC) -language charm++ section_migrate.C -o section_migrate -module CkMulticast -module CommonLBs

# The program aborts on its own after 20 s without progress. The checks of the
# recorded communication run only with a balancer and an option that turns
# recording on (+LBCommOn, or +LBPrintSummary); -comm fails without one.
test: section_migrate
	$(call run, ./section_migrate +p4)
	$(call run, ./section_migrate +p4 -auto)
	$(call run, ./section_migrate +p3 -inflight)
	$(call run, ./section_migrate +p4 -inflight +randomized_msgq +randomized_seed 1)
	$(call run, ./section_migrate +p4 -inflight -auto +randomized_msgq +randomized_seed 3)
	$(call run, ./section_migrate +p4 -stillroot)
	$(call run, ./section_migrate +p4 -stillroot -inflight +randomized_msgq +randomized_seed 4)
	$(call run, ./section_migrate +p4 -inlineclient -stillroot)
	$(call run, ./section_migrate +p4 -inlineclient -stillroot +randomized_msgq +randomized_seed 5)
	$(call run, ./section_migrate +p3 -inlineclient -stillroot -auto +randomized_msgq +randomized_seed 6)
	$(call run, ./section_migrate +p4 -lb +balancer RotateLB)
	$(call run, ./section_migrate +p3 -lb -inflight -every +balancer RotateLB)
	$(call run, ./section_migrate +p3 -lb -inflight -every +balancer RotateLB +randomized_msgq +randomized_seed 2)
	$(call run, ./section_migrate +p4 -lb -auto +balancer RotateLB -comm +LBCommOn +randomized_msgq +randomized_seed 2)
	$(call run, ./section_migrate +p4 -double -lb -inflight -every +balancer RotateLB +randomized_msgq +randomized_seed 794 -comm +LBCommOn)
	$(call run, ./section_migrate +p4 -lb -auto -inflight -every +balancer RotateLB +randomized_msgq +randomized_seed 11)
	$(call run, ./section_migrate +p3 -inflight -root)
	$(call run, ./section_migrate +p4 -inflight -root +randomized_msgq +randomized_seed 2)
	$(call run, ./section_migrate +p3 -lb -inflight +balancer RotateLB)
	$(call run, ./section_migrate +p4 -lb -inflight +balancer RotateLB -comm +LBCommOn)
	$(call run, ./section_migrate +p4 -double)
	$(call run, ./section_migrate +p4 -double +randomized_msgq +randomized_seed 2)
	$(call run, ./section_migrate +p3 -double -lb -inflight -every +balancer RotateLB +randomized_msgq +randomized_seed 2)
	$(call run, ./section_migrate +p4 -lb +balancer RotateLB -comm +LBCommOn)
	$(call run, ./section_migrate +p4 -lb +balancer MetisLB -comm +LBCommOn)
	$(call run, ./section_migrate +p4 -lb +balancer RotateLB -comm +LBPrintSummary)
	$(call run, ./section_migrate +p4 -unbounded -lb +balancer RotateLB -comm +LBCommOn)
	$(call run, ./section_migrate +p4 -unbounded -early -lb +balancer RotateLB -comm +LBCommOn)
	$(call run, ./section_migrate +p4 -unbounded -lb -auto -inflight -every +balancer RotateLB -comm +LBCommOn +randomized_msgq +randomized_seed 11)
	$(call run, ./section_migrate +p4 -copy)
	$(call run, ./section_migrate +p4 -copy -stillroot -inflight +randomized_msgq +randomized_seed 4)
	$(call run, ./section_migrate +p4 -copy -double +randomized_msgq +randomized_seed 2)
	$(call run, ./section_migrate +p4 -copy -inflight -root -auto +randomized_msgq +randomized_seed 3)
	$(call run, ./section_migrate +p4 -copy -double -lb -inflight -every +balancer RotateLB -comm +LBCommOn +randomized_msgq +randomized_seed 794)

test-known-failures: section_migrate

smptest: section_migrate

clean:
	rm -f *.decl.h *.def.h *.o section_migrate charmrun
