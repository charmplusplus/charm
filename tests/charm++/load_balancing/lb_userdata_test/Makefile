-include ../../../common.mk
-include ../../../../include/conv-mach-opt.mak
CHARMC=../../../../bin/charmc $(OPTS)

OBJS = hello.o TestUserDataLB.o
LDFLAGS = -L. -language charm++ -module TestUserDataLB

all: hello

hello: $(OBJS) libmoduleTestUserDataLB.a
	$(CHARMC) -language charm++ -o hello $(OBJS) $(LDFLAGS)

hello.decl.h: hello.ci
	$(CHARMC)  hello.ci

libmoduleTestUserDataLB.a: TestUserDataLB.o
	$(CHARMC)  -o libmoduleTestUserDataLB.a TestUserDataLB.o

TestUserDataLB.decl.h: TestUserDataLB.ci
	$(CHARMC)  TestUserDataLB.ci

TestUserDataLB.o: TestUserDataLB.C TestUserDataLB.decl.h userdata_struct.h
	$(CHARMC) -c TestUserDataLB.C

clean:
	rm -rf *.decl.h *.def.h conv-host *.o *.a hello charmrun udump.* usim.out urec.out uflip.out urestart.out uhyb.out ugpu4.1 udckpt abort.out

hello.o: hello.C hello.decl.h userdata_struct.h
	$(CHARMC) -c hello.C

# The lines with two and three processes need lcrun, so they are left out
# where RUN_PROCS is empty (not reconverse, or the Windows job's RUN_PROCS=).
ifeq ($(CMK_GDIR),reconverse)
RUN_PROCS = TESTRUN_PROCS=2
RUN_PROCS3 = TESTRUN_PROCS=3
endif

# hello $(1) in one process must abort with the message $(2).
define aborts
	@TESTRUN_PROCS=1 $(call run, ./hello $(1)) > abort.out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then \
	  cat abort.out; echo "hello $(1): expected a nonzero exit"; exit 1; \
	elif ! grep -q "$(2)" abort.out; then \
	  cat abort.out; echo "hello $(1): abort message missing"; exit 1; \
	else \
	  echo "hello $(1) aborted as expected (exit $$rc)"; \
	fi
	rm -f abort.out
endef

# hello.C describes the checks. 10 elements on 4 PEs: 3, 3, 2 and 2; 3
# elements on 4 PEs: one PE starts with none. Each +LBDump run stops after
# writing step 1; the +LBSim run reads it back, and TestUserDataLB checks the
# records again. With "record" only the dump's own claim gives the slots. The
# ckpt pair writes a checkpoint after step 0, then restarts from it. The
# HybridBaseLB row (8 PEs: a three-level tree) must see, at level 1, objects
# that came from another domain with their records. The abort lines, the gpu4
# pair and the 3-process lines run in the plain pass only.
test: all
	$(call run, ./hello +p4 10 100 10 +balancer TestUserDataLB )
	$(call run, ./hello +p4 3 40 10 +balancer TestUserDataLB )
	$(call run, ./hello +p4 10 40 10 noslots +balancer TestNoSlotsLB )
	$(call run, ./hello +p4 10 40 10 record +balancer TestUserDataLB ) > urec.out 2>&1 || { cat urec.out; exit 1; }
	grep -q "slots checked: 10 objects, 0 positions, 0 keys, format 5" urec.out
	$(call run, ./hello +p4 10 60 10 flip +balancer TestUserDataLB ) > uflip.out 2>&1 || { cat uflip.out; exit 1; }
	grep -q "slots checked: 10 objects, 8 positions, 6 keys" uflip.out
	grep -q "slots checked: 10 objects, 3 positions, 3 keys" uflip.out
	rm -f urec.out uflip.out udump.* usim.out
	$(call run, ./hello +p4 10 100 10 +balancer TestUserDataLB +LBDump 1 +LBDumpSteps 1 +LBDumpFile udump )
	test -s udump.1
	$(call run, ./hello +p4 10 100 10 +balancer TestUserDataLB +LBSim 1 +LBSimSteps 1 +LBDumpFile udump ) > usim.out 2>&1 || { cat usim.out; exit 1; }
	cat usim.out
	grep -q "LB> File version detected: 5" usim.out
	grep -q "TestUserDataLB: slots checked: 10 objects, 8 positions, 6 keys, format 5" usim.out
	grep -q "LBSim: Simulation of load balancing step 1 done" usim.out
	rm -f udump.* usim.out
	$(call run, ./hello +p4 10 100 10 record +balancer TestUserDataLB +LBDump 1 +LBDumpSteps 1 +LBDumpFile udump )
	test -s udump.1
	$(call run, ./hello +p4 10 100 10 record +balancer TestUserDataLB +LBSim 1 +LBSimSteps 1 +LBDumpFile udump ) > usim.out 2>&1 || { cat usim.out; exit 1; }
	grep -q "TestUserDataLB: slots checked: 10 objects, 8 positions, 6 keys, format 5" usim.out
	grep -q "LBSim: Simulation of load balancing step 1 done" usim.out
	rm -rf udump.* usim.out udckpt urestart.out
	$(call run, ./hello +p4 10 30 10 ckpt +balancer TestUserDataLB )
	test -d udckpt
	$(call run, ./hello +p4 +balancer TestUserDataLB +restart udckpt ) > urestart.out 2>&1 || { cat urestart.out; exit 1; }
	cat urestart.out
	grep -q "restarted from" urestart.out
	grep -q "TestUserDataLB: slots checked: 10 objects, 8 positions, 6 keys, format 5" urestart.out
	rm -rf udckpt urestart.out
	$(call run, ./hello +p8 16 40 10 +balancer TestHybridUserDataLB ) > uhyb.out 2>&1 || { cat uhyb.out; exit 1; }
	grep -E "TestHybridUserDataLB: level 1: [0-9]+ objects checked, [1-9][0-9]* from another domain" uhyb.out
	rm -f uhyb.out
ifeq ($(filter-out 0 1,$(TESTRUN_PROCS)),)
	$(call aborts,+p2 4 20 10 badpos +balancer TestUserDataLB,a position has 3 finite coordinates)
	$(call aborts,+p2 4 30 10 late +balancer TestUserDataLB,after its first load statistics collection)
	$(call aborts,+p2 4 20 10 mismatch +balancer TestUserDataLB,records differ between PEs)
	$(call aborts,+p2 4 20 10 order +balancer TestUserDataLB,records differ between PEs)
	$(call aborts,+p2 4 20 10 destroy +balancer TestUserDataLB,lbPosition and lbSfcKey must not create)
	rm -f ugpu4.1
	@TESTRUN_PROCS=1 $(call run, ./hello +p2 4 20 10 gpu4 )
	$(call aborts,+p2 4 20 10 +balancer TestUserDataLB +LBSim 1 +LBSimSteps 1 +LBDumpFile ugpu4,format 4 dump from a GPU build)
	rm -f ugpu4.1
ifneq ($(RUN_PROCS),)
	$(RUN_PROCS3) $(call run, ./hello +p6 4 40 10 +balancer TestUserDataLB )
	$(RUN_PROCS3) $(call run, ./hello +p6 4 40 10 noslots +balancer TestNoSlotsLB )
endif
endif

testp: all
	$(call run, ./hello +p$(P) 10 100 10 +balancer TestUserDataLB )

smptest: all
	$(call run, ./hello +p4 10 100 10 +balancer TestUserDataLB ++ppn 2 )
