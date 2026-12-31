-include ../../common.mk
-include ../../../include/conv-mach-opt.mak
CHARMC = ../../../bin/charmc $(OPTS)

# In a GPU build a process of a rescalable run may see only one GPU.
export CUDA_VISIBLE_DEVICES = 0
export HIP_VISIBLE_DEVICES = 0

.PHONY: all test smptest clean

all: server client

server: server.o
	$(CHARMC) -language charm++ -o $@ $< -module CommonLBs

server.decl.h server.def.h: server.ci
	$(CHARMC) $<

server.o: server.C server.decl.h
	$(CHARMC) -c $<

client: client.C
	$(CHARMC) -seq -o $@ $< -lccs-client

SERVER = ./server +balancer GreedyRefineCentralLB

# test.sh appends ++server-port 0 to the server command. CI runs make test
# twice, without TESTRUN_PROCS and with TESTRUN_PROCS=2; each line runs in one
# of the two. With TEST_TIER=pr (doc/internals/ci-tiers.md) only one
# carried-out and one refused request run; unset or full adds the full request
# checks, the 2-process lines, the two-client supersede test and the
# +rescalable refusal.
ifeq ($(CMK_WINDOWS),1)
test: all
	@echo "shrink_expand: skipped on Windows (the CCS client and test.sh are not checked there)"
else ifneq ($(CMK_SHRINK_EXPAND),1)
ifeq ($(TESTRUN_PROCS),2)
test: all
	@echo "shrink_expand: no 2-process line in a build without --enable-shrinkexpand"
else
test: all
	sh test.sh refuse-build $(call run, $(SERVER) +p1)
endif
else ifneq ($(TEST_TIER),pr)
ifeq ($(TESTRUN_PROCS),2)
test: all
	sh test.sh rescale $(call run, $(SERVER) +p2 +rescalable)
	LCI_ATTR_BACKEND=ofi COORD=$(dir $(firstword $(CHARMC)))charm_coordinator \
	  JOIN="env TESTRUN_PROCS=1 $(call run, $(SERVER) +p1 +rescalable)" \
	  sh test.sh resize $(call run, $(SERVER) +p2 +rescalable)
	LCI_ATTR_BACKEND=ofi COORD=$(dir $(firstword $(CHARMC)))charm_coordinator \
	  JOIN="env TESTRUN_PROCS=1 $(call run, $(SERVER) +p1 +rescalable -regions)" \
	  sh test.sh resize $(call run, $(SERVER) +p2 +rescalable -regions)
	LCI_ATTR_BACKEND=ofi sh test.sh renumber env TESTRUN_PROCS=3 $(call run, $(SERVER) +p3 +rescalable -regions)
else
test: all
	sh test.sh rescale $(call run, $(SERVER) +p1 +rescalable)
	sh test.sh supersede $(call run, $(SERVER) +p1 +rescalable -hold 2)
	sh test.sh expire $(call run, $(SERVER) +p1 +rescalable -hold 2)
	sh test.sh refuse-flag $(call run, $(SERVER) +p1)
endif
else ifeq ($(TESTRUN_PROCS),2)
test: all
	@echo "shrink_expand: the 2-process line runs unless TEST_TIER=pr"
else
test: all
	sh test.sh rescale-short $(call run, $(SERVER) +p1 +rescalable)
endif

# A rescalable run has one PE per process.
smptest: all

clean:
	rm -f server server.o server.decl.h server.def.h client charmrun server.out client1.out
