-include ../../common.mk
-include ../../../include/conv-mach-opt.mak
CHARMC = ../../../bin/charmc $(OPTS)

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
# of the two. TEST_TIER=full (doc/internals/ci-tiers.md) adds the full
# request checks, the 2-process line, the two-client supersede test and the
# +rescalable refusal; the default tier runs one carried-out and one refused
# request.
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
else ifeq ($(TEST_TIER),full)
ifeq ($(TESTRUN_PROCS),2)
test: all
	sh test.sh rescale $(call run, $(SERVER) +p2 +rescalable)
else
test: all
	sh test.sh rescale $(call run, $(SERVER) +p1 +rescalable)
	sh test.sh supersede $(call run, $(SERVER) +p1 +rescalable -hold 2)
	sh test.sh refuse-flag $(call run, $(SERVER) +p1)
endif
else ifeq ($(TESTRUN_PROCS),2)
test: all
	@echo "shrink_expand: the 2-process line runs with TEST_TIER=full"
else
test: all
	sh test.sh rescale-short $(call run, $(SERVER) +p1 +rescalable)
endif

# A rescalable run has one PE per process.
smptest: all

clean:
	rm -f server server.o server.decl.h server.def.h client charmrun server.out client1.out
