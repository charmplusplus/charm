-include ../../common.mk
-include ../../../include/conv-mach-opt.mak
CHARMC = ../../../bin/charmc $(OPTS)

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

# test.sh appends ++server-port 0 to the server command.
# The 2-process line is left out where RUN_PROCS is empty.
ifeq ($(CMK_GDIR),reconverse)
RUN_PROCS = TESTRUN_PROCS=2
endif

ifeq ($(CMK_WINDOWS),1)
test: all
	@echo "shrink_expand: skipped on Windows (the CCS client and test.sh are not checked there)"
else ifeq ($(CMK_SHRINK_EXPAND),1)
test: all
	sh test.sh rescale $(call run, $(SERVER) +p1 +rescalable)
ifneq ($(RUN_PROCS),)
	$(RUN_PROCS) sh test.sh rescale $(call run, $(SERVER) +p2 +rescalable)
endif
	sh test.sh refuse $(call run, $(SERVER) +p1)
else
test: all
	sh test.sh refuse $(call run, $(SERVER) +p1)
endif

# A rescalable run has one PE per process.
smptest: all

clean:
	rm -f server server.o server.decl.h server.def.h client charmrun server.out
