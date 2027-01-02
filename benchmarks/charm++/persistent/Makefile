-include ../../common.mk
CHARMC = ../../../bin/charmc $(OPTS)

all: putcost

putcost: putcost.o
	$(CHARMC) -language charm++ -o $@ putcost.o

putcost.decl.h: putcost.ci
	$(CHARMC) putcost.ci

putcost.o: putcost.C putcost.decl.h
	$(CHARMC) -c putcost.C

# A tiny run: owner on PE 0, origin on PE 1 (in the other process with
# TESTRUN_PROCS=2), and puts sent as messages there.
test: all
	$(call run, ./putcost +p2 -n 200 -reps 2 )
	$(call run, ./putcost +p2 -n 200 -reps 2 -bytes 4096 +put_message_max_bytes 65536 )
	$(call run, ./putcost +p2 -n 200 -reps 2 -done )
	$(call run, ./putcost +p2 -n 200 -reps 2 -done -get )

clean:
	rm -f *.decl.h *.def.h conv-host *.o putcost charmrun
