-include ../../../common.mk
CHARMC=../../../../bin/charmc -O3 $(OPTS)

all: sssp

sssp: sssp.o
	$(CHARMC) -language charm++ -module CommonLBs -g -o sssp sssp.o

sssp.decl.h: sssp.ci
	$(CHARMC) sssp.ci

sssp.o: sssp.C sssp.decl.h sssp_types.h sssp_common.h
	$(CHARMC) -c sssp.C

clean:
	rm -f *.decl.h *.def.h *.o sssp charmrun
