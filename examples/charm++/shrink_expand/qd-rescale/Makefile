-include ../../../common.mk
CHARMC=../../../../bin/charmc -O3 $(OPTS)

all: qdtest

qdtest: qdtest.o
	$(CHARMC) -language charm++ -module CommonLBs -g -o qdtest qdtest.o

qdtest.decl.h: qdtest.ci
	$(CHARMC) qdtest.ci

qdtest.o: qdtest.C qdtest.decl.h
	$(CHARMC) -c qdtest.C

clean:
	rm -f *.decl.h *.def.h *.o qdtest charmrun
