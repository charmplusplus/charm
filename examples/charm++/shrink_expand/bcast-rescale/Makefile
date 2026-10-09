-include ../../../common.mk
CHARMC=../../../../bin/charmc -O3 $(OPTS)

all: bcasttest

bcasttest: bcasttest.o
	$(CHARMC) -language charm++ -module CommonLBs -g -o bcasttest bcasttest.o

bcasttest.decl.h: bcasttest.ci
	$(CHARMC) bcasttest.ci

bcasttest.o: bcasttest.C bcasttest.decl.h
	$(CHARMC) -c bcasttest.C

clean:
	rm -f *.decl.h *.def.h *.o bcasttest charmrun
