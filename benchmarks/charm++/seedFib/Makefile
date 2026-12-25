-include ../../common.mk
CHARMC=../../../bin/charmc $(OPTS)

OBJS = seedFib.o

all: seedFib

seedFib: $(OBJS)
	$(CHARMC) -language charm++ -o seedFib $(OBJS)

seedFib.decl.h: seedFib.ci
	$(CHARMC)  seedFib.ci

clean:
	rm -f *.decl.h *.def.h *.o seedFib charmrun

seedFib.o: seedFib.C seedFib.decl.h
	$(CHARMC) -c seedFib.C

test: all
	$(call run, ./seedFib +p4 32 18 )

testp: all
	$(call run, ./seedFib +p$(P) 38 20)
