-include ../../common.mk
CHARMC=../../../bin/charmc $(OPTS)

all: seedFib seedLoop

seedFib seedLoop: %: %.o
	$(CHARMC) -language charm++ -o $@ $<

%.decl.h: %.ci
	$(CHARMC) $<

seedFib.o seedLoop.o: %.o: %.C %.decl.h
	$(CHARMC) -c $<

clean:
	rm -f *.decl.h *.def.h *.o seedFib seedLoop charmrun

test: all
	$(call run, ./seedFib +p4 32 18 )
	$(call run, ./seedLoop +p4 20 100 )
	$(call run, ./seedLoop +p4 20 100 3 )

testp: all
	$(call run, ./seedFib +p$(P) 38 20)
	$(call run, ./seedLoop +p$(P) 20 1000 )
	$(call run, ./seedLoop +p$(P) 20 100 10 )
