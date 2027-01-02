-include ../../common.mk
CHARMC=../../../bin/charmc $(OPTS)

all: seedFib seedLoop seedSat seedPegs

seedFib seedLoop seedSat seedPegs: %: %.o
	$(CHARMC) -language charm++ -o $@ $<

%.decl.h: %.ci
	$(CHARMC) $<

seedFib.o seedLoop.o seedSat.o seedPegs.o: %.o: %.C %.decl.h
	$(CHARMC) -c $<

clean:
	rm -f *.decl.h *.def.h *.o seedFib seedLoop seedSat seedPegs charmrun

test: all
	$(call run, ./seedFib +p4 32 18 )
	$(call run, ./seedLoop +p4 20 100 )
	$(call run, ./seedLoop +p4 20 100 3 )
	$(call run, ./seedSat +p4 150 20 )
	$(call run, ./seedPegs +p4 8 2 0 )

testp: all
	$(call run, ./seedFib +p$(P) 38 20)
	$(call run, ./seedLoop +p$(P) 20 1000 )
	$(call run, ./seedLoop +p$(P) 20 100 10 )
	$(call run, ./seedSat +p$(P) 250 20 )
	$(call run, ./seedPegs +p$(P) 16 2 )
