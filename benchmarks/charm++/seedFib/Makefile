-include ../../common.mk
CHARMC=../../../bin/charmc $(OPTS)

all: seedFib seedLoop seedSat

seedFib seedLoop seedSat: %: %.o
	$(CHARMC) -language charm++ -o $@ $<

%.decl.h: %.ci
	$(CHARMC) $<

seedFib.o seedLoop.o seedSat.o: %.o: %.C %.decl.h
	$(CHARMC) -c $<

clean:
	rm -f *.decl.h *.def.h *.o seedFib seedLoop seedSat charmrun

test: all
	$(call run, ./seedFib +p4 32 18 )
	$(call run, ./seedLoop +p4 20 100 )
	$(call run, ./seedLoop +p4 20 100 3 )
	$(call run, ./seedSat +p4 150 20 )

testp: all
	$(call run, ./seedFib +p$(P) 38 20)
	$(call run, ./seedLoop +p$(P) 20 1000 )
	$(call run, ./seedLoop +p$(P) 20 100 10 )
	$(call run, ./seedSat +p$(P) 250 20 )
