-include ../../common.mk
CHARMC=../../../bin/charmc $(OPTS)

all: expedited_self

expedited_self: expedited_self.decl.h expedited_self.C
	$(CHARMC) -language charm++ expedited_self.C -o expedited_self

expedited_self.decl.h: expedited_self.ci
	$(CHARMC) expedited_self.ci

clean:
	rm -f *.decl.h *.def.h *.o expedited_self charmrun

test: all
	$(call run, ./expedited_self +p1)
	$(call run, ./expedited_self +p2)
	$(call run, ./expedited_self +p4)

testp: all
	$(call run, ./expedited_self +p$(P))

smptest: all
	$(call run, ./expedited_self +p2 ++ppn 2)
	$(call run, ./expedited_self +p4 ++ppn 2)
