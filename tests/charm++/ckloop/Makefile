-include ../../common.mk
CHARMC=../../../bin/charmc $(OPTS)

all: ckloop

ckloop: ckloop.decl.h ckloop.def.h ckloop.C
	$(CHARMC) -language charm++ ckloop.C -o ckloop -module CkLoop

ckloop.decl.h ckloop.def.h: ckloop.ci
	$(CHARMC) ckloop.ci

clean:
	rm -f *.decl.h *.def.h conv-host *.o ckloop charmrun ckloop.exe ckloop.pdb ckloop.ilk

test: all
	$(call run, ./ckloop +p4 )

testp: all
	$(call run, ./ckloop +p$(P) )

smptest: all
	$(call run, ./ckloop +p2 ++ppn 2 )
	$(call run, ./ckloop +p4 ++ppn 4 )
