-include ../../common.mk
CHARMC=../../../bin/charmc $(OPTS)

all: recreate

recreate: recreate.decl.h recreate.C
	$(CHARMC) -language charm++ recreate.C -o recreate

recreate.decl.h: recreate.ci
	$(CHARMC) recreate.ci

test: recreate
	$(call run, ./recreate +p2)
	$(call run, ./recreate +p2 b)
	$(call run, ./recreate +p4)
	$(call run, ./recreate +p4 b)

testp: recreate
	$(call run, ./recreate +p$(P))
	$(call run, ./recreate +p$(P) b)

smptest: recreate
	$(call run, ./recreate +p4 ++ppn 2)
	$(call run, ./recreate +p4 b ++ppn 2)

clean:
	rm -rf *.decl.h *.def.h recreate charmrun
