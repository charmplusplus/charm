-include ../../common.mk
CHARMC=../../../bin/charmc $(OPTS)

all: elem0

elem0: elem0.decl.h elem0.C
	$(CHARMC) elem0.C -o elem0

elem0.decl.h: elem0.ci
	$(CHARMC) elem0.ci

test: elem0
	$(call run, ./elem0 +p2)
	$(call run, ./elem0 +p4)

smptest: elem0
	$(call run, ./elem0 +p4)

clean:
	rm -f *.decl.h *.def.h *.o elem0 charmrun
