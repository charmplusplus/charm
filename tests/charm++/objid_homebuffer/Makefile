-include ../../common.mk
CHARMC=../../../bin/charmc $(OPTS)

all: homebuffer

homebuffer: homebuffer.decl.h homebuffer.C
	$(CHARMC) homebuffer.C -o homebuffer

homebuffer.decl.h: homebuffer.ci
	$(CHARMC) homebuffer.ci

# Needs two PEs or more; one PE skips.
test: homebuffer
	$(call run, ./homebuffer +p4)

smptest: homebuffer
	$(call run, ./homebuffer +p4)

clean:
	rm -rf *.decl.h *.def.h homebuffer charmrun
