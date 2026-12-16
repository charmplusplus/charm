-include ../../common.mk
-include ../../../include/conv-mach-opt.mak
CHARMC=../../../bin/charmc $(OPTS)

all: section_offhome

section_offhome.decl.h section_offhome.def.h: section_offhome.ci
	$(CHARMC) section_offhome.ci

section_offhome: section_offhome.C section_offhome.decl.h section_offhome.def.h
	$(CHARMC) -language charm++ section_offhome.C -o section_offhome -module CkMulticast

test: section_offhome
	$(call run, ./section_offhome +p2)
	$(call run, ./section_offhome +p4)
	$(call run, ./section_offhome +p4 -backlog 300)
	$(call run, ./section_offhome +p3 -rounds 40 +randomized_msgq +randomized_seed 1)
	$(call run, ./section_offhome +p4 -rounds 40 +randomized_msgq +randomized_seed 2)
	$(call run, ./section_offhome +p4 -rounds 40 -backlog 20 +randomized_msgq +randomized_seed 3)

smptest: section_offhome

clean:
	rm -f *.decl.h *.def.h *.o section_offhome charmrun
