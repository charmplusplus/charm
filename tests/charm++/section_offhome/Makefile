-include ../../common.mk
-include ../../../include/conv-mach-opt.mak
CHARMC=../../../bin/charmc $(OPTS)

all: section_offhome

section_offhome.decl.h section_offhome.def.h: section_offhome.ci
	$(CHARMC) section_offhome.ci

section_offhome: section_offhome.C section_offhome.decl.h section_offhome.def.h
	$(CHARMC) -language charm++ section_offhome.C -o section_offhome -module CkMulticast -module CommonLBs

# The +randomized_msgq lines are the ones that fail when the home PE does not
# keep a sender's order. With two processes the 40-round lines miss it in most
# runs; the -near line with 400 rounds failed 20 of 20 seeds with the order
# switched off. -bytes makes the multicast arrive after the client set that
# follows it.
test: section_offhome
	$(call run, ./section_offhome +p2)
	$(call run, ./section_offhome +p4)
	$(call run, ./section_offhome +p4 -bytes 200000)
	$(call run, ./section_offhome +p4 -lbrecord -rounds 1 +balancer RotateLB +LBCommOn)
	$(call run, ./section_offhome +p3 -rounds 40 +randomized_msgq +randomized_seed 1)
	$(call run, ./section_offhome +p4 -rounds 40 +randomized_msgq +randomized_seed 2)
	$(call run, ./section_offhome +p4 -rounds 40 -bytes 200000 +randomized_msgq +randomized_seed 3)
	$(call run, ./section_offhome +p4 -near -rounds 400 +randomized_msgq +randomized_seed 4)

smptest: section_offhome

clean:
	rm -f *.decl.h *.def.h *.o section_offhome charmrun
