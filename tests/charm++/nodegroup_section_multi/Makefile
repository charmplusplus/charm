-include ../../common.mk
-include ../../../include/conv-mach-opt.mak
CHARMC=../../../bin/charmc $(OPTS)

all: nodegroup_section_multi

nodegroup_section_multi.decl.h nodegroup_section_multi.def.h: nodegroup_section_multi.ci
	$(CHARMC) nodegroup_section_multi.ci

nodegroup_section_multi: nodegroup_section_multi.C nodegroup_section_multi.decl.h nodegroup_section_multi.def.h
	$(CHARMC) -language charm++ nodegroup_section_multi.C -o nodegroup_section_multi

# Windows CI sets RUN_PROCS= (no multi-process runs there), which makes the
# multi-process lines single-process ones. One process has one node, so only
# those lines send a section message to more than one node. The last line
# sends 64 KB payloads, which LCI sends between processes by rendezvous.
RUN_PROCS = TESTRUN_PROCS=2
RUN_PROCS3 = $(if $(RUN_PROCS),TESTRUN_PROCS=3)

test: nodegroup_section_multi
	$(call run, ./nodegroup_section_multi +p2 )
	$(RUN_PROCS) $(call run, ./nodegroup_section_multi +p4 )
	$(RUN_PROCS3) $(call run, ./nodegroup_section_multi +p6 )
	$(RUN_PROCS3) $(call run, ./nodegroup_section_multi +p6 +randomized_msgq )
	$(RUN_PROCS3) $(call run, ./nodegroup_section_multi +p6 -n 16384 -r 20 )

testp: nodegroup_section_multi
	$(call run, ./nodegroup_section_multi +p$(P) )

smptest: nodegroup_section_multi
	$(call run, ./nodegroup_section_multi +p4 ++ppn 2 )

clean:
	rm -f *.decl.h *.def.h *.o nodegroup_section_multi charmrun
