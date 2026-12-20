-include ../../common.mk
-include ../../../include/conv-mach-opt.mak
CHARMC=../../../bin/charmc $(OPTS)

all: member_insert

member_insert.decl.h member_insert.def.h: member_insert.ci
	$(CHARMC) member_insert.ci

member_insert: member_insert.C member_insert.decl.h member_insert.def.h
	$(CHARMC) -language charm++ member_insert.C -o member_insert

# Windows CI sets RUN_PROCS= (no multi-process runs there), which makes the
# two-process line a single-process one.
RUN_PROCS = TESTRUN_PROCS=2

test: member_insert
	$(call run, ./member_insert +p4 )
	$(RUN_PROCS) $(call run, ./member_insert +p4 )
	$(call run, ./member_insert +p4 +randomized_msgq )

smptest: member_insert
	$(call run, ./member_insert +p4 ++ppn 4 )

clean:
	rm -f *.decl.h *.def.h *.o member_insert charmrun
