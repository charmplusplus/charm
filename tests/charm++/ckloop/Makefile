-include ../../common.mk
CHARMC=../../../bin/charmc $(OPTS)

# Not named ckloop: ckloop.decl.h would clash with the library's CkLoop.decl.h on
# case-insensitive file systems.
all: ckloop_test

# Freed memory is overwritten (macOS, glibc), so that a use of it is noticed.
export MallocScribble = 1
export MALLOC_PERTURB_ = 85

ckloop_test: ckloop_test.decl.h ckloop_test.def.h ckloop_test.C
	$(CHARMC) -language charm++ ckloop_test.C -o ckloop_test -module CkLoop

ckloop_test.decl.h ckloop_test.def.h: ckloop_test.ci
	$(CHARMC) ckloop_test.ci

clean:
	rm -f *.decl.h *.def.h conv-host *.o ckloop_test charmrun ckloop_test.exe ckloop_test.pdb ckloop_test.ilk

test: all
	$(call run, ./ckloop_test +p4 )

testp: all
	$(call run, ./ckloop_test +p$(P) )

smptest: all
	$(call run, ./ckloop_test +p2 ++ppn 2 )
	$(call run, ./ckloop_test +p4 ++ppn 4 )
