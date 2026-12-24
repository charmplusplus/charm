-include ../../common.mk
CHARMC=../../../bin/charmc $(OPTS)

OBJS = bound_destroy.o

all: bound_destroy

bound_destroy: $(OBJS)
	$(CHARMC) -language charm++ -o bound_destroy $(OBJS)

bound_destroy.decl.h: bound_destroy.ci
	$(CHARMC) bound_destroy.ci

clean:
	rm -f *.decl.h *.def.h conv-host *.o bound_destroy charmrun *.log *.sum *.sts

bound_destroy.o: bound_destroy.C bound_destroy.decl.h
	$(CHARMC) -c bound_destroy.C

# Fill each block malloc returns (and each it frees) with a byte pattern:
# glibc reads MALLOC_PERTURB_, macOS MallocPreScribble and MallocScribble.
# A field read before an element's constructor ran, or after its destructor,
# then holds the pattern instead of a zero or a stale value.
SCRIBBLE = MALLOC_PERTURB_=165 MallocPreScribble=1 MallocScribble=1

test: all
	$(call run, ./bound_destroy +p1 )
	$(call run, ./bound_destroy +p2 )
	$(call run, ./bound_destroy +p4 )
	$(SCRIBBLE) $(call run, ./bound_destroy +p1 )
	$(SCRIBBLE) $(call run, ./bound_destroy +p4 )
	$(call run, ./bound_destroy +p4 +randomized_msgq +randomized_seed 1 )
	$(call run, ./bound_destroy +p4 +randomized_msgq +randomized_seed 2 )

testp: all
	$(call run, ./bound_destroy +p$(P) )

smptest: all
	$(call run, ./bound_destroy +p2 ++ppn 2)
	$(call run, ./bound_destroy +p4 ++ppn 2)
