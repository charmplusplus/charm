-include ../../common.mk
-include ../../../include/conv-mach-opt.mak
CHARMC=../../../bin/charmc $(OPTS)

# The same program with the system allocator and, where the platform has it,
# under -memory isomalloc, whose mallopt goes through the memory module.
TARGETS = memory_mallopt
ifeq ($(CMK_SUPPORTS_MEMORY_ISOMALLOC),1)
TARGETS += memory_mallopt_iso
endif

all: $(TARGETS)

memory_mallopt: memory_mallopt.o
	$(CHARMC) -language charm++ -o $@ memory_mallopt.o

memory_mallopt_iso: memory_mallopt.o
	$(CHARMC) -language charm++ -memory isomalloc -o $@ memory_mallopt.o

memory_mallopt.decl.h: memory_mallopt.ci
	$(CHARMC) memory_mallopt.ci

memory_mallopt.o: memory_mallopt.C memory_mallopt.decl.h
	$(CHARMC) -c memory_mallopt.C

clean:
	rm -f *.decl.h *.def.h conv-host *.o memory_mallopt memory_mallopt_iso charmrun

test: all
	$(call run, ./memory_mallopt +p1 )
ifeq ($(CMK_SUPPORTS_MEMORY_ISOMALLOC),1)
	$(call run, ./memory_mallopt_iso +p1 )
endif

smptest: all
ifeq ($(CMK_SUPPORTS_MEMORY_ISOMALLOC),1)
	$(call run, ./memory_mallopt_iso +p2 ++ppn 2 )
endif
