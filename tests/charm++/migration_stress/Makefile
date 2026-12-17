-include ../../common.mk
CHARMC=../../../bin/charmc $(OPTS)

all: migration_stress

migration_stress: migration_stress.decl.h migration_stress.C
	$(CHARMC) -language charm++ migration_stress.C -o migration_stress

migration_stress.decl.h: migration_stress.ci
	$(CHARMC) migration_stress.ci

test: migration_stress
	$(call run, ./migration_stress +p4)
	$(call run, ./migration_stress +p8)
	$(call run, ./migration_stress +p8 b)

testp: migration_stress
	$(call run, ./migration_stress +p$(P))
	$(call run, ./migration_stress +p$(P) b)

smptest: migration_stress
	$(call run, ./migration_stress +p8 ++ppn 2)
	$(call run, ./migration_stress +p8 b ++ppn 2)

clean:
	rm -rf *.decl.h *.def.h migration_stress charmrun
