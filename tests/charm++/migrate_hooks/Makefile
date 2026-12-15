-include ../../common.mk
CHARMC=../../../bin/charmc $(OPTS)

all: migrate_hooks

migrate_hooks.decl.h migrate_hooks.def.h: migrate_hooks.ci
	$(CHARMC) migrate_hooks.ci

migrate_hooks: migrate_hooks.C migrate_hooks.decl.h migrate_hooks.def.h
	$(CHARMC) -language charm++ migrate_hooks.C -o migrate_hooks -module CommonLBs

# The array's listeners run once per migration, before the hooks, whether or
# not the hooks' overrides call the base class.
test: migrate_hooks
	$(call run, ./migrate_hooks +p1 +balancer RotateLB)
	$(call run, ./migrate_hooks +p2 +balancer RotateLB)
	$(call run, ./migrate_hooks +p3 +balancer RotateLB)
	$(call run, ./migrate_hooks +p4 +balancer RotateLB)
	$(call run, ./migrate_hooks +p6 +balancer RotateLB)

testp: migrate_hooks
	$(call run, ./migrate_hooks +p$(P) -n 25 +balancer RotateLB)

smptest: migrate_hooks
	$(call run, ./migrate_hooks +p4 ++ppn 2 +balancer RotateLB)

clean:
	rm -f *.decl.h *.def.h *.o migrate_hooks charmrun
