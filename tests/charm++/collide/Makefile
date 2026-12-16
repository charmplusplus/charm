-include ../../common.mk
CHARMC=../../../bin/charmc $(OPTS)

# The Collide library is a module that the charm++ build target alone does not
# produce (`./build LIBS` or `all-test` does). Without it, this test is a no-op.
COLLIDE_LIB := $(wildcard ../../../lib/libmodulecollidecharm.a)

ifeq ($(COLLIDE_LIB),)
all test testp smptest:
	@echo "collide: skipped, libmodulecollidecharm.a is not in this build (built by ./build LIBS)"
else
all: collide_test

collide_test: collide_test.decl.h collide_test.C
	$(CHARMC) -language charm++ -module collidecharm collide_test.C -o collide_test

collide_test.decl.h: collide_test.ci
	$(CHARMC) collide_test.ci

# "2" runs fewer chunks than PEs, so some PEs have no contributor in a step.
test: collide_test
	$(call run, ./collide_test +p1)
	$(call run, ./collide_test +p4)
	$(call run, ./collide_test 2 +p4)
	$(call run, ./collide_test dist +p4)
	$(call run, ./collide_test 2 dist +p4)
	# Checkpoint after step 2, then restart on the same, fewer and more PEs. Step 3
	# creates voxels, which need correct broadcast numbers and unused element ids.
	-rm -rf log
	$(call run, ./collide_test ckpt +p4)
	-sync
	$(call run, ./collide_test +p4 +restart log)
	$(call run, ./collide_test +p2 +restart log)
	-rm -rf log
	$(call run, ./collide_test dist ckpt +p3)
	-sync
	$(call run, ./collide_test +p2 +restart log)
	$(call run, ./collide_test +p4 +restart log)
	# Checkpoint again right after a restart on fewer PEs, then restart on 4: PEs 2 and
	# 3 come back while voxels they created in the first run are still alive.
	-rm -rf log log2
	$(call run, ./collide_test ckpt2 +p4)
	-sync
	$(call run, ./collide_test +p2 +restart log)
	-sync
	$(call run, ./collide_test +p4 +restart log2)
	-rm -rf log log2

testp: collide_test
	$(call run, ./collide_test +p$(P))
	$(call run, ./collide_test 1 +p$(P))
	$(call run, ./collide_test dist +p$(P))

smptest: collide_test
	$(call run, ./collide_test +p4 ++ppn 2)
	$(call run, ./collide_test 2 dist +p4 ++ppn 2)
endif

clean:
	rm -rf *.decl.h *.def.h *.o collide_test charmrun log log2
