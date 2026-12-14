-include ../../common.mk
-include ../../../include/conv-mach-opt.mak
CHARMC=../../../bin/charmc $(OPTS)

all: reduction_while_inserting

reduction_while_inserting.decl.h reduction_while_inserting.def.h: reduction_while_inserting.ci
	$(CHARMC) reduction_while_inserting.ci

reduction_while_inserting: reduction_while_inserting.C reduction_while_inserting.decl.h reduction_while_inserting.def.h
	$(CHARMC) -language charm++ reduction_while_inserting.C -o reduction_while_inserting

# Pairs of PEs; three PEs leave PE 2 without a partner. -kid and -created
# need 2 processes (CI's two-process tier); with one, -kid runs the pairs
# and -created prints a skipped line.
test: reduction_while_inserting
	$(call run, ./reduction_while_inserting +p4)
	$(call run, ./reduction_while_inserting +p3)
	$(call run, ./reduction_while_inserting +p6)
	$(call run, ./reduction_while_inserting +p4 -kid)
	$(call run, ./reduction_while_inserting +p4 -created)
	# Y migrates to a busy PE that has not created the array yet and contributes
	# from ckJustMigrated when the array's creation replays it (#4487). The run
	# aborts if no Y was held; 6 PEs held 7-12 in 20 rounds in every measured run.
	$(call run, ./reduction_while_inserting +p6 -busy +randomized_msgq +randomized_seed 7)

smptest: reduction_while_inserting
	$(call run, ./reduction_while_inserting +p4 ++ppn 4)

clean:
	rm -f *.decl.h *.def.h *.o reduction_while_inserting charmrun
