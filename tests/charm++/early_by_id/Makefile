-include ../../common.mk
CHARMC=../../../bin/charmc $(OPTS)

all: early_by_id

early_by_id: early_by_id.decl.h early_by_id.C
	$(CHARMC) -language charm++ early_by_id.C -o early_by_id

early_by_id.decl.h: early_by_id.ci
	$(CHARMC) early_by_id.ci

# 3+ processes are needed for a message to reach the destination before the element
# (netlrts: +p4 is 4 processes); fewer PEs print "skipped".
test: early_by_id
	$(call run, ./early_by_id +p4)
	$(call run, ./early_by_id +p3)

testp: early_by_id
	$(call run, ./early_by_id +p$(P))

smptest: early_by_id
	$(call run, ./early_by_id +p6 ++ppn 2)

clean:
	rm -rf *.decl.h *.def.h early_by_id charmrun
