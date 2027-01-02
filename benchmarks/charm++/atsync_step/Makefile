-include ../../common.mk
CHARMC=../../../bin/charmc $(OPTS)

all: atsync_step

atsync_step: atsync_step.o
	$(CHARMC) -language charm++ -o atsync_step atsync_step.o -module CommonLBs

atsync_step.decl.h atsync_step.def.h: atsync_step.ci
	$(CHARMC) atsync_step.ci

atsync_step.o: atsync_step.C atsync_step.decl.h
	$(CHARMC) -c atsync_step.C

# The regions rows check their ATSYNC_STEP line: the way the data went, and
# that RotateLB migrated the elements.
test: all
	$(call run, ./atsync_step +p1 -e 16 -steps 10 -warmup 2 +balancer GreedyRefineCentralLB )
	@$(call run, ./atsync_step +p2 -e 4 -steps 4 -warmup 1 -iters 3 -regions +balancer RotateLB ) > atsync-direct.out 2>&1; \
	rc=$$?; cat atsync-direct.out; \
	if [ $$rc -ne 0 ] || ! grep -q 'ATSYNC_STEP .*way=region_direct .*migrations=[1-9]' atsync-direct.out; then \
	  echo "atsync_step -regions: exit $$rc, or no ATSYNC_STEP line with way=region_direct and migrations"; exit 1; \
	fi
	@$(call run, ./atsync_step +p2 -e 4 -steps 4 -warmup 1 -iters 3 -regions +balancer RotateLB +region_messages ) > atsync-msg.out 2>&1; \
	rc=$$?; cat atsync-msg.out; \
	if [ $$rc -ne 0 ] || ! grep -q 'ATSYNC_STEP .*way=region_message .*migrations=[1-9]' atsync-msg.out; then \
	  echo "atsync_step -regions +region_messages: exit $$rc, or no ATSYNC_STEP line with way=region_message and migrations"; exit 1; \
	fi

testp: all
	$(call run, ./atsync_step +p$(P) -e 16 -steps 10 -warmup 2 +balancer GreedyRefineCentralLB )

clean:
	rm -f *.decl.h *.def.h *.o atsync_step charmrun atsync-direct.out atsync-msg.out
