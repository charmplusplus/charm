-include ../../common.mk
CHARMC=../../../bin/ampicxx $(OPTS)

all: async_migrate

async_migrate: test.o
	$(CHARMC) -o async_migrate test.o -module CommonLBs

test.o: test.C
	$(CHARMC) -c test.C

clean:
	rm -f *.o async_migrate conv-host charmrun ampirun

# The argument 1 makes the run fail unless some rank moved. Without +LBAsync
# a moved rank can land after its destination resumed the step; with it the
# step's moves are posted and taken before the resume.
test: async_migrate
	$(call run, ./async_migrate 1 +p2 +vp8 +balancer GreedyRefineCentralGPULB )
	$(call run, ./async_migrate 1 +p4 +vp16 +balancer GreedyRefineCentralGPULB )
	$(call run, ./async_migrate 1 +p4 +vp16 +LBAsync +balancer GreedyRefineCentralGPULB )

testp: async_migrate
	$(call run, ./async_migrate 1 +p$(P) +vp$$(( $(P) * 4 )) +balancer GreedyRefineCentralGPULB )
