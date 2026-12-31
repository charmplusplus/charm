-include ../../common.mk
CHARMC=../../../bin/ampicxx $(OPTS) $(MOPTS)

# In a GPU build a process of a rescalable run may see only one GPU.
export CUDA_VISIBLE_DEVICES = 0
export HIP_VISIBLE_DEVICES = 0

all: rescale_refused

rescale_refused: rescale_refused.C
	$(CHARMC) -o $@ $< -module CommonLBs

# In 2 processes whatever TESTRUN_PROCS is; LCI over libfabric can change the
# processes, so that the refusal is AMPI's.
test: all
	TESTRUN_PROCS=2 LCI_ATTR_BACKEND=ofi $(call run, ./rescale_refused +p2 +vp4 +rescalable +balancer GreedyRefineCentralLB) > rescale_refused.out 2>&1; rc=$$?; \
	cat rescale_refused.out; [ $$rc -eq 0 ] && grep -q "rescale_refused: PASSED" rescale_refused.out
	rm -f rescale_refused.out

clean:
	rm -f *.o rescale_refused rescale_refused.out charmrun ampirun
