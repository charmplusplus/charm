-include ../../common.mk
CHARMC=../../../bin/ampicxx $(OPTS)

all: gpu_invoke_wr

gpu_invoke_wr: gpu_invoke_wr.o
	$(CHARMC) -o gpu_invoke_wr gpu_invoke_wr.o

gpu_invoke_wr.o: gpu_invoke_wr.C
	$(CHARMC) -c gpu_invoke_wr.C

clean:
	rm -f *.o gpu_invoke_wr ampirun charmrun conv-host *~

# Needs a CUDA or HIP build and a GPU (tests/ampi/Makefile lists this
# directory only on a GPU build).
test: gpu_invoke_wr
	$(call run, ./gpu_invoke_wr +p1 +vp1)
	$(call run, ./gpu_invoke_wr +p1 +vp4)
	$(call run, ./gpu_invoke_wr +p2 +vp4)

testp: gpu_invoke_wr
	$(call run, ./gpu_invoke_wr +p$(P) +vp$$(( $(P) * 2 )) )
