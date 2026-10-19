-include ../../../common.mk

# Build against a CUDA-enabled Charm++, e.g.
#   make CHARM_DIR=/path/to/charm/reconverse-linux-x86_64-cuda
# The CPU version's directory supplies sssp.ci, sssp_common.h and sssp_types.h.
CHARM_DIR ?= ../../../..
CHARMC = $(CHARM_DIR)/bin/charmc -O3 $(OPTS)
CPU = ../sssp-rescale

NVCC ?= nvcc
NVCC_FLAGS = -O3 -std=c++14 \
  -gencode arch=compute_75,code=sm_75 \
  -gencode arch=compute_86,code=sm_86 \
  -gencode arch=compute_86,code=compute_86

all: sssp_gpu

sssp_gpu: sssp_gpu.o sssp_kernels.o
	$(CHARMC) -language charm++ -module CommonLBs -o sssp_gpu sssp_gpu.o sssp_kernels.o

sssp.decl.h: $(CPU)/sssp.ci
	$(CHARMC) $(CPU)/sssp.ci

sssp_gpu.o: sssp_gpu.C sssp.decl.h sssp_gpu.h $(CPU)/sssp_common.h $(CPU)/sssp_types.h
	$(CHARMC) -I$(CPU) -c sssp_gpu.C

sssp_kernels.o: sssp_kernels.cu sssp_gpu.h $(CPU)/sssp_types.h
	$(NVCC) $(NVCC_FLAGS) -I$(CPU) -c sssp_kernels.cu -o sssp_kernels.o

clean:
	rm -f *.decl.h *.def.h *.o sssp_gpu charmrun
