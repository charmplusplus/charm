# tests/charm++/cuda/gpuload -- per-object device time (LDObjData::gpuTime),
# measured with CUPTI on CUDA and rocprofiler-sdk on HIP; see gpuload.C.
#
# Pick the backend with GPU=cuda (the default) or GPU=hip, as for hapitest.
# CHARM_DIR defaults to ../../../.. , the Charm++ build root when this
# directory is reached through the build tree; from the source tree spell it
# out:
#
#   make GPU=hip  CHARM_DIR=../../../../reconverse-linux-x86_64-amd
#   make GPU=cuda CHARM_DIR=../../../../reconverse-linux-x86_64-cuda CUDA_ARCH=sm_80

OPTS = -O2 -g

GPU ?= cuda

ifeq ($(GPU),hip)
  GPU_FLAGS = -D__HIP_PLATFORM_AMD__=ON
  HAPITOOLKIT_HOME ?= $(if $(ROCM_PATH),$(ROCM_PATH),/opt/rocm)
  HAPICC = $(HAPITOOLKIT_HOME)/bin/hipcc
  HAPICC_INC = -I$(HAPITOOLKIT_HOME)/include
  # gfx90a is the MI250X (Frontier); override HIP_ARCH elsewhere.
  HIP_ARCH ?= gfx90a
  # -fPIC: see hapitest's Makefile.
  HAPI_ARCH_FLAGS = --offload-arch=$(HIP_ARCH) -fPIC
else ifeq ($(GPU),cuda)
  GPU_FLAGS =
  HAPITOOLKIT_HOME ?= $(if $(CUDATOOLKIT_HOME),$(CUDATOOLKIT_HOME),$(if $(CUDA_HOME),$(CUDA_HOME),/usr/local/cuda))
  HAPICC = $(HAPITOOLKIT_HOME)/bin/nvcc
  HAPICC_INC = -I$(HAPITOOLKIT_HOME)/include
  # sm_80 is the A100; override CUDA_ARCH for other devices.
  CUDA_ARCH ?= sm_80
  HAPI_ARCH_FLAGS = -arch=$(CUDA_ARCH)
else
  $(error GPU must be one of "cuda" or "hip", got "$(GPU)")
endif

CHARM_DIR ?= ../../../..
CHARMC = $(CHARM_DIR)/bin/charmc $(OPTS)
CHARM_INC = -I$(CHARM_DIR)/include

HAPI_FLAGS = -O2 -g -c -std=c++14

TARGET = gpuload
all: $(TARGET)

OBJS = $(TARGET).o $(TARGET)CUDA.o GpuLoadLB.o

$(TARGET): $(OBJS)
	$(CHARMC) $(GPU_FLAGS) -language charm++ -o $@ $(OBJS)

$(TARGET).decl.h $(TARGET).def.h: $(TARGET).ci
	$(CHARMC) $(GPU_FLAGS) $<

GpuLoadLB.decl.h GpuLoadLB.def.h: GpuLoadLB.ci
	$(CHARMC) $(GPU_FLAGS) $<

$(TARGET).o: $(TARGET).C $(TARGET).decl.h $(TARGET).def.h GpuLoadLB.decl.h GpuLoadLB.h
	$(CHARMC) $(GPU_FLAGS) -c $<

GpuLoadLB.o: GpuLoadLB.C GpuLoadLB.decl.h GpuLoadLB.def.h GpuLoadLB.h
	$(CHARMC) $(GPU_FLAGS) -c $<

$(TARGET)CUDA.o: $(TARGET).cu
	$(HAPICC) $(GPU_FLAGS) -o $@ $(HAPI_FLAGS) $(HAPI_ARCH_FLAGS) $(HAPICC_INC) $(CHARM_INC) $<

clean:
	rm -f *.decl.h *.def.h conv-host *.o $(TARGET) charmrun

# Two PEs (the central balancer skips its step on one; the test serializes the
# kernels of a process, so the two PEs may share a GPU), then with the
# measurement switched off, where every measured element must read 0.
test: all
	./$(TARGET) +pe 2 +balancer GpuLoadLB
	CHARM_LB_GPU_MEASURE=0 ./$(TARGET) +pe 2 +balancer GpuLoadLB -unmeasured

# Entry-method rate with device-time tracing on and off, without and with a
# kernel launch in each entry method.
RATE_ITERS = 200000
rate: all
	./$(TARGET) +pe 1 +balancer GpuLoadLB -rate $(RATE_ITERS)
	CHARM_LB_GPU_MEASURE=0 ./$(TARGET) +pe 1 +balancer GpuLoadLB -rate $(RATE_ITERS)
	./$(TARGET) +pe 1 +balancer GpuLoadLB -rate $(RATE_ITERS) -ratekernel 1
	CHARM_LB_GPU_MEASURE=0 ./$(TARGET) +pe 1 +balancer GpuLoadLB -rate $(RATE_ITERS) -ratekernel 1
