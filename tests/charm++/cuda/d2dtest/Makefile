# tests/charm++/cuda/d2dtest -- stage 9.2 acceptance test (GPU-direct D2D).
#
# Builds against either GPU backend from one source; pick with GPU=cuda (the
# default) or GPU=hip. Only d2dtest.cu goes through nvcc/hipcc -- d2dtest.C is
# compiled by charmc on purpose, so that the headers are exercised the way user
# code actually sees them.
#
# CHARM_DIR defaults to ../../../.. , which is the Charm++ build root when this
# directory is reached through the build tree (<build>/tests/charm++/cuda/
# d2dtest) -- the same convention every other test and example Makefile uses.
# Building straight out of the source tree needs it spelled out:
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
  # -ffp-contract=off: the payload check in d2dtest.C is an exact double
  # comparison, so the kernel must not contract arithmetic into an FMA that
  # rounds differently from the host expression.
  # -fPIC: charmc links with the system g++, which on Ubuntu and other
  # distributions builds position-independent executables by default; hipcc's
  # clang does not emit position-independent code unless asked.
  HAPI_ARCH_FLAGS = --offload-arch=$(HIP_ARCH) -ffp-contract=off -fPIC
  LD_LIBS =
else ifeq ($(GPU),cuda)
  GPU_FLAGS =
  HAPITOOLKIT_HOME ?= $(if $(CUDATOOLKIT_HOME),$(CUDATOOLKIT_HOME),$(if $(CUDA_HOME),$(CUDA_HOME),/usr/local/cuda))
  HAPICC = $(HAPITOOLKIT_HOME)/bin/nvcc
  HAPICC_INC = -I$(HAPITOOLKIT_HOME)/include
  # sm_80 is the A100; override CUDA_ARCH for other devices.
  CUDA_ARCH ?= sm_80
  # -fmad=false: see the HIP branch -- keep the kernel from contracting
  # arithmetic, which the exact payload comparison would notice.
  HAPI_ARCH_FLAGS = -arch=$(CUDA_ARCH) -fmad=false
  LD_LIBS =
else
  $(error GPU must be one of "cuda" or "hip", got "$(GPU)")
endif

CHARM_DIR ?= ../../../..
CHARMC = $(CHARM_DIR)/bin/charmc $(OPTS)
# Every run goes through testrun, so that TESTRUN_PROCS and TESTRUN_LAUNCHER
# (a site run inside a batch allocation) take effect.
run = $(CHARM_DIR)/bin/testrun $(PRETESTOPTS) $(1) $(TESTOPTS)
CHARM_INC = -I$(CHARM_DIR)/include

HAPI_FLAGS = -O2 -g -c -std=c++14

TARGET = d2dtest
all: $(TARGET)

OBJS = $(TARGET).o $(TARGET)CUDA.o

$(TARGET): $(OBJS)
	$(CHARMC) $(GPU_FLAGS) -language charm++ -module CommonLBs -o $@ $(OBJS) $(LD_LIBS)

$(TARGET).decl.h $(TARGET).def.h: $(TARGET).ci
	$(CHARMC) $(GPU_FLAGS) $<

$(TARGET).o: $(TARGET).C $(TARGET).decl.h $(TARGET).def.h
	$(CHARMC) $(GPU_FLAGS) -c $<

$(TARGET)CUDA.o: $(TARGET).cu
	$(HAPICC) $(GPU_FLAGS) -o $@ $(HAPI_FLAGS) $(HAPI_ARCH_FLAGS) $(HAPICC_INC) $(CHARM_INC) $<

clean:
	rm -f *.decl.h *.def.h conv-host *.o $(TARGET) charmrun abort-*.out

# A bare `make test` runs two PEs in one process: the same-process (MEMCPY)
# path only. TESTRUN_PROCS=2 runs two processes (the IPC path on one node, the
# RDMA path with TESTRUN_LAUNCHER placing them on two nodes) -- see README.txt.
# The -m line stays in one process: it needs two PEs in a process.
# $(1): the posted bytes (the source is 1024 doubles, 8192 bytes)
LENGTH_MSG = Zero-copy device post: the post entry method changed the length parameter of RingGroup::recvSized, operation 0: posted $(1) bytes, sent 8192; set only the pointer; a device post cannot post a larger buffer

# $(1): a -p mode that must exit nonzero and print $(2)
define expect_abort
	@$(call run, ./$(TARGET) +p2 -p $(1) ) > abort-$(1).out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then cat abort-$(1).out; echo "d2dtest -p $(1): expected a nonzero exit"; exit 1; \
	elif ! grep "$(2)" abort-$(1).out > /dev/null; then cat abort-$(1).out; echo "d2dtest -p $(1): abort message missing"; exit 1; \
	else echo "d2dtest -p $(1) passed (exit $$rc)"; fi
endef

test: all
	$(call run, ./$(TARGET) +p2 )
	$(call run, ./$(TARGET) +p2 -p equal )
	TESTRUN_PROCS=1 $(call run, ./$(TARGET) +p2 -m +balancer RotateLB )
	$(call expect_abort,larger,$(call LENGTH_MSG,8704))
	$(call expect_abort,smaller,$(call LENGTH_MSG,8184))
