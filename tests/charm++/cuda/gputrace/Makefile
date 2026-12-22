# +gputrace: GPU kernels and completion delays for Projections. Needs a CUDA
# build with CUPTI and --enable-tracing, and an NVIDIA GPU. CI has none: the
# script that reads the file is tested by tests/util/gpu_rows.
#
# CHARM_DIR defaults to the build root when this directory is reached through
# the build tree; from the source tree spell it out:
#
#   make test CHARM_DIR=../../../../reconverse-linux-arm8-cuda CUDA_ARCH=sm_100

-include ../../../common.mk

CHARM_DIR ?= ../../../..
CHARMC = $(CHARM_DIR)/bin/charmc -O2 $(OPTS)
CUDATOOLKIT_HOME ?= $(if $(CUDA_HOME),$(CUDA_HOME),/usr/local/cuda)
CUDA_ARCH ?= sm_80
NVCC = $(CUDATOOLKIT_HOME)/bin/nvcc -O2 -arch=$(CUDA_ARCH) -I$(CUDATOOLKIT_HOME)/include

TARGET = gputrace
all: $(TARGET)

$(TARGET): $(TARGET).o $(TARGET)CUDA.o
	$(CHARMC) -language charm++ -tracemode projections -o $@ $^

$(TARGET).decl.h: $(TARGET).ci
	$(CHARMC) $<

$(TARGET).o: $(TARGET).C $(TARGET).decl.h
	$(CHARMC) -c $< -o $@

$(TARGET)CUDA.o: $(TARGET).cu
	$(NVCC) -c $< -o $@

# The whole run less the part with tracing off; the part after traceBegin()
# only; and at most 50 kernels of the first.
test: all
	rm -rf out && mkdir -p out/on out/off out/limit
	./$(TARGET) +p1 +gputrace +traceroot out/on > out/on.txt
	python3 check.py out/on out/on.txt idleDone busyDone queuedDone againDone
	./$(TARGET) +p1 +gputrace +traceoff +traceroot out/off > out/off.txt
	python3 check.py out/off out/off.txt againDone
	./$(TARGET) +p1 +gputrace +gputracelimit 50 +traceroot out/limit > out/limit.txt
	grep "left out its last 30 kernels" out/limit.txt
	grep "^END 50 " out/limit/$(TARGET).0.gputrace

clean:
	rm -rf *.decl.h *.def.h *.o $(TARGET) out __pycache__

.PHONY: all test clean
