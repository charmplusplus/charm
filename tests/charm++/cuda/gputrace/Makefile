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

# check.py gets the callbacks whose kernels must be recorded; no other may be.
# on, events   1 PE; completions by HAPI's flag, and by event (as with CUDA
#              older than 12.8, where the first line does not use flags either)
# threads      2 PEs: tracing goes off on PE 0 first, and stays on in the
#              process until the worker's PE stops too
# processes    2 processes: the kernels are in the second one's file
# off          the part after traceBegin() only
# limit        at most 50 kernels of the first line's 80
ON = idleDone busyDone queuedDone againDone
RUNS = on events threads processes off limit

test: all
	rm -rf out && mkdir -p $(RUNS:%=out/%)
	./$(TARGET) +p1 +gputrace +traceroot out/on > out/on.txt
	python3 check.py out/on out/on.txt $(ON)
	./$(TARGET) +p1 +gputrace +gpueventquery +traceroot out/events > out/events.txt
	python3 check.py out/events out/events.txt $(ON)
	./$(TARGET) +p2 +gputrace +traceroot out/threads > out/threads.txt
	python3 check.py out/threads out/threads.txt $(ON) partlyDone
	TESTRUN_PROCS=2 $(call run, ./$(TARGET) +p2 +gputrace +traceroot out/processes ) > out/processes.txt
	python3 check.py out/processes out/processes.txt $(ON) partlyDone
	./$(TARGET) +p1 +gputrace +traceoff +traceroot out/off > out/off.txt
	python3 check.py out/off out/off.txt againDone
	./$(TARGET) +p1 +gputrace +gputracelimit 50 +traceroot out/limit > out/limit.txt
	grep "left out its last 30 kernels" out/limit.txt
	grep "^END 50 " out/limit/$(TARGET).0.gputrace

clean:
	rm -rf *.decl.h *.def.h *.o $(TARGET) out __pycache__

.PHONY: all test clean
