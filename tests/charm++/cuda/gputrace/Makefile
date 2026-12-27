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
run = $(CHARM_DIR)/bin/testrun $(PRETESTOPTS) $(1) $(TESTOPTS)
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
# on           1 PE
# threads      2 PEs: tracing goes off on PE 0 first, and stays on in the
#              process until the worker's PE stops too; at the end it is off on
#              the worker's PE only, whose kernels are still recorded
# processes    2 processes: the kernels are in the second one's file
# off          the part after traceBegin() only
# legacy, thread   the work is on one of CUDA's two default streams
# shared       2 PEs of one device use one stream in turns
# kernel, sharedkernel   the completion flags are written by a kernel of HAPI's
# limit        at most 50 kernels of the first line's 80
# kernellimit  the same, each kernel with its launch although the flag kernels
#              have launches too
# lostflag     the limit keeps no flag kernel of the callbacks that are recorded
#              after the worker's PE did not trace: they get no other's times
# exit         a kernel that still runs at CkExit, with its callback pending, on
#              a device that HAPI does not know: complete in the file
# events and *events   completions by event, not by HAPI's flag (with CUDA older
#              than 12.8 no line uses flags)
ON = idleDone busyDone queuedDone againDone
RUNS = on events threads processes off legacy legacyevents thread threadevents \
       shared sharedevents kernel sharedkernel limit kernellimit lostflag exit

# $(call traced,run,options): one process
traced = TESTRUN_PROCS=1 $(call run, ./$(TARGET) +gputrace +traceroot out/$(1) $(2) ) > out/$(1).txt
check = python3 check.py out/$(1) out/$(1).txt $(2)
BY_KERNEL = grep -E "written by a flag kernel|this runtime cannot name a stream"
comma := ,
ONE_GPU = CUDA_VISIBLE_DEVICES=$(firstword $(subst $(comma), ,$(CUDA_VISIBLE_DEVICES)) 0)

test: all
	rm -rf out && mkdir -p $(RUNS:%=out/%)
	$(call traced,on,+p1)
	$(call check,on,$(ON))
	$(call traced,events,+p1 +gpueventquery)
	$(call check,events,$(ON))
	$(call traced,threads,+p2)
	$(call check,threads,$(ON) partlyDone unloggedDone=kernels)
	TESTRUN_PROCS=2 $(call run, ./$(TARGET) +p2 +gputrace +traceroot out/processes ) > out/processes.txt
	$(call check,processes,$(ON) partlyDone)
	$(call traced,off,+p1 +traceoff)
	$(call check,off,againDone)
	$(call traced,legacy,+p1 -stream legacy)
	$(call check,legacy,$(ON))
	$(call traced,legacyevents,+p1 -stream legacy +gpueventquery)
	$(call check,legacyevents,$(ON))
	$(call traced,thread,+p1 -stream thread)
	$(call check,thread,$(ON))
	$(call traced,threadevents,+p1 -stream thread +gpueventquery)
	$(call check,threadevents,$(ON))
	$(ONE_GPU) $(call traced,shared,+p2 -shared)
	$(call check,shared,idleDone busyDone)
	$(ONE_GPU) $(call traced,sharedevents,+p2 -shared +gpueventquery)
	$(call check,sharedevents,idleDone busyDone)
	$(call traced,kernel,+p1 +gpuflagkernel)
	$(BY_KERNEL) out/kernel.txt
	$(call check,kernel,$(ON))
	$(ONE_GPU) $(call traced,sharedkernel,+p2 -shared +gpuflagkernel)
	$(BY_KERNEL) out/sharedkernel.txt
	$(call check,sharedkernel,idleDone busyDone)
	$(call traced,limit,+p1 +gputracelimit 50)
	grep "left out its last 30 kernels" out/limit.txt
	grep "^END 50 " out/limit/$(TARGET).0.gputrace
	$(call traced,kernellimit,+p1 +gpuflagkernel +gputracelimit 50)
	$(BY_KERNEL) out/kernellimit.txt
	grep "^END 50 0 0 0 50 30$$" out/kernellimit/$(TARGET).0.gputrace
	$(call traced,lostflag,+p2 -untraced +gpuflagkernel +gputracelimit 20)
	$(BY_KERNEL) out/lostflag.txt
	grep "^END 20 0 0 0 10 20$$" out/lostflag/$(TARGET).0.gputrace
	! grep "^DONE" out/lostflag/$(TARGET).0.gputrace | tail -n +2 | grep -v " 0 0 [0-9]*$$"
	$(call traced,exit,+p1 -exit +gpumap none)
	grep "^END 1 0 0 0 1 0$$" out/exit/$(TARGET).0.gputrace

clean:
	rm -rf *.decl.h *.def.h *.o $(TARGET) out __pycache__

.PHONY: all test clean
