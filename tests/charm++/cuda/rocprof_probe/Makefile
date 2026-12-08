# tests/charm++/cuda/rocprof_probe -- standalone HIP program, no Charm++: checks
# rocprofiler-sdk registration and the external correlation id on buffered
# kernel-dispatch records, which hapi's per-object GPU time on HIP rests on.
# See rocprof_probe.cpp. Needs ROCm 6.2 or later with rocprofiler-sdk and one
# AMD GPU.

ROCM_PATH ?= /opt/rocm
HIPCC = $(ROCM_PATH)/bin/hipcc
# gfx90a is the MI250X (Frontier); override HIP_ARCH elsewhere.
HIP_ARCH ?= gfx90a
ROCPROF_LIBDIR = $(firstword $(wildcard $(ROCM_PATH)/lib/librocprofiler-sdk.so $(ROCM_PATH)/lib64/librocprofiler-sdk.so))

all: rocprof_probe

rocprof_probe: rocprof_probe.cpp
	$(HIPCC) -O2 -g --offload-arch=$(HIP_ARCH) -I$(ROCM_PATH)/include -o $@ $< \
	  -L$(dir $(ROCPROF_LIBDIR)) -lrocprofiler-sdk -pthread

clean:
	rm -f rocprof_probe

test: all
	./rocprof_probe
	./rocprof_probe -defer
	./rocprof_probe -late
