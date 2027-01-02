-include ../../../../common.mk

OPTS = -O3 -g

# Override to build against a different Charm++ build, e.g.
#   make CHARM_DIR=../../../../../reconverse-linux-x86_64-amd
CHARM_DIR ?= ../../../../..
CHARMC = $(CHARM_DIR)/bin/charmc $(OPTS)
CHARM_INC = -I$(CHARM_DIR)/include
LD_LIBS =

# GPU backend to build for: "cuda" or "hip". Defaults to whatever the Charm++
# build in CHARM_DIR was configured with -- cmake appends that backend's
# conv-mach header to conv-mach-opt.h -- so a recursive build in either tree
# needs no flags. Override with GPU=cuda or GPU=hip.
GPU ?= $(if $(shell grep -l conv-mach-hip.h $(CHARM_DIR)/include/conv-mach-opt.h 2>/dev/null),hip,cuda)

ifeq ($(GPU),hip)
  # charmc is a plain host compiler here, so user code needs the platform macro
  # spelled out; hipcc sets it for itself.
  GPU_FLAGS = -D__HIP_PLATFORM_AMD__=ON
  HAPITOOLKIT_HOME ?= $(if $(ROCM_PATH),$(ROCM_PATH),/opt/rocm)
  HAPICC = $(HAPITOOLKIT_HOME)/bin/hipcc
  HAPICC_INC = -I$(HAPITOOLKIT_HOME)/include
  # gfx90a is the MI250X (Frontier); override HIP_ARCH for other devices.
  HIP_ARCH ?= gfx90a
  # -fPIC: charmc links with the system g++, which on Ubuntu and other
  # distributions builds position-independent executables by default; hipcc's
  # clang does not emit position-independent code unless asked.
  HAPI_ARCH_FLAGS = --offload-arch=$(HIP_ARCH) -fPIC
  HAPI_FAST_MATH = -ffast-math
else ifeq ($(GPU),cuda)
  GPU_FLAGS =
  HAPITOOLKIT_HOME ?= $(if $(CUDATOOLKIT_HOME),$(CUDATOOLKIT_HOME),$(if $(CUDA_HOME),$(CUDA_HOME),/usr/local/cuda))
  HAPICC = $(HAPITOOLKIT_HOME)/bin/nvcc
  HAPICC_INC = -I$(HAPITOOLKIT_HOME)/include
  # GPU architecture the kernels are compiled for. Without this nvcc emits only
  # its default target (sm_75 as of CUDA 13), and on a newer device the kernel
  # can fail to launch with nothing but an unchecked error to show for it.
  # sm_80 is the A100; override CUDA_ARCH for other devices (sm_86 A40, sm_90 H100).
  CUDA_ARCH ?= sm_80
  HAPI_ARCH_FLAGS = -arch=$(CUDA_ARCH)
  HAPI_FAST_MATH = -use_fast_math
else
  $(error GPU must be one of "cuda" or "hip", got "$(GPU)")
endif

HAPI_FLAGS = -c -std=c++11 $(HAPI_FAST_MATH) $(OPTS)

TARGET = chantest
all: $(TARGET)

OBJS = $(TARGET).o $(TARGET)CUDA.o

$(TARGET): $(OBJS)
	$(CHARMC) $(GPU_FLAGS) -language charm++ -balancer TreeLB -o $@ $(OBJS) $(LD_LIBS)

$(TARGET).decl.h: $(TARGET).ci
	$(CHARMC) $(GPU_FLAGS) $<

$(TARGET).def.h: $(TARGET).ci

$(TARGET).o: $(TARGET).C $(TARGET).decl.h $(TARGET).def.h
	$(CHARMC) $(GPU_FLAGS) -c $<

$(TARGET)CUDA.o: $(TARGET).cu
	$(HAPICC) $(GPU_FLAGS) -o $@ $(HAPI_FLAGS) $(HAPI_ARCH_FLAGS) $(HAPICC_INC) $(CHARM_INC) $<

test: all test-abort test-batch
	$(call run, ./$(TARGET) +p2)
	$(call run, ./$(TARGET) +p2 -l)
	$(call run, ./$(TARGET) +p2 -q)
	$(call run, ./$(TARGET) +p2 -r)
	$(call run, ./$(TARGET) +p2 -a -i 30 -d 8 -u 200)
	$(call run, ./$(TARGET) +p2 -H)
	$(call run, ./$(TARGET) +p2 -H -m 2)
	$(call run, ./$(TARGET) +p2 -Z)
	$(call run, ./$(TARGET) +p2 -Z -m 2)
	$(call run, ./$(TARGET) +p2 -Y)
	$(call run, ./$(TARGET) +p2 -B)
	$(call run, ./$(TARGET) +p2 -K)
	$(call run, ./$(TARGET) +p2 -W)
	$(call one_process,-G)
	$(call run, ./$(TARGET) +p2 -Q $(QUIET))
	$(call run, ./$(TARGET) +p2 -L $(QUIET))

# The modes that must abort, each with its message (grep -E).
ABORT_n = CkChannel::put \(CkPut\): channel [0-9a-f]+'s sending copy is bound to PE 0, where its first put or attach ran, but is used on PE 1
ABORT_o = CkChannel::assignment or destruction: channel [0-9a-f]+'s sending copy is bound to PE 0, where its first put or attach ran, but is used on PE 1
ABORT_x = CkChannel: channel [0-9a-f]+ has a second sender
ABORT_e = CkPut: channel [0-9a-f]+ was destroyed by its owner; no put may follow the destroy
ABORT_c = CkChannel::put \(CkPut\): this object was copied, and the copy holds channel
ABORT_R = CkChannel: channel [0-9a-f]+ was assigned again over a sender's copy that has made [0-9]+ put\(s\)
ABORT_D = CkChannel: a sender's copy of channel [0-9a-f]+ was assigned over or destroyed with [0-9]+ put\(s\) not done
# Quiet steps (cell M147 quietCkChannel): a put still in flight at the call,
# and a channel call during the step, one row per checked call (-E -C: r
# release, p put, a attach, d destroy, n constructor, x an owner's destructor).
# The rows run with $(QUIET).
ABORT_A = during a quiet step \[combo M147\]: the put was still in flight at CkStartQuietStep
QUIET_CALL = called on PE [0-9]+ during a quiet step \[combo M147\]
ABORT_E = CkChannel::release: $(QUIET_CALL)
ABORT_Ep = CkPut \(into a CkChannel\): $(QUIET_CALL)
ABORT_Ea = CkChannel::attach: $(QUIET_CALL)
ABORT_Ed = CkChannel::destroy: $(QUIET_CALL)
ABORT_En = CkChannel \(constructor\): $(QUIET_CALL)
ABORT_Ex = ~CkChannel \(destructor of an owner\): $(QUIET_CALL)
# -Q, -L, -A, -E: every element migrates at each quiet step
QUIET = +balancer RotateLB

# Each run must exit nonzero and print ABORT_$(1). -n and -o need one process:
# with TESTRUN_PROCS=2 they stop at chantest's own check, counted as skipped.
# -A and -E need a build with error checking: in another, chantest aborts with
# "[chantest] -A skipped (no error checking): ..." (text that also matches
# ABORT_A), counted as skipped.
# $(1): the mode letter; $(2): more arguments; $(3): for -E, the letter of -C
# (the row's output file and message are abort-E$(3).out and ABORT_E$(3))
define expect_abort
	@$(call run, ./$(TARGET) +p2 -$(1) $(2) $(if $(3),-C $(3)) ) > abort-$(1)$(3).out 2>&1; rc=$$?; \
	if grep -q "need both PEs in one process" abort-$(1)$(3).out; then \
	  echo "chantest -$(1)$(if $(3), -C $(3)) skipped (needs one process)"; \
	elif grep -qF "[chantest] -$(1) skipped (no error checking)" abort-$(1)$(3).out; then \
	  echo "chantest -$(1)$(if $(3), -C $(3)) skipped (no error checking)"; \
	elif [ $$rc -eq 0 ]; then \
	  cat abort-$(1)$(3).out; echo "chantest -$(1)$(if $(3), -C $(3)): expected a nonzero exit"; exit 1; \
	elif ! grep -qE "$(ABORT_$(1)$(3))" abort-$(1)$(3).out; then \
	  cat abort-$(1)$(3).out; echo "chantest -$(1)$(if $(3), -C $(3)): abort message missing"; exit 1; \
	else \
	  echo "chantest -$(1)$(if $(3), -C $(3)) passed (exit $$rc)"; \
	fi
endef

# A mode that needs one process: with TESTRUN_PROCS=2 it stops at chantest's
# own check, counted as skipped. $(1): the options
define one_process
	@$(call run, ./$(TARGET) +p2 $(1) ) > oneproc.out 2>&1; rc=$$?; cat oneproc.out; \
	if grep -q "needs both PEs in one process" oneproc.out; then \
	  echo "chantest $(1) skipped (needs one process)"; \
	elif [ $$rc -ne 0 ]; then \
	  echo "chantest $(1): exit $$rc"; exit 1; \
	fi
endef

test-abort: all
	$(call expect_abort,n)
	$(call expect_abort,o)
	$(call expect_abort,x)
	$(call expect_abort,e)
	$(call expect_abort,c)
	$(call expect_abort,R)
	$(call expect_abort,D)
	$(call expect_abort,A,$(QUIET))
	$(call expect_abort,E,$(QUIET))
	$(call expect_abort,E,$(QUIET),p)
	$(call expect_abort,E,$(QUIET),a)
	$(call expect_abort,E,$(QUIET),d)
	$(call expect_abort,E,$(QUIET),n)
	$(call expect_abort,E,$(QUIET),x)

# -b 4: four puts per step from a source that a 10 ms kernel on the element's
# stream writes. Without a stream each copy must wait for the kernel, and every
# PE's CHAN-STATS line must report no batched copy (a stream-0 batch is copied
# one by one). With -S the puts name that stream; built with CUDA 12.8 or later
# (the run says "batched copies expected"), every PE must then report batched
# copies, since a refused batch falls back to one copy per put silently.
# Between hosts the receiver reads, so -b needs one host: on processes
# spread over hosts it stops at chantest's own check, counted as skipped.
# $(1): extra flags, $(2): output file
define expect_batch
	@CHARM_CHANNEL_STATS=1 $(call run, ./$(TARGET) +p2 -b 4 $(1) ) > $(2) 2>&1; rc=$$?; cat $(2); \
	lines=$$(grep -c 'batched copies:' $(2)); made=$$(grep -c 'batched copies: [1-9]' $(2)); \
	if [ $$rc -ne 0 ] && grep -q -- '-b needs one host' $(2); then \
	  echo "chantest -b $(1) skipped (needs one host)"; exit 0; \
	elif [ $$rc -ne 0 ]; then \
	  echo "chantest -b $(1): failed (exit $$rc)"; exit 1; \
	elif grep -q 'batched copies expected' $(2); then \
	  if [ $$lines -eq 0 ] || [ $$made -ne $$lines ]; then \
	    echo "chantest -b $(1): $$made of $$lines PEs made batched copies, all expected"; exit 1; fi; \
	elif [ $$made -ne 0 ]; then \
	  echo "chantest -b $(1): $$made of $$lines PEs made batched copies, none expected"; exit 1; \
	fi; \
	echo "chantest -b $(1) passed ($$made of $$lines PEs made batched copies)"
endef

test-batch: all
	$(call expect_batch,,batch.out)
	$(call expect_batch,-S,batch-S.out)

clean:
	rm -f *.decl.h *.def.h conv-host *.o $(TARGET) charmrun abort-*.out batch.out batch-S.out oneproc.out
