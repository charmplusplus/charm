# tests/charm++/cuda/persistent -- device regions (CkRegion of CkMem::Device,
# CkPut/CkGet with streams) on GPUs, and their migration.
#
# Builds against either GPU backend; pick with GPU=cuda (the default) or
# GPU=hip. rdshim.cu (the kernels and the device calls) goes through nvcc or
# hipcc; the test programs are compiled by charmc. GPU=mock builds the same
# programs against a build without CUDA or HIP, over reconverse's mock device
# operations (rdshim_mock.C; device memory is host memory on two devices): a
# check of the tests' logic, not a GPU test.
#
# CHARM_DIR defaults to ../../../.., the Charm++ build root when this
# directory is reached through the build tree, as for the siblings; from the
# source tree spell it out:
#
#   make GPU=cuda CHARM_DIR=../../../../reconverse-linux-x86_64-cuda CUDA_ARCH=sm_80
#   make GPU=mock CHARM_DIR=../../../../reconverse-darwin-arm8 test-mock
#
# Rules (the scheduled site runs): every run goes through $(call run, ...),
# the exit code decides, a run whose devices or peer access are missing
# prints "skipped: <reason>" and exits 0, and nothing waits on a timer.
#
# Targets:
#   test           one host: 1 PE; 2 PEs on 2 GPUs in one process; 2
#                  processes through IPC, through the network
#                  (+region_device_ipc off) and staged (+nordma); migration;
#                  the refusal P41 (CkRegion::alloc of device memory under
#                  +gpupool); uneven element counts (-elems) with a PE, and
#                  in 3 processes a process, that starts with none; 2 PEs
#                  per process across processes (IPC and network); and
#                  test-quiet. This directory has no tiers: no CI job runs it.
#                  Two processes go through testrun's TESTRUN_PROCS=2 (lcrun,
#                  or TESTRUN_LAUNCHER under a batch system, which must show
#                  both GPUs to every process for the IPC case).
#   test-quiet     tests/charm++/persistent's region_quiet -device: its
#                  halo of device regions across quiet steps, every cell
#                  migrating at each, in 1 and 2 processes, direct mode.
#   test-2nodes    two hosts, one process each (TESTRUN_LAUNCHER must place
#                  them on two hosts): the network and staged paths, and
#                  migration between the hosts (1 and 2 PEs per process).

-include ../../../common.mk

OPTS = -O2 -g

GPU ?= cuda

ifeq ($(GPU),hip)
  GPU_FLAGS = -D__HIP_PLATFORM_AMD__=ON
  HAPITOOLKIT_HOME ?= $(if $(ROCM_PATH),$(ROCM_PATH),/opt/rocm)
  HAPICC = $(HAPITOOLKIT_HOME)/bin/hipcc
  # gfx90a is the MI250X (Frontier); override HIP_ARCH elsewhere.
  HIP_ARCH ?= gfx90a
  # -fPIC: charmc links with the system g++, which builds position-independent
  # executables by default; hipcc's clang does not emit such code unless asked.
  HAPI_ARCH_FLAGS = --offload-arch=$(HIP_ARCH) -fPIC
  SHIM = rdshim.o
else ifeq ($(GPU),cuda)
  GPU_FLAGS =
  HAPITOOLKIT_HOME ?= $(if $(CUDATOOLKIT_HOME),$(CUDATOOLKIT_HOME),$(if $(CUDA_HOME),$(CUDA_HOME),/usr/local/cuda))
  HAPICC = $(HAPITOOLKIT_HOME)/bin/nvcc
  # sm_80 is the A100; override CUDA_ARCH for other devices (sm_86 the A40).
  CUDA_ARCH ?= sm_80
  HAPI_ARCH_FLAGS = -arch=$(CUDA_ARCH)
  SHIM = rdshim.o
else ifeq ($(GPU),mock)
  GPU_FLAGS =
  SHIM = rdshim_mock.o
else
  $(error GPU must be one of "cuda", "hip" or "mock", got "$(GPU)")
endif

CHARM_DIR ?= ../../../..
CHARMC = $(CHARM_DIR)/bin/charmc $(OPTS)

PROGS = region_device region_device_migrate region_quiet
all: $(PROGS)

region_device: region_device.o $(SHIM)
	$(CHARMC) $(GPU_FLAGS) -language charm++ -o $@ region_device.o $(SHIM)

region_device.decl.h: region_device.ci
	$(CHARMC) $(GPU_FLAGS) $<

region_device.o: region_device.C region_device.decl.h rdshim.h
	$(CHARMC) $(GPU_FLAGS) -c $<

region_device_migrate: region_device_migrate.o $(SHIM)
	$(CHARMC) $(GPU_FLAGS) -language charm++ -o $@ region_device_migrate.o $(SHIM) -module CommonLBs

region_device_migrate.decl.h: region_device_migrate.ci
	$(CHARMC) $(GPU_FLAGS) $<

region_device_migrate.o: region_device_migrate.C region_device_migrate.decl.h rdshim.h
	$(CHARMC) $(GPU_FLAGS) -c $<

# region_quiet: tests/charm++/persistent's program, built with the device
# calls of $(SHIM) (REGION_QUIET_RDSHIM). Its .C includes its .decl.h and
# .def.h from its own directory, so they are made there.
QUIET_DIR = ../../persistent

region_quiet: region_quiet.o $(SHIM)
	$(CHARMC) $(GPU_FLAGS) -language charm++ -o $@ region_quiet.o $(SHIM) -module CommonLBs

$(QUIET_DIR)/region_quiet.decl.h: $(QUIET_DIR)/region_quiet.ci
	cd $(QUIET_DIR) && $(abspath $(CHARM_DIR))/bin/charmc region_quiet.ci

region_quiet.o: $(QUIET_DIR)/region_quiet.C $(QUIET_DIR)/region_quiet.decl.h rdshim.h
	$(CHARMC) $(GPU_FLAGS) -DREGION_QUIET_RDSHIM -I. -c -o $@ $<

rdshim.o: rdshim.cu rdshim.h
	$(HAPICC) $(GPU_FLAGS) -O2 -g -c $(HAPI_ARCH_FLAGS) -o $@ $<

rdshim_mock.o: rdshim_mock.C rdshim.h
	$(CHARMC) -c $<

clean:
	rm -f *.decl.h *.def.h conv-host *.o $(PROGS) charmrun path-*.out abort-*.out migrate-*.out quiet-*.out

STEP = +balancer RotateLB

# region_device between two processes through one path: $(1) a name, $(2)
# the arguments (expect= and the flags that choose the path), $(3)
# reconverse's +region_verbose line for that path. A run that prints
# "region_device: skipped:" passes.
define device_path
	@TESTRUN_PROCS=2 $(call run, ./region_device $(2) +region_verbose ) > path-$(1).out 2>&1; rc=$$?; \
	cat path-$(1).out; \
	if [ $$rc -ne 0 ]; then \
	  echo "region_device $(1): exit $$rc"; exit 1; \
	elif grep "region_device: skipped:" path-$(1).out > /dev/null; then \
	  echo "region_device $(1) skipped"; \
	elif ! grep "region_device .*: PASS" path-$(1).out > /dev/null || ! grep "$(3)" path-$(1).out > /dev/null; then \
	  echo "region_device $(1): not passed through that path"; exit 1; \
	else \
	  echo "region_device $(1) passed"; \
	fi
endef

# region_device_migrate: $(1) a name, $(2) the environment for testrun
# (TESTRUN_PROCS=N or nothing), $(3) the arguments. The run fails on a nonzero
# exit, and also when the sender reports an acknowledgement id it does not
# know: each device transfer's id must come back exactly once. A run that
# prints "region_device_migrate: skipped:" passes.
define migrate_run
	@$(2) $(call run, ./region_device_migrate $(3) ) > migrate-$(1).out 2>&1; rc=$$?; \
	cat migrate-$(1).out; \
	if [ $$rc -ne 0 ]; then \
	  echo "region_device_migrate $(1): exit $$rc"; exit 1; \
	elif grep "ack for unknown id" migrate-$(1).out > /dev/null; then \
	  echo "region_device_migrate $(1): an ack id came back twice or unknown"; exit 1; \
	elif grep "region_device_migrate: skipped:" migrate-$(1).out > /dev/null; then \
	  echo "region_device_migrate $(1) skipped"; \
	else \
	  echo "region_device_migrate $(1) passed"; \
	fi
endef

# $(1) a name, $(2) a run of region_device that must exit nonzero and print
# $(3). A run that prints "region_device: skipped:" passes.
define expect_abort
	@TESTRUN_PROCS=1 $(call run, ./region_device $(2) ) > abort-$(1).out 2>&1; rc=$$?; \
	if grep "region_device: skipped:" abort-$(1).out > /dev/null; then \
	  cat abort-$(1).out; echo "region_device $(1) skipped"; \
	elif [ $$rc -eq 0 ]; then \
	  cat abort-$(1).out; echo "region_device $(1): expected a nonzero exit"; exit 1; \
	elif ! grep "$(3)" abort-$(1).out > /dev/null; then \
	  cat abort-$(1).out; echo "region_device $(1): abort message missing"; exit 1; \
	else \
	  echo "region_device $(1) passed (exit $$rc)"; \
	fi
endef

# region_quiet -device: the halo of device regions across quiet steps, every
# cell migrating at each (RotateLB), in direct mode (+region_messages refuses
# an array element's device region, M94). $(1) a name, $(2) the environment
# for testrun, $(3) the arguments. It must print "region_quiet: PASS"; a run
# that prints "region_quiet: skipped:" passes.
define quiet_run
	@$(2) $(call run, ./region_quiet $(3) ) > quiet-$(1).out 2>&1; rc=$$?; \
	cat quiet-$(1).out; \
	if [ $$rc -ne 0 ]; then \
	  echo "region_quiet $(1): exit $$rc"; exit 1; \
	elif grep "region_quiet: skipped:" quiet-$(1).out > /dev/null; then \
	  echo "region_quiet $(1) skipped"; \
	elif ! grep "region_quiet: PASS" quiet-$(1).out > /dev/null; then \
	  echo "region_quiet $(1): no PASS line"; exit 1; \
	else \
	  echo "region_quiet $(1) passed"; \
	fi
endef

# Options in TESTOPTS that stage every network put: with one of them the
# network path cannot be taken, and net_path skips its case.
STAGING_OPTS = $(filter +lci_no_put_signal +nordma,$(TESTOPTS))
# the staged cases' +nordma, unless TESTOPTS already passes it (a second
# copy would reach region_device as an unknown argument)
NORDMA = $(filter-out $(TESTOPTS),+nordma)
net_path = $(if $(STAGING_OPTS),@echo "region_device $(1) skipped: TESTOPTS has $(STAGING_OPTS)",$(call device_path,$(1),$(2),$(3)))

# P41: region_device's B is a CkRegion::alloc region of device memory
P41_MSG = device memory from CkRegion::alloc under +gpupool.*\[combo P41\]; give the region memory from CkDeviceMalloc

IPC_LINE = copies through a CUDA or HIP IPC mapping
NET_LINE = travels as a put with signal into device memory
STAGED_LINE = is staged through host memory

test: all test-quiet
	TESTRUN_PROCS=1 $(call run, ./region_device +p1 )
	TESTRUN_PROCS=1 $(call run, ./region_device +p2 -twogpus )
	TESTRUN_PROCS=1 $(call run, ./region_device +p2 -twogpus -xdev )
	TESTRUN_PROCS=1 $(call run, ./region_device +p2 -ckmalloc )
	TESTRUN_PROCS=1 $(call run, ./region_device +p2 -ckmalloc +gpupool )
	$(call expect_abort,alloc-pool,+p1 +gpupool,$(P41_MSG))
	$(call device_path,ipc,+p4 procs=2 nodes=1 expect=ipc +ipc,$(IPC_LINE))
	$(call device_path,ipc-pool,+p4 procs=2 nodes=1 expect=ipc -ckmalloc +ipc +gpupool,$(IPC_LINE))
	$(call net_path,network,+p4 procs=2 nodes=1 expect=network +ipc +region_device_ipc off,$(NET_LINE))
	$(call device_path,staged,+p4 procs=2 nodes=1 expect=staged $(NORDMA),$(STAGED_LINE))
	$(call migrate_run,test-p2,TESTRUN_PROCS=1,+p2 $(STEP))
	$(call migrate_run,test-p2-ckmalloc-gpupool,TESTRUN_PROCS=1,+p2 -ckmalloc $(STEP) +gpupool)
	$(call migrate_run,test-p4-procs-2-big-64-ipc,TESTRUN_PROCS=2,+p4 procs=2 -big 64 $(STEP) +ipc)
	$(call migrate_run,test-p2-elems-3,TESTRUN_PROCS=1,+p2 -elems 3 $(STEP))
	$(call migrate_run,test-p3-procs-3-elems-3-big-64-ipc,TESTRUN_PROCS=3,+p3 procs=3 -elems 3 -big 64 $(STEP) +ipc)
	$(call migrate_run,test-p4-procs-2-network,TESTRUN_PROCS=2,+p4 procs=2 $(STEP) +ipc +region_device_ipc off)
	$(call migrate_run,test-p6-procs-3-elems-5-big-64-ipc,TESTRUN_PROCS=3,+p6 procs=3 -elems 5 -big 64 $(STEP) +ipc)

test-2nodes: all
	$(call net_path,2nodes-network,+p2 procs=2 nodes=2 expect=network,$(NET_LINE))
	$(call device_path,2nodes-staged,+p2 procs=2 nodes=2 expect=staged $(NORDMA),$(STAGED_LINE))
	$(call migrate_run,test-2nodes-p2-procs-2-nodes-2-big-64,TESTRUN_PROCS=2,+p2 procs=2 nodes=2 -big 64 $(STEP))
	$(call migrate_run,test-2nodes-p4-procs-2-nodes-2,TESTRUN_PROCS=2,+p4 procs=2 nodes=2 $(STEP))

# GPU=mock: what the mock can carry (no CkDeviceMalloc, no device pool).
test-mock: all test-quiet
	TESTRUN_PROCS=1 $(call run, ./region_device +p1 )
	TESTRUN_PROCS=1 $(call run, ./region_device +p2 -twogpus )
	TESTRUN_PROCS=1 $(call run, ./region_device +p2 -twogpus -xdev )
	$(call device_path,ipc,+p4 procs=2 nodes=1 expect=ipc +ipc,$(IPC_LINE))
	$(call net_path,network,+p4 procs=2 nodes=1 expect=network +ipc +region_device_ipc off,$(NET_LINE))
	$(call device_path,staged,+p4 procs=2 nodes=1 expect=staged $(NORDMA),$(STAGED_LINE))
	$(call migrate_run,test-mock-p2,TESTRUN_PROCS=1,+p2 $(STEP))
	$(call migrate_run,test-mock-p4-procs-2-big-64-ipc,TESTRUN_PROCS=2,+p4 procs=2 -big 64 $(STEP) +ipc)
	$(call migrate_run,test-mock-p2-elems-3,TESTRUN_PROCS=1,+p2 -elems 3 $(STEP))
	$(call migrate_run,test-mock-p3-procs-3-elems-3-big-64-ipc,TESTRUN_PROCS=3,+p3 procs=3 -elems 3 -big 64 $(STEP) +ipc)
	$(call migrate_run,test-mock-p4-procs-2-big-64-network,TESTRUN_PROCS=2,+p4 procs=2 -big 64 $(STEP) +ipc +region_device_ipc off)
	$(call migrate_run,test-mock-p6-procs-3-elems-5-big-64-ipc,TESTRUN_PROCS=3,+p6 procs=3 -elems 5 -big 64 $(STEP) +ipc)

# make test and make test-mock run these first
test-quiet: all
	$(call quiet_run,device-p4,TESTRUN_PROCS=1,+p4 -device $(STEP))
	$(call quiet_run,device-p4-procs-2-group,TESTRUN_PROCS=2,+p4 -device -start group $(STEP))
	$(call quiet_run,device-p4-procs-2-inflight,TESTRUN_PROCS=2,+p4 -device -start inflight -bytes 65536 $(STEP))
