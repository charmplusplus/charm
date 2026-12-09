# Per-object device time

Every GPU build (`CMK_GPU`) can fill `LDObjData::gpuTime`, the device load the
GPU-aware balancers read, by tracing kernels and charging each to the
migratable object whose entry method launched it. HAPI does the tracing with
CUPTI on CUDA (`HAPI_CUPTI_LB`) and with rocprofiler-sdk on HIP
(`HAPI_ROCPROF_LB`), behind one set of functions named `hapiCupti*` for
historical reasons (src/arch/cuda/hybridAPI/hapi.h). A build with neither
library, or a process where `CHARM_LB_GPU_MEASURE=0` is set or rocprofiler-sdk
refused the registration, keeps every undeclared object at 0
(`hapiCuptiAvailable` says why; BaseLB prints it once).

```
entry method on PE p                    tracing library             LB step (last PE of the process)
CkCallstackPush -> push token(obj) ---> kernel record carries   --> hapiCuptiArrive (count PEs)
  launches kernels                      the token (external id)     hapiPrepareCuptiLoads:
CkCallstackPop  -> pop                  buffers -> callback ->        flush, parse (hapiProcessCuptiBuffers),
                                        cupti_buffer_queue_           normalize (hapiNormalizeCuptiLoads)
                                                                    gpuLoadsReady on every PE:
                                                                      SetObjGPULoad (declared loads win)
```

## Tokens and the entry-method hooks

An external correlation id has 64 bits and an LB identity (`LDObjKey`) has
more, so `GpuObjectTokenTable` (src/ck-ldb/lbdb.h) gives each identity a
process-local token, append-only, cached per PE. `CkCallstackPush` and
`CkCallstackPop` (src/ck-core/ck.C) call `hapiCuptiPushObjCorrelation` and
`hapiCuptiPopObjCorrelation` around every entry method; they do nothing unless
tracing is active, push the no-object sentinel for a chare that is not an
array element or for an element that has joined the current step
(`hapiCuptiObjectJoinedStep`, from `CkMigratable::lbSetMeasurementClosed`),
and pop by a per-PE count of pushes so that a switch of tracing between push
and pop leaves the library's stack balanced.

- CUDA: `cuptiActivityPushExternalCorrelationId(KIND_UNKNOWN, token)`. CUPTI
  emits EXTERNAL_CORRELATION records that map its correlation id (of the
  runtime call) to the token, so RUNTIME activity must be on as well, and
  `hapiProcessCuptiBuffers` joins them with the CONCURRENT_KERNEL records,
  in a second pass for kernels whose correlation record came later.
- HIP: `rocprofiler_push_external_correlation_id(context, thread id, token + 1)`
  on the dispatch context, with the PE thread's rocprofiler-sdk thread id.
  The KERNEL_DISPATCH record carries the value in `correlation_id.external`,
  so no join is needed. The value is the token plus one because a kernel
  launched with nothing pushed carries 0, and the sentinel `UINT64_MAX` wraps
  to 0 too; 0 files the kernel as unattributed.

## Turning tracing on and off

`LBDatabase::TurnStatsOn/Off` (src/ck-ldb/LBDatabase.h) call
`hapiCuptiStartTracing/StopTracing` on each PE. Tracing is per process, so it
runs while any PE of the process has instrumentation on
(`cupti_tracing_users_`, under `cupti_tracing_lock_`). The vendor halves are
`hapiTraceOn`, `hapiTraceOff` and `hapiTraceFlush` in hapi_impl.cpp:

- CUDA: the first start registers the buffer callbacks
  (`cuptiActivityRegisterCallbacks`); each start enables CONCURRENT_KERNEL,
  RUNTIME and EXTERNAL_CORRELATION, each stop disables them and flushes.
  CUPTI is never detached (see the comment at `hapiTracePushExternal`).
  Under `+LBAsync` the flush is not forced (`hapiCuptiSetAsyncLB`): see
  [Asynchronous load balancing](async-lb.md).
- HIP: start and stop are `rocprofiler_start_context` and
  `rocprofiler_stop_context` on the dispatch context; the flush is
  `rocprofiler_flush_buffer`.

## rocprofiler-sdk registration and setup (HIP)

rocprofiler-sdk takes its configuration once per process, at the first HIP
or HSA call at the latest; services can be configured only inside the tool's
initialize function. So `hapiCuptiRegister` runs from
`_registerConverseInitHooks` (src/ck-core/init.C), before `ConverseInit` and
so before the network layer or HAPI makes any GPU call, and calls
`rocprofiler_force_configure`. CONFIGURATION_LOCKED means something configured
rocprofiler-sdk first (a HIP or HSA call in a library constructor, or a tool
such as rocprofv3 loaded through `ROCP_TOOL_LIBRARIES`); `hapiInitCsv` prints
a warning in each such process and its objects read 0.

The initialize function (`hapiRocprofToolInit`, hapi_rocprof.cpp):

1. records each GPU agent's handle and PCI domain, bus and device
   (`rocprofiler_query_available_agents`);
2. creates a context with CODE_OBJECT callback tracing for
   KERNEL_SYMBOL_REGISTER and starts it at once, because code objects load at
   the first HIP call, long before the first balancing step; the callback
   keeps each kernel id's architectural plus accumulation VGPR count;
3. creates the dispatch context and a 1 MiB LOSSLESS buffer delivered at 7/8
   full, and configures KERNEL_DISPATCH buffer tracing on it.

The buffer callback runs on rocprofiler-sdk's own thread, or on the thread
that calls `rocprofiler_flush_buffer`. The records are valid only during the
call, so it copies the fields the load build needs (`HapiDispatchRecord`:
start and end, agent, kernel id, external id, workgroup and grid sizes, LDS
bytes) into a malloc'd array and queues it on `cupti_buffer_queue_`, the queue
CUPTI's completed buffers go to. When the tool is finalized at exit,
`rocprof_ready` is cleared and the hooks stop calling into it.

## Building the loads

At a balancing step, `CentralLB::InvokeLB` and `DistBaseLB::barrierDone` let
the last PE of the process through `hapiCuptiArrive`; it calls
`hapiPrepareCuptiLoads` (on the helper thread with
`CHARM_LB_CUPTI_OFFTHREAD`), which flushes, parses the queued buffers into
`LBKernelRecord`s per object (`HapiKernelFiler` resolves each token once per
round), normalizes, and drops the raw records. `MetaBalancer::ContributeStats`
builds once per sample epoch the same way. Every PE then copies the map into
its LB objects (`LBDatabase::SetObjGPULoad`), skipping objects whose
application declared a load this interval (`setObjGPUTime`,
`LBObj::hasGPUDeclared`).

`hapiNormalizeCuptiLoads` sweeps each device's kernel intervals and splits
each interval's device time among the kernels running in it, weighted by the
SMs each occupies (`computeKernelSMs`, an occupancy estimate from the block
count, threads per block, registers per thread and shared memory per block).
Summed over a device, attributed plus unattributed demand equals its busy
time. On HIP the record's grid is in work-items and is converted to
workgroups, an SM is a compute unit, and the estimate is rougher; a kernel
from an agent no `DeviceManager` matches by PCI address is not normalized and
earns nothing. HIP also records the runtime's fill and copy kernels (for
example `hipMemsetAsync`) as kernels of the object that issued them; CUDA's
memsets and copies are not kernel records.

## Limits

- A kernel still running at the flush is read at the next step.
- On HIP the external id comes from the thread that writes the dispatch
  packet. If the HIP runtime dispatches a launch later from its own thread
  (a stream waiting on another stream's event), the record carries that
  thread's value; tests/charm++/cuda/rocprof_probe (`-defer`) checks this.
- Processes sharing a GPU each see only their own kernels.
- The tracing cost, per entry method and per kernel, is what
  `make rate` in tests/charm++/cuda/gpuload measures.

## Where in the source

| file | what |
|---|---|
| src/arch/cuda/hybridAPI/hapi.h | the `hapiCupti*` interface |
| src/arch/cuda/hybridAPI/hapi_impl.cpp | both backends: hooks, buffers, parse, normalize; the CUPTI calls |
| src/arch/cuda/hybridAPI/hapi_rocprof.{h,cpp} | the rocprofiler-sdk calls: registration, tool initialization, buffer callback, contexts; a separate file because rocprofiler-sdk's HIP API argument structs do not compile under hapi_impl.cpp's `HIP_API_PER_THREAD_DEFAULT_STREAM` |
| src/arch/cuda/hybridAPI/gpumanager.h | per-process state (`cupti_*` members) |
| src/ck-ldb/lbdb.h | `GpuObjectTokenTable`, `LBKernelRecord`, `LDObjData::gpuTime` |
| src/ck-core/ck.C, cklocation.C | the entry-method hooks; joined objects |
| src/ck-core/init.C | `hapiCuptiRegister` before `ConverseInit` |
| src/ck-ldb/CentralLB.C, DistBaseLB.C, MetaBalancer.C, LBDatabase.h, LBManager.C | arrival gate, build, copy into the LB objects, tracing switch |
| CMakeLists.txt | finding CUPTI and rocprofiler-sdk |
| tests/charm++/cuda/gpuload | the test: loads > 0, ordered, summing to busy time, declared loads kept |
| tests/charm++/cuda/rocprof_probe | standalone HIP check of registration and external ids |
