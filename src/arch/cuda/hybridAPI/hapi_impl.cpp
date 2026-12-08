#include <stdio.h>
#include <stdlib.h>
#include <cmath>
#include <algorithm>
#include <queue>
#include <deque>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <atomic>
#include <vector>
#include <cstring>
#include <dlfcn.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <sched.h>

/* Make the legacy default stream (stream 0) per-thread in this translation
 * unit, so that a call which does not name a stream does not implicitly
 * serialize against every other blocking stream in the process. The vendor
 * runtime headers read these names verbatim, so they must be spelled the
 * vendor's way and must be defined before those headers are pulled in --
 * which hapi_portable.h does on the very next line.
 *
 * Both spellings are given unconditionally: each runtime looks at only its
 * own, and which of CMK_CUDA / CMK_HIP is set is not known here, because
 * conv-mach-opt.h is not included until hapi_portable.h includes it.
 *
 * This was CUDA_API_PER_THREAD_DEFAULT_STREAM until the rename in #3951
 * (c10ffa01a) turned it into hapi_API_PER_THREAD_DEFAULT_STREAM, a name no
 * runtime header has ever looked at, silently reverting this file to legacy
 * default-stream semantics. */
#define CUDA_API_PER_THREAD_DEFAULT_STREAM
#define HIP_API_PER_THREAD_DEFAULT_STREAM

#include "hapi_portable.h"
#include "converse.h"
#include "conv-mach-opt.h" /* for CMK_CUDA / CMK_HIP */
#include "charm++.h"

#include "hapi.h"
#include "hapi_impl.h"
#include "gpumanager.h"
#ifdef HAPI_NVTX_PROFILE
#include "hapi_nvtx.h"
#endif

#if CMK_GPU && CMK_LBDB_ON
// lbdb.h, not LBManager.h: this file needs the LB *types* (LDObjKey,
// GpuObjectTokenTable, LBKernelRecord), which are header-only, and must not
// acquire a link dependency on ck-ldb globals such as _lb_args. See the note on
// cuptiDebugLevel below.
#include "lbdb.h"
#include "cklocation.h"
#include <algorithm>
#include <climits>

// Defined in ck.C. Forward-declared rather than reached through ck.h, which
// this file does not otherwise need. Gives the entry-method correlation hook
// and the device footprint ledger the running element's full LB identity.
CkLocRec* CkActiveLocRec(void);
#endif

#if CMK_GPU && CMK_LBDB_ON
// Verbosity for the CUPTI accounting below, from the environment rather than
// from _lb_args.debug().
//
// This object is only ever pulled into a link that also has libck -- hapi is
// reached from ck-core/init.C -- but nothing enforces that, and when it is
// violated the failure is a wall of undefined references in unrelated
// pure-Converse programs rather than anything pointing here. Reading a global
// that lives in ck-ldb would add one more way to trip it, for two diagnostic
// printfs. The other diagnostic in this file (CHARM_LB_CUPTI_TIME) is already
// environment-driven, so this matches it.
static int cuptiDebugLevel()
{
  static const int level = []() {
    const char* s = getenv("CHARM_LB_CUPTI_DEBUG");
    return s != nullptr ? atoi(s) : 0;
  }();
  return level;
}

#ifdef HAPI_CUPTI_LB
#include <cupti.h>

#define CUPTI_SAFE_CALL(call)                                              \
  do {                                                                     \
    CUptiResult _status = call;                                            \
    if (_status != CUPTI_SUCCESS) {                                        \
      const char *errstr;                                                  \
      cuptiGetResultString(_status, &errstr);                              \
      CmiPrintf("HAPI CUPTI error: %s at %s:%d\n", errstr, __FILE__, __LINE__); \
    }                                                          \
  } while (0)
#endif

#ifdef HAPI_ROCPROF_LB
#include "hapi_rocprof.h"
#endif

// Per-object device time is measured: a tracing library is in the build.
#if defined(HAPI_CUPTI_LB) || defined(HAPI_ROCPROF_LB)
#define HAPI_DEVICE_TRACING 1
#else
#define HAPI_DEVICE_TRACING 0
#endif

// CHARM_LB_GPU_MEASURE=0 switches the measurement off: tracing never starts,
// and on HIP rocprofiler-sdk is not registered. Every object then reads zero
// GPU load unless the application declares one.
static bool hapiMeasureSwitchedOff()
{
  static const bool off = []() {
    const char* s = getenv("CHARM_LB_GPU_MEASURE");
    return s != nullptr && strcmp(s, "0") == 0;
  }();
  return off;
}
#endif

#define STREAM_BUF_SIZE 1024

#if defined HAPI_TRACE || defined HAPI_INSTRUMENT_WRS
// extern "C" double CmiWallTimer();
#endif

extern int CmiSetCPUAffinityLogical(int core);

static void createPool(int *nbuffers, int n_slots, std::vector<BufferPool> &pools);
static void releasePool(std::vector<BufferPool> &pools);

#ifdef HAPI_CUDA_CALLBACK
struct hapiCallbackMessage {
  char header[CmiMsgHeaderSizeBytes];
  int rank;
  CkCallback cb;
  void* cb_msg;
};
#endif

#ifndef HAPI_CUDA_CALLBACK
typedef struct hapiEvent {
  hapiEvent_t event;   // NULL marks a pinned-flag entry (see flag_seq)
  CkCallback cb;
  void* cb_msg;
  hapiWorkRequest* wr; // if this is not NULL, buffers and request itself are deallocated
  uint32_t flag_seq;   // pinned-flag entries: the value the slot must reach

  hapiEvent(hapiEvent_t event_, const CkCallback& cb_, void* cb_msg_, hapiWorkRequest* wr_ = NULL)
            : event(event_), cb(cb_), cb_msg(cb_msg_), wr(wr_), flag_seq(0) {}
} hapiEvent;

// Pending completions, one FIFO per stream. Work on one stream completes in
// the order it was queued, so a stream's queue is popped from its head and
// left at its first incomplete entry. Streams complete independently of each
// other, and no entry waits behind another stream's: a completion queued
// after a long kernel's on another stream is reported when it happens, not
// when that kernel ends. A stream's queue stays once created; a destroyed and
// re-created handle reuses it.
//
// Both costs follow the work pending, not the number of streams the PE has
// used: a stream's queue is found by hash (index), and the poll walks only the
// queues listed in `active`, which holds every queue with entries (and a
// drained one until the end of the poll that drained it).
//
// `queues` is a deque, walked by index: hapiPollEvents fires callbacks during
// its walk, and a callback that queues the first completion on a new stream
// appends a queue. push_back keeps references to the existing elements valid,
// but not iterators (the deque's node map may be reallocated), so nothing
// holds an iterator into it across a callback.
#define HAPI_DEVICE_UNKNOWN (-2)   // not looked up since the queue was last empty
struct hapiStreamQueue {
  hapiStream_t stream;
  size_t self;     // this queue's index in hapiCompletionQueues::queues
  int device;      // the stream's device, looked up once per busy period (a
                   // destroyed handle may come back on another device)
  bool listed;     // in hapiCompletionQueues::active
  std::queue<hapiEvent> q;
  hapiStreamQueue(hapiStream_t s, size_t i) : stream(s), self(i), device(HAPI_DEVICE_UNKNOWN), listed(false) {}
};
struct hapiCompletionQueues {
  std::deque<hapiStreamQueue> queues;
  std::unordered_map<hapiStream_t, size_t> index;   // stream -> its queue
  std::vector<size_t> active;   // the queues hapiPollEvents walks
  int busy_streams = 0;         // queues with entries
  int poll_depth = 0;           // hapiPollEvents calls running (a callback may run the scheduler)
  // +gpucompletionstats: completions queued each way; polls that found entries
  // and the event queries they made; at each completion queued, the busy
  // streams (its own included) and the completions already pending, summed.
  unsigned long long by_flag = 0, by_event = 0, polls = 0, queries = 0, at_busy = 0, at_pending = 0;
  int max_busy = 0;
  // +gpuflagpolls: polls with entries per completion drained, over the last
  // window of HAPI_POLL_WINDOW completions (none yet: event queries).
  unsigned int window_polls = 0, window_done = 0;
  double polls_per_completion = 1e30;
};
#define HAPI_POLL_WINDOW 64
CpvDeclare(hapiCompletionQueues, hapi_event_queue);
CpvDeclare(std::queue<hapiEvent_t>, hapi_event_pool);
static bool hapi_completion_stats = false;

// Completion by pinned flag. A completion is a stream-ordered write of a
// per-PE sequence number into a slot of a mapped pinned ring, and the poll is
// a plain load: no driver call per poll, where an event query costs one
// driver call per stream with work pending, in every poll, and from several
// PE threads on one context serialises on the driver's lock. The write adds
// 4-6 us to the completion itself (CUDA, copy engine); with many streams per
// PE the queries cost more than that.
//
// Which detection. Flags for every completion are the default on CUDA
// (+gpuflags), event queries on HIP until the flag kernel has run on Frontier
// (+gpueventquery). +gpuflagpolls N chooses per completion: a flag while the
// PE made fewer than N polls per completion over its last HAPI_POLL_WINDOW
// completions, which it does when it has other work while completions are
// pending (each poll's query would delay that work, and the flag's write is
// off the critical path); an event query otherwise (the PE is waiting, its
// queries cost nothing, and the write would be on the path).
//
// The writer. CUDA writes the flag with cuMemsetD32Async, on the copy engine,
// which runs each stream's work independently. HIP, and CUDA with
// +gpuflagkernel, write it with a one-thread kernel that stores it after a
// system-scope fence (hapi_kernels.cu); HIP with +gpuflagmemset, with an
// event record and hipMemsetD32Async. Never with the front end's stream memop
// (cuStreamWriteValue32, +gpustreamwrite, for comparison only): a context
// runs all its memops through one front-end channel, so a flag write queued
// behind a cross-process cudaStreamWaitEvent stops every later flag write in
// the process, and two processes waiting on each other's IPC events deadlock.
//
// What the flag's release of the stream's earlier work rests on. A reader
// told of the completion (another process through IPC, the NIC, a peer
// device) must find that work's writes in device memory. CUDA documents this
// for an event's completion, and for cuStreamWriteValue32 without
// CU_STREAM_WRITE_VALUE_NO_MEMORY_BARRIER, which fences before its write
// (cuda.h, CUstreamWriteValue_flags). For cuMemsetD32Async it documents stream
// order only: the memset starts once the earlier work has completed. So on
// CUDA the memset's release is observed, not documented. The device-channel
// tests' data checks observe it (examples/charm++/cuda/gpudirect/chantest, two
// processes on one host and on two hosts): their puts are read by a peer
// process and by the NIC once the host has seen this flag, and every element
// is checked. Those checks cannot see a lag shorter than the hop from the flag
// to the read. The flag kernel's fence is documented for its own thread's
// writes; the stream orders the earlier work before the kernel.
// hipMemsetD32Async releases only its own write, so a peer reading on the
// flag could see stale data; the event record ahead of it carries the
// release.
//
// A slot is reassigned only once its own entry has drained (hapi_flag_busy):
// entries drain per stream, so a stream whose head is blocked keeps its slots
// while the sequence runs on. A completion takes the next sequence number
// whose slot is free, skipping held ones, within HAPI_FLAG_PROBE slots. A
// completion on a stream of another device, or with no free slot among those,
// is an event as before.
#define HAPI_FLAG_SLOTS 4096   // power of two: flag entries in flight per PE, 256 KB of pinned memory
#define HAPI_FLAG_STRIDE 16    // uint32s per slot: one cache line each
#define HAPI_FLAG_PROBE 64     // slots tried per completion before it falls back to an event
static int hapi_flag_max_polls = 0;        // +gpuflagpolls N: a flag below N polls per completion (0: every one)
static bool hapi_flag_use_memset = true;   // hapi_memset_d32_async (memset or kernel), not the memop
static bool hapi_flag_kernel = false;      // hapi_memset_d32_async writes with the flag kernel
typedef hapiDrvResult (*hapiStreamWriteValue32Fn)(hapiDrvStream, uintptr_t, uint32_t, unsigned int);
typedef hapiDrvResult (*hapiMemsetD32AsyncFn)(uintptr_t, unsigned int, size_t, hapiDrvStream);
static hapiStreamWriteValue32Fn hapi_stream_write_value32 = nullptr;
static hapiMemsetD32AsyncFn hapi_memset_d32_async = nullptr;
CpvDeclare(uint32_t*, hapi_flag_slots);   // pinned host ring
CpvDeclare(void*, hapi_flag_slots_dev);   // its device alias
CpvDeclare(uint32_t, hapi_flag_seq);      // last sequence number issued
CpvDeclare(int, hapi_flag_inflight);      // flag entries not yet drained
CpvDeclare(unsigned char*, hapi_flag_busy);   // per slot: holds an entry not yet drained

#if HAPI_FLAG_KERNEL
extern "C" int hapiFlagKernelImpl(void* p, unsigned int v, void* stream);   // hapi_kernels.cu
#endif
#if CMK_HIP
static hipError_t hapiHipStreamWriteValue32(hipStream_t s, uintptr_t p, uint32_t v, unsigned int flags) {
  return hipStreamWriteValue32(s, (void*)p, v, flags);
}
// The flag kernel, or (+gpuflagmemset) an event record ahead of the memset:
// the record carries the system-scope release the memset lacks. One event
// per device and thread, recorded and never queried.
static hipError_t hapiHipMemsetD32Async(uintptr_t p, unsigned int v, size_t n, hipStream_t s) {
#if HAPI_FLAG_KERNEL
  if (hapi_flag_kernel) return (hipError_t)hapiFlagKernelImpl((void*)p, v, (void*)s);
#endif
  thread_local std::vector<hipEvent_t> fence;
  hipDevice_t dev = 0;
  hipError_t r = hipStreamGetDevice(s, &dev);
  if (r != hipSuccess) return r;
  if ((size_t)dev >= fence.size()) fence.resize(dev + 1, nullptr);
  if (fence[dev] == nullptr) {
    int saved = 0;
    (void)hipGetDevice(&saved);
    (void)hipSetDevice(dev);
    r = hipEventCreateWithFlags(&fence[dev], hipEventDisableTiming);
    (void)hipSetDevice(saved);
    if (r != hipSuccess) { fence[dev] = nullptr; return r; }
  }
  r = hipEventRecord(fence[dev], s);
  if (r != hipSuccess) return r;
  return hipMemsetD32Async((hipDeviceptr_t)p, (int)v, n, s);
}
#elif HAPI_FLAG_KERNEL
// CUDA with +gpuflagkernel: the flag kernel in place of cuMemsetD32Async (its
// cudaError_t, 0 on success like CUDA_SUCCESS).
static hapiDrvResult hapiCudaFlagKernel(uintptr_t p, unsigned int v, size_t, hapiDrvStream s) {
  return (hapiDrvResult)hapiFlagKernelImpl((void*)p, v, (void*)s);
}
#endif

// While flag entries are pending and the scheduler finds nothing to do, give
// the core away for a slice: a PE polling a flag never enters the driver, so
// it would otherwise keep its core from the threads that share it (the
// network's progress thread, CUPTI's worker). It comes straight back when
// nothing else is runnable.
static void hapiIdleYield(void*) {
  if (CpvAccess(hapi_flag_inflight) > 0) sched_yield();
}
#endif // HAPI_CUDA_CALLBACK
CpvDeclare(int, n_hapi_events);

int firstRankForDevice = 0; // First rank for each device, used for mapping

// Managing memory state in server
int hapiAllocId = 0; // Global allocation ID for HAPI

// Used to invoke user's Charm++ callback function
void (*hapiInvokeCallback)(void*, void*) = NULL;

// Functions used to support quiescence detection.
void (*hapiQdCreate)(int) = NULL;
void (*hapiQdProcess)(int) = NULL;

#define MAX_PINNED_REQ 64
#define MAX_DELAYED_FREE_REQS 64

// Declare GPU Manager as a process-shared object.
CsvDeclare(GPUManager, gpu_manager);

CpvDeclare(int, my_device); // GPU device that this thread is mapped to
CpvDeclare(int, my_device_id); // index to the deviceManager that stores info about the device
CpvDeclare(bool, device_rep); // Is this PE a device representative thread? (1 per device)

// See gpumanager.h for what this indexes and why it is cached.
CpvDeclare(int, my_node_rank_local);

void hapiRefreshTopologyCache() {
  CpvAccess(my_node_rank_local) = CmiNodeRankOnPhysicalNode(CmiMyNode());
}

// HAPI internal function declarations
static void hapiInitCsv(char** argv);
static void hapiInitCpv();
static void hapiExitCsv();

static void hapiMapping(char** argv);
static void hapiRegisterCallbacks();

// hapi IPC related functions
static void shmInit();
static void shmSetup();
static void shmCreate();
static void shmOpen();
static void shmMap();
static void shmAbort();
static void shmCleanup();
static void ipcHandleCreate();
static void ipcHandleOpen();
static void ipcReportUnopened();

#if CMK_GPU && CMK_LBDB_ON

// Sentinel external-correlation ID meaning "no owning migratable object".
// Must not collide with a real chare ID -- 0 is a perfectly valid one, which
// is why this is UINT64_MAX rather than the obvious choice.
static constexpr uint64_t HAPI_CUPTI_NO_OBJECT =
    GpuObjectTokenTable::noObjectToken();

#ifdef HAPI_CUPTI_LB

static void CUPTIAPI cuptiBufferRequested(uint8_t **buffer, size_t *size, size_t *maxNumRecords) {
  // CUPTI writes activity records straight into this buffer and has no way to
  // tell us the allocation failed: hand it NULL and it writes through a null
  // pointer, and the NULL comes back through cuptiBufferCompleted to be parsed
  // later, so the fault surfaces inside cuptiActivityGetNextRecord with nothing
  // left to say where it came from. Step down to a smaller buffer before giving
  // up, and if even that fails, say so here.
  static const size_t sizes[] = {5*1024*1024, 1024*1024, 256*1024};
  for (size_t s : sizes) {
    *buffer = (uint8_t *)malloc(s);
    if (*buffer != NULL) {
      *size = s;
      *maxNumRecords = 0;
      return;
    }
  }
  CmiAbort("HAPI: could not allocate a CUPTI activity buffer (tried down to "
           "%zu bytes). GPU load instrumentation cannot continue.", sizes[2]);
}

static void CUPTIAPI cuptiBufferCompleted(CUcontext ctx, uint32_t streamId,
                                          uint8_t *buffer, size_t size, size_t validSize) {
  GPUManager& gm = CsvAccess(gpu_manager);

  std::lock_guard<std::mutex> lk(gm.cupti_queue_lock_);
  gm.cupti_buffer_queue_.push({buffer, validSize});
}

// Kept for callers that want tracing up before the balancer asks for it;
// hapiCuptiStartTracing attaches on its own, so this is not needed at startup.
void hapiCuptiInit() { hapiCuptiStartTracing(); }

// CUPTI attaches when tracing first starts (hapiTraceOn).
void hapiCuptiRegister() {}

// +LBAsync: the flushes below run while other PEs of the process keep
// launching kernels. CUPTI_ACTIVITY_FLAG_FLUSH_FORCED hands back buffers that
// still hold incomplete records, and CUPTI completes such a record later from
// inside whatever CUDA call comes next on any thread -- by writing into a
// buffer hapiProcessCuptiBuffers has already freed. A plain flush returns only
// completed buffers. Its price: the kernels in the buffer still being filled
// are read a round late.
static std::atomic<bool> cupti_async_lb{false};

void hapiCuptiSetAsyncLB(bool on) { cupti_async_lb.store(on, std::memory_order_relaxed); }

static inline uint32_t hapiCuptiFlushFlag() {
  return cupti_async_lb.load(std::memory_order_relaxed) ? 0 /* plain flush */
                                                        : CUPTI_ACTIVITY_FLAG_FLUSH_FORCED;
}

// Attaching CUPTI to the process is NOT free even when no activity kind is
// enabled -- measured at ~1.3 ms per step on a 4-PE run, which is most of the
// cost that remains once tracing itself is windowed. So attach here and stop in
// hapiCuptiStopTracing, rather than staying enabled for the whole run.
// Enabling an activity kind is separately what makes records flow.
static bool hapiTraceOn(GPUManager& gm) {
  if (!gm.cupti_initialized_) {
    hapiDeviceSynchronize();
    CUPTI_SAFE_CALL(
        cuptiActivityRegisterCallbacks(cuptiBufferRequested, cuptiBufferCompleted));
    gm.cupti_initialized_ = true;
  }

  // RUNTIME must stay enabled alongside the kernel records even though nothing
  // consumes its records directly: EXTERNAL_CORRELATION records are only
  // emitted for correlation IDs generated by runtime-API tracking, so without
  // it every kernel arrives unattributed and the balancer sees zero GPU load.
  CUPTI_SAFE_CALL(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
  CUPTI_SAFE_CALL(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_RUNTIME));
  CUPTI_SAFE_CALL(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION));
  return true;
}

static void hapiTraceOff(GPUManager& gm) {
  CUPTI_SAFE_CALL(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
  CUPTI_SAFE_CALL(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_RUNTIME));
  CUPTI_SAFE_CALL(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION));
}

// Hands every buffered record to cuptiBufferCompleted. Not under +LBAsync with
// FLUSH_FORCED (see hapiCuptiFlushFlag).
static void hapiTraceFlush() {
  CUPTI_SAFE_CALL(cuptiActivityFlushAll(hapiCuptiFlushFlag()));
}

// Deliberately no detach with cuptiFinalize() when tracing stops. Staying
// attached costs ~1.3 ms per step even with every kind disabled, and detaching
// measured cheaper (~2.3 ms per window against 1.3 ms per step) -- but it
// cannot be done safely from hapiCuptiStopTracing. The entry-method hooks check
// cupti_tracing_active_ and then call into CUPTI without holding the tracing
// lock, so a thread that has already passed that check can be inside
// cuptiActivityPushExternalCorrelationId while this one finalizes underneath
// it, which corrupts CUPTI's allocator and surfaces later as heap corruption in
// unrelated allocations. Reclaiming that 1.3 ms needs the hooks made safe
// against detach first.

static inline void hapiTracePushExternal(uint64_t object_token) {
  CUPTI_SAFE_CALL(cuptiActivityPushExternalCorrelationId(
      CUPTI_EXTERNAL_CORRELATION_KIND_UNKNOWN, object_token));
}

static inline void hapiTracePopExternal() {
  uint64_t tag;
  CUPTI_SAFE_CALL(cuptiActivityPopExternalCorrelationId(
      CUPTI_EXTERNAL_CORRELATION_KIND_UNKNOWN, &tag));
}

void hapiCuptiFinalize() {
  GPUManager& gm = CsvAccess(gpu_manager);
  if (!gm.cupti_initialized_) return;
  hapiDeviceSynchronize(); // Ensure all activity records are flushed
  gm.cupti_initialized_ = false;
  gm.cupti_tracing_active_.store(false, std::memory_order_relaxed);
  ++gm.cupti_generation_;

  CUPTI_SAFE_CALL(cuptiFinalize());
}

#elif defined(HAPI_ROCPROF_LB)

// rocprofiler-sdk backend: the library calls are in hapi_rocprof.cpp; the
// mechanism is described in doc/internals/gpu-device-time.md.

// Called by rocprofiler-sdk's buffer callback (hapi_rocprof.cpp), on its
// thread or on the thread that flushes: queues the copied records where
// CUPTI's buffers go.
void hapiRocprofDeliver(HapiDispatchRecord* records, size_t n) {
  GPUManager& gm = CsvAccess(gpu_manager);
  std::lock_guard<std::mutex> lk(gm.cupti_queue_lock_);
  gm.cupti_buffer_queue_.push({(uint8_t*)records, n * sizeof(HapiDispatchRecord)});
}

void hapiCuptiRegister() {
  if (hapiMeasureSwitchedOff()) return;
  // Runs before ConverseInit, so nothing is printed here; hapiInitCsv reports a
  // refusal (hapiRocprofReport).
  hapiRocprofRegister();
}

// Once per process, from hapiInitCsv: why this process measures nothing, if it
// does not.
static void hapiRocprofReport() {
  if (hapiMeasureSwitchedOff()) return;
  const char* failure = hapiRocprofFailure();
  if (failure != nullptr)
    CmiPrintf("HAPI> Warning: process %d: %s; per-object GPU time is not measured in "
              "this process.\n", CmiMyNode(), failure);
}

// Tracing cannot be detached, unlike CUPTI's; this exists for the CUDA API.
void hapiCuptiInit() { hapiCuptiStartTracing(); }
void hapiCuptiFinalize() {}

// The +LBAsync flush hazard is CUPTI's own (hapiCuptiFlushFlag): records are
// copied out of rocprofiler-sdk's buffer, which hapi never frees.
void hapiCuptiSetAsyncLB(bool) {}

static bool hapiTraceOn(GPUManager& gm) {
  if (!hapiRocprofReady()) return false;
  gm.cupti_initialized_ = true;
  hapiRocprofStart();
  return true;
}

static void hapiTraceOff(GPUManager&) { hapiRocprofStop(); }

// Delivers what the buffer holds to hapiRocprofDeliver. A kernel still running
// has no record yet; it arrives with a later flush.
static void hapiTraceFlush() { hapiRocprofFlush(); }

// The pushed value is the token plus one, so that 0 -- what a kernel launched
// with nothing pushed carries -- reads as no object; the no-object sentinel
// (UINT64_MAX) wraps to 0 as well.
static inline void hapiTracePushExternal(uint64_t object_token) {
  hapiRocprofPush(object_token + 1);
}

static inline void hapiTracePopExternal() { hapiRocprofPop(); }

#else /* no device tracing in this build */

void hapiCuptiInit() {}
void hapiCuptiFinalize() {}
void hapiCuptiRegister() {}
void hapiCuptiStartTracing() {}
void hapiCuptiStopTracing() {}
bool hapiCuptiTracingActive() { return false; }
void hapiCuptiSetAsyncLB(bool) {}

#endif /* device tracing backends */

bool hapiCuptiAvailable(const char** reason) {
  const char* why = nullptr;
  if (hapiMeasureSwitchedOff()) {
    why = "CHARM_LB_GPU_MEASURE=0";
  } else {
#if defined(HAPI_ROCPROF_LB)
    if (!hapiRocprofTried())
      why = "rocprofiler-sdk not registered";
    else if (!hapiRocprofRegistered())
      why = "rocprofiler-sdk registration refused";
    else if (!hapiRocprofReady())
      why = "rocprofiler-sdk tool initialization failed";
#elif !defined(HAPI_CUPTI_LB)
#if CMK_HIP
    why = "HIP build without rocprofiler-sdk";
#else
    why = "CUDA build without CUPTI";
#endif
#endif
  }
  if (reason != nullptr) *reason = why;
  return why == nullptr;
}

#if HAPI_DEVICE_TRACING

// Populate DeviceManager with the device attributes needed to compute per-kernel
// SM usage from kernel records. Queried once per local device, lazily, because
// device_managers is not populated when the GPUManager is constructed.
static void hapiPopulateDeviceProps(GPUManager& gm) {
  for (DeviceManager& dm : gm.device_managers) {
    if (dm.props_initialized) continue;
    int dev = dm.global_index;
    hapiDeviceProp props;
    hapiCheck(hapiGetDeviceProperties(&props, dev));

    dm.multi_processor_count = props.multiProcessorCount;
    dm.max_threads_per_sm = props.maxThreadsPerMultiProcessor;
#if HAPI_HAS_MAX_BLOCKS_PER_SM
    hapiCheck(hapiDeviceGetAttribute(&dm.max_blocks_per_sm,
                                     hapiDevAttrMaxBlocksPerMultiprocessor, dev));
#else
    dm.max_blocks_per_sm = 0;
#endif
    dm.max_registers_per_sm = props.regsPerMultiprocessor;
    dm.max_shared_mem_per_sm = static_cast<int>(props.sharedMemPerMultiprocessor);
    dm.warp_size = props.warpSize;
    dm.props_initialized = true;
  }
}

// Per-PE view of the tracing switch. LBDatabase::TurnStatsOn/Off is a PE-local
// switch, but device tracing is process-wide: a PE that switched its own
// instrumentation off would otherwise switch tracing off for every PE in the
// process, and whichever PE was still finishing its iteration would lose every
// kernel it launched after that instant -- one whole PE per process reading
// zero GPU load at every step. So the process traces while ANY PE wants
// instrumentation: tracing starts with the first PE to switch on and stops with
// the last to switch off, counted per PE so repeated switches do not skew the
// count.
static thread_local bool cupti_pe_tracing = false;

void hapiCuptiStartTracing() {
  if (hapiMeasureSwitchedOff()) return;
  GPUManager& gm = CsvAccess(gpu_manager);
  // Every PE thread reaches this through its own LBDatabase::TurnStatsOn, so
  // the check and the enable must be one atomic step -- otherwise several
  // threads each enable the same activity kinds.
  std::lock_guard<std::mutex> lk(gm.cupti_tracing_lock_);
  if (!cupti_pe_tracing) {
    cupti_pe_tracing = true;
    gm.cupti_tracing_users_++;
  }
  if (gm.cupti_tracing_active_.load(std::memory_order_relaxed)) return;

  if (!hapiTraceOn(gm)) return;

  gm.cupti_tracing_active_.store(true, std::memory_order_relaxed);
}

void hapiCuptiStopTracing() {
  GPUManager& gm = CsvAccess(gpu_manager);
  std::lock_guard<std::mutex> lk(gm.cupti_tracing_lock_);
  if (cupti_pe_tracing) {
    cupti_pe_tracing = false;
    if (gm.cupti_tracing_users_ > 0) gm.cupti_tracing_users_--;
  }
  // Other PEs of this process still have their instrumentation on: their
  // kernels are still being launched and must keep being recorded.
  if (gm.cupti_tracing_users_ > 0) return;
  if (!gm.cupti_initialized_ ||
      !gm.cupti_tracing_active_.load(std::memory_order_relaxed))
    return;

  hapiTraceOff(gm);

  // Clear the flag before flushing so the buffers handed back by the flush are
  // the last ones, and no further correlation pushes race with them. Flush on
  // the way out so records buffered before the stop are not lost when the
  // application switches instrumentation off around its own AtSync. The flush
  // drives the buffer callback, which takes cupti_queue_lock_ -- a different
  // mutex from the one held here, so this cannot deadlock.
  gm.cupti_tracing_active_.store(false, std::memory_order_relaxed);
  hapiTraceFlush();
}

bool hapiCuptiTracingActive() {
  return CsvAccess(gpu_manager).cupti_tracing_active_.load(
      std::memory_order_relaxed);
}

#endif /* HAPI_DEVICE_TRACING */
#endif /* CMK_GPU && CMK_LBDB_ON */

#ifndef HAPI_CUDA_CALLBACK
#if CSD_NO_SCHEDLOOP
#  error please disable CSD_NO_SCHEDLOOP to use HAPI
#endif

// Pinned-flag completion (see HAPI_FLAG_SLOTS): picks the detection and the
// writer, and maps this PE's ring. Runs on every PE after hapiSetDevice, so
// the ring's pages and their device alias belong to the PE's device. A PE
// whose ring is not set up (hapi_flag_busy NULL) uses events.
// HIP's flag kernel (hapi_kernels.cu) has not run on Frontier from this code:
// event queries are its default until it has.
#if CMK_HIP
static const bool hapi_flags_default = false;
#else
static const bool hapi_flags_default = true;
#endif
static void hapiFlagInit(char** argv) {
  hapi_completion_stats = CmiGetArgFlagDesc(argv, "+gpucompletionstats",
      "print, per PE at exit, how many GPU completions were detected by pinned flag and by event query");
  const bool want_flags = CmiGetArgFlagDesc(argv, "+gpuflags",
      "detect every GPU completion by a pinned-flag write (the default on CUDA)");
  const bool want_event_query = CmiGetArgFlagDesc(argv, "+gpueventquery",
      "detect every GPU completion by an event query (the default on HIP)");
  int max_polls = 0;
  const bool want_polls = CmiGetArgIntDesc(argv, "+gpuflagpolls", &max_polls,
      "choose per GPU completion: a pinned flag while the PE makes fewer than N polls per completion (it has "
      "other work while completions are pending), an event query otherwise");
  const bool want_stream_write = CmiGetArgFlagDesc(argv, "+gpustreamwrite",
      "write completion flags with the front end's stream memop (deadlocks under "
      "cross-process IPC; for comparison only)");
  const bool want_kernel = CmiGetArgFlagDesc(argv, "+gpuflagkernel",
      "write completion flags with a one-thread kernel after a system-scope fence (the default on HIP)");
  const bool want_memset = CmiGetArgFlagDesc(argv, "+gpuflagmemset",
      "write completion flags with a memset (the default on CUDA; on HIP after an event record)");
  if ((int)want_flags + (int)want_event_query + (int)want_polls > 1)
    CmiAbort("HAPI> +gpuflags, +gpueventquery and +gpuflagpolls exclude each other\n");
  if (want_polls && max_polls < 1) CmiAbort("HAPI> +gpuflagpolls needs a count of at least 1\n");
  hapi_flag_max_polls = want_polls ? max_polls : 0;
  if (want_kernel && want_memset) CmiAbort("HAPI> +gpuflagkernel and +gpuflagmemset exclude each other\n");
#if !HAPI_FLAG_KERNEL
  if (want_kernel) CmiAbort("HAPI> +gpuflagkernel: this build has no flag kernel (hapi_kernels.cu)\n");
#endif
#if CMK_HIP && HAPI_FLAG_KERNEL
  hapi_flag_kernel = !want_memset;
#else
  hapi_flag_kernel = want_kernel;
#endif
  const bool use_flags = want_flags || want_polls || (hapi_flags_default && !want_event_query);
  if (!use_flags || !HAPI_HAS_STREAM_GET_DEVICE) {
    if (CmiMyPe() == 0)
      CmiPrintf("HAPI> Completion detection: event queries%s\n",
                want_event_query ? " (+gpueventquery)"
                : !use_flags     ? " (the default here; +gpuflags or +gpuflagpolls for pinned flags)"
                                 : " (this runtime cannot name a stream's device)");
    return;
  }
#if CMK_HIP
  hapi_memset_d32_async = hapiHipMemsetD32Async;
  hapi_stream_write_value32 = hapiHipStreamWriteValue32;
#elif HAPI_HAS_STREAM_GET_DEVICE
  {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult st = cudaDriverEntryPointSymbolNotFound;
    if (cudaGetDriverEntryPointByVersion("cuMemsetD32Async", &fn, 12000, cudaEnableDefault, &st) == cudaSuccess &&
        st == cudaDriverEntryPointSuccess && fn != nullptr)
      hapi_memset_d32_async = (hapiMemsetD32AsyncFn)fn;
    else
      (void)hapiGetLastError();
    fn = nullptr;
    st = cudaDriverEntryPointSymbolNotFound;
    if (cudaGetDriverEntryPointByVersion("cuStreamWriteValue32", &fn, 12000, cudaEnableDefault, &st) == cudaSuccess &&
        st == cudaDriverEntryPointSuccess && fn != nullptr)
      hapi_stream_write_value32 = (hapiStreamWriteValue32Fn)fn;
    else
      (void)hapiGetLastError();
  }
#if HAPI_FLAG_KERNEL
  if (hapi_flag_kernel) hapi_memset_d32_async = hapiCudaFlagKernel;
#endif
#endif
  if (hapi_memset_d32_async == nullptr && hapi_stream_write_value32 == nullptr) {
    if (CmiMyPe() == 0) CmiPrintf("HAPI> Completion detection: event queries (no flag writer in this driver)\n");
    return;
  }

  uint32_t*& slots = CpvAccess(hapi_flag_slots);
  const size_t bytes = (size_t)HAPI_FLAG_SLOTS * HAPI_FLAG_STRIDE * sizeof(uint32_t);
  hapiCheck(hapiHostAlloc((void**)&slots, bytes, hapiHostAllocPortable | hapiHostAllocMapped));
  memset((void*)slots, 0, bytes);
  hapiCheck(hapiHostGetDevicePointer(&CpvAccess(hapi_flag_slots_dev), (void*)slots, 0));

  // One synchronous write through the memset or kernel writer: a driver that
  // will not write mapped host memory this way, or a flag kernel not built for
  // this device, is caught here, not as a silent stall.
  bool memset_ok = false;
  if (hapi_memset_d32_async != nullptr) {
    hapiStream_t ts;
    hapiCheck(hapiStreamCreateWithFlags(&ts, hapiStreamNonBlocking));
    const hapiDrvResult r = hapi_memset_d32_async((uintptr_t)CpvAccess(hapi_flag_slots_dev), 0x5A5A0001u, 1,
                                                  (hapiDrvStream)ts);
    if (r == hapiDrvSuccess && hapiStreamSynchronize(ts) == hapiSuccess &&
        ((volatile uint32_t*)slots)[0] == 0x5A5A0001u)
      memset_ok = true;
    (void)hapiGetLastError();
    ((volatile uint32_t*)slots)[0] = 0;
    (void)hapiStreamDestroy(ts);
  }
  if (want_stream_write && hapi_stream_write_value32 != nullptr) {
    hapi_flag_use_memset = false;
  } else if (memset_ok) {
    hapi_flag_use_memset = true;
  } else if (want_kernel || want_memset) {
    CmiAbort("HAPI> the flag writer named by %s failed its test on PE %d\n",
             want_kernel ? "+gpuflagkernel" : "+gpuflagmemset", CmiMyPe());
  } else {
    // Not the memop in its place (see above): event queries.
    (void)hapiFreeHost((void*)slots);
    slots = NULL;
    CpvAccess(hapi_flag_slots_dev) = NULL;
    if (CmiMyPe() == 0) CmiPrintf("HAPI> Completion detection: event queries (the flag writer failed its test)\n");
    return;
  }
  CpvAccess(hapi_flag_busy) = (unsigned char*)calloc(HAPI_FLAG_SLOTS, 1);
  if (CmiMyPe() == 0) {
#if CMK_HIP
    const char* writer = !hapi_flag_use_memset ? "hipStreamWriteValue32 (front-end memop)"
                         : hapi_flag_kernel    ? "a flag kernel"
                                               : "an event record and hipMemsetD32Async";
#else
    const char* writer = !hapi_flag_use_memset ? "cuStreamWriteValue32 (front-end memop; deadlock-prone under IPC)"
                         : hapi_flag_kernel    ? "a flag kernel (compute engine)"
                                               : "cuMemsetD32Async (copy engine)";
#endif
    if (hapi_flag_max_polls > 0)
      CmiPrintf("HAPI> Completion detection: per completion, a pinned flag while a PE makes fewer than %d polls "
                "per completion, an event query otherwise (%d slots per PE; flags written by %s)\n",
                hapi_flag_max_polls, HAPI_FLAG_SLOTS, writer);
    else
      CmiPrintf("HAPI> Completion detection: pinned flags (%d slots per PE), written by %s\n", HAPI_FLAG_SLOTS,
                writer);
  }
}
#endif

// Called by all PEs in Charm++ layer init
void hapiInit(char** argv) {
  // Before hapiInitCsv: device-manager creation already indexes by it.
  CpvInitialize(int, my_node_rank_local);
  hapiRefreshTopologyCache();
  if (!CmiInCommThread()) {
    if (CmiMyRank() == 0) {
      hapiInitCsv(argv); // Initialize per-process variables (GPUManager)
    }
    hapiInitCpv(); // Initialize per-PE variables

    CmiNodeBarrier(); // Ensure hapiInitCsv is done for all PEs within a logical node

    hapiMapping(argv); // Perform PE-device mapping

  /* GPU checkpoint/restart (memory daemon) path removed here; returns
   * with the shrink/expand series (plan item 10) if not superseded. */
    int& cpv_my_device = CpvAccess(my_device);
    hapiCheck(hapiSetDevice(cpv_my_device));

#ifndef HAPI_CUDA_CALLBACK
    hapiFlagInit(argv);
    // Register polling function to be invoked at every scheduler loop
    CcdCallOnConditionKeep(CcdSCHEDLOOP, (CcdCondFn)hapiPollEvents, NULL);
    if (CpvAccess(hapi_flag_busy) != NULL)
      CcdCallOnConditionKeep(CcdPROCESSOR_STILL_IDLE, (CcdCondFn)hapiIdleYield, NULL);
#endif
  }

  CmiNodeAllBarrier();

  if (CmiInCommThread()) {
    // FIXME: Comm. thread sets its device to be the same as worker thread 0
    hapiSetDevice(CsvAccess(gpu_manager).comm_thread_device);
  }

  shmInit();

  hapiRegisterCallbacks(); // Register callback functions
}


void hapiExit() {
  // Ensure all PEs have finished GPU work
  CmiNodeBarrier();

#ifndef HAPI_CUDA_CALLBACK
  if (!CmiInCommThread() && hapi_completion_stats) {
    const hapiCompletionQueues& cq = CpvAccess(hapi_event_queue);
    const unsigned long long n = cq.by_flag + cq.by_event;
    CmiPrintf("HAPI[pe=%d]> completions: %llu by pinned flag, %llu by event query; %llu polls with entries, "
              "%llu event queries; at each completion queued, %.2f streams busy on average (at most %d) and "
              "%.2f completions pending\n", CmiMyPe(), cq.by_flag, cq.by_event, cq.polls, cq.queries,
              n ? (double)cq.at_busy / n : 0.0, cq.max_busy, n ? (double)cq.at_pending / n : 0.0);
  }
  if (!CmiInCommThread() && CpvAccess(hapi_flag_slots) != NULL) {
    (void)hapiFreeHost((void*)CpvAccess(hapi_flag_slots));
    CpvAccess(hapi_flag_slots) = NULL;
    CpvAccess(hapi_flag_slots_dev) = NULL;
  }
#endif

  /* GPU checkpoint/restart (memory daemon) path removed here; returns
   * with the shrink/expand series (plan item 10) if not superseded. */

  if (CmiMyRank() == 0) {
    shmCleanup();

    hapiExitCsv();
  }
}

// Initialize per-process variables
static void hapiInitCsv(char** argv) {
  // Create and initialize GPU Manager object
  CsvInitialize(GPUManager, gpu_manager);
  CsvAccess(gpu_manager).init();
  // CUPTI is attached lazily by hapiCuptiStartTracing, which the balancer
  // reaches through LBDatabase::TurnStatsOn. Attaching here instead would pay
  // the attach cost for the whole run even when the application only wants
  // instrumentation around its load-balancing steps.
#if CMK_LBDB_ON && defined(HAPI_ROCPROF_LB)
  hapiRocprofReport();
#endif
}


#if CMK_GPU && CMK_LBDB_ON
#if HAPI_DEVICE_TRACING

// Find the DeviceManager that matches this kernel's device id.
static DeviceManager* findDeviceManager(GPUManager& gm, uint32_t device_id) {
  for (DeviceManager& dm : gm.device_managers) {
    if ((uint32_t)dm.global_index == device_id) return &dm;
  }
  return nullptr;
}

// Compute the number of SMs this kernel occupies while running.
// Uses the CUDA occupancy model: theoretical max_active_blocks_per_sm is
// limited by (a) max blocks per SM, (b) warp count, (c) register pressure,
// (d) shared memory. Then:
//   sms_used = min(num_sms, ceil(total_blocks / max_active_blocks_per_sm))
// On HIP an SM is a compute unit, and the same model is a rougher estimate.
static int computeKernelSMs(const DeviceManager& dm, uint64_t threads_per_block,
                            uint64_t total_blocks, uint64_t registers_per_thread,
                            uint64_t smem_per_block) {
  if (!dm.props_initialized || dm.multi_processor_count <= 0) return 1;

  if (threads_per_block == 0 || total_blocks == 0) return 1;

  // Warp-count limit: maxThreadsPerSM / threadsPerBlock (rounded down).
  int limit_warps =
      dm.max_threads_per_sm > 0
          ? (int)(dm.max_threads_per_sm / threads_per_block)
          : INT_MAX;
  if (limit_warps <= 0) limit_warps = 1;

  // Block-count limit (CUDA 11+; 0 means not available -> use a large value).
  int limit_blocks = dm.max_blocks_per_sm > 0 ? dm.max_blocks_per_sm : INT_MAX;

  // Register-pressure limit.
  uint64_t regs_per_block = registers_per_thread * threads_per_block;
  int limit_regs = INT_MAX;
  if (regs_per_block > 0 && dm.max_registers_per_sm > 0) {
    uint64_t r = (uint64_t)dm.max_registers_per_sm / regs_per_block;
    limit_regs = r > INT_MAX ? INT_MAX : (int)r;
    if (limit_regs <= 0) limit_regs = 1;
  }

  // Shared-memory limit.
  int limit_smem = INT_MAX;
  if (smem_per_block > 0 && dm.max_shared_mem_per_sm > 0) {
    uint64_t s = (uint64_t)dm.max_shared_mem_per_sm / smem_per_block;
    limit_smem = s > INT_MAX ? INT_MAX : (int)s;
    if (limit_smem <= 0) limit_smem = 1;
  }

  int max_active_blocks_per_sm =
      std::min(std::min(limit_blocks, limit_warps),
               std::min(limit_regs, limit_smem));
  if (max_active_blocks_per_sm < 1) max_active_blocks_per_sm = 1;

  uint64_t sms_needed =
      (total_blocks + max_active_blocks_per_sm - 1) / max_active_blocks_per_sm;
  int sms_used = (int)std::min<uint64_t>(sms_needed,
                                         (uint64_t)dm.multi_processor_count);
  if (sms_used < 1) sms_used = 1;
  return sms_used;
}

// Files kernel records under the object their token names, for both backends.
//
// Each distinct token is resolved once rather than once per kernel record. A
// round holds far more kernels than objects, and this lock is the same one
// every entry method needs, so taking it per record would both dominate the
// drain and stall PEs that are still running.
struct HapiKernelFiler {
  struct ResolvedToken {
    LDObjKey key{};
    bool valid = false;
  };
  GPUManager& gm;
  std::unordered_map<uint64_t, ResolvedToken> resolved_tokens;
  uint32_t attributed = 0;
  uint32_t unattributed = 0;
  uint32_t unresolved_token = 0;

  explicit HapiKernelFiler(GPUManager& g) : gm(g) {}

  void unattributedKernel(const LBKernelRecord& rec) {
    gm.cupti_unattributed_kernels_.push_back(rec);
    unattributed++;
  }

  void file(const LBKernelRecord& rec, uint64_t object_token) {
    if (object_token == HAPI_CUPTI_NO_OBJECT) {
      unattributedKernel(rec);
      return;
    }
    auto memo = resolved_tokens.find(object_token);
    if (memo == resolved_tokens.end()) {
      ResolvedToken entry;
      {
        std::lock_guard<std::mutex> token_lock(gm.cupti_object_token_lock_);
        entry.valid = gm.cupti_object_tokens_.resolve(object_token, entry.key);
      }
      memo = resolved_tokens.emplace(object_token, entry).first;
    }
    if (!memo->second.valid) {
      unattributedKernel(rec);
      unresolved_token++;
      return;
    }
    gm.cupti_obj_kernel_records_[memo->second.key].push_back(rec);
    attributed++;
  }
};

#ifdef HAPI_CUPTI_LB
void hapiProcessCuptiBuffers() {
  GPUManager& gm = CsvAccess(gpu_manager);
  hapiPopulateDeviceProps(gm);  // lazy: device_managers is ready by now

  // A kernel record can be parsed before the correlation record that names it:
  // correlation and kernel records are queued at different points in the
  // launch's life and land in buffers that complete independently. Only those
  // kernels are parked for a second pass; one whose correlation is already
  // known is filed immediately, so the common case never holds two copies of
  // every record.
  struct PendingKernel {
    uint32_t       correlation_id;
    LBKernelRecord rec;
  };
  std::vector<PendingKernel> pending;
  pending.reserve(gm.cupti_pending_hint_);

  uint32_t kernel_count = 0;
  uint32_t object_corr_count = 0;
  uint32_t invalid_duration_count = 0;
  uint32_t deferred = 0;
  HapiKernelFiler filer(gm);

  while (true) {
    CuptiBufferItem item;

    // Pop one buffer from the queue
    {
      std::lock_guard<std::mutex> lk(gm.cupti_queue_lock_);
      if (gm.cupti_buffer_queue_.empty()) break;
      item = gm.cupti_buffer_queue_.front();
      gm.cupti_buffer_queue_.pop();
    }

    // A buffer CUPTI never wrote to (or one it handed back empty) has nothing
    // to parse, and passing it on would dereference whatever came back.
    if (item.buffer == NULL || item.validSize == 0) {
      free(item.buffer);
      continue;
    }

    // Parse records in this buffer
    CUpti_Activity *record = NULL;
    while (cuptiActivityGetNextRecord(item.buffer, item.validSize, &record) == CUPTI_SUCCESS) {
      if (record->kind == CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION) {
        CUpti_ActivityExternalCorrelation *corr = (CUpti_ActivityExternalCorrelation *)record;
        if (corr->externalKind == CUPTI_EXTERNAL_CORRELATION_KIND_UNKNOWN) {
          object_corr_count++;
          gm.cupti_object_correlation_db_[corr->correlationId] = corr->externalId;
        }
      }
      else if (record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL ||
               record->kind == CUPTI_ACTIVITY_KIND_KERNEL) {
        kernel_count++;
        CUpti_ActivityKernel4 *kernel = (CUpti_ActivityKernel4 *)record;

        DeviceManager* dm = findDeviceManager(gm, kernel->deviceId);

        LBKernelRecord rec{};
        rec.start_ns  = kernel->start;
        rec.end_ns    = kernel->end;
        rec.device_id = kernel->deviceId;
        rec.sms_used  = dm ? computeKernelSMs(
                                 *dm,
                                 (uint64_t)kernel->blockX * (uint64_t)kernel->blockY *
                                     (uint64_t)kernel->blockZ,
                                 (uint64_t)kernel->gridX * (uint64_t)kernel->gridY *
                                     (uint64_t)kernel->gridZ,
                                 kernel->registersPerThread,
                                 (uint64_t)kernel->staticSharedMemory +
                                     (uint64_t)kernel->dynamicSharedMemory)
                           : 1;
        if (rec.end_ns <= rec.start_ns) invalid_duration_count++;

        auto object = gm.cupti_object_correlation_db_.find(kernel->correlationId);
        if (object != gm.cupti_object_correlation_db_.end()) {
          const uint64_t object_token = object->second;
          gm.cupti_object_correlation_db_.erase(object);
          filer.file(rec, object_token);
        } else {
          pending.push_back({kernel->correlationId, rec});
          deferred++;
        }
      }
    }

    free(item.buffer);
  }

  // Second pass: correlations that arrived in a later buffer are now known.
  for (PendingKernel& pending_kernel : pending) {
    auto object =
        gm.cupti_object_correlation_db_.find(pending_kernel.correlation_id);
    if (object == gm.cupti_object_correlation_db_.end()) {
      filer.unattributedKernel(pending_kernel.rec);
      continue;
    }

    const uint64_t object_token = object->second;
    gm.cupti_object_correlation_db_.erase(object);
    filer.file(pending_kernel.rec, object_token);
  }

  // Size next round's parked vector from this one: the straggler count is a
  // property of how CUPTI is batching buffers, which changes slowly.
  gm.cupti_pending_hint_ = deferred;

  // Every entry method pushes a correlation ID, and CUPTI emits a record for
  // each runtime call made under it -- memcpys, syncs and so on, not just
  // kernel launches. Those never match a kernel record. We flush before
  // draining, so any kernel that was going to arrive has arrived; whatever is
  // left over is non-kernel traffic and would otherwise accumulate without
  // bound (entry-method correlation emits on the order of 10^5 records a step).
  size_t object_corr_dropped = gm.cupti_object_correlation_db_.size();
  gm.cupti_object_correlation_db_.clear();

  if (cuptiDebugLevel() > 1) {
    CmiPrintf("HAPI[pe=%d]: hapiProcessCuptiBuffers kernels=%u "
              "object_correlations=%u attributed=%u unattributed=%u "
              "deferred=%u invalid_durations=%u unresolved_tokens=%u "
              "objects=%zu object_corr_dropped=%zu\n",
              CmiMyPe(), kernel_count, object_corr_count, filer.attributed,
              filer.unattributed, deferred, invalid_duration_count, filer.unresolved_token,
              gm.cupti_obj_kernel_records_.size(), object_corr_dropped);
  }
}

#else /* HAPI_ROCPROF_LB */

// rocprofiler-sdk agent handle -> HIP device ordinal (DeviceManager::global_index),
// matched by PCI address; built by the first hapiProcessCuptiBuffers, which
// runs under cupti_prepare_lock_.
static std::unordered_map<uint64_t, uint32_t> rocprof_agent_device;
static bool rocprof_agents_mapped = false;

static void hapiRocprofMapAgents(GPUManager& gm) {
  if (rocprof_agents_mapped) return;
  rocprof_agents_mapped = true;
  for (DeviceManager& dm : gm.device_managers) {
    hapiDeviceProp props;
    hapiCheck(hapiGetDeviceProperties(&props, dm.global_index));
    for (const HapiRocprofAgent& a : hapiRocprofAgents()) {
      if (a.domain == (uint32_t)props.pciDomainID && a.bus == (uint32_t)props.pciBusID &&
          a.device == (uint32_t)props.pciDeviceID)
        rocprof_agent_device[a.handle] = (uint32_t)dm.global_index;
    }
    if (cuptiDebugLevel() > 0 &&
        std::none_of(rocprof_agent_device.begin(), rocprof_agent_device.end(),
                     [&](const std::pair<const uint64_t, uint32_t>& e) {
                       return e.second == (uint32_t)dm.global_index;
                     }))
      CmiPrintf("HAPI[pe=%d]: no rocprofiler-sdk agent at PCI %04x:%02x:%02x for device %d; "
                "its kernels earn no load\n",
                CmiMyPe(), props.pciDomainID, props.pciBusID, props.pciDeviceID,
                dm.global_index);
  }
}

void hapiProcessCuptiBuffers() {
  GPUManager& gm = CsvAccess(gpu_manager);
  hapiPopulateDeviceProps(gm);  // lazy: device_managers is ready by now
  hapiRocprofMapAgents(gm);

  uint32_t kernel_count = 0;
  uint32_t invalid_duration_count = 0;
  uint32_t unknown_agent = 0;
  HapiKernelFiler filer(gm);
  // Register counts by kernel id, so the symbol lock is taken once per kernel
  // rather than once per record.
  std::unordered_map<uint64_t, uint32_t> vgprs;

  while (true) {
    CuptiBufferItem item;
    {
      std::lock_guard<std::mutex> lk(gm.cupti_queue_lock_);
      if (gm.cupti_buffer_queue_.empty()) break;
      item = gm.cupti_buffer_queue_.front();
      gm.cupti_buffer_queue_.pop();
    }

    const HapiDispatchRecord* records = (const HapiDispatchRecord*)item.buffer;
    const size_t n = item.validSize / sizeof(HapiDispatchRecord);
    for (size_t i = 0; i < n; i++) {
      const HapiDispatchRecord& d = records[i];
      kernel_count++;

      LBKernelRecord rec{};
      rec.start_ns = d.start_ns;
      rec.end_ns = d.end_ns;
      auto dev = rocprof_agent_device.find(d.agent);
      if (dev != rocprof_agent_device.end()) {
        rec.device_id = dev->second;
      } else {
        rec.device_id = UINT32_MAX;  // no DeviceManager: not normalized
        unknown_agent++;
      }
      DeviceManager* dm = findDeviceManager(gm, rec.device_id);
      rec.sms_used = 1;
      if (dm != nullptr) {
        uint64_t threads_per_block = 1, blocks = 1;
        for (int k = 0; k < 3; k++) {
          const uint64_t wg = d.workgroup[k] > 0 ? d.workgroup[k] : 1;
          threads_per_block *= wg;
          blocks *= ((uint64_t)d.grid[k] + wg - 1) / wg;  // grid is in work-items
        }
        auto v = vgprs.find(d.kernel_id);
        if (v == vgprs.end())
          v = vgprs.emplace(d.kernel_id, hapiRocprofKernelVgprs(d.kernel_id)).first;
        rec.sms_used = computeKernelSMs(*dm, threads_per_block, blocks, v->second, d.lds_bytes);
      }
      if (rec.end_ns <= rec.start_ns) invalid_duration_count++;

      filer.file(rec, d.external == 0 ? HAPI_CUPTI_NO_OBJECT : d.external - 1);
    }

    free(item.buffer);
  }

  if (cuptiDebugLevel() > 1) {
    CmiPrintf("HAPI[pe=%d]: hapiProcessCuptiBuffers kernels=%u attributed=%u "
              "unattributed=%u invalid_durations=%u unresolved_tokens=%u "
              "unknown_agents=%u dropped=%llu objects=%zu\n",
              CmiMyPe(), kernel_count, filer.attributed, filer.unattributed,
              invalid_duration_count, filer.unresolved_token, unknown_agent,
              (unsigned long long)hapiRocprofDropped(),
              gm.cupti_obj_kernel_records_.size());
  }
}
#endif /* HAPI_CUPTI_LB / HAPI_ROCPROF_LB */

// Convert this process's raw kernel timeline into one SM-utilization-
// normalized load per object, in seconds of whole-device occupancy.
//
// Per-device sweep-line over all kernel intervals. At each event (kernel start
// or end) the interval's device time is split among the kernels then running,
// in proportion to the SMs each occupies.
//
// Because the result is device-seconds of demand rather than elapsed time, it
// is (to first order) invariant to how the objects happen to be placed right
// now, which is what makes it usable as a load estimate for a *different*
// placement.
//
// This runs in the process that produced the records, before the stats leave
// for the central LB: every PE bound to a device is in the same process, so the
// timeline for that device is already complete here. If several processes share
// one GPU, each sees only its own kernels and the contention between processes
// is not modelled.
void hapiNormalizeCuptiLoads() {
  GPUManager& gm = CsvAccess(gpu_manager);
  gm.cupti_obj_norm_load_.clear();

  struct SweepKernel {
    LDObjKey obj_key;
    uint64_t start_ns;
    uint64_t end_ns;
    int      sms_used;
    bool     attributed;   // false => consumes SMs but earns no load
    // Whole-device occupancy this kernel earned, filled in by the sweep.
    double   demand;
  };
  std::unordered_map<uint32_t, std::vector<SweepKernel>> byDevice;
  for (const auto& kv : gm.cupti_obj_kernel_records_) {
    for (const LBKernelRecord& k : kv.second) {
      if (k.end_ns <= k.start_ns) continue;
      byDevice[k.device_id].push_back({kv.first, k.start_ns, k.end_ns,
                                       k.sms_used, true, 0.0});
    }
  }
  for (const LBKernelRecord& k : gm.cupti_unattributed_kernels_) {
    if (k.end_ns <= k.start_ns) continue;
    byDevice[k.device_id].push_back({LDObjKey{}, k.start_ns, k.end_ns,
                                     k.sms_used, false, 0.0});
  }

  size_t total_kernels = 0, devices_normalized = 0;
  for (auto& kv : byDevice) {
    std::vector<SweepKernel>& kernels = kv.second;
    if (kernels.empty()) continue;

    DeviceManager* dm = findDeviceManager(gm, kv.first);
    int total_sms = (dm != nullptr) ? dm->multi_processor_count : 0;
    if (total_sms <= 0) continue;  // unknown device size -- cannot normalize
    total_kernels += kernels.size();
    devices_normalized++;

    // Two events per kernel. END sorts before START on a tie so a kernel
    // ending at instant t does not briefly count alongside one starting at t.
    struct Event { uint64_t time; int kind; int kidx; };  // kind: 0=END, 1=START
    std::vector<Event> events;
    events.reserve(2 * kernels.size());
    for (int ki = 0; ki < (int)kernels.size(); ++ki) {
      events.push_back({kernels[ki].start_ns, 1, ki});
      events.push_back({kernels[ki].end_ns,   0, ki});
    }
    std::sort(events.begin(), events.end(),
              [](const Event& a, const Event& b) {
                if (a.time != b.time) return a.time < b.time;
                return a.kind < b.kind;
              });

    // Kernels holding the device right now. Order is irrelevant: the two loops
    // below sum sms_used and then credit each kernel its own share, and both
    // give the same answer in any order. (An earlier version handed SMs out
    // FIFO by submission, which is what the proportional split above replaced.)
    // A vector with swap-and-pop erase beats a node-based container here --
    // these sets are small, and every event does one insert or one erase.
    std::vector<int> active;
    active.reserve(kernels.size());

    uint64_t t_prev = events.front().time;
    for (const auto& ev : events) {
      if (ev.time > t_prev && !active.empty()) {
        double dt_s = (double)(ev.time - t_prev) / 1.0e9;

        // Split this interval's occupancy in proportion to what each active
        // kernel asked for.
        //
        // Handing SMs out FIFO by submission and stopping at the first kernel
        // that finds the pool empty does not work: every kernel behind that
        // point earns nothing for the interval, so whether an object is
        // credited depends on where its kernels land in the launch order
        // relative to its neighbours' -- which reshuffles whenever placement
        // changes. That makes the metric unstable in the one direction that
        // matters: a device running more objects oversubscribes harder, so more
        // of its kernels fall past the cut-off and its objects measure cheaper
        // than they are, and a balancer reading that sends the busiest node
        // still more work. Proportional sharing is also the better model of the
        // hardware: kernels that oversubscribe an SM pool time-share it rather
        // than running strictly in submission order.
        long want = 0;
        for (int ki : active) {
          if (kernels[ki].sms_used > 0) want += kernels[ki].sms_used;
        }
        if (want > 0) {
          // Split the interval's DEVICE TIME among the kernels holding the
          // device, in proportion to the SMs each asked for. The weights decide
          // how concurrent work is divided; they must not decide how much there
          // is to divide.
          //
          // Charging dt * sms_used/total_sms instead -- SM-occupancy seconds --
          // records a kernel that held the device for an interval at low
          // occupancy as almost no load. That is the right measure of
          // throughput and the wrong one for balancing: an object whose kernels
          // tie up the GPU for 10ms costs its PE 10ms whether they fill 4 SMs
          // or 80. The error is also not uniform, which is what makes it
          // dangerous: an imbalanced distribution gives lightly-loaded objects
          // small grids, so a node holding many of them runs many low-occupancy
          // kernels -- busy the whole interval, yet reporting almost nothing --
          // and the balancer reads it as idle and sends it still more work.
          //
          // Weighting by sms_used keeps a big kernel worth more than a small
          // one running beside it, while the interval total stays dt: summed
          // over a device, attributed demand equals its busy time.
          for (int ki : active) {
            const int used = kernels[ki].sms_used;
            if (used <= 0) continue;
            // Computed for unowned kernels too; they are still not credited to
            // any object below, but leaving their share uncomputed is what
            // makes such a loss invisible to the audit.
            kernels[ki].demand += dt_s * ((double)used / (double)want);
          }
        }
      }
      if (ev.kind == 1) {
        active.push_back(ev.kidx);
      } else {
        // Swap-and-pop: nothing here depends on the order of the remainder.
        auto it = std::find(active.begin(), active.end(), ev.kidx);
        if (it != active.end()) { *it = active.back(); active.pop_back(); }
      }
      t_prev = ev.time;
    }

    for (const SweepKernel& k : kernels) {
      if (k.demand <= 0.0) continue;
      if (!k.attributed) continue;
      gm.cupti_obj_norm_load_[k.obj_key] += k.demand;
    }
  }

  if (cuptiDebugLevel() > 1) {
    CmiPrintf("HAPI[pe=%d]: hapiNormalizeCuptiLoads  %zu kernels across %zu "
              "device(s) -> %zu objects\n",
              CmiMyPe(), total_kernels, devices_normalized,
              gm.cupti_obj_norm_load_.size());
  }

}

void hapiPrepareCuptiLoads(uint64_t epoch) {
  GPUManager& gm = CsvAccess(gpu_manager);
  std::lock_guard<std::mutex> lk(gm.cupti_prepare_lock_);
  // Already built for this epoch or a later one.
  if (gm.cupti_loads_ready_ && epoch <= gm.cupti_loads_epoch_) return;

  const bool timeIt = (getenv("CHARM_LB_CUPTI_TIME") != nullptr);
  const double t0 = timeIt ? CmiWallTimer() : 0.0;
  // Only flush while CUPTI is attached: an application driving its own
  // instrumentation window may already have switched tracing off, and its stop
  // path flushed on the way out, so there is nothing left to pull.
  //
  // On CUDA, FLUSH_FORCED rather than a plain flush: without it CUPTI hands
  // back only the buffers it considers complete, and the kernel records still
  // sitting in a partly-filled buffer are read a round late or not at all. Not
  // under +LBAsync, where it is unsafe (see hapiCuptiFlushFlag).
  if (hapiCuptiTracingActive())
    hapiTraceFlush();
  const double t1 = timeIt ? CmiWallTimer() : 0.0;
  hapiProcessCuptiBuffers();
  const double t2 = timeIt ? CmiWallTimer() : 0.0;
  hapiNormalizeCuptiLoads();
  // Close the measurement window exactly where it was read. These records were
  // just consumed; anything recorded from here on belongs to the next round.
  //
  // Dropping them at MigrationDone instead -- after the strategy has run and
  // the migrations have executed -- means kernels running through all of that
  // are recorded and then discarded, belonging to no round at all, and the
  // amount discarded depends on how long that round's LB step took. That is a
  // feedback loop between migration count and measured load.
  gm.cupti_obj_kernel_records_.clear();
  gm.cupti_unattributed_kernels_.clear();
  if (timeIt) {
    const double t3 = CmiWallTimer();
    CmiPrintf("[LBCUPTI pe=%d] flush=%.3fs process=%.3fs normalize=%.3fs total=%.3fs\n",
              CmiMyPe(), t1 - t0, t2 - t1, t3 - t2, t3 - t0);
    fflush(stdout);
  }

  gm.cupti_loads_ready_ = true;
  gm.cupti_loads_epoch_ = epoch;
}

void hapiCuptiRoundOver() {
  GPUManager& gm = CsvAccess(gpu_manager);
  std::lock_guard<std::mutex> lk(gm.cupti_prepare_lock_);
  // Only the round's own build: the first PE of the process to end the round
  // resets it, and a sampler may have built since, which stays.
  if (gm.cupti_loads_epoch_ != HAPI_CUPTI_EPOCH_LB_ROUND) return;
  gm.cupti_loads_ready_ = false;
  gm.cupti_loads_epoch_ = 0;
}

void hapiClearCuptiData() {
  GPUManager& gm = CsvAccess(gpu_manager);
  // Same lock as hapiPrepareCuptiLoads: this drops the maps that function
  // builds and that every PE reads, so it must not run underneath either.
  std::lock_guard<std::mutex> lk(gm.cupti_prepare_lock_);
  gm.cupti_loads_ready_ = false;
  gm.cupti_loads_epoch_ = 0;

  gm.cupti_obj_kernel_records_.clear();
  gm.cupti_unattributed_kernels_.clear();
  gm.cupti_obj_norm_load_.clear();
  // The correlation map is drained alongside the CUPTI buffers in
  // hapiProcessCuptiBuffers. Do not clear the object-token table: later epochs
  // must reuse the same token for the same full LB identity, and the per-PE
  // caches in front of it have no invalidation protocol.
}

#else /* !HAPI_DEVICE_TRACING */

void hapiProcessCuptiBuffers() {}
void hapiNormalizeCuptiLoads() {}
void hapiPrepareCuptiLoads(uint64_t epoch) {}
void hapiClearCuptiData() {}
void hapiCuptiRoundOver() {}

#endif /* HAPI_DEVICE_TRACING */

// Build this round's per-object GPU loads exactly once per round, however many
// PE threads call in. A load balancer's per-PE barrier fires when THAT PE's
// objects are at AtSync, but the records are shared by the whole process, so
// the drain has to wait for the last PE rather than run on the first.
bool hapiCuptiArrive(uint64_t epoch, int expected) {
#if HAPI_DEVICE_TRACING
  GPUManager& gm = CsvAccess(gpu_manager);
  std::lock_guard<std::mutex> lk(gm.cupti_arrive_lock_);
  // A new round resets the count. Rounds are strictly sequential -- a step
  // completes on a job-wide barrier before the next can start -- so a stale
  // count from a previous epoch can only mean that epoch is over.
  if (gm.cupti_arrive_epoch_ != epoch) {
    gm.cupti_arrive_epoch_ = epoch;
    gm.cupti_arrive_count_ = 0;
  }
  gm.cupti_arrive_count_++;
  if (gm.cupti_arrive_count_ < expected) return false;
  gm.cupti_arrive_count_ = 0;
  return true;
#else
  // Nothing to build, so nothing to wait for: every caller proceeds and reads
  // an empty load map.
  return true;
#endif
}

#endif /* CMK_GPU && CMK_LBDB_ON */


// Initialize per-PE variables
static void hapiInitCpv() {
  // HAPI event-related
#ifndef HAPI_CUDA_CALLBACK
  CpvInitialize(hapiCompletionQueues, hapi_event_queue);
  CpvInitialize(std::queue<hapiEvent_t>, hapi_event_pool);
  CpvInitialize(uint32_t*, hapi_flag_slots);
  CpvInitialize(void*, hapi_flag_slots_dev);
  CpvInitialize(uint32_t, hapi_flag_seq);
  CpvInitialize(int, hapi_flag_inflight);
  CpvInitialize(unsigned char*, hapi_flag_busy);
  CpvAccess(hapi_flag_slots) = NULL;
  CpvAccess(hapi_flag_slots_dev) = NULL;
  CpvAccess(hapi_flag_seq) = 0;
  CpvAccess(hapi_flag_inflight) = 0;
  CpvAccess(hapi_flag_busy) = NULL;
  // for(int i = 0; i < 8; i++) {
  //   hapiEvent_t ev;
  //   hapiEventCreateWithFlags(&ev, hapiEventDisableTiming);
  //   CpvAccess(hapi_event_pool).push(ev);
  // }
#endif
  CpvInitialize(int, n_hapi_events);
  CpvAccess(n_hapi_events) = 0;

  // Device mapping
  CpvInitialize(int, my_device);
  CpvInitialize(int, my_device_id);
  CpvAccess(my_device_id) = 0;
  CpvAccess(my_device) = 0;
  CpvInitialize(bool, device_rep);
  CpvAccess(device_rep) = false;
}

// Clean up per-process data
static void hapiExitCsv() {
  GPUManager& csv_gpu_manager = CsvAccess(gpu_manager);

  // Destroy GPU Manager object
  csv_gpu_manager.destroy();

  // Release memory pool
  if (csv_gpu_manager.mempool_initialized_) {
    releasePool(csv_gpu_manager.mempool_free_bufs_);
  }
#ifndef HAPI_CUDA_CALLBACK
  auto& hapi_event_pool_ = CpvAccess(hapi_event_pool);
  while(!hapi_event_pool_.empty()) {
    hapiEventDestroy(hapi_event_pool_.front());
    hapi_event_pool_.pop();
  }
#endif
}

// Set up PE to GPU mapping, invoked from all PEs
// TODO: Support custom mappings
static void hapiMapping(char** argv) {
  GPUManager& csv_gpu_manager = CsvAccess(gpu_manager);
  Mapping map_type = Mapping::RoundRobin; // Default is round robin
  char* gpumap = NULL;

  // Process +gpumap
  if (CmiGetArgStringDesc(argv, "+gpumap", &gpumap,
        "define pe to gpu device mapping")) {
    if (CmiMyPe() == 0) {
      CmiPrintf("HAPI> PE-GPU mapping: %s\n", gpumap);
    }

    if (strcmp(gpumap, "none") == 0) {
      map_type = Mapping::None;
    } else if (strcmp(gpumap, "block") == 0) {
      map_type = Mapping::Block;
    } else if (strcmp(gpumap, "roundrobin") == 0) {
      map_type = Mapping::RoundRobin;
    } else {
      CmiAbort("Unsupported mapping type: %s, use one of \"none\", \"block\", "
          "\"roundrobin\"", gpumap);
    }
  }

  // The device pool (hapiDevPool*, hapi.h). Parsed on every PE, since parsing
  // removes the flags from argv, and before the return for +gpumap none;
  // written by rank 0 and read after a node barrier (below, or hapiInit's).
  {
    const bool want_pool = CmiGetArgFlagDesc(argv, "+gpupool",
        "device pool as the runtime's allocation policy: hapiMalloc, migration "
        "payloads and receive arenas come from it, and staged migrations are "
        "admitted against it");
    const bool pool_verbose = CmiGetArgFlagDesc(argv, "+gpupoolverbose",
        "print a line for every device pool segment opened, grown or registered");
    int pool_mb = 0;
    const bool have_size = CmiGetArgIntDesc(argv, "+gpupoolsize", &pool_mb,
        "size of each device pool arena in MB, rounded up to a power of two, at "
        "most 1024 (default 256, or CK_GPU_ARENA_MB); under vmm, the startup "
        "mapping unit");
    int pool_arenas = 0;
    const bool have_arenas = CmiGetArgIntDesc(argv, "+gpupoolarenas", &pool_arenas,
        "device pool arenas opened per device at startup under +gpupool (default 1): "
        "the load balancer plans within the memory the pool has");
    char* pool_alloc = nullptr;
    const bool have_alloc = CmiGetArgStringDesc(argv, "+gpupoolalloc", &pool_alloc,
        "device pool backend: 'buddy' (default: power-of-two blocks in arenas of "
        "+gpupoolsize) or 'vmm' (one reserved address range per device, backed in "
        "place by chunks of +gpupoolchunk MB, 256-byte blocks)");
    int pool_chunk_mb = 0;
    const bool have_chunk = CmiGetArgIntDesc(argv, "+gpupoolchunk", &pool_chunk_mb,
        "vmm backend: chunk size in MB (default 256), below 2048: one network "
        "registration per chunk, and no pool block spans two");
    int pool_reserve_mb = 0;
    const bool have_reserve = CmiGetArgIntDesc(argv, "+gpupoolreserve", &pool_reserve_mb,
        "vmm backend: address range reserved per device in MB (default: twice the "
        "device's memory)");
    // The pool opens its startup arenas on each PE's device at the end of the
    // mapping; under +gpumap none the devices are chosen after startup.
    if (want_pool && map_type == Mapping::None)
      CmiAbort("+gpupool needs a PE-to-device mapping (+gpumap block or roundrobin, the "
               "default): the pool opens its startup arenas on each PE's device during "
               "startup, and under +gpumap none the devices are chosen after it");
    if (have_alloc && pool_alloc != nullptr && strcmp(pool_alloc, "vmm") != 0 &&
        strcmp(pool_alloc, "buddy") != 0)
      CmiAbort("+gpupoolalloc: expected 'buddy' or 'vmm', got '%s'", pool_alloc);
    const bool want_vmm = have_alloc && pool_alloc != nullptr && strcmp(pool_alloc, "vmm") == 0;
    // The network registers a pool segment whole, and its registration length
    // is an int (CmiSetRdmaBufferInfo): no segment may reach 2048 MB.
    if (!want_vmm && have_size && pool_mb > 1024)
      CmiAbort("+gpupoolsize %d: a buddy arena is at most 1024 MB, since the network "
               "registers it whole with an int length; open more arenas with "
               "+gpupoolarenas instead", pool_mb);
    if (want_vmm && have_chunk && pool_chunk_mb >= 2048)
      CmiAbort("+gpupoolchunk %d: a vmm chunk must stay below 2048 MB, since the "
               "network registers it whole with an int length", pool_chunk_mb);
    // A vmm block belongs to no CUDA context, and the network layer (LCI) finds
    // the device of a buffer it sends through that context, so a transfer of a
    // pool block between processes fails (cuCtxPushCurrent).
    if (want_vmm && CmiNumNodes() > 1)
      CmiAbort("+gpupoolalloc vmm runs in one process only: this job has %d. The "
               "network layer finds a device buffer's device through its CUDA context, "
               "which memory mapped with cuMemCreate/cuMemMap does not have, so the "
               "first transfer of a pool block between processes fails. Use the buddy "
               "backend (the default).", CmiNumNodes());
    if (CmiMyRank() == 0) {
      csv_gpu_manager.device_pool_on = want_pool;
      csv_gpu_manager.device_pool_verbose = pool_verbose;
      if (have_size && pool_mb > 0)
        csv_gpu_manager.device_pool_arena_bytes = (size_t)pool_mb << 20;
      if (have_arenas && pool_arenas > 0)
        csv_gpu_manager.device_pool_arenas = pool_arenas;
      if (have_alloc && pool_alloc != nullptr)
        csv_gpu_manager.device_pool_backend = (strcmp(pool_alloc, "vmm") == 0) ? 1 : 0;
      if (have_chunk && pool_chunk_mb > 0)
        csv_gpu_manager.device_pool_chunk_bytes = (size_t)pool_chunk_mb << 20;
      if (have_reserve && pool_reserve_mb > 0)
        csv_gpu_manager.device_pool_reserve_bytes = (size_t)pool_reserve_mb << 20;
    }
    if (CmiMyPe() == 0 && want_pool)
      CmiPrintf("HAPI> Device pool on (+gpupool), %s backend: hapiMalloc, migration "
                "payloads and receive arenas from the pool\n",
                (have_alloc && pool_alloc != nullptr && strcmp(pool_alloc, "vmm") == 0)
                    ? "vmm" : "buddy");
  }

  // No mapping specified, user assumes responsibility
  if (map_type == Mapping::None) {
    if (CmiMyPe() == 0) {
      CmiPrintf("HAPI> User should explicitly select devices for PEs/chares\n");
    }
    return;
  }

  CmiAssert(map_type != Mapping::None);

  if (CmiMyRank() == 0) {
    // Count number of GPU devices used by each process
    int visible_device_count;
    hapiCheck(hapiGetDeviceCount(&visible_device_count));
    if (visible_device_count <= 0) {
      CmiAbort("Unable to perform PE-GPU mapping, no GPUs found!");
    }

    int& device_count = csv_gpu_manager.device_count;
    device_count = visible_device_count / (CmiNumNodes() / CmiNumPhysicalNodes());//?????

    // Handle the case where the number of GPUs per process are larger than
    // the number of PEs per process. This is needed because we currently don't
    // support each PE using more than one device.
    if (device_count > CmiNodeSize(CmiMyNode())) {
      if (CmiMyPe() == 0) {
        CmiPrintf("HAPI> Found more GPU devices (%d) than PEs (%d) per process, "
            "limiting to %d device(s) per process\n", device_count,
            CmiNodeSize(CmiMyNode()), CmiNodeSize(CmiMyNode()));
      }
      device_count = CmiNodeSize(CmiMyNode());
    }

    // We also need to handle the case where the number of GPUs are less than the 
    // number of processes launched on a physical node. Thus multiple processes can
    // share a GPU. In this case device_count would be 0, but instead, we will assign
    // at least one gpu to each process
    if(device_count == 0) {
      device_count = 1;
    }
    // Count number of PEs per device
    csv_gpu_manager.pes_per_device = CmiNodeSize(CmiMyNode()) / device_count;

    // Count number of devices on a physical node
    csv_gpu_manager.device_count_on_physical_node = visible_device_count;

    // Create a DeviceManager per GPU device
    std::vector<DeviceManager>& device_managers = csv_gpu_manager.device_managers;
    if(map_type == Mapping::RoundRobin) {
      for (int i = 0; i < device_count; i++) {
        device_managers.emplace_back(i, (device_count * CmiMyNodeRankLocal() + i) % visible_device_count);
      }
    }
    else if(map_type == Mapping::Block)
    {
      for (int i = 0; i < device_count; i++) {
        device_managers.emplace_back(i, (CmiMyNodeRankLocal() * visible_device_count + i)/(CmiNumNodes() / CmiNumPhysicalNodes()));
      }
    }
    else
    {
      CmiAbort("Unsupported mapping type!");
    }
  }

  if (CmiMyPe() == 0) {
    CmiPrintf("HAPI> Config: %d device(s) per process, %d PE(s) per device, %d device(s) per host\n",
        csv_gpu_manager.device_count, csv_gpu_manager.pes_per_device,
        csv_gpu_manager.device_count_on_physical_node);
  }

  CmiNodeBarrier();

  // Perform mapping and set device representative PE
  int my_rank = CmiMyRank();
  int& cpv_my_device = CpvAccess(my_device);
  int& cpv_my_device_id = CpvAccess(my_device_id);
  bool& cpv_device_rep = CpvAccess(device_rep);

  switch (map_type) {
    case Mapping::Block:{
      cpv_my_device_id   = (my_rank*csv_gpu_manager.device_count) / CmiNodeSize(CmiMyNode());
      cpv_my_device      = csv_gpu_manager.device_managers[cpv_my_device_id].global_index;
      if (my_rank < csv_gpu_manager.device_count) cpv_device_rep = true;
      firstRankForDevice = cpv_my_device;
    }
      break;
    case Mapping::RoundRobin: {
      cpv_my_device_id   = my_rank % csv_gpu_manager.device_count;
      cpv_my_device      = csv_gpu_manager.device_managers[cpv_my_device_id].global_index;
      if (my_rank < csv_gpu_manager.device_count) cpv_device_rep = true;
      firstRankForDevice = cpv_my_device;
    }
      break;
    default:  
      CmiAbort("Unsupported mapping type!");
  }
  
  hapiCheck(hapiSetDevice(cpv_my_device));
#if CMK_SMP
  CmiLock(csv_gpu_manager.device_mapping_lock);
#endif
  csv_gpu_manager.device_map.emplace(CmiMyPe(), &(csv_gpu_manager.device_managers[cpv_my_device_id]));
#if CMK_SMP
  CmiUnlock(csv_gpu_manager.device_mapping_lock);
#endif

  // Comm. thread will set its device to the same one as worker thread 0
  if (CmiMyRank() == 0) csv_gpu_manager.comm_thread_device = cpv_my_device;

  // Check if user opted in to POSIX shared memory optimizations for
  // inter-process GPU messaging
  bool use_shm = false;
  if (CmiGetArgFlagDesc(argv, "+gpushm",
        "enable shared memory optimizations for inter-process GPU messaging")) {
    use_shm = true;
    if (CmiMyPe() == 0) {
      CmiPrintf("HAPI> Enabled POSIX shared memory optimizations for inter-process GPU messaging\n");
    }
  }

  if (CmiMyRank() == 0) {
    if (use_shm) {
      csv_gpu_manager.use_shm = true;
    }
    // csv_gpu_manager.test_field = true;
  }

  CmiNodeBarrier();

  /* These three are consumed unconditionally, even though only the
   * shared-memory path acts on them. CmiGetArgIntDesc also *removes* the
   * argument from argv, so leaving the calls inside the use_shm branch meant
   * that passing any of them without +gpushm left a stray '+arg' behind, and
   * the RTS then reported "not parsed by the RTS ... you may need to recompile
   * Charm++ with different options" -- pointing at a build problem that does
   * not exist, for a flag that was simply inapplicable. Parse them always and
   * say plainly when they do not apply. */
  int input_comm_buffer_size = 0;
  const bool given_comm_buffer = CmiGetArgIntDesc(argv, "+gpucommbuffer",
      &input_comm_buffer_size, "GPU communication buffer size (in MB); requires +gpushm");

  int input_lb_buffer_size = 0;
  const bool given_lb_buffer = CmiGetArgIntDesc(argv, "+gpulbbuffer",
      &input_lb_buffer_size, "GPU load balancing buffer size (in MB); requires +gpushm");

  int input_hapi_ipc_event_pool_size = 16;
  const bool given_event_pool = CmiGetArgIntDesc(argv, "+gpuipceventpool",
      &input_hapi_ipc_event_pool_size, "GPU IPC event pool size per PE; requires +gpushm");

  if (!csv_gpu_manager.use_shm && CmiMyPe() == 0 &&
      (given_comm_buffer || given_lb_buffer || given_event_pool)) {
    CmiPrintf("HAPI> Ignoring +gpucommbuffer/+gpulbbuffer/+gpuipceventpool: "
        "these configure the shared-memory inter-process path, which is off "
        "unless +gpushm is also given\n");
  }

  if (csv_gpu_manager.use_shm) {
    if (given_comm_buffer) {
      if (CmiMyRank() == 0) {
        // Round up size to the closest power of 2
        size_t comm_buffer_size = (size_t)input_comm_buffer_size * 1024 * 1024;
        int size_log2 = std::ceil(std::log2((double)comm_buffer_size));
        csv_gpu_manager.comm_buffer_size = (size_t)std::pow(2, size_log2);
      }
    }

    if (given_lb_buffer) {
      if (CmiMyRank() == 0) {
        csv_gpu_manager.lb_buffer_size =  (size_t)input_lb_buffer_size * 1024 * 1024;
      }
    }

    if (CmiMyPe() == 0) {
      CmiPrintf("HAPI> GPU communication buffer size: %zu MB "
          "(rounded up to the nearest power of two)\n",
          csv_gpu_manager.comm_buffer_size / (1024 * 1024));

      CmiPrintf("HAPI> GPU load balancing buffer size: %zu MB "
          "\n",
          csv_gpu_manager.lb_buffer_size / (1024 * 1024));
    }

    CmiNodeBarrier(); // Ensure device communication buffer size is set

    // Create device communication buffers
    // Should only be done by device representative threads
    if (cpv_device_rep) {
      DeviceManager* dm = csv_gpu_manager.device_map[CmiMyPe()];
#if CMK_SMP
      CmiLock(dm->lock);
#endif
      dm->create_comm_buffer(csv_gpu_manager.comm_buffer_size + csv_gpu_manager.lb_buffer_size, csv_gpu_manager.comm_buffer_size);
#if CMK_SMP
      CmiUnlock(dm->lock);
#endif
    }

    if (CmiMyRank() == 0) {
      csv_gpu_manager.hapi_ipc_event_pool_size_pe = input_hapi_ipc_event_pool_size;
      csv_gpu_manager.hapi_ipc_event_pool_size_total = input_hapi_ipc_event_pool_size * csv_gpu_manager.pes_per_device;
    }

    if (CmiMyPe() == 0) {
      CmiPrintf("HAPI> hapi IPC event pool size - %d per PE, %d per device\n",
          csv_gpu_manager.hapi_ipc_event_pool_size_pe, csv_gpu_manager.hapi_ipc_event_pool_size_total);
    }
  }

  // Check if P2P access should be enabled
  bool enable_peer = true; // Enabled by default
  if (CmiGetArgFlagDesc(argv, "+gpunopeer",
        "do not enable P2P access between visible GPU pairs")) {
    enable_peer = false;
  }

  // Enable P2P access to other visible devices
  // (only useful for multiple devices per process)
  // Should only be done by device representative threads
  if (enable_peer) {
    if (CmiMyPe() == 0) {
      CmiPrintf("HAPI> Enabling P2P access between devices\n");
    }
    if (cpv_device_rep) {
      for (int i = 0; i < csv_gpu_manager.device_count; i++) {
        if (i != cpv_my_device) {
          int can_access_peer;

          hapiCheck(hapiDeviceCanAccessPeer(&can_access_peer, cpv_my_device, i));
          if (can_access_peer) {
            hapiDeviceEnablePeerAccess(i, 0);
          }
        }
      }
    }
  } else {
    if (CmiMyPe() == 0) {
      CmiPrintf("HAPI> P2P access between devices not enabled\n");
    }
  }

  // Under +gpupool the startup budget is opened now, on every PE's device (a
  // device already opened by another PE is left as it is), so that the
  // application's first allocations do not each grow the pool. Without
  // +gpupool the pool opens on first use.
  if (csv_gpu_manager.device_pool_on) {
    hapiDevPoolEnsureArena();
  }
}

#ifndef HAPI_CUDA_CALLBACK
// The pending-completion queue for `stream`, created on first use and kept
// (see hapi_event_queue).
static hapiStreamQueue& hapiQueueFor(hapiStream_t stream) {
  hapiCompletionQueues& cq = CpvAccess(hapi_event_queue);
  auto it = cq.index.find(stream);
  if (it != cq.index.end()) return cq.queues[it->second];
  const size_t i = cq.queues.size();
  cq.queues.emplace_back(stream, i);
  cq.index.emplace(stream, i);
  return cq.queues.back();
}

// Queues `hev` on `sq`; a queue that was empty becomes busy and is listed for
// the poll.
static void hapiQueuePush(hapiStreamQueue& sq, const hapiEvent& hev) {
  hapiCompletionQueues& cq = CpvAccess(hapi_event_queue);
  if (sq.q.empty()) {
    cq.busy_streams++;
    if (!sq.listed) {
      sq.listed = true;
      cq.active.push_back(sq.self);
    }
  }
  sq.q.push(hev);
  CpvAccess(n_hapi_events)++;
}

// The device `stream` belongs to (the default streams: the current device),
// or -1 if the runtime cannot say.
static int hapiStreamDevice(hapiStream_t stream) {
#if HAPI_HAS_STREAM_GET_DEVICE
  int dev = -1;
  if (hapiStreamGetDevice(stream, &dev) != hapiSuccess) {
    (void)hapiGetLastError();
    return -1;
  }
  return (int)dev;
#else
  (void)stream;
  return -1;
#endif
}

void recordEvent(hapiStream_t stream, const CkCallback& cb, void* cb_msg, hapiWorkRequest* wr = NULL) {
  hapiCompletionQueues& cq = CpvAccess(hapi_event_queue);
  hapiStreamQueue& sq = hapiQueueFor(stream);
  // A new busy period: the handle may name another stream than in the last one.
  if (sq.q.empty()) sq.device = HAPI_DEVICE_UNKNOWN;
  // Pinned flag: chosen (see hapi_flag_max_polls), a stream of this PE's
  // device (the ring's device alias belongs to it) and a free slot. Sequence
  // number 0 is a slot never written.
  unsigned char* busy = CpvAccess(hapi_flag_busy);
  const int pending_streams = cq.busy_streams + (sq.q.empty() ? 1 : 0);
  cq.at_busy += pending_streams;
  cq.at_pending += CpvAccess(n_hapi_events);
  if (pending_streams > cq.max_busy) cq.max_busy = pending_streams;
  const bool want_flag = hapi_flag_max_polls == 0 || cq.polls_per_completion < hapi_flag_max_polls;
  if (busy != NULL && want_flag) {
    if (sq.device == HAPI_DEVICE_UNKNOWN) sq.device = hapiStreamDevice(stream);
    const int dev = sq.device;
    // The next sequence number whose slot is free. A slot still held by an
    // entry behind a blocked stream head is skipped, so that one such entry
    // does not turn flags off for the PE. The sequence advances past the slots
    // tried even when none is free, so the next completion tries the next ones.
    uint32_t seq = CpvAccess(hapi_flag_seq);
    bool free_slot = false;
    if (dev == CpvAccess(my_device)) {
      for (int k = 0; k < HAPI_FLAG_PROBE && !free_slot; k++) {
        if (++seq == 0) seq = 1;   // 0 is a slot never written
        free_slot = !busy[seq & (HAPI_FLAG_SLOTS - 1)];
      }
      CpvAccess(hapi_flag_seq) = seq;
    }
    const uint32_t idx = seq & (HAPI_FLAG_SLOTS - 1);
    if (free_slot) {
      uint32_t* slot_dev = (uint32_t*)CpvAccess(hapi_flag_slots_dev) + (size_t)idx * HAPI_FLAG_STRIDE;
      // Runs after all the work queued on the stream before it: the slot
      // reaching seq means that work is complete.
      const hapiDrvResult res = hapi_flag_use_memset
          ? hapi_memset_d32_async((uintptr_t)slot_dev, seq, 1, (hapiDrvStream)stream)
          : hapi_stream_write_value32((hapiDrvStream)stream, (uintptr_t)slot_dev, seq,
                                      hapiStreamWriteValueDefault);
      if (res != hapiDrvSuccess)
        CmiAbort("HAPI> the completion flag write failed (%d); +gpueventquery detects completion by events\n",
                 (int)res);
      busy[idx] = 1;
      CpvAccess(hapi_flag_inflight)++;
      hapiEvent hev(NULL, cb, cb_msg, wr);
      hev.flag_seq = seq;
      cq.by_flag++;
      hapiQueuePush(sq, hev);
      return;
    }
    // Said once per PE: such a completion costs an event record and a driver
    // query on every scheduler loop until it completes.
    static thread_local bool warned_ring = false, warned_dev = false;
    if (dev != CpvAccess(my_device)) {
      if (!warned_dev) {
        warned_dev = true;
        CmiPrintf("HAPI[pe=%d]: a callback on a stream of device %d, not this PE's %d: completion by event "
                  "(reported once)\n", CmiMyPe(), dev, CpvAccess(my_device));
      }
    } else if (!warned_ring) {
      warned_ring = true;
      const int inflight = CpvAccess(hapi_flag_inflight);
      if (inflight >= HAPI_FLAG_SLOTS)
        CmiPrintf("HAPI[pe=%d]: the pinned-flag ring is full (%d in flight): completion by event until it "
                  "drains (reported once)\n", CmiMyPe(), inflight);
      else
        CmiPrintf("HAPI[pe=%d]: no free slot among %d of the pinned-flag ring (%d of %d in flight): this "
                  "completion by event (reported once)\n", CmiMyPe(), HAPI_FLAG_PROBE, inflight, HAPI_FLAG_SLOTS);
    }
  }

  // create hapi event / get hapi event from the pool and insert into stream
  hapiEvent_t ev;
  auto& hapi_event_pool_local = CpvAccess(hapi_event_pool);
  if(hapi_event_pool_local.size() == 0) {
    hapiEventCreateWithFlags(&ev, hapiEventDisableTiming);
  } else {
    ev = hapi_event_pool_local.front();
    hapi_event_pool_local.pop();
  }
  hapiEventRecord(ev, stream);

  hapiEvent hev(ev, cb, cb_msg, wr);

  // push event information in this stream's queue; the scheduler polls it
  cq.by_event++;
  hapiQueuePush(sq, hev);
}
#endif

inline static void hapiWorkRequestCleanup(hapiWorkRequest* wr) {
  GPUManager& csv_gpu_manager = CsvAccess(gpu_manager);

#if CMK_SMP
  CmiLock(csv_gpu_manager.progress_lock_);
#endif

  // free device buffers
  csv_gpu_manager.freeBuffers(wr);

#if CMK_SMP
  CmiUnlock(csv_gpu_manager.progress_lock_);
#endif

  // free hapiWorkRequest
  delete wr;
}

#ifdef HAPI_CUDA_CALLBACK
// Invokes user's host-to-device callback.
static void* hostToDeviceCallback(void* arg) {
#ifdef HAPI_NVTX_PROFILE
  NVTXTracer nvtx_range("hostToDeviceCallback", NVTXColor::Asbestos);
#endif
  hapiWorkRequest* wr = *((hapiWorkRequest**)((char*)arg + CmiMsgHeaderSizeBytes + sizeof(int)));
  wr->host_to_device_cb.send();

  // inform QD that the host-to-device transfer is complete
  CmiAssert(hapiQdProcess);
  hapiQdProcess(1);

  return NULL;
}

// Invokes user's kernel execution callback.
static void* kernelCallback(void* arg) {
#ifdef HAPI_NVTX_PROFILE
  NVTXTracer nvtx_range("kernelCallback", NVTXColor::Asbestos);
#endif
  hapiWorkRequest* wr = *((hapiWorkRequest**)((char*)arg + CmiMsgHeaderSizeBytes + sizeof(int)));
  wr->kernel_cb.send();

  // inform QD that the kernel is complete
  CmiAssert(hapiQdProcess);
  hapiQdProcess(1);

  return NULL;
}

// Frees device buffers and invokes user's device-to-host callback.
// Invoked regardless of the availability of the user's callback.
static void* deviceToHostCallback(void* arg) {
#ifdef HAPI_NVTX_PROFILE
  NVTXTracer nvtx_range("deviceToHostCallback", NVTXColor::Asbestos);
#endif
  hapiWorkRequest* wr = *((hapiWorkRequest**)((char*)arg + CmiMsgHeaderSizeBytes + sizeof(int)));
  wr->device_to_host_cb.send();

  hapiWorkRequestCleanup(wr);

  // inform QD that device-to-host transfer is complete
  CmiAssert(hapiQdProcess);
  hapiQdProcess(1);

  return NULL;
}

// Used by lightweight HAPI.
static void* lightCallback(void *arg) {
#ifdef HAPI_NVTX_PROFILE
  NVTXTracer nvtx_range("lightCallback", NVTXColor::Asbestos);
#endif

  hapiCallbackMessage* conv_msg = (hapiCallbackMessage*)arg;

  // invoke user callback
  conv_msg->cb.send(conv_msg->cb_msg);

  // notify process to QD
  CmiAssert(hapiQdProcess);
  hapiQdProcess(1);

  return NULL;
}
#endif // HAPI_CUDA_CALLBACK

// Register callback functions. All PEs need to call this.
static void hapiRegisterCallbacks() {
#ifdef HAPI_CUDA_CALLBACK
  GPUManager& csv_gpu_manager = CsvAccess(gpu_manager);

  // FIXME: Potential race condition on assignments, but CmiAssignOnce
  // causes a hang at startup.
  csv_gpu_manager.host_to_device_cb_idx_
    = CmiRegisterHandler((CmiHandler)hostToDeviceCallback);
  csv_gpu_manager.kernel_cb_idx_
    = CmiRegisterHandler((CmiHandler)kernelCallback);
  csv_gpu_manager.device_to_host_cb_idx_
    = CmiRegisterHandler((CmiHandler)deviceToHostCallback);
  csv_gpu_manager.light_cb_idx_
    = CmiRegisterHandler((CmiHandler)lightCallback);
#endif
}

#ifdef HAPI_CUDA_CALLBACK
// Callback function invoked by the hapi runtime certain parts of GPU work are
// complete. It sends a converse message to the original PE to free the relevant
// device memory and invoke the user's callback. The reason for this method is
// that a thread created by the hapi runtime does not have access to any of the
// CpvDeclare'd variables as it is not one of the threads created by the Charm++
// runtime.
static void hapiCallback(void *data) {
#ifdef HAPI_NVTX_PROFILE
  NVTXTracer nvtx_range("hapiCallback", NVTXColor::Silver);
#endif

  // send message to the original PE
  char *conv_msg = (char*)data;
  int dstRank = *((int *)(conv_msg + CmiMsgHeaderSizeBytes));
  CmiPushPE(dstRank, conv_msg);
}

enum CallbackStage {
  AfterHostToDevice,
  AfterKernel,
  AfterDeviceToHost
};

static void addCallback(hapiWorkRequest *wr, CallbackStage stage) {
  GPUManager& csv_gpu_manager = CsvAccess(gpu_manager);

  // create converse message to be delivered to this PE after hapi callback
  char *conv_msg = (char *)CmiAlloc(CmiMsgHeaderSizeBytes + sizeof(int) +
                                  sizeof(hapiWorkRequest *)); // FIXME memory leak?
  *((int *)(conv_msg + CmiMsgHeaderSizeBytes)) = CmiMyRank();
  *((hapiWorkRequest **)(conv_msg + CmiMsgHeaderSizeBytes + sizeof(int))) = wr;

  int handlerIdx;
  switch (stage) {
    case AfterHostToDevice:
      handlerIdx = csv_gpu_manager.host_to_device_cb_idx_;
      break;
    case AfterKernel:
      handlerIdx = csv_gpu_manager.kernel_cb_idx_;
      break;
    case AfterDeviceToHost:
      handlerIdx = csv_gpu_manager.device_to_host_cb_idx_;
      break;
    default: // wrong type
      CmiFree(conv_msg);
      return;
  }
  CmiSetHandler(conv_msg, handlerIdx);

  // add callback into hapi stream
  hapiCheck(hapiLaunchHostFunc(wr->stream, hapiCallback, (void*)conv_msg));
}
#endif // HAPI_CUDA_CALLBACK

/******************** DEPRECATED ********************/
// User calls this function to offload work to the GPU.
void hapiEnqueue(hapiWorkRequest* wr) {
#ifdef HAPI_NVTX_PROFILE
  NVTXTracer nvtx_range("enqueue", NVTXColor::Pomegranate);
#endif

  GPUManager& csv_gpu_manager = CsvAccess(gpu_manager);

#if CMK_SMP
  CmiLock(csv_gpu_manager.progress_lock_);
#endif

  // allocate device memory
  csv_gpu_manager.allocateBuffers(wr);

  // transfer data to device
  csv_gpu_manager.hostToDeviceTransfer(wr);

  // add host-to-device transfer callback
  if (wr->host_to_device_cb_set) {
    // while there is an ongoing workrequest, quiescence should not be detected
    // even if all PEs seem idle
    CmiAssert(hapiQdCreate);
    hapiQdCreate(1);

#ifdef HAPI_CUDA_CALLBACK
    addCallback(wr, AfterHostToDevice);
#else
    recordEvent(wr->stream, wr->host_to_device_cb, NULL);
#endif
  }

  // run kernel
  csv_gpu_manager.runKernel(wr);

  // add kernel callback
  if (wr->kernel_cb_set) {
    CmiAssert(hapiQdCreate);
    hapiQdCreate(1);

#ifdef HAPI_CUDA_CALLBACK
    addCallback(wr, AfterKernel);
#else
    recordEvent(wr->stream, wr->kernel_cb, NULL);
#endif
  }

  // transfer data to host
  csv_gpu_manager.deviceToHostTransfer(wr);

  // add device-to-host transfer callback
  CmiAssert(hapiQdCreate);
  hapiQdCreate(1);
#ifdef HAPI_CUDA_CALLBACK
  // always invoked to free memory
  addCallback(wr, AfterDeviceToHost);
#else
  if (wr->device_to_host_cb_set) {
    recordEvent(wr->stream, wr->device_to_host_cb, NULL, wr);
  }
  else {
    recordEvent(wr->stream, CkCallback::ignore, NULL, wr);
  }
#endif

#if CMK_SMP
  CmiUnlock(csv_gpu_manager.progress_lock_);
#endif
}

/******************** DEPRECATED ********************/
// Creates a hapiWorkRequest object on the heap and returns it to the user.
hapiWorkRequest* hapiCreateWorkRequest() {
  return (new hapiWorkRequest);
}

hapiWorkRequest::hapiWorkRequest() :
    grid_dim(0), block_dim(0), shared_mem(0), runKernel(NULL), state(0),
    user_data(NULL), free_user_data(false)
{
#ifdef HAPI_TRACE
  trace_name = "";
#endif
#ifdef HAPI_INSTRUMENT_WRS
  chare_index = -1;
#endif

  // Use hapi per-thread default stream
  stream = hapiStreamPerThread;

  // Charm++ callbacks are not set by default
  host_to_device_cb = CkCallback(CkCallback::ignore);
  host_to_device_cb_set = false;
  kernel_cb = CkCallback(CkCallback::ignore);
  kernel_cb_set = false;
  device_to_host_cb = CkCallback(CkCallback::ignore);
  device_to_host_cb_set = false;
}

void hapiWorkRequestSetCallback(hapiWorkRequest* wr, void* cb) {
  wr->setCallback(*(CkCallback*)cb);
}

static void shmInit() {
  if (!CsvAccess(gpu_manager).use_shm) return;

  if (CmiMyRank() == 0) {
    if (!CmiInCommThread()) shmSetup();
    if (CmiMyNodeRankLocal() == 0) {
      if (!CmiInCommThread()) shmCreate(); // Create a per-host shared memory region
      CmiBarrier(); // FIXME: Only needs to be a host-wide barrier
    } else {
      CmiBarrier();
      if (!CmiInCommThread()) shmOpen(); // Open the shared memory region created by local logical node 0
    }
    if (!CmiInCommThread()) shmMap(); // Map the shared memory file into memory
  } else {
    CmiBarrier();
  }

  if (!CmiInCommThread()) CmiNodeBarrier(); // Ensure shared memory has been mapped into the logical node

  if (!CmiInCommThread()) ipcHandleCreate(); // Create hapi IPC handles

  // Ensure hapi IPC handles are available for all processes
  // Note: Causes a hang when this barrier is placed after CPU topology initialization
  // FIXME: This only needs to be a host-wide synchronization
  CmiBarrier();

  if (CmiMyRank() == 0) {
    if (!CmiInCommThread()) ipcHandleOpen(); // Open hapi IPC handles for accessing other processes' device memory
  }

  // Ensure every process has recorded which handles it opened before any
  // transfer reads the table (GPUManager::ipcPath)
  CmiBarrier();

  if (CmiMyPe() == 0 && !CmiInCommThread()) ipcReportUnopened();
}

static void shmSetup() {
  GPUManager& csv_gpu_manager = CsvAccess(gpu_manager);

  // Set up shared memory file name
  csv_gpu_manager.shm_name.assign("charm-hapi-host");
  int host_id = CmiPhysicalNodeID(CmiMyPe());
  csv_gpu_manager.shm_name.append(std::to_string(host_id));
  const char* shm_name = csv_gpu_manager.shm_name.c_str();

  // The processes on this host, in node order
  csv_gpu_manager.shm_host_nodes.clear();
  for (int n = 0; n < CmiNumNodes(); n++) {
    if (CmiPhysicalNodeID(CmiNodeFirst(n)) == host_id) {
      csv_gpu_manager.shm_host_nodes.push_back(n);
    }
  }
  const size_t host_procs = csv_gpu_manager.shm_host_nodes.size();

  // Calculate shared memory region size: a chunk per device of each process
  // (memory handle, event handles, the device's bus id), then the table of
  // the handles each process opened
  csv_gpu_manager.shm_chunk_size = sizeof(hapiIpcMemHandle_t) +
      sizeof(hapi_ipc_event_shared) * csv_gpu_manager.hapi_ipc_event_pool_size_total +
      sizeof(hapi_ipc_chunk_device);
  csv_gpu_manager.shm_ipc_open_offset = csv_gpu_manager.shm_chunk_size *
    csv_gpu_manager.device_count * ((CmiNumNodes() / CmiNumPhysicalNodes()));
  csv_gpu_manager.shm_size = csv_gpu_manager.shm_ipc_open_offset + host_procs * host_procs;
}

// The bus id record at the end of chunk (process rank on the host, device)
static hapi_ipc_chunk_device* ipcChunkDevice(int proc, int device) {
  GPUManager& csv_gpu_manager = CsvAccess(gpu_manager);
  return (hapi_ipc_chunk_device*)((char*)csv_gpu_manager.shm_ptr +
      csv_gpu_manager.shm_chunk_size * (csv_gpu_manager.device_count * proc + device + 1) -
      sizeof(hapi_ipc_chunk_device));
}

// Create POSIX shared memory region accessible to all processes on the same host
// Invoked by PE rank 0 of local logical node 0 (1 PE per host)
static void shmCreate() {
  GPUManager& csv_gpu_manager = CsvAccess(gpu_manager);

  // Remove the shared memory file if it exists (could be left over from a
  // previous run that exited abnormally)
  struct stat stat_result;
  std::string stat_path("/dev/shm/");
  stat_path.append(csv_gpu_manager.shm_name);
  if (stat(stat_path.c_str(), &stat_result) == 0) {
    if (remove(stat_path.c_str())) {
      CmiAbort("Failure during shared memory file removal");
    }
  }

  // Create the shared memory file
  csv_gpu_manager.shm_file = shm_open(csv_gpu_manager.shm_name.c_str(),
      O_CREAT | O_RDWR, S_IRUSR | S_IWUSR);
  if (csv_gpu_manager.shm_file < 0) {
    CmiError("Failure at shm_open");
    shmAbort();
  }

  // Set it to the appropriate size
  if (ftruncate(csv_gpu_manager.shm_file, 0) != 0) {
    CmiError("Failure at ftruncate");
    shmAbort();
  }
  if (ftruncate(csv_gpu_manager.shm_file, csv_gpu_manager.shm_size) != 0) {
    CmiError("Failure at ftruncate");
    shmAbort();
  }

  // Busywait until file is properly sized
  struct stat shm_file_stat;
  do {
    if (fstat(csv_gpu_manager.shm_file, &shm_file_stat) != 0) {
      CmiError("Failure at fstat");
      shmAbort();
    }
  } while (shm_file_stat.st_size != csv_gpu_manager.shm_size);
}

// Open POSIX shared memory region
// Invoked by logical nodes other than local rank 0
static void shmOpen() {
  GPUManager& csv_gpu_manager = CsvAccess(gpu_manager);

  // Open the shared memory file
  csv_gpu_manager.shm_file = shm_open(csv_gpu_manager.shm_name.c_str(),
      O_CREAT | O_RDWR, S_IRUSR | S_IWUSR);
  if (csv_gpu_manager.shm_file < 0) {
    CmiError("Failure at shm_open");
    shmAbort();
  }

  // Busywait until file is properly sized
  struct stat shm_file_stat;
  do {
    if (fstat(csv_gpu_manager.shm_file, &shm_file_stat) != 0) {
      CmiError("Failure at fstat");
      shmAbort();
    }
  } while (shm_file_stat.st_size != csv_gpu_manager.shm_size);
}

static void shmMap() {
  GPUManager& csv_gpu_manager = CsvAccess(gpu_manager);

  // Map shared memory file into memory
  csv_gpu_manager.shm_ptr = mmap(NULL, csv_gpu_manager.shm_size,
      PROT_READ | PROT_WRITE, MAP_SHARED, csv_gpu_manager.shm_file, 0);
  if (csv_gpu_manager.shm_ptr == (void*)-1) {
    CmiError("Failure at mmap");
    shmAbort();
  }

  // Store pointer to my process' portion of the shared memory region
  csv_gpu_manager.shm_my_ptr = (void*)((char*)csv_gpu_manager.shm_ptr +
      csv_gpu_manager.shm_chunk_size * (csv_gpu_manager.device_count *
      CmiMyNodeRankLocal()));

  // Allocate memory for local storage
  for (int i = 0; i < csv_gpu_manager.device_count * ((CmiNumNodes() / CmiNumPhysicalNodes())); i++) {
    csv_gpu_manager.hapi_ipc_device_infos.emplace_back();
  }

  // Name this process's devices for the processes that open its chunks
  for (int j = 0; j < csv_gpu_manager.device_count; j++) {
    hapiCheck(hapiDeviceGetPCIBusId(ipcChunkDevice(CmiMyNodeRankLocal(), j)->pci_bus_id,
          HAPI_IPC_BUS_ID_LEN, csv_gpu_manager.device_managers[j].global_index));
  }
}

static void shmAbort() {
  shmCleanup();
  CmiAbort("Failure in shared memory initialization");
}

// Clean up shared memory region
// Invoked by PE rank 0 of each process
static void shmCleanup() {
  GPUManager& csv_gpu_manager = CsvAccess(gpu_manager);
  if (!csv_gpu_manager.use_shm) return;

  if (csv_gpu_manager.shm_ptr != NULL) {
    munmap(csv_gpu_manager.shm_ptr, csv_gpu_manager.shm_size);
  }

  if (csv_gpu_manager.shm_file != -1) {
    close(csv_gpu_manager.shm_file);
  }

  if (!csv_gpu_manager.shm_name.empty()) {
    shm_unlink(csv_gpu_manager.shm_name.c_str());
    csv_gpu_manager.shm_name.clear();
  }
}

// Create hapi IPC handles and populate shared memory region
// Invoked by all PEs
static void ipcHandleCreate() {
  // Only device reps should continue to perform the following operations
  // so that they are done only once per device
  if (!CpvAccess(device_rep)) return;

  GPUManager& csv_gpu_manager = CsvAccess(gpu_manager);
  int& cpv_my_device_id = CpvAccess(my_device_id);

  // Create hapi IPC memory handle in shared memory
  auto it = csv_gpu_manager.device_map.find(CmiMyPe());
  if (it == csv_gpu_manager.device_map.end()) {
    CmiAbort("PE not found in device_map during ipcHandleCreate");
  }
  DeviceManager& my_dm = *(it->second);
  auto comm_buffer = my_dm.get_comm_buffer();
  CmiAssert(comm_buffer);

  // Use local device index (0 to device_count-1) for shm_mem_handle offset
  // int local_device_idx = my_dm.local_index;
  hapiIpcMemHandle_t* shm_mem_handle = (hapiIpcMemHandle_t*)((char*)csv_gpu_manager.shm_my_ptr +
      csv_gpu_manager.shm_chunk_size * cpv_my_device_id);

  void* device_ptr = comm_buffer->base_ptr;
  hapiCheck(hapiIpcGetMemHandle(shm_mem_handle, device_ptr));

  // Create hapi IPC events and store them locally (in hapi_ipc_device_info),
  // and create corresponding IPC handles in shared memory
  hapi_ipc_device_info& my_device_info = csv_gpu_manager.hapi_ipc_device_infos[csv_gpu_manager.device_count * CmiMyNodeRankLocal() + cpv_my_device_id];
  hapi_ipc_event_shared* shm_event_shared = (hapi_ipc_event_shared*)((char*)shm_mem_handle + sizeof(hapiIpcMemHandle_t));

  for (int i = 0; i < csv_gpu_manager.hapi_ipc_event_pool_size_total; i++) {
    hapi_ipc_event_shared* cur_shm_event_shared = shm_event_shared + i;

    my_device_info.event_pool_flags.push_back(0);
    my_device_info.event_pool_buff_offsets.push_back(0);
    my_device_info.src_event_pool.emplace_back();
    my_device_info.dst_event_pool.emplace_back();
    hapiCheck(hapiEventCreateWithFlags(&my_device_info.src_event_pool[i],
          hapiEventDisableTiming | hapiEventInterprocess));
    hapiCheck(hapiEventCreateWithFlags(&my_device_info.dst_event_pool[i],
          hapiEventDisableTiming | hapiEventInterprocess));
    hapiCheck(hapiIpcGetEventHandle(&cur_shm_event_shared->src_event_handle,
          my_device_info.src_event_pool[i]));
    hapiCheck(hapiIpcGetEventHandle(&cur_shm_event_shared->dst_event_handle,
          my_device_info.dst_event_pool[i]));
  }

  // Store device comm buffer ptr in local info (just in case)
  my_device_info.buffer = device_ptr;
}

// Close what ipcHandleOpen opened of process i's handles, best effort
static void ipcCloseProcess(int i) {
  GPUManager& csv_gpu_manager = CsvAccess(gpu_manager);
  for (int j = 0; j < csv_gpu_manager.device_count; j++) {
    hapi_ipc_device_info& info =
      csv_gpu_manager.hapi_ipc_device_infos[csv_gpu_manager.device_count * i + j];
    if (info.buffer != nullptr) (void)hapiIpcCloseMemHandle(info.buffer);
    info.buffer = nullptr;
    for (hapiEvent_t e : info.src_event_pool) (void)hapiEventDestroy(e);
    for (hapiEvent_t e : info.dst_event_pool) (void)hapiEventDestroy(e);
    info.src_event_pool.clear();
    info.dst_event_pool.clear();
  }
}

// Open hapi IPC handles created by other processes
// Invoked by PE rank 0 of each process
static void ipcHandleOpen() {
  GPUManager& csv_gpu_manager = CsvAccess(gpu_manager);
  const int host_procs = (int)csv_gpu_manager.shm_host_nodes.size();
  const int me = CmiMyNodeRankLocal();
  char* opened = (char*)csv_gpu_manager.shm_ptr + csv_gpu_manager.shm_ipc_open_offset;

  // Loop through all processes on this host
  for (int i = 0; i < CmiNumNodes() / CmiNumPhysicalNodes(); i++) {
    if (i == me) continue;

    // Open a process's handles only if this process sees each of its devices.
    // Under per-task GPU binding (each process sees only its own GPU) it sees
    // none of them, and the process's buffers come here by RDMA.
    bool visible = true;
    for (int j = 0; j < csv_gpu_manager.device_count && visible; j++) {
      const hapi_ipc_chunk_device* chunk_device = ipcChunkDevice(i, j);
      int device;
      if (chunk_device->pci_bus_id[0] == '\0' ||
          hapiDeviceGetByPCIBusId(&device, chunk_device->pci_bus_id) != hapiSuccess) {
        (void)hapiGetLastError(); // Clear the lookup's error
        visible = false;
      }
    }
    if (!visible) continue;

    // Loop through GPU devices per process
    bool ok = true;
    for (int j = 0; j < csv_gpu_manager.device_count && ok; j++) {
      int device_index = csv_gpu_manager.device_count * i + j;
      hapi_ipc_device_info& cur_device_info = csv_gpu_manager.hapi_ipc_device_infos[device_index];

      // Open memory handle
      hapiIpcMemHandle_t* shm_mem_handle =
        (hapiIpcMemHandle_t*)((char*)csv_gpu_manager.shm_ptr
            + csv_gpu_manager.shm_chunk_size * device_index);
      if (hapiIpcOpenMemHandle(&cur_device_info.buffer, *shm_mem_handle,
            hapiIpcMemLazyEnablePeerAccess) != hapiSuccess) {
        cur_device_info.buffer = nullptr;
        ok = false;
        break;
      }

      // Open event handles
      hapi_ipc_event_shared* shm_event_shared =
        (hapi_ipc_event_shared*)((char*)shm_mem_handle + sizeof(hapiIpcMemHandle_t));

      cur_device_info.event_pool_flags.clear();
      cur_device_info.event_pool_buff_offsets.clear();

      for (int k = 0; k < csv_gpu_manager.hapi_ipc_event_pool_size_total; k++) {
        hapi_ipc_event_shared* cur_shm_event_shared = shm_event_shared + k;
        hapiEvent_t e;
        if (hapiIpcOpenEventHandle(&e, cur_shm_event_shared->src_event_handle) != hapiSuccess) {
          ok = false;
          break;
        }
        cur_device_info.src_event_pool.push_back(e);
        if (hapiIpcOpenEventHandle(&e, cur_shm_event_shared->dst_event_handle) != hapiSuccess) {
          ok = false;
          break;
        }
        cur_device_info.dst_event_pool.push_back(e);
      }
    }

    // Process i's handles did not open here: its buffers come by RDMA, as
    // when its GPU is not seen
    if (!ok) {
      ipcCloseProcess(i);
      (void)hapiGetLastError();
      continue;
    }

    if (i < host_procs && me < host_procs) opened[i * host_procs + me] = 1;
  }
}

// On PE 0: say how many pairs of processes on its host do not use the IPC
// path because the destination could not open the source's handles
static void ipcReportUnopened() {
  GPUManager& csv_gpu_manager = CsvAccess(gpu_manager);
  const int host_procs = (int)csv_gpu_manager.shm_host_nodes.size();
  int unopened = 0;
  for (int s = 0; s < host_procs; s++) {
    for (int d = 0; d < host_procs; d++) {
      if (s != d && !csv_gpu_manager.ipcPath(csv_gpu_manager.shm_host_nodes[s],
                                             csv_gpu_manager.shm_host_nodes[d])) {
        unopened++;
      }
    }
  }
  if (unopened > 0) {
    CmiPrintf("HAPI> +gpushm: in %d of %d ordered pair(s) of processes on host %d, the "
        "destination does not see the source's GPU (per-task GPU binding?) or could "
        "not open its IPC handles; device buffers between them go by RDMA\n",
        unopened, host_procs * (host_procs - 1),
        CmiPhysicalNodeID(CmiMyPe()));
  }
}

/******************** DEPRECATED ********************/
// Need to be updated with the Tracing API.
static inline void gpuEventStart(hapiWorkRequest* wr, int* index,
                                 WorkRequestStage event, ProfilingStage stage) {
#ifdef HAPI_TRACE
  GPUManager& csv_gpu_manager = CsvAccess(gpu_manager);
  gpuEventTimer* shared_gpu_events_ = csv_gpu_manager.gpu_events_;
  int shared_time_idx_ = csv_gpu_manager.time_idx_++;
  // shared_gpu_events_[shared_time_idx_].cmi_start_time = CmiWallTimer();
  shared_gpu_events_[shared_time_idx_].event_type = event;
  shared_gpu_events_[shared_time_idx_].trace_name = wr->trace_name;
  *index = shared_time_idx_;
  shared_gpu_events_[shared_time_idx_].stage = stage;
#ifdef HAPI_DEBUG
  CmiPrintf("[HAPI] start event %d of WR %s, profiling stage %d\n",
         event, wr->trace_name, stage);
#endif
#endif // HAPI_TRACE
}

/******************** DEPRECATED ********************/
// Need to be updated with the Tracing API.
static inline void gpuEventEnd(int index) {
#ifdef HAPI_TRACE
  GPUManager& csv_gpu_manager = CsvAccess(gpu_manager);
  // csv_gpu_manager.gpu_events_[index].cmi_end_time = CmiWallTimer();
  traceUserBracketEvent(csv_gpu_manager.gpu_events_[index].stage,
                        csv_gpu_manager.gpu_events_[index].cmi_start_time,
                        csv_gpu_manager.gpu_events_[index].cmi_end_time);
#ifdef HAPI_DEBUG
  Cmiprintf("[HAPI] end event %d of WR %s, profiling stage %d\n",
          csv_gpu_manager.gpu_events_[index].event_type,
          csv_gpu_manager.gpu_events_[index].trace_name,
          csv_gpu_manager.gpu_events_[index].stage);
#endif
#endif // HAPI_TRACE
}

static inline void hapiWorkRequestStartTime(hapiWorkRequest* wr) {
#ifdef HAPI_INSTRUMENT_WRS
  // wr->phase_start_time = CmiWallTimer();
#endif
}

static inline void profileWorkRequestEvent(hapiWorkRequest* wr,
                                           WorkRequestStage event) {
#ifdef HAPI_INSTRUMENT_WRS
  GPUManager& csv_gpu_manager = CsvAccess(gpu_manager);

#if CMK_SMP
  CmiLock(csv_gpu_manager.inst_lock_);
#endif

  if (csv_gpu_manager.init_instr_) {
    // double tt = CmiWallTimer() - (wr->phase_start_time);
    int index = wr->chare_index;
    char type = wr->comp_type;
    char phase = wr->comp_phase;

    std::vector<hapiRequestTimeInfo> &vec = csv_gpu_manager.avg_times_[index][type];
    if (vec.size() <= phase) {
      vec.resize(phase+1);
    }
    switch (event) {
      case DataSetup:
        vec[phase].transfer_time += tt;
        break;
      case KernelExecution:
        vec[phase].kernel_time += tt;
        break;
      case DataCleanup:
        vec[phase].cleanup_time += tt;
        vec[phase].n++;
        break;
      default:
        CmiPrintf("[HAPI] invalid event during profileWorkRequestEvent\n");
    }
  }
  else {
    CmiPrintf("[HAPI] instrumentation not initialized!\n");
  }

#if CMK_SMP
  CmiUnlock(csv_gpu_manager.inst_lock_);
#endif
#endif // HAPI_INSTRUMENT_WRS
}

// Create a pool with n_slots slots.
// There are n_buffers[i] buffers for each buffer size corresponding to entry i.
// TODO list the alignment/fragmentation issues with either of two allocation schemes:
// if single, large buffer is allocated for each subpool
// if multiple, smaller buffers are allocated for each subpool
static void createPool(int *n_buffers, int n_slots, std::vector<BufferPool> &pools){
  std::vector<size_t>& mempool_boundaries = CsvAccess(gpu_manager).mempool_boundaries_;

  // initialize pools
  pools.resize(n_slots);
  for (int i = 0; i < n_slots; i++) {
    pools[i].size = mempool_boundaries[i];
    pools[i].head = NULL;
  }

  int device;
  hapiDeviceProp device_prop;
  hapiCheck(hapiGetDevice(&device));
  hapiCheck(hapiGetDeviceProperties(&device_prop, device));

  // divide by # of PEs on physical node and multiply by # of PEs in logical node
  size_t available_memory = device_prop.totalGlobalMem /
                           CmiNumPesOnPhysicalNode(CmiPhysicalNodeID(CmiMyPe()))
                           * CmiMyNodeSize() * HAPI_MEMPOOL_SCALE;

  // pre-calculate memory per size
  int max_buffers = *std::max_element(n_buffers, n_buffers + n_slots);
  // Not `int n_buffers_to_allocate[n_slots]`: n_slots is a runtime parameter,
  // so that is a VLA -- a GNU extension rather than standard C++, and one the
  // arm builds compile with -Werror=vla. The fill constructor also replaces
  // the memset, whose sizeof() only gave the right length while this was a VLA.
  std::vector<int> n_buffers_to_allocate(n_slots, 0);
  size_t buf_size;
  while (available_memory >= mempool_boundaries[0] + sizeof(BufferPoolHeader)) {
    for (int i = 0; i < max_buffers; i++) {
      for (int j = n_slots - 1; j >= 0; j--) {
        buf_size = mempool_boundaries[j] + sizeof(BufferPoolHeader);
        if (i < n_buffers[j] && buf_size <= available_memory) {
          n_buffers_to_allocate[j]++;
          available_memory -= buf_size;
        }
      }
    }
  }

  // pin the host memory
  for (int i = 0; i < n_slots; i++) {
    buf_size = mempool_boundaries[i] + sizeof(BufferPoolHeader);
    int num_buffers = n_buffers_to_allocate[i];

    BufferPoolHeader* hd;
    BufferPoolHeader* previous = NULL;

    // pin host memory in a contiguous block for a slot
    void* pinned_chunk;
    hapiCheck(hapiMallocHost(&pinned_chunk, buf_size * num_buffers));

    // initialize header structs
    for (int j = num_buffers - 1; j >= 0; j--) {
      hd = reinterpret_cast<BufferPoolHeader*>(reinterpret_cast<unsigned char*>(pinned_chunk)
                                     + buf_size * j);
      hd->slot = i;
      hd->next = previous;
      previous = hd;
    }

    pools[i].head = previous;
    pools[i].chunk = pinned_chunk;
#ifdef HAPI_MEMPOOL_DEBUG
    pools[i].num = num_buffers;
#endif
  }
}

static void releasePool(std::vector<BufferPool> &pools){
  int device;
  hapiCheck(hapiGetDevice(&device));
  for (int i = 0; i < pools.size(); i++) {
    void* chunk = pools[i].chunk;
    if (chunk != NULL) {
      hapiCheck(hapiFreeHost(chunk));
    }
  }
  pools.clear();
}

static int findPool(size_t size){
  GPUManager& csv_gpu_manager = CsvAccess(gpu_manager);
  int boundary_array_len = csv_gpu_manager.mempool_boundaries_.size();
  if (size <= csv_gpu_manager.mempool_boundaries_[0]) {
    return 0;
  }
  else if (size > csv_gpu_manager.mempool_boundaries_[boundary_array_len-1]) {
    // create new slot
    csv_gpu_manager.mempool_boundaries_.push_back(size);

    BufferPool newpool;
    hapiCheck(hapiMallocHost((void**)&newpool.head, size + sizeof(BufferPoolHeader)));
    if (newpool.head == NULL) {
      CmiPrintf("[HAPI (%d)] findPool: failed to allocate newpool %d head, size %zu\n",
             CmiMyPe(), boundary_array_len, size);
      return -1;
    }
    newpool.size = size;
    newpool.chunk = (void *)newpool.head;
#ifdef HAPI_MEMPOOL_DEBUG
    newpool.num = 1;
#endif
    csv_gpu_manager.mempool_free_bufs_.push_back(newpool);

    BufferPoolHeader* hd = newpool.head;
    hd->next = NULL;
    hd->slot = boundary_array_len;

    return boundary_array_len;
  }
  for (int i = 0; i < csv_gpu_manager.mempool_boundaries_.size()-1; i++) {
    if (csv_gpu_manager.mempool_boundaries_[i] < size &&
        size <= csv_gpu_manager.mempool_boundaries_[i+1]) {
      return (i + 1);
    }
  }
  return -1;
}

static void* getBufferFromPool(int pool, size_t size){
  BufferPoolHeader* ret;
  GPUManager& csv_gpu_manager = CsvAccess(gpu_manager);

  if (pool < 0 || pool >= csv_gpu_manager.mempool_free_bufs_.size()) {
    CmiPrintf("[HAPI (%d)] getBufferFromPool, pool: %d, size: %zu invalid pool\n",
           CmiMyPe(), pool, size);
#ifdef HAPI_MEMPOOL_DEBUG
    CmiPrintf("[HAPI (%d)] num: %d\n", CmiMyPe(),
           csv_gpu_manager.mempool_free_bufs_[pool].num);
#endif
    CmiAbort("[HAPI] exiting after invalid pool");
  }
  else if (csv_gpu_manager.mempool_free_bufs_[pool].head == NULL) {
    BufferPoolHeader* hd;
    hapiCheck(hapiMallocHost((void**)&hd, sizeof(BufferPoolHeader) +
                             csv_gpu_manager.mempool_free_bufs_[pool].size));
#ifdef HAPI_MEMPOOL_DEBUG
    CmiPrintf("[HAPI (%d)] getBufferFromPool, pool: %d, size: %zu expand by 1\n",
           CmiMyPe(), pool, size);
#endif
    if (hd == NULL) {
      CmiAbort("[HAPI] exiting after NULL hd from pool");
    }
    hd->slot = pool;
    return (void*)(hd + 1);
  }
  else {
    ret = csv_gpu_manager.mempool_free_bufs_[pool].head;
    csv_gpu_manager.mempool_free_bufs_[pool].head = ret->next;
#ifdef HAPI_MEMPOOL_DEBUG
    ret->size = size;
    csv_gpu_manager.mempool_free_bufs_[pool].num--;
#endif
    return (void*)(ret + 1);
  }
  return NULL;
}

static void returnBufferToPool(int pool, BufferPoolHeader* hd) {
  GPUManager& csv_gpu_manager = CsvAccess(gpu_manager);
  hd->next = csv_gpu_manager.mempool_free_bufs_[pool].head;
  csv_gpu_manager.mempool_free_bufs_[pool].head = hd;
#ifdef HAPI_MEMPOOL_DEBUG
  csv_gpu_manager.mempool_free_bufs_[pool].num++;
#endif
}

hapiError_t hapiPoolMalloc(void** ptr, size_t size) {
  GPUManager& csv_gpu_manager = CsvAccess(gpu_manager);

#if CMK_SMP
  CmiLock(csv_gpu_manager.mempool_lock_);
#endif

  if (!csv_gpu_manager.mempool_initialized_) {
    // create pool of page-locked memory
    int sizes[HAPI_MEMPOOL_NUM_SLOTS];
          /*256*/ sizes[0]  =  4;
          /*512*/ sizes[1]  =  2;
         /*1024*/ sizes[2]  =  2;
         /*2048*/ sizes[3]  =  4;
         /*4096*/ sizes[4]  =  2;
         /*8192*/ sizes[5]  =  6;
        /*16384*/ sizes[6]  =  5;
        /*32768*/ sizes[7]  =  2;
        /*65536*/ sizes[8]  =  1;
       /*131072*/ sizes[9]  =  1;
       /*262144*/ sizes[10] =  1;
       /*524288*/ sizes[11] =  1;
      /*1048576*/ sizes[12] =  1;
      /*2097152*/ sizes[13] =  2;
      /*4194304*/ sizes[14] =  2;
      /*8388608*/ sizes[15] =  2;
     /*16777216*/ sizes[16] =  2;
     /*33554432*/ sizes[17] =  1;
     /*67108864*/ sizes[18] =  1;
    /*134217728*/ sizes[19] =  7;
    createPool(sizes, HAPI_MEMPOOL_NUM_SLOTS, csv_gpu_manager.mempool_free_bufs_);
    csv_gpu_manager.mempool_initialized_ = true;

#ifdef HAPI_MEMPOOL_DEBUG
    CmiPrintf("[HAPI (%d)] done creating buffer pool\n", CmiMyPe());
#endif
  }

  int pool = findPool(size);
  if (pool < 0) {
    *ptr = nullptr;

#if CMK_SMP
    CmiUnlock(csv_gpu_manager.mempool_lock_);
#endif

    return hapiErrorMemoryAllocation;
  }
  *ptr = getBufferFromPool(pool, size);

#ifdef HAPI_MEMPOOL_DEBUG
  CmiPrintf("[HAPI (%d)] hapiPoolMalloc size %zu pool %d left %d\n",
      CmiMyPe(), size, pool, csv_gpu_manager.mempool_free_bufs_[pool].num);
#endif

#if CMK_SMP
  CmiUnlock(csv_gpu_manager.mempool_lock_);
#endif

  return hapiSuccess;
}

hapiError_t hapiPoolFree(void* ptr) {
  GPUManager& csv_gpu_manager = CsvAccess(gpu_manager);

  // Check if mempool was initialized
  if (!csv_gpu_manager.mempool_initialized_)
    return hapiErrorInitializationError;

  BufferPoolHeader* hd = ((BufferPoolHeader*)ptr) - 1;
  int pool = hd->slot;

#ifdef HAPI_MEMPOOL_DEBUG
  size_t size = hd->size;
#endif

#if CMK_SMP
  CmiLock(csv_gpu_manager.mempool_lock_);
#endif

  returnBufferToPool(pool, hd);

#if CMK_SMP
  CmiUnlock(csv_gpu_manager.mempool_lock_);
#endif

#ifdef HAPI_MEMPOOL_DEBUG
  CmiPrintf("[HAPI (%d)] hapiPoolFree size %zu pool %d left %d\n",
         CmiMyPe(), size, pool,
         csv_gpu_manager.mempool_free_bufs_[pool].num);
#endif

  return hapiSuccess;
}

#ifdef HAPI_INSTRUMENT_WRS
void hapiInitInstrument(int n_chares, int n_types) {
  GPUManager& csv_gpu_manager = CsvAccess(gpu_manager);

#if CMK_SMP
  CmiLock(csv_gpu_manager.inst_lock_);
#endif

  if (!csv_gpu_manager.init_instr_) {
    csv_gpu_manager.avg_times_.resize(n_chares);
    for (int i = 0; i < n_chares; i++) {
      csv_gpu_manager.avg_times_[i].resize(n_types);
    }
    csv_gpu_manager.init_instr_ = true;
  }

#if CMK_SMP
  CmiUnlock(csv_gpu_manager.inst_lock_);
#endif
}

hapiRequestTimeInfo* hapiQueryInstrument(int chare, char type, char phase) {
  GPUManager& csv_gpu_manager = CsvAccess(gpu_manager);

#if CMK_SMP
  CmiLock(csv_gpu_manager.inst_lock_);
#endif

  if (phase < csv_gpu_manager.avg_times_[chare][type].size()) {
    return &csv_gpu_manager.avg_times_[chare][type][phase];
  }
  else {
    return NULL;
  }

#if CMK_SMP
  CmiUnlock(csv_gpu_manager.inst_lock_);
#endif
}

void hapiClearInstrument() {
  GPUManager& csv_gpu_manager = CsvAccess(gpu_manager);

#if CMK_SMP
  CmiLock(csv_gpu_manager.inst_lock_);
#endif

  for (int chare = 0; chare < csv_gpu_manager.avg_times_.size(); chare++) {
    for (char type = 0; type < csv_gpu_manager.avg_times_[chare].size(); type++) {
      csv_gpu_manager.avg_times_[chare][type].clear();
    }
    csv_gpu_manager.avg_times_[chare].clear();
  }
  csv_gpu_manager.avg_times_.clear();
  csv_gpu_manager.init_instr_ = false;

#if CMK_SMP
  CmiUnlock(csv_gpu_manager.inst_lock_);
#endif
}
#endif // HAPI_INSTRUMENT_WRS

// Poll the PE's pending completions: every listed stream's queue, each from
// its head to its first incomplete entry (see hapi_event_queue).
void hapiPollEvents(void* param) {
#ifndef HAPI_CUDA_CALLBACK
  if (CpvAccess(n_hapi_events) <= 0) return;

  hapiCompletionQueues& cq = CpvAccess(hapi_event_queue);
  cq.poll_depth++;
  cq.polls++;
  cq.window_polls++;
  // By index, never by iterator: a callback fired below can append a queue
  // and list it. Queues listed during the walk are visited too.
  for (size_t ai = 0; ai < cq.active.size(); ai++) {
    std::queue<hapiEvent>& queue = cq.queues[cq.active[ai]].q;
    while (!queue.empty()) {
      hapiEvent hev = queue.front();
      if (hev.event == NULL) {
        // A pinned flag: a plain load. Short of its value, nothing behind it
        // on this stream is complete either.
        volatile uint32_t* slot = CpvAccess(hapi_flag_slots) +
            (size_t)(hev.flag_seq & (HAPI_FLAG_SLOTS - 1)) * HAPI_FLAG_STRIDE;
        if (*slot != hev.flag_seq) break;
      } else {
        cq.queries++;
        hapiError_t retCode = hapiEventQuery(hev.event);
        if (retCode == hapiErrorNotReady) {
          // The query's own answer, recorded as this thread's last error:
          // cleared, or the application's next error check reports it.
          (void)hapiGetLastError();
          break;
        }
        if (retCode != hapiSuccess) {
          CmiPrintf("%d %d: Fatal GPU Error %s: %d.\n", CmiMyNode(), CmiMyPe(),
                    hapiGetErrorString(retCode), retCode);
          CmiAbort("%d: hapiPollEvents: bad GPU event\n", CmiMyPe());
        }
      }

      queue.pop(); // TODO: investigate possible race condition with charm4py futures - temporarily resolved by popping here
      if (queue.empty()) cq.busy_streams--;
      if (++cq.window_done == HAPI_POLL_WINDOW) {
        cq.polls_per_completion = (double)cq.window_polls / cq.window_done;
        cq.window_polls = cq.window_done = 0;
      }

      // invoke Charm++ callback if one was given
      hev.cb.send(hev.cb_msg);

      // clean up hapiWorkRequest
      if (hev.wr) {
        hapiWorkRequestCleanup(hev.wr);
      }
      if (hev.event == NULL) {
        CpvAccess(hapi_flag_inflight)--;
        CpvAccess(hapi_flag_busy)[hev.flag_seq & (HAPI_FLAG_SLOTS - 1)] = 0;
      } else {
        CpvAccess(hapi_event_pool).push(hev.event);
      }
      CpvAccess(n_hapi_events)--;

      // inform QD that an event was processed
      CmiAssert(hapiQdProcess);
      hapiQdProcess(1);
    }
  }
  // Unlist the drained queues, once the outermost poll is done with the list.
  if (--cq.poll_depth == 0) {
    size_t kept = 0;
    for (size_t ai = 0; ai < cq.active.size(); ai++) {
      hapiStreamQueue& sq = cq.queues[cq.active[ai]];
      if (sq.q.empty())
        sq.listed = false;
      else
        cq.active[kept++] = cq.active[ai];
    }
    cq.active.resize(kept);
  }
#endif
}

int hapiCreateStreams() {
  GPUManager& csv_gpu_manager = CsvAccess(gpu_manager);

#if CMK_SMP
  CmiLock(csv_gpu_manager.stream_lock_);
#endif

  int ret = csv_gpu_manager.createStreams();

#if CMK_SMP
  CmiUnlock(csv_gpu_manager.stream_lock_);
#endif

  return ret;
}

hapiStream_t hapiGetStream() {
  GPUManager& csv_gpu_manager = CsvAccess(gpu_manager);

#if CMK_SMP
  CmiLock(csv_gpu_manager.stream_lock_);
#endif

  hapiStream_t ret = csv_gpu_manager.getNextStream();

#if CMK_SMP
  CmiUnlock(csv_gpu_manager.stream_lock_);
#endif

  return ret;
}
#if CMK_GPU && CMK_LBDB_ON
#if HAPI_DEVICE_TRACING

// How many external-correlation IDs this PE has actually pushed and not yet
// popped. Tracing is switched on and off from inside entry methods, so a push
// can be skipped while its matching pop still runs (or the reverse). Pairing
// the pop against this count rather than against the tracing flag keeps
// the tracing library's stack balanced across those transitions; without it
// CUPTI's pop reports CUPTI_ERROR_QUEUE_EMPTY and attribution drifts. Each Charm++ PE is its own
// thread, so thread_local is per-PE.
static thread_local int cupti_pushed_depth = 0;
// The detach generation this PE last observed; see GPUManager::cupti_generation_.
static thread_local uint64_t cupti_seen_generation = 0;

// This PE's view of the process-wide token table. Every entry method on a
// migratable chare needs its object's token, and the table behind it is shared
// by every PE in the process, so consulting it under the node-wide lock would
// serialize the whole process on one mutex for the length of the run.
//
// The table is append-only for the lifetime of the process, which is what makes
// this cache safe without any invalidation protocol: an entry, once correct,
// stays correct, including across migration (the destination PE simply misses
// once and interns the same token the source PE already has). Anything that
// gains the ability to clear or renumber GpuObjectTokenTable must also
// invalidate these caches.
static thread_local std::unordered_map<LDObjKey, uint64_t, LDObjKeyHash>
    cupti_local_object_tokens;

// Drop this PE's outstanding push count if CUPTI has been detached since we
// last looked -- the stack those pushes referred to no longer exists, so
// popping against it would report CUPTI_ERROR_QUEUE_EMPTY.
static inline void hapiCuptiSyncGeneration(GPUManager& gm) {
  if (cupti_seen_generation != gm.cupti_generation_) {
    cupti_seen_generation = gm.cupti_generation_;
    cupti_pushed_depth = 0;
  }
}

// Objects on this PE that have joined the current load balancing step.
//
// The measurement window closes per object, at its own join, not per PE: a
// PE-wide switch closed at the first join would stop measuring every object
// that has not joined yet, and closed at the barrier it lets the early joiners
// run ahead. Under the unsplit barrier the distinction does not exist -- a
// joined element waits and does no more work -- but under +LBAsync it keeps
// running, and the kernels it launches after joining belong to the next
// round, not to the load the strategy reads. Pushing the no-object sentinel
// for such an object leaves those kernels in cupti_unattributed_kernels_: they
// still count as device occupancy but are billed to no object.
static thread_local std::unordered_set<LDObjKey, LDObjKeyHash> cupti_joined_objects;

void hapiCuptiObjectJoinedStep(const LDObjHandle& handle) {
  LDObjKey key;
  key.omID() = handle.omID();
  key.objID() = handle.objID();
  cupti_joined_objects.insert(key);
}

void hapiCuptiObjectResumed(const LDObjHandle& handle) {
  LDObjKey key;
  key.omID() = handle.omID();
  key.objID() = handle.objID();
  cupti_joined_objects.erase(key);
}

uint64_t hapiCuptiPushObjCorrelation() {
  GPUManager& gm = CsvAccess(gpu_manager);
  // Gated on tracing rather than initialization: this runs on every entry
  // method, so when tracing is off the whole body -- the active-object lookup
  // and two tracing-library calls -- must be skipped, not just wasted.
  if (!gm.cupti_tracing_active_.load(std::memory_order_relaxed)) return 0;
  hapiCuptiSyncGeneration(gm);

  // The external ID is a process-local token for the complete LB object
  // key. Using CkMigratable::ckGetID() here loses the object-manager identity
  // and aliases equal element IDs from different chare arrays.
  uint64_t object_token = HAPI_CUPTI_NO_OBJECT;
  if (CkLocRec* active = CkActiveLocRec()) {
    const LDObjHandle& handle = active->getLdHandle();
    LDObjKey key;
    key.omID() = handle.omID();
    key.objID() = handle.objID();

    // Steady state is a PE-local hit: the shared lock is taken only the first
    // time this PE runs a given object, so it costs O(objects that ever run
    // here) acquisitions rather than one per entry method.
    auto cached = cupti_local_object_tokens.find(key);
    if (!cupti_joined_objects.empty() &&
        cupti_joined_objects.find(key) != cupti_joined_objects.end()) {
      // Joined the step already: its kernels are left unattributed (above).
    } else if (cached != cupti_local_object_tokens.end()) {
      object_token = cached->second;
    } else {
      {
        std::lock_guard<std::mutex> token_lock(gm.cupti_object_token_lock_);
        if (!gm.cupti_object_tokens_.intern(key, object_token))
          CmiAbort("HAPI: exhausted CUPTI object-correlation tokens");
      }
      cupti_local_object_tokens.emplace(key, object_token);
    }
  }

  // Always push, even with the sentinel, so that the matching pop always has
  // something to remove; an unbalanced stack would mis-attribute every
  // subsequent kernel.
  hapiTracePushExternal(object_token);
  ++cupti_pushed_depth;

  return object_token;
}

void hapiCuptiPopObjCorrelation() {
  // Runs the generation check even when tracing is off: a detach may have
  // happened between this entry method's push and its pop, and the stale count
  // has to be cleared here rather than on the next push.
  GPUManager& gm = CsvAccess(gpu_manager);
  hapiCuptiSyncGeneration(gm);

  // Pop exactly what was pushed. Checking the tracing flag here instead would
  // pop entries this PE never pushed, once tracing is switched on part-way
  // through an entry method.
  if (cupti_pushed_depth == 0 || !gm.cupti_initialized_) return;
  --cupti_pushed_depth;

  hapiTracePopExternal();
}

#else /* !HAPI_DEVICE_TRACING */

uint64_t hapiCuptiPushObjCorrelation() { return 0; }
void hapiCuptiPopObjCorrelation() {}
void hapiCuptiObjectJoinedStep(const LDObjHandle&) {}
void hapiCuptiObjectResumed(const LDObjHandle&) {}

#endif /* HAPI_DEVICE_TRACING */
#endif /* CMK_GPU && CMK_LBDB_ON */

// Lightweight HAPI, to be invoked after data transfer or kernel execution.
void hapiAddCallback(hapiStream_t stream, const CkCallback& cb, void* cb_msg) {
#ifndef HAPI_CUDA_CALLBACK
  // record hapi event
  recordEvent(stream, cb, cb_msg);
#else
  GPUManager& csv_gpu_manager = CsvAccess(gpu_manager);

  /* FIXME works for now (faster too), but CmiAlloc might not be thread-safe
#if CMK_SMP
  CmiLock(csv_gpu_manager.queue_lock_);
#endif
*/

  // create converse message to be delivered to this PE after hapi callback
  hapiCallbackMessage* conv_msg = (hapiCallbackMessage*)CmiAlloc(sizeof(hapiCallbackMessage)); // FIXME memory leak?
  conv_msg->rank = CmiMyRank();
  conv_msg->cb = cb;
  conv_msg->cb_msg = cb_msg;
  CmiSetHandler(conv_msg, csv_gpu_manager.light_cb_idx_);

  // push into hapi stream
  hapiCheck(hapiLaunchHostFunc(stream, hapiCallback, (void*)conv_msg));

  /*
#if CMK_SMP
  CmiUnlock(csv_gpu_manager.queue_lock_);
#endif
*/
#endif

  // while there is an ongoing workrequest, quiescence should not be detected
  // even if all PEs seem idle
  CmiAssert(hapiQdCreate);
  hapiQdCreate(1);
}

void hapiAddCallback(hapiStream_t stream, void* cb, void* cb_msg) {
  hapiAddCallback(stream, *(CkCallback*)cb, cb_msg);
}

// hapiError_t hapiMemcpyAsync(void* dst, const void* src, size_t count, hapiMemcpyKind kind, hapiStream_t stream = 0) {
//   hapiError_t err;
// #if CMK_LBDB_ON
//   hapiEvent_t start;

//   hapiEventCreate(&start);
//   hapiEventRecord(start, stream);
// #endif

//   err = hapiMemcpyAsync(dst, src, count, kind, stream);
// #if CMK_LBDB_ON
//   hapiRecordTime(stream, start);  
// #endif
//   return err;
// }

// hapiError_t hapiMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, hapiMemcpyKind kind, hapiStream_t stream = 0) {
//   hapiError_t err;
// #if CMK_LBDB_ON
//   hapiEvent_t start;

//   hapiEventCreate(&start);
//   hapiEventRecord(start, stream);
// #endif
//   err = hapiMemcpy2DAsync(dst, dpitch, src, spitch, width, height, kind, stream);
// #if CMK_LBDB_ON
//   hapiRecordTime(stream, start);
// #endif
//   return err;
// }


void hapiErrorDie(hapiError_t retCode, const char* code, const char* file, int line) {
  if (retCode != hapiSuccess) {
    fprintf(stderr, "Fatal hapi Error [%d] %s at %s:%d\n", retCode, hapiGetErrorString(retCode), file, line);
    CmiAbort("Exit due to hapi error");
  }
}

uint64_t hapiMyDevice() {
  int physical_node_id = CmiPhysicalNodeID(CmiMyPe());
  int my_device = CpvAccess(my_device);
  return (static_cast<uint64_t>(physical_node_id) << 32) | my_device;
}

bool hapiAllocationBase(const void* ptr, uintptr_t* base) {
#if CMK_HIP
  void* b = nullptr; size_t sz = 0;
  if (hipMemGetAddressRange(&b, &sz, (void*)ptr) != hipSuccess) { (void)hipGetLastError(); return false; }
  *base = (uintptr_t)b;
  return true;
#else
  // The driver call, looked up so that libcuda need not be on the link line.
  // A local static: PEs of a process may open their first endpoints at once.
  typedef int (*RangeFn)(unsigned long long*, size_t*, unsigned long long);
  static const RangeFn fn = []() {
    void* s = dlsym(RTLD_DEFAULT, "cuMemGetAddressRange_v2");
    if (!s) {
      void* lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
      if (!lib) lib = dlopen("libcuda.so.1", RTLD_NOW);
      if (lib) s = dlsym(lib, "cuMemGetAddressRange_v2");
    }
    return (RangeFn)s;
  }();
  if (!fn) return false;
  unsigned long long b = 0; size_t sz = 0;
  if (fn(&b, &sz, (unsigned long long)(uintptr_t)ptr) != 0) return false;
  *base = (uintptr_t)b;
  return true;
#endif
}

int hapiPointerDevice(const void* ptr) {
#if CMK_HIP
  hipPointerAttribute_t a;
  if (hipPointerGetAttributes(&a, ptr) != hipSuccess) { (void)hipGetLastError(); return -1; }
  return (a.type == hipMemoryTypeDevice || a.type == hipMemoryTypeManaged || a.isManaged) ? a.device : -1;
#else
  cudaPointerAttributes a;
  if (cudaPointerGetAttributes(&a, ptr) != cudaSuccess) { (void)cudaGetLastError(); return -1; }
  return (a.type == cudaMemoryTypeDevice || a.type == cudaMemoryTypeManaged) ? a.device : -1;
#endif
}

hapiError_t hapiMemcpyBatchAsync(void** dsts, const void** srcs, size_t* sizes, size_t n,
                                 hapiStream_t stream) {
#if CMK_CUDA && defined(CUDART_VERSION) && CUDART_VERSION >= 12080
  // The batch call refuses the legacy stream, and stream 0 is per-thread in
  // this file (top of file), which does not wait for the caller's other
  // streams: the caller copies a stream-0 batch one by one, on the legacy stream.
  if (stream == 0) return hapiErrorNotSupported;
  cudaMemcpyAttributes attr{};
  attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
  size_t attr_idx = 0;
#if CUDART_VERSION >= 13000
  hapiError_t e = cudaMemcpyBatchAsync(dsts, srcs, sizes, n, &attr, &attr_idx, 1, stream);
#else
  size_t fail_idx = 0;
  hapiError_t e = cudaMemcpyBatchAsync(dsts, srcs, sizes, n, &attr, &attr_idx, 1, &fail_idx, stream);
#endif
  if (e != hapiSuccess) (void)hapiGetLastError();
  return e;
#else
  (void)dsts; (void)srcs; (void)sizes; (void)n; (void)stream;
  return hapiErrorNotSupported;
#endif
}

uint64_t hapiMyDeviceKey() {
  // By UUID, not by index: under a per-process binding (CUDA_VISIBLE_DEVICES,
  // or Slurm's --gpus-per-task) every process sees its own device as device 0.
  static thread_local int64_t key = -1;
  if (key < 0) {
    const int dev = CpvAccess(my_device);
    unsigned char uuid[16];
#if CMK_HIP
    hipDevice_t d;
    hipUUID u;
    hapiCheck(hipDeviceGet(&d, dev));
    hapiCheck(hipDeviceGetUuid(&u, d));
    memcpy(uuid, u.bytes, sizeof(uuid));
#else
    cudaDeviceProp prop;
    hapiCheck(cudaGetDeviceProperties(&prop, dev));
    memcpy(uuid, prop.uuid.bytes, sizeof(uuid));
#endif
    uint32_t h = 2166136261u;  // FNV-1a
    for (unsigned char b : uuid) {
      h ^= b;
      h *= 16777619u;
    }
    key = h;
  }
  const int physical_node_id = CmiPhysicalNodeID(CmiMyPe());
  return (static_cast<uint64_t>(physical_node_id) << 32) | (uint64_t)key;
}

int hapiMyDeviceTotalSMs() {
  GPUManager& gm = CsvAccess(gpu_manager);
  int local_id = CpvAccess(my_device_id);
  if (local_id < 0 || local_id >= (int)gm.device_managers.size()) return 0;
  DeviceManager& dm = gm.device_managers[local_id];
  if (!dm.props_initialized) {
    // The lazy population in hapiProcessCuptiBuffers has not run yet (or CUPTI
    // is not in this build at all), so ask for just this one attribute.
    int count = 0;
    hapiCheck(hapiDeviceGetAttribute(&count, hapiDevAttrMultiProcessorCount,
                                     dm.global_index));
    return count;
  }
  return dm.multi_processor_count;
}

void hapiReclaimCommBlocks(DeviceManager* dm, bool all_pes) {
  GPUManager& gm = CsvAccess(gpu_manager);
  const int device_index = gm.device_count * CmiMyNodeRankLocal() + CpvAccess(my_device_id);
  hapi_ipc_device_info& info = gm.hapi_ipc_device_infos[device_index];
  const int slice = gm.hapi_ipc_event_pool_size_pe;
  const int begin = all_pes ? 0 : CmiMyRank() * slice;
  const int end = all_pes ? (int)info.event_pool_flags.size() : begin + slice;
  hapi_ipc_event_shared* shared = (hapi_ipc_event_shared*)((char*)gm.shm_ptr
      + gm.shm_chunk_size * device_index + sizeof(hapiIpcMemHandle_t));
  for (int i = begin; i < end; i++) {
    int& flag = info.event_pool_flags[i];
    if (flag == 0) continue;
    // The receiver sets dst_flag once its copy out of the block is issued, and
    // the query of its event then says whether the copy is done; on HIP it sets
    // the flag only after the copy has finished, because an event recorded by
    // another process reports complete too early there.
    if (!__atomic_load_n(&shared[i].dst_flag, __ATOMIC_ACQUIRE)) continue;
#if !HAPI_HAS_IPC_EVENT_ORDERING
    if (true) {
#else
    if (hapiEventQuery(info.dst_event_pool[i]) == hapiSuccess) {
#endif
      dm->free_comm_buffer(info.event_pool_buff_offsets[i]);
      flag = 0;
      __atomic_store_n(&shared[i].dst_flag, 0, __ATOMIC_RELEASE);
    }
  }
}

void hapiReclaimCommBuffer() {
  GPUManager& csv_gpu_manager = CsvAccess(gpu_manager);
  if (!csv_gpu_manager.use_shm) return;
  auto it = csv_gpu_manager.device_map.find(CmiMyPe());
  if (it == csv_gpu_manager.device_map.end() || it->second == nullptr) return;
  DeviceManager* dm = it->second;
#if CMK_SMP
  CmiLock(dm->lock);
#endif
  hapiReclaimCommBlocks(dm, true);
#if CMK_SMP
  CmiUnlock(dm->lock);
#endif
}

static size_t hapiDevPoolFreeBytesOn(int device);   // the device pool, below

void hapiLBDeviceMemory(size_t* devFree, size_t* commFree, int* ipcSlots,
                        std::vector<int>* ipcDests) {
  GPUManager& csv_gpu_manager = CsvAccess(gpu_manager);
  size_t freeMem = 0, totalMem = 0;
  hapiCheck(hapiMemGetInfo(&freeMem, &totalMem));
  *devFree = freeMem;
  // Under +gpupool a migration's blocks come from the pool first, and the
  // pool grows into the device's free memory.
  if (csv_gpu_manager.device_pool_on) *devFree += hapiDevPoolFreeBytesOn(hapiDevPoolDevice());
  *commFree = 0;
  *ipcSlots = 0;
  ipcDests->clear();
  if (csv_gpu_manager.use_shm) {
    for (int node : csv_gpu_manager.shm_host_nodes)
      if (node != CmiMyNode() && csv_gpu_manager.ipcPath(CmiMyNode(), node))
        ipcDests->push_back(node);
    auto it = csv_gpu_manager.device_map.find(CmiMyPe());
    if (it != csv_gpu_manager.device_map.end() && it->second != nullptr) {
      // The other PEs of the process allocate and free under the lock while
      // the statistics are built. Blocks already read count as free.
      DeviceManager* dm = it->second;
#if CMK_SMP
      CmiLock(dm->lock);
#endif
      hapiReclaimCommBlocks(dm, true);
      *commFree = dm->get_comm_buffer_free_size();
#if CMK_SMP
      CmiUnlock(dm->lock);
#endif
    }
    const int slice = csv_gpu_manager.hapi_ipc_event_pool_size_pe;
    *ipcSlots = slice >= 4 ? slice * 3 / 4 : (slice > 0 ? 1 : 0);
  }
}

/*** Per-element device blocks (see hapi.h) ***/
// What the migration admission check reserves for an arriving element, and so
// kept only under +gpupool. Identity comes from the same source as CUPTI
// kernel attribution -- the active location record -- and survives migration
// within a process. Allocations outside entry methods (startup, comm buffers,
// pool segments), and on threads that are not PEs, are unattributed.
#if CMK_GPU && CMK_LBDB_ON
#include <mutex>
#include <map>
namespace {
// Per element: block size -> count. An element that holds nothing has no entry.
std::unordered_map<LDObjKey, std::map<size_t, int>, LDObjKeyHash> gpu_obj_blocks;
std::unordered_map<void*, std::pair<LDObjKey, size_t>> gpu_ptr_owner;
std::mutex gpu_footprint_lock;

bool hapiLedgerOn() { return CsvAccess(gpu_manager).device_pool_on; }

void hapiDropBlockLocked(const LDObjKey& key, size_t size) {
  auto ob = gpu_obj_blocks.find(key);
  if (ob == gpu_obj_blocks.end()) return;
  auto b = ob->second.find(size);
  if (b == ob->second.end()) return;
  if (--b->second <= 0) ob->second.erase(b);
  if (ob->second.empty()) gpu_obj_blocks.erase(ob);
}

// Attribution set by the runtime: charge a given element, or nobody.
struct HapiFootprintScope { bool nobody; LDObjKey key; };
thread_local std::vector<HapiFootprintScope> hapi_footprint_scopes;

bool hapiKeyOf(CkLocRec* rec, LDObjKey& key) {
  if (rec == NULL) return false;
  const LDObjHandle& handle = rec->getLdHandle();
  key.omID() = handle.omID();
  key.objID() = handle.objID();
  return true;
}

bool hapiActiveObjKey(LDObjKey& key) {
  if (!hapi_footprint_scopes.empty()) {
    if (hapi_footprint_scopes.back().nobody) return false;
    key = hapi_footprint_scopes.back().key;
    return true;
  }
  // Only a PE thread runs elements; any other thread (an OpenMP worker, a
  // std::thread) has no PE state to ask.
  if (!CpvInitialized(my_device_id)) return false;
  return hapiKeyOf(CkActiveLocRec(), key);
}

void hapiChargeLocked(const LDObjKey& key, void* ptr, size_t size) {
  auto prev = gpu_ptr_owner.find(ptr);
  if (prev != gpu_ptr_owner.end())   // charged again: move it, do not double it
    hapiDropBlockLocked(prev->second.first, prev->second.second);
  gpu_obj_blocks[key][size]++;
  gpu_ptr_owner[ptr] = std::make_pair(key, size);
}

// Charges an allocation to the running element (or the runtime's scope).
void hapiRecordAlloc(void* ptr, size_t size) {
  if (ptr == NULL || !hapiLedgerOn()) return;
  LDObjKey key{};
  if (!hapiActiveObjKey(key)) return;   // a runtime allocation: unattributed
  std::lock_guard<std::mutex> g(gpu_footprint_lock);
  hapiChargeLocked(key, ptr, size);
}

// Takes a freed allocation's charge back from whoever holds it.
void hapiRecordFree(void* ptr) {
  if (ptr == NULL || !hapiLedgerOn()) return;
  std::lock_guard<std::mutex> g(gpu_footprint_lock);
  auto it = gpu_ptr_owner.find(ptr);
  if (it == gpu_ptr_owner.end()) return;   // not attributed at allocation
  hapiDropBlockLocked(it->second.first, it->second.second);
  gpu_ptr_owner.erase(it);
}
}  // namespace

void hapiFootprintBegin(CkLocRec* rec) {
  HapiFootprintScope s;
  s.nobody = !hapiKeyOf(rec, s.key);
  hapi_footprint_scopes.push_back(s);
}

void hapiFootprintEnd() {
  if (!hapi_footprint_scopes.empty()) hapi_footprint_scopes.pop_back();
}

void hapiFootprintCharge(void* ptr, size_t size, CkLocRec* rec) {
  LDObjKey key{};
  if (ptr == NULL || !hapiLedgerOn() || !hapiKeyOf(rec, key)) return;
  size_t blk = 0;
  if (hapiDevPoolBlockSize(ptr, &blk)) size = blk;
  std::lock_guard<std::mutex> g(gpu_footprint_lock);
  hapiChargeLocked(key, ptr, size);
}

void hapiObjectBlocks(CkLocRec* rec, std::vector<std::pair<size_t, int>>& out) {
  out.clear();
  LDObjKey key{};
  if (!hapiLedgerOn() || !hapiKeyOf(rec, key)) return;
  std::lock_guard<std::mutex> g(gpu_footprint_lock);
  auto it = gpu_obj_blocks.find(key);
  if (it == gpu_obj_blocks.end()) return;
  for (const auto& b : it->second) out.emplace_back(b.first, b.second);
}
#else
static void hapiRecordAlloc(void* ptr, size_t size) { (void)ptr; (void)size; }
static void hapiRecordFree(void* ptr) { (void)ptr; }
void hapiFootprintBegin(CkLocRec* rec) { (void)rec; }
void hapiFootprintEnd() {}
void hapiFootprintCharge(void* ptr, size_t size, CkLocRec* rec) {
  (void)ptr; (void)size; (void)rec;
}
void hapiObjectBlocks(CkLocRec* rec, std::vector<std::pair<size_t, int>>& out) {
  (void)rec;
  out.clear();
}
#endif  // CMK_GPU && CMK_LBDB_ON

/*** Device pool (see hapi.h) ***/
#include <mutex>
#include <map>
#include "hapi_range_heap.h"

namespace {
// The allocator behind one pool segment. Two backends (+gpupoolalloc): the
// buddy allocator over one cudaMalloc arena -- the default, power-of-two
// blocks, a new arena when none fits -- and the range heap over a virtual
// range reserved once per device and backed in place by physical chunks
// (hapi_range_heap.h), which grows by mapping only what a request is short of
// and rounds sizes to 256 bytes. A segment's [start, end) is what is usable
// now; under vmm `end` moves as chunks are mapped.
struct HapiRangeAlloc {
  virtual ~HapiRangeAlloc() {}
  virtual void* malloc(size_t size) = 0;
  virtual void free(void* p) = 0;   // p is a block this allocator handed out
  virtual bool blockSize(const void* p, size_t* size) const = 0;
  virtual size_t freeBytes() const = 0;
  virtual size_t largestFree() const = 0;
  virtual size_t extent() const = 0;                            // usable bytes now
  virtual bool grow(size_t need) { (void)need; return false; }  // in place; vmm only
  virtual bool vmm() const { return false; }
};
struct HapiBuddyAlloc : HapiRangeAlloc {
  buddy::allocator* a;
  size_t bytes;
  HapiBuddyAlloc(buddy::allocator* a_, size_t b) : a(a_), bytes(b) {}
  void* malloc(size_t size) override { return a->malloc(size, true); }
  void free(void* p) override { a->free(p); }
  bool blockSize(const void* p, size_t* size) const override {
    const auto blk = a->alloc_map.find((uint8_t*)p);
    if (blk == a->alloc_map.end()) return false;
    *size = blk->second.size;
    return true;
  }
  size_t freeBytes() const override { return a->get_free_size(); }
  size_t largestFree() const override { return a->largest_free_block(); }
  size_t extent() const override { return bytes; }
};
// `device` is the device ordinal the segment lives on: the device that was
// current when it was opened, as for any cudaMalloc.
struct HapiDevPoolArena { HapiRangeAlloc* alloc; uintptr_t start, end; int device; };
std::vector<HapiDevPoolArena> hapi_devpool_arenas;
std::mutex hapi_devpool_mutex;
// Segments opened and vendor allocations taken by the pool so far, never
// decremented: while it is 0 no pointer can be the pool's, and hapiFree skips
// the lock (every run that does not use the pool).
std::atomic<size_t> hapi_devpool_ever{0};
// Requests served by the vendor's allocator: larger than the largest block one
// segment may hold, or with no segment of the pool able to grow for them:
// pointer -> size.
std::unordered_map<void*, size_t> hapi_devpool_oversize;
// Blocks asynchronous copies are reading: ptr -> the stream those reads are
// on. An ordered map, because what is noted and what comes back to be freed
// are not always the same pointer: a migration arena carved from the pool
// holds several sub-buffers, each noted on its own address, and its release is
// one free of the arena base. The free finds every note inside the block it
// frees with lower_bound over the block's range.
std::multimap<const void*, hapiStream_t> hapi_devpool_read_on;
// Freed blocks whose noted reads may still be running: reusable once every
// event has completed (one per stream the reads were on).
struct HapiDevPoolPending {
  void* ptr;
  int device;
  std::vector<hapiEvent_t> evs;
};
std::vector<HapiDevPoolPending> hapi_devpool_pending;
// Spare events to record with, per device: an event belongs to the device that
// was current when it was created, and recording it on another device's
// stream fails. PEs of one process on different devices share this pool.
std::map<int, std::vector<hapiEvent_t>> hapi_devpool_spare_events;
// The arrival set current on this thread (hapiPreallocBegin), if any.
thread_local std::multimap<size_t, void*>* hapi_prealloc_current = nullptr;

// The network registers a segment whole, the first time a buffer in it is
// sent or received (ckrdmadevice.C), and the length it takes is an int
// (CmiSetRdmaBufferInfo): 2048 MB registers as negative and 4096 MB as 0. So
// no segment reaches 2^31 bytes. A buddy arena, a power of two, is at most
// 1024 MB; a vmm chunk is below 2048 MB (both checked at startup).
const size_t kHapiArenaMax = (size_t)1 << 30;

bool hapiDevPoolVerbose_() { return CsvAccess(gpu_manager).device_pool_verbose; }

// +gpupoolsize, else CK_GPU_ARENA_MB, else 256 MB, rounded up to a power of
// two (a buddy arena has to be one); under buddy at most kHapiArenaMax. Under
// vmm it is the unit of the startup mapping, which is mapped in chunks.
size_t hapiDevPoolArenaBytes() {
  static const size_t bytes = []() {
    size_t b = CsvAccess(gpu_manager).device_pool_arena_bytes;
    if (b == 0) {
      const char* e = getenv("CK_GPU_ARENA_MB");
      b = (size_t)(e ? atol(e) : 256) << 20;
    }
    size_t p = 1;
    while (p < b) p <<= 1;
    if (CsvAccess(gpu_manager).device_pool_backend != 1 && p > kHapiArenaMax)
      CmiAbort("HAPI> device pool: an arena of %zu MB (+gpupoolsize or CK_GPU_ARENA_MB, "
               "rounded up to a power of two) is more than 1024 MB, which the network "
               "cannot register whole; open more arenas with +gpupoolarenas instead",
               p >> 20);
    return p;
  }();
  return bytes;
}

size_t hapiDevPoolChunkBytesConfigured() {
  const size_t c = CsvAccess(gpu_manager).device_pool_chunk_bytes;
  return c ? c : ((size_t)256 << 20);
}

HapiDevPoolArena* hapiDevPoolArenaOfLocked(const void* p) {
  const uintptr_t q = (uintptr_t)p;
  for (auto& ar : hapi_devpool_arenas)
    if (q >= ar.start && q < ar.end) return &ar;
  return nullptr;
}

// Return every parked block whose reads have retired. Called with the lock
// held before a malloc searches, so a block is never handed out while a copy
// noted against it is still reading.
void hapiDevPoolReapLocked() {
  for (size_t i = 0; i < hapi_devpool_pending.size();) {
    HapiDevPoolPending& pd = hapi_devpool_pending[i];
    bool done = true;
    for (size_t k = 0; done && k < pd.evs.size(); k++) {
      const hapiError_t ev_state = hapiEventQuery(pd.evs[k]);
      // A query leaves its verdict as this thread's last error, and the
      // application's next cudaPeekAtLastError would report this "not ready"
      // as its own. Clear that one code only: a real fault is sticky and comes
      // back from the query itself.
      if (ev_state == hapiErrorNotReady) (void)hapiGetLastError();
      if (ev_state != hapiSuccess) done = false;
    }
    if (done) {
      HapiDevPoolArena* ar = hapiDevPoolArenaOfLocked(pd.ptr);
      if (ar) ar->alloc->free(pd.ptr);
      auto& spares = hapi_devpool_spare_events[pd.device];
      for (hapiEvent_t ev : pd.evs) spares.push_back(ev);
      pd = std::move(hapi_devpool_pending.back());
      hapi_devpool_pending.pop_back();
    } else {
      ++i;
    }
  }
}

// The buddy arena a growth for a request of `need` bytes (at most
// kHapiArenaMax) opens: the configured size, doubled while it holds less than
// twice the request and stays within kHapiArenaMax.
size_t hapiDevPoolArenaFor(size_t need) {
  size_t bytes = hapiDevPoolArenaBytes();
  while (bytes < need * 2 && bytes < kHapiArenaMax) bytes <<= 1;
  return bytes;
}

// A new buddy arena on `dev` for a request of `need` bytes, of
// hapiDevPoolArenaFor(need) bytes. nullptr when the device has no memory for it.
HapiDevPoolArena* hapiDevPoolNewArenaLocked(size_t need, int dev) {
  const size_t bytes = hapiDevPoolArenaFor(need);
  bool ok = true;
  buddy::allocator* a = new buddy::allocator(bytes, bytes, &ok);   // the one real cudaMalloc
  if (!ok) {
    delete a;
    return nullptr;
  }
  HapiDevPoolArena ar;
  ar.alloc = new HapiBuddyAlloc(a, bytes);
  ar.start = (uintptr_t)a->base_ptr;
  ar.end = ar.start + bytes;
  ar.device = dev;
  hapi_devpool_arenas.push_back(ar);
  hapi_devpool_ever.fetch_add(1, std::memory_order_release);
  if (hapiDevPoolVerbose_())
    CmiPrintf("HAPI> [%d] device pool: arena %zu of %zu MB at %p on device %d\n", CmiMyPe(),
              hapi_devpool_arenas.size(), bytes >> 20, (void*)ar.start, dev);
  return &hapi_devpool_arenas.back();
}

const char* hapiCuErrName(hapiDrvResult r) {
  const char* s = nullptr;
  hapiDrvGetErrorName(r, &s);
  return s ? s : "unknown driver error";
}

// Read-write access to [at, at+bytes) for every device this process drives,
// the owner first: a same-process transfer between two of the process's GPUs
// reads the source from the destination's device, and peer access does not
// cover virtual-memory mappings. Where the whole set is refused (a pair
// without P2P) the owner alone is granted, so a one-device process behaves the
// same either way.
hapiDrvResult hapiVmmSetAccessAllLocal(uintptr_t at, size_t bytes, int owner_dev) {
  const std::vector<DeviceManager>& dms = CsvAccess(gpu_manager).device_managers;
  std::vector<hapiMemAccessDesc> acc;
  auto add = [&](int dev) {
    for (const hapiMemAccessDesc& a : acc) if (a.location.id == dev) return;
    hapiMemAccessDesc d;
    memset(&d, 0, sizeof(d));
    d.location.type = hapiMemLocationTypeDevice;
    d.location.id = dev;
    d.flags = hapiMemAccessFlagsProtReadWrite;
    acc.push_back(d);
  };
  add(owner_dev);
  for (const DeviceManager& dm : dms) add(dm.global_index);
  hapiDrvResult r = hapiDrvMemSetAccess(at, bytes, acc.data(), acc.size());
  if (r != hapiDrvSuccess && acc.size() > 1) {
    static bool said = false;
    if (!said) {
      said = true;
      CmiPrintf("HAPI> [%d] device pool (vmm): access for %zu devices refused (%s); granting "
                "the owner (device %d) only -- same-process cross-device reads of the pool "
                "will fault\n", CmiMyPe(), acc.size(), hapiCuErrName(r), owner_dev);
    }
    r = hapiDrvMemSetAccess(at, bytes, acc.data(), 1);
  }
  return r;
}

// The vmm backend's segment: one per device. The heap does the bookkeeping
// (hapi_range_heap.h); this maps chunks when it asks.
struct HapiVmmAlloc : HapiRangeAlloc {
  hapi_pool::RangeHeap heap;
  int dev;   // the device ordinal the chunks live on
  hapiMemAllocationProp prop;
  std::vector<hapiMemGenericAllocationHandle> handles;

  HapiVmmAlloc(uintptr_t base, size_t reserve, size_t chunk, int dev_)
      : heap(base, reserve, chunk), dev(dev_) {
    memset(&prop, 0, sizeof(prop));
    heap.mapper = [this](uintptr_t addr, size_t bytes) { return mapChunks(addr, bytes); };
  }
  void* malloc(size_t size) override { return heap.malloc(size); }
  void free(void* p) override { heap.free(p); }
  bool blockSize(const void* p, size_t* size) const override { return heap.blockSize(p, size); }
  size_t freeBytes() const override { return heap.freeBytes(); }
  size_t largestFree() const override { return heap.largestFree(); }
  size_t extent() const override { return heap.mappedBytes(); }
  bool grow(size_t need) override { return heap.grow(need); }
  bool vmm() const override { return true; }

  // Called by the heap with addr == its mapped end and bytes a multiple of the
  // chunk: each chunk is created, mapped and made accessible. A chunk that
  // cannot be created (the device is full) refuses the growth.
  bool mapChunks(uintptr_t addr, size_t bytes) {
    const size_t chunk = heap.chunkBytes();
    const size_t n = bytes / chunk;
    for (size_t i = 0; i < n; i++) {
      const uintptr_t at = (uintptr_t)(addr + i * chunk);
      hapiMemGenericAllocationHandle h;
      hapiDrvResult r = hapiDrvMemCreate(&h, chunk, &prop, 0);
      if (r != hapiDrvSuccess && handles.empty() && prop.allocFlags.gpuDirectRDMACapable) {
        // The very first chunk: the failure is about the allocation
        // properties, not memory. Drop the optional RDMA capability and keep
        // it dropped if the driver accepts that, saying so.
        hapiMemAllocationProp p2 = prop;
        p2.allocFlags.gpuDirectRDMACapable = 0;
        const hapiDrvResult first = r;
        r = hapiDrvMemCreate(&h, chunk, &p2, 0);
        if (r == hapiDrvSuccess) {
          prop = p2;
          CmiPrintf("HAPI> [%d] device pool (vmm): chunks are NOT GPUDirect-RDMA capable "
                    "(creating one with the flag: %s); inter-node sends from the pool will "
                    "not register\n", CmiMyPe(), hapiCuErrName(first));
        }
      }
      if (r != hapiDrvSuccess) {
        if (hapiDevPoolVerbose_()) {
          size_t freeMem = 0, totalMem = 0;
          hapiMemGetInfo(&freeMem, &totalMem);
          CmiPrintf("HAPI> [%d] device pool (vmm): creating a %zu MB chunk failed: %s "
                    "(device %d, %zu MB mapped, %zu of %zu MB free on the device)\n", CmiMyPe(),
                    chunk >> 20, hapiCuErrName(r), dev, extent() >> 20, freeMem >> 20,
                    totalMem >> 20);
        }
        // Chunks mapped earlier in this call stay mapped and unused by the
        // heap; the heap stays as it was, and the caller sees no growth.
        return false;
      }
      r = hapiDrvMemMap(at, chunk, 0, h, 0);
      if (r != hapiDrvSuccess)
        CmiAbort("HAPI> [%d] device pool (vmm): mapping a chunk failed: %s", CmiMyPe(),
                 hapiCuErrName(r));
      r = hapiVmmSetAccessAllLocal(at, chunk, dev);
      if (r != hapiDrvSuccess)
        CmiAbort("HAPI> [%d] device pool (vmm): setting access to a chunk failed: %s",
                 CmiMyPe(), hapiCuErrName(r));
      handles.push_back(h);
    }
    return true;
  }
};

HapiDevPoolArena* hapiDevPoolVmmArenaLocked(int dev) {
  for (auto& ar : hapi_devpool_arenas)
    if (ar.device == dev && ar.alloc->vmm()) return &ar;
  return nullptr;
}

// Open the device's vmm heap: reserve the range, and map the startup budget
// (+gpupoolsize x +gpupoolarenas).
HapiDevPoolArena& hapiDevPoolNewVmmHeapLocked(int dev) {
  GPUManager& gm = CsvAccess(gpu_manager);
  hapiDrvDevice cudev;
  hapiDrvResult r = hapiDrvDeviceGet(&cudev, dev);
  if (r != hapiDrvSuccess)
    CmiAbort("HAPI> [%d] device pool (vmm): no driver handle for device %d: %s", CmiMyPe(),
             dev, hapiCuErrName(r));
  int vmmOk = 0, rdmaOk = 0;
  hapiDrvDeviceVmmSupport(cudev, &vmmOk, &rdmaOk);
  if (!vmmOk)
    CmiAbort("HAPI> [%d] device %d does not support virtual memory management; use "
             "+gpupoolalloc buddy", CmiMyPe(), dev);
  hapiMemAllocationProp prop;
  memset(&prop, 0, sizeof(prop));   // no shareable handle type
  prop.type = hapiMemAllocationTypePinned;
  prop.location.type = hapiMemLocationTypeDevice;
  prop.location.id = dev;
  if (rdmaOk) prop.allocFlags.gpuDirectRDMACapable = 1;   // registrable by the NIC
  size_t gran = 0;
  r = hapiDrvMemGetAllocationGranularity(&gran, &prop, hapiMemAllocGranularityRecommended);
  if (r != hapiDrvSuccess || gran == 0) gran = (size_t)2 << 20;
  const size_t chunk = hapi_pool::RangeHeap::roundUp(hapiDevPoolChunkBytesConfigured(), gran);
  if (chunk >= ((size_t)1 << 31))
    CmiAbort("HAPI> [%d] device pool (vmm): a chunk of %zu MB (+gpupoolchunk rounded up to "
             "the device's granularity) reaches 2048 MB, which the network cannot register "
             "whole", CmiMyPe(), chunk >> 20);
  size_t reserve = gm.device_pool_reserve_bytes;
  if (reserve == 0) {
    size_t total = 0;
    hapiDrvDeviceTotalMem(&total, cudev);
    reserve = total * 2;
  }
  reserve = hapi_pool::RangeHeap::roundUp(reserve, chunk);
  // A distinct address range per device, so that a device pointer from
  // another device's heap never equals one of this heap's blocks: 1 TiB +
  // device x reserve. The driver may place the range elsewhere, and then this
  // says so.
  const uintptr_t hint = (uintptr_t)(((uintptr_t)1 << 40) + (uintptr_t)dev * (uintptr_t)reserve);
  uintptr_t base = 0;
  r = hapiDrvMemAddressReserve(&base, reserve, 0, hint, 0);
  if (r != hapiDrvSuccess)
    CmiAbort("HAPI> [%d] device pool (vmm): reserving %zu MB of address range failed: %s",
             CmiMyPe(), reserve >> 20, hapiCuErrName(r));
  if (base != hint && hapiDevPoolVerbose_())
    CmiPrintf("HAPI> [%d] device pool (vmm): the driver placed the heap at %p, not at %p\n",
              CmiMyPe(), (void*)base, (void*)hint);
  HapiVmmAlloc* v = new HapiVmmAlloc(base, reserve, chunk, dev);
  v->prop = prop;
  HapiDevPoolArena ar;
  ar.alloc = v;
  ar.start = base;
  ar.end = ar.start;   // nothing mapped yet
  ar.device = dev;
  hapi_devpool_arenas.push_back(ar);
  hapi_devpool_ever.fetch_add(1, std::memory_order_release);
  HapiDevPoolArena& ref = hapi_devpool_arenas.back();
  const size_t initial = hapiDevPoolArenaBytes() * (size_t)std::max(1, gm.device_pool_arenas);
  if (!v->grow(initial))
    CmiAbort("HAPI> [%d] device pool (vmm): could not map the startup budget of %zu MB on "
             "device %d (+gpupoolsize x +gpupoolarenas)", CmiMyPe(), initial >> 20, dev);
  ref.end = ref.start + v->extent();
  if (hapiDevPoolVerbose_())
    CmiPrintf("HAPI> [%d] device pool (vmm): heap at %p on device %d, %zu MB reserved, %zu MB "
              "mapped in %zu chunks of %zu MB (RDMA-capable: %s)\n", CmiMyPe(), (void*)base,
              dev, reserve >> 20, v->extent() >> 20, v->heap.nChunks(), chunk >> 20,
              prop.allocFlags.gpuDirectRDMACapable ? "yes" : "no");
  return ref;
}

// The largest request a segment on `dev` serves: a whole arena of
// kHapiArenaMax under buddy, one chunk under vmm. A larger one goes to the
// vendor's allocator.
size_t hapiDevPoolLargestLocked(int dev) {
  if (CsvAccess(gpu_manager).device_pool_backend != 1) return kHapiArenaMax;
  HapiDevPoolArena* ar = hapiDevPoolVmmArenaLocked(dev);
  return ar ? ((HapiVmmAlloc*)ar->alloc)->heap.chunkBytes() : hapiDevPoolChunkBytesConfigured();
}

// What a growth of the pool on `dev` for a request of `size` bytes maps from
// the device: the arena hapiDevPoolArenaFor opens under buddy, at most one
// chunk under vmm, and the request's own size for one the vendor's allocator
// takes (above hapiDevPoolLargestLocked).
size_t hapiDevPoolGrowthBytesLocked(size_t size, int dev) {
  if (size > hapiDevPoolLargestLocked(dev)) return size;
  if (CsvAccess(gpu_manager).device_pool_backend == 1) return hapiDevPoolLargestLocked(dev);
  return hapiDevPoolArenaFor(size);
}

// Under the pool lock: a block of `size` bytes on `dev` from the segments it
// has, else from a new one; its block size in *held. nullptr when the pool
// cannot grow.
void* hapiDevPoolTakeLocked(size_t size, int dev, size_t* held) {
  hapiDevPoolReapLocked();
  void* q = nullptr;
  *held = size;
  for (auto& ar : hapi_devpool_arenas) {
    if (ar.device != dev) continue;
    q = ar.alloc->malloc(size);
    if (q) {
      ar.alloc->blockSize(q, held);
      return q;
    }
  }
  const bool vmm = CsvAccess(gpu_manager).device_pool_backend == 1;
  if (hapiDevPoolVerbose_()) {
    // The free-byte sum and the largest free block differ, and the difference
    // is the usual reason a request that "fits" by bytes grows the pool.
    size_t freeSum = 0, largest = 0;
    int mine = 0;
    for (auto& ar : hapi_devpool_arenas) {
      if (ar.device != dev) continue;
      mine++;
      freeSum += ar.alloc->freeBytes();
      largest = std::max(largest, ar.alloc->largestFree());
    }
    CmiPrintf("HAPI> [%d] device pool%s: growing for a %zu-byte request; the %d %s on device "
              "%d had %zu MB free, largest free block %zu KB\n", CmiMyPe(), vmm ? " (vmm)" : "",
              size, mine, vmm ? "heap(s)" : "arena(s)", dev, freeSum >> 20, largest >> 10);
  }
  if (vmm) {
    // In place: map only what the request is short of, at the heap's end.
    HapiDevPoolArena* ar = hapiDevPoolVmmArenaLocked(dev);
    if (ar == nullptr) ar = &hapiDevPoolNewVmmHeapLocked(dev);
    if (!ar->alloc->grow(size)) return nullptr;
    ar->end = ar->start + ar->alloc->extent();
    q = ar->alloc->malloc(size);
    if (q) ar->alloc->blockSize(q, held);
    return q;
  }
  HapiDevPoolArena* ar = hapiDevPoolNewArenaLocked(size, dev);
  if (ar == nullptr) return nullptr;
  q = ar->alloc->malloc(size);
  if (q) ar->alloc->blockSize(q, held);
  return q;
}

}  // namespace

void* hapiDevPoolMalloc(size_t size) {
  // An arrival set serves first: the smallest block in it that fits. The
  // block is charged now, to whoever is allocating, at its block size.
  if (hapi_prealloc_current != nullptr && !hapi_prealloc_current->empty()) {
    auto it = hapi_prealloc_current->lower_bound(size);
    if (it != hapi_prealloc_current->end()) {
      void* p = it->second;
      const size_t held = it->first;
      hapi_prealloc_current->erase(it);
      hapiRecordAlloc(p, held);
      return p;
    }
  }
  const int dev = hapiDevPoolDevice();
  void* q = nullptr;
  size_t held = 0;
  {
    std::lock_guard<std::mutex> g(hapi_devpool_mutex);
    // Larger than any segment may hold, or no block free and no segment able
    // to grow for it (a whole arena or chunk is more than the device has
    // free): the vendor's allocator, at the request's own size.
    if (size <= hapiDevPoolLargestLocked(dev)) {
      q = hapiDevPoolTakeLocked(size, dev, &held);
      if (q == nullptr) {
        (void)hapiGetLastError();   // the failed growth's, not left behind
        if (hapiDevPoolVerbose_())
          CmiPrintf("HAPI> [%d] device pool: no growth fits a %zu-byte request on device "
                    "%d; the vendor's allocator serves it\n", CmiMyPe(), size, dev);
      }
    }
    if (q == nullptr) {
      if (hapiMallocRaw(&q, size) != hapiSuccess) {
        (void)hapiGetLastError();   // reported as the return value, not left behind
        return nullptr;
      }
      hapi_devpool_oversize[q] = size;
      hapi_devpool_ever.fetch_add(1, std::memory_order_release);
      held = size;
    }
  }
  // Charged at the block's size, which is what the pool gave up for it.
  if (q != nullptr) hapiRecordAlloc(q, held);
  return q;
}

static size_t hapiDevPoolFreeBytesOn(int device) {
  std::lock_guard<std::mutex> g(hapi_devpool_mutex);
  hapiDevPoolReapLocked();   // parked blocks whose reads retired are free again
  size_t free = 0;
  for (auto& ar : hapi_devpool_arenas)
    if (ar.device == device) free += ar.alloc->freeBytes();
  return free;
}

int hapiDevPoolDevice() {
  int d = 0;
  hapiCheck(hapiGetDevice(&d));
  return d;
}

bool hapiDevPoolVerbose() { return hapiDevPoolVerbose_(); }

void hapiDevPoolFree(void* ptr) {
  if (ptr == NULL) return;
  hapiRecordFree(ptr);   // the ledger's lock is never held together with the pool's
  std::unique_lock<std::mutex> g(hapi_devpool_mutex);
  auto ov = hapi_devpool_oversize.find(ptr);
  if (ov != hapi_devpool_oversize.end()) {
    // A vendor allocation: its free waits for the device, and no read is noted
    // on it (hapiDevPoolNoteRead notes blocks of the segments only).
    hapi_devpool_oversize.erase(ov);
    g.unlock();
    hapiCheck(hapiFreeRaw(ptr));
    return;
  }
  HapiDevPoolArena* ar = hapiDevPoolArenaOfLocked(ptr);
  if (!ar) CmiAbort("hapiDevPoolFree: %p is not from the device pool", ptr);
  // The block's full extent, from the allocator's own record of it: every
  // read noted anywhere inside it -- the block itself, or a sub-buffer of an
  // arena carved from it -- has to retire before the block goes back.
  size_t blkSize = 0;
  if (!ar->alloc->blockSize(ptr, &blkSize))
    CmiAbort("hapiDevPoolFree: %p is inside the device pool but is not a block it handed "
             "out (an interior pointer, or a block freed twice)", ptr);
  const char* lo = (const char*)ptr;
  const char* hi = lo + blkSize;
  std::vector<hapiStream_t> streams;
  for (auto it = hapi_devpool_read_on.lower_bound(ptr);
       it != hapi_devpool_read_on.end() && (const char*)it->first < hi;) {
    if (std::find(streams.begin(), streams.end(), it->second) == streams.end())
      streams.push_back(it->second);
    it = hapi_devpool_read_on.erase(it);
  }
  if (streams.empty()) {
    ar->alloc->free(ptr);       // nothing reading it: reusable at once
    return;
  }
  // Record behind the reads and park; reaped once every event has completed.
  // Keyed by the device this thread has current, which is the device the
  // noted streams belong to -- not necessarily the device of the block's
  // segment.
  const int cur_dev = hapiDevPoolDevice();
  HapiDevPoolPending pd;
  pd.ptr = ptr;
  pd.device = cur_dev;
  auto& spares = hapi_devpool_spare_events[cur_dev];
  for (hapiStream_t st : streams) {
    hapiEvent_t ev;
    if (!spares.empty()) {
      ev = spares.back();
      spares.pop_back();
    } else {
      hapiCheck(hapiEventCreateWithFlags(&ev, hapiEventDisableTiming));
    }
    hapiCheck(hapiEventRecord(ev, st));
    pd.evs.push_back(ev);
  }
  hapi_devpool_pending.push_back(std::move(pd));
}

void hapiDevPoolNoteRead(const void* ptr, hapiStream_t stream) {
  std::lock_guard<std::mutex> g(hapi_devpool_mutex);
  if (hapiDevPoolArenaOfLocked(ptr) == nullptr) return;   // not a segment's; nothing to order
  // More than one stream can be reading a block when it is freed. Keep every
  // distinct (block, stream) pair; the free parks on all of them.
  auto range = hapi_devpool_read_on.equal_range(ptr);
  for (auto it = range.first; it != range.second; ++it)
    if (it->second == stream) return;
  hapi_devpool_read_on.emplace(ptr, stream);
}

void hapiPreallocBegin(std::multimap<size_t, void*>* set) { hapi_prealloc_current = set; }
void hapiPreallocEnd() { hapi_prealloc_current = nullptr; }

bool hapiDevPoolContains(const void* ptr) {
  if (hapi_devpool_ever.load(std::memory_order_acquire) == 0) return false;
  std::lock_guard<std::mutex> g(hapi_devpool_mutex);
  return hapiDevPoolArenaOfLocked(ptr) != nullptr ||
         hapi_devpool_oversize.count(const_cast<void*>(ptr)) != 0;
}

bool hapiDevPoolBlockSize(const void* ptr, size_t* size) {
  std::lock_guard<std::mutex> g(hapi_devpool_mutex);
  auto ov = hapi_devpool_oversize.find(const_cast<void*>(ptr));
  if (ov != hapi_devpool_oversize.end()) {
    *size = ov->second;
    return true;
  }
  HapiDevPoolArena* ar = hapiDevPoolArenaOfLocked(ptr);
  if (ar == nullptr) return false;
  return ar->alloc->blockSize(ptr, size);
}

size_t hapiDevPoolBlockFor(size_t size) {
  if (size == 0) return 0;
  if (CsvAccess(gpu_manager).device_pool_backend == 1) {
    if (size > hapiDevPoolChunkBytesConfigured()) return size;   // the vendor's
    return hapi_pool::RangeHeap::roundUp(size, 256);
  }
  if (size > kHapiArenaMax) return size;   // the vendor's
  size_t b = 4;   // buddy::allocator's smallest block
  while (b < size) b <<= 1;
  return b;
}

bool hapiDevPoolSegmentOf(const void* ptr, size_t cnt, void** base, size_t* extent) {
  std::lock_guard<std::mutex> g(hapi_devpool_mutex);
  HapiDevPoolArena* ar = hapiDevPoolArenaOfLocked(ptr);
  if (ar == nullptr) return false;
  if (!ar->alloc->vmm()) {
    *base = (void*)ar->start;
    *extent = (size_t)(ar->end - ar->start);
    return true;
  }
  // The chunk holding [ptr, ptr+cnt): what the fabric registers, one unit
  // each. Every chunk is its own physical allocation, and the provider accepts
  // a registration spanning two but fails the first transfer on it, so the
  // heap never places a block across a boundary (RangeHeap::malloc), and the
  // pool sends a request larger than a chunk to the vendor's allocator. A
  // range that still crosses one (a sub-buffer read past its block) is not
  // the segment's: it is registered per message.
  const size_t chunk = ((HapiVmmAlloc*)ar->alloc)->heap.chunkBytes();
  const uintptr_t p = (uintptr_t)ptr;
  const uintptr_t lo = ar->start + (p - ar->start) / chunk * chunk;
  const uintptr_t hi = std::min((uintptr_t)(lo + chunk), ar->end);
  if (p + (cnt ? cnt : 1) > hi) return false;
  *base = (void*)lo;
  *extent = (size_t)(hi - lo);
  return true;
}

bool hapiDevPoolOn() { return CsvAccess(gpu_manager).device_pool_on; }

bool hapiDevPoolIsVmm() { return CsvAccess(gpu_manager).device_pool_backend == 1; }

void hapiDevPoolEnsureArena() {
  const int dev = hapiDevPoolDevice();
  std::lock_guard<std::mutex> g(hapi_devpool_mutex);
  if (hapiDevPoolIsVmm()) {
    if (hapiDevPoolVmmArenaLocked(dev) == nullptr) hapiDevPoolNewVmmHeapLocked(dev);
    return;
  }
  int have = 0;
  for (auto& ar : hapi_devpool_arenas) if (ar.device == dev) have++;
  const int want = std::max(1, CsvAccess(gpu_manager).device_pool_arenas);
  for (; have < want; have++)
    if (hapiDevPoolNewArenaLocked(0, dev) == nullptr)
      CmiAbort("HAPI> [%d] device pool: no device memory for startup arena %d of %d on "
               "device %d (+gpupoolsize x +gpupoolarenas)", CmiMyPe(), have + 1, want, dev);
}

size_t hapiDevPoolReachBytes(size_t largest) {
  const int dev = hapiDevPoolDevice();
  const size_t poolFree = hapiDevPoolFreeBytesOn(dev);
  // Each growth for a block of the arrival maps at least `unit` and at most
  // `granule` (hapiDevPoolGrowthBytesLocked), all of it pool memory; 1 and 1
  // when the vendor's allocator takes the largest block at its own size.
  size_t unit = 1, granule = 1;
  {
    std::lock_guard<std::mutex> g(hapi_devpool_mutex);
    if (largest <= hapiDevPoolLargestLocked(dev)) {
      unit = hapiDevPoolGrowthBytesLocked(1, dev);
      granule = hapiDevPoolGrowthBytesLocked(largest, dev);
    }
  }
  size_t freeMem = 0, totalMem = 0;
  hapiCheck(hapiMemGetInfo(&freeMem, &totalMem));
  // Under buddy, growth stops once the pool covers the arrival, so for a
  // shortfall D the growths map at most roundup(D, unit) - unit + granule: a
  // shortfall up to rounddown(freeMem, unit) - (granule - unit) fits in the
  // device's free memory. Under vmm a block never crosses a chunk, so each
  // block above half a chunk can need a chunk of its own, more than that
  // bound, and the take can then fail after the arrival was admitted. A block
  // no growth fits is taken by the vendor's allocator (hapiDevPoolMalloc),
  // which this does not count: the check may hold an arrival that only the
  // vendor's allocator could take, but never admits one on its account.
  const size_t whole = freeMem / unit * unit, over = granule - unit;
  return poolFree + (whole > over ? whole - over : 0);
}

size_t hapiDevPoolReserveBytes(size_t size) {
  if (size == 0) return 0;
  const size_t block = hapiDevPoolBlockFor(size);
  const int dev = hapiDevPoolDevice();
  std::lock_guard<std::mutex> g(hapi_devpool_mutex);
  const size_t unit = hapiDevPoolGrowthBytesLocked(1, dev);
  // A block the vendor's allocator takes, at its own size, from free device
  // memory, which the reach counts in whole units: the units it spans.
  if (size > hapiDevPoolLargestLocked(dev)) return (block + unit - 1) / unit * unit;
  // A block under half a growth fits in one with room to spare; a larger one
  // can need a growth twice its size (hapiDevPoolArenaFor), or a whole chunk.
  return block * 2 < unit ? block : hapiDevPoolGrowthBytesLocked(size, dev);
}

// hapiMalloc / hapiFree (hapi_portable.h): the pool under +gpupool, the
// vendor's allocator otherwise. A thread that is not a PE (an OpenMP worker,
// a std::thread) takes the vendor's allocator under +gpupool too; hapiFree
// tells the two apart by the pointer.
hapiError_t hapiMallocImpl(void** ptr, size_t size) {
  if (hapiDevPoolOn() && CpvInitialized(my_device_id)) {
    *ptr = hapiDevPoolMalloc(size);
    return (*ptr != nullptr) ? hapiSuccess : hapiErrorMemoryAllocation;
  }
  const hapiError_t err = hapiMallocRaw(ptr, size);
  if (err == hapiSuccess) hapiRecordAlloc(*ptr, size);
  return err;
}

hapiError_t hapiFreeImpl(void* ptr) {
  if (ptr == nullptr) return hapiSuccess;
  // A pool block goes back to the pool; anything else -- including an
  // allocation made before a block of the pool existed -- is a vendor free.
  if (hapiDevPoolContains(ptr)) {
    hapiDevPoolFree(ptr);
    return hapiSuccess;
  }
  hapiRecordFree(ptr);
  return hapiFreeRaw(ptr);
}

// A pool block is parked until the work queued on `stream` so far has retired;
// anything else is a vendor free, which waits for the device.
hapiError_t hapiFreeAsync(void* ptr, hapiStream_t stream) {
  if (ptr == nullptr) return hapiSuccess;
  if (hapiDevPoolContains(ptr)) {
    hapiDevPoolNoteRead(ptr, stream);
    hapiDevPoolFree(ptr);
    return hapiSuccess;
  }
  hapiRecordFree(ptr);
  return hapiFreeRaw(ptr);
}

/*** Migration arena registry (see hapi.h) ***/
namespace {
struct HapiArenaRec {
  size_t extent;
  size_t live;
};
// Ordered by base so an interior pointer resolves with upper_bound. Shared by
// every PE of the process, hence the mutex.
std::map<char*, HapiArenaRec> hapi_arena_registry;
std::mutex hapi_arena_registry_lock;
}  // namespace

void hapiArenaRegister(void* base, size_t extent, size_t liveBuffers) {
  std::lock_guard<std::mutex> g(hapi_arena_registry_lock);
  hapi_arena_registry[(char*)base] = HapiArenaRec{extent, liveBuffers};
}

void hapiFreeMigratable(void* ptr) {
  if (ptr == NULL) return;
  void* arena_to_free = NULL;
  {
    std::lock_guard<std::mutex> g(hapi_arena_registry_lock);
    auto it = hapi_arena_registry.upper_bound((char*)ptr);
    if (it != hapi_arena_registry.begin()) {
      --it;
      if ((char*)ptr >= it->first && (char*)ptr < it->first + it->second.extent) {
        // Arena-interior: free the arena with its last rebound buffer.
        if (--it->second.live > 0) return;
        arena_to_free = it->first;
        hapi_arena_registry.erase(it);
      }
    }
  }
  hapiCheck(hapiFree(arena_to_free != NULL ? arena_to_free : ptr));
}

