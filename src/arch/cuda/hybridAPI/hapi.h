#ifndef __HAPI_H_
#define __HAPI_H_
#include "hapi_portable.h"

/* Per-object GPU time attribution, feeding GPU-aware load balancing, comes
 * from device tracing: CUPTI activity tracing on CUDA (HAPI_CUPTI_LB, defined
 * when CUPTI was found) and rocprofiler-sdk kernel-dispatch tracing on HIP
 * (HAPI_ROCPROF_LB, defined when rocprofiler-sdk was found). The hapiCupti*
 * names below cover both. Without either macro the entry points are no-ops
 * and every object reads zero GPU load unless the application declares one,
 * so a GPU-aware balancer falls back to the host dimension. The data
 * structures the attribution produces, and the load it fills in
 * (LDObjData::gpuTime), are declared under CMK_GPU rather than under these
 * macros, so that LDObjData has one layout across every translation unit. */

/* See hapi_functions.h for the majority of function declarations provided
 * by the Hybrid API. */

#ifdef __cplusplus

#include "ckcallback.h"
#include <cstring>
#include <cstdlib>
#include <vector>

/******************** DEPRECATED ********************/
// Contains information about a device buffer, which is used by
// the runtime to perform appropriate operations. Each hapiBufferInfo should
// be associated with a hapiWorkRequest.
typedef struct hapiBufferInfo {
  // ID of buffer in the runtime system's buffer table
  int id;

  // flags to indicate if the buffer should be transferred
  bool transfer_to_device;
  bool transfer_to_host;

  // flag to indicate if the device buffer memory should be freed
  // after execution of work request
  bool need_free;

  // pointer to host data buffer
  void* host_buffer;

  // size of buffer in bytes
  size_t size;

  hapiBufferInfo(int _id = -1) : id(_id), transfer_to_device(false),
    transfer_to_host(false) {}

  hapiBufferInfo(void* _host_buffer, size_t _size, bool _transfer_to_device,
      bool _transfer_to_host, bool _need_free, int _id = -1) :
    host_buffer(_host_buffer), size(_size), transfer_to_device(_transfer_to_device),
    transfer_to_host(_transfer_to_host), need_free(_need_free), id(_id) {}

} hapiBufferInfo;

/******************** DEPRECATED ********************/
// Data structure that ties a kernel, associated buffers, and other variables
// required by the runtime. The user gets a hapiWorkRequest from the runtime,
// fills it in, and enqueues it. The memory associated with it is managed
// by the runtime.
typedef struct hapiWorkRequest {
  // parameters for kernel execution
  dim3 grid_dim;
  dim3 block_dim;
  int shared_mem;

  // contains information about buffers associated with the kernel
  std::vector<hapiBufferInfo> buffers;

  // Charm++ callback functions to be executed after certain stages of
  // GPU execution
  CkCallback host_to_device_cb; // after host to device data transfer
  CkCallback kernel_cb; // after kernel execution
  CkCallback device_to_host_cb; // after device to host data transfer

  bool host_to_device_cb_set;
  bool kernel_cb_set;
  bool device_to_host_cb_set;

#ifdef HAPI_TRACE
  // short identifier used for tracing and logging
  const char *trace_name;
#endif

  // Pointer to host-side function that actually invokes the kernel.
  // The user implements this function, using the given hapi stream and
  // device buffers (which are indexed by hapiBufferInfo->id).
  // Could be set to NULL if no kernel needs to be executed.
  void (*runKernel)(struct hapiWorkRequest* wr, hapiStream_t kernel_stream,
                    void** device_buffers);

  // flag used for control by the system
  int state;

  // may be used to pass data to kernel calls
  void* user_data;

  // flags determining whether memory should be freed on destruction
  bool free_user_data;

  // hapi stream index provided by the user or assigned by GPUManager
  hapiStream_t stream;

#ifdef HAPI_INSTRUMENT_WRS
  double phase_start_time;
  int chare_index;
  char comp_type;
  char comp_phase;
#endif

  hapiWorkRequest();

  ~hapiWorkRequest() {
    if (free_user_data)
      std::free(user_data);
  }

  void setExecParams(dim3 _grid_dim, dim3 _block_dim, int _shared_mem = 0) {
    grid_dim = _grid_dim;
    block_dim = _block_dim;
    shared_mem = _shared_mem;
  }

  void addBuffer(void *host_buffer, size_t size, bool transfer_to_device,
                 bool transfer_to_host, bool need_free, int id = -1) {
    buffers.emplace_back(host_buffer, size, transfer_to_device, transfer_to_host,
                         need_free, id);
  }

  int getBufferID(int i) {
    return buffers[i].id;
  }

  int getBufferCount() {
    return buffers.size();
  }

  void setHostToDeviceCallback(const CkCallback& cb) {
    host_to_device_cb = cb;
    host_to_device_cb_set = true;
  }

  void setKernelCallback(const CkCallback& cb) {
    kernel_cb = cb;
    kernel_cb_set = true;
  }

  void setDeviceToHostCallback(const CkCallback& cb) {
    device_to_host_cb = cb;
    device_to_host_cb_set = true;
  }

  inline void setCallback(const CkCallback& cb) {
    setDeviceToHostCallback(cb);
  }

#ifdef HAPI_TRACE
  void setTraceName(const char* _trace_name) {
    trace_name = _trace_name;
  }
#endif

  void setRunKernel(void (*_runKernel)(struct hapiWorkRequest*, hapiStream_t, void**)) {
    runKernel = _runKernel;
  }

  void setStream(hapiStream_t _stream) {
    stream = _stream;
  }

  hapiStream_t getStream() {
    return stream;
  }

  void copyUserData(void* ptr, size_t size) {
    // make a separate copy to prevent tampering with the original data
    free_user_data = true;
    user_data = std::malloc(size);
    std::memcpy(user_data, ptr, size);
  }

  void setUserData(void* ptr, bool _free_user_data = false) {
    free_user_data = _free_user_data;
    user_data = ptr;
  }

  void* getUserData() {
    return user_data;
  }

} hapiWorkRequest;

#else /* defined __cplusplus */

/* In C mode, only declare the existence of C++ structs. */
typedef struct hapiBufferInfo hapiBufferInfo;
typedef struct hapiWorkRequest hapiWorkRequest;

#endif /* defined __cplusplus */

// Provides support for detecting errors with hapi API calls.
#ifndef HAPI_CHECK_OFF
#define hapiCheck(code) hapiErrorDie(code, #code, __FILE__, __LINE__)
#else
#define hapiCheck(code) code
#endif

#ifdef HAPI_INSTRUMENT_WRS
typedef struct hapiRequestTimeInfo {
  double transfer_time;
  double kernel_time;
  double cleanup_time;
  int n;

#ifdef __cplusplus
  hapiRequestTimeInfo() : transfer_time(0.0), kernel_time(0.0), cleanup_time(0.0),
    n(0) {}
#endif /* defined __cplusplus */
} hapiRequestTimeInfo;
#endif /* defined HAPI_INSTRUMENT_WRS */

#ifndef AMPI_INTERNAL_SKIP_FUNCTIONS

#define AMPI_CUSTOM_FUNC(return_type, function_name, ...) \
extern return_type function_name(__VA_ARGS__);

#ifdef __cplusplus
extern "C" {
#endif
#include "hapi_functions.h"
#ifdef __cplusplus
}
#endif

#undef AMPI_CUSTOM_FUNC

#ifdef __cplusplus

// Provide a C++-only stub for this function's default parameter.
void hapiAddCallback(hapiStream_t stream, const CkCallback& cb, void* cb_msg);
static inline void hapiAddCallback(hapiStream_t stream, const CkCallback& cb) {
  hapiAddCallback(stream, cb, nullptr);
}
static inline void hapiAddCallback(hapiStream_t stream, void* cb) {
  hapiAddCallback(stream, cb, nullptr);
}

// Overloaded C++ wrappers for selecting whether to pool or not using a bool.
// These keep the names and signatures they have always had: external HAPI
// users (ChaNGa's allocatePinnedHostMemory/freePinnedHostMemory) call
// hapiMallocHost(ptr, size, pool) and hapiFreeHost(ptr, pool) directly.
static inline hapiError_t hapiMallocHost(void** ptr, size_t size, bool pool) {
  return pool ? hapiPoolMalloc(ptr, size) : hapiMallocHost(ptr, size);
}
static inline hapiError_t hapiFreeHost(void* ptr, bool pool) {
  return pool ? hapiPoolFree(ptr) : hapiFreeHost(ptr);
}

// Explicitly-named spellings of the same two calls. The portable-header
// rework briefly made these the only spelling; they are kept as aliases so
// that code written against that interval still builds.
static inline hapiError_t hapiMallocHost_Pool(void** ptr, size_t size, bool pool) {
  return hapiMallocHost(ptr, size, pool);
}
static inline hapiError_t hapiFreeHost_Pool(void* ptr, bool pool) {
  return hapiFreeHost(ptr, pool);
}

/*** Device pool ***/
// Device buffers from segments the pool maps once and never gives back, one
// segment set per device. Two backends (+gpupoolalloc): 'buddy', the default,
// power-of-two blocks in cudaMalloc arenas of +gpupoolsize (CK_GPU_ARENA_MB,
// default 256 MB), a new arena when none fits; and 'vmm', one virtual range
// reserved per device and backed in place by chunks of +gpupoolchunk MB
// (hapi_range_heap.h), 256-byte blocks, growth by mapping what a request is
// short of. Malloc and free are host-side bookkeeping, so neither synchronizes
// the device: a block must not be freed while device work still uses it,
// unless through hapiFreeAsync (not for a pup_buffer_device buffer: see
// hapiFreeMigratable). Every call serves the device current on the
// calling thread (hapiDevPoolDevice). A segment is registered with the
// network whole, and the network's registration length is an int, so no
// segment reaches 2^31 bytes: a request larger than the largest segment the
// pool may map (a 1024 MB arena; one vmm chunk) is served by the vendor's
// allocator instead, and so is one that no free block fits when the pool
// cannot grow (the device has less free memory than the segment a growth
// maps); hapiDevPoolFree hands such a buffer back there.
// CkDeviceMalloc/CkDeviceFree are these.
// Returns nullptr when the vendor's allocator, too, has no memory for the
// request.
void* hapiDevPoolMalloc(size_t size);
// Returns a block. If reads of it were noted (hapiDevPoolNoteRead), the block
// is parked until they retire and handed out again only then. Aborts on a
// pointer that is neither a block nor one of the pool's vendor allocations.
void hapiDevPoolFree(void* ptr);
// A block an asynchronous copy reads on `stream`: a later hapiDevPoolFree of
// it (or of a block containing it) records an event on that stream and parks
// the block until the event completes. The stream-ordered free -- what
// cudaFreeAsync does -- which lets a migration pack go without a host wait.
void hapiDevPoolNoteRead(const void* ptr, hapiStream_t stream);
// Blocks set aside for an element about to unpack: while a set is current on
// this thread, hapiDevPoolMalloc serves a request from the smallest block in
// it that fits before touching the segments. The migration runtime takes the
// set when it admits the arrival, so the unpack allocates nothing new.
// Leftovers are the caller's to free.
#include <map>
void hapiPreallocBegin(std::multimap<size_t, void*>* set);
void hapiPreallocEnd();
bool hapiDevPoolContains(const void* ptr);
// The block `ptr` heads, if it is one of the pool's: what an allocation of any
// size actually holds (the next power of two under buddy, 256-byte multiples
// under vmm).
bool hapiDevPoolBlockSize(const void* ptr, size_t* size);
// What the pool would hold for a request of `size` bytes: hapiDevPoolBlockSize
// of the block it would hand out. 0 for 0.
size_t hapiDevPoolBlockFor(size_t size);
// The unit the transport registers for [ptr, ptr+cnt): the arena under buddy,
// the chunk holding the range under vmm (a block never crosses a chunk). A
// segment is never unmapped, so its registration stays valid for the run.
// False if ptr is not in one of the pool's segments.
bool hapiDevPoolSegmentOf(const void* ptr, size_t cnt, void** base, size_t* extent);
// +gpupool: the pool is the runtime's allocation policy (see gpumanager.h).
bool hapiDevPoolOn();
bool hapiDevPoolIsVmm();
// +gpupoolverbose: a line for every segment opened, grown or registered.
bool hapiDevPoolVerbose();
// The device the calling thread's pool calls serve: its current device.
int hapiDevPoolDevice();
// Opens the startup budget on the calling thread's device (+gpupoolarenas
// arenas, or the vmm heap with its startup mapping) if it is not open yet.
void hapiDevPoolEnsureArena();
// What blocks of up to `largest` bytes could take on the calling thread's
// device now: the bytes this process's pool has free there, plus what growing
// into the free device memory surely adds. Growth maps whole segments (an
// arena, or a chunk), and the growth for the largest block can be larger than
// the others (an arena doubled for it), so that much less is counted.
size_t hapiDevPoolReachBytes(size_t largest);
// What a block of `size` bytes can need from the calling thread's device when
// no free block of the pool fits it: its block size when that is under half of
// what one growth maps, else what a growth for it maps (an arena twice its
// size under buddy, a chunk under vmm); for a block the vendor's allocator
// takes, its size rounded up to whole units of the smallest growth. The
// migration admission check's floor holds this for each departure it owes, in
// the units its reach counts.
size_t hapiDevPoolReserveBytes(size_t size);

/*** Pointer queries and batched copies ***/
// On failure, none of these leaves a runtime error pending.
// The base of the allocation holding ptr: what an IPC handle maps in the other
// process (pool allocators, cupy and torch hand out pieces of allocations).
// False when the runtime cannot say.
bool hapiAllocationBase(const void* ptr, uintptr_t* base);
// The device a buffer lives on, as this process numbers its devices, or -1
// when it is not device memory.
int hapiPointerDevice(const void* ptr);
// The n copies srcs[i] -> dsts[i] as one batched copy on stream, in stream
// order. hapiErrorNotSupported for stream 0 (the runtime refuses the legacy
// stream) and where the runtime has none (HIP, CUDA before 12.8); the caller
// then issues the copies one by one.
hapiError_t hapiMemcpyBatchAsync(void** dsts, const void** srcs, size_t* sizes, size_t n,
                                 hapiStream_t stream);

/*** Migration arenas ***/
// An arena is the one device allocation a staged migration's payload arrived
// in, kept as the arriving element's storage because its pup_buffer_device
// pointers were rebound into it (see PUP::er::pup_buffer_device). The
// migration runtime registers it with the number of rebound buffers; each
// hapiFreeMigratable of a pointer inside it counts one down, and the arena is
// freed with hapiFree (back to the pool, for a pool block) when none is left.
void hapiArenaRegister(void* base, size_t extent, size_t liveBuffers);
// Frees a device buffer that may be arena-interior or an ordinary allocation;
// an application that pups with pup_buffer_device frees every such buffer
// through this instead of hapiFree or hapiFreeAsync. Under +gpupool it returns
// the memory at once, without waiting for device work, so call it only once
// work reading the buffer has completed (from hapiAddCallback on its stream,
// or after hapiStreamSynchronize).
void hapiFreeMigratable(void* ptr);

/*** Per-element device blocks ***/
// What the migration admission check reserves for an arriving element (+gpupool).
// Every pool block allocated while an element's entry method runs is charged
// to that element's LB identity at its block size, and its free takes it back;
// allocations outside entry methods are unattributed. Kept only under
// +gpupool, on PE threads; without the load balancer, or on HIP, these do
// nothing and report nothing.
class CkLocRec;
// The blocks charged to `rec`, as (block size, count) pairs: what the
// migration admission check at the destination reserves for its unpack.
#include <vector>
#include <utility>
void hapiObjectBlocks(CkLocRec* rec, std::vector<std::pair<size_t, int>>& out);
// Attribution for allocations the runtime makes on an element's behalf,
// outside its entry methods: between hapiFootprintBegin(rec) and
// hapiFootprintEnd() every allocation on this thread is charged to rec, or to
// nobody when rec is null (a migration payload). Scopes nest.
// hapiFootprintCharge charges an existing allocation to rec -- a receive
// arena, allocated before the element it becomes storage for existed; a pool
// block is charged at its block size whatever `size` says.
void hapiFootprintBegin(CkLocRec* rec);
void hapiFootprintEnd();
void hapiFootprintCharge(void* ptr, size_t size, CkLocRec* rec);

#if CMK_GPU && CMK_LBDB_ON
void hapiCuptiInit();
void hapiCuptiFinalize();

// Registers with the device tracing library where that has to happen before
// the first GPU runtime call: rocprofiler-sdk on HIP. Called once per process
// before ConverseInit (_registerConverseInitHooks). Nothing on CUDA, where
// CUPTI attaches when tracing starts.
void hapiCuptiRegister();
// Whether this process measures per-object device time. When it does not,
// *reason (if given) says why: no tracing library in the build, measurement
// switched off with CHARM_LB_GPU_MEASURE=0, or rocprofiler-sdk registration
// refused.
bool hapiCuptiAvailable(const char** reason = nullptr);

// Stamp/unstamp the running migratable object onto every kernel launched
// inside the scope. Called around every entry method, so both are no-ops
// unless tracing is running.
uint64_t hapiCuptiPushObjCorrelation();
void hapiCuptiPopObjCorrelation();

struct LDObjHandle;  // lbdb.h
// An object on this PE joined (or left) the current load balancing step. From
// its join until its resume its kernels are left unattributed: under +LBAsync
// it keeps running after it joins, and that work belongs to the next round,
// not to the load being read (CkMigratable::lbSetMeasurementClosed). PE-local;
// an arriving object states its own.
void hapiCuptiObjectJoinedStep(const LDObjHandle& handle);
void hapiCuptiObjectResumed(const LDObjHandle& handle);

// Balancing steps overlap the application (+LBAsync): the round's records
// are then flushed without CUPTI_ACTIVITY_FLAG_FLUSH_FORCED, which hands back
// a buffer that still holds records CUPTI completes later -- from inside a
// kernel launch on another PE, which is still running. Set by LBManager.
void hapiCuptiSetAsyncLB(bool on);

// Epoch a load balancer passes to hapiPrepareCuptiLoads: larger than any
// epoch an application-level sampler will use, so an LB round always rebuilds
// rather than reading a sampler's older loads.
#define HAPI_CUPTI_EPOCH_LB_ROUND UINT64_MAX

// Flush, parse and normalize the CUPTI records accumulated since the last
// hapiClearCuptiData, once per epoch however many PE threads call it. The
// result is GPUManager::cupti_obj_norm_load_, which every PE of the process
// then reads; see the comment on GPUManager::cupti_prepare_lock_.
void hapiPrepareCuptiLoads(uint64_t epoch = HAPI_CUPTI_EPOCH_LB_ROUND);
void hapiProcessCuptiBuffers();
void hapiNormalizeCuptiLoads();
void hapiClearCuptiData();

// A load balancing round is over on the calling PE: the next
// hapiPrepareCuptiLoads, of the next round or of a sampler, builds again from
// the records since this round's build. Called by every PE at the end of its
// round, since without +LBSyncResume a PE can take its next sample before
// another PE of its process ends the round; the first call resets the round's
// build, and the others find it gone. The maps stay as built until the next
// build, so a PE still reading them is not disturbed.
void hapiCuptiRoundOver();

// Arrival gate in front of hapiPrepareCuptiLoads for a load-balancing round.
// Returns true to exactly one caller per epoch, once `expected` callers have
// arrived: the records are process-wide, so the drain has to wait for the last
// PE of the process rather than run on the first.
bool hapiCuptiArrive(uint64_t epoch, int expected);

// Start/stop device activity tracing. Tracing is the dominant cost of GPU load
// measurement, so an application that instruments a window rather than the
// whole run pays for it only inside that window. Reached per-PE through
// LBDatabase::TurnStatsOn/Off; the process traces while any of its PEs wants
// instrumentation.
void hapiCuptiStartTracing();
void hapiCuptiStopTracing();
bool hapiCuptiTracingActive();
#endif

// Device memory as the load balancer's memory contract reads it
// (LBMemoryContract.h), for the calling PE's device:
//   devFree     free device bytes (cudaMemGetInfo), which a migration's
//               staging and landing blocks come from; shared by every process
//               on the device. Under +gpupool those blocks come from the
//               device pool, which grows into that memory, so the bytes the
//               pool of this process has free on the device are added
//   commFree    under +gpushm, the free bytes of this process's communication
//               buffer on the device, which a move to a process in ipcDests
//               is copied into, counting the blocks receivers have finished
//               reading as free; 0 without +gpushm
//   ipcSlots    under +gpushm, the CUDA IPC event slots this PE may spend on
//               migrations in one batch: three quarters of its slice, since
//               application sends draw on the same slots; 0 without +gpushm
//   ipcDests    under +gpushm, the other processes on this host (node numbers,
//               ascending) that opened this process's IPC handles at startup,
//               the ones it sends device buffers to through the communication
//               buffer (GPUManager::ipcPath); empty without +gpushm
void hapiLBDeviceMemory(size_t* devFree, size_t* commFree, int* ipcSlots,
                        std::vector<int>* ipcDests);

// Under +gpushm, returns to the communication buffer of this PE's device every
// block whose receiver has finished reading it, for every PE of the process,
// as hapiLBDeviceMemory counts them. Nothing without +gpushm.
void hapiReclaimCommBuffer();

// Attribute one kernel launch to the running object. The runtime already
// brackets every entry method this way (see CkCallstackPush/Pop), so an
// application needs this only for a launch it makes outside one.
#if CMK_GPU && CMK_LBDB_ON
#define CUPTI_LAUNCH_WRAPPER(call)\
  hapiCuptiPushObjCorrelation();\
  call;\
  hapiCuptiPopObjCorrelation();
#else
#define CUPTI_LAUNCH_WRAPPER(call)\
  call;
#endif

#endif /* defined __cplusplus */

#endif /* !defined AMPI_INTERNAL_SKIP_FUNCTIONS */

#endif // __HAPI_H_
