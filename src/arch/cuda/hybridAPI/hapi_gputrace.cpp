#include "hapi_portable.h"
#include "converse.h"
#include "conv-mach-opt.h"
#include "charm++.h"

#include "hapi_gputrace.h"

#if CMK_CUDA && CMK_LBDB_ON && CMK_TRACE_ENABLED && defined HAPI_CUPTI_LB

#include <cuda.h>
#include <cupti.h>
#include <cxxabi.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "trace.h"
#include "trace-common.h"  // traceRoot, TraceTimer

namespace {

struct Kernel {
  uint64_t start_ns, end_ns;
  uint32_t name, device, context, stream, correlation;
};

struct Launch {
  uint64_t start_ns, end_ns;
  uint32_t thread;
};

// A write of one 32-bit value: a completion flag, or a memset of the program's.
struct Write {
  uint64_t start_ns, end_ns;
};

// HAPI's own kernel that writes a flag (+gpuflagkernel).
struct FlagKernel {
  Write write;
  uint32_t correlation;
};

struct Completion {
  double added_s, seen_s, sent_s;  // trace clock; 0: did not happen
  // CUPTI's clock, around the launch of the kernel that writes the flag. Without
  // one the second is 0.
  uint64_t flag_after_ns, flag_launched_ns;
  // The legacy stream differs from the other for hapiAddCallback(0, ...) only.
  uint32_t stream, legacy_stream, flag_seq;
  int device, callback_type;
};

// One PE's completions, touched by its own thread only until the exit barrier.
struct alignas(64) PeCompletions {
  bool tracing = false;
  // CUPTI's clock: the flag kernels launched by then have a completion in the
  // list, or one that was not recorded because the PE was not tracing.
  uint64_t flag_after_ns = 0;
  std::vector<Completion> list;
};

struct ClockSample {
  uint64_t cupti_ns;
  double trace_us;
  double window_us;  // the trace-clock interval the CUPTI read fell into
};

// CUPTI's clock; end is UINT64_MAX while it is open.
struct Window {
  uint64_t start_ns, end_ns;
};

struct Recorder {
  std::atomic<bool> enabled{false};
  std::atomic<bool> window_open{false};
  size_t limit = 4000000;           // +gputracelimit
  size_t launch_limit = 0;          // the kernels', and those of HAPI's flag kernels
  std::vector<uint32_t> pe_threads;  // by rank; written before enabled is read
  std::vector<PeCompletions> completions;  // by rank
  std::vector<ClockSample> clock;
  std::vector<bool> launch_calls;  // by runtime callback id

  std::mutex lock;  // everything below: CUPTI's threads and the PEs' flushes
  std::vector<Window> windows;
  std::vector<Kernel> kernels;
  std::unordered_map<uint32_t, Launch> launches;  // by correlation id
  // By device (stream ids repeat between devices), then writeKey.
  std::map<uint32_t, std::unordered_map<uint64_t, std::vector<Write>>> writes;
  std::vector<FlagKernel> flag_kernels;
  std::vector<std::string> names;
  std::unordered_map<std::string, uint32_t> name_ids;
  uint64_t incomplete = 0;
  uint64_t dropped = 0;
  uint64_t over_limit = 0;
};

Recorder& recorder() {
  static Recorder r;
  return r;
}

constexpr uint32_t kUnknownStream = UINT32_MAX;

uint64_t writeKey(uint32_t stream, uint32_t value) {
  return (uint64_t)stream << 32 | value;
}

// hapiFlagKernel(unsigned int*, unsigned int) in hapi_kernels.cu.
bool isFlagKernel(const char* name) {
  return name != nullptr && strcmp(name, "_Z14hapiFlagKernelPjj") == 0;
}

// The id that CUPTI's records carry for a stream of the current device.
uint32_t streamId(CUstream stream, bool perThreadDefault) {
  // CUPTI knows a created stream by its handle alone, but a default stream only
  // together with a context.
  CUcontext context = nullptr;
  if (stream == nullptr || stream == CU_STREAM_LEGACY || stream == CU_STREAM_PER_THREAD)
    (void)cuCtxGetCurrent(&context);
  uint32_t id = kUnknownStream;
  if (cuptiGetStreamIdEx(context, stream, perThreadDefault, &id) != CUPTI_SUCCESS)
    return kUnknownStream;
  return id;
}

// Runtime calls that launch kernels, so that the other calls' records (memory
// copies, event queries, ...) are not kept.
void findLaunchCalls(std::vector<bool>& calls) {
  calls.assign(CUPTI_RUNTIME_TRACE_CBID_SIZE, false);
  for (uint32_t id = 1; id < CUPTI_RUNTIME_TRACE_CBID_SIZE; id++) {
    const char* name = nullptr;
    if (cuptiGetCallbackName(CUPTI_CB_DOMAIN_RUNTIME_API, id, &name) !=
            CUPTI_SUCCESS || name == nullptr)
      continue;
    calls[id] = strstr(name, "Launch") != nullptr &&
                strstr(name, "HostFunc") == nullptr;
  }
}

// Under r.lock.
bool inWindow(const Recorder& r, uint64_t ns) {
  auto after = std::upper_bound(
      r.windows.begin(), r.windows.end(), ns,
      [](uint64_t t, const Window& w) { return t < w.start_ns; });
  return after != r.windows.begin() && ns <= std::prev(after)->end_ns;
}

// Samples the CUPTI clock against the trace clock: the narrowest of several
// reads, since the thread can be descheduled in between.
void sampleClock(Recorder& r) {
  ClockSample best{0, 0.0, 1e30};
  for (int i = 0; i < 100; i++) {
    uint64_t ns = 0;
    const double before = TraceTimer();
    if (cuptiGetTimestamp(&ns) != CUPTI_SUCCESS) continue;
    const double after = TraceTimer();
    if ((after - before) * 1e6 < best.window_us)
      best = {ns, (before + after) * 0.5e6, (after - before) * 1e6};
  }
  if (best.cupti_ns != 0) r.clock.push_back(best);
}

// Tells hapiGpuTraceSwitch when its PE's tracing goes on or off.
class TraceGpu : public Trace {
  bool on_ = false;
  void follow(bool on) {
    if (on != on_) hapiGpuTraceSwitch(on);
    on_ = on;
    PeCompletions& mine = recorder().completions[CmiMyRank()];
    if (on) (void)cuptiGetTimestamp(&mine.flag_after_ns);
    mine.tracing = on;
  }

 public:
  void traceBegin() override { follow(true); }
  void traceEnd() override { follow(false); }
};

std::string demangled(const std::string& name) {
  int status = 0;
  char* d = abi::__cxa_demangle(name.c_str(), nullptr, nullptr, &status);
  std::string s = (status == 0 && d != nullptr) ? d : name;
  free(d);
  return s;
}

}  // namespace

void hapiGpuTraceInitPe(char** argv, bool flagKernels) {
  Recorder& r = recorder();
  const bool wanted = CmiGetArgFlagDesc(argv, "+gputrace",
      "Record GPU kernels for Projections (<traceroot>.<process>.gputrace)");
  int limit = 0;
  if (CmiGetArgIntDesc(argv, "+gputracelimit", &limit,
          "Kernels, and completions, a process keeps for +gputrace (default 4000000)") &&
      limit < 1)
    CmiAbort("+gputracelimit %d: give at least 1", limit);
  if (!wanted) return;
  if (CkpvAccess(_traces)->length() == 0) {
    if (CmiMyPe() == 0)
      CmiPrintf("HAPI> +gputrace ignored: link the program with -tracemode projections\n");
    return;
  }
  if (CmiMyRank() == 0) {
    r.pe_threads.assign(CmiMyNodeSize(), 0);
    r.completions.resize(CmiMyNodeSize());
    if (limit > 0) r.limit = limit;
    r.launch_limit = flagKernels ? 2 * r.limit : r.limit;
    // Before CUPTI makes any record: the ids it stores must match gettid's.
    if (cuptiSetThreadIdType(CUPTI_ACTIVITY_THREAD_ID_TYPE_SYSTEM) != CUPTI_SUCCESS)
      CmiPrintf("HAPI> +gputrace: CUPTI cannot report system thread ids; kernels "
                "will not be matched to the PEs that launched them\n");
    findLaunchCalls(r.launch_calls);
    r.enabled.store(true, std::memory_order_release);
  }
  CmiNodeBarrier();  // rank 0's part above is done
  r.pe_threads[CmiMyRank()] = static_cast<uint32_t>(syscall(SYS_gettid));

  Trace* follower = new TraceGpu();
  follower->setTraceOnPE(CkpvAccess(traceOnPe));
  CkpvAccess(_traces)->addTrace(follower);
  if (CkpvAccess(traceOnPe) && CpvAccess(traceOn)) follower->traceBegin();
  CmiNodeBarrier();  // no kernel is launched before the recording starts
}

bool hapiGpuTraceEnabled() {
  return recorder().enabled.load(std::memory_order_acquire);
}

bool hapiGpuTraceWindowOpen() {
  return recorder().window_open.load(std::memory_order_acquire);
}

void hapiGpuTraceOpenWindow() {
  Recorder& r = recorder();
  if (r.clock.empty()) sampleClock(r);
  uint64_t now = 0;
  (void)cuptiGetTimestamp(&now);
  std::lock_guard<std::mutex> lk(r.lock);
  r.windows.push_back({now, UINT64_MAX});
  r.window_open.store(true, std::memory_order_release);
}

void hapiGpuTraceCloseWindow() {
  Recorder& r = recorder();
  uint64_t now = 0;
  (void)cuptiGetTimestamp(&now);
  std::lock_guard<std::mutex> lk(r.lock);
  r.windows.back().end_ns = now;
  r.window_open.store(false, std::memory_order_release);
}

size_t hapiGpuTraceCompletionAdded(void* stream, int device, uint32_t flagSeq,
                                   bool flagKernel, int callbackType) {
  if (!hapiGpuTraceWindowOpen()) return 0;
  Recorder& r = recorder();
  PeCompletions& mine = r.completions[CmiMyRank()];
  // Another PE's tracing can keep the window open. This PE's log would not have
  // the callback's message.
  if (!mine.tracing) return 0;
  if (mine.list.size() >= r.limit / r.completions.size()) return 0;
  uint64_t launched = 0;
  if (flagKernel) (void)cuptiGetTimestamp(&launched);
  // A handle can be reused, so its id is asked for each time. Stream 0 is the
  // thread's default stream to HAPI, which writes the flag there, and can be the
  // legacy one to the program, which launched its kernels there.
  CUstream s = static_cast<CUstream>(stream);
  const uint32_t id = streamId(s, true);
  const uint32_t legacy = s == nullptr ? streamId(s, false) : id;
  mine.list.push_back({TraceTimer(), 0.0, 0.0, mine.flag_after_ns, launched, id, legacy,
                       flagSeq, device, callbackType});
  if (launched != 0) mine.flag_after_ns = launched;
  return mine.list.size();
}

void hapiGpuTraceCompletionSeen(size_t completion) {
  if (completion == 0) return;
  PeCompletions& mine = recorder().completions[CmiMyRank()];
  if (mine.tracing) mine.list[completion - 1].seen_s = TraceTimer();
}

void hapiGpuTraceCompletionSent(size_t completion) {
  if (completion == 0) return;
  // An inline callback can have switched tracing.
  Completion& c = recorder().completions[CmiMyRank()].list[completion - 1];
  if (c.seen_s != 0.0) c.sent_s = TraceTimer();
}

void hapiGpuTraceRead(void* cuContext, uint32_t streamId, uint8_t* buffer,
                      size_t validSize) {
  Recorder& r = recorder();
  std::lock_guard<std::mutex> lk(r.lock);

  size_t dropped = 0;
  if (cuptiActivityGetNumDroppedRecords(static_cast<CUcontext>(cuContext),
                                        streamId, &dropped) == CUPTI_SUCCESS)
    r.dropped += dropped;
  if (buffer == nullptr || validSize == 0) return;

  CUpti_Activity* record = nullptr;
  while (cuptiActivityGetNextRecord(buffer, validSize, &record) == CUPTI_SUCCESS) {
    if (record->kind == CUPTI_ACTIVITY_KIND_RUNTIME) {
      const CUpti_ActivityAPI* call = reinterpret_cast<CUpti_ActivityAPI*>(record);
      if (call->cbid < r.launch_calls.size() && r.launch_calls[call->cbid] &&
          r.launches.size() < r.launch_limit && inWindow(r, call->start))
        r.launches[call->correlationId] = {call->start, call->end, call->threadId};
    } else if (record->kind == CUPTI_ACTIVITY_KIND_MEMSET) {
      // Every version of the record begins with this one.
      const CUpti_ActivityMemset* w = reinterpret_cast<CUpti_ActivityMemset*>(record);
      if (w->bytes == sizeof(uint32_t) && w->start != 0 && w->end >= w->start &&
          r.writes[w->deviceId].size() < r.limit && inWindow(r, w->start))
        r.writes[w->deviceId][writeKey(w->streamId, w->value)].push_back(
            {w->start, w->end});
    } else if (record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL ||
               record->kind == CUPTI_ACTIVITY_KIND_KERNEL) {
      // The version hapi_impl.cpp reads; later ones only add fields at the end.
      const CUpti_ActivityKernel4* k =
          reinterpret_cast<CUpti_ActivityKernel4*>(record);
      if (isFlagKernel(k->name)) {
        if (k->start != 0 && k->end >= k->start && r.flag_kernels.size() < r.limit)
          r.flag_kernels.push_back({{k->start, k->end}, k->correlationId});
        continue;
      }
      // A forced flush returns kernels that have not finished.
      if (k->start == 0 || k->end < k->start) {
        r.incomplete++;
        continue;
      }
      if (!inWindow(r, k->start)) continue;
      if (r.kernels.size() >= r.limit) {
        r.over_limit++;
        continue;
      }
      const std::string name = k->name != nullptr ? k->name : "unknown";
      auto id = r.name_ids.emplace(name, static_cast<uint32_t>(r.names.size()));
      if (id.second) r.names.push_back(name);
      r.kernels.push_back({k->start, k->end, id.first->second, k->deviceId,
                           k->contextId, k->streamId, k->correlationId});
    }
  }
}

void hapiGpuTraceWrite() {
  Recorder& r = recorder();
  sampleClock(r);
  r.enabled.store(false, std::memory_order_release);
  std::lock_guard<std::mutex> lk(r.lock);

  const std::string path = std::string(CkpvAccess(traceRoot)) + "." +
                           std::to_string(CmiMyNode()) + ".gputrace";
  FILE* f = fopen(path.c_str(), "w");
  if (f == nullptr) {
    CmiPrintf("HAPI> +gputrace: cannot write %s: %s\n", path.c_str(),
              strerror(errno));
    return;
  }
  fprintf(f, "GPUTRACE 1\n");
  fprintf(f, "PROCESS %d %d %d\n", CmiMyNode(), CmiNodeFirst(CmiMyNode()),
          CmiMyNodeSize());
  for (const ClockSample& c : r.clock)
    fprintf(f, "CLOCK %llu %.3f %.3f\n", (unsigned long long)c.cupti_ns,
            c.trace_us, c.window_us);
  for (const Window& w : r.windows)
    fprintf(f, "WINDOW %llu %llu\n", (unsigned long long)w.start_ns,
            (unsigned long long)w.end_ns);
  std::unordered_map<uint32_t, int> rank_of;
  for (size_t i = 0; i < r.pe_threads.size(); i++) rank_of[r.pe_threads[i]] = (int)i;
  for (size_t i = 0; i < r.names.size(); i++)
    fprintf(f, "NAME %zu %s\n", i, demangled(r.names[i]).c_str());

  // KERNEL name device context stream start end launchPE launchStart launchEnd
  uint64_t no_launch = 0;
  for (const Kernel& k : r.kernels) {
    int pe = -1;
    uint64_t ls = 0, le = 0;
    auto l = r.launches.find(k.correlation);
    if (l != r.launches.end()) {
      ls = l->second.start_ns;
      le = l->second.end_ns;
      auto p = rank_of.find(l->second.thread);
      if (p != rank_of.end()) pe = CmiNodeFirst(CmiMyNode()) + p->second;
    } else {
      no_launch++;
    }
    fprintf(f, "KERNEL %u %u %u %u %llu %llu %d %llu %llu\n", k.name, k.device,
            k.context, k.stream, (unsigned long long)k.start_ns,
            (unsigned long long)k.end_ns, pe, (unsigned long long)ls,
            (unsigned long long)le);
  }

  // By rank: the flag kernels by the time of their launch.
  std::vector<std::map<uint64_t, Write>> flag_kernels(r.completions.size());
  for (const FlagKernel& k : r.flag_kernels) {
    auto l = r.launches.find(k.correlation);
    if (l == r.launches.end()) continue;
    auto p = rank_of.find(l->second.thread);
    if (p != rank_of.end()) flag_kernels[p->second][l->second.start_ns] = k.write;
  }

  // DONE PE device stream callbackType added seen sent flagStart flagEnd legacyStream
  // The first three times in microseconds of the trace clock, the flag's write in
  // CUPTI's nanoseconds; 0 for what did not happen or was not recorded.
  size_t completions = 0;
  for (size_t rank = 0; rank < r.completions.size(); rank++) {
    for (const Completion& c : r.completions[rank].list) {
      Write flag{0, 0};
      auto device = r.writes.find(static_cast<uint32_t>(c.device));
      if (c.flag_launched_ns != 0) {
        // None if its record was lost: an earlier one is another completion's.
        auto k = flag_kernels[rank].upper_bound(c.flag_launched_ns);
        if (k != flag_kernels[rank].begin() && (--k)->first > c.flag_after_ns)
          flag = k->second;
      } else if (c.flag_seq != 0 && c.stream != kUnknownStream &&
                 device != r.writes.end()) {
        auto w = device->second.find(writeKey(c.stream, c.flag_seq));
        // A memset of the program's can look like a flag: a value written twice
        // on a stream names neither.
        if (w != device->second.end() && w->second.size() == 1) flag = w->second[0];
      }
      fprintf(f, "DONE %d %d %u %d %.3f %.3f %.3f %llu %llu %u\n",
              CmiNodeFirst(CmiMyNode()) + (int)rank, c.device, c.stream,
              c.callback_type, c.added_s * 1e6, c.seen_s * 1e6, c.sent_s * 1e6,
              (unsigned long long)flag.start_ns, (unsigned long long)flag.end_ns,
              c.legacy_stream);
      completions++;
    }
  }
  fprintf(f, "END %zu %llu %llu %llu %zu %llu\n", r.kernels.size(),
          (unsigned long long)r.incomplete, (unsigned long long)r.dropped,
          (unsigned long long)no_launch, completions,
          (unsigned long long)r.over_limit);
  const bool ok = ferror(f) == 0;
  if (fclose(f) != 0 || !ok)
    CmiPrintf("HAPI> +gputrace: writing %s failed\n", path.c_str());
  else
    CmiPrintf("HAPI> +gputrace: %zu kernels and %zu completions in %s (%llu "
              "incomplete, %llu dropped, %llu without a launch record)\n",
              r.kernels.size(), completions, path.c_str(),
              (unsigned long long)r.incomplete, (unsigned long long)r.dropped,
              (unsigned long long)no_launch);
  if (r.over_limit > 0)
    CmiPrintf("HAPI> +gputrace: process %d left out its last %llu kernels: it keeps "
              "%zu (+gputracelimit). traceBegin and traceEnd choose the part of the "
              "run that is traced\n", CmiMyNode(), (unsigned long long)r.over_limit,
              r.limit);
}

#else  // no CUPTI or no tracing in this build

void hapiGpuTraceInitPe(char** argv, bool) {
  int limit;
  (void)CmiGetArgIntDesc(argv, "+gputracelimit", &limit, "Not used in this build");
  if (CmiGetArgFlagDesc(argv, "+gputrace",
          "Record GPU kernels for Projections (needs CUPTI and --enable-tracing)") &&
      CmiMyPe() == 0)
    CmiPrintf("HAPI> +gputrace ignored: this build has no CUPTI or no tracing\n");
}
bool hapiGpuTraceEnabled() { return false; }
bool hapiGpuTraceWindowOpen() { return false; }
void hapiGpuTraceOpenWindow() {}
void hapiGpuTraceCloseWindow() {}
size_t hapiGpuTraceCompletionAdded(void*, int, uint32_t, bool, int) { return 0; }
void hapiGpuTraceCompletionSeen(size_t) {}
void hapiGpuTraceCompletionSent(size_t) {}
void hapiGpuTraceRead(void*, uint32_t, uint8_t*, size_t) {}
void hapiGpuTraceWrite() {}

#endif
