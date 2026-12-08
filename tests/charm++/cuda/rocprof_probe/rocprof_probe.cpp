// tests/charm++/cuda/rocprof_probe: a standalone HIP program (no Charm++) that
// checks, on one AMD GPU, the two assumptions hapi's rocprofiler-sdk backend
// rests on (#4431):
//
//  (a) rocprofiler_force_configure, called before any HIP or HSA call, returns
//      success and runs the tool's initialize function. With -late, a HIP call
//      runs first, and the expected answer is CONFIGURATION_LOCKED (the case
//      hapi reports as "registration refused").
//  (b) every KERNEL_DISPATCH record that rocprofiler-sdk buffers carries, in
//      correlation_id.external, the value the launching thread pushed with
//      rocprofiler_push_external_correlation_id -- including for a launch the
//      HIP runtime dispatches later from another thread (-defer: the stream
//      first waits on an event of a long kernel on another stream).
//
// Each of -threads threads launches -kernels short kernels on its own stream,
// pushing a distinct value around each launch, then waits for its stream. A
// second context traces the HIP runtime API: at the entry of every HIP call it
// maps rocprofiler-sdk's internal correlation id to the value the calling
// thread has pushed, which shows whether the internal id would serve as a
// fallback if the external one did not. After every thread has waited for its
// stream the program flushes the dispatch buffer once, counts the records (all
// must be there: hapi reads them at a load-balancing step after the kernels'
// completion was observed), waits 200 ms, flushes again and counts late ones.
//
// Output: one line per check, then "rocprof_probe: PASS" or
// "rocprof_probe: FAIL (<n> checks)".

#include <hip/hip_runtime.h>
#include <rocprofiler-sdk/registration.h>
#include <rocprofiler-sdk/rocprofiler.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

#define HIP_OK(call)                                                            \
  do {                                                                          \
    hipError_t _e = (call);                                                     \
    if (_e != hipSuccess) {                                                     \
      fprintf(stderr, "%s failed: %s\n", #call, hipGetErrorString(_e));         \
      exit(2);                                                                  \
    }                                                                           \
  } while (0)
#define RP_OK(call)                                                             \
  do {                                                                          \
    rocprofiler_status_t _s = (call);                                           \
    if (_s != ROCPROFILER_STATUS_SUCCESS) {                                     \
      fprintf(stderr, "%s failed: %s\n", #call, rocprofiler_get_status_string(_s)); \
      exit(2);                                                                  \
    }                                                                           \
  } while (0)

__global__ void spin(long long ticks) {
  const long long t0 = wall_clock64();
  while (wall_clock64() - t0 < ticks) {
  }
}

static rocprofiler_context_id_t dispatchCtx = ROCPROFILER_CONTEXT_NONE;
static rocprofiler_context_id_t apiCtx = ROCPROFILER_CONTEXT_NONE;
static rocprofiler_buffer_id_t dispatchBuffer = {0};
static std::atomic<bool> toolInitRan{false};

struct Record {
  uint64_t external, internal, thread, start, end;
};
static std::mutex recLock;
static std::vector<Record> records;
static std::map<uint64_t, uint64_t> internalToPushed;  // HIP call's internal id -> pushed value
static std::map<uint64_t, uint32_t> kernelVgprs;
static thread_local uint64_t pushedNow = 0;

static void bufferCallback(rocprofiler_context_id_t, rocprofiler_buffer_id_t,
                           rocprofiler_record_header_t** headers, size_t n, void*, uint64_t drops) {
  std::lock_guard<std::mutex> lk(recLock);
  if (drops) printf("rocprof_probe: buffer dropped %llu records\n", (unsigned long long)drops);
  for (size_t i = 0; i < n; i++) {
    if (headers[i]->category != ROCPROFILER_BUFFER_CATEGORY_TRACING ||
        headers[i]->kind != ROCPROFILER_BUFFER_TRACING_KERNEL_DISPATCH)
      continue;
    const auto* r =
        static_cast<const rocprofiler_buffer_tracing_kernel_dispatch_record_t*>(headers[i]->payload);
    records.push_back({r->correlation_id.external.value, r->correlation_id.internal,
                       r->thread_id, r->start_timestamp, r->end_timestamp});
  }
}

static void apiCallback(rocprofiler_callback_tracing_record_t rec, rocprofiler_user_data_t*, void*) {
  if (rec.phase != ROCPROFILER_CALLBACK_PHASE_ENTER || pushedNow == 0) return;
  std::lock_guard<std::mutex> lk(recLock);
  internalToPushed[rec.correlation_id.internal] = pushedNow;
}

static void codeObjectCallback(rocprofiler_callback_tracing_record_t rec, rocprofiler_user_data_t*,
                               void*) {
  if (rec.kind != ROCPROFILER_CALLBACK_TRACING_CODE_OBJECT ||
      rec.operation != ROCPROFILER_CODE_OBJECT_DEVICE_KERNEL_SYMBOL_REGISTER ||
      rec.phase != ROCPROFILER_CALLBACK_PHASE_LOAD)
    return;
  const auto* s = static_cast<
      const rocprofiler_callback_tracing_code_object_kernel_symbol_register_data_t*>(rec.payload);
  std::lock_guard<std::mutex> lk(recLock);
  kernelVgprs[s->kernel_id] = s->arch_vgpr_count + s->accum_vgpr_count;
}

static int toolInit(rocprofiler_client_finalize_t, void*) {
  rocprofiler_context_id_t symCtx;
  RP_OK(rocprofiler_create_context(&symCtx));
  rocprofiler_tracing_operation_t op = ROCPROFILER_CODE_OBJECT_DEVICE_KERNEL_SYMBOL_REGISTER;
  RP_OK(rocprofiler_configure_callback_tracing_service(
      symCtx, ROCPROFILER_CALLBACK_TRACING_CODE_OBJECT, &op, 1, codeObjectCallback, nullptr));
  RP_OK(rocprofiler_create_context(&apiCtx));
  RP_OK(rocprofiler_configure_callback_tracing_service(
      apiCtx, ROCPROFILER_CALLBACK_TRACING_HIP_RUNTIME_API, nullptr, 0, apiCallback, nullptr));
  RP_OK(rocprofiler_create_context(&dispatchCtx));
  const size_t bytes = 1 << 20;
  RP_OK(rocprofiler_create_buffer(dispatchCtx, bytes, bytes - bytes / 8,
                                  ROCPROFILER_BUFFER_POLICY_LOSSLESS, bufferCallback, nullptr,
                                  &dispatchBuffer));
  RP_OK(rocprofiler_configure_buffer_tracing_service(
      dispatchCtx, ROCPROFILER_BUFFER_TRACING_KERNEL_DISPATCH, nullptr, 0, dispatchBuffer));
  RP_OK(rocprofiler_start_context(symCtx));
  toolInitRan = true;
  return 0;
}

static rocprofiler_tool_configure_result_t* configure(uint32_t version, const char* runtime,
                                                      uint32_t, rocprofiler_client_id_t* id) {
  id->name = "rocprof_probe";
  printf("rocprof_probe: rocprofiler-sdk %u (%s)\n", version, runtime);
  static rocprofiler_tool_configure_result_t cfg = {sizeof(cfg), &toolInit, nullptr, nullptr};
  return &cfg;
}

int main(int argc, char** argv) {
  int nthreads = 4, nkernels = 50;
  bool late = false, defer = false;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "-threads") && i + 1 < argc) nthreads = atoi(argv[++i]);
    else if (!strcmp(argv[i], "-kernels") && i + 1 < argc) nkernels = atoi(argv[++i]);
    else if (!strcmp(argv[i], "-late")) late = true;
    else if (!strcmp(argv[i], "-defer")) defer = true;
    else { fprintf(stderr, "usage: %s [-threads T] [-kernels K] [-late] [-defer]\n", argv[0]); return 2; }
  }
  int failures = 0;

  if (late) HIP_OK(hipFree(nullptr));  // initializes HIP and HSA first
  const rocprofiler_status_t st = rocprofiler_force_configure(&configure);
  printf("rocprof_probe: (a) force_configure %s: %s; tool init ran: %s\n",
         late ? "after a HIP call" : "before any HIP call", rocprofiler_get_status_name(st),
         toolInitRan ? "yes" : "no");
  if (late) {
    const bool ok = st == ROCPROFILER_STATUS_ERROR_CONFIGURATION_LOCKED;
    printf("rocprof_probe: %s (expected CONFIGURATION_LOCKED)\n", ok ? "PASS" : "FAIL (1 checks)");
    return ok ? 0 : 1;
  }
  if (st != ROCPROFILER_STATUS_SUCCESS || !toolInitRan) {
    printf("rocprof_probe: FAIL (1 checks)\n");
    return 1;
  }

  int khz = 0;
  HIP_OK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, 0));
  RP_OK(rocprofiler_start_context(apiCtx));
  RP_OK(rocprofiler_start_context(dispatchCtx));

  hipStream_t blocker;
  hipEvent_t blockerDone;
  HIP_OK(hipStreamCreate(&blocker));
  HIP_OK(hipEventCreate(&blockerDone));
  if (defer) {  // a 200 ms kernel the threads' streams wait on
    spin<<<1, 64, 0, blocker>>>((long long)khz * 200);
    HIP_OK(hipEventRecord(blockerDone, blocker));
  }

  std::vector<std::thread> threads;
  std::vector<uint64_t> launchThread(nthreads);
  for (int t = 0; t < nthreads; t++) {
    threads.emplace_back([&, t]() {
      rocprofiler_thread_id_t tid;
      RP_OK(rocprofiler_get_thread_id(&tid));
      launchThread[t] = tid;
      hipStream_t s;
      HIP_OK(hipStreamCreate(&s));
      if (defer) HIP_OK(hipStreamWaitEvent(s, blockerDone, 0));
      for (int k = 0; k < nkernels; k++) {
        rocprofiler_user_data_t v;
        v.value = (uint64_t)(t + 1) * 100000 + k + 1;
        RP_OK(rocprofiler_push_external_correlation_id(dispatchCtx, tid, v));
        pushedNow = v.value;
        spin<<<1, 64, 0, s>>>((long long)khz / 100);  // 10 us
        HIP_OK(hipGetLastError());
        pushedNow = 0;
        rocprofiler_user_data_t popped;
        RP_OK(rocprofiler_pop_external_correlation_id(dispatchCtx, tid, &popped));
      }
      HIP_OK(hipStreamSynchronize(s));
      HIP_OK(hipStreamDestroy(s));
    });
  }
  for (auto& th : threads) th.join();
  HIP_OK(hipStreamSynchronize(blocker));

  RP_OK(rocprofiler_flush_buffer(dispatchBuffer));
  size_t atFlush;
  {
    std::lock_guard<std::mutex> lk(recLock);
    atFlush = records.size();
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  RP_OK(rocprofiler_flush_buffer(dispatchBuffer));
  RP_OK(rocprofiler_stop_context(dispatchCtx));
  RP_OK(rocprofiler_stop_context(apiCtx));

  std::lock_guard<std::mutex> lk(recLock);
  const size_t expected = (size_t)nthreads * nkernels + (defer ? 1 : 0);
  printf("rocprof_probe: records at the first flush %zu, after 200 ms %zu, expected %zu\n", atFlush,
         records.size(), expected);
  if (atFlush != expected) {
    printf("rocprof_probe: FAIL: not every record was there at the first flush after the streams "
           "completed\n");
    failures++;
  }

  size_t extOk = 0, extZero = 0, extWrong = 0, internalKnown = 0, otherThread = 0;
  std::map<uint64_t, int> seen;
  for (const Record& r : records) {
    const uint64_t t = r.external / 100000;
    if (r.external == 0) {
      extZero++;  // the blocker kernel, or a launch that lost its value
      continue;
    }
    auto it = internalToPushed.find(r.internal);
    if (it != internalToPushed.end()) internalKnown++;
    const bool valid = t >= 1 && t <= (uint64_t)nthreads && r.external % 100000 >= 1 &&
                       r.external % 100000 <= (uint64_t)nkernels;
    if (valid && (it == internalToPushed.end() || it->second == r.external)) extOk++;
    else extWrong++;
    if (valid && r.thread != launchThread[t - 1]) otherThread++;
    seen[r.external]++;
  }
  printf("rocprof_probe: (b) external id: %zu as pushed, %zu wrong, %zu zero (%s); %zu distinct "
         "values seen of %zu pushed\n",
         extOk, extWrong, extZero, defer ? "1 expected: the blocker kernel" : "0 expected",
         seen.size(), (size_t)nthreads * nkernels);
  printf("rocprof_probe: internal correlation id matches a traced HIP call for %zu records; "
         "%zu records name a thread other than the launching one\n", internalKnown, otherThread);
  printf("rocprof_probe: register counts known for %zu kernel symbols\n", kernelVgprs.size());
  if (extWrong > 0 || seen.size() != (size_t)nthreads * nkernels ||
      extZero != (size_t)(defer ? 1 : 0)) {
    printf("rocprof_probe: FAIL: some records do not carry the value pushed around their launch\n");
    failures++;
  }
  if (failures == 0) printf("rocprof_probe: PASS\n");
  else printf("rocprof_probe: FAIL (%d checks)\n", failures);
  return failures == 0 ? 0 : 1;
}
