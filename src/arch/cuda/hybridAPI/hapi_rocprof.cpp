// HAPI's calls into rocprofiler-sdk, for per-object device time on HIP builds
// (HAPI_ROCPROF_LB); see hapi_rocprof.h for why this is its own file, and
// doc/internals/gpu-device-time.md for the mechanism.
//
// hapiRocprofRegister calls rocprofiler_force_configure before any HIP or HSA
// call; rocprofiler-sdk then runs hapiRocprofToolInit, which sets up two
// contexts: one that records every kernel symbol's register count from the
// moment code objects load (started there and never stopped), and one with a
// buffer for kernel-dispatch records, which hapi starts and stops with its
// tracing.

#ifdef HAPI_ROCPROF_LB

#include "hapi_rocprof.h"
#include "converse.h"

#include <rocprofiler-sdk/registration.h>
#include <rocprofiler-sdk/rocprofiler.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

#define ROCPROF_SAFE_CALL(call)                                            \
  do {                                                                     \
    rocprofiler_status_t _status = call;                                   \
    if (_status != ROCPROFILER_STATUS_SUCCESS)                             \
      CmiPrintf("HAPI rocprofiler-sdk error: %s at %s:%d\n",               \
                rocprofiler_get_status_string(_status), __FILE__, __LINE__); \
  } while (0)

// Register status, written once before ConverseInit and read afterwards.
static bool rocprof_tried = false;
static rocprofiler_status_t rocprof_register_status = ROCPROFILER_STATUS_SUCCESS;
// Tool initialization completed; cleared again when rocprofiler-sdk finalizes
// the tool at exit, after which its contexts must not be used.
static std::atomic<bool> rocprof_ready{false};
// The call in hapiRocprofToolInit that failed, and its status.
static const char* rocprof_init_failed_call = nullptr;
static rocprofiler_status_t rocprof_init_status = ROCPROFILER_STATUS_SUCCESS;
static rocprofiler_context_id_t rocprof_symbol_ctx = ROCPROFILER_CONTEXT_NONE;
static rocprofiler_context_id_t rocprof_dispatch_ctx = ROCPROFILER_CONTEXT_NONE;
static rocprofiler_buffer_id_t rocprof_buffer = {0};
// Records the buffer discarded (it is LOSSLESS, so this should stay 0).
static std::atomic<uint64_t> rocprof_dropped{0};

// Written only by the tool initialization.
static std::vector<HapiRocprofAgent> rocprof_gpu_agents;

// VGPRs per work-item of every kernel symbol loaded, by rocprofiler-sdk's
// kernel id. Written from the thread that loads a code object.
static std::mutex rocprof_symbol_lock;
static std::unordered_map<uint64_t, uint32_t> rocprof_kernel_vgprs;

static constexpr size_t HAPI_ROCPROF_BUFFER_BYTES = 1 << 20;

// The external correlation id is per thread and needs rocprofiler-sdk's id for
// the calling thread; each PE is a thread.
static inline rocprofiler_thread_id_t hapiRocprofThreadId() {
  static thread_local rocprofiler_thread_id_t tid = 0;
  static thread_local bool known = false;
  if (!known) {
    ROCPROF_SAFE_CALL(rocprofiler_get_thread_id(&tid));
    known = true;
  }
  return tid;
}

// Runs on rocprofiler-sdk's buffer thread, or on the thread that called
// rocprofiler_flush_buffer.
static void hapiRocprofBufferCallback(rocprofiler_context_id_t, rocprofiler_buffer_id_t,
                                      rocprofiler_record_header_t** headers,
                                      size_t num_headers, void*, uint64_t drop_count) {
  if (drop_count > 0) rocprof_dropped.fetch_add(drop_count, std::memory_order_relaxed);
  if (num_headers == 0) return;
  HapiDispatchRecord* out =
      (HapiDispatchRecord*)malloc(num_headers * sizeof(HapiDispatchRecord));
  if (out == NULL)
    CmiAbort("HAPI: could not allocate %zu kernel-dispatch records. GPU load "
             "instrumentation cannot continue.", num_headers);
  size_t n = 0;
  for (size_t i = 0; i < num_headers; i++) {
    const rocprofiler_record_header_t* h = headers[i];
    if (h->category != ROCPROFILER_BUFFER_CATEGORY_TRACING ||
        h->kind != ROCPROFILER_BUFFER_TRACING_KERNEL_DISPATCH)
      continue;
    // The record's correlation_id field changed type name between releases
    // (rocprofiler_correlation_id_t, later rocprofiler_async_correlation_id_t)
    // with the same members, so it is only read through its members.
    const auto* r =
        static_cast<const rocprofiler_buffer_tracing_kernel_dispatch_record_t*>(h->payload);
    HapiDispatchRecord& d = out[n++];
    d.start_ns = r->start_timestamp;
    d.end_ns = r->end_timestamp;
    d.agent = r->dispatch_info.agent_id.handle;
    d.kernel_id = r->dispatch_info.kernel_id;
    d.external = r->correlation_id.external.value;
    d.workgroup[0] = r->dispatch_info.workgroup_size.x;
    d.workgroup[1] = r->dispatch_info.workgroup_size.y;
    d.workgroup[2] = r->dispatch_info.workgroup_size.z;
    d.grid[0] = r->dispatch_info.grid_size.x;
    d.grid[1] = r->dispatch_info.grid_size.y;
    d.grid[2] = r->dispatch_info.grid_size.z;
    d.lds_bytes = r->dispatch_info.group_segment_size;
  }
  if (n == 0) {
    free(out);
    return;
  }
  hapiRocprofDeliver(out, n);
}

static void hapiRocprofCodeObject(rocprofiler_callback_tracing_record_t record,
                                  rocprofiler_user_data_t*, void*) {
  if (record.kind != ROCPROFILER_CALLBACK_TRACING_CODE_OBJECT ||
      record.operation != ROCPROFILER_CODE_OBJECT_DEVICE_KERNEL_SYMBOL_REGISTER ||
      record.phase != ROCPROFILER_CALLBACK_PHASE_LOAD)
    return;
  const auto* sym = static_cast<
      const rocprofiler_callback_tracing_code_object_kernel_symbol_register_data_t*>(
      record.payload);
  std::lock_guard<std::mutex> lk(rocprof_symbol_lock);
  // Architectural and accumulation registers share one file per lane
  // (CDNA2/3), so a work-item holds both.
  rocprof_kernel_vgprs[sym->kernel_id] = sym->arch_vgpr_count + sym->accum_vgpr_count;
}

static rocprofiler_status_t hapiRocprofAgentList(rocprofiler_agent_version_t,
                                                 const void** agents, size_t num_agents,
                                                 void*) {
  for (size_t i = 0; i < num_agents; i++) {
    const auto* a = static_cast<const rocprofiler_agent_v0_t*>(agents[i]);
    if (a->type != ROCPROFILER_AGENT_TYPE_GPU) continue;
    // location_id is the PCI bus number and devfn: bus << 8 | device << 3 | function.
    rocprof_gpu_agents.push_back({a->id.handle, a->domain, (a->location_id >> 8) & 0xff,
                                  (a->location_id >> 3) & 0x1f});
  }
  return ROCPROFILER_STATUS_SUCCESS;
}

// Services can be configured only here, inside rocprofiler-sdk's call to the
// tool's initialize function; contexts can be started and stopped later.
static int hapiRocprofToolInit(rocprofiler_client_finalize_t, void*) {
#define ROCPROF_INIT_CALL(call)                                            \
  do {                                                                     \
    rocprofiler_status_t _status = call;                                   \
    if (_status != ROCPROFILER_STATUS_SUCCESS) {                           \
      rocprof_init_failed_call = #call;                                    \
      rocprof_init_status = _status;                                       \
      return -1;                                                           \
    }                                                                      \
  } while (0)
  ROCPROF_INIT_CALL(rocprofiler_query_available_agents(
      ROCPROFILER_AGENT_INFO_VERSION_0, hapiRocprofAgentList, sizeof(rocprofiler_agent_v0_t),
      nullptr));

  ROCPROF_INIT_CALL(rocprofiler_create_context(&rocprof_symbol_ctx));
  rocprofiler_tracing_operation_t symbol_op =
      ROCPROFILER_CODE_OBJECT_DEVICE_KERNEL_SYMBOL_REGISTER;
  ROCPROF_INIT_CALL(rocprofiler_configure_callback_tracing_service(
      rocprof_symbol_ctx, ROCPROFILER_CALLBACK_TRACING_CODE_OBJECT, &symbol_op, 1,
      hapiRocprofCodeObject, nullptr));

  ROCPROF_INIT_CALL(rocprofiler_create_context(&rocprof_dispatch_ctx));
  // Delivered at 7/8 full or at a flush, whichever comes first.
  ROCPROF_INIT_CALL(rocprofiler_create_buffer(
      rocprof_dispatch_ctx, HAPI_ROCPROF_BUFFER_BYTES,
      HAPI_ROCPROF_BUFFER_BYTES - HAPI_ROCPROF_BUFFER_BYTES / 8,
      ROCPROFILER_BUFFER_POLICY_LOSSLESS, hapiRocprofBufferCallback, nullptr,
      &rocprof_buffer));
  ROCPROF_INIT_CALL(rocprofiler_configure_buffer_tracing_service(
      rocprof_dispatch_ctx, ROCPROFILER_BUFFER_TRACING_KERNEL_DISPATCH, nullptr, 0,
      rocprof_buffer));

  // Code objects load at the first HIP call, before any load balancing step.
  ROCPROF_INIT_CALL(rocprofiler_start_context(rocprof_symbol_ctx));
#undef ROCPROF_INIT_CALL
  rocprof_ready.store(true, std::memory_order_release);
  return 0;
}

// At process exit, after rocprofiler-sdk has flushed the buffer.
static void hapiRocprofToolFini(void*) {
  rocprof_ready.store(false, std::memory_order_release);
}

static rocprofiler_tool_configure_result_t* hapiRocprofConfigure(
    uint32_t, const char*, uint32_t, rocprofiler_client_id_t* client_id) {
  client_id->name = "Charm++ hapi (per-object GPU time)";
  static rocprofiler_tool_configure_result_t cfg = {
      sizeof(rocprofiler_tool_configure_result_t), &hapiRocprofToolInit,
      &hapiRocprofToolFini, nullptr};
  return &cfg;
}

void hapiRocprofRegister() {
  if (rocprof_tried) return;
  rocprof_tried = true;
  rocprof_register_status = rocprofiler_force_configure(&hapiRocprofConfigure);
}

bool hapiRocprofTried() { return rocprof_tried; }
bool hapiRocprofRegistered() {
  return rocprof_tried && rocprof_register_status == ROCPROFILER_STATUS_SUCCESS;
}
bool hapiRocprofReady() { return rocprof_ready.load(std::memory_order_acquire); }

// CONFIGURATION_LOCKED means rocprofiler-sdk was configured before
// hapiRocprofRegister ran: an earlier HIP or HSA call in this process (a
// library constructor, the network layer) or another tool.
const char* hapiRocprofFailure() {
  static char text[512];
  if (!rocprof_tried) return "hapiCuptiRegister was not called before ConverseInit";
  if (rocprof_register_status != ROCPROFILER_STATUS_SUCCESS) {
    snprintf(text, sizeof(text), "rocprofiler_force_configure returned %s (%s)%s",
             rocprofiler_get_status_name(rocprof_register_status),
             rocprofiler_get_status_string(rocprof_register_status),
             rocprof_register_status == ROCPROFILER_STATUS_ERROR_CONFIGURATION_LOCKED
                 ? ": rocprofiler-sdk was configured before Charm++ registered, by a HIP "
                   "or HSA call earlier in this process or by another tool"
                 : "");
    return text;
  }
  if (!hapiRocprofReady()) {
    snprintf(text, sizeof(text), "rocprofiler-sdk tool initialization failed at %s: %s",
             rocprof_init_failed_call ? rocprof_init_failed_call : "(not called)",
             rocprofiler_get_status_string(rocprof_init_status));
    return text;
  }
  return nullptr;
}

void hapiRocprofStart() {
  if (hapiRocprofReady()) ROCPROF_SAFE_CALL(rocprofiler_start_context(rocprof_dispatch_ctx));
}

void hapiRocprofStop() {
  if (hapiRocprofReady()) ROCPROF_SAFE_CALL(rocprofiler_stop_context(rocprof_dispatch_ctx));
}

void hapiRocprofFlush() {
  if (hapiRocprofReady()) ROCPROF_SAFE_CALL(rocprofiler_flush_buffer(rocprof_buffer));
}

void hapiRocprofPush(uint64_t value) {
  if (!rocprof_ready.load(std::memory_order_relaxed)) return;
  rocprofiler_user_data_t data;
  data.value = value;
  ROCPROF_SAFE_CALL(rocprofiler_push_external_correlation_id(rocprof_dispatch_ctx,
                                                             hapiRocprofThreadId(), data));
}

void hapiRocprofPop() {
  if (!rocprof_ready.load(std::memory_order_relaxed)) return;
  rocprofiler_user_data_t data;
  ROCPROF_SAFE_CALL(rocprofiler_pop_external_correlation_id(rocprof_dispatch_ctx,
                                                            hapiRocprofThreadId(), &data));
}

const std::vector<HapiRocprofAgent>& hapiRocprofAgents() { return rocprof_gpu_agents; }

uint32_t hapiRocprofKernelVgprs(uint64_t kernel_id) {
  std::lock_guard<std::mutex> lk(rocprof_symbol_lock);
  auto known = rocprof_kernel_vgprs.find(kernel_id);
  return known != rocprof_kernel_vgprs.end() ? known->second : 0;
}

uint64_t hapiRocprofDropped() { return rocprof_dropped.load(std::memory_order_relaxed); }

#endif /* HAPI_ROCPROF_LB */
