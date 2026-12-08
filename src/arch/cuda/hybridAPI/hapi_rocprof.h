#ifndef __HAPI_ROCPROF_H_
#define __HAPI_ROCPROF_H_

// HAPI's calls into rocprofiler-sdk (HIP builds with HAPI_ROCPROF_LB), for the
// per-object device time of hapi_impl.cpp; see doc/internals/gpu-device-time.md.
// They live in hapi_rocprof.cpp because rocprofiler-sdk's HIP API argument
// structs have members named both hipMemcpy and hipMemcpy_spt, which do not
// compile under hapi_impl.cpp's HIP_API_PER_THREAD_DEFAULT_STREAM. Plain types
// only, so that neither file needs the other's headers.

#include <stddef.h>
#include <stdint.h>
#include <vector>

// The fields of one kernel-dispatch record that the load build needs, copied
// out of rocprofiler-sdk's buffer, whose records are valid only during the
// buffer callback.
struct HapiDispatchRecord {
  uint64_t start_ns, end_ns;
  uint64_t agent;      // rocprofiler_agent_id_t::handle
  uint64_t kernel_id;
  uint64_t external;   // the pushed value: object token + 1, 0 for no object
  uint32_t workgroup[3];
  uint32_t grid[3];    // in work-items, as in the AQL packet
  uint32_t lds_bytes;  // group segment per work-group, static and dynamic
};

// A GPU agent with its PCI address, which is how hapi maps an agent to a HIP
// device ordinal (the agent's own numbering ignores HIP_VISIBLE_DEVICES and
// ROCR_VISIBLE_DEVICES).
struct HapiRocprofAgent {
  uint64_t handle;
  uint32_t domain, bus, device;
};

// rocprofiler_force_configure, once; call before any HIP or HSA call.
void hapiRocprofRegister();
// Whether hapiRocprofRegister ran, and its outcome.
bool hapiRocprofTried();
bool hapiRocprofRegistered();
// Tool initialization completed and the tool is not finalized.
bool hapiRocprofReady();
// For a warning: what failed, as text, or nullptr when nothing did.
const char* hapiRocprofFailure();

void hapiRocprofStart();  // start the kernel-dispatch context
void hapiRocprofStop();
void hapiRocprofFlush();  // deliver what the buffer holds
// Push or pop the calling thread's external correlation id.
void hapiRocprofPush(uint64_t value);
void hapiRocprofPop();

const std::vector<HapiRocprofAgent>& hapiRocprofAgents();
// Architectural plus accumulation VGPRs per work-item of a kernel, 0 if unknown.
uint32_t hapiRocprofKernelVgprs(uint64_t kernel_id);
// Records the buffer discarded.
uint64_t hapiRocprofDropped();

// Defined in hapi_impl.cpp: takes a malloc'd array of n records, which the
// buffer callback hands over on rocprofiler-sdk's thread.
void hapiRocprofDeliver(HapiDispatchRecord* records, size_t n);

#endif
