// Device half of tests/charm++/cuda/gpuload: a kernel that spins for a given
// time, timed with events around it. Includes hapi_portable.h rather than
// hapi.h so that the same source compiles under nvcc and hipcc.

#include "hapi_portable.h"
#include <stdio.h>
#include <stdlib.h>

#define GPULOAD_CHECK(call)                                                   \
  do {                                                                        \
    hapiError_t _e = (call);                                                  \
    if (_e != hapiSuccess) {                                                  \
      fprintf(stderr, "gpuload: %s failed: %s\n", #call, hapiGetErrorString(_e)); \
      abort();                                                                \
    }                                                                         \
  } while (0)

__device__ __forceinline__ long long gpuloadNow() {
#if defined(__HIP_PLATFORM_AMD__)
  return (long long)wall_clock64();
#else
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));  // nanoseconds
  return (long long)t;
#endif
}

__global__ void gpuloadSpinKernel(long long ticks) {
  const long long t0 = gpuloadNow();
  while (gpuloadNow() - t0 < ticks) {
  }
}

// Device clock ticks in `ns` nanoseconds: the wall clock's rate on HIP, the
// nanosecond global timer on CUDA.
static long long gpuloadTicks(double ns) {
#if defined(__HIP_PLATFORM_AMD__)
  static thread_local int khz = 0;
  if (khz == 0) {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess ||
        hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev) != hipSuccess ||
        khz <= 0)
      khz = 100000;  // 100 MHz, the MI200 series' wall clock
  }
  return (long long)(ns * khz / 1.0e6);
#else
  return (long long)ns;
#endif
}

// Spins for `ns` nanoseconds on `stream`, waits for it, and returns the time
// between events recorded just before and after it, in milliseconds.
float gpuloadSpin(hapiStream_t stream, hapiEvent_t start, hapiEvent_t stop, double ns) {
  GPULOAD_CHECK(hapiEventRecord(start, stream));
  gpuloadSpinKernel<<<1, 64, 0, stream>>>(gpuloadTicks(ns));
  GPULOAD_CHECK(hapiPeekAtLastError());
  GPULOAD_CHECK(hapiEventRecord(stop, stream));
  GPULOAD_CHECK(hapiStreamSynchronize(stream));
  float ms = 0.0f;
  GPULOAD_CHECK(hapiEventElapsedTime(&ms, start, stop));
  return ms;
}

// Launches the same kernel without waiting for it.
void gpuloadLaunch(hapiStream_t stream, double ns) {
  gpuloadSpinKernel<<<1, 64, 0, stream>>>(gpuloadTicks(ns));
  GPULOAD_CHECK(hapiPeekAtLastError());
}

void gpuloadSync(hapiStream_t stream) { GPULOAD_CHECK(hapiStreamSynchronize(stream)); }
