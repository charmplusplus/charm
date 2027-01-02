// The device calls of tests/charm++/cuda/persistent (rdshim.h), with CUDA or
// HIP: nvcc, or hipcc with -D__HIP_PLATFORM_AMD__.
#include "rdshim.h"
#include <stdio.h>
#include <stdlib.h>
#include <vector>

#if defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>
#define RD(x) hip##x
#define RDStream hipStream_t
#else
#include <cuda_runtime.h>
#define RD(x) cuda##x
#define RDStream cudaStream_t
#endif

static void rdDie(const char* what, int err) {
  fprintf(stderr, "rdshim: %s failed: %s\n", what, RD(GetErrorString)((RD(Error_t))err));
  abort();
}
#define RDCHECK(call)                                    \
  do {                                                   \
    RD(Error_t) e_ = (call);                             \
    if (e_ != RD(Success)) rdDie(#call, (int)e_);        \
  } while (0)

__global__ void rdFillKernel(uint8_t* p, size_t n, int region, int round, int piece, size_t from) {
  for (size_t j = blockIdx.x * (size_t)blockDim.x + threadIdx.x; j < n; j += (size_t)gridDim.x * blockDim.x)
    p[j] = rdPat(region, round, piece, from + j);
}

__global__ void rdCheckKernel(const uint8_t* p, size_t from, size_t to, int region, int round, int piece,
                              unsigned long long* bad, unsigned long long* first) {
  for (size_t k = from + blockIdx.x * (size_t)blockDim.x + threadIdx.x; k < to;
       k += (size_t)gridDim.x * blockDim.x)
    if (p[k] != rdPat(region, round, piece, k)) {
      atomicAdd(bad, 1ull);
      atomicMin(first, (unsigned long long)k);
    }
}

static int rdBlocks(size_t n) {
  size_t b = (n + 255) / 256;
  return (int)(b < 4096 ? (b > 0 ? b : 1) : 4096);
}

extern "C" {

int rdDeviceCount(void) {
  int n = 0;
  if (RD(GetDeviceCount)(&n) != RD(Success)) {
    (void)RD(GetLastError)();
    return 0;
  }
  return n;
}

int rdCurrentDevice(void) {
  int d = 0;
  RDCHECK(RD(GetDevice)(&d));
  return d;
}

int rdCanAccessPeer(int dev, int peer) {
  if (dev == peer) return 1;
  int can = 0;
  RDCHECK(RD(DeviceCanAccessPeer)(&can, dev, peer));
  return can;
}

void* rdMalloc(size_t n, int dev) {
  int prev = rdCurrentDevice();
  void* p = nullptr;
  RDCHECK(RD(SetDevice)(dev));
  if (RD(Malloc)(&p, n) != RD(Success)) {
    (void)RD(GetLastError)();
    p = nullptr;
  }
  RDCHECK(RD(SetDevice)(prev));
  return p;
}

void rdFree(void* p) {
  if (p != nullptr) RDCHECK(RD(Free)(p));
}

void* rdStream(void) {
  static thread_local RDStream s = nullptr;
  if (s == nullptr) RDCHECK(RD(StreamCreateWithFlags)(&s, RD(StreamNonBlocking)));
  return (void*)s;
}

void rdSync(void* stream) { RDCHECK(RD(StreamSynchronize)((RDStream)stream)); }

void rdFill(void* p, size_t n, int region, int round, int piece, size_t from, void* stream) {
  if (n == 0) return;
  rdFillKernel<<<rdBlocks(n), 256, 0, (RDStream)stream>>>((uint8_t*)p, n, region, round, piece, from);
  RDCHECK(RD(GetLastError)());
}

void rdClear(void* p, size_t n, void* stream) {
  if (n > 0) RDCHECK(RD(MemsetAsync)(p, 0, n, (RDStream)stream));
}

void rdCopyToHost(void* dst, const void* p, size_t n) {
  if (n > 0) RDCHECK(RD(Memcpy)(dst, p, n, RD(MemcpyDefault)));
}

// One stream and one result buffer per device and PE thread, kept.
struct RdCheckState {
  RDStream stream = nullptr;
  unsigned long long* dev = nullptr;   // bad, first
  unsigned long long* host = nullptr;  // pinned
};

unsigned long long rdCheck(const void* p, size_t from, size_t to, int region, int round, int piece, int dev,
                           long long* first, int* got) {
  static thread_local std::vector<RdCheckState> states;
  const int prev = rdCurrentDevice();
  if (prev != dev) RDCHECK(RD(SetDevice)(dev));
  if ((int)states.size() <= dev) states.resize(dev + 1);
  RdCheckState& st = states[dev];
  if (st.stream == nullptr) {
    RDCHECK(RD(StreamCreateWithFlags)(&st.stream, RD(StreamNonBlocking)));
    RDCHECK(RD(Malloc)((void**)&st.dev, 2 * sizeof(unsigned long long)));
#if defined(__HIP_PLATFORM_AMD__)
    RDCHECK(hipHostMalloc((void**)&st.host, 2 * sizeof(unsigned long long), hipHostMallocDefault));
#else
    RDCHECK(cudaMallocHost((void**)&st.host, 2 * sizeof(unsigned long long)));
#endif
  }
  const unsigned long long init[2] = {0ull, ~0ull};
  st.host[0] = init[0];
  st.host[1] = init[1];
  RDCHECK(RD(MemcpyAsync)(st.dev, st.host, sizeof(init), RD(MemcpyHostToDevice), st.stream));
  if (to > from)
    rdCheckKernel<<<rdBlocks(to - from), 256, 0, st.stream>>>((const uint8_t*)p, from, to, region, round, piece,
                                                              st.dev, st.dev + 1);
  RDCHECK(RD(GetLastError)());
  RDCHECK(RD(MemcpyAsync)(st.host, st.dev, sizeof(init), RD(MemcpyDeviceToHost), st.stream));
  RDCHECK(RD(StreamSynchronize)(st.stream));
  const unsigned long long bad = st.host[0];
  *first = -1;
  *got = -1;
  if (bad > 0) {
    *first = (long long)st.host[1];
    uint8_t b = 0;
    RDCHECK(RD(Memcpy)(&b, (const uint8_t*)p + st.host[1], 1, RD(MemcpyDeviceToHost)));
    *got = b;
  }
  if (prev != dev) RDCHECK(RD(SetDevice)(prev));
  return bad;
}

}  // extern "C"
