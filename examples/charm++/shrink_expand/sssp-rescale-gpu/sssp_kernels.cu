// Kernels for one block of the GPU SSSP. Relaxation is a frontier-based,
// label-correcting sweep: a thread per frontier vertex relaxes its out-edges,
// lowering local distances with atomicMin and queueing each vertex it improves
// at most once (flag), and writing improvements for other blocks' vertices to
// an output buffer the host sends on.
//
// Queueing is safe against a concurrent improvement: the improver lowers the
// distance, fences, then sets the flag; the relaxing thread clears the flag,
// fences, then reads the distance. Either the improver sees the flag clear and
// queues the vertex again, or the relaxing thread reads the improved distance.

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <cuda_runtime.h>

#include "sssp_gpu.h"

#define CK(call)                                                             \
  do {                                                                       \
    cudaError_t e_ = (call);                                                 \
    if (e_ != cudaSuccess) {                                                 \
      fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_),    \
              __FILE__, __LINE__);                                           \
      abort();                                                               \
    }                                                                        \
  } while (0)

static const long long INF_DEV = LLONG_MAX / 4;
static const int THREADS = 256;

static cudaStream_t streamOf(GpuBlock &g) { return (cudaStream_t)g.stream; }
static int blocksFor(long long n) { return (int)((n + THREADS - 1) / THREADS); }

__device__ static long long loadDist(long long *p) {
  // An atomic read: the value another thread lowered with atomicMin, not a
  // stale cached copy.
  return (long long)atomicAdd((unsigned long long *)p, 0ULL);
}

__device__ static void lowerAndQueue(long long *dist, int *flag, int *queue,
                                     unsigned long long *size, long long i,
                                     long long d) {
  if (atomicMin(&dist[i], d) > d) {
    __threadfence();
    if (atomicExch(&flag[i], 1) == 0)
      queue[atomicAdd(size, 1ULL)] = (int)i;
  }
}

__global__ void resetKernel(long long *dist, int *flag, long long n) {
  long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  if (i < n) {
    dist[i] = INF_DEV;
    flag[i] = 0;
  }
}

__global__ void applyKernel(const Update *in, long long m, long long vbegin,
                            long long *dist, int *flag, int *front,
                            unsigned long long *counts) {
  long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  if (t < m) lowerAndQueue(dist, flag, front, &counts[0], in[t].v - vbegin, in[t].d);
}

__global__ void relaxKernel(const int *front, int fs, const long long *off,
                            const unsigned *dst, const unsigned short *wt,
                            long long *dist, int *flag, int *next, Update *out,
                            long long vbegin, long long vend,
                            unsigned long long *counts) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= fs) return;
  const int v = front[t];
  atomicExch(&flag[v], 0);  // a later improvement queues v again
  __threadfence();
  const long long d = loadDist(&dist[v]);
  const long long e0 = off[v], e1 = off[v + 1];
  for (long long e = e0; e < e1; e++) {
    const long long u = dst[e];
    const long long nd = d + wt[e];
    if (u >= vbegin && u < vend) {
      lowerAndQueue(dist, flag, next, &counts[0], u - vbegin, nd);
    } else {
      const unsigned long long k = atomicAdd(&counts[1], 1ULL);
      out[k].v = u;
      out[k].d = nd;
    }
  }
  atomicAdd(&counts[2], (unsigned long long)(e1 - e0));
}

void gpuAlloc(GpuBlock &g) {
  cudaStream_t s;
  CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  g.stream = s;
  const long long n = g.n > 0 ? g.n : 1, e = g.edges > 0 ? g.edges : 1;
  CK(cudaMalloc(&g.off, (n + 1) * sizeof(long long)));
  CK(cudaMalloc(&g.dst, e * sizeof(unsigned)));
  CK(cudaMalloc(&g.wt, e * sizeof(unsigned short)));
  CK(cudaMalloc(&g.dist, n * sizeof(long long)));
  CK(cudaMalloc(&g.front, n * sizeof(int)));
  CK(cudaMalloc(&g.next, n * sizeof(int)));
  CK(cudaMalloc(&g.flag, n * sizeof(int)));
  CK(cudaMalloc(&g.out, e * sizeof(Update)));
  CK(cudaMalloc(&g.counts, 3 * sizeof(unsigned long long)));
  g.in = nullptr;
  g.inCap = 0;
}

void gpuFree(GpuBlock &g) {
  if (!g.stream) return;
  CK(cudaStreamSynchronize(streamOf(g)));
  cudaFree(g.off);
  cudaFree(g.dst);
  cudaFree(g.wt);
  cudaFree(g.dist);
  cudaFree(g.front);
  cudaFree(g.next);
  cudaFree(g.flag);
  cudaFree(g.out);
  cudaFree(g.in);
  cudaFree(g.counts);
  cudaStreamDestroy(streamOf(g));
  g = GpuBlock();
}

void gpuUploadGraph(GpuBlock &g, const long long *off, const unsigned *dst,
                    const unsigned short *wt) {
  cudaStream_t s = streamOf(g);
  CK(cudaMemcpyAsync(g.off, off, (g.n + 1) * sizeof(long long),
                     cudaMemcpyHostToDevice, s));
  if (g.edges > 0) {
    CK(cudaMemcpyAsync(g.dst, dst, g.edges * sizeof(unsigned),
                       cudaMemcpyHostToDevice, s));
    CK(cudaMemcpyAsync(g.wt, wt, g.edges * sizeof(unsigned short),
                       cudaMemcpyHostToDevice, s));
  }
  CK(cudaStreamSynchronize(s));
}

void gpuResetDist(GpuBlock &g) {
  cudaStream_t s = streamOf(g);
  if (g.n > 0) resetKernel<<<blocksFor(g.n), THREADS, 0, s>>>(g.dist, g.flag, g.n);
  CK(cudaGetLastError());
  CK(cudaStreamSynchronize(s));
}

int gpuApply(GpuBlock &g, const Update *in, long long m, long long vbegin,
             int front) {
  if (m <= 0) return front;
  cudaStream_t s = streamOf(g);
  if (m > g.inCap) {
    CK(cudaStreamSynchronize(s));
    cudaFree(g.in);
    CK(cudaMalloc(&g.in, m * sizeof(Update)));
    g.inCap = m;
  }
  unsigned long long size = (unsigned long long)front;
  CK(cudaMemcpyAsync(g.in, in, m * sizeof(Update), cudaMemcpyHostToDevice, s));
  CK(cudaMemcpyAsync(g.counts, &size, sizeof(size), cudaMemcpyHostToDevice, s));
  applyKernel<<<blocksFor(m), THREADS, 0, s>>>(g.in, m, vbegin, g.dist, g.flag,
                                               g.front, g.counts);
  CK(cudaGetLastError());
  CK(cudaMemcpyAsync(&size, g.counts, sizeof(size), cudaMemcpyDeviceToHost, s));
  CK(cudaStreamSynchronize(s));
  return (int)size;
}

int gpuRelaxRound(GpuBlock &g, int front, long long vbegin, long long vend,
                  Update *hostOut, long long *nOut, unsigned long long *relax) {
  cudaStream_t s = streamOf(g);
  unsigned long long c[3] = {0, 0, 0};
  CK(cudaMemsetAsync(g.counts, 0, sizeof(c), s));
  if (front > 0)
    relaxKernel<<<blocksFor(front), THREADS, 0, s>>>(
        g.front, front, g.off, g.dst, g.wt, g.dist, g.flag, g.next, g.out,
        vbegin, vend, g.counts);
  CK(cudaGetLastError());
  CK(cudaMemcpyAsync(c, g.counts, sizeof(c), cudaMemcpyDeviceToHost, s));
  CK(cudaStreamSynchronize(s));
  if (c[1] > 0) {
    CK(cudaMemcpyAsync(hostOut, g.out, c[1] * sizeof(Update),
                       cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));
  }
  std::swap(g.front, g.next);
  *nOut = (long long)c[1];
  *relax += c[2];
  return (int)c[0];
}

void gpuGetDist(GpuBlock &g, long long *host) {
  cudaStream_t s = streamOf(g);
  if (g.n > 0)
    CK(cudaMemcpyAsync(host, g.dist, g.n * sizeof(long long),
                       cudaMemcpyDeviceToHost, s));
  CK(cudaStreamSynchronize(s));
}
