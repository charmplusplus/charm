#ifndef SSSP_GPU_H
#define SSSP_GPU_H

#include "sssp_types.h"

// The device-resident half of one block: its CSR, distances, and frontier.
// Every pointer is device memory. The interface below is synchronous: each
// call has finished on the GPU when it returns, so no GPU work is ever in
// flight between entry methods -- in particular, never at a rescale cut.
struct GpuBlock {
  long long n = 0;              // local vertices
  long long edges = 0;          // their out-edges
  long long *off = nullptr;     // n + 1 CSR offsets
  unsigned *dst = nullptr;      // edges: destination vertex (global id)
  unsigned short *wt = nullptr; // edges: weight
  long long *dist = nullptr;    // n: tentative distance
  int *front = nullptr;         // n: vertices (local index) to relax next
  int *next = nullptr;          // n: the frontier being built
  int *flag = nullptr;          // n: 1 while a vertex is queued in a frontier
  Update *out = nullptr;        // edges: improvements for other blocks
  Update *in = nullptr;         // incoming updates being applied
  long long inCap = 0;
  unsigned long long *counts = nullptr;  // next size, out size, relaxations
  void *stream = nullptr;
};

void gpuAlloc(GpuBlock &g);
void gpuFree(GpuBlock &g);
void gpuUploadGraph(GpuBlock &g, const long long *off, const unsigned *dst,
                    const unsigned short *wt);
void gpuResetDist(GpuBlock &g);
// Apply m incoming updates. Vertices they improve join the frontier, which
// holds `front` entries now; returns its new size.
int gpuApply(GpuBlock &g, const Update *in, long long m, long long vbegin,
             int front);
// One relaxation round over the frontier. Improvements to this block's
// vertices form the next frontier (returned size); improvements to other
// blocks' vertices are copied to hostOut (capacity g.edges), *nOut of them.
// *relax accumulates the edges examined.
int gpuRelaxRound(GpuBlock &g, int front, long long vbegin, long long vend,
                  Update *hostOut, long long *nOut, unsigned long long *relax);
void gpuGetDist(GpuBlock &g, long long *host);

#endif
