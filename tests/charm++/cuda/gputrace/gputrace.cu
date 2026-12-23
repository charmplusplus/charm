#include <cuda_runtime.h>

// Runs until the host has stored at least turn in *gate (pinned host memory).
__global__ void gatedKernel(const volatile int* gate, int turn) {
  while (*gate < turn) {}
}

void launchGated(const int* gate, int turn, cudaStream_t stream) {
  gatedKernel<<<1, 1, 0, stream>>>(gate, turn);
}
