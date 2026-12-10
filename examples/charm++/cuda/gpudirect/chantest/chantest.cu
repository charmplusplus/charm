#include "hapi.h"

#define BLOCK_SIZE 256

__global__ void fillKernel(double* data, int count, double val) {
  int ti = blockDim.x * blockIdx.x + threadIdx.x;

  if (ti < count) {
    data[ti] = val;
  }
}

void invokeFillKernel(double* data, int count, double val, hapiStream_t stream) {
  dim3 block_dim(BLOCK_SIZE);
  dim3 grid_dim((count + block_dim.x - 1) / block_dim.x);

  fillKernel<<<grid_dim, block_dim, 0, stream>>>(data, count, val);

  hapiCheck(hapiPeekAtLastError());
}

// -b: each thread spins spin_cycles clock cycles (about 10 ms at 1.4-2 GHz),
// then writes val, so a copy that does not wait for this kernel reads the
// buffer's previous contents.
__global__ void delayFillKernel(double* data, int count, double val, long long spin_cycles) {
  const long long start = clock64();
  while (clock64() - start < spin_cycles) {}
  int ti = blockDim.x * blockIdx.x + threadIdx.x;

  if (ti < count) {
    data[ti] = val;
  }
}

void invokeDelayFillKernel(double* data, int count, double val, hapiStream_t stream) {
  dim3 block_dim(BLOCK_SIZE);
  dim3 grid_dim((count + block_dim.x - 1) / block_dim.x);

  delayFillKernel<<<grid_dim, block_dim, 0, stream>>>(data, count, val, 20000000LL);

  hapiCheck(hapiPeekAtLastError());
}
