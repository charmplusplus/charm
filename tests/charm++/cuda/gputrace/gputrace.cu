#include <cuda_runtime.h>

// Runs for about ns nanoseconds, by the clock of a GPU of about 2 GHz.
__global__ void spinKernel(long long ns) {
  volatile long long now = 0;
  const long long start = clock64(), ticks = ns * 2;
  while (now < ticks) now = clock64() - start;
}

void launchSpin(long long ns, cudaStream_t stream) {
  spinKernel<<<1, 1, 0, stream>>>(ns);
}
