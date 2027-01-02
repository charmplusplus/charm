// The device calls of tests/charm++/cuda/persistent (rdshim.h) over
// reconverse's mock device operations (GPU=mock, a build without CUDA or
// HIP): device memory is host memory on two devices, each PE's device is its
// rank modulo 2 (the tests' initproc sets it), the "kernels" are loops, and a
// stream is any pointer.
#include "rdshim.h"
#include "conv-region.h"
#include "converse.h"
#include <cstring>

extern "C" {

int rdDeviceCount(void) { return CmiDeviceOpsMock()->numDevices(); }
int rdCurrentDevice(void) { return CmiMyRank() % 2; }
int rdCanAccessPeer(int, int) { return 1; }
void* rdMalloc(size_t n, int dev) { return CmiDeviceOpsMock()->allocDevice(n, dev); }
void rdFree(void* p) {
  if (p != nullptr) CmiDeviceOpsMock()->freeDevice(p);
}
void* rdStream(void) {
  static thread_local char s;
  return &s;
}
void rdSync(void*) {}
void rdFill(void* p, size_t n, int region, int round, int piece, size_t from, void*) {
  for (size_t j = 0; j < n; j++) ((uint8_t*)p)[j] = rdPat(region, round, piece, from + j);
}
void rdClear(void* p, size_t n, void*) { memset(p, 0, n); }
void rdCopyToHost(void* dst, const void* p, size_t n) { memcpy(dst, p, n); }
unsigned long long rdCheck(const void* p, size_t from, size_t to, int region, int round, int piece, int,
                           long long* first, int* got) {
  unsigned long long bad = 0;
  *first = -1;
  *got = -1;
  for (size_t k = from; k < to; k++)
    if (((const uint8_t*)p)[k] != rdPat(region, round, piece, k) && bad++ == 0) {
      *first = (long long)k;
      *got = ((const uint8_t*)p)[k];
    }
  return bad;
}

}  // extern "C"
