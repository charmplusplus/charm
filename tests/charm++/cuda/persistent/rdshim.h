/* tests/charm++/cuda/persistent: the device calls the tests make, as plain C
 * functions. rdshim.cu implements them with CUDA or HIP (nvcc or hipcc);
 * rdshim_mock.C implements them over reconverse's mock device operations, so
 * that the tests' logic also runs in a build without CUDA or HIP (GPU=mock in
 * the Makefile; device memory is then host memory on two devices). The test
 * programs themselves are compiled by charmc. */
#ifndef RDSHIM_H
#define RDSHIM_H

#include <stddef.h>
#include <stdint.h>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define RD_HD __host__ __device__
#else
#define RD_HD
#endif

/* Byte k of piece `piece` of region `region` in round `round`: what an origin
 * writes there, and what the checks expect. */
static inline RD_HD uint8_t rdPat(int region, int round, int piece, size_t k) {
  return (uint8_t)(region * 101 + round * 31 + piece * 7 + k + (k >> 8) * 3);
}

#ifdef __cplusplus
extern "C" {
#endif

/* The devices the calling process sees, and the calling PE's current device
 * (the one HAPI made current). */
int rdDeviceCount(void);
int rdCurrentDevice(void);
/* Whether device dev can access device peer's memory directly. */
int rdCanAccessPeer(int dev, int peer);
/* n bytes of device memory on device dev (the vendor's allocator), or NULL. */
void* rdMalloc(size_t n, int dev);
void rdFree(void* p);
/* The calling PE's stream on its current device: made at the first call and
 * kept until exit (a stream with device copies must outlive the PE's next
 * scheduler iteration). */
void* rdStream(void);
void rdSync(void* stream);
/* Queues on stream a kernel that writes rdPat(region, round, piece, k) into
 * p[k - from] for k in [from, from + n); p is device memory. */
void rdFill(void* p, size_t n, int region, int round, int piece, size_t from, void* stream);
/* Queues on stream a kernel that zeroes n bytes of device memory. */
void rdClear(void* p, size_t n, void* stream);
/* Copies n bytes of device memory at p (of any device) into host memory at
 * dst, and waits for the copy. */
void rdCopyToHost(void* dst, const void* p, size_t n);
/* A kernel on device dev that checks bytes [from, to) of a piece at p
 * (device memory of dev, p pointing at the piece's first byte) against
 * rdPat(region, round, piece, k), and waits for it. Returns the number of
 * mismatches; for the first one, *first is its offset k and *got its value. */
unsigned long long rdCheck(const void* p, size_t from, size_t to, int region, int round, int piece, int dev,
                           long long* first, int* got);

#ifdef __cplusplus
}
#endif

#endif
