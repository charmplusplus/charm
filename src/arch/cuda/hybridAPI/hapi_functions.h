/*
 * This file is separate from hapi.h because the Hybrid API is included as part
 * of AMPI's extensions to the MPI standard, and certain global variable
 * privatization methods require the AMPI API to be exposed as function pointers
 * through a shim and loader mechanism that needs to list the entire set of
 * provided functions at multiple points in its implementation.
 *
 * See src/libs/ck-libs/ampi/ampi_functions.h for mandatory procedures.
 *
 * For ease of reading: AMPI_CUSTOM_FUNC(ReturnType, FunctionName, Parameters...)
 */

/******************** DEPRECATED ********************/
// Create a hapiWorkRequest object for the user. The runtime manages the associated
// memory, so the user only needs to set it up properly.
/* Self-sufficient for any includer (AMPI pulls this in with only
 * cuda_runtime.h in scope): the hapi* type macros live here. */
#include "hapi_portable.h"

AMPI_CUSTOM_FUNC(hapiWorkRequest*, hapiCreateWorkRequest, void)

/******************** DEPRECATED ********************/
// Add a work request into the "queue". Currently all specified data transfers
// and kernel execution are directly put into a CUDA stream.
AMPI_CUSTOM_FUNC(void, hapiEnqueue, hapiWorkRequest* wr)

/******************** DEPRECATED ********************/
// Set the callback of a work request
AMPI_CUSTOM_FUNC(void, hapiWorkRequestSetCallback, hapiWorkRequest* wr, void*)

// The runtime queries the compute capability of the device, and creates as
// many streams as the maximum number of concurrent kernels.
AMPI_CUSTOM_FUNC(int, hapiCreateStreams, void)

// Get a CUDA stream that was created by the runtime. Current scheme is to
// hand out streams in a round-robin fashion.
AMPI_CUSTOM_FUNC(hapiStream_t, hapiGetStream, void)

// Add a Charm++ callback function to be invoked after the previous operation
// in the stream completes. This call should be placed after data transfers or
// a kernel invocation.
AMPI_CUSTOM_FUNC(void, hapiAddCallback, hapiStream_t, void*, void*)

// Thin wrappers for memory related CUDA API calls.
// AMPI_CUSTOM_FUNC(cudaError_t, hapiMalloc, void**, size_t)
// AMPI_CUSTOM_FUNC(cudaError_t, hapiFree, void*)
// AMPI_CUSTOM_FUNC(cudaError_t, hapiMallocHost, void**, size_t)
// AMPI_CUSTOM_FUNC(cudaError_t, hapiFreeHost, void*)
// AMPI_CUSTOM_FUNC(cudaError_t, hapiMemcpyAsync, void*, const void*, size_t, enum cudaMemcpyKind, cudaStream_t)
// AMPI_CUSTOM_FUNC(cudaError_t, hapiMemcpy2DAsync, void*, size_t, const void*, size_t, size_t, size_t, enum cudaMemcpyKind, cudaStream_t)

// Explicit memory allocations using pinned memory pool.
AMPI_CUSTOM_FUNC(hapiError_t, hapiPoolMalloc, void**, size_t)
AMPI_CUSTOM_FUNC(hapiError_t, hapiPoolFree, void*)

// Provides support for detecting errors with CUDA API calls.
AMPI_CUSTOM_FUNC(void, hapiErrorDie, hapiError_t, const char*, const char*, int)

// The GPU this PE is mapped to, as (physical node id << 32 | its index among
// the devices this process can see). Under +gpumap none: the device current
// on the calling PE's thread.
AMPI_CUSTOM_FUNC(uint64_t, hapiMyDevice, void)
// The same GPU named the same way in every process that uses it, however the
// process was bound to it: (physical node id << 32 | a 32-bit hash of the
// device's UUID). A MIG instance has a UUID of its own. The balancers group
// PEs into devices by it.
AMPI_CUSTOM_FUNC(uint64_t, hapiMyDeviceKey, void)
// SM count of that device, or 0 if it has not been queried yet. A GPU-aware
// balancer needs it to compare devices of different sizes.
AMPI_CUSTOM_FUNC(int, hapiMyDeviceTotalSMs, void)

#ifdef HAPI_INSTRUMENT_WRS
AMPI_CUSTOM_FUNC(void, hapiInitInstrument, int n_chares, char n_types)
AMPI_CUSTOM_FUNC(hapiRequestTimeInfo*, hapiQueryInstrument, int chare, char type, char phase)
#endif
