#ifndef SSSP_TYPES_H
#define SSSP_TYPES_H

// A tentative distance for a vertex owned by the receiving block. Also
// included by the GPU version's CUDA kernels, which see only the layout.
struct Update {
  long long v;
  long long d;
};

#ifndef __CUDACC__
#include "pup.h"
PUPbytes(Update)
#endif

#endif
