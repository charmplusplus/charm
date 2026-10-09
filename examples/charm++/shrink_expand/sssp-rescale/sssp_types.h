#ifndef SSSP_TYPES_H
#define SSSP_TYPES_H

#include "pup.h"

// A tentative distance for a vertex owned by the receiving block.
struct Update {
  long long v;
  long long d;
};
PUPbytes(Update)

#endif
