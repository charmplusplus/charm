// mallopt reaches the allocator that serves the program's allocations, with
// or without a memory module. Under -memory isomalloc, allocations outside a
// thread's heap (here, the main chare's) come from the OS allocator, so a
// mallopt setting must change what that allocator does, and a value it
// refuses must come back as 0.
#include "memory_mallopt.decl.h"
#include <stdio.h>
#include <stdlib.h>

#if defined(__GLIBC__)
#include <malloc.h>

// With M_PERTURB set to v, glibc fills each block it allocates outside its
// per-thread cache (here, 64 KB) with v ^ 0xff.
static bool blockIsPerturbed(unsigned char v)
{
  const size_t n = 64 << 10;
  unsigned char *p = (unsigned char *)malloc(n);
  bool all = true;
  for (size_t i = 0; i < n && all; i++)
    all = p[i] == (unsigned char)(v ^ 0xff);
  free(p);
  return all;
}
#endif

class Main : public CBase_Main {
public:
  Main(CkArgMsg *m)
  {
    delete m;
    int errors = 0;
#if defined(__GLIBC__)
    // glibc refuses an mmap threshold above its maximum (32 MB on 64-bit).
    if (mallopt(M_MMAP_THRESHOLD, 1 << 30) != 0) {
      CkPrintf("FAIL: mallopt accepted an mmap threshold of 1 GB\n");
      errors++;
    }
    if (mallopt(M_PERTURB, 0x5a) != 1) {
      CkPrintf("FAIL: mallopt refused M_PERTURB\n");
      errors++;
    } else if (!blockIsPerturbed(0x5a)) {
      CkPrintf("FAIL: M_PERTURB set, but a new block is not filled\n");
      errors++;
    }
    mallopt(M_PERTURB, 0);
    CkPrintf("memory_mallopt: %s\n", errors ? "FAILED" : "passed");
#else
    CkPrintf("memory_mallopt: not glibc, skipped\n");
#endif
    if (errors)
      CkAbort("memory_mallopt failed");
    CkExit();
  }
};

#include "memory_mallopt.def.h"
