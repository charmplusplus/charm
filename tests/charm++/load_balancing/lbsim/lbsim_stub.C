// The runtime, as much of it as DiffusionLB's decision code touches, so that
// lbsim runs without the Charm++ runtime: printing (the cost-table loader),
// one PE per node (tier resolution), and the pup size codec (an object's
// migration size in LDObjData). The size codec is a copy of the runtime's own
// (src/util/pup_c.C).

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "DiffusionCostModel.h"

// The per-PE user-data layout LDObjData's constructor sizes its slot vector
// from (lbdb.h). LBManager declares and initialises it in the runtime.
#if CMK_LB_USER_DATA
CkpvDeclare(LBUserDataLayout, lbobjdatalayout);
void lbsimInitUserDataLayout()
{
  static LBUserDataLayout layout;
  CMK_TAG(Cpv_, lbobjdatalayout) = &layout;
}
#else
void lbsimInitUserDataLayout() {}
#endif

// ---- printing (CkPrintf is CmiPrintf) ---------------------------------------

int CmiPrintf(const char* format, ...)
{
  va_list ap;
  va_start(ap, format);
  const int r = vprintf(format, ap);
  va_end(ap);
  fflush(stdout);
  return r;
}

void CmiAbort(const char* format, ...)
{
  va_list ap;
  va_start(ap, format);
  vfprintf(stderr, format, ap);
  va_end(ap);
  fputc('\n', stderr);
  fflush(stderr);
  exit(1);
}

// ---- one PE, one node ----------------------------------------------------

int CmiMyPe() { return 0; }
int CmiNumPes() { return 1; }
int CmiNodeOf(int pe) { return pe; }
int CmiPhysicalNodeID(int) { return 0; }
int CmiPhysicalRank(int pe) { return pe; }
int CmiPeOnSamePhysicalNode(int, int) { return 1; }
int CmiNumPesOnPhysicalNode(int) { return 1; }

// ---- pup size codec (src/util/pup_c.C) -----------------------------------

#define SIZE_APPROX_BITS 13

CMK_TYPEDEF_UINT2 pup_encodeSize(size_t s)
{
  CmiUInt2 power = 0;
  while (s > (1UL << SIZE_APPROX_BITS) - 1)
  {
    power++;
    if (s & (1UL << 6)) s += (1UL << 7);
    s >>= 8;
  }
  return (power << SIZE_APPROX_BITS) | s;
}

size_t pup_decodeSize(CMK_TYPEDEF_UINT2 a)
{
  const CmiUInt2 power = a >> SIZE_APPROX_BITS;
  const size_t factor = 1UL << (8 * power);
  const size_t base = a & ((1UL << SIZE_APPROX_BITS) - 1);
  return base * factor;
}
