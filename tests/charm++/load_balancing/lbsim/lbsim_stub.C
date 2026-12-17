// The runtime, as much of it as the decision code touches, so that lbsim runs
// without the Charm++ runtime: printing and aborting, one PE per node, the
// pup size codec, the LB argument block, and the comm hash of LDStats.
// Copied from Aditya Bhosale's lbsim_stub.C (lb-strategies); the hash and the
// size codec are copies of the runtime's own (BaseLB.C, pup_c.C).

#include <cstdarg>
#include <time.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "BaseLB.h"
#include "DiffusionLoad.h"
#include "LBManager.h"

// ---- globals the module would define -------------------------------------

CkLBArgs _lb_args;
int _lb_version = LB_FORMAT_VERSION;

// The per-PE user-data layout LDObjData's constructor sizes its slot vector
// from (lbdb.h). LBManager declares and initialises it in the runtime; a
// per-PE variable is a thread-local pointer here, so it is pointed at one
// empty layout before anything constructs an LDObjData (lbsimParseArgs).
#if CMK_LB_USER_DATA
CkpvDeclare(LBUserDataLayout, lbobjdatalayout);
#endif

// DiffusionLB.C defines these for the chare; here the simulator sets them.
int diffusionLoadDimDevice = -1;
thread_local int diffusionNodeDeviceBound = 0;
int diffusionPpn = 1;
int _lb_groupDimLaunch = 0;

// ---- printing and aborting -----------------------------------------------

// The wall clock the decision code may read (CmiWallTimer). A monotonic clock
// is all it needs; no test here depends on its value.
double CmiWallTimer()
{
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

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

// ---- LDStats: the constructor and the comm hash (src/ck-ldb/BaseLB.C) -----

BaseLB::LDStats::LDStats(int npes, int complete)
    : n_migrateobjs(0), complete_flag(complete)
{
  procs.resize(npes);
}

static const unsigned int doublingPrimes[] = {
    3u,        7u,        17u,       37u,        73u,        157u,       307u,
    617u,      1217u,     2417u,     4817u,      9677u,      20117u,     40177u,
    80177u,    160117u,   320107u,   640007u,    1280107u,   2560171u,   5120173u,
    10240201u, 20480197u, 40960223u, 81920327u,  163840259u, 327680281u, 655360271u,
    1310720281u, 2621440291u, 4200000071u};

static unsigned int primeLargerThan(unsigned int x)
{
  int i = 0;
  while (doublingPrimes[i] <= x) i++;
  return doublingPrimes[i];
}

inline static int ObjKey(const CmiUInt8& oid, const int hashSize)
{
  return (int)(oid % hashSize);
}

void BaseLB::LDStats::makeCommHash()
{
  if (!objHash.empty()) return;
  hashSize = primeLargerThan(objData.size() * 2);
  objHash.assign(hashSize, -1);
  int i = 0;
  for (const auto& obj : objData)
  {
    const CmiUInt8& oid = obj.objID();
    int hash = ObjKey(oid, hashSize);
    while (objHash[hash] != -1) hash = (hash + 1) % hashSize;
    objHash[hash] = i++;
  }
}

void BaseLB::LDStats::deleteCommHash()
{
  objHash.clear();
  for (auto& comm : commData) comm.clearHash();
}

int BaseLB::LDStats::getHash(const CmiUInt8& oid, const LDOMid& mid)
{
  if (hashSize <= 0) return -1;
  const int hash = ObjKey(oid, hashSize);
  for (int id = 0; id < hashSize; id++)
  {
    const int index = (id + hash) % hashSize;
    if (index == -1 || objHash[index] == -1) return -1;
    if (objData[objHash[index]].objID() == oid && objData[objHash[index]].omID() == mid)
      return objHash[index];
  }
  return -1;
}

int BaseLB::LDStats::getHash(const LDObjKey& objKey)
{
  return getHash(objKey.objID(), objKey.omID());
}

// ---- the cost model --------------------------------------------------------
//
// DiffusionCostModel.C is written to be textually included after its header
// (DiffusionLB.C does the same), so it is pulled in here rather than compiled
// on its own.
#include "DiffusionCostModel.h"
#include "DiffusionCostModel.C"
