#ifndef SFCLB_TYPES_H
#define SFCLB_TYPES_H

// What SFCLB's PEs and process roots send each other (SFCLB.ci);
// doc/internals/sfc-lb.md describes the protocol.

#include <cstdint>
#include <limits>

#include "lbdb.h"

// Where a migratable object's place on the curve comes from.
enum SfcSource
{
  kSfcNone = 0,
  kSfcKey = 1,       // CkMigratable::lbSfcKey
  kSfcPosition = 2,  // CkMigratable::lbPosition
  kSfcIndex = 3      // an array index of 1 to 3 integer dimensions
};

// An object's place on the curve. Objects are ordered by (key, om, id), so
// equal keys are ordered by the object's id, the same way on every PE.
struct SfcPoint
{
  uint64_t key;
  CmiUInt8 id;  // the object's id in its manager
  int om;       // the manager's group id
  int flags;    // a probe: kSfcBoundaryProbe
  double load;
};
PUPbytes(SfcPoint)

// A probe that is the first object of its process's range.
static const int kSfcBoundaryProbe = 1;

inline bool operator<(const SfcPoint& a, const SfcPoint& b)
{
  if (a.key != b.key) return a.key < b.key;
  if (a.om != b.om) return a.om < b.om;
  return a.id < b.id;
}
inline bool operator==(const SfcPoint& a, const SfcPoint& b)
{
  return a.key == b.key && a.om == b.om && a.id == b.id;
}

// Above every object.
inline SfcPoint sfcEndPoint()
{
  SfcPoint p;
  p.key = std::numeric_limits<uint64_t>::max();
  p.id = std::numeric_limits<CmiUInt8>::max();
  p.om = std::numeric_limits<int>::max();
  p.flags = 0;
  p.load = 0.0;
  return p;
}

// A boundary between two chunks: just before p, or just after it.
struct SfcBound
{
  SfcPoint p;
  int after;
};
PUPbytes(SfcBound)

// o is at or above b: it goes to b's upper chunk or a later one.
inline bool sfcAtOrAbove(const SfcPoint& o, const SfcBound& b)
{
  return b.after ? b.p < o : !(o < b.p);
}
inline bool sfcBoundLess(const SfcBound& a, const SfcBound& b)
{
  if (a.p < b.p) return true;
  if (b.p < a.p) return false;
  return !a.after && b.after;
}

// A migratable object, as its PE sends it to the process's root.
struct SfcObj
{
  LDObjHandle handle;
  double load;
  double pos[3];
  uint64_t key;
  int source;
  void pup(PUP::er& p)
  {
    p | handle;
    p | load;
    PUParray(p, pos, 3);
    p | key;
    p | source;
  }
};

// An object that leaves its process, sent to the root of the process whose
// chunk holds it.
struct SfcToken
{
  SfcPoint pt;
  LDObjHandle handle;
  int pe;  // where it is now
  void pup(PUP::er& p)
  {
    p | pt;
    p | handle;
    p | pe;
  }
};

// A move the balancer orders.
struct SfcMove
{
  LDObjHandle handle;
  int fromPe;
  int toPe;
  void pup(PUP::er& p)
  {
    p | handle;
    p | fromPe;
    p | toPe;
  }
};

#endif
