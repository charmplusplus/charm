#ifndef DIFFUSIONLB_MSG_H
#define DIFFUSIONLB_MSG_H

// What DiffusionLB's roots send each other about objects (DiffusionLB.ci).

#include <algorithm>
#include <vector>

#include "lbdb.h"

// One communication record an object sent: its partner, the bytes and
// messages, and the process the sender's root places the partner on (-1:
// unknown).
struct DiffusionTokenEdge
{
  LDObjKey partner;
  double bytes;
  double msgs;
  int partnerProc;
  void pup(PUP::er& p)
  {
    p | partner;
    p | bytes;
    p | msgs;
    p | partnerProc;
  }
};

// An object a process hands to a neighbour process in a pass. With more than
// one pass per step it carries the object's sent records, so that the
// receiver can hand it on in a later pass and count the cut.
struct DiffusionToken
{
  LDObjHandle handle;
  int donorPe;  // the PE the object is on at the start of the step
  double load;  // in the diffused dimension
  double host;
  double dev;
  double migrateCost;
  std::vector<DiffusionTokenEdge> edges;
  void pup(PUP::er& p)
  {
    p | handle;
    p | donorPe;
    p | load;
    p | host;
    p | dev;
    p | migrateCost;
    p | edges;
  }
};

// A move the balancer orders: the object, the PE it is on and the PE it goes to.
struct DiffusionPlacement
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

// One process's plan after a pass, or a subtree's combined: what the verdict
// of the pass reads (DiffusionPasses.h).
struct DiffusionPassReport
{
  double maxLoad = 0.0;        // the largest process load
  double internalBytes = 0.0;  // bytes of held records whose two objects are on the same process
  double heldBytes = 0.0;      // bytes of every held record
  double moved = 0.0;          // objects handed on in the pass
  double load = 0.0;           // sum of the loads
  double startInternal = 0.0;  // internalBytes at the start of the step
  void add(const DiffusionPassReport& o)
  {
    maxLoad = std::max(maxLoad, o.maxLoad);
    internalBytes += o.internalBytes;
    heldBytes += o.heldBytes;
    moved += o.moved;
    load += o.load;
    startInternal += o.startInternal;
  }
  void pup(PUP::er& p)
  {
    p | maxLoad;
    p | internalBytes;
    p | heldBytes;
    p | moved;
    p | load;
    p | startInternal;
  }
};

#endif
