#ifndef DIFFUSIONLB_MSG_H
#define DIFFUSIONLB_MSG_H

// What DiffusionLB's roots send each other about objects (DiffusionLB.ci).

#include "lbdb.h"

// An object a process hands to a neighbour process.
struct DiffusionToken
{
  LDObjHandle handle;
  int donorPe;
  double load;  // in the diffused dimension
  double host;
  double dev;
  void pup(PUP::er& p)
  {
    p | handle;
    p | donorPe;
    p | load;
    p | host;
    p | dev;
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

#endif
