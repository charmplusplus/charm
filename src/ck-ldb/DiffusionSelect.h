#ifndef DIFFUSION_SELECT_H
#define DIFFUSION_SELECT_H

// DiffusionLB's across-process selection loop: which of a process's objects
// leave, for which neighbour, in what order. No runtime calls; the balancer
// sends a token for each move it returns (doc/internals/diffusion-lb.md).

#include <vector>

#include "DiffusionMetric.h"

struct DiffusionMove
{
  int obj;          // index into the process's objects
  int nbor;         // index into its neighbour list
  double shedLoad;  // the object's load in the diffused dimension
};

// Takes objects from the metric until the process has shed `remaining`, the
// step's cap `maxShed` is reached, or no neighbour accepts a candidate. It
// stays with one neighbour until that one takes nothing more.
//
//   toSendLoad    the quota per neighbour from the rounds; only its sign is read
//   remaining     IN/OUT: the load the process still has to shed
//   moves         OUT: accepted moves, in order
//   shed          IN/OUT: load accepted so far this step
//   capReached    OUT: whether maxShed stopped the loop
inline void diffusionSelectMoves(DiffusionMetric& metric, const std::vector<DiffusionObj>& objs,
                                 const std::vector<double>& toSendLoad, double& remaining,
                                 double maxShed, std::vector<DiffusionMove>& moves, double& shed,
                                 bool& capReached)
{
  capReached = false;
  const int neighborCount = (int)toSendLoad.size();
  int loadReceivers = 0;
  for (double q : toSendLoad)
    if (q > 0) loadReceivers++;
  if (loadReceivers <= 0 || neighborCount <= 0) return;

  std::vector<char> tried(neighborCount, 0);
  int nid = 0;
  while (remaining > 0)
  {
    if (shed >= maxShed)
    {
      capReached = true;
      break;
    }
    metric.setRemainingShed(remaining);
    int obj = metric.popBestObject(nid);
    if (obj != -1 && objs[obj].load <= 0.0) obj = -1;
    if (obj == -1)
    {
      tried[nid] = 1;
      bool open = false;
      for (int i = 0; i < neighborCount; i++)
        if (!tried[i]) open = true;
      if (!open) break;
      do nid = (nid + 1) % neighborCount;
      while (tried[nid]);
      continue;
    }
    const double shedLoad = objs[obj].load;
    remaining -= shedLoad;
    shed += shedLoad;
    metric.updateState(obj, nid);
    moves.push_back(DiffusionMove{obj, nid, shedLoad});
  }
}

#endif
