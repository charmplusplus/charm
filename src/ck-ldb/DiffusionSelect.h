#ifndef DIFFUSION_SELECT_H
#define DIFFUSION_SELECT_H

// DiffusionLB's across-process selection loop: which of a process's objects
// leave, for which neighbour, in what order. No runtime calls; the balancer
// sends a token for each move it returns (doc/internals/diffusion-lb.md).

#include <limits>
#include <vector>

#include "DiffusionMetric.h"

struct DiffusionMove
{
  int obj;          // index into the process's objects
  int nbor;         // index into its neighbour list
  double shedLoad;  // the object's load in the diffused dimension
};

// The smallest quota diffusionConcentrateQuotas keeps, in mean object loads of
// the process.
inline double diffusionMinQuotaObjects() { return 1.0; }

// Concentrates the rounds' quotas before the selection: a positive quota below
// minQuota is dropped and its load added to the positive quotas that reach
// minQuota, in proportion to their size, so that the total outflow is kept and
// no neighbour is asked for less than about one object. When no quota reaches
// minQuota the largest one takes the whole outflow. Negative entries (flow
// received) are kept; minQuota <= 0 leaves every quota as it is.
inline std::vector<double> diffusionConcentrateQuotas(const std::vector<double>& quota,
                                                      double minQuota)
{
  std::vector<double> q(quota);
  if (minQuota <= 0.0) return q;
  double total = 0.0, kept = 0.0;
  int largest = -1;
  for (int i = 0; i < (int)q.size(); i++)
  {
    if (q[i] <= 0.0) continue;
    total += q[i];
    if (q[i] >= minQuota) kept += q[i];
    if (largest < 0 || q[i] > q[largest]) largest = i;
  }
  if (total <= 0.0) return q;
  if (kept <= 0.0)
  {
    for (int i = 0; i < (int)q.size(); i++)
      if (q[i] > 0.0) q[i] = (i == largest) ? total : 0.0;
    return q;
  }
  const double scale = total / kept;
  for (double& v : q)
    if (v > 0.0) v = (v >= minQuota) ? v * scale : 0.0;
  return q;
}

// Takes objects from the metric until the process has shed `remaining`, the
// cap `maxShed` is reached, or no neighbour accepts a candidate. It stays with
// one neighbour until that one takes nothing more.
//
//   toSendLoad    the quota per neighbour from the rounds; only its sign is read
//   remaining     IN/OUT: the load the process still has to shed
//   moves         OUT: accepted moves, in order
//   shed          IN/OUT: load accepted, added to the value passed in
//   capReached    OUT: whether maxShed was reached
//   capped        the objects whose load counts toward maxShed; null: all.
//                 When the cap is reached, these become non-migratable in
//                 objs and the others may still go; with no other object, the
//                 loop ends there.
inline void diffusionSelectMoves(DiffusionMetric& metric, std::vector<DiffusionObj>& objs,
                                 const std::vector<double>& toSendLoad, double& remaining,
                                 double maxShed, std::vector<DiffusionMove>& moves, double& shed,
                                 bool& capReached, const std::vector<char>* capped = nullptr)
{
  capReached = false;
  double capShed = 0.0;
  const int neighborCount = (int)toSendLoad.size();
  int loadReceivers = 0;
  for (double q : toSendLoad)
    if (q > 0) loadReceivers++;
  if (loadReceivers <= 0 || neighborCount <= 0) return;

  std::vector<char> tried(neighborCount, 0);
  int nid = 0;
  while (remaining > 0)
  {
    if ((capped ? capShed : shed) >= maxShed)
    {
      capReached = true;
      bool uncapped = false;
      for (size_t i = 0; capped && i < capped->size() && !uncapped; i++) uncapped = !(*capped)[i];
      if (!uncapped) break;
      for (size_t i = 0; i < objs.size() && i < capped->size(); i++)
        if ((*capped)[i]) objs[i].migratable = false;
      maxShed = std::numeric_limits<double>::max();
      continue;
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
    if (capped && (*capped)[obj]) capShed += shedLoad;
    metric.updateState(obj, nid);
    moves.push_back(DiffusionMove{obj, nid, shedLoad});
  }
}

#endif
