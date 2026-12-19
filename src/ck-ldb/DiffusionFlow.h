#ifndef DIFFUSION_FLOW_H
#define DIFFUSION_FLOW_H

// DiffusionLB's rounds: one process's flows to its neighbours for one round,
// from that process's view of its neighbourhood. Standard library only, so a
// simulator can run many processes through it (doc/internals/diffusion-lb.md).

#include <algorithm>
#include <numeric>
#include <utility>
#include <vector>

// The most rounds a step runs.
inline int diffusionIterations() { return 40; }

// The rounds stop once no process's notional load changed by more than this
// fraction of its load in the last round.
inline double diffusionPseudoConvergeRatio() { return 0.02; }

// One process's flows for one round.
//
//   myLoad           the process's load at the start of the step
//   myPseudoLoad     its notional load after the rounds so far
//   minImbalance     the floor, a fraction of the neighbourhood mean
//   beta             second-order momentum in [1, 2); 1.0 is first order
//   loadNeighbors    each neighbour's notional load this round
//   flowAdjacent     per neighbour, whether load may flow to it; empty: all
//   toSendLoad       flow planned to each neighbour so far this step, signed
//   prevRoundToSend  last round's flow to each neighbour
//   thisRoundToSend  OUT: this round's flow to each neighbour, >= 0
//   globalAvgLoad    the mean process load over the job, or <= 0 if unknown
//
// A process sends only what it held at the start of the step. The caller
// adds thisRoundToSend to toSendLoad, keeps it as prevRoundToSend, subtracts
// its sum from myPseudoLoad and tells each neighbour its share.
inline void diffusionRoundFlows(double myLoad, double myPseudoLoad, double minImbalance,
                                double beta, const std::vector<double>& loadNeighbors,
                                const std::vector<char>& flowAdjacent,
                                const std::vector<double>& toSendLoad,
                                const std::vector<double>& prevRoundToSend,
                                std::vector<double>& thisRoundToSend, double globalAvgLoad)
{
  const int neighborCount = (int)loadNeighbors.size();
  thisRoundToSend.assign(neighborCount, 0.0);
  if (neighborCount == 0) return;

  const double avgLoadNeighbor =
      std::accumulate(loadNeighbors.begin(), loadNeighbors.end(), 0.0) / neighborCount;
  const double threshold = minImbalance * avgLoadNeighbor;

  // The neighbours to balance with, lightest first: each one below the mean of
  // this process and the ones taken so far, by more than the threshold.
  std::vector<std::pair<int, double>> nborPairs;
  for (int i = 0; i < neighborCount; i++) nborPairs.push_back(std::make_pair(i, loadNeighbors[i]));
  std::sort(nborPairs.begin(), nborPairs.end(),
            [](const std::pair<int, double>& a, const std::pair<int, double>& b) {
              return a.second < b.second;
            });

  std::vector<std::pair<int, double>> nborsToBalance;
  double sumNeighborLoads = 0.0;
  for (const std::pair<int, double>& p : nborPairs)
  {
    const int id = p.first;
    if (!flowAdjacent.empty() && id < (int)flowAdjacent.size() && !flowAdjacent[id]) continue;
    const double currAverage = (myPseudoLoad + sumNeighborLoads) / (nborsToBalance.size() + 1);
    if (p.second >= currAverage - threshold) break;
    nborsToBalance.push_back(p);
    sumNeighborLoads += p.second;
  }
  const double currAverage = (myPseudoLoad + sumNeighborLoads) / (nborsToBalance.size() + 1);
  double myOverload = myPseudoLoad - currAverage;

  // Under the local threshold a process still gives what it holds above the
  // job-wide target (the mean plus the floor), so that a gradient whose
  // per-hop slope is under the threshold still moves.
  const double aboveGlobal =
      (globalAvgLoad > 0.0) ? myPseudoLoad - globalAvgLoad * (1.0 + minImbalance) : 0.0;
  if (myOverload < threshold) myOverload = (aboveGlobal > 0.0) ? std::min(myOverload, aboveGlobal) : 0.0;

  double alreadySent = 0.0;
  for (double v : toSendLoad)
    if (v > 0) alreadySent += v;
  const double leftToSend = myLoad - alreadySent;
  myOverload = std::min(myOverload, leftToSend);

  // What each neighbour would take to reach currAverage; flow this process
  // received from a neighbour earlier in the step is returned first.
  double totalUnderLoad = 0.0;
  std::vector<double> idealSend(neighborCount, 0.0);
  for (const std::pair<int, double>& p : nborsToBalance)
  {
    const int id = p.first;
    double trySend = currAverage - p.second;
    if (toSendLoad[id] < 0)
    {
      const double offset = std::min(-toSendLoad[id], trySend);
      idealSend[id] += offset;
      trySend -= offset;
    }
    if (trySend > 0)
    {
      idealSend[id] += trySend;
      totalUnderLoad += trySend;
    }
  }

  // Scaled down to the overload, and dropped under the threshold unless the
  // process is above the job-wide target.
  const double scaleFactor =
      (totalUnderLoad > myOverload && totalUnderLoad > 0) ? myOverload / totalUnderLoad : 1.0;
  for (const std::pair<int, double>& p : nborsToBalance)
  {
    double toSend = idealSend[p.first] * scaleFactor;
    if (toSend < threshold && aboveGlobal <= 0.0) toSend = 0;
    thisRoundToSend[p.first] = toSend;
  }

  // Second-order diffusion (Diekmann, Frommer and Monien):
  //   f_k = beta * f_firstOrder + (beta - 1) * f_{k-1}
  // never negative, under the same threshold rule, and in total no more than
  // the process still holds.
  double totalSend = 0.0;
  for (int i = 0; i < neighborCount; i++)
  {
    const double prev = (i < (int)prevRoundToSend.size()) ? prevRoundToSend[i] : 0.0;
    double flow = beta * thisRoundToSend[i] + (beta - 1.0) * prev;
    if (flow < threshold && aboveGlobal <= 0.0) flow = 0.0;
    if (flow < 0.0) flow = 0.0;
    thisRoundToSend[i] = flow;
    totalSend += flow;
  }
  if (totalSend > leftToSend && totalSend > 0.0)
  {
    const double rescale = (leftToSend > 0.0) ? (leftToSend / totalSend) : 0.0;
    for (int i = 0; i < neighborCount; i++) thisRoundToSend[i] *= rescale;
  }
}

#endif
