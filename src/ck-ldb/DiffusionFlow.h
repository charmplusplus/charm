#ifndef DIFFUSION_FLOW_H
#define DIFFUSION_FLOW_H

// DiffusionLB's rounds: one process's flows to its neighbours for one round,
// from that process's view of its neighbourhood. Standard library only, so a
// simulator can run many processes through it (doc/internals/diffusion-lb.md).

#include <algorithm>
#include <vector>

// The most rounds a pass runs on at most 16 processes (a step runs up to
// +LBDiffusionPasses passes).
inline int diffusionIterations() { return 40; }

// The most rounds a pass may run on any number of processes. Each round is
// two neighbour exchanges and a pass up and down the tree of processes, so
// this bounds the rounds' cost.
inline int diffusionRoundBudget() { return 200; }

// The most rounds a pass runs on numProcs processes: 40, or 10 x log2 of the
// process count above that (60 at 64 processes, 90 at 512, 120 at 4,096),
// never more than diffusionRoundBudget().
inline int diffusionRoundCap(int numProcs)
{
  int log2p = 0;
  while ((1 << log2p) < numProcs && log2p < 30) log2p++;
  return std::min(diffusionRoundBudget(), std::max(diffusionIterations(), 10 * log2p));
}

// The rounds stop once every process's notional load is within the floor of
// the mean (at most the mean times one plus minImbalance), or once no
// process's notional load changed by more than this fraction of its load in
// the last round: nothing more is moving.
inline double diffusionPseudoConvergeRatio() { return 0.001; }

// Every root's verdict after a round, from the largest change of any process's
// notional load (as a share of the larger of its load and the mean) and the
// largest notional load over the mean: whether the rounds stop.
inline bool diffusionRoundsDone(double maxChange, double maxLevel, double minImbalance)
{
  return maxLevel <= 1.0 + minImbalance || maxChange <= diffusionPseudoConvergeRatio();
}

// One process's flows for one round: first-order diffusion (Cybenko 1989; Hu
// and Blake 1999) from a process above the job-wide target, the mean process
// load times one plus minImbalance, to each of its neighbours that is lighter
// than it, the flow to each in proportion to the difference, with the weight
// 1 / (open neighbours + 1): a neighbour closed to flow (flowAdjacent 0, for
// example one this process's objects exchange nothing with) neither receives
// nor dilutes the others' share. A process at or below the target sends
// nothing: the target decides when a process stops, not which neighbours
// receive.
//
//   myLoad           the process's load at the start of the pass
//   myPseudoLoad     its notional load after the rounds so far
//   minImbalance     the floor, a fraction of the mean process load
//   beta             second-order momentum in [1, 2); 1.0 is first order
//   loadNeighbors    each neighbour's notional load this round
//   flowAdjacent     per neighbour, whether load may flow to it; empty: all
//   toSendLoad       flow planned to each neighbour so far this pass, signed
//   prevRoundToSend  last round's flow to each neighbour
//   thisRoundToSend  OUT: this round's flow to each neighbour, >= 0
//   globalAvgLoad    the mean process load over the job; <= 0: nothing moves
//
// A process sends only what it held at the start of the pass: the round's
// flows are scaled down to what it has not yet planned to send. The caller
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
  if (neighborCount == 0 || globalAvgLoad <= 0.0) return;
  if (myPseudoLoad <= globalAvgLoad * (1.0 + minImbalance)) return;

  // Second-order diffusion (Diekmann, Frommer and Monien):
  //   f_k = beta * f_firstOrder + (beta - 1) * f_{k-1}
  // never negative, and only to a lighter neighbour.
  int open = 0;
  for (int i = 0; i < neighborCount; i++)
    if (i >= (int)flowAdjacent.size() || flowAdjacent[i]) open++;
  const double weight = 1.0 / (open + 1);
  double totalSend = 0.0;
  for (int i = 0; i < neighborCount; i++)
  {
    if (!flowAdjacent.empty() && i < (int)flowAdjacent.size() && !flowAdjacent[i]) continue;
    if (loadNeighbors[i] >= myPseudoLoad) continue;
    const double prev = (i < (int)prevRoundToSend.size()) ? prevRoundToSend[i] : 0.0;
    const double flow =
        beta * weight * (myPseudoLoad - loadNeighbors[i]) + (beta - 1.0) * prev;
    thisRoundToSend[i] = std::max(0.0, flow);
    totalSend += thisRoundToSend[i];
  }

  double alreadySent = 0.0;
  for (double v : toSendLoad)
    if (v > 0) alreadySent += v;
  const double leftToSend = myLoad - alreadySent;
  if (totalSend > leftToSend && totalSend > 0.0)
  {
    const double rescale = (leftToSend > 0.0) ? (leftToSend / totalSend) : 0.0;
    for (int i = 0; i < neighborCount; i++) thisRoundToSend[i] *= rescale;
  }
}

#endif
