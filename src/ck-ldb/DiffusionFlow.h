#ifndef DIFFUSION_FLOW_H
#define DIFFUSION_FLOW_H

// DiffusionLB's rounds: one process's flows to its neighbours for one round,
// from that process's view of its neighbourhood. Standard library only, so a
// simulator can run many processes through it (doc/internals/diffusion-lb.md).

#include <algorithm>
#include <vector>

// The most rounds a step runs.
inline int diffusionIterations() { return 40; }

// The rounds stop once every process's notional load is within the floor of
// the mean (at most the mean times one plus minImbalance), or once no
// process's notional load changed by more than this fraction of its load in
// the last round: nothing more is moving.
inline double diffusionPseudoConvergeRatio() { return 0.001; }

// One process's flows for one round: first-order diffusion (Cybenko 1989; Hu
// and Blake 1999) from a process above the job-wide target, the mean process
// load times one plus minImbalance, to each of its neighbours that is lighter
// than it, the flow to each in proportion to the difference, with the weight
// 1 / (neighbours + 1). A process at or below the target sends nothing: the
// target decides when a process stops, not which neighbours receive.
//
//   myLoad           the process's load at the start of the step
//   myPseudoLoad     its notional load after the rounds so far
//   minImbalance     the floor, a fraction of the mean process load
//   beta             second-order momentum in [1, 2); 1.0 is first order
//   loadNeighbors    each neighbour's notional load this round
//   flowAdjacent     per neighbour, whether load may flow to it; empty: all
//   toSendLoad       flow planned to each neighbour so far this step, signed
//   prevRoundToSend  last round's flow to each neighbour
//   thisRoundToSend  OUT: this round's flow to each neighbour, >= 0
//   globalAvgLoad    the mean process load over the job; <= 0: nothing moves
//
// A process sends only what it held at the start of the step: the round's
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
  const double weight = 1.0 / (neighborCount + 1);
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
