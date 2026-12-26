// DiffusionLB: a distributed balancer that diffuses load between processes
// and then places each process's objects on its PEs. The protocol is in
// doc/internals/diffusion-lb.md; the decisions are in DiffusionGraph.h,
// DiffusionFlow.h, DiffusionMetric.h, DiffusionSelect.h and DiffusionWithin.h.
// Designed and developed by Kavitha Chandrasekar, Monika G., Maya Taylor,
// Advait Tahilyani and Aditya Bhosale with Laxmikant Kale; described in
// Taylor, Chandrasekar and Kale, PDSEC 2026 (arXiv:2603.23329). Ported to
// recharm with process-level placement, 2026.

#ifndef DIFFUSIONLB_H
#define DIFFUSIONLB_H

#include <unordered_map>
#include <vector>

#include "DistBaseLB.h"
#include "DiffusionCostModel.h"
#include "DiffusionFlow.h"
#include "DiffusionMetric.h"
#include "DiffusionLBMsg.h"
#include "LBLoadDim.h"

#include "DiffusionLB.decl.h"

void CreateDiffusionLB();

class DiffusionLB : public CBase_DiffusionLB
{
public:
  DiffusionLB_SDAG_CODE

  DiffusionLB(const CkLBOptions&);
  DiffusionLB(CkMigrateMessage* m);
  void pup(PUP::er& p) override;

  // Every PE: its statistics, to its process's root, with its bit for
  // resuming the step on every PE together (LBManager::stepSyncBit).
  void ReceiveStats(int pe, double walltime, int syncBit, std::vector<LDObjData> objs,
                    std::vector<LDCommData> comm);
  // PE 0, first step: every root's neighbour candidates; then each root's
  // neighbours (diffusionBuildGraph).
  void graphCandidates(int proc, std::vector<int> candProcs, std::vector<double> candBytes);

  // Roots: the across-process and within-process phases.
  void ReceiveTokens(int fromProc, std::vector<DiffusionToken> tokens);
  void ReceivePlacements(int fromProc, std::vector<DiffusionPlacement> placements);
  // Every PE: its moves, the number of objects that arrive on it, and the
  // step's sync bit.
  void ReceiveOrders(std::vector<DiffusionPlacement> moves, int arrivals, int syncBit);

protected:
  void Strategy(const DistBaseLB::LDStats* const stats) override;

private:
  void initState();

  // The process layout: a Charm node is a process.
  int myProc, numProcs, procRoot, procSize;
  int rootOf(int proc) const { return CkNodeFirst(proc); }

  // ---- root: the process's objects this step --------------------------------
  int statsReceived;
  double period;
  std::vector<std::vector<LDObjData>> statsByRank;  // until every PE's are in
  std::vector<std::vector<LDCommData>> commByRank;
  std::vector<LDObjData> objData;    // every object of the process
  std::vector<int> objPe;            // the PE it is on
  std::vector<LDCommData> commData;  // the process's communication records
  std::vector<DiffusionObj> objs;    // per object, as the decisions read it
  double sumHost, maxHost, sumDev, maxDev;
  // The totals of this root's subtree of processes for the step, and its sync
  // bit: OR of the root's PEs and of its subtree.
  LBCriticality dimCrit;
  int rootSync;
  int stepSync;  // the step's sync bit for every PE, from PE 0
  int stepNo;    // the steps this root has run, the step collective's reference
  std::vector<std::vector<std::pair<int, double>>> graphCand;  // PE 0, first step
  int graphReports;                                             // PE 0, first step
  int treeChildren() const
  {
    return (2 * myProc + 1 < numProcs ? 1 : 0) + (2 * myProc + 2 < numProcs ? 1 : 0);
  }
  void stepVerdict();
  void applyStepVerdict(int device, double avg, int syncBit);
  void startRounds();
  bool deviceDim;
  double globalAvg;
  double myLoad;

  // ---- root: the neighbour graph, built at the first step and kept -----------
  std::vector<int> neighbors;      // process ids
  std::vector<int> nborBridge;     // 1 for an edge added by diffusionBuildGraph: never closed
  std::vector<double> bytesTo;     // per process, bytes this process sent there
  bool graphCached;
  int findNborIdx(int proc) const;
  void countCommToProcs();

  // ---- root: the rounds -----------------------------------------------------
  int neighborCount;
  std::vector<double> loadNeighbors, toSendLoad, prevRoundToSend;
  std::vector<double> nborFinalLoad;  // each neighbour's notional load after the last round
  std::vector<double> nborHostPerPe, nborDev;
  std::vector<int> nborPes, nborObjs;
  double myPseudoLoad, prevPseudoLoad;
  int pseudoItr, tempItr;
  bool pseudoConverged;
  // The round's largest change of notional load (share of max(load, mean))
  // and largest load over the mean: this root's subtree's, then everyone's.
  double roundChange, roundLevel;
  bool nborCommAdjacent(int nbor) const;
  bool nborFlowAdjacent(int nbor) const;
  double stepTarget() const;
  void pseudoLoadBalancing();
  void initRounds();
  void sendLoadInfo(int itr);

  // ---- root: across and within the process ----------------------------------
  std::vector<char> departing;          // per object
  std::vector<DiffusionToken> arrivals;
  int tokensReceived, placementsReceived;
  bool acrossDone, withinDone;
  // Moves of this process's objects, per PE rank: decided here, and for the
  // departing ones by the neighbour that took them.
  std::vector<std::vector<DiffusionPlacement>> ordersByRank;
  std::vector<int> arrivalsByRank;
  int crossOut, crossIn, withinMoves;  // for +LBDebug
  void acrossProcess();
  void maybeStartWithin();
  void withinProcess();
  void maybeSendOrders();
};

#endif
