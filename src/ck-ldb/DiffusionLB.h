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
#include "DiffusionPasses.h"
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

  // Roots: where the final holder placed this process's objects that left it.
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
  double subMaxProcHost, subMaxProcDev;  // the largest process totals in the subtree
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
  void applyStepVerdict(int device, double avg, int syncBit, double smax, int passes);
  void startRounds();
  bool deviceDim;
  double globalAvg;
  double myLoad;     // the load of the plan at the start of the pass
  double startLoad;  // the process's load at the start of the step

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

  // ---- root: the plan of the passes (diffusion-lb.md, "Passes") --------------
  // The plan holds this process's own objects that have not left it and the
  // objects received in earlier passes; nothing migrates until the step ends.
  int passCap;           // +LBDiffusionPasses, read at each step
  bool runPasses;        // from PE 0: whether the step runs any pass
  double startMax;       // from PE 0: the largest process load at the start of the step
  int passNo;            // the pass running, from 1
  bool passesDone;
  int keepPass;          // the pass whose plan the step keeps (the last one or the one before)
  const char* stopRule;  // for +LBDebug
  int roundBase;         // the round counter at the start of the pass
  std::vector<char> departing;  // per own object: handed to another process in the plan
  std::unordered_map<LDObjKey, int, LDObjKeyHash> ownIndex;  // key -> own object
  std::vector<std::vector<int>> ownRecs;  // per own object: its sent records in commData
  std::vector<DiffusionToken> received;   // objects other processes handed this one
  std::vector<char> receivedHere;         // per received object: still in the plan
  // Objects whose process changed in the plan this step, as this root knows it.
  std::unordered_map<LDObjKey, int, LDObjKeyHash> knownProc;
  struct PassEvent
  {
    bool sent;  // sent to neighbour nbor, or received from it
    bool own;   // idx is an own object, else an index into received
    int idx;
    int nbor;
  };
  std::vector<PassEvent> passLog;  // the moves of the current pass, to undo it
  std::vector<std::vector<DiffusionToken>> tokensIn;  // per neighbour, this pass
  // The plan as the selection reads it, rebuilt each pass: own index (>= 0) or
  // -(received index + 1), the objects, and key -> position.
  std::vector<int> heldRef;
  std::vector<DiffusionObj> heldObjs;
  std::unordered_map<LDObjKey, int, LDObjKeyHash> heldIndex;
  double passHost, passDev;  // the plan's host and device totals
  double migLoad;            // own migratable load at the start of the step
  double ownAwayLoad;        // own load that has left in the plan
  double startInternal;  // this process's internal bytes at the start of the step
  DiffusionPassReport passReport, passTotal, childReport[2];
  DiffusionPassStats prevStats;  // the plan before the current pass (pass 0: the start)
  double pass1Max;               // the largest process load after pass 1, for +LBDebug
  double heldBytesAll;           // every record's bytes, the same after every pass
  void buildHeld();
  int recordProc(const LDCommData& rec) const;
  int edgeProc(const DiffusionTokenEdge& e) const;
  std::vector<DiffusionTokenEdge> tokenEdges(int h) const;
  void beginPass();
  void applyPass();
  void combinePassReports();
  void passVerdict();
  void undoPass();
  void finishPasses();

  // ---- root: across and within the process ----------------------------------
  int placementsExpected, placementsReceived;
  std::vector<int> placedCount;  // per own object: placements received
  bool withinDone;
  // Moves of this process's objects, per PE rank: decided here, and for the
  // departing ones by the process that holds them at the end of the step.
  std::vector<std::vector<DiffusionPlacement>> ordersByRank;
  std::vector<int> arrivalsByRank;
  int crossOut, crossIn, withinMoves;  // for +LBDebug
  void acrossProcess();
  void withinProcess();
  void maybeSendOrders();
};

#endif
