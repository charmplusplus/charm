// SFCLB: a distributed balancer that orders the migratable objects along a
// space-filling curve and cuts the order into one contiguous range per
// process, then each process's range into one per PE. The splitters between
// processes come from histogram sort with sampling (Harsh, Kale and
// Solomonik, SPAA 2019), among one root per process; no keys are moved to
// find them. doc/internals/sfc-lb.md describes the protocol.

#ifndef SFCLB_H
#define SFCLB_H

#include <map>
#include <utility>
#include <vector>

#include "DistBaseLB.h"
#include "SFCLBTypes.h"

#include "SFCLB.decl.h"

void CreateSFCLB();

class SFCLB : public CBase_SFCLB
{
public:
  SFCLB(const CkLBOptions&);
  SFCLB(CkMigrateMessage* m);
  void pup(PUP::er& p) override;

  void ReceiveStats(int stp, int pe, int syncBit, double fixedLoad, int fixedCount,
                    std::vector<SfcObj> objs);
  void treeUp(int stp, int seq, int kind, std::vector<char> data);
  void treeDown(int stp, int seq, int kind, std::vector<char> data);
  void ReceiveTokens(int stp, int fromProc, std::vector<SfcToken> tokens);
  void ReceivePlacements(int stp, int fromProc, std::vector<SfcMove> moves);
  void ReceiveOrders(std::vector<SfcMove> moves, int arrivals, int syncBit,
                     std::vector<char> avail);

  // A collective's state on PE 0, between rounds; public for SFCLB.C's helpers.
  struct Known
  {
    SfcPoint p;
    double pre;  // load of the objects before p
    double cnt;  // number of objects before p
  };
  struct Target
  {
    double t;  // the load before the boundary
    int resolved;
    SfcBound bound;
    int hasLo, hasHi;
    SfcPoint lo, hi;  // the bracket, open
    double loEnd, hiPre;      // the load before the bracket's first object and before hi
    double cntLoEnd, cntHi;   // the same, in objects
    double boundPre;          // the load before the bound, once resolved
  };

protected:
  void Strategy(const DistBaseLB::LDStats* const stats) override;

private:
  void initState();

  // The layout: a Charm node is a process.
  int myProc, numProcs, procRoot, procSize;
  int rootOf(int proc) const { return CkNodeFirst(proc); }

  double t0;  // this PE's strategy start

  // ---- root: the process's objects -------------------------------------------
  struct LocalObj
  {
    SfcPoint pt;
    LDObjHandle handle;
    int pe;
    int chunk;
  };
  int stepNo;
  int statsReceived;
  int rootSync;
  std::vector<std::vector<SfcObj>> statsByRank;
  std::vector<double> fixedLoad;  // per rank
  std::vector<int> fixedCount;    // per rank
  std::vector<LocalObj> objs;     // sorted by pt after the start
  std::vector<double> prefix;     // load before each of objs

  // ---- root: the step, as every root sees it ---------------------------------
  int stepSync;
  bool unitLoads;      // every migratable object weighs 1 (all loads 0)
  double totalLoad;    // W
  double totalObjs;    // N
  double sourceCount[3] = {0, 0, 0};  // objects by key source: key, position, index
  std::vector<char> avail;    // empty: every PE available
  std::vector<int> eligible;  // processes with an available PE, in order
  std::vector<int> share;     // per process: its available PEs
  std::vector<double> targets;  // load before each chunk boundary, C-1 of them
  std::vector<SfcBound> bounds;
  std::vector<int> label;      // the process of each chunk
  std::vector<SfcPoint> roundProbes;  // the probes of the current round
  int round;

  // ---- root: the collectives over the tree of roots --------------------------
  struct Pending
  {
    int kind = -1;
    int got = 0;
    std::vector<std::vector<char>> parts;
  };
  std::map<std::pair<int, int>, Pending> pending;  // (step, seq)
  int seqNo;
  int numChildren() const;
  void contributeUp(int kind, std::vector<char> data);
  void tryUp(int stp, int seq);
  void complete(int seq, int kind, const std::vector<std::vector<char>>& parts);
  void onDown(int seq, int kind, std::vector<char>& data);

  void startStep();
  void sendInitialProbes();
  void sendRoundProbes(const std::vector<Target>& ts, double lambda);
  void sendPairs();
  void afterLabels(const std::vector<int>& expect);
  void maybeCut();
  void cut();
  void maybeSendOrders();

  // ---- root: within the process ----------------------------------------------
  std::vector<SfcToken> tokensIn;
  int tokenMsgs, tokenMsgsExpected;
  int placementMsgs, placementMsgsExpected;
  bool labelsKnown, cutDone;
  std::vector<std::vector<SfcMove>> ordersByRank;
  std::vector<int> arrivalsByRank;
  int crossOut, crossIn, withinMoves, subRelabels;  // for +LBDebug
  void endRootStep();

  // ---- PE 0: the histogram rounds and the relabel ----------------------------
  std::vector<Known> known;
  std::vector<Target> tstate;
  int collectives, probesTotal, chunkRelabels, tokenMsgsTotal;
  double downBytes, crossObjs, maxBoundErr;
  void computeTargets(bool final, double& lambda);
};

#endif
