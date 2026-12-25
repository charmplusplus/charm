#ifndef DIFFUSION_METRIC_H
#define DIFFUSION_METRIC_H

// DiffusionLB's object selection: which object of a process goes to a given
// neighbour process next. No runtime calls, so a simulator can link it with
// DiffusionMetric.C; the balancer fills the inputs from its statistics
// (doc/internals/diffusion-lb.md).

#include <algorithm>
#include <limits>
#include <vector>

#include "DiffusionCostModel.h"

// One object of the process, as the selection reads it.
struct DiffusionObj
{
  double load = 0.0;         // in the diffused dimension
  double host = 0.0;         // host time
  double dev = 0.0;          // device time
  bool migratable = false;
  double migrateCost = 0.0;  // seconds per interval, amortised; read only with a cost table
};

// The process's objects' communication in the last interval, incident (both
// directions of each edge) and on one basis for internal and external traffic.
struct DiffusionCommGraph
{
  struct Edge
  {
    int obj;  // the other object, an index into the process's objects
    double bytes;
    double msgs;
  };
  std::vector<double> internalBytes, internalMsgs;               // per object
  std::vector<std::vector<double>> externalBytes, externalMsgs;  // [neighbour][object]
  std::vector<std::vector<Edge>> localEdges;                     // per object

  void reset(int nObjs, int nNbors)
  {
    internalBytes.assign(nObjs, 0.0);
    internalMsgs.assign(nObjs, 0.0);
    externalBytes.assign(nNbors, std::vector<double>(nObjs, 0.0));
    externalMsgs.assign(nNbors, std::vector<double>(nObjs, 0.0));
    localEdges.assign(nObjs, std::vector<Edge>());
  }
};

// The loads the improvement check compares, as the rounds plan them, before
// the selection gives any object away, in the diffused dimension.
struct DiffusionPlannedLoads
{
  double sender = 0.0;           // this process
  std::vector<double> receiver;  // per neighbour
};

// The planned loads from the rounds' results:
//   myLoad              this process's load at the start of the pass
//   toSendLoad          per neighbour, the net flow the rounds planned to it;
//                       negative: flow from it
//   finalNeighborLoads  per neighbour, its notional load after the last round
// The sender's load is myLoad plus the net flow from each neighbour that sends
// to this process; its own outflow is taken off as the selection gives objects
// away. A neighbour's load is its final notional load less this process's net
// planned flow to it: its plan with every other process, without this one. A
// neighbour with no final load gets an infinite load, so it receives nothing.
inline DiffusionPlannedLoads diffusionPlannedLoads(double myLoad,
                                                   const std::vector<double>& toSendLoad,
                                                   const std::vector<double>& finalNeighborLoads)
{
  DiffusionPlannedLoads p;
  p.sender = myLoad;
  p.receiver.assign(toSendLoad.size(), std::numeric_limits<double>::infinity());
  for (size_t i = 0; i < toSendLoad.size(); i++)
  {
    p.sender += std::max(0.0, -toSendLoad[i]);
    if (i < finalNeighborLoads.size()) p.receiver[i] = finalNeighborLoads[i] - toSendLoad[i];
  }
  return p;
}

class DiffusionMetric
{
public:
  virtual ~DiffusionMetric() {}
  // The next object for neighbour nbor, or -1 when none should go.
  virtual int popBestObject(int nbor) = 0;
  // Records that object obj goes to neighbour nbor.
  virtual void updateState(int obj, int nbor) = 0;
  // What the process still has to shed; a priced move is credited with no
  // more than this.
  virtual void setRemainingShed(double) {}
  // Moves a cost table refused.
  virtual int rejectedCount() const { return 0; }

  // The receiver check: how much more host time and device time each
  // neighbour may take, in raw units. A candidate that exceeds either is
  // refused for that neighbour. Empty vectors: no check.
  void setReceiverCapacity(const std::vector<double>& capHost, const std::vector<double>& capDev)
  {
    capHost_ = capHost;
    capDev_ = capDev;
  }
  // Candidates the receiver check refused.
  int slackRefusals = 0;

protected:
  bool slackFits(const DiffusionObj& o, int nbor) const
  {
    if (nbor < 0 || nbor >= (int)capHost_.size() || nbor >= (int)capDev_.size()) return true;
    return o.host <= capHost_[nbor] && o.dev <= capDev_[nbor];
  }
  void slackTake(const DiffusionObj& o, int nbor)
  {
    if (nbor < 0 || nbor >= (int)capHost_.size() || nbor >= (int)capDev_.size()) return;
    capHost_[nbor] -= o.host;
    capDev_[nbor] -= o.dev;
  }
  std::vector<double> capHost_, capDev_;
};

// Selection by load and communication. Each neighbour receives a connected
// piece: the first object (the seed) is a heavy one on the boundary with the
// neighbour, and later ones are partners of objects already sent there. With a
// cost table (cfg != nullptr) a move is made only when the load it sheds is
// worth more than its migration and the communication it adds.
//
// The improvement check: an object goes to neighbour n only if n's planned
// load with it stays below this process's planned load before it leaves, so
// that the move lowers the larger of the two planned loads. Each move adds its
// load to the receiver's and takes it off the sender's.
class MetricComm : public DiffusionMetric
{
public:
  // quota[n] is the load the rounds planned to send to neighbour n; planned
  // the loads of the improvement check (diffusionPlannedLoads); nborTier[n]
  // the tier the process reaches n over, localTier the one inside it.
  MetricComm(const std::vector<DiffusionObj>& objs, const DiffusionCommGraph& comm,
             const std::vector<double>& quota, const DiffusionPlannedLoads& planned,
             const DiffusionCostConfig* cfg, DiffusionTier localTier,
             const std::vector<DiffusionTier>& nborTier);
  int popBestObject(int nbor) override;
  void updateState(int obj, int nbor) override;
  void setRemainingShed(double r) override { remainingShed = r; }
  int rejectedCount() const override { return rejectedMoves; }
  // For +LBDebug, after the selection: objects that stay although they fit a
  // neighbour's remaining quota, because they exceed its improvement room.
  int improveRefusals() const;

private:
  const std::vector<DiffusionObj>& objs;
  std::vector<double> internalComm, internalMsgs;
  std::vector<std::vector<double>> externalComm, externalMsgs;
  const std::vector<std::vector<DiffusionCommGraph::Edge>>& localEdges;
  std::vector<double> quota;
  const DiffusionCostConfig* costCfg;  // null: no cost table
  DiffusionTier localTier;
  std::vector<DiffusionTier> nborTier;
  double remainingShed = 0.0;
  int nObjs;
  std::vector<char> objAvailable;
  // Per neighbour: objects already sent to it this pass; partners of those
  // objects (the piece's frontier).
  std::vector<int> movesTo;
  std::vector<std::vector<char>> nearPiece;
  int rejectedMoves = 0;
  // The improvement check: this process's planned load less the moves so far,
  // and each neighbour's plus the moves to it.
  double sendLoad;
  std::vector<double> recvLoad;

  // The largest load that may go to nbor under the improvement check: the
  // difference of the two planned loads, less a margin of 1e-9 of this
  // process's load, so that a tie is refused however the loads were rounded.
  double improveRoom(int nbor) const;
  int selectPass(int nbor, bool asSeed, bool confine, double& bestScore);
};

#endif
