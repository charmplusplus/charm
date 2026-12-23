#ifndef DIFFUSION_METRIC_H
#define DIFFUSION_METRIC_H

// DiffusionLB's object selection: which object of a process goes to a given
// neighbour process next. No runtime calls, so a simulator can link it with
// DiffusionMetric.C; the balancer fills the inputs from its statistics
// (doc/internals/diffusion-lb.md).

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

  // The improvement check: an object goes to neighbour n only if the
  // neighbour's load with it stays below this process's load before it
  // leaves. sendLoad is this process's load with what it receives, and
  // recvLoad[n] the neighbour's without what this process sends it, both as
  // the rounds plan them, in the diffused dimension. Empty recvLoad: no check.
  void setImprovementCheck(double sendLoad, const std::vector<double>& recvLoad)
  {
    sendLoad_ = sendLoad;
    recvLoad_ = recvLoad;
  }
  // Candidates the improvement check refused.
  int improveRefusals = 0;

protected:
  // An object of a smaller load than this may go to nbor.
  double improveRoom(int nbor) const
  {
    if (nbor < 0 || nbor >= (int)recvLoad_.size()) return std::numeric_limits<double>::max();
    return sendLoad_ - recvLoad_[nbor];
  }
  void improveTake(const DiffusionObj& o, int nbor)
  {
    sendLoad_ -= o.load;
    if (nbor >= 0 && nbor < (int)recvLoad_.size()) recvLoad_[nbor] += o.load;
  }
  double sendLoad_ = 0.0;
  std::vector<double> recvLoad_;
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
class MetricComm : public DiffusionMetric
{
public:
  // quota[n] is the load the rounds planned to send to neighbour n; nborTier[n]
  // the tier the process reaches it over, localTier the one inside it.
  MetricComm(const std::vector<DiffusionObj>& objs, const DiffusionCommGraph& comm,
             const std::vector<double>& quota, const DiffusionCostConfig* cfg,
             DiffusionTier localTier, const std::vector<DiffusionTier>& nborTier);
  int popBestObject(int nbor) override;
  void updateState(int obj, int nbor) override;
  void setRemainingShed(double r) override { remainingShed = r; }
  int rejectedCount() const override { return rejectedMoves; }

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
  // Per neighbour: objects already sent to it this step; partners of those
  // objects (the piece's frontier).
  std::vector<int> movesTo;
  std::vector<std::vector<char>> nearPiece;
  int rejectedMoves = 0;

  int selectPass(int nbor, bool asSeed, bool confine, double& bestScore);
};

#endif
