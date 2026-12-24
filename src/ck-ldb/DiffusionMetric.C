// DiffusionLB's object selection (DiffusionMetric.h). No runtime calls.

#include "DiffusionMetric.h"

#include <algorithm>

namespace {
// The band a seed is chosen in: objects carrying at least this fraction of
// the heaviest load that fits the quota. Edge cut ranks within the band.
const double kLoadBand = 0.5;
// The improvement check's margin, a fraction of the sender's load: a tie is
// refused however the planned loads were rounded.
const double kImproveMargin = 1e-9;
}  // namespace

MetricComm::MetricComm(const std::vector<DiffusionObj>& objs_, const DiffusionCommGraph& comm,
                       const std::vector<double>& quota_, const DiffusionPlannedLoads& planned,
                       const DiffusionCostConfig* cfg, DiffusionTier localTier_,
                       const std::vector<DiffusionTier>& nborTier_)
    : objs(objs_),
      internalComm(comm.internalBytes),
      internalMsgs(comm.internalMsgs),
      externalComm(comm.externalBytes),
      externalMsgs(comm.externalMsgs),
      localEdges(comm.localEdges),
      quota(quota_),
      costCfg((cfg != nullptr && cfg->calibrated) ? cfg : nullptr),
      localTier(localTier_),
      nborTier(nborTier_),
      nObjs((int)objs_.size()),
      sendLoad(planned.sender),
      recvLoad(planned.receiver)
{
  const int nNbors = (int)quota.size();
  objAvailable.assign(nObjs, 1);
  movesTo.assign(nNbors, 0);
  nearPiece.assign(nNbors, std::vector<char>(nObjs, 0));
  nborTier.resize(nNbors, DIFF_TIER_INTER_NODE);
  // A neighbour with no planned load receives nothing.
  recvLoad.resize(nNbors, std::numeric_limits<double>::infinity());
  improveRefused.assign(nObjs, 0);
}

double MetricComm::improveRoom(int nbor) const
{
  return sendLoad - recvLoad[nbor] -
         kImproveMargin * std::max(sendLoad, std::numeric_limits<double>::min());
}

int MetricComm::improveRefusals() const
{
  int n = 0;
  for (int i = 0; i < nObjs; i++) n += (improveRefused[i] && objAvailable[i]) ? 1 : 0;
  return n;
}

// One pass over the candidates for neighbour nbor. asSeed: no object has gone
// to nbor yet, so the load band and the boundary rule apply. confine: only the
// frontier of the piece growing toward nbor may be chosen. Returns the best
// object, or -1, and its score in bestScore.
int MetricComm::selectPass(int nbor, bool asSeed, bool confine, double& bestScore)
{
  const double capacity = quota[nbor];
  const DiffusionTier destTier = nborTier[nbor];
  static const DiffusionCostConfig kNoCostConfig;
  const DiffusionCostModel model(costCfg ? *costCfg : kNoCostConfig, localTier);
  const std::vector<double>& ext = externalComm[nbor];
  const std::vector<double>& extMsgs = externalMsgs[nbor];
  auto onPiece = [&](int i) { return !confine || nearPiece[nbor][i]; };
  // The improvement check, which marks the objects it refuses.
  const double room = improveRoom(nbor);
  auto improves = [&](int i) {
    if (objs[i].load < room) return true;
    improveRefused[i] = 1;
    return false;
  };

  // A seed must border nbor (send it something) when any candidate does.
  bool seedOnBoundary = false;
  if (asSeed)
    for (int i = 0; i < nObjs; i++)
    {
      if (!objAvailable[i] || !objs[i].migratable) continue;
      if (objs[i].load > capacity || !improves(i) || !slackFits(objs[i], nbor)) continue;
      if (ext[i] > 0.0)
      {
        seedOnBoundary = true;
        break;
      }
    }

  // Without a cost table, the heaviest load that fits sets the band.
  double heaviest = 0.0;
  if (costCfg == nullptr)
  {
    int refused = 0;
    for (int i = 0; i < nObjs; i++)
    {
      if (!objAvailable[i] || !onPiece(i) || !objs[i].migratable) continue;
      if (seedOnBoundary && ext[i] <= 0.0) continue;
      if (objs[i].load > capacity || !improves(i)) continue;
      if (!slackFits(objs[i], nbor))
      {
        refused++;
        continue;
      }
      if (objs[i].load > heaviest) heaviest = objs[i].load;
    }
    if (heaviest <= 0.0)
    {
      slackRefusals += refused;
      bestScore = -std::numeric_limits<double>::max();
      return -1;
    }
  }

  double passBest = -std::numeric_limits<double>::max();
  int passObject = -1;
  for (int i = 0; i < nObjs; i++)
  {
    if (!objAvailable[i] || !onPiece(i) || !objs[i].migratable) continue;
    const double objLoad = objs[i].load;
    if (objLoad > capacity || !improves(i)) continue;
    if (!slackFits(objs[i], nbor))
    {
      slackRefusals++;
      continue;
    }
    if (seedOnBoundary && ext[i] <= 0.0) continue;

    double score;
    if (costCfg == nullptr)
    {
      // Zero-load objects retire nothing and are never chosen.
      if (asSeed && objLoad < kLoadBand * heaviest) continue;
      if (objLoad <= 0.0) continue;
      score = ext[i] - internalComm[i];
    }
    else
    {
      const double benefit = DiffusionCostModel::loadBenefit(objLoad, remainingShed);
      const double cost = objs[i].migrateCost +
                          model.commDelta(internalComm[i], internalMsgs[i], ext[i], extMsgs[i],
                                          destTier);
      score = benefit - cost;
    }
    if (score > passBest)
    {
      passBest = score;
      passObject = i;
    }
  }
  bestScore = passBest;
  return passObject;
}

int MetricComm::popBestObject(int nbor)
{
  if (nbor < 0 || nbor >= (int)quota.size()) return -1;
  const bool pieceStarted = movesTo[nbor] > 0;
  double bestScore;
  int best = selectPass(nbor, !pieceStarted, pieceStarted, bestScore);
  const bool noGo = (best == -1) || (costCfg != nullptr && bestScore <= 0.0);

  // A piece whose frontier holds no movable object with load, or no object at
  // all, has ended by structure, not by refusal; the next object may then
  // come from anywhere.
  if (noGo && pieceStarted)
  {
    bool structuralEnd = true;
    for (int i = 0; i < nObjs && structuralEnd; ++i)
      if (objAvailable[i] && nearPiece[nbor][i] && objs[i].migratable && objs[i].load > 0.0)
        structuralEnd = false;
    if (structuralEnd) best = selectPass(nbor, false, false, bestScore);
  }

  if (costCfg != nullptr && best != -1 && bestScore <= 0.0)
  {
    rejectedMoves++;
    best = -1;
  }
  return best;
}

void MetricComm::updateState(int obj, int nbor)
{
  if (obj < 0 || obj >= nObjs || nbor < 0 || nbor >= (int)quota.size()) return;
  quota[nbor] -= objs[obj].load;
  slackTake(objs[obj], nbor);
  sendLoad -= objs[obj].load;
  recvLoad[nbor] += objs[obj].load;
  movesTo[nbor]++;
  // The departing object's local edges now run between its partners and nbor.
  for (const DiffusionCommGraph::Edge& edge : localEdges[obj])
  {
    const int other = edge.obj;
    if (other < 0 || other >= nObjs || !objAvailable[other]) continue;
    externalComm[nbor][other] += edge.bytes;
    internalComm[other] -= edge.bytes;
    externalMsgs[nbor][other] += edge.msgs;
    internalMsgs[other] -= edge.msgs;
    nearPiece[nbor][other] = 1;
  }
  objAvailable[obj] = 0;
}
