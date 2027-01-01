// DiffusionLB: the balancer's messages and phases; doc/internals/diffusion-lb.md
// describes the protocol and where each decision lives.
// Designed and developed by Kavitha Chandrasekar, Monika G., Maya Taylor,
// Advait Tahilyani and Aditya Bhosale with Laxmikant Kale; described in
// Taylor, Chandrasekar and Kale, PDSEC 2026 (arXiv:2603.23329). Ported to
// recharm with process-level placement, 2026.

#include "DiffusionLB.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>

#include "DiffusionFlow.h"
#include "DiffusionGraph.h"
#include "DiffusionSelect.h"
#include "DiffusionWithin.h"
#include "LBLoadDim.h"

// The transfer-cost table (+LBCostConfig), read once per process by its root,
// the only PE that reads it.
static DiffusionCostConfig diffusionCostCfg;

static void lbinit()
{
  LBRegisterBalancer<DiffusionLB>(
      "DiffusionLB",
      "Diffuses load between neighbouring processes, then places each process's objects on its PEs");
}

DiffusionLB::DiffusionLB(const CkLBOptions& opt) : CBase_DiffusionLB(opt) { initState(); }

// Sets nothing: seqno, lbmgr, the start handle and lbname come from the base
// classes' pups, which run after it, so initState runs from pup.
DiffusionLB::DiffusionLB(CkMigrateMessage* m) : CBase_DiffusionLB(m) {}

// The unpack at a restart sets what the constructor sets.
void DiffusionLB::pup(PUP::er& p)
{
  if (p.isUnpacking()) initState();
}

// The name, the layout and the counters, at construction and restart.
void DiffusionLB::initState()
{
#if CMK_LBDB_ON
  // With several processes the communication graph decides the neighbours
  // and the objects that move between processes.
  if (CkNumNodes() > 1) LBTurnCommOn();
#endif
  lbname = "DiffusionLB";
  myProc = CkMyNode();
  numProcs = CkNumNodes();
  procRoot = CkNodeFirst(myProc);
  procSize = CkNodeSize(myProc);
  if (CkMyPe() == procRoot) diffusionCostCfg.loadDefault(_lb_args.costConfig());

  statsReceived = 0;
  period = 0.0;
  sumHost = maxHost = sumDev = maxDev = 0.0;
  stepNo = 0;
  graphReports = 0;
  deviceDim = false;
  globalAvg = 0.0;
  myLoad = 0.0;
  graphCached = false;
  neighborCount = 0;
  myPseudoLoad = prevPseudoLoad = 0.0;
  pseudoItr = tempItr = 0;
  pseudoConverged = false;
  roundChange = roundLevel = 0.0;
  tokensReceived = placementsReceived = 0;
  acrossDone = withinDone = false;
  crossOut = crossIn = withinMoves = 0;
}

// Every PE: PE 0 refuses an unavailable PE; every PE sends its statistics to
// its root. With one process the communication records are not used.
void DiffusionLB::Strategy(const DistBaseLB::LDStats* const stats)
{
  if (CkMyPe() == 0)
  {
    std::vector<char> avail;
    get_avail_vector(avail);
    for (size_t p = 0; p < avail.size(); p++)
      if (!avail[p])
        CkAbort("DiffusionLB: PE %d is marked unavailable (set_avail_vector), and DiffusionLB "
                "places objects on every PE. Use GreedyRefineCentralLB or GreedyCentralLB "
                "with set_avail_vector [combo M88]\n",
                (int)p);
  }
  // Equal scores go to the earlier object in the root's list
  // (MetricComm::selectPass), so each PE sends its objects in id order, not in
  // the order they arrived on it.
  std::vector<LDObjData> objsOut = stats->objData;
  std::sort(objsOut.begin(), objsOut.end(), [](const LDObjData& a, const LDObjData& b) {
    return a.omID() != b.omID() ? a.omID() < b.omID() : a.objID() < b.objID();
  });
  // A record names the PE its first send of the interval went to, which after a
  // migration can be the receiver's previous PE; the root reads the process
  // from it, so name where this PE's location table has the receiver now.
  std::vector<LDCommData> comm;
  if (numProcs > 1) comm = stats->commData;
  CkGroupID lastOm;
  const CkLocMgr* mgr = nullptr;
  int refreshed = 0, objRecords = 0;
  for (LDCommData& rec : comm)
  {
    if (rec.from_proc() || rec.recv_type() != LD_OBJ_MSG) continue;
    LDObjKey dest = rec.receiver.get_destObj();
    if (mgr == nullptr || !(dest.omID().id == lastOm))
    {
      lastOm = dest.omID().id;
      mgr = dynamic_cast<const CkLocMgr*>(static_cast<IrrGroup*>(CkLocalBranch(lastOm)));
    }
#if CMK_GLOBAL_LOCATION_UPDATE
    const CmiUInt8 eid = ck::ObjID(dest.objID()).getElementID();  // see CkLocMgr::lbObjID
#else
    const CmiUInt8 eid = dest.objID();
#endif
    const int pe = mgr != nullptr ? mgr->whichPe(eid) : -1;
    objRecords++;
    if (pe < 0 || pe >= CkNumPes() || pe == rec.receiver.lastKnown()) continue;
    rec.receiver.init_objmsg(dest.omID(), dest.objID(), pe);
    refreshed++;
  }
  if (_lb_args.debug() >= 2 && numProcs > 1)
    CkPrintf("[DiffusionLB] step %d PE %d: receiver PE updated in %d of %d record(s)\n", step(),
             CkMyPe(), refreshed, objRecords);
  thisProxy[procRoot].ReceiveStats(CkMyPe(), stats->total_walltime, objsOut, comm);
}

// Root: the process's statistics, in PE order once every PE's are in (each
// PE's objects in id order, as Strategy sends them).
void DiffusionLB::ReceiveStats(int pe, double walltime,
                               std::vector<LDObjData> objsIn,
                               std::vector<LDCommData> comm)
{
  if (statsReceived == 0)
  {
    statsByRank.assign(procSize, std::vector<LDObjData>());
    commByRank.assign(procSize, std::vector<LDCommData>());
    period = 0.0;
  }
  const int r = pe - procRoot;
  CkAssert(r >= 0 && r < procSize);
  statsByRank[r] = std::move(objsIn);
  commByRank[r] = std::move(comm);
  period = std::max(period, walltime);
  if (++statsReceived < procSize) return;
  statsReceived = 0;

  objData.clear();
  objPe.clear();
  commData.clear();
  for (int k = 0; k < procSize; k++)
  {
    for (const LDObjData& od : statsByRank[k])
    {
      objData.push_back(od);
      objPe.push_back(procRoot + k);
    }
    commData.insert(commData.end(), commByRank[k].begin(), commByRank[k].end());
  }
  statsByRank.clear();
  commByRank.clear();
  countCommToProcs();

  // The step's state. Nothing of the step reaches a root before this: tokens
  // and placements follow the rounds, which need this root's loads.
  departing.assign(objData.size(), 0);
  arrivals.clear();
  tokensReceived = placementsReceived = 0;
  acrossDone = withinDone = false;
  ordersByRank.assign(procSize, std::vector<DiffusionPlacement>());
  arrivalsByRank.assign(procSize, 0);
  crossOut = crossIn = withinMoves = 0;

  sumHost = maxHost = sumDev = maxDev = 0.0;
  for (const LDObjData& od : objData)
  {
    const double h = od.wallTime, g = lbObjDeviceLoad(od);
    sumHost += h;
    maxHost = std::max(maxHost, h);
    sumDev += g;
    maxDev = std::max(maxDev, g);
  }
  dimCrit = LBCriticality();  // the sums start at 0; runStep adds this root's last
  dimCrit.maxHost = maxHost;
  dimCrit.maxDev = maxDev;
  dimCrit.pes = procSize;
  dimCrit.gpus = 1;  // one device per process
  dimCrit.period = period;
  if (!graphCached)
  {
    std::vector<int> candProcs;
    std::vector<double> candBytes;
    for (const std::pair<int, double>& c :
         diffusionGraphCandidates(myProc, _lb_args.diffusionNumNbors(), bytesTo))
    {
      candProcs.push_back(c.first);
      candBytes.push_back(c.second);
    }
    thisProxy[0].graphCandidates(myProc, candProcs, candBytes);
  }
  stepNo++;
  thisProxy[CkMyPe()].runStep();
}

// PE 0, first step: the neighbour graph from every root's candidates, built
// once and sent to every root with its added edges marked.
void DiffusionLB::graphCandidates(int proc, std::vector<int> candProcs,
                                  std::vector<double> candBytes)
{
  if (graphReports == 0) graphCand.assign(numProcs, std::vector<std::pair<int, double>>());
  for (size_t k = 0; k < candProcs.size() && k < candBytes.size(); k++)
    graphCand[proc].push_back(std::make_pair(candProcs[k], candBytes[k]));
  if (++graphReports < numProcs) return;
  graphReports = 0;
  std::vector<std::vector<char>> bridge;
  const std::vector<std::vector<int>> graph =
      diffusionBuildGraph(numProcs, _lb_args.diffusionNumNbors(), graphCand, &bridge);
  graphCand.clear();
  for (int p = 0; p < numProcs; p++)
    thisProxy[rootOf(p)].ReceiveGraph(graph[p],
                                      std::vector<int>(bridge[p].begin(), bridge[p].end()));
}

// PE 0, the top of the tree: which dimension the rounds diffuse, the same for
// every process, and the mean process load in it.
void DiffusionLB::stepVerdict()
{
  if (dimCrit.gpus != numProcs || dimCrit.pes != CkNumPes())
    CkAbort("DiffusionLB: step totals from %d of %d processes, %d of %d PEs\n", dimCrit.gpus,
            numProcs, dimCrit.pes, CkNumPes());
  const bool device = lbResolveDeviceDim(dimCrit);
  const double avg = (device ? dimCrit.sumDev : dimCrit.sumHost) / numProcs;
  if (_lb_args.debug() >= 1)
  {
    CkPrintf("[DiffusionLB] step %d: diffusing %s time over %d process(es), mean %.6f\n", step(),
             lbLoadDimName(device), numProcs, avg);
    lbPrintExplained("[DiffusionLB]", dimCrit);
  }
  applyStepVerdict(device ? 1 : 0, avg);
}

// Root: the step's verdict, passed on to this root's children in the tree.
void DiffusionLB::applyStepVerdict(int device, double avg)
{
  for (int c = 2 * myProc + 1; c <= 2 * myProc + 2 && c < numProcs; c++)
    thisProxy[rootOf(c)].stepDown(stepNo, device, avg);
  deviceDim = (device != 0);
  globalAvg = avg;
}

// Root: the objects' loads in the chosen dimension, then the rounds, or with
// one process the placement within it.
void DiffusionLB::startRounds()
{
  const bool priced = diffusionCostCfg.calibrated;
  const DiffusionCostModel model(diffusionCostCfg);
  const double lifetime = std::max(1.0, diffusionCostCfg.placementLifetimeIntervals);
  objs.assign(objData.size(), DiffusionObj());
  myLoad = 0.0;
  for (size_t i = 0; i < objData.size(); i++)
  {
    const LDObjData& od = objData[i];
    DiffusionObj& o = objs[i];
    o.host = od.wallTime;
    o.dev = lbObjDeviceLoad(od);
    o.load = deviceDim ? o.dev : o.host;
    o.migratable = od.migratable;
    o.migrateCost = priced ? model.migrateCost(od) / lifetime : 0.0;
    myLoad += o.load;
  }

  if (numProcs == 1)
  {
    neighborCount = 0;
    acrossDone = true;
    maybeStartWithin();
    return;
  }
  thisProxy[CkMyPe()].pseudoRounds();
}

int DiffusionLB::findNborIdx(int proc) const
{
  for (int i = 0; i < (int)neighbors.size(); i++)
    if (neighbors[i] == proc) return i;
  return -1;
}

// Root: bytes this process's objects sent to each process last interval. The
// statistics hold the sends only.
void DiffusionLB::countCommToProcs()
{
  bytesTo.assign(numProcs, 0.0);
  for (const LDCommData& rec : commData)
  {
    if (rec.from_proc() || rec.recv_type() != LD_OBJ_MSG) continue;
    const int toPe = rec.receiver.lastKnown();
    if (toPe < 0 || toPe >= CkNumPes()) continue;
    const int toProc = CkNodeOf(toPe);
    if (toProc != myProc) bytesTo[toProc] += rec.bytes;
  }
}

void DiffusionLB::initRounds()
{
  neighborCount = (int)neighbors.size();
  loadNeighbors.assign(neighborCount, 0.0);
  toSendLoad.assign(neighborCount, 0.0);
  prevRoundToSend.assign(neighborCount, 0.0);
  nborHostPerPe.assign(neighborCount, 0.0);
  nborDev.assign(neighborCount, 0.0);
  nborPes.assign(neighborCount, procSize);
  nborObjs.assign(neighborCount, 0);
  myPseudoLoad = prevPseudoLoad = myLoad;
  pseudoItr = 0;
  pseudoConverged = false;
  if (_lb_args.debug() >= 2)
  {
    std::string s;
    for (int n : neighbors) s += " " + std::to_string(n);
    CkPrintf("[DiffusionLB] process %d: load %.6f, neighbours%s\n", myProc, myLoad, s.c_str());
  }
}

// Whether this process's objects sent anything to neighbour nbor's last
// interval.
bool DiffusionLB::nborCommAdjacent(int nbor) const { return bytesTo[neighbors[nbor]] > 0.0; }

// Load flows to a neighbour on an added edge (not from communication), and otherwise
// only to one this process communicates with or that holds no objects, unless
// no neighbour is either.
bool DiffusionLB::nborFlowAdjacent(int nbor) const
{
  if (nborBridge[nbor]) return true;
  auto borders = [&](int j) { return nborObjs[j] == 0 || nborCommAdjacent(j); };
  if (borders(nbor)) return true;
  for (int j = 0; j < neighborCount; j++)
    if (borders(j)) return false;
  return true;
}

// Root: the step time the plan brings this process and its neighbours to, in
// seconds: the larger of the means of the two dimensions (host time per PE,
// device time per process), plus the floor.
double DiffusionLB::stepTarget() const
{
  double diffused = myPseudoLoad;
  double other = deviceDim ? sumHost / procSize : sumDev;
  for (int i = 0; i < neighborCount; i++)
  {
    diffused += loadNeighbors[i];
    other += deviceDim ? nborHostPerPe[i] : nborDev[i];
  }
  diffused /= neighborCount + 1;
  other /= neighborCount + 1;
  return std::max(deviceDim ? diffused : diffused / procSize, other) *
         (1.0 + _lb_args.diffusionMinImbalance());
}

// Root, once per round: the round's flows, sent to the neighbours.
void DiffusionLB::pseudoLoadBalancing()
{
  const double minImb = _lb_args.diffusionMinImbalance();
  std::vector<char> flowAdjacent(neighborCount, 1);
  for (int i = 0; i < neighborCount; i++) flowAdjacent[i] = nborFlowAdjacent(i) ? 1 : 0;

  // No flow to a neighbour already above the step target in the dimension
  // not diffused.
  const double limit = stepTarget();
  for (int i = 0; i < neighborCount; i++)
    if ((deviceDim ? nborHostPerPe[i] : nborDev[i]) > limit) flowAdjacent[i] = 0;

  std::vector<double> thisRound;
  diffusionRoundFlows(myLoad, myPseudoLoad, minImb, _lb_args.diffusionBeta(), loadNeighbors,
                      flowAdjacent, toSendLoad, prevRoundToSend, thisRound, globalAvg);
  for (int i = 0; i < neighborCount; i++)
  {
    toSendLoad[i] += thisRound[i];
    prevRoundToSend[i] = thisRound[i];
    myPseudoLoad -= thisRound[i];
    thisProxy[rootOf(neighbors[i])].PseudoLoad(pseudoItr, thisRound[i], myProc);
  }
}

// Root: the objects that leave the process, chosen against the rounds' plan,
// handed to the neighbours as tokens: one message to each neighbour, empty or
// not.
void DiffusionLB::acrossProcess()
{
  const int n = (int)objs.size();

  // The communication graph of the process's objects.
  std::unordered_map<LDObjKey, int, LDObjKeyHash> index;
  for (int i = 0; i < n; i++)
  {
    LDObjKey k;
    k.omID() = objData[i].omID();
    k.objID() = objData[i].objID();
    index[k] = i;
  }
  auto indexOf = [&](const LDObjKey& k) {
    const auto it = index.find(k);
    return it == index.end() ? -1 : it->second;
  };
  DiffusionCommGraph comm;
  comm.reset(n, neighborCount);
  for (const LDCommData& rec : commData)
  {
    if (rec.from_proc() || rec.recv_type() != LD_OBJ_MSG) continue;
    const int from = indexOf(rec.sender);
    if (from < 0) continue;
    const int toPe = rec.receiver.lastKnown();
    if (toPe < 0 || toPe >= CkNumPes()) continue;
    const int toProc = CkNodeOf(toPe);
    if (toProc == myProc)
    {
      comm.internalBytes[from] += rec.bytes;
      comm.internalMsgs[from] += rec.messages;
      const int to = indexOf(rec.receiver.get_destObj());
      if (to < 0) continue;
      comm.internalBytes[to] += rec.bytes;
      comm.internalMsgs[to] += rec.messages;
      comm.localEdges[to].push_back({from, (double)rec.bytes, (double)rec.messages});
      comm.localEdges[from].push_back({to, (double)rec.bytes, (double)rec.messages});
    }
    else
    {
      // The stats hold the sends only; the reverse direction counts the same.
      const int nb = findNborIdx(toProc);
      if (nb < 0) continue;
      comm.externalBytes[nb][from] += 2.0 * rec.bytes;
      comm.externalMsgs[nb][from] += 2.0 * rec.messages;
    }
  }

  std::vector<DiffusionTier> nborTier(neighborCount);
  for (int i = 0; i < neighborCount; i++)
    nborTier[i] = DiffusionCostConfig::tierBetween(procRoot, rootOf(neighbors[i]));
  // The rounds' quotas, each at least about one object (diffusionConcentrateQuotas).
  const std::vector<double> quota = diffusionConcentrateQuotas(
      toSendLoad, objs.empty() ? 0.0 : diffusionMinQuotaObjects() * myLoad / objs.size());
  MetricComm metric(objs, comm, quota, &diffusionCostCfg, DIFF_TIER_INTRA_PROCESS, nborTier);

  // What a neighbour may take in the dimension not diffused, up to the step
  // target.
  {
    const double inf = std::numeric_limits<double>::max();
    std::vector<double> capH(neighborCount, inf), capG(neighborCount, inf);
    const double limit = stepTarget();
    for (int i = 0; i < neighborCount; i++)
    {
      if (deviceDim)
        capH[i] = std::max(0.0, limit - nborHostPerPe[i]) * nborPes[i];
      else
        capG[i] = std::max(0.0, limit - nborDev[i]);
    }
    metric.setReceiverCapacity(capH, capG);
  }

  double planOut = 0.0;
  for (double q : quota)
    if (q > 0.0) planOut += q;
  double remaining = std::min(planOut, myLoad);
  double maxShed = std::numeric_limits<double>::max();
  if (_lb_args.diffusionMaxMoveFrac() < 1.0)
  {
    double migLoad = 0.0;
    for (const DiffusionObj& o : objs)
      if (o.migratable) migLoad += o.load;
    maxShed = _lb_args.diffusionMaxMoveFrac() * migLoad;
  }

  std::vector<DiffusionMove> moves;
  double shed = 0.0;
  bool capReached = false;
  diffusionSelectMoves(metric, objs, quota, remaining, maxShed, moves, shed, capReached);

  std::vector<std::vector<DiffusionToken>> tokens(neighborCount);
  for (const DiffusionMove& mv : moves)
  {
    departing[mv.obj] = 1;
    tokens[mv.nbor].push_back(DiffusionToken{objData[mv.obj].handle, objPe[mv.obj],
                                             objs[mv.obj].load, objs[mv.obj].host,
                                             objs[mv.obj].dev});
  }
  crossOut = (int)moves.size();
  if (_lb_args.debug() >= 2)
    CkPrintf("[DiffusionLB] process %d: plan out %.6f, shed %.6f in %d object(s)%s; %d priced "
             "out, %d refused by the receiver check\n",
             myProc, planOut, shed, crossOut, capReached ? " (cap reached)" : "",
             metric.rejectedCount(), metric.slackRefusals);
  for (int i = 0; i < neighborCount; i++)
    thisProxy[rootOf(neighbors[i])].ReceiveTokens(myProc, tokens[i]);
  acrossDone = true;
  maybeStartWithin();
}

void DiffusionLB::ReceiveTokens(int fromProc, std::vector<DiffusionToken> tokens)
{
  CkAssert(findNborIdx(fromProc) >= 0);
  arrivals.insert(arrivals.end(), tokens.begin(), tokens.end());
  crossIn += (int)tokens.size();
  tokensReceived++;
  maybeStartWithin();
}

// The within-process phase starts once this process has sent its tokens and
// has every neighbour's.
void DiffusionLB::maybeStartWithin()
{
  if (!acrossDone || tokensReceived < neighborCount) return;
  acrossDone = false;
  withinProcess();
}

// Root: every object the process now holds, staying or arriving, on a PE of
// the process; the arrivals' PEs go back to the neighbours that sent them.
void DiffusionLB::withinProcess()
{
  // In id order, not in the order the neighbours' tokens came.
  std::sort(arrivals.begin(), arrivals.end(), [](const DiffusionToken& a, const DiffusionToken& b) {
    return a.handle.omID() != b.handle.omID() ? a.handle.omID() < b.handle.omID()
                                              : a.handle.objID() < b.handle.objID();
  });
  std::vector<double> load;
  std::vector<int> current;
  std::vector<char> movable;
  std::vector<int> local;  // object index of each local entry
  for (int i = 0; i < (int)objData.size(); i++)
  {
    if (departing[i]) continue;
    local.push_back(i);
    load.push_back(objs[i].host);
    current.push_back(objPe[i] - procRoot);
    movable.push_back(objData[i].migratable ? 1 : 0);
  }
  for (const DiffusionToken& t : arrivals)
  {
    load.push_back(t.host);
    current.push_back(-1);
    movable.push_back(1);
  }
  const std::vector<int> rank = diffusionWithinAllocate(
      load, current, movable, procSize, _lb_args.diffusionWithinTolerance());

  for (size_t e = 0; e < local.size(); e++)
  {
    const int i = local[e];
    const int dest = procRoot + rank[e];
    arrivalsByRank[rank[e]] += (dest != objPe[i]);
    if (dest == objPe[i]) continue;
    ordersByRank[objPe[i] - procRoot].push_back(DiffusionPlacement{objData[i].handle, objPe[i], dest});
    withinMoves++;
  }
  std::vector<std::vector<DiffusionPlacement>> placements(neighborCount);
  for (size_t a = 0; a < arrivals.size(); a++)
  {
    const DiffusionToken& t = arrivals[a];
    const int r = rank[local.size() + a];
    arrivalsByRank[r]++;
    const int nb = findNborIdx(CkNodeOf(t.donorPe));
    CkAssert(nb >= 0);
    placements[nb].push_back(DiffusionPlacement{t.handle, t.donorPe, procRoot + r});
  }
  for (int i = 0; i < neighborCount; i++)
    thisProxy[rootOf(neighbors[i])].ReceivePlacements(myProc, placements[i]);
  withinDone = true;
  maybeSendOrders();
}

// Root: where a neighbour placed the objects this process sent it.
void DiffusionLB::ReceivePlacements(int fromProc, std::vector<DiffusionPlacement> placements)
{
  for (const DiffusionPlacement& p : placements)
  {
    CkAssert(p.fromPe >= procRoot && p.fromPe < procRoot + procSize &&
             CkNodeOf(p.toPe) == fromProc);
    ordersByRank[p.fromPe - procRoot].push_back(p);
  }
  placementsReceived++;
  maybeSendOrders();
}

// Root: once its own placement is done and every neighbour has placed what
// it was sent, each PE of the process gets its moves and its arrival count.
void DiffusionLB::maybeSendOrders()
{
  if (!withinDone || placementsReceived < neighborCount) return;
  withinDone = false;
  if (_lb_args.debug() >= 1)
    CkPrintf("[DiffusionLB] step %d process %d: load %.6f, %d object(s) out, %d in, %d moved "
             "within the process\n",
             step(), myProc, myLoad, crossOut, crossIn, withinMoves);
  for (int r = 0; r < procSize; r++)
    thisProxy[procRoot + r].ReceiveOrders(ordersByRank[r], arrivalsByRank[r]);
  ordersByRank.clear();
  arrivalsByRank.clear();
  arrivals.clear();
}

// Every PE: its moves go through DistBaseLB, which ends the step on the move
// ledger (default) or on the arrival count (under +LBNoSyncResume).
void DiffusionLB::ReceiveOrders(std::vector<DiffusionPlacement> moves, int arrivalCount)
{
  LBMigrateMsg* msg = new ((int)moves.size(), 0, 0, 0) LBMigrateMsg;
  msg->n_moves = (int)moves.size();
  for (size_t k = 0; k < moves.size(); k++)
  {
    CkAssert(moves[k].fromPe == CkMyPe());
    MigrateInfo& m = msg->moves[k];
    m.index = -1;
    m.obj = moves[k].handle;
    m.from_pe = moves[k].fromPe;
    m.to_pe = moves[k].toPe;
  }
  migrates_expected = arrivalCount;
  ProcessMigrationDecision(msg);
}

#include "DiffusionLB.def.h"
