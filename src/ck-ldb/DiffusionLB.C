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
#include <map>
#include <string>
#include <unordered_map>

#include "DiffusionFlow.h"
#include "DiffusionGraph.h"
#include "DiffusionPasses.h"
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
  rootSync = stepSync = 0;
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
  subMaxProcHost = subMaxProcDev = 0.0;
  startLoad = 0.0;
  passCap = 1;
  runPasses = false;
  passNo = 0;
  passesDone = true;
  keepPass = 0;
  stopRule = "";
  roundBase = 0;
  passHost = passDev = 0.0;
  migLoad = ownAwayLoad = 0.0;
  pass1Max = heldBytesAll = 0.0;
  placementsExpected = placementsReceived = 0;
  withinDone = ordersSent = false;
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
  thisProxy[procRoot].ReceiveStats(CkMyPe(), stats->total_walltime,
                                   LBManager::stepSyncBit() ? 1 : 0, stats->objData,
                                   numProcs > 1 ? stats->commData : std::vector<LDCommData>());
}

// Root: the process's statistics, in PE order once every PE's are in.
void DiffusionLB::ReceiveStats(int pe, double walltime, int syncBit,
                               std::vector<LDObjData> objsIn,
                               std::vector<LDCommData> comm)
{
  if (statsReceived == 0)
  {
    statsByRank.assign(procSize, std::vector<LDObjData>());
    commByRank.assign(procSize, std::vector<LDCommData>());
    period = 0.0;
    rootSync = 0;
  }
  const int r = pe - procRoot;
  CkAssert(r >= 0 && r < procSize);
  statsByRank[r] = std::move(objsIn);
  commByRank[r] = std::move(comm);
  period = std::max(period, walltime);
  rootSync |= syncBit;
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
  received.clear();
  receivedHere.clear();
  knownProc.clear();
  passLog.clear();
  placementsExpected = placementsReceived = 0;
  placedCount.assign(objData.size(), 0);
  withinDone = ordersSent = false;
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
  dimCrit = LBCriticality();
  dimCrit.sumHost = sumHost;
  dimCrit.maxHost = maxHost;
  dimCrit.sumDev = sumDev;
  dimCrit.maxDev = maxDev;
  dimCrit.pes = procSize;
  dimCrit.gpus = 1;  // one device per process
  dimCrit.period = period;
  subMaxProcHost = sumHost;
  subMaxProcDev = sumDev;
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
// every process, the mean process load in it and the step's sync bit.
void DiffusionLB::stepVerdict()
{
  if (dimCrit.gpus != numProcs || dimCrit.pes != CkNumPes())
    CkAbort("DiffusionLB: step totals from %d of %d processes, %d of %d PEs\n", dimCrit.gpus,
            numProcs, dimCrit.pes, CkNumPes());
  const bool device = lbResolveDeviceDim(dimCrit);
  const double avg = (device ? dimCrit.sumDev : dimCrit.sumHost) / numProcs;
  const double smax = device ? subMaxProcDev : subMaxProcHost;
  const bool passes =
      numProcs > 1 && diffusionPassesNeeded(smax, avg, _lb_args.diffusionMinImbalance());
  if (_lb_args.debug() >= 1)
  {
    CkPrintf("[DiffusionLB] step %d: diffusing %s time over %d process(es), mean %.6f\n", step(),
             lbLoadDimName(device), numProcs, avg);
    lbPrintExplained("[DiffusionLB]", dimCrit);
    if (numProcs > 1 && !passes)
      CkPrintf("[DiffusionLB] step %d: largest process %.6f of the mean, within the target: "
               "0 passes\n",
               step(), avg > 0.0 ? smax / avg : 0.0);
  }
  applyStepVerdict(device ? 1 : 0, avg, rootSync, passes ? 1 : 0);
}

// Root: the step's verdict, passed on to this root's children in the tree.
void DiffusionLB::applyStepVerdict(int device, double avg, int syncBit, int passes)
{
  for (int c = 2 * myProc + 1; c <= 2 * myProc + 2 && c < numProcs; c++)
    thisProxy[rootOf(c)].stepDown(stepNo, device, avg, syncBit, passes);
  deviceDim = (device != 0);
  globalAvg = avg;
  stepSync = syncBit;
  runPasses = (passes != 0);
}

// Root: the objects' loads in the chosen dimension, then the passes, or with
// one process or no pass to run the placement within the process.
void DiffusionLB::startRounds()
{
  const bool priced = diffusionCostCfg.calibrated;
  const DiffusionCostModel model(diffusionCostCfg);
  const double lifetime = std::max(1.0, diffusionCostCfg.placementLifetimeIntervals);
  objs.assign(objData.size(), DiffusionObj());
  myLoad = 0.0;
  migLoad = 0.0;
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
    if (o.migratable) migLoad += o.load;
  }
  startLoad = myLoad;
  passCap = _lb_args.diffusionPasses();
  passNo = 0;
  keepPass = 0;
  if (numProcs > 1 && _lb_args.debug() >= 2)
  {
    std::string s;
    for (int n : neighbors) s += " " + std::to_string(n);
    CkPrintf("[DiffusionLB] process %d: load %.6f, neighbours%s\n", myProc, myLoad, s.c_str());
  }

  // Cleared on every step, so that a placement on a step without passes
  // meets the abort for an object the root does not hold.
  ownIndex.clear();
  if (numProcs == 1 || !runPasses)
  {
    neighborCount = numProcs == 1 ? 0 : (int)neighbors.size();
    finishPasses();
    return;
  }

  // Key -> own object. An object can appear in the statistics of two PEs of
  // the process when it migrated between them while their statistics were
  // taken (DistBaseLB takes each PE's at its own barrier). Its placement and
  // its return are found by key, so only the later entry may leave the
  // process; the earlier one stays where it is and in the sums, as before.
  ownIndex.reserve(objData.size());
  for (int i = 0; i < (int)objData.size(); i++)
  {
    LDObjKey k;
    k.omID() = objData[i].omID();
    k.objID() = objData[i].objID();
    const auto ins = ownIndex.emplace(k, i);
    if (ins.second) continue;
    DiffusionObj& earlier = objs[ins.first->second];
    if (earlier.migratable) migLoad -= earlier.load;
    earlier.migratable = false;
    ins.first->second = i;
  }
  // With more than one pass, each own object's sent records, for its tokens
  // and the plan's bytes.
  ownRecs.clear();
  if (passCap > 1)
  {
    ownRecs.assign(objData.size(), std::vector<int>());
    for (int k = 0; k < (int)commData.size(); k++)
    {
      const LDCommData& rec = commData[k];
      if (rec.from_proc() || rec.recv_type() != LD_OBJ_MSG) continue;
      const auto from = ownIndex.find(rec.sender);
      if (from != ownIndex.end()) ownRecs[from->second].push_back(k);
    }
  }
  neighborCount = (int)neighbors.size();
  tokensIn.assign(neighborCount, std::vector<DiffusionToken>());
  pseudoItr = 0;
  passesDone = false;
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
  loadNeighbors.assign(neighborCount, 0.0);
  nborFinalLoad.assign(neighborCount, 0.0);
  toSendLoad.assign(neighborCount, 0.0);
  prevRoundToSend.assign(neighborCount, 0.0);
  nborHostPerPe.assign(neighborCount, 0.0);
  nborDev.assign(neighborCount, 0.0);
  nborPes.assign(neighborCount, procSize);
  nborObjs.assign(neighborCount, 0);
  myPseudoLoad = prevPseudoLoad = myLoad;
  pseudoItr = roundBase;
  pseudoConverged = false;
  sendLoadInfo(pseudoItr);
}

// Root: this process's notional load, for round itr, to each neighbour, with
// the plan's host time per PE, device time and object count.
void DiffusionLB::sendLoadInfo(int itr)
{
  for (int i = 0; i < neighborCount; i++)
    thisProxy[rootOf(neighbors[i])].ReceiveLoadInfo(itr, myPseudoLoad, myProc,
                                                    passHost / procSize, passDev, procSize,
                                                    (int)heldObjs.size());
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
  double other = deviceDim ? passHost / procSize : passDev;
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

static LDObjKey keyOf(const LDObjHandle& h)
{
  LDObjKey k;
  k.omID() = h.omID();
  k.objID() = h.objID();
  return k;
}

// Root: the plan as the selection reads it: own objects that have not left,
// in their order, then the objects received in earlier passes that are still
// here, in the order they arrived (neighbour order within a pass). Its load
// and totals are summed in that order, so they do not depend on the order in
// which messages arrived.
void DiffusionLB::buildHeld()
{
  heldRef.clear();
  heldObjs.clear();
  heldIndex.clear();
  myLoad = passHost = passDev = ownAwayLoad = 0.0;
  for (int i = 0; i < (int)objs.size(); i++)
  {
    if (departing[i])
    {
      ownAwayLoad += objs[i].load;
      continue;
    }
    LDObjKey k;
    k.omID() = objData[i].omID();
    k.objID() = objData[i].objID();
    heldIndex[k] = (int)heldRef.size();
    heldRef.push_back(i);
    heldObjs.push_back(objs[i]);
    myLoad += objs[i].load;
    passHost += objs[i].host;
    passDev += objs[i].dev;
  }
  for (int r = 0; r < (int)received.size(); r++)
  {
    if (!receivedHere[r]) continue;
    const DiffusionToken& t = received[r];
    heldIndex[keyOf(t.handle)] = (int)heldRef.size();
    heldRef.push_back(-(r + 1));
    DiffusionObj o;
    o.load = t.load;
    o.host = t.host;
    o.dev = t.dev;
    o.migratable = true;
    o.migrateCost = t.migrateCost;
    heldObjs.push_back(o);
    myLoad += o.load;
    passHost += o.host;
    passDev += o.dev;
  }
}

// The process this root places the receiver of an own object's record on:
// where the plan moved it, if this root knows, else where the statistics say
// it is; -1 if unknown.
int DiffusionLB::recordProc(const LDCommData& rec) const
{
  const auto it = knownProc.find(rec.receiver.get_destObj());
  if (it != knownProc.end()) return it->second;
  const int toPe = rec.receiver.lastKnown();
  if (toPe < 0 || toPe >= CkNumPes()) return -1;
  return CkNodeOf(toPe);
}

// The same for a record a received object carries.
int DiffusionLB::edgeProc(const DiffusionTokenEdge& e) const
{
  const auto it = knownProc.find(e.partner);
  if (it != knownProc.end()) return it->second;
  if (heldIndex.count(e.partner)) return myProc;
  return e.partnerProc;
}

// The sent records of plan entry h, with the process this root places each
// partner on, for the token that hands it on: where this root moved it, else
// here if it is in the plan, else where the statistics (or the record the
// token brought) say.
std::vector<DiffusionTokenEdge> DiffusionLB::tokenEdges(int h) const
{
  std::vector<DiffusionTokenEdge> edges;
  if (heldRef[h] >= 0)
    for (int k : ownRecs[heldRef[h]])
    {
      const LDCommData& rec = commData[k];
      const LDObjKey partner = rec.receiver.get_destObj();
      const int proc =
          !knownProc.count(partner) && heldIndex.count(partner) ? myProc : recordProc(rec);
      edges.push_back(DiffusionTokenEdge{partner, (double)rec.bytes, (double)rec.messages, proc});
    }
  else
    for (const DiffusionTokenEdge& e : received[-heldRef[h] - 1].edges)
      edges.push_back(DiffusionTokenEdge{e.partner, e.bytes, e.msgs, edgeProc(e)});
  return edges;
}

// Root: the start of a pass: the plan, the bytes it sends each process (in
// the first pass those of the statistics), and the loads for round 0.
void DiffusionLB::beginPass()
{
  passNo++;
  roundBase = passNo == 1 ? 0 : pseudoItr + 1;
  passLog.clear();
  // From pass 2 the plan is the one applyPass built at the end of the pass
  // before.
  if (passNo == 1) buildHeld();
  if (passCap > 1) heldRefAtStart = heldRef;
  if (passNo > 1)
  {
    bytesTo.assign(numProcs, 0.0);
    for (int h = 0; h < (int)heldRef.size(); h++)
    {
      if (heldRef[h] >= 0)
        for (int k : ownRecs[heldRef[h]])
        {
          const LDCommData& rec = commData[k];
          const int p = heldIndex.count(rec.receiver.get_destObj()) ? myProc : recordProc(rec);
          if (p >= 0 && p != myProc) bytesTo[p] += rec.bytes;
        }
      else
        for (const DiffusionTokenEdge& e : received[-heldRef[h] - 1].edges)
        {
          const int p = edgeProc(e);
          if (p >= 0 && p != myProc) bytesTo[p] += e.bytes;
        }
    }
  }
  initRounds();
}

// Root: the objects that leave the plan in this pass, chosen against the
// rounds' plan, handed to the neighbours as tokens: one message to each
// neighbour, empty or not.
void DiffusionLB::acrossProcess()
{
  const int n = (int)heldObjs.size();

  // The communication graph of the plan's objects: the own objects' records
  // in the order of the statistics, then the records the received ones carry.
  DiffusionCommGraph comm;
  comm.reset(n, neighborCount);
  auto addRecord = [&](int from, const LDObjKey& partner, double bytes, double msgs, int toProc) {
    if (toProc == myProc)
    {
      comm.internalBytes[from] += bytes;
      comm.internalMsgs[from] += msgs;
      const auto it = heldIndex.find(partner);
      if (it == heldIndex.end()) return;
      const int to = it->second;
      comm.internalBytes[to] += bytes;
      comm.internalMsgs[to] += msgs;
      comm.localEdges[to].push_back({from, bytes, msgs});
      comm.localEdges[from].push_back({to, bytes, msgs});
    }
    else if (toProc >= 0)
    {
      // The stats hold the sends only; the reverse direction counts the same.
      const int nb = findNborIdx(toProc);
      if (nb < 0) return;
      comm.externalBytes[nb][from] += 2.0 * bytes;
      comm.externalMsgs[nb][from] += 2.0 * msgs;
    }
  };
  for (const LDCommData& rec : commData)
  {
    if (rec.from_proc() || rec.recv_type() != LD_OBJ_MSG) continue;
    const auto from = heldIndex.find(rec.sender);
    if (from == heldIndex.end() || heldRef[from->second] < 0) continue;
    const int toProc = recordProc(rec);
    if (toProc < 0) continue;
    addRecord(from->second, rec.receiver.get_destObj(), (double)rec.bytes, (double)rec.messages,
              toProc);
  }
  for (int h = 0; h < n; h++)
    if (heldRef[h] < 0)
      for (const DiffusionTokenEdge& e : received[-heldRef[h] - 1].edges)
        addRecord(h, e.partner, e.bytes, e.msgs, edgeProc(e));

  std::vector<DiffusionTier> nborTier(neighborCount);
  for (int i = 0; i < neighborCount; i++)
    nborTier[i] = DiffusionCostConfig::tierBetween(procRoot, rootOf(neighbors[i]));
  // The rounds' quotas, each at least about one object (diffusionConcentrateQuotas),
  // and the planned loads of the improvement check, from the rounds' flows.
  const std::vector<double> quota = diffusionConcentrateQuotas(
      toSendLoad, heldObjs.empty() ? 0.0 : diffusionMinQuotaObjects() * myLoad / heldObjs.size());
  const DiffusionPlannedLoads planned = diffusionPlannedLoads(myLoad, toSendLoad, nborFinalLoad);
  if (_lb_args.debug() >= 2)
  {
    std::string s;
    for (double r : planned.receiver) s += " " + std::to_string(r);
    if (passNo > 1)
      CkPrintf("[DiffusionLB] process %d: pass %d planned load %.6f, neighbours without this "
               "process%s\n",
               myProc, passNo, planned.sender, s.c_str());
    else
      CkPrintf("[DiffusionLB] process %d: planned load %.6f, neighbours without this process%s\n",
               myProc, planned.sender, s.c_str());
  }

  // +LBDiffusionMaxMoveFrac caps the load of this process's own objects that
  // leave it in the step; objects received in an earlier pass are counted
  // where they started. Once the cap is spent, own objects stay and received
  // ones may still leave (diffusionSelectMoves).
  double maxShed = std::numeric_limits<double>::max();
  std::vector<char> capped(n, 0);
  for (int h = 0; h < n; h++) capped[h] = heldRef[h] >= 0 ? 1 : 0;
  if (_lb_args.diffusionMaxMoveFrac() < 1.0)
  {
    // The remainder less a tolerance of 1e-9 of the cap: the product and the
    // difference can be fused, which leaves 0.4 x 200 - 80 at 4e-15 and
    // 0.4 x 600 - 210 at 30.000000000000014, and lets one more object go.
    const double cap = _lb_args.diffusionMaxMoveFrac() * migLoad;
    maxShed = cap - ownAwayLoad - 1e-9 * cap;
    if (maxShed < 0.0) maxShed = 0.0;
  }
  MetricComm metric(heldObjs, comm, quota, planned, &diffusionCostCfg, DIFF_TIER_INTRA_PROCESS,
                    nborTier);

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

  std::vector<DiffusionMove> moves;
  double shed = 0.0;
  bool capReached = false;
  diffusionSelectMoves(metric, heldObjs, quota, remaining, maxShed, moves, shed, capReached,
                       &capped);

  // The tokens; the moved objects leave the plan here and join the
  // neighbours' plans when their tokens arrive.
  std::vector<std::vector<DiffusionToken>> tokens(neighborCount);
  std::vector<std::vector<int>> tokenHeld(neighborCount);
  int forwarded = 0;
  for (const DiffusionMove& mv : moves)
  {
    const int h = mv.obj;
    const DiffusionObj& o = heldObjs[h];
    DiffusionToken t;
    t.load = o.load;
    t.host = o.host;
    t.dev = o.dev;
    t.migrateCost = o.migrateCost;
    if (heldRef[h] >= 0)
    {
      const int i = heldRef[h];
      t.handle = objData[i].handle;
      t.donorPe = objPe[i];
      departing[i] = 1;
    }
    else
    {
      const int r = -heldRef[h] - 1;
      t.handle = received[r].handle;
      t.donorPe = received[r].donorPe;
      receivedHere[r] = 0;
      forwarded++;
    }
    knownProc[keyOf(t.handle)] = neighbors[mv.nbor];
    passLog.push_back(
        PassEvent{true, heldRef[h] >= 0, heldRef[h] >= 0 ? heldRef[h] : -heldRef[h] - 1});
    tokens[mv.nbor].push_back(std::move(t));
    tokenHeld[mv.nbor].push_back(h);
  }
  // The records, once every move of the pass is in knownProc, so that a
  // partner handed on in this pass is placed where it goes.
  if (passCap > 1)
    for (int nb = 0; nb < neighborCount; nb++)
      for (size_t k = 0; k < tokens[nb].size(); k++)
        tokens[nb][k].edges = tokenEdges(tokenHeld[nb][k]);
  if (_lb_args.debug() >= 2)
  {
    char pass[32] = "";
    if (passNo > 1) snprintf(pass, sizeof(pass), "pass %d ", passNo);
    CkPrintf("[DiffusionLB] process %d: %splan out %.6f, shed %.6f in %d object(s)%s; %d priced "
             "out, %d refused by the receiver check, %d object(s) kept by the improvement "
             "check\n",
             myProc, pass, planOut, shed, (int)moves.size(), capReached ? " (cap reached)" : "",
             metric.rejectedCount(), metric.slackRefusals, metric.improveRefusals());
    if (forwarded > 0)
      CkPrintf("[DiffusionLB] process %d: pass %d hands on %d object(s) received in earlier "
               "passes\n",
               myProc, passNo, forwarded);
    // Received objects handed on after the cap on own objects was spent.
    int afterCap = 0;
    double own = 0.0;
    bool spent = own >= maxShed;
    for (const DiffusionMove& mv : moves)
    {
      if (capped[mv.obj])
      {
        own += mv.shedLoad;
        spent = own >= maxShed;
      }
      else if (spent)
        afterCap++;
    }
    if (afterCap > 0)
      CkPrintf("[DiffusionLB] process %d: pass %d hands on %d object(s) received in earlier "
               "passes after its cap was reached\n",
               myProc, passNo, afterCap);
  }
  for (int i = 0; i < neighborCount; i++)
    thisProxy[rootOf(neighbors[i])].ReceiveTokens(passNo, myProc, tokens[i]);
}

// Root: the pass's tokens join the plan, in neighbour order; an own object
// that comes back is no longer departing. Then this process's report for the
// verdict: its plan's load and the bytes of the records it holds, in all and
// between two objects it holds.
void DiffusionLB::applyPass()
{
  int moved = 0;
  for (const PassEvent& e : passLog)
    if (e.sent) moved++;
  for (int nb = 0; nb < neighborCount; nb++)
  {
    for (DiffusionToken& t : tokensIn[nb])
    {
      const LDObjKey k = keyOf(t.handle);
      if (CkNodeOf(t.donorPe) == myProc)
      {
        const auto it = ownIndex.find(k);
        if (it == ownIndex.end() || !departing[it->second])
          CkAbort("DiffusionLB: process %d got back an object it did not hand on\n", myProc);
        departing[it->second] = 0;
        knownProc.erase(k);
        passLog.push_back(PassEvent{false, true, it->second});
      }
      else
      {
        knownProc[k] = myProc;
        passLog.push_back(PassEvent{false, false, (int)received.size()});
        received.push_back(std::move(t));
        receivedHere.push_back(1);
      }
    }
    tokensIn[nb].clear();
  }
  if (passCap <= 1) return;

  buildHeld();
  DiffusionPassReport& r = passReport;
  r = DiffusionPassReport();
  r.maxLoad = myLoad;
  r.moved = moved;
  r.load = myLoad;
  for (int h = 0; h < (int)heldRef.size(); h++)
  {
    if (heldRef[h] >= 0)
      for (int k : ownRecs[heldRef[h]])
      {
        const LDCommData& rec = commData[k];
        r.heldBytes += rec.bytes;
        if (heldIndex.count(rec.receiver.get_destObj())) r.internalBytes += rec.bytes;
      }
    else
      for (const DiffusionTokenEdge& e : received[-heldRef[h] - 1].edges)
      {
        r.heldBytes += e.bytes;
        if (heldIndex.count(e.partner)) r.internalBytes += e.bytes;
      }
  }
}

// Root: this process's report and its children's, added in that order (so
// that the sums are the same in every run), to its parent; on PE 0 the total.
void DiffusionLB::combinePassReports()
{
  DiffusionPassReport t = passReport;
  if (2 * myProc + 1 < numProcs) t.add(childReport[0]);
  if (2 * myProc + 2 < numProcs) t.add(childReport[1]);
  if (myProc != 0)
    thisProxy[rootOf((myProc - 1) / 2)].passUp(passNo, myProc, t);
  else
    passTotal = t;
}

// Root: the pass's totals down the tree, and the verdict every root takes on
// them (diffusionPassVerdict).
void DiffusionLB::passVerdict()
{
  for (int c = 2 * myProc + 1; c <= 2 * myProc + 2 && c < numProcs; c++)
    thisProxy[rootOf(c)].passDown(passNo, passTotal);
  DiffusionPassStats s;
  s.maxLoad = passTotal.maxLoad;
  s.cut = passTotal.heldBytes - passTotal.internalBytes;
  s.moved = passTotal.moved;
  // The verdict reads the plan before the pass only from pass 2 on.
  if (passNo == 1)
  {
    prevStats = s;
    pass1Max = s.maxLoad;
    heldBytesAll = passTotal.heldBytes;
  }
  // The plan holds every object's load and every record once.
  const double total = globalAvg * numProcs;
  if (myProc == 0 && (std::fabs(passTotal.load - total) > 1e-9 * std::max(total, 1e-300) ||
                      passTotal.heldBytes != heldBytesAll))
    CkAbort("DiffusionLB: the plan after pass %d holds load %.17g and %.17g record bytes; the "
            "step has %.17g and %.17g\n",
            passNo, passTotal.load, passTotal.heldBytes, total, heldBytesAll);
  const DiffusionPassVerdict v = diffusionPassVerdict(
      prevStats, s, passNo, passCap, globalAvg * (1.0 + _lb_args.diffusionMinImbalance()));
  if (myProc == 0 && _lb_args.debug() >= 1)
    CkPrintf("[DiffusionLB] step %d pass %d: largest process %.6f of the mean, cut %.0f bytes, "
             "%.0f object(s) handed on\n",
             step(), passNo, globalAvg > 0.0 ? s.maxLoad / globalAvg : 0.0, s.cut, s.moved);
  if (!v.stop)
  {
    prevStats = s;
    return;
  }
  passesDone = true;
  keepPass = v.keep;
  stopRule = v.rule;
  if (myProc == 0 && _lb_args.debug() >= 1)
  {
    const double kept = v.undo ? prevStats.maxLoad : s.maxLoad;
    CkPrintf("[DiffusionLB] step %d: %d pass(es), stop %s%s, kept pass %d: largest process "
             "%.6f of the mean (pass 1 %.6f)\n",
             step(), passNo, stopRule, v.undo ? " (pass undone)" : "", keepPass,
             globalAvg > 0.0 ? kept / globalAvg : 0.0,
             globalAvg > 0.0 ? pass1Max / globalAvg : 0.0);
  }
}

// Root: undoes this root's side of the current pass. Both ends of every
// token logged it, so every root undoes the same moves without a message.
// It runs only when the step ends, and nothing reads knownProc after it.
void DiffusionLB::undoPass()
{
  for (int k = (int)passLog.size() - 1; k >= 0; k--)
  {
    const PassEvent& e = passLog[k];
    if (e.own)
      departing[e.idx] = e.sent ? 0 : 1;
    else
      receivedHere[e.idx] = e.sent ? 1 : 0;
  }
  passLog.clear();
}

// Root: the plan of the kept pass, then the placement within the process.
// This root receives one placement for each own object that has left the
// plan, from the process that holds it at the end.
void DiffusionLB::finishPasses()
{
  if (keepPass < passNo)
  {
    undoPass();
    buildHeld();
    if (heldRef != heldRefAtStart)
      CkAbort("DiffusionLB: process %d: the plan after undoing pass %d is not its plan at the "
              "start of the pass\n",
              myProc, passNo);
  }
  placementsExpected = 0;
  for (char d : departing) placementsExpected += d;
  withinProcess();
}

// Root: every object the plan leaves this process, staying or arriving, on a
// PE of the process; the arrivals' PEs go to the roots of the processes they
// came from at the start of the step.
void DiffusionLB::withinProcess()
{
  std::vector<double> load;
  std::vector<int> current;
  std::vector<char> movable;
  std::vector<int> local;    // own object index of each local entry
  std::vector<int> arrived;  // received index of each arrival
  for (int i = 0; i < (int)objData.size(); i++)
  {
    if (departing[i]) continue;
    local.push_back(i);
    load.push_back(objs[i].host);
    current.push_back(objPe[i] - procRoot);
    movable.push_back(objs[i].migratable ? 1 : 0);
  }
  for (int r = 0; r < (int)received.size(); r++)
  {
    if (!receivedHere[r]) continue;
    arrived.push_back(r);
    load.push_back(received[r].host);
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
  std::map<int, std::vector<DiffusionPlacement>> byOrigin;
  for (size_t a = 0; a < arrived.size(); a++)
  {
    const DiffusionToken& t = received[arrived[a]];
    const int r = rank[local.size() + a];
    arrivalsByRank[r]++;
    byOrigin[CkNodeOf(t.donorPe)].push_back(DiffusionPlacement{t.handle, t.donorPe, procRoot + r});
  }
  for (auto& o : byOrigin)
  {
    if (_lb_args.debug() >= 2)
      CkPrintf("[DiffusionLB] process %d: %d placement(s) to process %d%s\n", myProc,
               (int)o.second.size(), o.first,
               findNborIdx(o.first) < 0 ? " (not a neighbour)" : "");
    thisProxy[rootOf(o.first)].ReceivePlacements(myProc, o.second);
  }
  crossOut = placementsExpected;
  crossIn = (int)arrived.size();
  withinDone = true;
  maybeSendOrders();
}

// Root: where the process that holds them at the end placed objects of this
// process that left it.
void DiffusionLB::ReceivePlacements(int fromProc, std::vector<DiffusionPlacement> placements)
{
  if (ordersSent)
    CkAbort("DiffusionLB: process %d got a placement after it sent its orders\n", myProc);
  for (const DiffusionPlacement& p : placements)
  {
    CkAssert(CkNodeOf(p.toPe) == fromProc);
    const auto it = ownIndex.find(keyOf(p.handle));
    if (it == ownIndex.end() || p.fromPe != objPe[it->second])
      CkAbort("DiffusionLB: process %d got a placement for an object it does not hold on PE "
              "%d\n",
              myProc, p.fromPe);
    placedCount[it->second]++;
    ordersByRank[p.fromPe - procRoot].push_back(p);
  }
  placementsReceived += (int)placements.size();
  maybeSendOrders();
}

// Root: once its own placement is done and it has one placement for each of
// its objects that left it, each PE of the process gets its moves, its
// arrival count and the step's sync bit.
void DiffusionLB::maybeSendOrders()
{
  if (!withinDone || placementsReceived < placementsExpected) return;
  withinDone = false;
  ordersSent = true;
  for (size_t i = 0; i < departing.size(); i++)
    if (placedCount[i] != departing[i])
      CkAbort("DiffusionLB: process %d has %d placement(s) for object %d, which %s\n", myProc,
              placedCount[i], (int)i, departing[i] ? "left it" : "stays");
  if (_lb_args.debug() >= 1)
    CkPrintf("[DiffusionLB] step %d process %d: load %.6f, %d object(s) out, %d in, %d moved "
             "within the process\n",
             step(), myProc, startLoad, crossOut, crossIn, withinMoves);
  for (int r = 0; r < procSize; r++)
    thisProxy[procRoot + r].ReceiveOrders(ordersByRank[r], arrivalsByRank[r], stepSync);
  ordersByRank.clear();
  arrivalsByRank.clear();
  received.clear();
  receivedHere.clear();
}

// Every PE: its moves go through DistBaseLB, which ends the step on the move
// ledger (+LBSyncResume, or a step whose sync bit some PE set) or on the
// arrival count.
void DiffusionLB::ReceiveOrders(std::vector<DiffusionPlacement> moves, int arrivalCount,
                                int syncBit)
{
  if (syncBit) lbmgr->setStepSyncResume();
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
