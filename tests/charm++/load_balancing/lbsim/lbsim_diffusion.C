// lbsim_diffusion.C -- DiffusionLB's decision code on N virtual nodes.
//
// The driver structure is Aditya Bhosale's lbsim (lb-strategies,
// tests/charm++/load_balancing/lbdriver/lbsim.C): every node is plain data,
// the steps run in lockstep, and the decisions come from the balancer's own
// functions -- diffusionRoundFlows (DiffusionFlow.h), MetricComm and
// MetricCentroid (DiffusionMetric.h), diffusionSelectMoves (DiffusionSelect.h).
// What this file simulates, because in the balancer it is a protocol: stats
// assembly per node, the neighbour handshake (DiffusionNeighbors.C), the
// rounds' message exchange, and the landing of a move. One PE per node.
#include "DiffusionCostModel.h"
#include "DiffusionFlow.h"
#include "DiffusionMetric.h"
#include "DiffusionSelect.h"
#include "lbsim_model.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <tuple>
#include <time.h>
#include <unordered_map>

namespace {

const int kRounds = 20;  // ROUNDS in DiffusionNeighbors.C

struct VNode
{
  int id = 0;
  std::vector<int> objs;  // model indices, in objData order
  BaseLB::LDStats* st = NULL;
  std::vector<std::vector<LBRealType>> positions;  // per objData entry, centroid metric
  double my_load = 0.0;
  double hostSum = 0.0, hostMax = 0.0;
  std::vector<double> centroid;

  std::vector<int> sendToNeighbors;
  std::unordered_map<int, long> bytesTo;  // bytes this node's objects sent to each node
  std::vector<int> node_idx;  // preference order for the handshake
  int pick = 0;
  std::vector<int> holds;

  std::vector<double> loadNeighbors, toSendLoad, prevRoundToSend;
  double my_pseudo_load = 0.0, prev_pseudo_load = 0.0;

  bool hasNbor(int node) const
  {
    return std::find(sendToNeighbors.begin(), sendToNeighbors.end(), node) != sendToNeighbors.end();
  }
  int nborIdx(int node) const
  {
    for (size_t i = 0; i < sendToNeighbors.size(); i++)
      if (sendToNeighbors[i] == node) return (int)i;
    return -1;
  }
  long bytesToNode(int node) const
  {
    auto it = bytesTo.find(node);
    return it == bytesTo.end() ? 0 : it->second;
  }
};

double centroidDist(const VNode& a, const VNode& b)
{
  double d = 0.0;
  for (size_t i = 0; i < a.centroid.size() && i < b.centroid.size(); i++)
    d += (a.centroid[i] - b.centroid[i]) * (a.centroid[i] - b.centroid[i]);
  return std::sqrt(d);
}

class DiffusionStrategy : public SimStrategy
{
public:
  explicit DiffusionStrategy(const SimOptions& o) : opt(o)
  {
    if (!opt.costConfig.empty()) costCfg.load(opt.costConfig.c_str());
  }
  ~DiffusionStrategy()
  {
    for (VNode& n : nodes) delete n.st;
  }
  const char* name() const override
  {
    if (!opt.label.empty()) return opt.label.c_str();
    return centroid ? "diffusion-centroid" : "diffusion-comm";
  }
  void decide(const StepInput& in, const std::vector<int>& map, std::vector<int>& newMap,
              std::string& note) override;

private:
  SimOptions opt;
  DiffusionCostConfig costCfg;
  bool centroid = false;
  bool graphBuilt = false;
  std::vector<VNode> nodes;
  std::vector<int> commStart, commIdx;  // the model's comm records grouped by sender

  void assemble(const StepInput& in, const std::vector<int>& map);
  void preferenceOrder(VNode& n);
  void ask(VNode& a, VNode& t, int rnd, int K);
  void buildGraph();
  void flowAdjacency(const VNode& n, std::vector<char>& adj) const;
  int pseudoRounds(double effMinImbalance);
  int acrossNode(std::vector<int>& newMap, double& unshed);
};

// What the runtime would assemble on each node's PE: its objects with this
// step's loads and, for the comm metric, every send from one of them with the
// receiver's current node as its PE.
void DiffusionStrategy::assemble(const StepInput& in, const std::vector<int>& map)
{
  const SimModel& m = in.model;
  if (commStart.empty())
  {
    commStart.assign(m.n + 1, 0);
    for (const SimComm& c : m.comm) commStart[c.s + 1]++;
    for (int i = 0; i < m.n; i++) commStart[i + 1] += commStart[i];
    commIdx.assign(m.comm.size(), 0);
    std::vector<int> fill(commStart.begin(), commStart.end() - 1);
    for (size_t e = 0; e < m.comm.size(); e++) commIdx[fill[m.comm[e].s]++] = (int)e;
  }
  for (VNode& n : nodes) n.objs.clear();
  for (int i = 0; i < m.n; i++) nodes[map[i]].objs.push_back(i);

  for (VNode& n : nodes)
  {
    delete n.st;
    n.st = new BaseLB::LDStats(1);
    n.st->procs[0].pe = n.id;
    n.st->procs[0].available = true;
    n.st->procs[0].n_objs = (int)n.objs.size();
    n.st->procs[0].pe_speed = 1;
    const int nobj = (int)n.objs.size();
    n.st->objData.resize(nobj);
    n.st->from_proc.assign(nobj, n.id);
    n.st->to_proc.assign(nobj, -1);
    n.positions.assign(centroid ? nobj : 0, std::vector<LBRealType>());
    n.my_load = n.hostSum = n.hostMax = 0.0;
    n.centroid.assign(centroid ? m.posDim : 0, 0.0);
    int nmig = 0;
    for (int a = 0; a < nobj; a++)
    {
      const int k = n.objs[a];
      LDObjData& od = n.st->objData[a];
      od = LDObjData();
      od.handle.omhandle.id.id.idx = m.om[k];
      od.handle.omhandle.handle = 0;
      od.handle.id = (CmiUInt8)m.oid[k];
      od.handle.handle = k;
      od.wallTime = in.load[k];
#if CMK_LB_CPUTIMER
      od.cpuTime = in.load[k];
#endif
      od.migratable = m.migratable[k] != 0;
      od.asyncArrival = false;
      od.pupSize = pup_encodeSize((size_t)m.size[k]);
      if (od.migratable) nmig++;
      n.hostSum += od.wallTime;
      n.hostMax = std::max(n.hostMax, (double)od.wallTime);
      if (centroid)
      {
        n.positions[a].assign(m.pos.begin() + (size_t)k * m.posDim,
                              m.pos.begin() + (size_t)(k + 1) * m.posDim);
        for (int x = 0; x < m.posDim; x++) n.centroid[x] += m.pos[(size_t)k * m.posDim + x];
      }
    }
    if (centroid && nobj > 0)
      for (double& c : n.centroid) c /= nobj;
    n.st->n_migrateobjs = nmig;

    n.st->commData.clear();
    n.bytesTo.clear();
    for (int a = 0; a < nobj; a++)
    {
      const int k = n.objs[a];
      for (int q = commStart[k]; q < commStart[k + 1]; q++)
      {
        const SimComm& c = m.comm[commIdx[q]];
        const int toNode = map[c.r];
        if (toNode != n.id) n.bytesTo[toNode] += (long)c.bytes;
        if (centroid) continue;  // MetricCentroid reads no comm
        LDCommData cd;
        cd.src_proc = -1;
        cd.sender.omId.id.idx = m.om[k];
        cd.sender.objId = (CmiUInt8)m.oid[k];
        LDOMid om;
        om.id.idx = m.om[c.r];
        CmiUInt8 rid = (CmiUInt8)m.oid[c.r];
        cd.receiver.init_objmsg(om, rid, toNode);
        cd.sendHash = cd.recvHash = -1;
        cd.messages = c.msgs;
        cd.bytes = (int)std::min(c.bytes, (double)std::numeric_limits<int>::max());
        n.st->commData.push_back(cd);
      }
    }
    n.st->deleteCommHash();
    n.st->makeCommHash();
  }

  // loadDimReport / loadDimVerdict: which dimension the step diffuses.
  LBCriticality c;
  for (const VNode& n : nodes)
  {
    LBCriticality one;
    one.sumHost = n.hostSum;
    one.maxHost = n.hostMax;
    one.pes = 1;
    one.gpus = 1;
    c.merge(one);
  }
  diffusionLoadDimDevice = lbResolveLoadMode(c);
  diffusionNodeDeviceBound = 0;
  for (VNode& n : nodes)
  {
    n.my_load = 0.0;
    for (const LDObjData& od : n.st->objData) n.my_load += diffusionObjLoad(od);
  }
}

// DiffusionLB::sortArr (comm: most bytes first, ties to the higher id) or
// pairedSort over centroid distances (nearest first, ties to the lower id).
// The handshake looks at the first K entries only.
void DiffusionStrategy::preferenceOrder(VNode& n)
{
  const int N = (int)nodes.size();
  const int K = std::min(opt.k, N - 1);
  n.node_idx.assign(std::max(1, std::min(N, opt.k)), -1);
  if (centroid)
  {
    std::vector<std::pair<double, int>> vp;
    vp.reserve(N);
    for (int i = 0; i < N; i++)
      if (i != n.id) vp.push_back({centroidDist(n, nodes[i]), i});
    const int take = std::min(K, (int)vp.size());
    std::partial_sort(vp.begin(), vp.begin() + take, vp.end());
    for (int i = 0; i < take; i++) n.node_idx[i] = vp[i].second;
    return;
  }
  std::vector<std::pair<long, int>> vp;
  for (auto& kv : n.bytesTo)
    if (kv.second > 0 && kv.first != n.id) vp.push_back({kv.second, kv.first});
  std::sort(vp.begin(), vp.end());
  std::reverse(vp.begin(), vp.end());
  int found = 0;
  for (size_t i = 0; i < vp.size() && found < K; i++) n.node_idx[found++] = vp[i].second;
  for (int i = N - 1; i >= 0 && found < K; i--)
    if (i != n.id && n.bytesToNode(i) == 0) n.node_idx[found++] = i;
}

// askNbor, okayNbor, ackNbor processed to completion against the state as it
// stands when each runs.
void DiffusionStrategy::ask(VNode& a, VNode& t, int rnd, int K)
{
  const int neededT = K - (int)t.sendToNeighbors.size() - t.holds[rnd];
  int agree = 0;
  if (neededT > 0 && !t.hasNbor(a.id))
  {
    agree = 1;
    t.holds[rnd]++;
  }
  const int neededA = K - (int)a.sendToNeighbors.size() - a.holds[rnd];
  if (neededA > 0 && agree && !a.hasNbor(t.id))
  {
    a.sendToNeighbors.push_back(t.id);
    if (!t.hasNbor(a.id)) t.sendToNeighbors.push_back(a.id);
  }
}

// DiffusionLB::findNBors on every node, one ask at a time in node order.
void DiffusionStrategy::buildGraph()
{
  const int N = (int)nodes.size();
  const int K = opt.k;
  for (VNode& n : nodes)
  {
    n.sendToNeighbors.clear();
    n.holds.assign(kRounds + 1, 0);
    n.pick = 0;
    preferenceOrder(n);
    if (opt.ring && N >= 2)
    {
      n.sendToNeighbors.push_back((n.id + 1) % N);
      if (N > 2) n.sendToNeighbors.push_back((n.id - 1 + N) % N);
    }
  }
  for (int round = 1; round < kRounds; round++)
  {
    int maxNeeded = 0;
    for (VNode& n : nodes)
    {
      const int nborsNeeded = K - (int)n.sendToNeighbors.size() - n.holds[round];
      if (nborsNeeded > maxNeeded) maxNeeded = nborsNeeded;
      if (nborsNeeded <= 0) continue;
      const int max_neighbors = std::min((int)n.node_idx.size(), std::min(N, K));
      if (max_neighbors <= 0) continue;
      int local_tries = 0;
      while (local_tries < nborsNeeded / 2)
      {
        n.pick = (n.pick + 1) % max_neighbors;
        const int potentialNbor = n.node_idx[n.pick];
        if (potentialNbor == -1)
        {
          local_tries++;
          continue;
        }
        if (n.id != potentialNbor && !n.hasNbor(potentialNbor) && potentialNbor < N && potentialNbor >= 0)
        {
          n.node_idx[n.pick] = -1;
          ask(n, nodes[potentialNbor], round, K);
        }
        local_tries++;
      }
    }
    if (maxNeeded == 0) break;
  }
}

// DiffusionLB::nborFlowAdjacent: comm rule (flow only to a node this one sends
// to, waived when it sends to none); with no comm data every neighbour counts.
void DiffusionStrategy::flowAdjacency(const VNode& n, std::vector<char>& adj) const
{
  const int nc = (int)n.sendToNeighbors.size();
  adj.assign(nc, 0);
  bool any = false;
  for (int i = 0; i < nc; i++)
  {
    adj[i] = n.bytesToNode(n.sendToNeighbors[i]) > 0 ? 1 : 0;
    if (adj[i]) any = true;
  }
  if (!any || centroid) adj.assign(nc, 1);
}

// The pseudolb_rounds loop of DiffusionLB.ci, every node in lockstep.
int DiffusionStrategy::pseudoRounds(double effMinImbalance)
{
  for (VNode& n : nodes)
  {
    const int nc = (int)n.sendToNeighbors.size();
    n.loadNeighbors.assign(nc, 0.0);
    n.toSendLoad.assign(nc, 0.0);
    n.prevRoundToSend.assign(nc, 0.0);
    n.my_pseudo_load = n.my_load;
    n.prev_pseudo_load = n.my_load;
  }
  double globalAvgLoad = 0.0;
  for (const VNode& n : nodes) globalAvgLoad += n.my_load;
  globalAvgLoad /= nodes.size();

  int itr = 0;
  bool converged = false;
  std::vector<std::vector<double>> flows(nodes.size());
  std::vector<char> adj;
  while (itr < diffusionIterations() && !converged)
  {
    for (VNode& n : nodes)
      for (size_t i = 0; i < n.sendToNeighbors.size(); i++)
        n.loadNeighbors[i] = nodes[n.sendToNeighbors[i]].my_pseudo_load;
    for (VNode& n : nodes)
    {
      flowAdjacency(n, adj);
      diffusionRoundFlows(n.my_load, n.my_pseudo_load, effMinImbalance, opt.beta, n.loadNeighbors,
                          adj, n.toSendLoad, n.prevRoundToSend, flows[n.id], false, globalAvgLoad);
    }
    for (VNode& n : nodes)
      for (size_t i = 0; i < n.sendToNeighbors.size(); i++)
      {
        const double f = flows[n.id][i];
        n.toSendLoad[i] += f;
        n.prevRoundToSend[i] = f;
        n.my_pseudo_load -= f;
        VNode& t = nodes[n.sendToNeighbors[i]];
        t.my_pseudo_load += f;
        const int pos = t.nborIdx(n.id);
        if (pos >= 0) t.toSendLoad[pos] -= f;
      }
    double maxRatio = 0.0;
    for (VNode& n : nodes)
    {
      const double denom = (n.my_load > 1e-12) ? n.my_load : 1e-12;
      maxRatio = std::max(maxRatio, std::fabs(n.my_pseudo_load - n.prev_pseudo_load) / denom);
      n.prev_pseudo_load = n.my_pseudo_load;
    }
    converged = (maxRatio <= diffusionPseudoConvergeRatio());
    itr++;
  }
  return itr;
}

// AcrossNodeLB on every node against the pre-step mapping; moves applied after.
int DiffusionStrategy::acrossNode(std::vector<int>& newMap, double& unshed)
{
  int moved = 0;
  unshed = 0.0;
  for (VNode& n : nodes)
  {
    const int nc = (int)n.sendToNeighbors.size();
    if (nc == 0) continue;
    double planOut = 0.0;
    for (double q : n.toSendLoad)
      if (q > 0) planOut += q;
    double remaining = std::min(planOut, n.my_load);
    double maxShed = std::numeric_limits<double>::max();
    if (opt.maxMoveFrac < 1.0)
    {
      double migLoad = 0.0;
      for (const LDObjData& od : n.st->objData)
        if (od.migratable) migLoad += diffusionObjLoad(od);
      maxShed = opt.maxMoveFrac * migLoad;
    }
    DiffusionMetric* metric;
    double internalBytes = 0.0, externalBytes = 0.0;
    if (centroid)
    {
      std::vector<std::vector<double>> nborCentroids;
      std::vector<double> nborDistances;
      std::vector<int> nborObjCount;
      for (int nb : n.sendToNeighbors)
      {
        nborCentroids.push_back(nodes[nb].centroid);
        nborDistances.push_back(centroidDist(n, nodes[nb]));
        nborObjCount.push_back((int)nodes[nb].objs.size());
      }
      std::vector<LBRealType> myC(n.centroid.begin(), n.centroid.end());
      metric = new MetricCentroid(nborCentroids, nborDistances, myC, n.st, n.id, n.toSendLoad,
                                  n.sendToNeighbors, nborObjCount, n.positions);
    }
    else
      metric = new MetricComm(n.st, n.id, 1, nc, n.toSendLoad, n.sendToNeighbors, internalBytes,
                              externalBytes, &costCfg);
    std::vector<DiffusionMove> moves;
    double shedThisStep = 0.0;
    int movesThisStep = 0;
    diffusionSelectMoves(*metric, *n.st, n.toSendLoad, remaining, maxShed,
                         std::function<void(int, std::vector<char>&)>(), n.id, moves, shedThisStep,
                         movesThisStep);
    for (const DiffusionMove& mv : moves) newMap[n.objs[mv.obj]] = n.sendToNeighbors[mv.nbor];
    moved += (int)moves.size();
    delete metric;
    if (remaining > 0.0) unshed += remaining;
  }
  return moved;
}

void DiffusionStrategy::decide(const StepInput& in, const std::vector<int>& map,
                               std::vector<int>& newMap, std::string& note)
{
  if (nodes.empty())
  {
    if (opt.metric == "centroid" && in.model.posDim == 0)
    {
      fprintf(stderr, "lbsim: --metric centroid needs object positions\n");
      exit(1);
    }
    if (opt.metric == "comm" && in.model.comm.empty())
    {
      fprintf(stderr, "lbsim: --metric comm needs recorded communication\n");
      exit(1);
    }
    centroid = (opt.metric == "centroid") || (opt.metric == "auto" && in.model.posDim > 0);
    nodes.resize(in.nodes);
    for (int q = 0; q < in.nodes; q++) nodes[q].id = q;
  }
  assemble(in, map);
  char graphNote[96] = "";
  if (!graphBuilt || opt.rebuildGraph)
  {
    buildGraph();
    graphBuilt = true;
    long edges = 0;
    for (const VNode& n : nodes) edges += n.sendToNeighbors.size();
    snprintf(graphNote, sizeof(graphNote), "; graph %.2f neighbours per node%s", (double)edges / nodes.size(),
             opt.ring ? " (ring + handshake)" : "");
  }
  const int rounds = pseudoRounds(opt.minImbalance);
  DiffusionPlanSummary plan;
  for (const VNode& n : nodes)
  {
    double inF = 0.0, out = 0.0;
    for (double q : n.toSendLoad)
      if (q > 0) out += q; else inF -= q;
    plan.add(n.my_load, n.my_pseudo_load, inF, out);
  }
  newMap = map;
  double unshed = 0.0;
  const int moved = acrossNode(newMap, unshed);
  char buf[256];
  snprintf(buf, sizeof(buf), "%d rounds, plan max/avg %.3f, %d moved, unshed %.3g%s", rounds,
           plan.predictedImbalance(), moved, unshed, graphNote);
  note = buf;
}

// METIS depends only on the graph, the loads and its options, not on the
// current mapping, so one partition per load vector serves every remap in the
// process (the remap strategy and each strategy's same-state comparison).
// The cache keeps the process CPU time METIS took, so a cached lookup can report it.
struct MetisResult
{
  std::vector<int> part;
  double cpu = 0;
};
std::map<std::tuple<int, int, int, double>, MetisResult> metisCache;

double processCpu()
{
  struct timespec ts;
  clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
  return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

class RemapStrategy : public SimStrategy
{
public:
  explicit RemapStrategy(const SimOptions& o) : opt(o) {}
  const char* name() const override { return opt.label.empty() ? "remap" : opt.label.c_str(); }
  void decide(const StepInput& in, const std::vector<int>& map, std::vector<int>& newMap,
              std::string& note) override
  {
    const auto key = std::make_tuple(in.loadIndex, in.nodes, opt.metisKway ? 1 : 0, opt.ubvec);
    auto it = metisCache.find(key);
    const bool cached = it != metisCache.end();
    if (!cached)
    {
      MetisResult r;
      const double c0 = processCpu();
      r.part = lbsimMetis(in.model, in.load, in.nodes, opt.metisKway, opt.ubvec);
      r.cpu = processCpu() - c0;
      it = metisCache.emplace(key, r).first;
    }
    newMap = lbsimRelabel(in.model, map, it->second.part, in.nodes);
    note = std::string("METIS (") + (opt.metisKway ? "k-way" : "recursive") + ") + relabel" +
           (cached ? " (partition cached for these loads)" : "");
    // Central: MetisLB gathers the LB database to one process (recharm-tip
    // record sizes: LDObjData 40 B per object, LDCommData 72 B per comm record;
    // a centroid of 8 B per coordinate when the graph comes from positions)
    // and sends a migration record (LDObjHandle 24 B + PE 4 B) per moved object.
    const SimModel& m = in.model;
    int moved = 0;
    for (int o = 0; o < m.n; o++) moved += newMap[o] != map[o];
    info.g = GlobalOps();
    info.g.gathers = 1;
    info.g.gatherBytes = 40.0 * m.n + (m.comm.empty() ? 8.0 * m.posDim * m.n : 72.0 * m.comm.size());
    info.g.bcasts = 1;
    info.g.bcastBytes = 28.0 * moved;
    info.g.what = "central gather of the LB database (O(objects + comm records)); scatter of the moves";
    char eb[96];
    snprintf(eb, sizeof(eb), "metis_cached=%d;metis_cpu=%.4f", cached ? 1 : 0, it->second.cpu);
    info.extra = eb;
  }

private:
  SimOptions opt;
};

class NoneStrategy : public SimStrategy
{
public:
  const char* name() const override { return "none"; }
  void decide(const StepInput&, const std::vector<int>& map, std::vector<int>& newMap,
              std::string& note) override
  {
    newMap = map;
    note = "no balancing";
  }
};

}  // namespace

std::unique_ptr<SimStrategy> lbsimMakeDiffusion(const SimOptions& opt)
{
  return std::unique_ptr<SimStrategy>(new DiffusionStrategy(opt));
}
std::unique_ptr<SimStrategy> lbsimMakeRemap(const SimOptions& opt)
{
  return std::unique_ptr<SimStrategy>(new RemapStrategy(opt));
}
std::unique_ptr<SimStrategy> lbsimMakeNone()
{
  return std::unique_ptr<SimStrategy>(new NoneStrategy());
}
