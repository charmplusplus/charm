// lbsim_diffusion.C -- DiffusionLB's decision code on N virtual nodes.
//
// The decisions are the balancer's own functions in src/ck-ldb, which make no
// runtime calls (doc/internals/diffusion-lb.md, "The decisions"):
// diffusionGraphCandidates and diffusionBuildGraph (DiffusionGraph.h),
// diffusionRoundFlows (DiffusionFlow.h), MetricComm (DiffusionMetric.h, .C)
// and diffusionSelectMoves (DiffusionSelect.h), then diffusionWithinAllocate
// (DiffusionWithin.h). What this file does in place of the chare (DiffusionLB.C,
// DiffusionLB.ci): it gathers each node's inputs from the model, runs the rounds
// of every node in lockstep, and applies the moves. A node is one process with
// one PE, so the placement within a process puts every object on rank 0.
#include "DiffusionCostModel.h"
#include "DiffusionFlow.h"
#include "DiffusionGraph.h"
#include "DiffusionMetric.h"
#include "DiffusionSelect.h"
#include "DiffusionWithin.h"
#include "lbsim_model.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <tuple>
#include <time.h>
#include <unordered_map>

namespace {

struct VNode
{
  int id = 0;
  std::vector<int> objs;          // model indices
  std::vector<DiffusionObj> dobj; // the same objects as the selection reads them
  double myLoad = 0.0;
  std::unordered_map<int, double> bytesTo;  // bytes this node's objects sent to each other node (countCommToProcs)
  std::vector<double> bytesToNbor;          // the same, per neighbour

  std::vector<int> neighbors;
  std::vector<double> loadNeighbors, toSendLoad, prevRoundToSend;
  std::vector<int> nborObjs;
  double myPseudoLoad = 0.0, prevPseudoLoad = 0.0;

  int nborIdx(int node) const
  {
    for (size_t i = 0; i < neighbors.size(); i++)
      if (neighbors[i] == node) return (int)i;
    return -1;
  }
};

class DiffusionStrategy : public SimStrategy
{
public:
  explicit DiffusionStrategy(const SimOptions& o) : opt(o)
  {
    if (!opt.costConfig.empty()) costCfg.load(opt.costConfig.c_str());
  }
  const char* name() const override
  {
    if (!opt.label.empty()) return opt.label.c_str();
    return "diffusion";
  }
  void decide(const StepInput& in, const std::vector<int>& map, std::vector<int>& newMap,
              std::string& note) override;

private:
  SimOptions opt;
  DiffusionCostConfig costCfg;
  bool graphBuilt = false;
  int silentEdges = 0;  // graph edges whose ends sent each other nothing at the build
  std::vector<VNode> nodes;
  std::vector<int> commStart, commIdx;  // the model's comm records grouped by sender
  double globalAvg = 0.0;

  void assemble(const StepInput& in, const std::vector<int>& map);
  void buildGraph();
  bool flowAdjacent(const VNode& n, int i) const;
  double stepTarget(const VNode& n) const;
  int pseudoRounds();
  int acrossProcess(const StepInput& in, const std::vector<int>& map, std::vector<int>& newMap,
                    double& unshed, int& priced, int& refused);
};

// What a root holds after ReceiveStats and loadDimVerdict: its objects with this
// step's loads (host time; no device time here, so lbResolveDeviceDim always
// picks host time), and the bytes its objects sent to each node.
void DiffusionStrategy::assemble(const StepInput& in, const std::vector<int>& map)
{
  const SimModel& m = in.model;
  const int N = (int)nodes.size();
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

  const bool priced = costCfg.calibrated;
  const DiffusionCostModel model(costCfg);
  const double lifetime = std::max(1.0, costCfg.placementLifetimeIntervals);
  double sum = 0.0;
  for (VNode& n : nodes)
  {
    n.dobj.assign(n.objs.size(), DiffusionObj());
    n.myLoad = 0.0;
    for (size_t a = 0; a < n.objs.size(); a++)
    {
      const int k = n.objs[a];
      DiffusionObj& o = n.dobj[a];
      o.host = in.load[k];
      o.dev = 0.0;
      o.load = o.host;
      o.migratable = m.migratable[k] != 0;
      if (priced)
      {
        LDObjData od;
        od.pupSize = pup_encodeSize((size_t)m.size[k]);
        o.migrateCost = model.migrateCost(od) / lifetime;
      }
      n.myLoad += o.load;
    }
    sum += n.myLoad;
    n.bytesTo.clear();
    for (int k : n.objs)
      for (int q = commStart[k]; q < commStart[k + 1]; q++)
      {
        const SimComm& c = m.comm[commIdx[q]];
        const int toNode = map[c.r];
        if (toNode != n.id) n.bytesTo[toNode] += c.bytes;
      }
  }
  globalAvg = sum / N;
}

// loadDimReport / loadDimVerdict at the first step: each node's top-`want`
// partners by bytes, then the central graph.
void DiffusionStrategy::buildGraph()
{
  const int N = (int)nodes.size();
  std::vector<std::vector<std::pair<int, double>>> cand(N);
  std::vector<double> dense(N, 0.0);
  for (VNode& n : nodes)
  {
    for (const auto& b : n.bytesTo) dense[b.first] = b.second;
    cand[n.id] = diffusionGraphCandidates(n.id, opt.k, dense);
    for (const auto& b : n.bytesTo) dense[b.first] = 0.0;
  }
  const std::vector<std::vector<int>> graph = diffusionBuildGraph(N, opt.k, cand);
  for (VNode& n : nodes) n.neighbors = graph[n.id];
  silentEdges = 0;
  for (const VNode& n : nodes)
    for (int q : n.neighbors)
    {
      if (q < n.id) continue;
      if (!n.bytesTo.count(q) && !nodes[q].bytesTo.count(n.id)) silentEdges++;
    }
}

// DiffusionLB::nborFlowAdjacent: flow only to a neighbour this node's objects
// sent bytes to or that holds no objects, unless no neighbour is either.
bool DiffusionStrategy::flowAdjacent(const VNode& n, int i) const
{
  auto borders = [&](int j) { return n.nborObjs[j] == 0 || n.bytesToNbor[j] > 0.0; };
  if (borders(i)) return true;
  for (int j = 0; j < (int)n.neighbors.size(); j++)
    if (borders(j)) return false;
  return true;
}

// DiffusionLB::stepTarget with one PE per process and no device time: the
// larger of the two dimensions' neighbourhood means, plus the floor. The
// dimension not diffused (device time) is 0 everywhere here, so the receiver
// check it feeds never refuses; it is kept so the selection sees the chare's
// inputs.
double DiffusionStrategy::stepTarget(const VNode& n) const
{
  double diffused = n.myPseudoLoad;
  for (double l : n.loadNeighbors) diffused += l;
  diffused /= n.neighbors.size() + 1;
  return std::max(diffused, 0.0) * (1.0 + opt.minImbalance);
}

// The rounds of DiffusionLB.ci (pseudoRounds), every node in lockstep: loads
// to the neighbours, each node's flows (diffusionRoundFlows), the flows
// delivered, and PE 0's verdict on the largest change.
int DiffusionStrategy::pseudoRounds()
{
  for (VNode& n : nodes)
  {
    const int nc = (int)n.neighbors.size();
    n.loadNeighbors.assign(nc, 0.0);
    n.toSendLoad.assign(nc, 0.0);
    n.prevRoundToSend.assign(nc, 0.0);
    n.nborObjs.assign(nc, 0);
    n.bytesToNbor.assign(nc, 0.0);
    for (int i = 0; i < nc; i++)
    {
      const auto it = n.bytesTo.find(n.neighbors[i]);
      if (it != n.bytesTo.end()) n.bytesToNbor[i] = it->second;
    }
    n.myPseudoLoad = n.prevPseudoLoad = n.myLoad;
  }
  if (nodes.size() <= 1) return 0;

  int itr = 0;
  bool converged = false;
  std::vector<std::vector<double>> flows(nodes.size());
  while (itr < diffusionIterations() && !converged)
  {
    for (VNode& n : nodes)
      for (size_t i = 0; i < n.neighbors.size(); i++)
      {
        const VNode& t = nodes[n.neighbors[i]];
        n.loadNeighbors[i] = t.myPseudoLoad;
        n.nborObjs[i] = (int)t.objs.size();
      }
    for (VNode& n : nodes)
    {
      const int nc = (int)n.neighbors.size();
      std::vector<char> adj(nc, 1);
      for (int i = 0; i < nc; i++) adj[i] = flowAdjacent(n, i) ? 1 : 0;
      // The chare also closes a neighbour above the step target in the
      // dimension not diffused (device time), which is 0 here.
      diffusionRoundFlows(n.myLoad, n.myPseudoLoad, opt.minImbalance, opt.beta, n.loadNeighbors, adj,
                          n.toSendLoad, n.prevRoundToSend, flows[n.id], globalAvg);
    }
    for (VNode& n : nodes)
      for (size_t i = 0; i < n.neighbors.size(); i++)
      {
        const double f = flows[n.id][i];
        n.toSendLoad[i] += f;
        n.prevRoundToSend[i] = f;
        n.myPseudoLoad -= f;
      }
    for (VNode& n : nodes)
      for (size_t i = 0; i < n.neighbors.size(); i++)
      {
        VNode& t = nodes[n.neighbors[i]];
        const double f = flows[n.id][i];
        t.myPseudoLoad += f;
        const int pos = t.nborIdx(n.id);
        if (pos >= 0) t.toSendLoad[pos] -= f;
      }
    double maxRatio = 0.0;
    for (VNode& n : nodes)
    {
      const double denom = std::max(std::max(n.myLoad, globalAvg), 1e-12);
      maxRatio = std::max(maxRatio, std::fabs(n.myPseudoLoad - n.prevPseudoLoad) / denom);
      n.prevPseudoLoad = n.myPseudoLoad;
    }
    converged = (maxRatio <= diffusionPseudoConvergeRatio());
    itr++;
  }
  return itr;
}

// DiffusionLB::acrossProcess on every node against the pre-step mapping; the
// moves are applied after all nodes have chosen.
int DiffusionStrategy::acrossProcess(const StepInput& in, const std::vector<int>& map,
                                     std::vector<int>& newMap, double& unshed, int& priced,
                                     int& refused)
{
  const SimModel& m = in.model;
  int moved = 0;
  unshed = 0.0;
  priced = refused = 0;
  std::vector<int> localIdx(m.n, -1);
  for (VNode& n : nodes)
  {
    const int nc = (int)n.neighbors.size();
    if (nc == 0) continue;
    const int nObj = (int)n.objs.size();
    for (int a = 0; a < nObj; a++) localIdx[n.objs[a]] = a;

    DiffusionCommGraph comm;
    comm.reset(nObj, nc);
    for (int a = 0; a < nObj; a++)
    {
      const int k = n.objs[a];
      for (int q = commStart[k]; q < commStart[k + 1]; q++)
      {
        const SimComm& c = m.comm[commIdx[q]];
        const int toNode = map[c.r];
        if (toNode == n.id)
        {
          comm.internalBytes[a] += c.bytes;
          comm.internalMsgs[a] += c.msgs;
          const int to = localIdx[c.r];
          comm.internalBytes[to] += c.bytes;
          comm.internalMsgs[to] += c.msgs;
          comm.localEdges[to].push_back({a, c.bytes, (double)c.msgs});
          comm.localEdges[a].push_back({to, c.bytes, (double)c.msgs});
        }
        else
        {
          // The stats hold the sends only; the reverse direction counts the same.
          const int nb = n.nborIdx(toNode);
          if (nb < 0) continue;
          comm.externalBytes[nb][a] += 2.0 * c.bytes;
          comm.externalMsgs[nb][a] += 2.0 * c.msgs;
        }
      }
    }

    // One process per host: every neighbour is across the network.
    const std::vector<DiffusionTier> nborTier(nc, DIFF_TIER_INTER_NODE);
    MetricComm metric(n.dobj, comm, n.toSendLoad, &costCfg, DIFF_TIER_INTRA_PROCESS, nborTier);
    {
      const double inf = std::numeric_limits<double>::max();
      const double limit = stepTarget(n);
      std::vector<double> capH(nc, inf), capG(nc, std::max(0.0, limit));
      metric.setReceiverCapacity(capH, capG);
    }

    double planOut = 0.0;
    for (double q : n.toSendLoad)
      if (q > 0.0) planOut += q;
    double remaining = std::min(planOut, n.myLoad);
    double maxShed = std::numeric_limits<double>::max();
    if (opt.maxMoveFrac < 1.0)
    {
      double migLoad = 0.0;
      for (const DiffusionObj& o : n.dobj)
        if (o.migratable) migLoad += o.load;
      maxShed = opt.maxMoveFrac * migLoad;
    }
    std::vector<DiffusionMove> moves;
    double shed = 0.0;
    bool capReached = false;
    diffusionSelectMoves(metric, n.dobj, n.toSendLoad, remaining, maxShed, moves, shed, capReached);
    for (const DiffusionMove& mv : moves) newMap[n.objs[mv.obj]] = n.neighbors[mv.nbor];
    moved += (int)moves.size();
    priced += metric.rejectedCount();
    refused += metric.slackRefusals;
    if (remaining > 0.0) unshed += remaining;
  }
  return moved;
}

void DiffusionStrategy::decide(const StepInput& in, const std::vector<int>& map,
                               std::vector<int>& newMap, std::string& note)
{
  if (nodes.empty())
  {
    if (opt.metric == "centroid")
    {
      fprintf(stderr, "lbsim: the ported DiffusionLB has no centroid metric (only comm)\n");
      exit(1);
    }
    nodes.resize(in.nodes);
    for (int q = 0; q < in.nodes; q++) nodes[q].id = q;
  }
  assemble(in, map);
  char graphNote[160] = "";
  if (!graphBuilt || opt.rebuildGraph)
  {
    buildGraph();
    graphBuilt = true;
    long edges = 0;
    int dmin = (int)nodes.size(), dmax = 0;
    for (const VNode& n : nodes)
    {
      edges += n.neighbors.size();
      dmin = std::min(dmin, (int)n.neighbors.size());
      dmax = std::max(dmax, (int)n.neighbors.size());
    }
    snprintf(graphNote, sizeof(graphNote),
             "; graph (ring + bytes, want %d) %.2f neighbours per node, %d-%d, %d of %ld edges silent%s", opt.k,
             (double)edges / nodes.size(), dmin, dmax, silentEdges, edges / 2,
             in.model.comm.empty() ? ", no comm recorded" : "");
  }
  const int rounds = pseudoRounds();
  if (opt.debug >= 2)
    for (const VNode& n : nodes)
    {
      // As the chare's +LBDebug 2 line, with the bytes sent to each neighbour.
      std::string s;
      for (size_t i = 0; i < n.neighbors.size(); i++)
        s += " " + std::to_string(n.neighbors[i]) + "(" + std::to_string((long)n.bytesToNbor[i]) + " B)";
      printf("[diffusion] node %d: load %.6f -> %.6f, neighbours%s\n", n.id, n.myLoad, n.myPseudoLoad, s.c_str());
    }
  double maxPseudo = 0.0, sumLoad = 0.0;
  for (const VNode& n : nodes)
  {
    maxPseudo = std::max(maxPseudo, n.myPseudoLoad);
    sumLoad += n.myLoad;
  }
  const double planImb = sumLoad > 0 ? maxPseudo / (sumLoad / nodes.size()) : 0.0;
  newMap = map;
  double unshed = 0.0;
  int priced = 0, refused = 0;
  const int moved = acrossProcess(in, map, newMap, unshed, priced, refused);

  // withinProcess: each node places the objects that stay and the ones that
  // arrived on its one PE.
  {
    std::vector<std::vector<int>> held(nodes.size());
    for (int i = 0; i < in.model.n; i++) held[newMap[i]].push_back(i);
    for (const VNode& n : nodes)
    {
      const std::vector<int>& h = held[n.id];
      std::vector<double> load(h.size());
      std::vector<int> current(h.size());
      std::vector<char> movable(h.size());
      for (size_t a = 0; a < h.size(); a++)
      {
        load[a] = in.load[h[a]];
        current[a] = map[h[a]] == n.id ? 0 : -1;
        movable[a] = in.model.migratable[h[a]];
      }
      diffusionWithinAllocate(load, current, movable, 1, opt.minImbalance);
    }
  }

  // The chare's messages: PE 0 gathers one report per process and answers
  // each (loadDimReport / loadDimVerdict, the graph at the first step) and does
  // the same once per round (pseudoMetricContribute / pseudoVerdict). Between
  // neighbours, per round a load message and a flow message each way, then one
  // token message each way (and, with several PEs, one placement message).
  long degree = 0;
  for (const VNode& n : nodes) degree += n.neighbors.size();
  info.g = GlobalOps();
  info.g.gathers = 1 + rounds;
  info.g.bcasts = 1 + rounds;
  info.g.gatherBytes = 64.0 * nodes.size() + (graphNote[0] ? 12.0 * opt.k * nodes.size() : 0.0) +
                       8.0 * rounds * nodes.size();
  info.g.bcastBytes = 24.0 * nodes.size() + (graphNote[0] ? 4.0 * degree : 0.0) + 8.0 * rounds * nodes.size();
  info.g.what = "PE 0 gathers a load report and answers (graph at the first step); one gather and answer of "
                "the largest change per round";
  info.g.p2pMsgs = (2.0 * rounds + 1.0) * degree;
  info.g.p2pBytes = rounds * degree * (40.0 + 16.0) + 8.0 * degree + 52.0 * moved;
  char eb[192];
  snprintf(eb, sizeof(eb), "rounds=%d;plan_maxavg=%.4f;unshed=%.6g;priced_out=%d;refused=%d;degree=%.2f;silent_edges=%d",
           rounds, planImb, unshed, priced, refused, (double)degree / nodes.size(), silentEdges);
  info.extra = eb;

  char buf[320];
  snprintf(buf, sizeof(buf), "%d rounds, plan max/avg %.3f, %d moved, unshed %.3g%s", rounds, planImb, moved,
           unshed, graphNote);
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
