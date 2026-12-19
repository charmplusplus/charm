/** \file MetisLB.C
 *
 *  Updated by Abhinav Bhatele, 2010-11-26 to use ckgraph
 */

/**
 * \addtogroup CkLdb
 */

/*@{*/

#include "MetisLB.h"
#include "ckgraph.h"
#include "DiffusionCostModel.h"
#include "LBLoadDim.h"
#include "LBMemoryContract.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <functional>
#include <string>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <unordered_map>
#include <metis.h>

extern int quietModeRequested;

static void metisReadOptions();

static void lbinit()
{
  LBRegisterBalancer<MetisLB>("MetisLB", "Use Metis(tm) to partition object graph");
  LBTurnCommOn();
  // The +LBMetis* options, read here: an initnode call runs before the runtime
  // checks argv for options nothing parsed, and before the application sees
  // argv, which a constructor would not.
  metisReadOptions();
}

// +LBMetisHostTight: hold the host dimension to 1.1 of its even spread, as a
// level-one constraint and in the repair after level two, instead of letting a
// PE's host time grow to the device bound. Measured 2026-10-08 on sph3d at 2
// nodes: the step followed the busiest PE's host time (42 ms at 1.4 s per
// interval, 55 ms at 3.5 s) while the device bound stayed at 3.3; the 1.1/alpha
// tolerance (1.70) and the (1+eps)*device limit (3.6) both let that PE through.
static bool metisHostTight()
{
  static int on = -1;
  if (on < 0)
    on = CmiGetArgFlagDesc(CkGetArgv(), "+LBMetisHostTight",
                           "MetisLB: host dimension within 1.1 of its even spread") ? 1 : 0;
  return on == 1;
}
// +LBMetisHostByMsgs: an object's host weight is its message count from the
// comm graph, scaled so the total matches the measured host time, instead of
// the wallTime measured before the move. Measured 2026-10-08 on sph3d at 2
// nodes: a PE's host time tracks the messages it handles (r = 0.82), not its
// objects (-0.09) or where its partners sit (cross-node r = 0.09); the cost per
// message is the same on the hot PE and the median one; and the measured
// wallTime, inflated on crowded PEs, left the groups' host sums 1.4-3.5x apart
// even with the host constraint at 1.1.
// With neither flag the choice follows the job: message counts when objects
// carry device load (on sph3d and leanmd the host time is message handling),
// the measured or declared host time when none does -- there host time is the
// work itself, and message counts would weigh a heavy object like a light one.
// Returns 1 for message counts, 0 for host time, -1 for that default.
static int metisHostWeightFlag()
{
  static int mode = -2;
  if (mode == -2)
  {
    const bool byTime = CmiGetArgFlagDesc(CkGetArgv(), "+LBMetisHostByTime",
                           "MetisLB: host weights from measured host time instead of message counts");
    const bool byMsgs = CmiGetArgFlagDesc(CkGetArgv(), "+LBMetisHostByMsgs",
                      "MetisLB: host weights from message counts, not measured time");
    mode = byTime ? 0 : (byMsgs ? 1 : -1);
  }
  return mode;
}
static bool metisHostByMsgs(const BaseLB::LDStats* stats)
{
  const int mode = metisHostWeightFlag();
  if (mode >= 0) return mode == 1;
#if CMK_GPU
  for (const LDObjData& o : stats->objData)
    if (o.gpuTime > 0.0) return true;
#else
  (void)stats;
#endif
  return false;
}
// Where a PE is, as this run knows it: under +LBSimProcs a PE beyond the
// run's own has no place in its topology, and is given a process and a host
// of its own.
static int metisProcOf(int pe) { return (pe >= 0 && pe < CmiNumPes()) ? CmiNodeOf(pe) : -1 - pe; }
static int metisHostOf(int pe)
{
  return (pe >= 0 && pe < CmiNumPes()) ? CmiPhysicalNodeID(pe) : -1 - pe;
}
static bool metisSameHost(int a, int b) { return metisHostOf(a) == metisHostOf(b); }

static bool metisRemapOn();
static double metisMinGain();
static double metisMinCutGain();
static double metisMaxCutRise();

// The transfer-cost table (+LBCostConfig), loaded once per process by the
// constructors; work(), which may run on the LB helper thread, only reads it.
static const DiffusionCostConfig& metisCostConfig()
{
  static const DiffusionCostConfig cfg = [] {
    DiffusionCostConfig c;
    c.loadDefault(_lb_args.costConfig());
    return c;
  }();
  return cfg;
}

MetisLB::MetisLB(CkMigrateMessage* m) : CBase_MetisLB(m)
{
  lbname = "MetisLB";
  strategyOffThreadOk = true;  // as in the other constructor
  metisCostConfig();
}

MetisLB::MetisLB(const CkLBOptions& opt) : CBase_MetisLB(opt)
{
  lbname = "MetisLB";
  // work() reads only its stats, _lb_args and the cost table the constructor
  // loaded: safe on the LB helper thread.
  strategyOffThreadOk = true;
  metisCostConfig();
  // A partitioner is only as good as its edges. Communication instrumentation
  // is off by default, and MetisLB run on its own had been partitioning a
  // graph with no edges at all (every cut reported 0.0): its output was an
  // arbitrary balanced permutation. Every other comm-aware balancer here
  // switches it on from its constructor too.
  LBTurnCommOn();
  if (CkMyPe() == 0 && !quietModeRequested)
    CkPrintf("CharmLB> MetisLB created.\n");
}

// Every +LBMetis* option, read once per process (each reader keeps its value).
static void metisReadOptions()
{
  metisRemapOn();
  metisMinGain();
  metisMinCutGain();
  metisMaxCutRise();
  metisHostTight();
  metisHostWeightFlag();
}

// ---- scratch-remap: relabel the parts for overlap --------------------------------
//
// METIS numbers its parts arbitrarily, so a partition computed from scratch
// sends most objects somewhere new even when it is nearly the partition they
// are already in. Relabelling the parts to the current owners they overlap
// most -- heaviest overlap first, greedily -- recovers what can be recovered
// without touching the partition itself; only parts with equal target shares
// may exchange labels, so the balance is exactly what METIS produced. This is
// the remap half of Schloegel, Karypis and Kumar's scratch-remap, and it is
// what makes a from-scratch partition a repartitioner. Off with
// +LBMetisNoRemap. Read once per process, since Converse removes an option
// from argv when it is read and every PE of a process shares one argv.
static bool metisRemapOn()
{
  static const bool on = []() {
    return !CmiGetArgFlagDesc(CkGetArgv(), "+LBMetisNoRemap",
                              "MetisLB: do not relabel the new parts to the owners they "
                              "overlap most (same partition, more migrations)");
  }();
  return on;
}

// The least the step bound must fall, as a fraction of what it is now, for a
// new mapping to be applied at all. METIS never sees the current placement:
// it partitions from scratch and the relabel only renames parts, so against a
// balanced state it returns a different tiling of the same balance and moves
// nearly everything for nothing. Measured 12 Sep 2026 on sph2d once the dam
// break had spread (busiest PE 1.05x the mean): 105 of 128 patches moved for
// a 1.6% fall in the bound, and the run then paid ~20% for the stale mapping
// until the end. A fall below the floor is inside the balance METIS is
// allowed to miss by and inside round-to-round noise in the loads.
// The floor applies twice: the refined current mapping must fall by it below
// the current one, and a new partition by it below the refined mapping.
// +LBMetisMinGain overrides it.
static double metisMinGain()
{
  static const double frac = []() {
    // 3% of the current bound: the decision is priced when a cost table is
    // given (communication and migration included), so a small real fall is
    // worth taking.
    double f = 0.03;
    CmiGetArgDoubleDesc(CkGetArgv(), "+LBMetisMinGain", &f,
                        "MetisLB: least fall in the step bound, as a fraction of the current "
                        "bound, for a new mapping to be applied (default 0.03)");
    return f;
  }();
  return frac;
}

// Without a cost table, the least fall in the traffic cut between PEs, as a
// fraction of the refined current mapping's cut, for a new partition to be
// applied at a bound within the floor of that mapping's: this fraction, plus
// as much again for each half of the migratable objects it moves beyond those
// the refinement moves (+LBMetisMinCutGain). Negative: never for the cut
// alone.
static double metisMinCutGain()
{
  static const double frac = []() {
    double f = 0.2;
    CmiGetArgDoubleDesc(CkGetArgv(), "+LBMetisMinCutGain", &f,
                        "MetisLB: without +LBCostConfig, least fall in the cut between PEs, as "
                        "a fraction of the refined current mapping's cut, for a new partition "
                        "to be applied for its cut alone, plus as much per half of the objects "
                        "it moves beyond the refinement's; negative, never (default 0.2)");
    return f;
  }();
  return frac;
}

// How much a new mapping may raise the cross-group cut, as a fraction of the
// current cut, and still be applied, when no cost table prices the cut
// (+LBMetisMaxCutRise); negative, the default, is no limit. METIS partitions
// from scratch under a balance constraint and minimises the cut it makes, not
// the cut it adds, so against a placement that is already local it can reach
// its balance by moving objects away from what they talk to; the bound the
// floor judges cannot see that. Without a table, though, the cut is in bytes
// and the bound in seconds, and nothing says how much of one is worth how
// much of the other: a limit keeps every imbalance whose placement is local.
// With one PE per device every PE is a group, and balancing objects that
// communicate raises the cut almost always.
static double metisMaxCutRise()
{
  static const double frac = []() {
    double f = -1.0;
    CmiGetArgDoubleDesc(CkGetArgv(), "+LBMetisMaxCutRise", &f,
                        "MetisLB: without +LBCostConfig, largest rise in the cross-group cut, "
                        "as a fraction of the current cut, for a new mapping to be applied "
                        "(default: no limit)");
    return f;
  }();
  return frac;
}

// sigma[part]: the label that part takes. current[k] is vertex k's label now,
// or -1 when it has none among these; target[p] a part's share, and labels
// are exchanged only between parts of near-equal share.
//
// Near-equal, not equal: a PE's share carries its measured background load
// (fixedCpu), so on a uniform machine the shares differ by fractions of a
// percent and no two are ever exactly equal -- with an exact test the
// relabel never fired, and a block map went to a uniform partition with every
// object moving. Two parts whose shares are within this fraction of each
// other may exchange labels; the balance METIS produced is then off by at
// most that fraction of a share, inside the 10% it was allowed anyway.
static const double kRelabelShareTolerance = 0.05;

// What giving a part a label is worth, per part: label -> weight. Sparse, as
// only the labels a part's vertices touch carry any: a dense parts x labels
// matrix is P^2 doubles when the parts are every PE of a build without a GPU.
typedef std::vector<std::map<int, double>> LabelOverlap;

// The greedy assignment both relabels share: overlap[part][label] is what
// giving `part` the name `label` is worth -- how many of its vertices carry
// that label now (overlapWithCurrent), or how much traffic its vertices have
// with the fixed objects under that label (the anchored partition in work()).
// `then`, when given, is a second such weight for the parts and labels the
// first leaves unassigned: a part with no traffic to a fixed object is
// labelled by where its vertices are now.
static std::vector<int> relabelByWeight(const LabelOverlap& overlap, int nparts,
                                        const std::vector<std::vector<double>>& target,
                                        const LabelOverlap* then = nullptr)
{
  auto sameShare = [&](int a, int b) {
    for (size_t c = 0; c < target[a].size() && c < target[b].size(); c++)
    {
      const double scale =
          std::max(1e-12, std::max(std::fabs(target[a][c]), std::fabs(target[b][c])));
      if (std::fabs(target[a][c] - target[b][c]) > kRelabelShareTolerance * scale)
        return false;
    }
    return true;
  };
  struct Pair { double n; int part, label; };
  std::vector<int> sigma(nparts, -1);
  std::vector<char> used(nparts, 0);
  // Heaviest pair first, over the parts and labels still free.
  auto assign = [&](const LabelOverlap& w) {
    std::vector<Pair> pairs;
    for (int p = 0; p < nparts && p < (int)w.size(); p++)
    {
      if (sigma[p] >= 0) continue;
      for (const auto& lw : w[p])
        if (lw.second > 0.0 && lw.first >= 0 && lw.first < nparts && !used[lw.first] &&
            sameShare(p, lw.first))
          pairs.push_back(Pair{lw.second, p, lw.first});
    }
    std::sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b) {
      if (a.n != b.n) return a.n > b.n;
      if (a.part != b.part) return a.part < b.part;
      return a.label < b.label;
    });
    for (const Pair& pr : pairs)
      if (sigma[pr.part] < 0 && !used[pr.label])
      {
        sigma[pr.part] = pr.label;
        used[pr.label] = 1;
      }
  };
  assign(overlap);
  if (then) assign(*then);
  // What is left keeps its own number where it can, else takes the free label
  // nearest its share, of equal share if one is near, else any; one always
  // exists, since parts and labels are one set.
  for (int p = 0; p < nparts; p++)
    if (sigma[p] < 0 && !used[p])
    {
      sigma[p] = p;
      used[p] = 1;
    }
  auto key = [&](int l) { return target[l].empty() ? 0.0 : target[l][0]; };
  std::set<std::pair<double, int>> freeLabels;
  for (int l = 0; l < nparts; l++)
    if (!used[l]) freeLabels.insert(std::make_pair(key(l), l));
  for (int p = 0; p < nparts; p++)
  {
    if (sigma[p] >= 0) continue;
    auto it = freeLabels.lower_bound(std::make_pair(key(p), -1));
    auto pick = freeLabels.end();
    // The nearest few on either side by the first share.
    auto lo = it, hi = it;
    for (int k = 0; k < 8 && pick == freeLabels.end(); k++)
    {
      if (hi != freeLabels.end())
      {
        if (sameShare(p, hi->second)) pick = hi;
        else ++hi;
      }
      if (pick == freeLabels.end() && lo != freeLabels.begin())
      {
        --lo;
        if (sameShare(p, lo->second)) pick = lo;
      }
    }
    if (pick == freeLabels.end()) pick = freeLabels.begin();
    sigma[p] = pick->second;
    freeLabels.erase(pick);
  }
  return sigma;
}

// How many of each part's vertices carry each label now: current[k] is
// vertex k's label, or -1 when it has none among these.
static LabelOverlap overlapWithCurrent(const std::vector<idx_t>& partOf, int nparts,
                                       const std::vector<int>& current)
{
  LabelOverlap overlap(nparts);
  for (size_t k = 0; k < partOf.size(); k++)
    if (current[k] >= 0 && current[k] < nparts) overlap[partOf[k]][current[k]] += 1.0;
  return overlap;
}

void MetisLB::work(LDStats* stats)
{
  /** ========================== INITIALIZATION ============================= */
  ProcArray* parr = new ProcArray(stats);
  ObjGraph* ogr = new ObjGraph(stats);

  /** ============================= STRATEGY ================================ */
  if (_lb_args.debug() >= 2)
  {
    CkPrintf("[%d] In MetisLB Strategy...\n", CkMyPe());
  }

  // Which dimension the cross level partitions on, and how far the other one
  // is from binding. ObjGraph decided it (LBLoadDim.h); this is the record.
  if (_lb_args.debug() > 0 && CkMyPe() == cur_ld_balancer)
  {
    const LBCriticality c = lbCriticalityOf(stats);
    CkPrintf("[%d] MetisLB load dimension: %s by %s (T_h %.6f over %d PEs, T_g %.6f over "
             "%d GPUs; alpha_h %.2f, alpha_g %.2f)\n",
             CkMyPe(), lbLoadDimName(ogr->deviceDim),
             lbLoadDimOverride() == LB_DIM_AUTO ? "criticality" : "flag", c.boundHost(),
             c.pes, c.boundDev(), c.gpus, c.alphaHost(), c.alphaDev());
    lbPrintExplained("[MetisLB]", c);
  }

  const idx_t numVertices = ogr->vertices.size();
  if (numVertices == 0 || parr->availProcSize < 1)
  {
    ogr->convertDecisions(stats);
    delete parr;
    delete ogr;
    return;
  }

  // Memory contract: when per-object device footprints exist, memory becomes
  // a second METIS balancing constraint, so the partitioner spreads resident
  // device bytes as well as load. The verifier in CentralLB::Strategy then
  // hardens METIS's soft tolerance into hard capacity compliance.
  int nConstraints = 1;
  bool memAware = false;
#if CMK_GPU
  LBMemoryModel memModel;
  memModel.build(stats);
  if (memModel.numDevices() > 0)
    for (int i = 0; i < numVertices && !memAware; i++)
      if (memModel.footprint(ogr->vertices[i].getVertexId()) > 0) memAware = true;
  if (memAware) nConstraints = 2;
#endif

  // The second load dimension as a partition constraint, when neither
  // dimension has the slack to be ignored (LBLoadDim.h). METIS balances every
  // constraint to its own tolerance, so the slack dimension is given the
  // ratio it can be out of balance before it binds: a group's load in it may
  // reach the step's lower bound T_lb, and its mean across groups is
  // alpha * T_lb, hence (1 + eps) / alpha. At alpha 0.2 that is 5.5 and the
  // constraint is as good as absent, which is why it is not added there at
  // all; at alpha 0.8 it is 1.4, and METIS will not let one group take the
  // whole of the other dimension's hot region while it balances this one.
  // The verify-and-repair pass after level 2 still runs behind it.
  int slackIdx = -1;
  double slackUbvec = 1.1;
  double slackAlpha = 0.0;
  // Per-object host weight: measured wallTime, or (+LBMetisHostByMsgs) the
  // message count scaled to it once the comm graph is merged below.
  std::vector<double> hostW(numVertices);
  for (int i = 0; i < numVertices; i++) hostW[i] = (double)stats->objData[i].wallTime;
  const bool hostByMsgs = metisHostByMsgs(stats);
#if CMK_GPU
  {
    const LBCriticality crit = lbCriticalityOf(stats);
    if (lbLoadDimOverride() == LB_DIM_AUTO && crit.comparable(lbLoadVectorAbove()))
    {
      slackIdx = nConstraints++;
      slackAlpha = ogr->deviceDim ? crit.alphaHost() : crit.alphaDev();
      slackUbvec = metisHostTight() ? 1.1 : std::max(1.1, 1.1 / std::max(slackAlpha, 1e-6));
      if (_lb_args.debug() > 0 && CkMyPe() == cur_ld_balancer)
        CkPrintf("[%d] MetisLB: %s dimension carried as constraint %d, tolerance %.2f "
                 "(alpha %.2f)\n",
                 CkMyPe(), lbLoadDimName(!ogr->deviceDim), slackIdx, slackUbvec, slackAlpha);
    }
  }
  auto slackOf = [&](int i) {
    return ogr->deviceDim ? hostW[i]
                          : lbObjDeviceLoad(stats->objData[i]);
  };
#endif

  // The object graph as one merged adjacency per vertex. METIS requires a
  // clean undirected structure -- no self-loop, no neighbour repeated within a
  // vertex's list, positive weights -- and none of that is guaranteed: the
  // central statistics are the per-PE commData lists concatenated
  // (CentralLB::depositData) with no merge by (sender, receiver), so one object
  // pair contributes one edge per PE that recorded it. METIS does not reject
  // such input, it walks off its arrays. Merging here also lets any subset of
  // the graph be re-partitioned without rebuilding it.
  int selfLoops = 0, outOfRange = 0, duplicates = 0;
  size_t rawEdges = 0;
  struct EdgeSum { long long bytes = 0, msgs = 0; };
  std::vector<std::map<int, EdgeSum>> adj(numVertices);
  for (int i = 0; i < numVertices; i++)
  {
    auto addEdge = [&](int nbr, int bytes, int msgs) {
      rawEdges++;
      if (nbr == i) { selfLoops++; return; }
      if (nbr < 0 || nbr >= numVertices) { outOfRange++; return; }
      const auto res = adj[i].emplace(nbr, EdgeSum());
      if (!res.second) duplicates++;
      if (bytes > 0) res.first->second.bytes += bytes;
      if (msgs > 0) res.first->second.msgs += msgs;
    };
    for (const auto& outEdge : ogr->vertices[i].sendToList)
      addEdge(outEdge.getNeighborId(), outEdge.getNumBytes(), outEdge.getNumMsgs());
    for (const auto& inEdge : ogr->vertices[i].recvFromList)
      addEdge(inEdge.getNeighborId(), inEdge.getNumBytes(), inEdge.getNumMsgs());
  }
  if ((selfLoops || outOfRange || duplicates) && _lb_args.debug() > 0 &&
      CkMyPe() == cur_ld_balancer)
    CkPrintf("CharmLB> MetisLB: dropped %d self-loop(s) and %d out-of-range "
             "edge(s), merged %d duplicate edge(s) of %zu\n",
             selfLoops, outOfRange, duplicates, rawEdges);

  if (hostByMsgs)
  {
    double sumT = 0.0, sumM = 0.0;
    std::vector<double> msgs(numVertices, 0.0);
    for (int i = 0; i < numVertices; i++)
    {
      for (const auto& nb : adj[i]) msgs[i] += (double)nb.second.msgs;
      sumT += (double)stats->objData[i].wallTime;
      sumM += msgs[i];
    }
    if (sumM > 0.0)
    {
      const double perMsg = sumT / sumM;
      for (int i = 0; i < numVertices; i++)
        if (msgs[i] > 0.0) hostW[i] = msgs[i] * perMsg;
      if (_lb_args.debug() > 0 && CkMyPe() == cur_ld_balancer)
        CkPrintf("[%d] MetisLB: host weights by message count, %.2f us per message over "
                 "%.0f messages\n", CkMyPe(), 1e6 * perMsg, sumM);
    }
  }
  // What an edge costs if the partition cuts it. With a cost table
  // (+LBCostConfig), the transfer cost per interval at the tier the cut lands
  // on: alpha seconds per message plus beta per byte, so a boundary through
  // objects that exchange empty messages is not free. Without one, the bytes.
  const DiffusionCostConfig& costCfg = metisCostConfig();
  auto edgeCost = [&](const EdgeSum& e, DiffusionTier t) -> double {
    if (!costCfg.calibrated) return (double)e.bytes;
    return costCfg.tier[t].alpha * (double)e.msgs + costCfg.tier[t].beta * (double)e.bytes;
  };

  // The two levels balance different resources, so they need different weights.
  // Across GPU groups what counts is device work -- and device memory, when
  // footprints exist, since that is a per-GPU capacity. Within a group every PE
  // drives the same GPU, so spreading device time among them changes nothing
  // and a memory constraint means nothing; what differs there is the host-side
  // work each object costs the PE that runs it. Same split
  // GreedyRefineCentralGPULB makes: cross-group on gpuTime, within-group on
  // wallTime. Vertex index is the objData index (ObjGraph numbers them that
  // way), so both are read off the same object.
  double maxCross = 0.0, maxIntra = 0.0;
  for (int i = 0; i < numVertices; i++)
  {
    // The measured load, not getVertexLoad(): that one floors every object at
    // 0.1 s, and a patch's device or launch time per interval is a few
    // milliseconds to 0.09 s, so the floor made every vertex the same weight
    // and level one balanced object counts, not the dimension it was asked to.
    // Measured 12 Sep 2026 on sph2d: every group-level partition came out 10
    // to 44% over the mean against a 10% tolerance, at both sizes.
    maxCross = std::max(maxCross, ogr->vertices[i].getCompLoad());
    maxIntra = std::max(maxIntra, hostW[i]);
  }
  /** each object load is normalized to an integer between 1 and 256 */
  const double crossRatio = (maxCross == 0) ? 0 : 256.0 / maxCross;
  const double intraRatio = (maxIntra == 0) ? 0 : 256.0 / maxIntra;
  double slackRatio = 0.0;
#if CMK_GPU
  if (slackIdx >= 0)
  {
    double maxSlack = 0.0;
    for (int i = 0; i < numVertices; i++) maxSlack = std::max(maxSlack, slackOf(i));
    slackRatio = (maxSlack == 0) ? 0 : 256.0 / maxSlack;
  }
  // Footprints on the same 1..256 scale as the loads. Whole megabytes, which
  // this used to be, weigh every object under 1 MB the same -- a LeanMD
  // Compute holds 147 KB -- and the memory constraint was an object count.
  double memRatio = 0.0;
  if (memAware)
  {
    size_t maxFp = 0;
    for (int i = 0; i < numVertices; i++)
      maxFp = std::max(maxFp, memModel.footprint(ogr->vertices[i].getVertexId()));
    memRatio = (maxFp == 0) ? 0 : 256.0 / (double)maxFp;
  }
  auto memWeight = [&](int i) {
    return std::max((idx_t)1,
                    (idx_t)ceil(memModel.footprint(ogr->vertices[i].getVertexId()) * memRatio));
  };
#endif

  std::vector<idx_t> vwgtCross((size_t)numVertices * nConstraints);
  std::vector<idx_t> vwgtIntra(numVertices);
  for (int i = 0; i < numVertices; i++)
  {
    idx_t* w = &vwgtCross[(size_t)i * nConstraints];
    // Floored at 1 throughout: METIS needs a positive weight to balance on,
    // and ceil() of a zero load is zero.
    w[0] = std::max((idx_t)1, (idx_t)ceil(ogr->vertices[i].getCompLoad() * crossRatio));
#if CMK_GPU
    if (memAware) w[1] = memWeight(i);
    if (slackIdx >= 0)
      w[slackIdx] = std::max((idx_t)1, (idx_t)ceil(slackOf(i) * slackRatio));
#endif
    vwgtIntra[i] =
        std::max((idx_t)1, (idx_t)ceil(hostW[i] * intraRatio));
  }

  std::array<idx_t, METIS_NOPTIONS> options;
  METIS_SetDefaultOptions(options.data());
  options[METIS_OPTION_NUMBERING] = 0;   // C style numbering
  // Edges to fixed objects the last partitionSubset call kept (see below).
  long long lastFixedEdges = 0;
  // A METIS call returned an error: the step keeps the current mapping.
  int metisError = 0;

  // Partition the subgraph induced by `verts` into `nparts`, returning a part
  // number per entry of `verts`. Edges leaving the subset are dropped: at the
  // second level they are the traffic the first level already decided to pay.
  // `ubvecIn` gives each constraint its own tolerance; null means METIS's
  // usual 1.1 for every one. `tier` is what a cut edge is paid at: across
  // groups the transport between two GPUs, within a group the one between
  // two PEs of a process.
  //
  // Edges to FIXED objects are kept. A non-migratable object is not a vertex
  // of the subgraph, but it sits in one of the parts being cut, and the
  // traffic between it and a migratable object is paid as any other cut edge
  // is, unless the object lands in that part. Without them, objects that talk
  // only to fixed ones are a graph with no edges, and METIS scatters them.
  //
  // METIS has no fixed vertices, so the traffic is carried by one anchor
  // vertex per part: an edge from a migratable vertex to the anchor of part p
  // weighs what that vertex exchanges with the fixed objects of p. Anchors
  // carry the least weight METIS allows in the load constraints, so the
  // balance is unchanged, and METIS keeps each anchor with the vertices that
  // talk to it.
  //
  // An anchor must also be ALONE in its part, or the encoding says nothing:
  // METIS balances load, not anchor membership, and the cheapest cut can merge
  // two anchors into one part. So the anchors get a balance constraint of
  // their own (see below) that allows exactly one per part, and the anchor's
  // part is then its label. Should METIS still fail to keep them apart, the
  // caller relabels the parts to the fixed objects their vertices talk to most
  // (fixedOverlap[part][label], the summed edge cost, filled in only then).
  // `fixedPartOf` says which part a vertex outside the subset is fixed in, or
  // -1 for one that is not fixed here (a migratable vertex of another group at
  // the second level, whose edge stays dropped). `anchorsPinned` reports which
  // of the two happened.
  //
  // The current placement does not enter the graph: what a repartition costs
  // is judged on the whole mapping, by the floor and, when one is given, the
  // cut ceiling below.
  auto partitionSubset = [&](const std::vector<int>& verts, idx_t nparts,
                             const std::vector<real_t>* tpwgts,
                             const std::vector<idx_t>& weights,
                             int ncon_in,
                             const std::vector<real_t>* ubvecIn,
                             DiffusionTier tier,
                             const std::function<int(int)>& fixedPartOf,
                             LabelOverlap* fixedOverlap,
                             bool* anchorsPinned) -> std::vector<idx_t>
  {
    const idx_t nv = (idx_t)verts.size();
    std::vector<idx_t> parts(verts.size(), 0);
    if (fixedOverlap) fixedOverlap->clear();
    lastFixedEdges = 0;
    if (nv == 0 || nparts <= 1) return parts;

    std::unordered_map<int, idx_t> local;
    local.reserve(verts.size() * 2);
    for (idx_t k = 0; k < nv; k++) local[verts[k]] = k;

    // Per vertex, the cost of its traffic with the fixed objects of each part.
    std::vector<std::map<int, double>> fixedAff(nv);
    long long fixedEdges = 0;
    for (idx_t k = 0; k < nv; k++)
    {
      for (const auto& nb : adj[verts[k]])
      {
        if (local.find(nb.first) != local.end()) continue;
        const int p = fixedPartOf(nb.first);
        if (p < 0 || p >= (int)nparts) continue;
        fixedAff[k][p] += edgeCost(nb.second, tier);
        fixedEdges++;
      }
    }
    lastFixedEdges = fixedEdges;
    bool anchored = false;
    for (idx_t k = 0; k < nv && !anchored; k++) anchored = !fixedAff[k].empty();
    const idx_t nAll = nv + (anchored ? nparts : 0);
    // With anchors, one more balance constraint: each anchor weighs 1 in it
    // and every real vertex 0, every part is owed 1/nparts of it, and the
    // tolerance 1 + 1/nparts is below what a second anchor in any part -- or
    // in either half of any bisection on the way there -- would cost. So
    // every part holds exactly one anchor.
    const int nconAll = anchored ? ncon_in + 1 : ncon_in;

    std::vector<std::vector<std::pair<idx_t, double>>> anchorEdges(anchored ? nparts : 0);
    std::vector<idx_t> xadj(nAll + 1), adjncy, adjwgt;
    std::vector<double> cost;
    std::vector<idx_t> lvwgt((size_t)nAll * nconAll, 0);
    idx_t e = 0;
    for (idx_t k = 0; k < nv; k++)
    {
      xadj[k] = e;
      for (int c = 0; c < ncon_in; c++)
        lvwgt[(size_t)k * nconAll + c] = weights[(size_t)verts[k] * ncon_in + c];
      for (const auto& nb : adj[verts[k]])
      {
        const auto it = local.find(nb.first);
        if (it == local.end()) continue;
        adjncy.push_back(it->second);
        cost.push_back(edgeCost(nb.second, tier));
        e++;
      }
      for (const auto& fa : fixedAff[k])
      {
        const double c = fa.second;
        adjncy.push_back(nv + (idx_t)fa.first);
        cost.push_back(c);
        e++;
        anchorEdges[fa.first].push_back(std::make_pair(k, c));
      }
    }
    // The anchors: the least weight METIS allows in the load constraints, 1
    // in their own, and their own edge lists, since METIS wants every edge
    // from both ends.
    for (idx_t p = 0; p < (anchored ? nparts : 0); p++)
    {
      for (int c = 0; c < nconAll; c++) lvwgt[(size_t)(nv + p) * nconAll + c] = 1;
      xadj[nv + p] = e;
      for (const auto& ae : anchorEdges[p])
      {
        adjncy.push_back(ae.first);
        cost.push_back(ae.second);
        e++;
      }
    }
    xadj[nAll] = e;
    // Positive and in range: idx_t is 32 bits in a stock METIS build, and
    // METIS sums edge weights into it -- the cut, and the merged edges of a
    // coarse vertex -- so the TOTAL has to fit, not just the heaviest edge.
    // 2026-09-15: raw byte counts over a 20-step leanmd window summed to
    // 4.4e10 and METIS walked off its arrays in coarsening (replayed against
    // a debug libmetis: ComputeCut != mincut). The heaviest edge of this
    // subset maps to 2^20 unless the total would then pass 2^30, in which
    // case the total does. Both endpoints sum the same records, so the
    // weight stays symmetric either way, which METIS requires.
    double maxCost = 0.0, sumCost = 0.0;
    for (double c : cost) { maxCost = std::max(maxCost, c); sumCost += c; }
    const double scale = (maxCost > 0.0)
        ? std::min((double)(1 << 20) / maxCost, (double)(1 << 30) / sumCost)
        : 1.0;
    adjwgt.reserve(cost.size());
    for (double c : cost)
      adjwgt.push_back((idx_t)std::min<long long>(
          std::max<long long>((long long)llround(c * scale), 1),
          (long long)std::numeric_limits<idx_t>::max()));
    // METIS reads the zeroth element even when there are no edges.
    if (adjncy.empty()) { adjncy.push_back(0); adjwgt.push_back(1); }

    idx_t ncon = nconAll, nv_arg = nAll, np = nparts, edgecut = 0;
    std::vector<real_t> ubvec(nconAll, (real_t)1.1);
    if (ubvecIn != nullptr)
      for (int c = 0; c < ncon_in && c < (int)ubvecIn->size(); c++) ubvec[c] = (*ubvecIn)[c];
    std::vector<real_t> tpwgtsAll;
    if (anchored)
    {
      ubvec[ncon_in] = (real_t)(1.0 + 1.0 / (double)nparts);
      tpwgtsAll.assign((size_t)nparts * nconAll, (real_t)(1.0 / (double)nparts));
      if (tpwgts != nullptr)
        for (idx_t p = 0; p < nparts; p++)
          for (int c = 0; c < ncon_in; c++)
            tpwgtsAll[(size_t)p * nconAll + c] = (*tpwgts)[(size_t)p * ncon_in + c];
    }
    std::vector<idx_t> partsAll(nAll, 0);
    // Recursive bisection. Direct k-way was measured against it on leanmd
    // 8x8x8: the same cut (460-465 MB against 476-528 MB) and the same steps
    // (228-253 ms). On a ring of GPUs with a gradient the balancing flow is a
    // chain around the ring, each hop carried by the objects that straddle
    // that boundary at no new cut, which a bisection cannot use; the dense GPU
    // held no straddlers under the local compute map, so the chain was not
    // available to either method.
    real_t* tp = anchored ? tpwgtsAll.data()
                          : (tpwgts ? const_cast<real_t*>(tpwgts->data()) : nullptr);
    // METIS checks nothing: an index out of range, a neighbour listed twice
    // or an edge present at one end only walks it off its arrays inside
    // coarsening. Under +LBDebug, verify the CSR before handing it over.
    if (_lb_args.debug() > 0)
    {
      long long bad = 0, unpaired = 0, dup = 0, asymW = 0, sumW = 0;
      idx_t maxW = 0;
      std::unordered_map<long long, std::pair<int, idx_t>> seen;
      for (idx_t u = 0; u < nAll; u++)
      {
        if (xadj[u] > xadj[u + 1] || xadj[u + 1] > (idx_t)adjncy.size()) { bad++; continue; }
        for (idx_t j = xadj[u]; j < xadj[u + 1]; j++)
        {
          const idx_t v = adjncy[j];
          if (v < 0 || v >= nAll || v == u) { bad++; continue; }
          sumW += adjwgt[j];
          maxW = std::max(maxW, adjwgt[j]);
          const long long key = (u < v) ? ((long long)u * nAll + v) : ((long long)v * nAll + u);
          auto& rec = seen[key];
          if (rec.first == 0) rec.second = adjwgt[j];
          else if (rec.second != adjwgt[j]) asymW++;
          rec.first++;
        }
      }
      for (const auto& kv : seen)
      {
        if (kv.second.first == 1) unpaired++;
        else if (kv.second.first > 2) dup++;
      }
      CkPrintf("[%d] MetisLB check: %d vertices, %zu edge entries (xadj end %d), "
               "%lld bad, %lld unpaired, %lld duplicated, %lld weight-asymmetric; "
               "max weight %d, total %lld\n",
               CkMyPe(), (int)nAll, adjncy.size(), (int)xadj[nAll], bad, unpaired, dup,
               asymW, (int)maxW, sumW);
      if (bad || unpaired || dup)
        CkAbort("MetisLB: invalid graph handed to METIS (see the check line above)");
      // CHARM_DEBUG_METIS=<dir>: write the exact call so it can be replayed
      // against libmetis off the machine.
      static const char* dumpDir = getenv("CHARM_DEBUG_METIS");
      if (dumpDir != nullptr)
      {
        static int seq = 0;
        char path[1024];
        snprintf(path, sizeof(path), "%s/metis_pe%d_%d.txt", dumpDir, CkMyPe(), seq++);
        FILE* f = fopen(path, "w");
        if (f != nullptr)
        {
          fprintf(f, "%d %d %zu %d %d\n", (int)nAll, (int)nconAll, adjncy.size(), (int)nparts, 0);
          for (idx_t u = 0; u <= nAll; u++) fprintf(f, "%d ", (int)xadj[u]); fprintf(f, "\n");
          for (size_t j = 0; j < adjncy.size(); j++) fprintf(f, "%d ", (int)adjncy[j]); fprintf(f, "\n");
          for (size_t j = 0; j < adjwgt.size(); j++) fprintf(f, "%d ", (int)adjwgt[j]); fprintf(f, "\n");
          for (size_t j = 0; j < lvwgt.size(); j++) fprintf(f, "%d ", (int)lvwgt[j]); fprintf(f, "\n");
          fprintf(f, "%d\n", tp ? 1 : 0);
          if (tp) { for (size_t j = 0; j < (size_t)nparts * nconAll; j++) fprintf(f, "%.9g ", (double)tp[j]); fprintf(f, "\n"); }
          for (int c = 0; c < nconAll; c++) fprintf(f, "%.9g ", (double)ubvec[c]); fprintf(f, "\n");
          for (int o = 0; o < METIS_NOPTIONS; o++) fprintf(f, "%d ", (int)options[o]); fprintf(f, "\n");
          fclose(f);
          CkPrintf("[%d] MetisLB: call written to %s\n", CkMyPe(), path);
        }
      }
    }
    const int status =
        METIS_PartGraphRecursive(&nv_arg, &ncon, xadj.data(), adjncy.data(), lvwgt.data(),
                                 nullptr, adjwgt.data(), &np, tp, ubvec.data(), options.data(),
                                 &edgecut, partsAll.data());
    if (status != METIS_OK)
    {
      metisError = status;
      if (anchorsPinned) *anchorsPinned = false;
      return parts;
    }
    std::copy(partsAll.begin(), partsAll.begin() + nv, parts.begin());
    if (anchorsPinned) *anchorsPinned = false;
    if (anchored)
    {
      // Did METIS keep the anchors apart? Then part q is named after the
      // anchor it holds. Otherwise the caller names the parts after the fixed
      // objects their vertices talk to most, the best that is left.
      //
      // Part q was sized by target q, so naming it after anchor p is right
      // only when targets p and q are the same share, as the relabels require
      // (kRelabelShareTolerance): on a PE that already carries fixed load the
      // target is smaller, and a part sized for an empty PE named after it
      // overloads it by the difference. Such a naming falls back to the
      // caller's share-respecting relabel.
      std::vector<int> label(nparts, -1);
      bool distinct = true;
      for (idx_t p = 0; p < nparts && distinct; p++)
      {
        const idx_t q = partsAll[nv + p];
        if (q < 0 || q >= nparts || label[q] >= 0) distinct = false;
        else label[q] = (int)p;
      }
      for (idx_t q = 0; q < nparts && distinct && tpwgts != nullptr; q++)
      {
        const idx_t p = label[q];
        if (p == q) continue;
        for (int c = 0; c < ncon_in && distinct; c++)
        {
          const double shareQ = (*tpwgts)[(size_t)q * ncon_in + c];
          const double shareP = (*tpwgts)[(size_t)p * ncon_in + c];
          const double scale = std::max(1e-12, std::max(std::fabs(shareQ), std::fabs(shareP)));
          if (std::fabs(shareQ - shareP) > kRelabelShareTolerance * scale) distinct = false;
        }
      }
      if (distinct)
      {
        for (idx_t k = 0; k < nv; k++) parts[k] = (idx_t)label[partsAll[k]];
        if (anchorsPinned) *anchorsPinned = true;
      }
      else if (fixedOverlap)
      {
        fixedOverlap->assign(nparts, std::map<int, double>());
        for (idx_t k = 0; k < nv; k++)
          for (const auto& fa : fixedAff[k])
            (*fixedOverlap)[partsAll[k]][fa.first] += fa.second;
      }
    }
    return parts;
  };

  // Two-level, as GreedyRefineCentralGPULB is: the resource an object
  // contends for is the GPU, and several PEs share one. Partitioning straight
  // into availProcSize parts balances per-PE load and minimises PE-to-PE edge
  // cut, when what decides the step time is the aggregate load per GPU, and
  // traffic between PEs sharing a GPU costs almost nothing. So cut across GPU
  // groups first, then split each group's objects over the PEs that drive that
  // GPU. With one group (a build without a GPU, where gpu_device_id is the same
  // everywhere) this reduces to the flat partition.
  std::vector<std::vector<int>> grpPes;
  std::unordered_map<uint64_t, int> gpuIdToIdx;
  for (int pe = 0; pe < (int)parr->procs.size(); pe++)
  {
    if (!stats->procs[pe].available) continue;
    const uint64_t devId = stats->procs[pe].gpu_device_id;
    const auto it = gpuIdToIdx.find(devId);
    if (it == gpuIdToIdx.end())
    {
      gpuIdToIdx[devId] = grpPes.size();
      grpPes.push_back(std::vector<int>(1, pe));
    }
    else
      grpPes[it->second].push_back(pe);
  }
  const idx_t nGroups = (idx_t)grpPes.size();
  if (nGroups < 1)
  {
    ogr->convertDecisions(stats);
    delete parr;
    delete ogr;
    return;
  }

  // Where each PE sits, and what load is already nailed down there. A
  // non-migratable object is not partitioned -- it is fixed load on the PE it
  // is already on, GPU-side for its group and CPU-side for its PE -- and the
  // PE's measured background walltime is fixed CPU load too. METIS has no
  // notion of a part that starts out partly full, so this is expressed by
  // shrinking that part's target share by what it already carries. Partitioning
  // pinned objects along with the rest and then declining to move them, which
  // is the obvious shortcut, leaves their weight counted against whichever part
  // METIS chose rather than the one they are actually on.
  std::vector<int> groupOfPe(parr->procs.size(), -1);
  for (idx_t g = 0; g < nGroups; g++)
    for (int pe : grpPes[g]) groupOfPe[pe] = (int)g;
  // Where the groups sit: the process and the physical node of each, as the predicates the cut
  // pricing relies on see them (a multi-device process puts several groups in one process).
  if (_lb_args.debug() > 0 && CkMyPe() == cur_ld_balancer)
    for (idx_t g = 0; g < nGroups; g++)
      if (!grpPes[g].empty())
        CkPrintf("[%d] MetisLB group %d: %d PE(s) %d-%d, process %d, physical node %d, device id %llx\n",
                 CkMyPe(), (int)g, (int)grpPes[g].size(), grpPes[g].front(), grpPes[g].back(),
                 metisProcOf(grpPes[g].front()), metisHostOf(grpPes[g].front()),
                 (unsigned long long)stats->procs[grpPes[g].front()].gpu_device_id);

  // Relative PE speed. normalize_speed() has already scaled these against the
  // fastest PE but has not touched any object's measured load, so the work
  // stays raw and the capacity is what varies: a PE of speed s should be
  // targeted with s times the share of an identical fast one. Expressed
  // through the target weights rather than the object weights, since it is a
  // property of the processor, not of the object.
  std::vector<double> peSpeed(parr->procs.size(), 1.0);
  for (int pe = 0; pe < (int)parr->procs.size(); pe++)
  {
    const double sp = stats->procs[pe].pe_speed;
    peSpeed[pe] = (sp > 0.0) ? sp : 1.0;
  }

  std::vector<double> fixedCross(nGroups, 0.0), fixedMem(nGroups, 0.0), fixedSlack(nGroups, 0.0);
  std::vector<double> fixedCpu(parr->procs.size(), 0.0);
  for (int pe = 0; pe < (int)parr->procs.size(); pe++)
    if (groupOfPe[pe] >= 0)
    {
      fixedCpu[pe] = stats->procs[pe].bg_walltime * intraRatio;
      // When host time is the slack constraint, the PEs' background time is
      // fixed host load on their group.
      if (slackIdx >= 0 && ogr->deviceDim)
        fixedSlack[groupOfPe[pe]] += stats->procs[pe].bg_walltime * slackRatio;
    }

  std::vector<int> migVerts;
  migVerts.reserve(numVertices);
  for (int i = 0; i < numVertices; i++)
  {
    if (ogr->vertices[i].isMigratable()) { migVerts.push_back(i); continue; }
    const int pe = ogr->vertices[i].getCurrentPe();
    if (pe < 0 || pe >= (int)groupOfPe.size() || groupOfPe[pe] < 0) continue;
    fixedCross[groupOfPe[pe]] += ogr->vertices[i].getCompLoad() * crossRatio;
    fixedCpu[pe] += stats->objData[i].wallTime * intraRatio;
#if CMK_GPU
    if (memAware) fixedMem[groupOfPe[pe]] += (double)memWeight(i);
    if (slackIdx >= 0) fixedSlack[groupOfPe[pe]] += slackOf(i) * slackRatio;
#endif
  }

  // What each group can hold in the memory dimension, in its weight units: the
  // footprints already on it plus the room the contract plans against, H_g.
  // Its share of the whole is its share of the target, so a device with less
  // room is asked to hold fewer bytes. The tolerance is where a group would
  // actually overflow: with room to spare the constraint gets out of the load
  // dimension's way, and it tightens toward METIS's usual 1.1 as memory fills.
  // The verifier still repairs whatever residue the tolerance leaves.
  std::vector<double> memCap(nGroups, 0.0);
  double memUbvec = 1.1;
#if CMK_GPU
  if (memAware)
  {
    for (int i = 0; i < numVertices; i++)
    {
      const int pe = ogr->vertices[i].getCurrentPe();
      if (pe >= 0 && pe < (int)groupOfPe.size() && groupOfPe[pe] >= 0)
        memCap[groupOfPe[pe]] += (double)memWeight(i);
    }
    for (idx_t g = 0; g < nGroups; g++)
    {
      const int d = memModel.deviceIndexOf(stats->procs[grpPes[g][0]].gpu_device_id);
      if (d >= 0) memCap[g] += (double)memModel.finalRoom(d, 0.95) * memRatio;
    }
  }
#endif

  // Level one: migratable objects to GPU groups, on the binding dimension (and
  // device memory), each group's share of it less what it already carries.
  double movCross = 0.0, movMem = 0.0, movSlack = 0.0;
  for (int v : migVerts)
  {
    movCross += (double)vwgtCross[(size_t)v * nConstraints];
    if (memAware) movMem += (double)vwgtCross[(size_t)v * nConstraints + 1];
    if (slackIdx >= 0) movSlack += (double)vwgtCross[(size_t)v * nConstraints + slackIdx];
  }
  const double allCross =
      movCross + std::accumulate(fixedCross.begin(), fixedCross.end(), 0.0);
  const double allMem =
      movMem + std::accumulate(fixedMem.begin(), fixedMem.end(), 0.0);
  const double allSlack =
      movSlack + std::accumulate(fixedSlack.begin(), fixedSlack.end(), 0.0);

  std::vector<real_t> tpwgts((size_t)nGroups * nConstraints);
  {
    std::vector<double> want((size_t)nGroups * nConstraints, 0.0);
    std::vector<double> sum(nConstraints, 0.0);
    // What fraction of the whole each group should end up with, per
    // dimension. Of device load, one device's worth: every group is one GPU.
    // Of host load, the summed speed of its PEs.
    double speedAll = 0.0;
    for (idx_t g2 = 0; g2 < nGroups; g2++)
      for (int pe : grpPes[g2]) speedAll += peSpeed[pe];
    const bool deviceIsResource = ogr->deviceDim;
    const double memCapAll = std::accumulate(memCap.begin(), memCap.end(), 0.0);
    double memHeadroom = std::numeric_limits<double>::max();
    for (idx_t g = 0; g < nGroups; g++)
    {
      double grpSpeed = 0.0;
      for (int pe : grpPes[g]) grpSpeed += peSpeed[pe];
      const double devShare = 1.0 / (double)nGroups;
      const double hostShare = speedAll > 0.0
          ? grpSpeed / speedAll
          : (double)grpPes[g].size() / (double)parr->availProcSize;
      const double share = deviceIsResource ? devShare : hostShare;
      double* wg = &want[(size_t)g * nConstraints];
      wg[0] = std::max(1e-6, allCross * share - fixedCross[g]);
      sum[0] += wg[0];
      if (memAware)
      {
        const double memShare = memCapAll > 0.0 ? memCap[g] / memCapAll : share;
        wg[1] = std::max(1e-6, allMem * memShare - fixedMem[g]);
        sum[1] += wg[1];
        // How far over its target group g's migratable bytes may run before
        // the group overflows.
        if (memCapAll > 0.0)
          memHeadroom = std::min(memHeadroom, (memCap[g] - fixedMem[g]) / wg[1]);
      }
      if (slackIdx >= 0)
      {
        // The other dimension's share: a group of ppn PEs takes ppn PEs' worth
        // of host time and one GPU's worth of device time.
        const double slackShare = deviceIsResource ? hostShare : devShare;
        wg[slackIdx] = std::max(1e-6, allSlack * slackShare - fixedSlack[g]);
        sum[slackIdx] += wg[slackIdx];
      }
    }
    for (idx_t g = 0; g < nGroups; g++)
      for (int c = 0; c < nConstraints; c++)
        tpwgts[(size_t)g * nConstraints + c] =
            (real_t)(want[(size_t)g * nConstraints + c] / sum[c]);
    // tpwgts are renormalised over the migratable total, which the want[]
    // above already sums to unless a group's share was clamped; the margin
    // absorbs that and METIS's own slop.
    if (memAware && memHeadroom < std::numeric_limits<double>::max())
      memUbvec = std::max(1.1, 0.9 * memHeadroom);
    if (memAware && _lb_args.debug() > 0 && CkMyPe() == cur_ld_balancer)
      CkPrintf("[%d] MetisLB: memory constraint tolerance %.2f (fill %.3f of what the "
               "groups can hold)\n",
               CkMyPe(), memUbvec, memCapAll > 0.0 ? allMem / memCapAll : 0.0);
  }

  if (_lb_args.debug() > 0 && CkMyPe() == cur_ld_balancer)
    CkPrintf("[%d] MetisLB partitioning %d migratable of %d objects over %d GPU group(s) "
             "of %d PEs\n", CkMyPe(), (int)migVerts.size(), (int)numVertices, (int)nGroups,
             parr->availProcSize);

  // The tier a cross-group edge is paid at. Groups are GPUs: two on one host
  // talk over CUDA IPC, two on different hosts over the network. METIS takes
  // one weight per edge, not one per pair of parts, so if any two groups sit
  // on different hosts every cross-group edge is priced at the network tier
  // -- the over-priced direction, which keeps objects where they are rather
  // than moving them onto a boundary the price understated.
  DiffusionTier crossTier = DIFF_TIER_IPC_CROSS_GPU;
  for (idx_t g = 1; g < nGroups; g++)
    if (!grpPes[g].empty() && !grpPes[0].empty() &&
        !metisSameHost(grpPes[0][0], grpPes[g][0]))
      crossTier = DIFF_TIER_INTER_NODE;

  std::vector<real_t> ubvecCross(nConstraints, (real_t)1.1);
  // The load tolerance across groups: 1.01, not METIS's usual 1.1. METIS
  // minimises the cut and promises the load only WITHIN the tolerance, so
  // where in that band a partition lands is an accident of the input -- and
  // the input is measured loads, which differ between runs of one command,
  // which to a multilevel partitioner is a different graph. At 1.1 the most
  // loaded group lands anywhere from the mean to 1.2 times it; at 1.01 within
  // about 2% of it, for a slightly larger cut. CHARM_METIS_UBVEC sets it.
  if (!ubvecCross.empty()) ubvecCross[0] = (real_t)1.01;
  if (memAware) ubvecCross[1] = (real_t)memUbvec;
  if (slackIdx >= 0) ubvecCross[slackIdx] = (real_t)slackUbvec;
  if (const char* e = getenv("CHARM_METIS_UBVEC"))
  {
    const double u = atof(e);
    if (u > 1.0) ubvecCross[0] = (real_t)u;
  }
  if (_lb_args.debug() > 0 && CkMyPe() == cur_ld_balancer)
    CkPrintf("[%d] MetisLB: load tolerance across groups %.3f\n", CkMyPe(),
             (double)ubvecCross[0]);
  // A fixed object's group, for the edges to it.
  auto fixedGroupOf = [&](int v) -> int {
    if (ogr->vertices[v].isMigratable()) return -1;
    const int pe = ogr->vertices[v].getCurrentPe();
    return (pe >= 0 && pe < (int)groupOfPe.size()) ? groupOfPe[pe] : -1;
  };
  LabelOverlap fixedOverlap;
  bool anchorsPinned = false;
  const std::vector<idx_t> groupOf = partitionSubset(
      migVerts, nGroups, nGroups > 1 ? &tpwgts : nullptr, vwgtCross, nConstraints, &ubvecCross,
      crossTier, fixedGroupOf, &fixedOverlap, &anchorsPinned);
  const long long fixedEdgesLevelOne = lastFixedEdges;

  // Level one's labels. With edges to fixed objects the part numbers are
  // relabelled to the groups whose fixed objects the parts talk to most:
  // that is what makes the anchors mean anything, so it is not optional.
  // Scratch-remap, where it is on, labels the rest: the group each part
  // becomes is the group its objects mostly come from, where the shares
  // allow.
  std::vector<idx_t> groupLabel = groupOf;
  int relabelledGroups = 0, relabelledPes = 0;
  if (nGroups > 1 && !anchorsPinned && (metisRemapOn() || !fixedOverlap.empty()))
  {
    std::vector<int> cur(migVerts.size(), -1);
    for (size_t k = 0; k < migVerts.size(); k++)
    {
      const int pe = ogr->vertices[migVerts[k]].getCurrentPe();
      if (pe >= 0 && pe < (int)groupOfPe.size()) cur[k] = groupOfPe[pe];
    }
    std::vector<std::vector<double>> shares(nGroups);
    for (idx_t g = 0; g < nGroups; g++)
      for (int c = 0; c < nConstraints; c++)
        shares[g].push_back(tpwgts[(size_t)g * nConstraints + c]);
    const LabelOverlap byPlace = metisRemapOn() ? overlapWithCurrent(groupOf, (int)nGroups, cur)
                                                : LabelOverlap();
    const std::vector<int> sigma =
        fixedOverlap.empty() ? relabelByWeight(byPlace, (int)nGroups, shares)
                             : relabelByWeight(fixedOverlap, (int)nGroups, shares, &byPlace);
    for (idx_t g = 0; g < nGroups; g++)
      if (sigma[g] != (int)g) relabelledGroups++;
    for (size_t k = 0; k < migVerts.size(); k++) groupLabel[k] = sigma[groupOf[k]];
  }
  if (_lb_args.debug() > 0 && CkMyPe() == cur_ld_balancer && fixedEdgesLevelOne > 0)
    CkPrintf("[%d] MetisLB level one: %lld edge(s) to fixed objects kept through %d anchor(s), "
             "%s\n",
             CkMyPe(), fixedEdgesLevelOne, (int)nGroups,
             anchorsPinned ? "each pinned to its own part"
                           : "NOT kept apart by METIS; parts relabelled to the fixed objects "
                             "they talk to");

  // What level one actually achieved in the dimension it balanced, group by
  // group, against where the objects came from. METIS's tolerance is a
  // request; with several constraints and heavy edges it is not always met,
  // and a partition that leaves one group far over the mean is worth seeing
  // before the levels below build on it.
  if (_lb_args.debug() > 1 && CkMyPe() == cur_ld_balancer && nGroups > 1)
  {
    std::vector<double> was(nGroups, 0.0), now(nGroups, 0.0);
    std::vector<double> loads;
    int zeros = 0;
    for (size_t k = 0; k < migVerts.size(); k++)
    {
      const double l = ogr->vertices[migVerts[k]].getCompLoad();
      const int pe = ogr->vertices[migVerts[k]].getCurrentPe();
      if (pe >= 0 && pe < (int)groupOfPe.size() && groupOfPe[pe] >= 0) was[groupOfPe[pe]] += l;
      now[groupLabel[k]] += l;
      loads.push_back(l);
      if (l <= 0.0) zeros++;
    }
    std::sort(loads.begin(), loads.end(), std::greater<double>());
    std::string line;
    char buf[96];
    for (idx_t g = 0; g < nGroups; g++)
    {
      snprintf(buf, sizeof buf, " g%d %.4f->%.4f", (int)g, was[g], now[g]);
      line += buf;
    }
    CkPrintf("[%d] MetisLB level one (%s):%s; %d of %zu objects carry none; largest %.4f %.4f %.4f %.4f %.4f\n",
             CkMyPe(), lbLoadDimName(ogr->deviceDim), line.c_str(), zeros, loads.size(),
             loads.size() > 0 ? loads[0] : 0.0, loads.size() > 1 ? loads[1] : 0.0,
             loads.size() > 2 ? loads[2] : 0.0, loads.size() > 3 ? loads[3] : 0.0,
             loads.size() > 4 ? loads[4] : 0.0);
  }

  std::vector<std::vector<int>> grpVerts(nGroups);
  for (size_t k = 0; k < migVerts.size(); k++)
    grpVerts[groupLabel[k]].push_back(migVerts[k]);

  // Among the moves a refinement could make, the one that leaves the two
  // sides nearest level, and among those within a thousandth of the busier
  // side's level of it -- uniform loads tie every candidate -- the one that
  // cuts the least traffic: what it exchanges with the receiving side less
  // what it exchanges with its own. sideOf names the side a vertex is on.
  // Scoring a candidate walks its edges, so only the kTiesScored tied
  // candidates nearest level are scored (the first in the list among equals),
  // and a move costs one pass over the candidates plus that many adjacency
  // lists, whatever the number of ties.
  static const size_t kTiesScored = 32;
  std::vector<std::pair<int, double>> ties;
  auto pickMove = [&](const std::vector<int>& list, const std::vector<std::pair<int, double>>& cands,
                      const std::function<int(int)>& sideOf, int from, int to, double top,
                      DiffusionTier tier) -> int {
    double bestGap = std::numeric_limits<double>::max();
    for (const auto& c : cands) bestGap = std::min(bestGap, c.second);
    const double tieLimit = bestGap + 1e-3 * top;
    ties.clear();
    for (const auto& c : cands)
      if (c.second <= tieLimit) ties.push_back(c);
    if (ties.size() > kTiesScored)
    {
      std::nth_element(ties.begin(), ties.begin() + kTiesScored, ties.end(),
                       [](const std::pair<int, double>& a, const std::pair<int, double>& b) {
                         return a.second != b.second ? a.second < b.second : a.first < b.first;
                       });
      ties.resize(kTiesScored);
    }
    int best = -1;
    double bestNet = 0.0, bestNearGap = 0.0;
    for (const auto& c : ties)
    {
      double net = 0.0;
      for (const auto& nb : adj[list[c.first]])
      {
        const int side = sideOf(nb.first);
        if (side == to) net += edgeCost(nb.second, tier);
        else if (side == from) net -= edgeCost(nb.second, tier);
      }
      if (best < 0 || net > bestNet || (net == bestNet && c.second < bestNearGap))
      {
        best = c.first;
        bestNet = net;
        bestNearGap = c.second;
      }
    }
    return best;
  };

  // The refinements of the current mapping (nearFirst below) send an object to
  // a side that holds one of its neighbours when such a move lowers the
  // busier of the two sides below `top`: of the objects in `list` (all on side
  // `from`) and the sides their neighbours are on (sideOf), the move that cuts
  // the least traffic among those that leave the receiving side at or below
  // `limit`; with no such move, the one whose busier side ends least busy,
  // the least traffic cut breaking ties. fromAfter(k) is the level of `from`
  // without object k, toAfter(k, side) that of `side` with it (negative for a
  // move not allowed). Moves to the least busy side instead would scatter the
  // objects and raise the cut at every step. Returns {-1, -1} for none.
  auto nearMove = [&](const std::vector<int>& list, const std::function<int(int)>& sideOf,
                      int from, double top, double limit,
                      const std::function<double(int)>& fromAfter,
                      const std::function<double(int, int)>& toAfter,
                      DiffusionTier tier) -> std::pair<int, int> {
    std::pair<int, int> inLimit(-1, -1), level(-1, -1);
    double inNet = 0.0, inAfter = 0.0, lvNet = 0.0, lvAfter = 0.0;
    std::map<int, double> traffic;  // side -> what the object exchanges with it
    for (size_t k = 0; k < list.size(); k++)
    {
      traffic.clear();
      for (const auto& nb : adj[list[k]])
      {
        const int side = sideOf(nb.first);
        if (side >= 0) traffic[side] += edgeCost(nb.second, tier);
      }
      const auto own = traffic.find(from);
      const double ownCost = own == traffic.end() ? 0.0 : own->second;
      const double fa = fromAfter((int)k);
      for (const auto& st : traffic)
      {
        if (st.first == from) continue;
        const double ta = toAfter((int)k, st.first);
        if (ta < 0.0) continue;
        const double a = std::max(fa, ta);
        if (a >= top * (1.0 - 1e-9)) continue;
        const double net = st.second - ownCost;
        if (ta <= limit &&
            (inLimit.first < 0 || net > inNet || (net == inNet && a < inAfter)))
        {
          inLimit = std::make_pair((int)k, st.first);
          inNet = net;
          inAfter = a;
        }
        if (level.first < 0 || a < lvAfter - 1e-3 * top ||
            (a <= lvAfter + 1e-3 * top && net > lvNet))
        {
          level = std::make_pair((int)k, st.first);
          lvNet = net;
          lvAfter = a;
        }
      }
    }
    return inLimit.first >= 0 ? inLimit : level;
  };

  // METIS meets its balance only to within its tolerance at each bisection,
  // which with fixed objects -- anchor vertices and a balance constraint of
  // their own -- leaves a part an object or more over its share of a uniform
  // load, and the floor below then keeps that mapping step after step. So the
  // groups are refined in the dimension level one balanced: an object moves
  // from the group with the most of it to the group with the least while that
  // lowers the busier of the two (pickMove). In the host dimension a group's
  // level is what each of its PEs would carry with the objects spread by
  // speed: its background as measured plus object time per unit of speed, as
  // the test below counts a PE. A move the receiving group's device memory
  // cannot hold, as level one's memory constraint counts it, is not made,
  // and the next least busy group is tried instead.
  // With one PE per device every group is one PE, and this is the only
  // refinement there is.
  // With a cost table the refinements are not priced, so METIS's own answer
  // is kept to be priced against the refined one (below).
  const std::vector<std::vector<int>> grpVertsMetis =
      costCfg.calibrated ? grpVerts : std::vector<std::vector<int>>();
  // Refines the groups' object lists gv in place; returns the objects moved.
  // With band >= 0 it stops once the busiest group is within that fraction
  // of the level every group would have with the load spread evenly, and
  // tries the groups that hold a neighbour of the moving object first
  // (nearMove): the refinement of the current mapping.
  auto refineGroups = [&](std::vector<std::vector<int>>& gv, double band) -> int {
    const bool nearFirst = band >= 0.0;
    int moved = 0;
    const bool devBinds = ogr->deviceDim;
    std::vector<double> grpLoad(nGroups, 0.0), grpBg(nGroups, 0.0), grpSpeedOf(nGroups, 0.0);
    for (idx_t g = 0; g < nGroups; g++)
      for (int pe : grpPes[g])
      {
        grpSpeedOf[g] += peSpeed[pe];
        if (!devBinds) grpBg[g] += stats->procs[pe].bg_walltime;
      }
    std::vector<int> grpOfVertex(numVertices, -1);
    for (int i = 0; i < numVertices; i++)
    {
      if (ogr->vertices[i].isMigratable()) continue;
      const int pe = ogr->vertices[i].getCurrentPe();
      if (pe >= 0 && pe < (int)groupOfPe.size() && groupOfPe[pe] >= 0)
      {
        grpLoad[groupOfPe[pe]] += ogr->vertices[i].getCompLoad();
        grpOfVertex[i] = groupOfPe[pe];
      }
    }
    for (idx_t g = 0; g < nGroups; g++)
      for (int v : gv[g])
      {
        grpLoad[g] += ogr->vertices[v].getCompLoad();
        grpOfVertex[v] = (int)g;
      }
#if CMK_GPU
    std::vector<double> grpMem(nGroups, 0.0);
    if (memAware)
      for (idx_t g = 0; g < nGroups; g++)
      {
        grpMem[g] = fixedMem[g];
        for (int v : gv[g]) grpMem[g] += (double)memWeight(v);
      }
#endif
    auto at = [&](idx_t g, double l) {
      if (devBinds || grpSpeedOf[g] <= 0.0) return l;
      return grpBg[g] / (double)grpPes[g].size() + l / grpSpeedOf[g];
    };
    double target = 0.0;
    if (nearFirst)
    {
      double sumLoad = 0.0, sumBg = 0.0, sumSpeed = 0.0;
      int avail = 0;
      for (idx_t g = 0; g < nGroups; g++)
      {
        if (grpPes[g].empty()) continue;
        avail++;
        sumLoad += grpLoad[g];
        sumBg += grpBg[g] / (double)grpPes[g].size() * grpSpeedOf[g];
        sumSpeed += grpSpeedOf[g];
      }
      const double even = devBinds ? (avail > 0 ? sumLoad / avail : 0.0)
                                   : (sumSpeed > 0.0 ? (sumLoad + sumBg) / sumSpeed : 0.0);
      target = (1.0 + band) * even;
    }
    std::vector<std::pair<int, double>> cands;
    std::vector<idx_t> order;
    for (size_t iter = 0; iter < migVerts.size(); iter++)
    {
      idx_t hi = -1;
      order.clear();
      for (idx_t g = 0; g < nGroups; g++)
      {
        if (grpPes[g].empty()) continue;
        order.push_back(g);
        if (hi < 0 || at(g, grpLoad[g]) > at(hi, grpLoad[hi])) hi = g;
      }
      if (hi < 0) break;
      const double top = at(hi, grpLoad[hi]);
      if (top <= target) break;
      idx_t lo = -1;
      int best = -1;
      if (nearFirst)
      {
        const std::pair<int, int> p = nearMove(
            gv[hi], [&](int u) { return grpOfVertex[u]; }, (int)hi, top, target,
            [&](int k) { return at(hi, grpLoad[hi] - ogr->vertices[gv[hi][k]].getCompLoad()); },
            [&](int k, int g) -> double {
              const int v = gv[hi][k];
              const double w = ogr->vertices[v].getCompLoad();
              if (w <= 0.0 || grpPes[g].empty()) return -1.0;
#if CMK_GPU
              if (memAware && grpMem[g] + (double)memWeight(v) > memCap[g]) return -1.0;
#endif
              return at(g, grpLoad[g] + w);
            },
            crossTier);
        best = p.first;
        lo = p.second;
      }
      // Otherwise the receiving group is the least busy one that can take a
      // move from hi: one whose device memory has no room for any of hi's
      // candidates passes the turn to the next.
      if (best < 0)
        std::sort(order.begin(), order.end(), [&](idx_t a, idx_t b) {
          const double la = at(a, grpLoad[a]), lb = at(b, grpLoad[b]);
          return la != lb ? la < lb : a < b;
        });
      for (idx_t g : order)
      {
        if (best >= 0) break;
        if (g == hi) continue;
        if (at(g, grpLoad[g]) >= top * (1.0 - 1e-9)) break;
        cands.clear();
        for (size_t k = 0; k < gv[hi].size(); k++)
        {
          const int v = gv[hi][k];
          const double w = ogr->vertices[v].getCompLoad();
          const double hiAfter = at(hi, grpLoad[hi] - w), loAfter = at(g, grpLoad[g] + w);
          if (w <= 0.0 || std::max(hiAfter, loAfter) >= top * (1.0 - 1e-9)) continue;
#if CMK_GPU
          if (memAware && grpMem[g] + (double)memWeight(v) > memCap[g]) continue;
#endif
          cands.emplace_back((int)k, std::fabs(hiAfter - loAfter));
        }
        if (!cands.empty())
        {
          lo = g;
          best = pickMove(gv[hi], cands, [&](int u) { return grpOfVertex[u]; }, (int)hi,
                          (int)lo, top, crossTier);
        }
      }
      if (best < 0) break;
      const int v = gv[hi][best];
      const double w = ogr->vertices[v].getCompLoad();
      grpLoad[hi] -= w;
      grpLoad[lo] += w;
#if CMK_GPU
      if (memAware)
      {
        grpMem[hi] -= (double)memWeight(v);
        grpMem[lo] += (double)memWeight(v);
      }
#endif
      gv[hi].erase(gv[hi].begin() + best);
      gv[lo].push_back(v);
      grpOfVertex[v] = (int)lo;
      moved++;
    }
    return moved;
  };
  int refinedGroups = 0;
  if (nGroups > 1 && metisError == 0)
  {
    refinedGroups = refineGroups(grpVerts, -1.0);
    if (_lb_args.debug() > 0 && CkMyPe() == cur_ld_balancer && refinedGroups > 0)
      CkPrintf("[%d] MetisLB refinement: %d object(s) moved between groups\n", CkMyPe(),
               refinedGroups);
  }

  // A PE's index among its group's PEs.
  std::vector<int> peIdxInGroup(parr->procs.size(), -1);
  // +LBMetisHostByMsgs: the host weights for the groups gv gives the objects (below).
  auto tierHostWeights = [&](const std::vector<std::vector<int>>& gv) {
    if (!hostByMsgs) return;
    // Level one has fixed every object's group, so each of its edges now has a
    // tier: the same group (one process), another group on this node, or
    // another node. The host cost of a message differs by tier -- sph3d at 2
    // nodes, fit over 96 PEs with sends and receives merged: 3.3 us in-process,
    // 1.6 us same-node IPC, 5.5 us cross-node (a cross-node send alone ~8.8 us)
    // -- and the PE that sets the step is the one with the most cross-node
    // partners. Level two and the repair balance that cost, scaled to the
    // measured total so the tolerances stay in seconds.
    std::vector<int> grpOfVertex(numVertices, -1);
    for (int i = 0; i < numVertices; i++)
    {
      const int pe = ogr->vertices[i].getCurrentPe();
      if (pe >= 0 && pe < (int)groupOfPe.size()) grpOfVertex[i] = groupOfPe[pe];
    }
    for (idx_t g = 0; g < nGroups; g++)
      for (int v : gv[g]) grpOfVertex[v] = (int)g;
    std::vector<int> grpNode(nGroups, -1);
    for (idx_t g = 0; g < nGroups; g++)
      if (!grpPes[g].empty()) grpNode[g] = metisHostOf(grpPes[g][0]);
    const double usIntra = 3.3, usNode = 1.6, usXnode = 5.5;
    double sumOld = 0.0, sumNew = 0.0;
    std::vector<double> w(numVertices, 0.0);
    for (int i = 0; i < numVertices; i++)
    {
      const int gi = grpOfVertex[i];
      for (const auto& nb : adj[i])
      {
        const int gj = grpOfVertex[nb.first];
        const double us = (gi == gj) ? usIntra
                          : (gi >= 0 && gj >= 0 && grpNode[gi] == grpNode[gj]) ? usNode : usXnode;
        w[i] += us * 1e-6 * (double)nb.second.msgs;
      }
      sumOld += hostW[i];
      sumNew += w[i];
    }
    if (sumNew > 0.0)
    {
      const double scale = sumOld / sumNew;
      double mx = 0.0;
      for (int i = 0; i < numVertices; i++)
      {
        if (w[i] > 0.0) hostW[i] = w[i] * scale;
        mx = std::max(mx, hostW[i]);
      }
      const double ratio = mx > 0.0 ? 256.0 / mx : 0.0;
      for (int i = 0; i < numVertices; i++)
        vwgtIntra[i] = std::max((idx_t)1, (idx_t)ceil(hostW[i] * ratio));
      if (_lb_args.debug() > 0 && CkMyPe() == cur_ld_balancer)
        CkPrintf("[%d] MetisLB: level-two host weights by message tier (%.1f/%.1f/%.1f us "
                 "in-process/same-node/cross-node), scaled %.3f to the measured total\n",
                 CkMyPe(), usIntra, usNode, usXnode, scale);
    }
  };
  // Level two meets its balance only to within METIS's tolerance too, so each
  // group's PEs are refined the same way (pickMove): a PE's level is its
  // background as measured plus its objects' host time per unit of its speed,
  // as the test below counts it. Refines newPe, the PE of each object of gv[g],
  // within group g; returns the objects it moved. With band >= 0 it stops
  // once the busiest PE of the group is within that fraction of the level
  // every PE would have with the load spread evenly, and tries the PEs that
  // hold a neighbour of the moving object first (nearMove).
  auto refinePes = [&](const std::vector<std::vector<int>>& gv, std::vector<int>& newPe,
                       double band) -> int {
    const bool nearFirst = band >= 0.0;
    int refined = 0;
    std::vector<double> fixedHostOnPe(parr->procs.size(), 0.0);
    for (int i = 0; i < numVertices; i++)
    {
      if (ogr->vertices[i].isMigratable()) continue;
      const int pe = ogr->vertices[i].getCurrentPe();
      if (pe >= 0 && pe < (int)groupOfPe.size() && groupOfPe[pe] >= 0)
        fixedHostOnPe[pe] += hostW[i];
    }
    // The band is over the level of an even spread across every group's PEs,
    // the level the bound is judged against.
    double target = 0.0;
    if (nearFirst)
    {
      double sumLoad = 0.0, sumBg = 0.0, sumSpeed = 0.0;
      for (idx_t g = 0; g < nGroups; g++)
      {
        for (int pe : grpPes[g])
        {
          sumLoad += fixedHostOnPe[pe];
          sumBg += stats->procs[pe].bg_walltime * peSpeed[pe];
          sumSpeed += peSpeed[pe];
        }
        for (int v : gv[g]) sumLoad += hostW[v];
      }
      target = sumSpeed > 0.0 ? (1.0 + band) * (sumLoad + sumBg) / sumSpeed : 0.0;
    }
    std::vector<std::pair<int, double>> cands;
    for (idx_t g = 0; g < nGroups && metisError == 0; g++)
    {
      const std::vector<int>& pes = grpPes[g];
      if (pes.size() < 2 || gv[g].empty()) continue;
      for (size_t j = 0; j < pes.size(); j++) peIdxInGroup[pes[j]] = (int)j;
      std::vector<double> bg(pes.size()), load(pes.size());  // host seconds
      std::vector<std::vector<int>> on(pes.size());
      for (size_t j = 0; j < pes.size(); j++)
      {
        bg[j] = stats->procs[pes[j]].bg_walltime;
        load[j] = fixedHostOnPe[pes[j]];
      }
      for (int v : gv[g])
      {
        const int j = peIdxInGroup[newPe[v]];
        load[j] += hostW[v];
        on[j].push_back(v);
      }
      auto at = [&](size_t j, double l) { return bg[j] + l / peSpeed[pes[j]]; };
      auto sideOf = [&](int u) -> int {
        const int pe = ogr->vertices[u].isMigratable() ? newPe[u] : ogr->vertices[u].getCurrentPe();
        return (pe >= 0 && pe < (int)groupOfPe.size() && groupOfPe[pe] == (int)g)
                   ? peIdxInGroup[pe] : -1;
      };

      for (size_t iter = 0; iter < gv[g].size(); iter++)
      {
        size_t hi = 0, lo = 0;
        for (size_t j = 1; j < pes.size(); j++)
        {
          if (at(j, load[j]) > at(hi, load[hi])) hi = j;
          if (at(j, load[j]) < at(lo, load[lo])) lo = j;
        }
        const double top = at(hi, load[hi]);
        if (top <= target) break;
        int best = -1;
        if (nearFirst)
        {
          const std::pair<int, int> p = nearMove(
              on[hi], sideOf, (int)hi, top, target,
              [&](int k) { return at(hi, load[hi] - hostW[on[hi][k]]); },
              [&](int k, int j) -> double {
                const double w = hostW[on[hi][k]];
                return w > 0.0 ? at((size_t)j, load[j] + w) : -1.0;
              },
              DIFF_TIER_INTRA_PROCESS);
          if (p.first >= 0)
          {
            best = p.first;
            lo = (size_t)p.second;
          }
        }
        if (best < 0)
        {
          cands.clear();
          for (size_t k = 0; k < on[hi].size(); k++)
          {
            const double w = hostW[on[hi][k]];
            const double hiAfter = at(hi, load[hi] - w), loAfter = at(lo, load[lo] + w);
            if (w <= 0.0 || std::max(hiAfter, loAfter) >= top * (1.0 - 1e-9)) continue;
            cands.emplace_back((int)k, std::fabs(hiAfter - loAfter));
          }
          if (cands.empty()) break;
          best = pickMove(on[hi], cands, sideOf, (int)hi, (int)lo, top, DIFF_TIER_INTRA_PROCESS);
        }
        const int v = on[hi][best];
        load[hi] -= hostW[v];
        load[lo] += hostW[v];
        on[hi].erase(on[hi].begin() + best);
        on[lo].push_back(v);
        newPe[v] = pes[lo];
        refined++;
      }
    }
    return refined;
  };
  // Level two and its refinement place the objects of each group (gv[g]) on
  // that group's PEs: newPe[v] for each such v, -1 for every other vertex.
  // The refinement runs only with refine; returns the objects it moved.
  auto placeInGroups = [&](const std::vector<std::vector<int>>& gv, bool refine,
                           std::vector<int>& newPe) -> int {
    tierHostWeights(gv);

    // Level two: within a group, over the PEs sharing that GPU, on host load --
    // every PE here drives the same device, so device time cannot separate them.
    newPe.assign(numVertices, -1);
    for (idx_t g = 0; g < nGroups; g++)
    {
      const std::vector<int>& pes = grpPes[g];
      if (gv[g].empty()) continue;

      double movCpu = 0.0, fixSum = 0.0;
      for (int v : gv[g]) movCpu += (double)vwgtIntra[v];
      for (int pe : pes) fixSum += fixedCpu[pe];
      const double allCpu = movCpu + fixSum;

      double grpSpeed = 0.0;
      for (int pe : pes) grpSpeed += peSpeed[pe];

      std::vector<real_t> tpwgts2(pes.size());
      double sum2 = 0.0;
      for (size_t k = 0; k < pes.size(); k++)
      {
        const double share = (grpSpeed > 0.0) ? peSpeed[pes[k]] / grpSpeed
                                              : 1.0 / (double)pes.size();
        const double w = std::max(1e-6, allCpu * share - fixedCpu[pes[k]]);
        tpwgts2[k] = (real_t)w;
        sum2 += w;
      }
      for (auto& t : tpwgts2) t = (real_t)(t / sum2);

      // A fixed object's PE within this group, for the edges to it; one in
      // another group is not this level's to place around.
      for (size_t j = 0; j < pes.size(); j++) peIdxInGroup[pes[j]] = (int)j;
      auto idxInGroup = [&](int pe) {
        return (pe >= 0 && pe < (int)peIdxInGroup.size() && groupOfPe[pe] == (int)g)
                   ? peIdxInGroup[pe] : -1;
      };
      auto fixedPeIdxOf = [&](int v) -> int {
        if (ogr->vertices[v].isMigratable()) return -1;
        return idxInGroup(ogr->vertices[v].getCurrentPe());
      };
      LabelOverlap fixedOverlap2;
      bool anchorsPinned2 = false;
      const std::vector<idx_t> peOf = partitionSubset(
          gv[g], (idx_t)pes.size(), pes.size() > 1 ? &tpwgts2 : nullptr,
          vwgtIntra, 1, nullptr, DIFF_TIER_INTRA_PROCESS, fixedPeIdxOf,
          &fixedOverlap2, &anchorsPinned2);
      if (_lb_args.debug() > 1 && CkMyPe() == cur_ld_balancer && lastFixedEdges > 0)
        CkPrintf("[%d] MetisLB level two, group %d: %lld edge(s) to fixed objects, anchors %s\n",
                 CkMyPe(), (int)g, lastFixedEdges, anchorsPinned2 ? "pinned" : "NOT kept apart");

      // Level two's labels: to the PEs whose fixed objects the parts talk to
      // most when there are such edges, and, where scratch-remap is on, the
      // rest to the PE each part's objects mostly come from, where the shares
      // allow.
      std::vector<idx_t> peLabel = peOf;
      if (pes.size() > 1 && !anchorsPinned2 && (metisRemapOn() || !fixedOverlap2.empty()))
      {
        std::vector<int> cur(gv[g].size(), -1);
        for (size_t k = 0; k < gv[g].size(); k++)
          cur[k] = idxInGroup(ogr->vertices[gv[g][k]].getCurrentPe());
        std::vector<std::vector<double>> shares(pes.size());
        for (size_t j = 0; j < pes.size(); j++) shares[j].push_back(tpwgts2[j]);
        const LabelOverlap byPlace =
            metisRemapOn() ? overlapWithCurrent(peOf, (int)pes.size(), cur) : LabelOverlap();
        const std::vector<int> sigma =
            fixedOverlap2.empty()
                ? relabelByWeight(byPlace, (int)pes.size(), shares)
                : relabelByWeight(fixedOverlap2, (int)pes.size(), shares, &byPlace);
        for (size_t j = 0; j < pes.size(); j++)
          if (sigma[j] != (int)j) relabelledPes++;
        for (size_t k = 0; k < gv[g].size(); k++) peLabel[k] = sigma[peOf[k]];
      }
      for (size_t k = 0; k < gv[g].size(); k++)
        newPe[gv[g][k]] = pes[peLabel[k]];
    }
    return refine ? refinePes(gv, newPe, -1.0) : 0;
  };
  std::vector<int> newPe;
  const int refined = placeInGroups(grpVerts, true, newPe);
  if (_lb_args.debug() > 0 && CkMyPe() == cur_ld_balancer && refined > 0)
    CkPrintf("[%d] MetisLB refinement: %d object(s) moved between the PEs of a group\n",
             CkMyPe(), refined);
  // METIS's own answer, both levels unrefined, when there is a cost table to
  // price it with and the refinements changed anything.
  std::vector<int> newPeMetis;
  if (costCfg.calibrated && metisError == 0 && (refinedGroups > 0 || refined > 0))
  {
    const int relabelled = relabelledPes;
    placeInGroups(grpVertsMetis, false, newPeMetis);
    relabelledPes = relabelled;
    if (metisError != 0)
    {
      metisError = 0;
      newPeMetis.clear();
    }
  }
  if (metisError != 0)
  {
    if (CkMyPe() == cur_ld_balancer)
      CkPrintf("CharmLB> MetisLB: METIS returned %d; the current mapping is kept\n",
               metisError);
    ogr->convertDecisions(stats);
    delete parr;
    delete ogr;
    return;
  }

  // ---- the dimension that was not partitioned ----------------------------
  //
  // Level one balanced the binding dimension across groups and level two
  // spread host time within each group. Nothing above looked at the other
  // dimension. With the device binding, a group can leave here
  // device-balanced and still hold more host work than its PEs can finish in
  // the step; with the host binding, a group can be handed more device time
  // than its one GPU can run in it. Check every group against the step the
  // partition achieved in the binding dimension, and repair the groups the
  // slack dimension would hold open -- the verify-and-repair the memory
  // contract applies after the partition, in the other dimension.
  //
  // Repair is greedy and bounded: from the group whose slack term is highest
  // over the target, move the object carrying the most of that dimension to
  // the group that ends up lowest in it, provided the binding dimension there
  // stays under target; stop when no such move exists. Unexercised on a real
  // workload as of 12 Sep 2026: both measured applications sit at alpha ~ 0.2
  // on their slack dimension, where no group ever trips the check.
#if CMK_GPU
  auto repairSlack = [&](std::vector<int>& place, const char* which) {
    const bool devBinds = ogr->deviceDim;
    const int nPe = (int)parr->procs.size();
    auto hostOf = [&](int i) { return hostW[i]; };
    auto devOf = [&](int i) { return lbObjDeviceLoad(stats->objData[i]); };
    auto peOfObj = [&](int i) {
      return place[i] >= 0 ? place[i] : ogr->vertices[i].getCurrentPe();
    };

    std::vector<double> grpDev(nGroups, 0.0), peHost(nPe, 0.0);
    for (int pe = 0; pe < nPe; pe++)
      if (groupOfPe[pe] >= 0) peHost[pe] = stats->procs[pe].bg_walltime;
    for (int i = 0; i < numVertices; i++)
    {
      const int pe = peOfObj(i);
      if (pe < 0 || pe >= nPe || groupOfPe[pe] < 0) continue;
      grpDev[groupOfPe[pe]] += devOf(i);
      peHost[pe] += hostOf(i) / peSpeed[pe];
    }
    auto grpHostMax = [&](int g) {
      double m = 0.0;
      for (int pe : grpPes[g]) m = std::max(m, peHost[pe]);
      return m;
    };
    auto bindTerm = [&](int g) { return devBinds ? grpDev[g] : grpHostMax(g); };
    auto slackTerm = [&](int g) { return devBinds ? grpHostMax(g) : grpDev[g]; };

    double target = 0.0, slackBefore = 0.0;
    for (idx_t g = 0; g < nGroups; g++)
    {
      target = std::max(target, bindTerm((int)g));
      slackBefore = std::max(slackBefore, slackTerm((int)g));
    }
    // The slack dimension cannot be brought under what its granularity
    // allows, so the limit is the larger of that and the binding dimension's
    // achieved max -- otherwise, when a flag forces the partition onto the
    // dimension that does not bind, every group is over the limit and the
    // repair churns to no end. For host time the reachable per-PE maximum is
    // the list-scheduling bound, the even spread plus the largest object's
    // share of a PE's surplus, since objects are indivisible; for device time
    // it is the even spread or the largest object, whichever is more. METIS's
    // own tolerance (ubvec 1.1) applies to both.
    double slackEven = 0.0;
    if (devBinds)
    {
      int nAvail = 0, ppnMax = 1;
      double hMax = 0.0;
      for (int pe = 0; pe < nPe; pe++)
        if (groupOfPe[pe] >= 0) { slackEven += peHost[pe]; nAvail++; }
      slackEven = nAvail > 0 ? slackEven / nAvail : 0.0;
      for (idx_t g = 0; g < nGroups; g++) ppnMax = std::max(ppnMax, (int)grpPes[g].size());
      for (int i : migVerts)
      {
        const int pe = peOfObj(i);
        if (pe >= 0 && pe < nPe) hMax = std::max(hMax, hostOf(i) / peSpeed[pe]);
      }
      slackEven += hMax * (1.0 - 1.0 / ppnMax);
    }
    else
    {
      double gMax = 0.0;
      for (idx_t g = 0; g < nGroups; g++) slackEven += grpDev[g];
      slackEven /= (double)nGroups;
      for (int i : migVerts) gMax = std::max(gMax, devOf(i));
      slackEven = std::max(slackEven, gMax);
    }
    const double eps = 0.1;
    // The binding dimension may not rise past its achieved max; the slack
    // dimension, with +LBMetisHostTight, not past its own even spread --
    // otherwise (the default) the two share one limit and the slack one is
    // allowed up to the binding bound.
    const double limitBind = std::max(target, slackEven) * (1.0 + eps);
    const double limit = (metisHostTight() && devBinds) ? slackEven * (1.0 + eps) : limitBind;

    int repaired = 0;
    bool stuck = false;
    if (nGroups > 1 && target > 0.0)
    {
      for (size_t iter = 0; iter < migVerts.size(); iter++)
      {
        int worst = -1;
        double worstSlack = limit;
        for (idx_t g = 0; g < nGroups; g++)
          if (slackTerm((int)g) > worstSlack) { worstSlack = slackTerm((int)g); worst = (int)g; }
        if (worst < 0) break;

        // The object in `worst` carrying the most of the slack dimension. A
        // host slack term is the group's busiest PE, so only that PE's
        // objects can lower it.
        int busiestPe = -1;
        if (devBinds)
          for (int pe : grpPes[worst])
            if (busiestPe < 0 || peHost[pe] > peHost[busiestPe]) busiestPe = pe;
        int obj = -1;
        double objSlack = 0.0;
        for (int i : migVerts)
        {
          const int pe = peOfObj(i);
          if (pe < 0 || pe >= nPe || groupOfPe[pe] != worst) continue;
          if (devBinds && pe != busiestPe) continue;
          const double s = devBinds ? hostOf(i) / peSpeed[pe] : devOf(i);
          if (s > objSlack) { objSlack = s; obj = i; }
        }
        if (obj < 0) { stuck = true; break; }

        // Destination: the group, and its least-loaded PE, that ends lowest
        // in the slack dimension with the binding dimension still under the
        // limit -- and strictly better than where the object is now.
        int bestG = -1, bestPe = -1;
        double bestAfter = worstSlack;
        for (idx_t g = 0; g < nGroups; g++)
        {
          if ((int)g == worst) continue;
          int pe = -1;
          for (int p : grpPes[g])
            if (pe < 0 || peHost[p] < peHost[pe]) pe = p;
          if (pe < 0) continue;
          const double hostAfter =
              std::max(grpHostMax((int)g), peHost[pe] + hostOf(obj) / peSpeed[pe]);
          const double devAfter = grpDev[g] + devOf(obj);
          const double bindAfter = devBinds ? devAfter : hostAfter;
          const double slackAfter = devBinds ? hostAfter : devAfter;
          if (bindAfter > limitBind) continue;
          if (slackAfter < bestAfter) { bestAfter = slackAfter; bestG = (int)g; bestPe = pe; }
        }
        if (bestG < 0) { stuck = true; break; }

        const int from = peOfObj(obj);
        peHost[from] -= hostOf(obj) / peSpeed[from];
        grpDev[worst] -= devOf(obj);
        peHost[bestPe] += hostOf(obj) / peSpeed[bestPe];
        grpDev[bestG] += devOf(obj);
        place[obj] = bestPe;
        repaired++;
      }
    }
    double slackAfter = 0.0;
    for (idx_t g = 0; g < nGroups; g++) slackAfter = std::max(slackAfter, slackTerm((int)g));
    if (_lb_args.debug() > 0 && CkMyPe() == cur_ld_balancer)
      CkPrintf("[%d] MetisLB%s %s dimension partitioned to %.6f; %s dimension max %.6f -> %.6f "
               "against limit %.6f; %d repair move(s)%s\n",
               CkMyPe(), which, lbLoadDimName(devBinds), target, lbLoadDimName(!devBinds),
               slackBefore, slackAfter, limit, repaired,
               stuck ? " (stopped with a group still over the limit)" : "");
  };
  repairSlack(newPe, "");
  // METIS's own answer is priced against the refined mapping below, so it is
  // held to the same limits first.
  if (!newPeMetis.empty()) repairSlack(newPeMetis, ", METIS's own answer:");
#endif

  // METIS's partition was applied (for the remap report below).
  bool partitionApplied = false;
  // ---- is the new mapping worth what it costs? ----------------------------
  //
  // METIS returns the least cut it can find subject to balance, which is the
  // right mapping only when moving is free. With a cost table it is priced: a
  // mapping is applied when the step time it saves per interval exceeds what
  // it costs per interval -- the communication its cut adds over the current
  // mapping's, plus the migrations, amortised over the intervals the placement
  // is expected to last. The saving is the fall in the larger of the two
  // bounds, the busiest GPU's device time and the busiest PE's host time,
  // which is the most the step can shorten by; the loads say nothing about
  // the rest of it. Without a table nothing is priced, and a mapping that
  // raises the cross-group cut by more than metisMaxCutRise, if one is given,
  // is kept out. The
  // memory contract is no reason to skip this: the current mapping is where
  // the objects already reside, so keeping it cannot exceed a capacity they
  // already occupy.
  //
  // Before any of that, and with or without a table: the new mapping must
  // beat the current one refined (the refinements alone, from where the
  // objects are) by metisMinGain() of the current bound, or by
  // metisMinCutGain() in its cut; otherwise the refined mapping is applied if
  // it beats the current one by the floor, and else the current mapping is
  // kept. When objects have to leave PEs that are no longer available, the
  // reference is the mapping that makes only those moves, spread evenly over
  // the PEs of the groups the new mapping chose for them, and it is applied
  // instead of the current one.
  {
    const int nPe = (int)parr->procs.size();
    // Where object i is under mapping m (null: the current one).
    auto peUnder = [&](int i, const std::vector<int>* m) {
      const int cur = ogr->vertices[i].getCurrentPe();
      return (m && (*m)[i] >= 0) ? (*m)[i] : cur;
    };
    const DiffusionCostModel model(costCfg);
    // The step bound under a mapping: busiest GPU or busiest PE, host time
    // with the PE's background and its speed, as the levels above count them,
    // and the communication and migration the mapping puts on that same PE.
    //
    // The last part is the whole point. A bound is a MAXIMUM over PEs; a cut
    // is a SUM over the job. Priced against each other directly -- which is
    // what this did -- the cut arrives inflated by something close to the
    // number of PEs, and a partition that took the busiest PE down by a fifth
    // was refused for a communication cost that no single PE ever pays. On
    // sph2d with a load in motion that was every decision, twenty out of
    // twenty, each one leaving a measured 16-33% on the table. So the cut is
    // charged where it lands instead: a cut edge costs both of its endpoints,
    // each paying for its half of the exchange, and the comparison is then
    // one bound against another with nothing left outside it.
    auto bound = [&](const std::vector<int>* m) {
      std::vector<double> grpDev(nGroups, 0.0), peHost(nPe, 0.0);
      for (int pe = 0; pe < nPe; pe++)
        if (groupOfPe[pe] >= 0) peHost[pe] = stats->procs[pe].bg_walltime;
      // +LBMetisHostByMsgs: a PE's host time under a mapping is what its
      // objects' messages cost it at the tiers that mapping gives them (the
      // level-two model, scaled to the measured total), so the comparison of
      // old and new mapping is one model applied to both. Without the flag the
      // measured wallTime stands and every cut message is charged to both
      // endpoints at the calibrated alpha -- the ping-pong latency, 24 us,
      // where the host actually spends 2-9 us. That overcharge refused a
      // mapping that measured -36% (sph3d 98M, 256 patches, 2 nodes,
      // 2026-10-08: predicted 4.50 -> 4.46, 0.8%, floor 10%).
      const bool byMsgs = hostByMsgs;
      std::vector<double> hw;
      if (byMsgs)
      {
        hw.assign(numVertices, 0.0);
        double sumT = 0.0, sumW = 0.0;
        for (int i = 0; i < numVertices; i++)
        {
          const int p = peUnder(i, m);
          for (const auto& nb : adj[i])
          {
            const int q = peUnder(nb.first, m);
            const double us = (p < 0 || q < 0) ? 5.5
                              : (stats->procs[p].gpu_device_id == stats->procs[q].gpu_device_id) ? 3.3
                              : metisSameHost(p, q) ? 1.6 : 5.5;
            hw[i] += us * 1e-6 * (double)nb.second.msgs;
          }
          sumT += (double)stats->objData[i].wallTime;
          sumW += hw[i];
        }
        const double scale = sumW > 0.0 ? sumT / sumW : 1.0;
        for (int i = 0; i < numVertices; i++)
          hw[i] = hw[i] > 0.0 ? hw[i] * scale : (double)stats->objData[i].wallTime;
      }
      for (int i = 0; i < numVertices; i++)
      {
        const int pe = peUnder(i, m);
        if (pe < 0 || pe >= nPe || groupOfPe[pe] < 0) continue;
        grpDev[groupOfPe[pe]] += lbObjDeviceLoad(stats->objData[i]);
        peHost[pe] += (byMsgs ? hw[i] : hostW[i]) / peSpeed[pe];
      }
      if (costCfg.calibrated)
      {
        if (!byMsgs)
          for (int i = 0; i < numVertices; i++)
          {
            const int p = peUnder(i, m);
            if (p < 0 || p >= nPe || groupOfPe[p] < 0) continue;
            for (const auto& nb : adj[i])
            {
              if (nb.first <= i) continue;
              const int q = peUnder(nb.first, m);
              if (q < 0 || q >= nPe || groupOfPe[q] < 0 || p == q) continue;
              const double e = edgeCost(nb.second, DiffusionCostConfig::tierBetween(
                  p, q, stats->procs[p].gpu_device_id, stats->procs[q].gpu_device_id));
              peHost[p] += e / peSpeed[p];
              peHost[q] += e / peSpeed[q];
            }
          }
        // What the move itself costs the PE that packs it, spread over the
        // intervals the placement is expected to last. Only the new mapping
        // pays it: staying put moves nothing.
        if (m && costCfg.placementLifetimeIntervals > 0.0)
          for (int i = 0; i < numVertices; i++)
          {
            const int cur = ogr->vertices[i].getCurrentPe();
            if ((*m)[i] < 0 || (*m)[i] == cur) continue;
            if (cur < 0 || cur >= nPe || groupOfPe[cur] < 0) continue;
            peHost[cur] += model.migrateCost(stats->objData[i]) /
                           (costCfg.placementLifetimeIntervals * peSpeed[cur]);
          }
      }
      double b = 0.0;
      for (idx_t g = 0; g < nGroups; g++) b = std::max(b, grpDev[g]);
      for (int pe = 0; pe < nPe; pe++) b = std::max(b, peHost[pe]);
      return b;
    };
    // What a mapping's cut costs per interval: each cut edge at the tier its
    // endpoints' PEs make -- nothing on one PE, the in-process tier across
    // the PEs of one process, IPC or the network beyond.
    auto cutCost = [&](const std::vector<int>* m) {
      double c = 0.0;
      for (int i = 0; i < numVertices; i++)
      {
        const int p = peUnder(i, m);
        for (const auto& nb : adj[i])
        {
          if (nb.first <= i) continue;
          const int q = peUnder(nb.first, m);
          if (p < 0 || q < 0 || p == q) continue;
          c += edgeCost(nb.second, DiffusionCostConfig::tierBetween(
                   p, q, stats->procs[p].gpu_device_id, stats->procs[q].gpu_device_id));
        }
      }
      return c;
    };
    // The new partition to judge: METIS's answer after its refinements, or
    // with a cost table METIS's own answer, unrefined, when that prices
    // lower, since the refinements are not priced.
    const std::vector<int>* fresh = &newPe;
    double boundNew = bound(fresh);
    bool metisAnswer = false;
    if (!newPeMetis.empty())
    {
      const double b = bound(&newPeMetis);
      if (b < boundNew)
      {
        fresh = &newPeMetis;
        boundNew = b;
        metisAnswer = true;
      }
    }
    // An object on a PE that is no longer available has to move: the current
    // mapping is not one the step can keep, and its bound does not count the
    // load there. The reference is then the mapping that makes only those
    // moves, spread as evenly as they go: each object, the largest host time
    // first, to the least busy PE of the group the fresh mapping puts it in,
    // so that it lands on the device the fresh mapping chose. A PE counts as
    // the bound counts it, its background plus its objects' host time per
    // unit of its speed. The rest of the fresh mapping is applied only if it
    // beats that reference as it would beat the current mapping.
    std::vector<int> evacOnly;
    std::vector<int> evacuees;
    for (int i = 0; i < numVertices; i++)
    {
      const int cur = ogr->vertices[i].getCurrentPe();
      if ((*fresh)[i] >= 0 && (*fresh)[i] != cur &&
          (cur < 0 || cur >= nPe || groupOfPe[cur] < 0))
        evacuees.push_back(i);
    }
    const int evacuating = (int)evacuees.size();
    if (evacuating > 0)
    {
      evacOnly.assign(numVertices, -1);
      std::vector<double> level(nPe, 0.0);
      for (int pe = 0; pe < nPe; pe++)
        if (groupOfPe[pe] >= 0) level[pe] = stats->procs[pe].bg_walltime;
      for (int i = 0; i < numVertices; i++)
      {
        const int pe = ogr->vertices[i].getCurrentPe();
        if (pe >= 0 && pe < nPe && groupOfPe[pe] >= 0) level[pe] += hostW[i] / peSpeed[pe];
      }
      std::sort(evacuees.begin(), evacuees.end(), [&](int a, int b) {
        return hostW[a] != hostW[b] ? hostW[a] > hostW[b] : a < b;
      });
      for (int i : evacuees)
      {
        int to = (*fresh)[i];
        for (int pe : grpPes[groupOfPe[to]])
          if (level[pe] < level[to]) to = pe;
        evacOnly[i] = to;
        level[to] += hostW[i] / peSpeed[to];
      }
    }
    const std::vector<int>* ref = evacuating > 0 ? &evacOnly : nullptr;
    // The reference refined: the moves the two refinements make from the
    // reference mapping, with no repartition, until the busiest PE (group) is
    // within the floor of an even spread, each object to a PE that holds a
    // neighbour of it where one can take it. A new partition differs from the
    // current one in shape, not only in its part numbers, so even after the
    // relabel it moves about half the objects; against noisy loads that is a
    // repartition at every step. So the new partition must beat this mapping,
    // which balances by moving the few objects the busiest PEs can give up,
    // and not the unrefined reference. An object the group refinement moves
    // lands on the least busy PE of its new group, the largest host time first.
    std::vector<int> refined(numVertices, -1);
    int refinedMoves = 0;
    std::vector<double> hostWNew, hostWRefined;
    std::vector<idx_t> vwgtIntraNew;
    {
      std::vector<std::vector<int>> gv(nGroups);
      std::vector<int> grpBefore(numVertices, -1);
      for (int v : migVerts)
      {
        const int pe = peUnder(v, ref);
        if (pe < 0 || pe >= nPe || groupOfPe[pe] < 0) continue;
        refined[v] = pe;
        grpBefore[v] = groupOfPe[pe];
        gv[groupOfPe[pe]].push_back(v);
      }
      if (nGroups > 1) refineGroups(gv, metisMinGain());
      // +LBMetisHostByMsgs: host weights for these groups, for the placement
      // and refinement below; the new partition's are put back after.
      if (hostByMsgs)
      {
        hostWNew = hostW;
        vwgtIntraNew = vwgtIntra;
        tierHostWeights(gv);
      }
      std::vector<std::pair<int, int>> arrivals;  // (object, group)
      for (idx_t g = 0; g < nGroups; g++)
        for (int v : gv[g])
          if (grpBefore[v] != (int)g)
          {
            arrivals.emplace_back(v, (int)g);
            refined[v] = -1;
          }
      if (!arrivals.empty())
      {
        std::vector<double> level(nPe, 0.0);
        for (int pe = 0; pe < nPe; pe++)
          if (groupOfPe[pe] >= 0) level[pe] = stats->procs[pe].bg_walltime;
        for (int i = 0; i < numVertices; i++)
        {
          const int pe = ogr->vertices[i].isMigratable() ? refined[i]
                                                         : ogr->vertices[i].getCurrentPe();
          if (pe >= 0 && pe < nPe && groupOfPe[pe] >= 0) level[pe] += hostW[i] / peSpeed[pe];
        }
        std::sort(arrivals.begin(), arrivals.end(),
                  [&](const std::pair<int, int>& a, const std::pair<int, int>& b) {
                    return hostW[a.first] != hostW[b.first] ? hostW[a.first] > hostW[b.first]
                                                            : a.first < b.first;
                  });
        for (const auto& a : arrivals)
        {
          int to = grpPes[a.second].front();
          for (int pe : grpPes[a.second])
            if (level[pe] < level[to]) to = pe;
          refined[a.first] = to;
          level[to] += hostW[a.first] / peSpeed[to];
        }
      }
      refinePes(gv, refined, metisMinGain());
#if CMK_GPU
      repairSlack(refined, ", refined reference:");
#endif
      for (int v : migVerts)
        if (refined[v] >= 0 && refined[v] != peUnder(v, ref)) refinedMoves++;
      if (hostByMsgs)
      {
        hostWRefined.swap(hostW);
        hostW.swap(hostWNew);
        vwgtIntra.swap(vwgtIntraNew);
      }
    }
    int refinedMigrations = 0;
    for (int i = 0; i < numVertices; i++)
      if (refined[i] >= 0 && refined[i] != ogr->vertices[i].getCurrentPe()) refinedMigrations++;
    double migration = 0.0;  // one-off, seconds
    int moving = 0;
    // Reported: the share of the migratable load the new mapping leaves in place.
    double keptLoad = 0.0, migLoad = 0.0;
    for (int i = 0; i < numVertices; i++)
    {
      const int cur = ogr->vertices[i].getCurrentPe();
      if (ogr->vertices[i].isMigratable())
      {
        migLoad += ogr->vertices[i].getCompLoad();
        if ((*fresh)[i] < 0 || (*fresh)[i] == cur) keptLoad += ogr->vertices[i].getCompLoad();
      }
      if ((*fresh)[i] >= 0 && (*fresh)[i] != cur)
      {
        if (costCfg.calibrated) migration += model.migrateCost(stats->objData[i]);
        moving++;
      }
    }
    // Both bounds already carry the communication and the migration each PE
    // bears, so this is the whole trade: the busiest resource under the new
    // mapping against the busiest under the reference. What remains is the
    // floor, which keeps the reference when the difference is too small to be
    // worth disturbing.
    const double boundOld = bound(ref);
    const double boundRefined = refinedMoves > 0 ? bound(&refined) : boundOld;
    const double minGain = metisMinGain() * boundOld;
    // The other half of the verdict: what the mapping does to locality. The
    // cross-group cut -- every edge whose endpoints sit on different groups,
    // at the tier a group boundary costs -- under the reference and under
    // the new mapping. A sum, so it is never compared against the bound;
    // it is compared against itself, and a mapping that raises it beyond
    // metisMaxCutRise is refused whatever the bound says. See that option
    // for why the bound alone let through partitions that ran slower.
    auto crossCut = [&](const std::vector<int>* m) {
      double c = 0.0;
      for (int i = 0; i < numVertices; i++)
      {
        const int p = peUnder(i, m);
        const int gp = (p >= 0 && p < (int)groupOfPe.size()) ? groupOfPe[p] : -1;
        for (const auto& nb : adj[i])
        {
          if (nb.first <= i) continue;
          const int q = peUnder(nb.first, m);
          const int gq = (q >= 0 && q < (int)groupOfPe.size()) ? groupOfPe[q] : -1;
          if (gp == gq) continue;
          c += edgeCost(nb.second, crossTier);
        }
      }
      return c;
    };
    const double crossOld = crossCut(ref), crossNew = crossCut(fresh);
    const double crossRefined = refinedMoves > 0 ? crossCut(&refined) : crossOld;
    // Reported: how the cross-group traffic splits by HOST under each mapping, in messages per
    // interval -- the part of the cut that crosses the network against the part that stays on a
    // host. METIS is priced per edge, not per pair of parts, so this split is not steered; it is
    // what the partition and the relabel happened to produce.
    auto hostSplit = [&](const std::vector<int>* m, double& sameHost, double& otherHost) {
      sameHost = otherHost = 0.0;
      for (int i = 0; i < numVertices; i++)
      {
        const int p = peUnder(i, m);
        const int gp = (p >= 0 && p < (int)groupOfPe.size()) ? groupOfPe[p] : -1;
        for (const auto& nb : adj[i])
        {
          if (nb.first <= i) continue;
          const int q = peUnder(nb.first, m);
          const int gq = (q >= 0 && q < (int)groupOfPe.size()) ? groupOfPe[q] : -1;
          if (gp == gq || p < 0 || q < 0) continue;
          if (metisSameHost(p, q)) sameHost += (double)nb.second.msgs;
          else otherHost += (double)nb.second.msgs;
        }
      }
    };
    if (_lb_args.debug() > 0 && CkMyPe() == cur_ld_balancer)
    {
      double shOld, ohOld, shNew, ohNew;
      hostSplit(ref, shOld, ohOld);
      hostSplit(fresh, shNew, ohNew);
      CkPrintf("[%d] MetisLB cross-group messages by host: same-host %.0f -> %.0f, cross-host %.0f -> %.0f "
               "(cross-host share %.0f%% -> %.0f%%)\n", CkMyPe(), shOld, shNew, ohOld, ohNew,
               (shOld + ohOld) > 0 ? 100.0 * ohOld / (shOld + ohOld) : 0.0,
               (shNew + ohNew) > 0 ? 100.0 * ohNew / (shNew + ohNew) : 0.0);
    }
    const double maxRise = metisMaxCutRise();
    // Priced (+LBCostConfig): the bound already carries every edge's cost at
    // its tier and the migration amortised over the placement's lifetime, so a
    // mapping is applied when the priced bound falls by the floor, whatever the
    // raw cut does. The raw-cut ceiling, when one is given, only guards the
    // uncalibrated case, where bytes and seconds cannot be compared. A
    // reference with no cross-group cut has no rise to measure against: every
    // cut is an unbounded rise, so the ceiling does not apply.
    auto underCeiling = [&](double cross) {
      return costCfg.calibrated || maxRise < 0.0 || crossOld <= 0.0 ||
             cross <= crossOld * (1.0 + maxRise) * (1.0 + 1e-9);
    };
    const bool local = underCeiling(crossNew);
    // The new partition is judged against the refined reference, or against
    // the reference itself when the ceiling refuses the refined one.
    const bool refinedOk = refinedMoves > 0 && underCeiling(crossRefined);
    const std::vector<int>* base = refinedOk ? &refined : ref;
    const double boundBase = refinedOk ? boundRefined : boundOld;
    const int baseMigrations = refinedOk ? refinedMigrations : evacuating;
    const double gain = boundBase - boundNew;
    const bool saves = gain > 0.0 && gain >= minGain;
    // Without a table the cut is not in the bound, so the new partition is
    // also applied when it cuts less traffic, in bytes between PEs, than that
    // mapping, by metisMinCutGain() of its cut plus as much again for each
    // half of the migratable objects the partition moves beyond those it
    // moves, at a bound no more than the floor above it: what makes a block or
    // packed initial map local, and what restores locality once refinements
    // have scattered objects. The fixed part keeps out a partition that is
    // only a lower-cut answer of METIS on unchanged loads: its cut varies from
    // call to call. Strictly less: with no edges both cuts are zero.
    double cutBase = 0.0, cutFresh = 0.0, cutNeeded = 0.0;
    bool moreLocal = false;
    if (!costCfg.calibrated && moving > 0 && metisMinCutGain() >= 0.0)
    {
      cutBase = cutCost(base);
      cutFresh = cutCost(fresh);
      const double extra = std::max(0, moving - baseMigrations) /
                           (double)std::max<size_t>(1, migVerts.size());
      cutNeeded = metisMinCutGain() * (1.0 + 2.0 * extra);
      moreLocal = cutFresh < (1.0 - cutNeeded) * cutBase && boundNew < boundBase + minGain;
    }
    const bool applyFresh = moving > 0 && local && (saves || moreLocal);
    partitionApplied = applyFresh;
    // Otherwise the refined reference, when it saves the floor itself.
    const bool applyRefined = !applyFresh && refinedOk && boundOld - boundRefined > 0.0 &&
                              boundOld - boundRefined >= minGain;
    // A partition applied for its cut alone has no table, so never METIS's own answer.
    const char* verdict =
        applyFresh       ? (evacuating > 0
                                ? (!saves        ? "applied for its cut, past the moves off "
                                                   "unavailable PEs"
                                   : metisAnswer ? "METIS's own answer applied, past the moves "
                                                   "off unavailable PEs"
                                                 : "applied, past the moves off unavailable PEs")
                                : !saves ? "applied for its cut"
                                : (metisAnswer ? "METIS's own answer applied" : "applied"))
        : applyRefined   ? (evacuating > 0 ? "refinement applied, past the moves off "
                                             "unavailable PEs"
                                           : "refinement of the current mapping applied")
        : evacuating > 0 ? (!local ? "raises the cross-group cut, only the moves off "
                                     "unavailable PEs applied"
                                   : "below the floor, only the moves off unavailable PEs "
                                     "applied")
        : moving == 0 && refinedMoves == 0 ? "nothing moves"
        : !local         ? "raises the cross-group cut, current mapping kept"
                         : "below the floor, current mapping kept";
    const double risePct = crossOld > 0.0 ? 100.0 * (crossNew - crossOld) / crossOld
                           : crossNew > 0.0 ? 100.0 : 0.0;
    // Reported, not priced: the job-wide cut over every tier says how much
    // traffic the partition makes in all, which is worth seeing next to the
    // cross-group part the cut ceiling judges.
    double cutOld = 0.0, cutNew = 0.0;
    if (costCfg.calibrated)
    {
      cutOld = cutCost(ref);
      cutNew = cutCost(fresh);
    }
    if (_lb_args.debug() > 0 && CkMyPe() == cur_ld_balancer)
    {
      char ceiling[48];
      if (costCfg.calibrated || maxRise < 0.0)
        snprintf(ceiling, sizeof(ceiling), "no ceiling");
      else
        snprintf(ceiling, sizeof(ceiling), "a ceiling of %+.1f%%", 100.0 * maxRise);
      const double inPlace = migLoad > 0.0 ? 100.0 * keptLoad / migLoad : 100.0;
      // What the new partition is judged against.
      const char* against = refinedOk          ? "the refined"
                            : refinedMoves > 0 ? "the current, the ceiling refuses the refined"
                                               : "the current";
      if (costCfg.calibrated)
        CkPrintf("[%d] MetisLB priced: step bound %.6f, refined %.6f (%d move(s)), new partition "
                 "%.6f, comm and migration included (saves %.6f s/interval over %s, %.1f%% "
                 "against a floor of %.1f%%); cross-group cut %.6f, refined %.6f, new %.6f "
                 "(%+.1f%%, %s); job cut %.6f -> %.6f; %d migration(s) %.6f s, over %.0f "
                 "interval(s), %.1f%% of the migratable load in place; %s\n",
                 CkMyPe(), boundOld, boundRefined, refinedMoves, boundNew, gain, against,
                 boundOld > 0.0 ? 100.0 * gain / boundOld : 0.0, 100.0 * metisMinGain(),
                 crossOld, crossRefined, crossNew, risePct, ceiling, cutOld, cutNew, moving,
                 migration, costCfg.placementLifetimeIntervals, inPlace, verdict);
      else
        CkPrintf("[%d] MetisLB decision: step bound %.6f, refined %.6f (%d move(s)), new "
                 "partition %.6f (saves %.6f s/interval over %s, %.1f%% against a floor of "
                 "%.1f%%); cut between PEs %.6g bytes there, %.6g new (%+.1f%%, against -%.0f%%); "
                 "cross-group cut %.6g bytes, refined %.6g, new %.6g (%+.1f%%, %s); "
                 "%d migration(s), %.1f%% of the migratable load in place; %s\n",
                 CkMyPe(), boundOld, boundRefined, refinedMoves, boundNew, gain, against,
                 boundOld > 0.0 ? 100.0 * gain / boundOld : 0.0, 100.0 * metisMinGain(),
                 cutBase, cutFresh, cutBase > 0.0 ? 100.0 * (cutFresh - cutBase) / cutBase : 0.0,
                 100.0 * cutNeeded, crossOld, crossRefined, crossNew, risePct, ceiling, moving,
                 inPlace, verdict);
    }
    if (applyFresh)
    {
      if (fresh != &newPe) newPe = *fresh;
    }
    else if (applyRefined)
    {
      newPe = refined;
      if (hostByMsgs) hostW.swap(hostWRefined);
    }
    else if (evacuating > 0)
      newPe = evacOnly;
    else
      std::fill(newPe.begin(), newPe.end(), -1);
  }

  if (partitionApplied && metisRemapOn() && _lb_args.debug() > 0 &&
      CkMyPe() == cur_ld_balancer)
  {
    int moved = 0;
    for (int v : migVerts)
      if (newPe[v] >= 0 && newPe[v] != ogr->vertices[v].getCurrentPe()) moved++;
    CkPrintf("[%d] MetisLB remap: relabelled %d group(s) and %d PE part(s); %d of %d "
             "migratable objects move\n",
             CkMyPe(), relabelledGroups, relabelledPes, moved, (int)migVerts.size());
  }

  // +LBDebug 3: the strategy's inputs and its decision, one line per object, so two rounds can be
  // compared object by object. The loads are as the strategy saw them; the per-PE lines give the
  // interval they were measured over.
  if (_lb_args.debug() > 2 && CkMyPe() == cur_ld_balancer)
  {
    for (int i = 0; i < numVertices; i++)
    {
      const CkVertex& v = ogr->vertices[i];
      double msgs = 0.0, bytes = 0.0;
      for (const CkEdge& e : v.sendToList) { msgs += e.getNumMsgs(); bytes += e.getNumBytes(); }
      const LDObjData& od = stats->objData[i];
      CkPrintf("[MetisLB obj] v=%d id=%llx pe=%d to=%d host=%.6f gpu=%.6f comp=%.6f "
               "msgs=%.0f bytes=%.0f mig=%d\n",
               i, (unsigned long long)od.objID(), v.getCurrentPe(),
               newPe[i] >= 0 ? newPe[i] : v.getCurrentPe(), (double)od.wallTime,
               lbObjDeviceLoad(od),
               v.getCompLoad(), msgs, bytes, (int)od.migratable);
    }
    for (int pe = 0; pe < (int)parr->procs.size(); pe++)
      CkPrintf("[MetisLB pe] pe=%d interval=%.6f idle=%.6f bg=%.6f objs=%d\n", pe,
               stats->procs[pe].total_walltime, stats->procs[pe].idletime,
               stats->procs[pe].bg_walltime, stats->procs[pe].n_objs);
  }

  if (_lb_args.debug() > 1 && CkMyPe() == cur_ld_balancer)
  {
    // Does the partition actually keep talkers together? Compare the edge
    // weight that crosses a group boundary under the old placement with the
    // same under the new one. If the graph has no edges at all then METIS has
    // no locality information whatsoever and its partition is an arbitrary
    // permutation -- which on a cyclic initial map means throwing spatial
    // locality away rather than improving it.
    long long edges = 0;
    double wTotal = 0.0, cutOld = 0.0, cutNew = 0.0;
    std::vector<double> pairNew;
    for (int i = 0; i < numVertices; i++)
    {
      const int oldPeI = ogr->vertices[i].getCurrentPe();
      const int newPeI = (newPe[i] >= 0) ? newPe[i] : oldPeI;
      for (const auto& nb : adj[i])
      {
        const int j = nb.first;
        if (j <= i) continue;                       // count each edge once
        const int oldPeJ = ogr->vertices[j].getCurrentPe();
        const int newPeJ = (newPe[j] >= 0) ? newPe[j] : oldPeJ;
        edges++;
        const double w = edgeCost(nb.second, crossTier);
        wTotal += w;
        const int gOldI = (oldPeI >= 0 && oldPeI < (int)groupOfPe.size()) ? groupOfPe[oldPeI] : -1;
        const int gOldJ = (oldPeJ >= 0 && oldPeJ < (int)groupOfPe.size()) ? groupOfPe[oldPeJ] : -1;
        const int gNewI = (newPeI >= 0 && newPeI < (int)groupOfPe.size()) ? groupOfPe[newPeI] : -1;
        const int gNewJ = (newPeJ >= 0 && newPeJ < (int)groupOfPe.size()) ? groupOfPe[newPeJ] : -1;
        if (gOldI != gOldJ) cutOld += w;
        if (gNewI != gNewJ) cutNew += w;
        if (gNewI != gNewJ && gNewI >= 0 && gNewJ >= 0)
        {
          if (pairNew.empty()) pairNew.assign((size_t)nGroups * nGroups, 0.0);
          pairNew[(size_t)std::min(gNewI, gNewJ) * nGroups + std::max(gNewI, gNewJ)] += w;
        }
      }
    }
    // Which pairs of groups carry the cut under the new placement: a ring
    // balancer only ever loads adjacent pairs, a global one any pair.
    for (idx_t a = 0; a < nGroups && !pairNew.empty(); a++)
      for (idx_t b = a + 1; b < nGroups; b++)
        if (pairNew[(size_t)a * nGroups + b] > 0.0)
          CkPrintf("[%d] MetisLB locality: groups %d-%d carry %.4g bytes after\n", CkMyPe(),
                   (int)a, (int)b, pairNew[(size_t)a * nGroups + b]);
    int moved = 0;
    for (int i = 0; i < numVertices; i++)
      if (newPe[i] >= 0 && newPe[i] != ogr->vertices[i].getCurrentPe()) moved++;
    CkPrintf("[%d] MetisLB locality: %lld edge(s) over %d objects, total weight "
             "%.6g %s; cross-group weight before=%.6g after=%.6g; %d object(s) moved\n",
             CkMyPe(), edges, (int)numVertices, wTotal,
             costCfg.calibrated ? "s/interval at the cross-group tier" : "bytes", cutOld,
             cutNew, moved);
  }

  if ((_lb_args.debug() > 1) && (CkMyPe() == cur_ld_balancer))
  {
    // The quantities the two levels actually target, under the new assignment.
    // A step is not over until both resources are done with it, so a group's
    // step time is set by whichever is busier: its GPU, or its busiest PE.
    // Reporting only the device term hides every intra-group difference.
    std::vector<double> grpDev(nGroups, 0.0);
    std::vector<double> peHost(parr->procs.size(), 0.0);
    for (int pe = 0; pe < (int)parr->procs.size(); pe++)
      if (groupOfPe[pe] >= 0) peHost[pe] = stats->procs[pe].bg_walltime;
    for (int i = 0; i < numVertices; i++)
    {
      const int pe = (newPe[i] >= 0) ? newPe[i] : ogr->vertices[i].getCurrentPe();
      if (pe < 0 || pe >= (int)groupOfPe.size() || groupOfPe[pe] < 0) continue;
      grpDev[groupOfPe[pe]] += ogr->vertices[i].getCompLoad();
      peHost[pe] += hostW[i] / peSpeed[pe];
    }
    double devMax = 0.0, devSum = 0.0;
    for (idx_t g = 0; g < nGroups; g++)
    {
      devMax = std::max(devMax, grpDev[g]);
      devSum += grpDev[g];
      double grpHostMax = 0.0;
      for (int pe : grpPes[g]) grpHostMax = std::max(grpHostMax, peHost[pe]);
      CkPrintf("[%d]   group %d (%d PEs): deviceLoad=%.6f busiestPeHost=%.6f\n",
               CkMyPe(), (int)g, (int)grpPes[g].size(), grpDev[g], grpHostMax);
    }
    double hostMax = 0.0, hostSum = 0.0;
    int nAvail = 0;
    for (int pe = 0; pe < (int)parr->procs.size(); pe++)
      if (groupOfPe[pe] >= 0)
      { hostMax = std::max(hostMax, peHost[pe]); hostSum += peHost[pe]; nAvail++; }
    CkPrintf("[%d] MetisLB after LB: device max/avg=%.3f over %d group(s), "
             "host max/avg=%.3f over %d PEs\n", CkMyPe(),
             devSum > 0 ? devMax * nGroups / devSum : 1.0, (int)nGroups,
             hostSum > 0 ? hostMax * nAvail / hostSum : 1.0, nAvail);
  }

  // Objects that declared themselves non-migratable (setMigratable(false)) were
  // never in the partitioned set, so newPe stays -1 for them and they keep the
  // PE they are on -- their load was accounted there instead.
  for (int i = 0; i < numVertices; i++)
    if (newPe[i] >= 0 && newPe[i] != ogr->vertices[i].getCurrentPe())
      ogr->vertices[i].setNewPe(newPe[i]);

  if (_lb_args.debug() >= 1)
  {
    CkPrintf("[%d] MetisLB done! \n", CkMyPe());
  }

  /** ============================== CLEANUP ================================ */
  ogr->convertDecisions(stats);
  delete parr;
  delete ogr;
}

#include "MetisLB.def.h"

/*@}*/
