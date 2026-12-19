// lbsim_hybrid.C -- multi-pass diffusion (diffusion-mp) every step, plus
// METIS + relabel (scratch remap) at some steps.
//
// A re-partition step runs METIS + relabel and then the passes of multi-pass
// diffusion from the relabelled map; each object migrates once, from its node
// before the step to its node after the passes. Re-partition steps are chosen by
//   every=K: the steps divisible by K;
//   rule=cut: the cut-drift rule. At each step a node values the cut growth of
//     the period that just ran under the overlap model: with g the growth of
//     the total cut since the last re-partition, the period time
//     max_q T(c_q, m_q, k_q) minus max_q T(c_q, m_q / (1 + g), k_q), T the
//     overlap model (lbsimOverlapTime), c_q the node's measured compute, m_q
//     its cross-node bytes x the communication coefficient of the ratio, k_q
//     its objects. The values are summed since the last re-partition; when the
//     sum is positive and reaches the migration estimate, the step
//     re-partitions. The estimate is the most bytes one node sent plus
//     received at the last re-partition that moved objects, over the
//     bandwidth; before one, migPrior of every node's objects out and as many
//     in. (A re-partition on unchanged loads can reproduce the current map and
//     move nothing; that says nothing about the next one's cost.)
// Global operations of the rule: an allreduce of the cut and one of the two
// maxima per step; at a re-partition an allreduce of the migrated bytes and
// one of the new cut.
#include "lbsim_model.h"

#include <algorithm>
#include <cstdio>
#include <memory>
#include <string>

namespace {

class HybridStrategy : public SimStrategy
{
public:
  explicit HybridStrategy(const SimOptions& o) : opt(o)
  {
    SimOptions sub = o;
    sub.label.clear();
    mp = lbsimMakeMultipass(sub);
    remap = lbsimMakeRemap(sub);
    if (!o.label.empty()) label = o.label;
    else
    {
      char buf[64];
      if (o.hybRule) snprintf(buf, sizeof(buf), "hybrid-rule-r%g", o.hybRatio);
      else snprintf(buf, sizeof(buf), "hybrid-every%d", o.hybEvery);
      label = buf;
    }
    if (o.hybRule && (o.hybRatio <= 0 || o.commCoefRef <= 0))
    {
      fprintf(stderr, "lbsim: hybrid rule=cut needs ratio=R > 0 (and an object graph with communication)\n");
      exit(1);
    }
  }
  const char* name() const override { return label.c_str(); }
  void decide(const StepInput& in, const std::vector<int>& map, std::vector<int>& newMap,
              std::string& note) override;

private:
  SimOptions opt;
  std::string label;
  std::unique_ptr<SimStrategy> mp, remap;
  double acc = 0;       // valued cut growth since the last re-partition, seconds
  double cutRef = -1;   // total cut after the last re-partition (the start map counts as one)
  double migEst = -1;   // migration time of a re-partition, seconds
  int reparts = 0;
};

void addOps(GlobalOps& a, const GlobalOps& b)
{
  a.scans += b.scans;
  a.allreduces += b.allreduces;
  a.allgathers += b.allgathers;
  a.alltoalls += b.alltoalls;
  a.gathers += b.gathers;
  a.bcasts += b.bcasts;
  a.allgatherBytes += b.allgatherBytes;
  a.alltoallBytes += b.alltoallBytes;
  a.gatherBytes += b.gatherBytes;
  a.bcastBytes += b.bcastBytes;
  a.barriers += b.barriers;
  a.p2pMsgs += b.p2pMsgs;
  a.p2pBytes += b.p2pBytes;
  if (!b.what.empty()) a.what += (a.what.empty() ? "" : "; ") + b.what;
}

void nodeCuts(const SimModel& m, const std::vector<int>& map, int P, std::vector<double>& cut)
{
  cut.assign(P, 0.0);
  for (const SimComm& c : m.comm)
    if (map[c.s] != map[c.r]) cut[map[c.s]] += c.bytes;
}

void HybridStrategy::decide(const StepInput& in, const std::vector<int>& map, std::vector<int>& newMap,
                            std::string& note)
{
  const SimModel& m = in.model;
  const int P = in.nodes, N = m.n;
  GlobalOps g;
  const bool periodic = opt.hybEvery > 0 && in.step % opt.hybEvery == 0;
  bool ruleFire = false;
  double growth = 0, dT = 0;
  if (opt.hybRule)
  {
    const double coef = opt.commCoefRef / opt.hybRatio;
    std::vector<double> c(P, 0.0), k(P, 0.0), cut;
    for (int i = 0; i < N; i++)
    {
      c[map[i]] += in.load[i] * m.unit;
      k[map[i]] += 1.0;
    }
    nodeCuts(m, map, P, cut);
    double cutNow = 0.0;
    for (double x : cut) cutNow += x;
    if (cutRef < 0) cutRef = cutNow;
    growth = cutRef > 0 ? cutNow / cutRef - 1.0 : 0.0;
    if (growth > 0)
    {
      double tNow = 0.0, tRef = 0.0;
      for (int q = 0; q < P; q++)
      {
        tNow = std::max(tNow, lbsimOverlapTime(c[q], coef * cut[q], k[q], opt.overlapCap));
        tRef = std::max(tRef, lbsimOverlapTime(c[q], coef * cut[q] / (1.0 + growth), k[q], opt.overlapCap));
      }
      dT = tNow - tRef;
    }
    acc += dT;
    if (migEst < 0)
    {
      double bytes = 0.0;
      for (int i = 0; i < N; i++) bytes += m.size[i];
      migEst = 2.0 * opt.migPrior * bytes / P / opt.bw;
    }
    ruleFire = acc > 0 && acc >= migEst;
    g.allreduces += 2;
  }
  const bool repart = periodic || ruleFire;
  std::vector<int> base(map);
  std::string rnote, metisExtra;
  if (repart)
  {
    remap->info = StratInfo();
    remap->decide(in, map, base, rnote);
    addOps(g, remap->info.g);
    metisExtra = remap->info.extra;
  }
  mp->info = StratInfo();
  std::string pnote;
  mp->decide(in, base, newMap, pnote);
  addOps(g, mp->info.g);
  const double accBefore = acc, estBefore = migEst;
  if (repart)
  {
    std::vector<double> nb(P, 0.0), cut;
    for (int i = 0; i < N; i++)
      if (newMap[i] != map[i])
      {
        nb[map[i]] += m.size[i];
        nb[newMap[i]] += m.size[i];
      }
    const double mig = *std::max_element(nb.begin(), nb.end()) / opt.bw;
    if (mig > 0) migEst = mig;
    nodeCuts(m, newMap, P, cut);
    cutRef = 0.0;
    for (double x : cut) cutRef += x;
    acc = 0.0;
    reparts++;
    g.allreduces += 2;
  }
  info = mp->info;
  info.g = g;
  char eb[400];
  snprintf(eb, sizeof(eb), ";hyb_repart=%d;hyb_reason=%s;hyb_reparts=%d;hyb_growth=%.5f;hyb_dT=%.6g;hyb_acc=%.6g;"
           "hyb_mig_est=%.6g;%s",
           repart ? 1 : 0, !repart ? "-" : periodic ? "period" : "rule", reparts, growth, dT, accBefore, estBefore,
           metisExtra.empty() ? "metis_cached=0;metis_cpu=0" : metisExtra.c_str());
  info.extra += eb;
  char buf[256];
  if (opt.hybRule)
    snprintf(buf, sizeof(buf), "%s; cut growth %.4f, valued %.4g s this period, %.4g s since the last re-partition"
             " against a migration estimate of %.4g s; ", repart ? "RE-PARTITION (METIS + relabel, then diffusion-mp)"
             : "diffusion-mp", growth, dT, accBefore, estBefore);
  else
    snprintf(buf, sizeof(buf), "%s; ", repart ? "RE-PARTITION (METIS + relabel, then diffusion-mp)" : "diffusion-mp");
  note = buf + (repart ? rnote + "; " : std::string()) + pnote;
}

}  // namespace

std::unique_ptr<SimStrategy> lbsimMakeHybrid(const SimOptions& opt)
{
  return std::unique_ptr<SimStrategy>(new HybridStrategy(opt));
}
