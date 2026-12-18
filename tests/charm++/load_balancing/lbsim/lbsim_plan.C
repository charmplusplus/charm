// lbsim_plan.C -- multi-pass diffusion planner (Kale's design, 2026-12-17).
//
// One LB step plans in passes over a virtual assignment and migrates nothing
// until the plan is final; then each object moves once, from the node it was
// on at the start of the step to the node the last pass left it on. A pass:
//
//   1. Node graph: each non-empty node's k nearest nodes by the centroid of its
//      objects, symmetrised (an edge when either end lists the other). Rebuilt
//      every pass, since the centroids move with the objects.
//   2. Flows: the fixed point of first-order diffusion on that graph, which is
//      the minimum-norm flow that balances every node to the mean: solve
//      L x = load - mean with conjugate gradient (L the graph Laplacian, unit
//      edge weights) and send x_i - x_j from i to j where that is positive. A
//      node's outflow may exceed its own excess (it passes on what it receives
//      upstream), but one pass's outflow from a node is capped at capFrac of
//      its load: either the node's outgoing flows are scaled down together
//      (capUniform false), or every flow in the graph is scaled by the one
//      factor that keeps all nodes within the cap (capUniform true, which
//      keeps each node's net flow proportional to its excess).
//   3. Selection: for each edge i -> j, largest flow first, i's objects in
//      order of most comm bytes to objects already on j (or chosen for j in
//      this pass), then nearest to j's centroid, until the flow is met. An
//      object is taken while it brings the total closer to the edge's flow
//      plus what i's earlier edges left unmet (or minus what they overshot),
//      so the node sheds its whole outflow in objects even when each edge's
//      flow is smaller than one object. Only the objects i holds at the start
//      of the pass are candidates, so what i receives in this pass can leave
//      only in a later pass.
//   4. The chosen objects move in the virtual assignment and the node loads
//      are updated.
//
// Passes repeat until max/avg is at or below the target, a pass lowers the
// sum of squared node excess over the mean by less than the progress fraction
// (that pass is undone), or the pass limit is reached. A relay node can end a
// pass above its start load, since its inflow is not capped, so max/avg may
// rise for a pass and fall in the next; the step returns the pass with the
// lowest max/avg, the start counting as pass 0.
#include "lbsim_model.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <queue>
#include <tuple>
#include <vector>

namespace {

class PlanStrategy : public SimStrategy
{
public:
  explicit PlanStrategy(const SimOptions& o) : opt(o)
  {
    if (!opt.label.empty()) label = opt.label;
    else
    {
      char buf[64];
      snprintf(buf, sizeof(buf), "plan%s-p%d", opt.capUniform ? "-u" : "", opt.passes);
      label = buf;
    }
  }
  const char* name() const override { return label.c_str(); }
  void decide(const StepInput& in, const std::vector<int>& map, std::vector<int>& newMap,
              std::string& note) override;

private:
  SimOptions opt;
  std::string label;
  std::vector<double> lastCentroid;  // per node, kept for a node that holds no objects
  std::vector<char> hasCentroid;
};

// Conjugate gradient on L x = b for the unit-weight Laplacian of `nb`. The
// caller makes b sum to zero on every connected component.
int cgLaplacian(const std::vector<std::vector<int>>& nb, const std::vector<double>& b, std::vector<double>& x,
                double tol, int maxIt)
{
  const int n = (int)nb.size();
  x.assign(n, 0.0);
  std::vector<double> r(b), p(b), Ap(n);
  double rs = 0.0, bnorm = 0.0;
  for (int i = 0; i < n; i++) rs += r[i] * r[i];
  bnorm = std::sqrt(rs);
  if (bnorm == 0.0) return 0;
  int it = 0;
  for (; it < maxIt; it++)
  {
    double pAp = 0.0;
    for (int i = 0; i < n; i++)
    {
      double s = nb[i].size() * p[i];
      for (int j : nb[i]) s -= p[j];
      Ap[i] = s;
      pAp += p[i] * s;
    }
    if (pAp <= 0.0) break;
    const double alpha = rs / pAp;
    double rsNew = 0.0;
    for (int i = 0; i < n; i++)
    {
      x[i] += alpha * p[i];
      r[i] -= alpha * Ap[i];
      rsNew += r[i] * r[i];
    }
    if (std::sqrt(rsNew) <= tol * bnorm) { it++; break; }
    const double beta = rsNew / rs;
    for (int i = 0; i < n; i++) p[i] = r[i] + beta * p[i];
    rs = rsNew;
  }
  return it;
}

void PlanStrategy::decide(const StepInput& in, const std::vector<int>& map, std::vector<int>& newMap,
                          std::string& note)
{
  const SimModel& m = in.model;
  const int P = in.nodes, N = m.n, d = m.posDim;
  if (d <= 0)
  {
    fprintf(stderr, "lbsim: the plan strategy needs object positions\n");
    exit(1);
  }
  if ((int)lastCentroid.size() != P * d)
  {
    lastCentroid.assign((size_t)P * d, 0.0);
    hasCentroid.assign(P, 0);
  }
  std::vector<int> vmap(map), hops(N, 0), dest(N, -1), stamp(N, -1);
  std::vector<double> nodeLoad(P, 0.0), cen((size_t)P * d), score(N, 0.0);
  std::vector<int> cnt(P);
  double total = 0.0;
  for (int i = 0; i < N; i++) total += in.load[i];
  const double avg = total / P;
  auto maxAvgOf = [&](const std::vector<double>& nl) {
    double mx = 0.0;
    for (double x : nl) mx = std::max(mx, x);
    return avg > 0 ? mx / avg : 0.0;
  };
  auto sqExcess = [&](const std::vector<double>& nl) {
    double s = 0.0;
    for (double x : nl) s += (x - avg) * (x - avg);
    return s;
  };
  for (int i = 0; i < N; i++) nodeLoad[vmap[i]] += in.load[i];
  double cur = maxAvgOf(nodeLoad), curSq = sqExcess(nodeLoad);
  // Global operations on distributed memory: the total load, then the max and
  // squared excess of the node loads, by allreduce.
  GlobalOps g;
  g.allreduces += 2;
  const double startMaxAvg = cur;
  std::vector<int> bestMap(vmap), bestHops(hops);
  double bestMaxAvg = cur;
  int bestPass = 0;

  int pass = 0, graphs = 0, edgeId = 0, cgItMax = 0, componentsMax = 0;
  double granAbs = 0.0, edgeAbs = 0.0, flowSum = 0.0, degSum = 0.0, alphaMin = 1.0;
  std::string stop = "pass limit";
  std::vector<std::vector<int>> objsOf(P);
  std::vector<std::vector<int>> nb(P);
  std::vector<double> x, b(P);
  std::vector<int> comp(P);
  while (pass < opt.passes)
  {
    if (cur <= opt.target)
    {
      stop = "target reached";
      break;
    }
    // Objects and centroids of the virtual assignment.
    for (auto& v : objsOf) v.clear();
    std::fill(cen.begin(), cen.end(), 0.0);
    std::fill(cnt.begin(), cnt.end(), 0);
    for (int i = 0; i < N; i++)
    {
      const int q = vmap[i];
      objsOf[q].push_back(i);
      cnt[q]++;
      for (int a = 0; a < d; a++) cen[(size_t)q * d + a] += m.pos[(size_t)i * d + a];
    }
    std::vector<int> live;  // nodes with a centroid
    for (int q = 0; q < P; q++)
    {
      if (cnt[q] > 0)
      {
        for (int a = 0; a < d; a++)
        {
          cen[(size_t)q * d + a] /= cnt[q];
          lastCentroid[(size_t)q * d + a] = cen[(size_t)q * d + a];
        }
        hasCentroid[q] = 1;
      }
      else if (hasCentroid[q])
        for (int a = 0; a < d; a++) cen[(size_t)q * d + a] = lastCentroid[(size_t)q * d + a];
      if (cnt[q] > 0 || hasCentroid[q]) live.push_back(q);
    }

    // 1. Node graph: k nearest by centroid among the live nodes, symmetrised.
    for (auto& v : nb) v.clear();
    {
      std::vector<double> pts((size_t)live.size() * d);
      for (size_t t = 0; t < live.size(); t++)
        for (int a = 0; a < d; a++) pts[t * d + a] = cen[(size_t)live[t] * d + a];
      const auto edges = lbsimKnnEdges(pts, (int)live.size(), d, opt.k);
      for (const auto& e : edges)
      {
        nb[live[e.first]].push_back(live[e.second]);
        nb[live[e.second]].push_back(live[e.first]);
      }
      degSum += live.empty() ? 0.0 : 2.0 * edges.size() / live.size();
      graphs++;
    }

    // 2. Flows. Balance each connected component to its own mean.
    std::fill(comp.begin(), comp.end(), -1);
    int ncomp = 0;
    for (int s : live)
    {
      if (comp[s] >= 0) continue;
      std::vector<int> members{s};
      comp[s] = ncomp;
      double sum = 0.0;
      for (size_t h = 0; h < members.size(); h++)
      {
        const int u = members[h];
        sum += nodeLoad[u];
        for (int v : nb[u])
          if (comp[v] < 0) { comp[v] = ncomp; members.push_back(v); }
      }
      const double mean = sum / members.size();
      for (int u : members) b[u] = nodeLoad[u] - mean;
      ncomp++;
    }
    for (int q = 0; q < P; q++)
      if (comp[q] < 0) b[q] = 0.0;
    componentsMax = std::max(componentsMax, ncomp);
    const int cgIt = cgLaplacian(nb, b, x, 1e-10, 10 * P + 100);
    // This pass: an all-gather of the node centroids (and loads) for the
    // k-nearest graph; the component means by one allreduce (the labelling is
    // a search over the node graph, done here centrally); CG's initial norm
    // and two dot products per iteration; the uniform scale factor (a min);
    // the new max and squared excess.
    g.allgathers++;
    g.allgatherBytes += live.size() * (8.0 * d + 8.0);
    g.allreduces += 1 + 1 + 2 * cgIt + (opt.capUniform ? 1 : 0) + 1;
    cgItMax = std::max(cgItMax, cgIt);
    // Outgoing flows per node, capped at capFrac of the node's load: each
    // node's flows scaled together (node), or every flow by the one factor
    // that keeps all nodes within the cap (uniform).
    std::vector<std::vector<std::pair<double, int>>> out(P);
    std::vector<double> outSum(P, 0.0);
    double alpha = 1.0;
    for (int i : live)
    {
      for (int j : nb[i])
      {
        const double f = x[i] - x[j];
        if (f > 0) { out[i].push_back({f, j}); outSum[i] += f; }
      }
      const double cap = opt.capFrac * nodeLoad[i];
      if (outSum[i] > cap && outSum[i] > 0) alpha = std::min(alpha, cap / outSum[i]);
    }
    alphaMin = std::min(alphaMin, alpha);
    for (int i : live)
    {
      const double cap = opt.capFrac * nodeLoad[i];
      const double scale = opt.capUniform ? alpha : (outSum[i] > cap && outSum[i] > 0 ? cap / outSum[i] : 1.0);
      for (auto& fj : out[i]) fj.first *= scale;
      std::sort(out[i].begin(), out[i].end(), [](const std::pair<double, int>& a, const std::pair<double, int>& c) {
        return a.first != c.first ? a.first > c.first : a.second < c.second;
      });
    }

    // 3. Selection.
    std::fill(dest.begin(), dest.end(), -1);
    double passGranAbs = 0.0, passEdgeAbs = 0.0, passFlow = 0.0;
    typedef std::tuple<double, double, int> Cand;  // (bytes toward j, -distance to j, -object)
    for (int i : live)
    {
      double carry = 0.0, nodeFlow = 0.0, nodeSel = 0.0;
      for (const auto& fj : out[i])
      {
        const double F = fj.first + carry;
        const int j = fj.second;
        nodeFlow += fj.first;
        if (F <= 1e-12 * avg)
        {
          carry = F;
          passEdgeAbs += fj.first;
          continue;
        }
        edgeId++;
        std::priority_queue<Cand> pq;
        auto distTo = [&](int o) {
          double s = 0.0;
          for (int a = 0; a < d; a++)
          {
            const double q = m.pos[(size_t)o * d + a] - cen[(size_t)j * d + a];
            s += q * q;
          }
          return std::sqrt(s);
        };
        for (int o : objsOf[i])
        {
          if (dest[o] >= 0 || !m.migratable[o]) continue;
          double bytes = 0.0;
          if (!m.xadj.empty())
            for (int e = m.xadj[o]; e < m.xadj[o + 1]; e++)
            {
              const int q = m.adj[e];
              if (vmap[q] == j || (vmap[q] == i && dest[q] == j)) bytes += m.adjw[e];
            }
          score[o] = bytes;
          stamp[o] = edgeId;
          pq.push(Cand(bytes, -distTo(o), -o));
        }
        double sel = 0.0;
        while (!pq.empty())
        {
          const Cand c = pq.top();
          pq.pop();
          const int o = -std::get<2>(c);
          if (dest[o] >= 0 || std::get<0>(c) != score[o]) continue;  // taken, or a stale entry
          const double l = in.load[o];
          if (sel + l > F && (sel + l - F) > (F - sel)) break;
          dest[o] = j;
          sel += l;
          if (!m.xadj.empty())
            for (int e = m.xadj[o]; e < m.xadj[o + 1]; e++)
            {
              const int q = m.adj[e];
              if (vmap[q] == i && dest[q] < 0 && stamp[q] == edgeId)
              {
                score[q] += m.adjw[e];
                pq.push(Cand(score[q], -distTo(q), -q));
              }
            }
          if (sel >= F) break;
        }
        carry = F - sel;
        nodeSel += sel;
        passEdgeAbs += std::fabs(fj.first - sel);
      }
      passGranAbs += std::fabs(nodeFlow - nodeSel);
      passFlow += nodeFlow;
    }

    // 4. Apply in the virtual assignment.
    std::vector<double> nl(nodeLoad);
    int movedThisPass = 0;
    for (int o = 0; o < N; o++)
      if (dest[o] >= 0)
      {
        nl[vmap[o]] -= in.load[o];
        nl[dest[o]] += in.load[o];
        movedThisPass++;
      }
    const double next = maxAvgOf(nl), nextSq = sqExcess(nl);
    if (movedThisPass == 0)
    {
      stop = "no object fits the flows";
      break;
    }
    if (curSq - nextSq < opt.progress * curSq)
    {
      stop = "no progress (pass undone)";
      break;
    }
    pass++;
    for (int o = 0; o < N; o++)
      if (dest[o] >= 0)
      {
        vmap[o] = dest[o];
        hops[o]++;
      }
    nodeLoad.swap(nl);
    granAbs += passGranAbs;
    edgeAbs += passEdgeAbs;
    flowSum += passFlow;
    cur = next;
    curSq = nextSq;
    if (cur < bestMaxAvg)
    {
      bestMaxAvg = cur;
      bestMap = vmap;
      bestHops = hops;
      bestPass = pass;
    }
  }
  if (pass >= opt.passes && cur > opt.target) stop = "pass limit";
  if (cur <= opt.target) stop = "target reached";

  newMap.swap(bestMap);
  hops.swap(bestHops);
  long hopSum = 0;
  int moved = 0, hopMax = 0, returned = 0;
  for (int o = 0; o < N; o++)
  {
    if (newMap[o] != map[o])
    {
      moved++;
      hopSum += hops[o];
      hopMax = std::max(hopMax, hops[o]);
    }
    else if (hops[o] > 0)
      returned++;
  }
  info = StratInfo();
  g.what = "allreduce: loads, max, squared excess, CG dot products, scale; all-gather: node centroids (O(nodes))"
           " every pass; neighbour exchanges: CG, objects of the virtual moves";
  info.g = g;
  info.passes = pass;
  info.planHopsMean = moved ? (double)hopSum / moved : 0.0;
  info.planHopsMax = hopMax;
  info.granErr = flowSum > 0 ? granAbs / flowSum : 0.0;
  char buf[448];
  snprintf(buf, sizeof(buf),
           "%d pass(es), stop: %s; using pass %d: max/avg %.3f -> %.3f (last pass %.3f); node graph %.1f"
           " neighbours per node, %d component(s), CG <= %d iterations; plan hops mean %.2f max %d; %d objects"
           " moved and came back; granularity error %.3f of the flow per node, %.3f per edge; smallest flow"
           " scale %.3f",
           pass, stop.c_str(), bestPass, startMaxAvg, bestMaxAvg, cur, degSum / std::max(1, graphs),
           componentsMax, cgItMax, info.planHopsMean, hopMax, returned, info.granErr,
           flowSum > 0 ? edgeAbs / flowSum : 0.0, alphaMin);
  note = buf;
}

}  // namespace

std::unique_ptr<SimStrategy> lbsimMakePlan(const SimOptions& opt)
{
  return std::unique_ptr<SimStrategy>(new PlanStrategy(opt));
}
