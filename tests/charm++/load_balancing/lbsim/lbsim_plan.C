// lbsim_plan.C -- multi-pass diffusion planner (Kale's design, 2026-12-17).
//
// One LB step plans in passes over a virtual assignment and migrates nothing
// until the plan is final; then each object moves once, from the node it was
// on at the start of the step to the node the last pass left it on. A pass:
//
//   1. Node graph, rebuilt every pass since objects move between nodes:
//      graph=knn, each non-empty node's k nearest nodes by the centroid of its
//      objects, symmetrised (an edge when either end lists the other), from an
//      all-gather of the centroids; graph=hash, spatial hashing (lbsim_nbr.C),
//      from scratch in the step's first pass and by changes after that;
//      graph=true, the nodes joined by an edge of the object graph, computed
//      centrally (a reference, not a distributed strategy).
//   2. Flows: the fixed point of first-order diffusion on that graph, which is
//      the minimum-norm flow that balances every node to the mean: solve
//      L x = load - mean (L the graph Laplacian, unit edge weights) with
//      conjugate gradient to a relative residual, or with a fixed number of
//      damped Jacobi iterations x += omega D^-1 (b - L x), which is
//      first-order diffusion of the excess with neighbour exchanges only, and
//      send x_i - x_j from i to j where that is positive. A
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
#include "lbsim_nbr.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <queue>
#include <time.h>
#include <tuple>
#include <vector>

namespace {

double cpuSec()
{
  struct timespec ts;
  clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
  return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

double wallSec()
{
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

// Bytes in the message model of the planner's own exchanges.
const double kCentroid = 32;   // centroid and load, to each neighbour every pass (hash, true)
const double kSolveVal = 8;    // one value per neighbour per solver iteration
const double kObjRec = 64;     // a virtually moved object: id, load, position, its 6 partners' nodes
const double kPartnerNote = 12;  // object id and its new node, to a node holding a face partner

class PlanStrategy : public SimStrategy
{
public:
  explicit PlanStrategy(const SimOptions& o) : opt(o)
  {
    if (!opt.label.empty()) label = opt.label;
    else
    {
      char buf[64];
      snprintf(buf, sizeof(buf), "plan%s-p%d%s%s%s", opt.capUniform ? "-u" : "", opt.passes,
               opt.graph == "knn" ? "" : ("-" + opt.graph).c_str(), opt.solve == "cg" ? "" : "-jacobi",
               opt.lapWeights ? "-w" : "");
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
  std::unique_ptr<HashGraph> hash;
};

// The nodes joined by an edge of the object graph under vmap; w (optional):
// the number of such edges per neighbour.
void trueNodeGraph(const SimModel& m, const std::vector<int>& vmap, const std::vector<std::vector<int>>& objsOf,
                   int P, std::vector<std::vector<int>>& nb, std::vector<std::vector<double>>* w)
{
  nb.assign(P, std::vector<int>());
  if (w) w->assign(P, std::vector<double>());
  std::vector<int> stamp(P, -1), slot(P, 0);
  for (int i = 0; i < P; i++)
    for (int o : objsOf[i])
      for (int e = m.xadj.empty() ? 0 : m.xadj[o]; !m.xadj.empty() && e < m.xadj[o + 1]; e++)
      {
        const int q = vmap[m.adj[e]];
        if (q == i) continue;
        if (stamp[q] != i)
        {
          stamp[q] = i;
          slot[q] = (int)nb[i].size();
          nb[i].push_back(q);
          if (w) (*w)[i].push_back(0.0);
        }
        if (w) (*w)[i][slot[q]] += 1.0;
      }
}

typedef std::vector<std::vector<double>> EdgeW;  // per node, parallel to its neighbour list

inline double ew(const EdgeW* w, int i, size_t k) { return w ? (*w)[i][k] : 1.0; }

// (L x)_i for the Laplacian of nb with edge weights w (unit when null).
inline double lapRow(const std::vector<std::vector<int>>& nb, const EdgeW* w, const std::vector<double>& x, int i)
{
  if (!w)
  {
    double s = nb[i].size() * x[i];
    for (int j : nb[i]) s -= x[j];
    return s;
  }
  double s = 0.0;
  for (size_t k = 0; k < nb[i].size(); k++) s += (*w)[i][k] * (x[i] - x[nb[i][k]]);
  return s;
}

// Damped Jacobi on L x = b, from x = 0: iters iterations of
// x += omega D^-1 (b - L x), D the weighted degrees.
int jacobiLaplacian(const std::vector<std::vector<int>>& nb, const std::vector<double>& b, std::vector<double>& x,
                    int iters, double omega, const EdgeW* w)
{
  const int n = (int)nb.size();
  x.assign(n, 0.0);
  std::vector<double> xn(n);
  for (int t = 0; t < iters; t++)
  {
    for (int i = 0; i < n; i++)
    {
      double deg = 0.0;
      for (size_t k = 0; k < nb[i].size(); k++) deg += ew(w, i, k);
      if (deg == 0) { xn[i] = x[i]; continue; }
      xn[i] = x[i] + omega * (b[i] - lapRow(nb, w, x, i)) / deg;
    }
    x.swap(xn);
  }
  return iters;
}

// Conjugate gradient on L x = b for the Laplacian of `nb` with edge weights w
// (unit when null). The caller makes b sum to zero on every connected component.
int cgLaplacian(const std::vector<std::vector<int>>& nb, const std::vector<double>& b, std::vector<double>& x,
                double tol, int maxIt, const EdgeW* w)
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
      const double s = lapRow(nb, w, p, i);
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
  const bool graphKnn = opt.graph == "knn", graphTrue = opt.graph == "true", graphHash = opt.graph == "hash";
  const bool jacobi = opt.solve == "jacobi";
  if (!graphKnn && !graphTrue && !graphHash)
  {
    fprintf(stderr, "lbsim: plan graph must be knn, hash or true (got %s)\n", opt.graph.c_str());
    exit(1);
  }
  if (graphHash && !hash) hash.reset(new HashGraph(m, P, opt.hash));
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

  int pass = 0, graphs = 0, edgeId = 0, cgItMax = 0, componentsMax = 0, attempt = 0;
  long solveItSum = 0;
  // Point-to-point messages of the planner itself, and of hash discovery
  // (first pass, later passes; modes A and B).
  Traffic cenT, solveT, moveT;
  HashTraffic full, delta, pt;
  full.reset(P);
  delta.reset(P);
  double discCpu = 0.0, diagCpu = 0.0, diagWall = 0.0;
  int hashBarriers = 0;
  // Graph against true adjacency: first pass, and summed over passes.
  double prec1 = -1, rec1 = -1, cov1 = -1, trueDeg1 = -1, precSum = 0, recSum = 0, covSum = 0;
  int diagPasses = 0;
  std::vector<std::vector<int>> tnb;
  std::vector<std::vector<double>> tw;
  std::vector<int> mark(P, -1);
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

    // 1. Node graph.
    for (auto& v : nb) v.clear();
    if (graphKnn)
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
    }
    else if (graphTrue)
      trueNodeGraph(m, vmap, objsOf, P, nb, nullptr);
    else
    {
      const double t0 = cpuSec();
      pt.reset(P);
      GlobalOps hg;
      hash->update(vmap, attempt == 0, nb, hg, pt);
      g.allreduces += hg.allreduces;
      g.scans += hg.scans;
      g.barriers += hg.barriers;
      hashBarriers += hg.barriers;
      HashTraffic& acc = attempt == 0 ? full : delta;
      acc.a.add(pt.a.msgs, pt.a.bytes);
      acc.b.add(pt.b.msgs, pt.b.bytes);
      acc.lookups += pt.lookups;
      for (int q = 0; q < P; q++)
      {
        acc.homeMsgsA[q] += pt.homeMsgsA[q];
        acc.homeMsgsB[q] += pt.homeMsgsB[q];
        acc.homeBytesA[q] += pt.homeBytesA[q];
        acc.homeBytesB[q] += pt.homeBytesB[q];
      }
      discCpu += cpuSec() - t0;
    }
    double sumDeg = 0.0;
    for (int q = 0; q < P; q++) sumDeg += nb[q].size();
    degSum += live.empty() ? 0.0 : sumDeg / live.size();
    graphs++;
    if (!graphKnn) cenT.add(sumDeg, kCentroid * sumDeg);
    // Diagnostic (central, not part of the strategy): the graph against true adjacency.
    if (opt.diag && !graphTrue && !m.xadj.empty())
    {
      const double c0 = cpuSec(), w0 = wallSec();
      trueNodeGraph(m, vmap, objsOf, P, tnb, &tw);
      double inter = 0, tE = 0, faces = 0, facesIn = 0;
      for (int q = 0; q < P; q++)
      {
        for (int j : nb[q]) mark[j] = q;
        for (size_t k = 0; k < tnb[q].size(); k++)
        {
          tE += 1;
          faces += tw[q][k];
          if (mark[tnb[q][k]] == q) { inter += 1; facesIn += tw[q][k]; }
        }
        if (graphHash)
        {
          // Every truly adjacent pair has a positive weight: face partners share a (sub)cell or touch across a face.
          const auto& wq = hash->weights(q);
          for (int j : tnb[q])
            if (!std::binary_search(wq.begin(), wq.end(), std::make_pair(j, 0.0),
                                    [](const std::pair<int, double>& a, const std::pair<int, double>& b) {
                                      return a.first < b.first;
                                    }))
            {
              fprintf(stderr, "lbsim: CHECK FAILED: hash graph has no weight for true neighbours %d-%d\n", q, j);
              exit(2);
            }
        }
      }
      const double prec = sumDeg > 0 ? inter / sumDeg : 1.0, rec = tE > 0 ? inter / tE : 1.0,
                   cov = faces > 0 ? facesIn / faces : 1.0;
      if (diagPasses == 0)
      {
        prec1 = prec;
        rec1 = rec;
        cov1 = cov;
        trueDeg1 = live.empty() ? 0.0 : tE / live.size();
      }
      precSum += prec;
      recSum += rec;
      covSum += cov;
      diagPasses++;
      diagCpu += cpuSec() - c0;
      diagWall += wallSec() - w0;
    }
    attempt++;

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
    // Edge weights: shared boundary (true: face edges; hash: the estimate,
    // averaged over the two ends, which exchange it in the keep messages).
    EdgeW nbw;
    if (opt.lapWeights && !graphKnn)
    {
      nbw.assign(P, std::vector<double>());
      std::vector<std::vector<int>> tgw;
      std::vector<std::vector<double>> tww;
      if (graphTrue) trueNodeGraph(m, vmap, objsOf, P, tgw, &tww);
      auto wOf = [&](int i, int j) {
        if (graphTrue)
        {
          for (size_t k = 0; k < tgw[i].size(); k++)
            if (tgw[i][k] == j) return tww[i][k];
          return 0.0;
        }
        const auto& v = hash->weights(i);
        auto it = std::lower_bound(v.begin(), v.end(), std::make_pair(j, -1.0));
        return (it != v.end() && it->first == j) ? it->second : 0.0;
      };
      for (int i = 0; i < P; i++)
        for (int j : nb[i]) nbw[i].push_back(graphTrue ? wOf(i, j) : 0.5 * (wOf(i, j) + wOf(j, i)));
    }
    const EdgeW* wp = nbw.empty() ? nullptr : &nbw;
    const int cgIt = jacobi ? jacobiLaplacian(nb, b, x, opt.jacobiIters, opt.jacobiOmega, wp)
                            : cgLaplacian(nb, b, x, opt.cgTol, 10 * P + 100, wp);
    // This pass: an all-gather of the node centroids (and loads) for the
    // k-nearest graph; for CG, the component means by one allreduce (the
    // labelling is a search over the node graph, done here centrally), the
    // initial norm and two dot products per iteration (Jacobi needs none);
    // the uniform scale factor (a min); the new max and squared excess.
    // Neighbour exchanges: one value per iteration, and the final x for the flows.
    if (graphKnn)
    {
      g.allgathers++;
      g.allgatherBytes += live.size() * (8.0 * d + 8.0);
    }
    g.allreduces += (jacobi ? 0 : 1 + 1 + 2 * cgIt) + (opt.capUniform ? 1 : 0) + 1;
    solveT.add((cgIt + 1) * sumDeg, kSolveVal * (cgIt + 1) * sumDeg);
    cgItMax = std::max(cgItMax, cgIt);
    solveItSum += cgIt;
    // Outgoing flows per node, capped at capFrac of the node's load: each
    // node's flows scaled together (node), or every flow by the one factor
    // that keeps all nodes within the cap (uniform).
    std::vector<std::vector<std::pair<double, int>>> out(P);
    std::vector<double> outSum(P, 0.0);
    double alpha = 1.0;
    for (int i : live)
    {
      for (size_t k = 0; k < nb[i].size(); k++)
      {
        const int j = nb[i][k];
        const double f = ew(wp, i, k) * (x[i] - x[j]);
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

    // Messages of the virtual moves: the objects to their new node, and their
    // new node to the nodes that hold their face partners.
    {
      std::vector<uint64_t> objPairs, notePairs, partners;
      double objs = 0, notes = 0;
      for (int o = 0; o < N; o++)
      {
        if (dest[o] < 0) continue;
        const int i = vmap[o], j = dest[o];
        objPairs.push_back((uint64_t)i * P + j);
        objs++;
        partners.clear();
        for (int e = m.xadj.empty() ? 0 : m.xadj[o]; !m.xadj.empty() && e < m.xadj[o + 1]; e++)
        {
          const int k = vmap[m.adj[e]];
          if (k != i && k != j) partners.push_back(k);
        }
        std::sort(partners.begin(), partners.end());
        partners.erase(std::unique(partners.begin(), partners.end()), partners.end());
        for (uint64_t k : partners) notePairs.push_back((uint64_t)i * P + k);
        notes += partners.size();
      }
      std::sort(objPairs.begin(), objPairs.end());
      std::sort(notePairs.begin(), notePairs.end());
      const double msgs = (std::unique(objPairs.begin(), objPairs.end()) - objPairs.begin()) +
                          (std::unique(notePairs.begin(), notePairs.end()) - notePairs.begin());
      moveT.add(msgs, kObjRec * objs + kPartnerNote * notes);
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
  if (graphKnn)
    g.what = "allreduce: loads, max, squared excess, CG dot products, scale; all-gather: node centroids (O(nodes))"
             " every pass; neighbour exchanges: CG, objects of the virtual moves";
  else if (graphTrue)
    g.what = "allreduce: loads, max, squared excess, solve, scale; node graph from true adjacency, CENTRAL"
             " (reference)";
  else
    g.what = "allreduce: loads, max, squared excess, solve, scale, bounding box, home-split total; scan: home split;"
             " barriers: protocol phases; point-to-point: hash registration, answers, keeps, solve, moves";
  const HashTraffic& hf = full;
  const Traffic disc = graphHash ? Traffic{(opt.hash.regAdjacent ? hf.a.msgs + delta.a.msgs : hf.b.msgs + delta.b.msgs),
                                           (opt.hash.regAdjacent ? hf.a.bytes + delta.a.bytes : hf.b.bytes + delta.b.bytes)}
                                 : Traffic();
  g.p2pMsgs = cenT.msgs + solveT.msgs + moveT.msgs + disc.msgs;
  g.p2pBytes = cenT.bytes + solveT.bytes + moveT.bytes + disc.bytes;
  info.g = g;
  info.diagCpu = diagCpu;
  info.diagWall = diagWall;
  {
    auto maxMean = [&](const std::vector<double>& v, double& mx, double& mean) {
      mx = 0;
      mean = 0;
      for (double x : v) { mx = std::max(mx, x); mean += x; }
      mean = v.empty() ? 0 : mean / v.size();
    };
    char eb[1600];
    int n = snprintf(eb, sizeof(eb),
                     "graph=%s;lapw=%d;solve=%s;solve_it=%ld;solve_it_max=%d;attempts=%d;deg=%.3f;comps=%d;prec1=%.4f;"
                     "rec1=%.4f;cov1=%.4f;prec=%.4f;rec=%.4f;cov=%.4f;true_deg1=%.3f;cen_msgs=%.0f;cen_bytes=%.0f;"
                     "solve_msgs=%.0f;solve_bytes=%.0f;move_msgs=%.0f;move_bytes=%.0f;diag_cpu=%.4f",
                     opt.graph.c_str(), opt.lapWeights ? 1 : 0, jacobi ? "jacobi" : "cg", solveItSum, cgItMax, attempt,
                     degSum / std::max(1, graphs), componentsMax, prec1, rec1, cov1,
                     diagPasses ? precSum / diagPasses : -1.0, diagPasses ? recSum / diagPasses : -1.0,
                     diagPasses ? covSum / diagPasses : -1.0, trueDeg1, cenT.msgs, cenT.bytes, solveT.msgs,
                     solveT.bytes, moveT.msgs, moveT.bytes, diagCpu);
    if (graphHash && n > 0 && n < (int)sizeof(eb))
    {
      double fmA, fnA, fmB, fnB, fbA, fbAm, fbB, fbBm, dmA, dnA, dmB, dnB;
      maxMean(full.homeMsgsA, fmA, fnA);
      maxMean(full.homeMsgsB, fmB, fnB);
      maxMean(full.homeBytesA, fbA, fbAm);
      maxMean(full.homeBytesB, fbB, fbBm);
      maxMean(delta.homeMsgsA, dmA, dnA);
      maxMean(delta.homeMsgsB, dmB, dnB);
      double dbA, dbAm, dbB, dbBm;
      maxMean(delta.homeBytesA, dbA, dbAm);
      maxMean(delta.homeBytesB, dbB, dbBm);
      snprintf(eb + n, sizeof(eb) - n,
               ";L=%d;cells_per_node=%.3f;occ_per_cell=%.3f;refined=%d;refined_children=%d;"
               "A_full_msgs=%.0f;A_full_bytes=%.0f;B_full_msgs=%.0f;B_full_bytes=%.0f;"
               "A_delta_msgs=%.0f;A_delta_bytes=%.0f;B_delta_msgs=%.0f;B_delta_bytes=%.0f;"
               "A_home_max_msgs=%.0f;A_home_mean_msgs=%.2f;A_home_max_bytes=%.0f;A_home_mean_bytes=%.1f;"
               "B_home_max_msgs=%.0f;B_home_mean_msgs=%.2f;B_home_max_bytes=%.0f;B_home_mean_bytes=%.1f;"
               "A_dhome_max_msgs=%.0f;A_dhome_mean_msgs=%.2f;A_dhome_max_bytes=%.0f;B_dhome_max_msgs=%.0f;"
               "B_dhome_mean_msgs=%.2f;B_dhome_max_bytes=%.0f;lookups=%d;hash_barriers=%d;disc_cpu=%.4f",
               hash->level(), hash->cellsPerNode, hash->occupantsPerCell, hash->refinedCells,
               hash->refinedChildren, full.a.msgs, full.a.bytes, full.b.msgs, full.b.bytes, delta.a.msgs,
               delta.a.bytes, delta.b.msgs, delta.b.bytes, fmA, fnA, fbA, fbAm, fmB, fnB, fbB, fbBm, dmA, dnA,
               dbA, dmB, dnB, dbB, full.lookups + delta.lookups, hashBarriers, discCpu);
    }
    info.extra = eb;
  }
  info.passes = pass;
  info.planHopsMean = moved ? (double)hopSum / moved : 0.0;
  info.planHopsMax = hopMax;
  info.granErr = flowSum > 0 ? granAbs / flowSum : 0.0;
  char buf[560];
  snprintf(buf, sizeof(buf),
           "%d pass(es), stop: %s; using pass %d: max/avg %.3f -> %.3f (last pass %.3f); node graph %.1f"
           " neighbours per node, %d component(s), solve <= %d iterations; plan hops mean %.2f max %d; %d objects"
           " moved and came back; granularity error %.3f of the flow per node, %.3f per edge; smallest flow"
           " scale %.3f; graph %s vs true: precision %.3f recall %.3f (pass 1)",
           pass, stop.c_str(), bestPass, startMaxAvg, bestMaxAvg, cur, degSum / std::max(1, graphs),
           componentsMax, cgItMax, info.planHopsMean, hopMax, returned, info.granErr,
           flowSum > 0 ? edgeAbs / flowSum : 0.0, alphaMin, opt.graph.c_str(), prec1, rec1);
  note = buf;
}

}  // namespace

std::unique_ptr<SimStrategy> lbsimMakePlan(const SimOptions& opt)
{
  return std::unique_ptr<SimStrategy>(new PlanStrategy(opt));
}
