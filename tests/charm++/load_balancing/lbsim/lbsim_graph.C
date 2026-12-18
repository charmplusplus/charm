// lbsim_graph.C -- object graphs, METIS, relabelling and the per-step measures.
#include "lbsim_model.h"

#include <metis.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <queue>
#include <unordered_map>
#include <utility>

namespace {

// CSR from an undirected edge list (a < b), weights summed per pair.
void toCsr(SimModel& m, std::vector<std::pair<std::pair<int, int>, double>>& e)
{
  std::sort(e.begin(), e.end());
  std::vector<std::pair<std::pair<int, int>, double>> u;
  for (auto& x : e)
  {
    if (!u.empty() && u.back().first == x.first) u.back().second += x.second;
    else u.push_back(x);
  }
  std::vector<int> deg(m.n, 0);
  for (auto& x : u) { deg[x.first.first]++; deg[x.first.second]++; }
  m.xadj.assign(m.n + 1, 0);
  for (int i = 0; i < m.n; i++) m.xadj[i + 1] = m.xadj[i] + deg[i];
  m.adj.assign(m.xadj[m.n], 0);
  m.adjw.assign(m.xadj[m.n], 0.0);
  std::vector<int> fill(m.xadj.begin(), m.xadj.end() - 1);
  for (auto& x : u)
  {
    const int a = x.first.first, b = x.first.second;
    m.adj[fill[a]] = b; m.adjw[fill[a]++] = x.second;
    m.adj[fill[b]] = a; m.adjw[fill[b]++] = x.second;
  }
}

}  // namespace

void lbsimBuildCommGraph(SimModel& m)
{
  // Pair weight: the bytes of both directions, halved, so a symmetric
  // exchange weighs what one direction's record says. Each object lists the
  // objects it sends to first, in record order, then those that only send to it.
  std::unordered_map<uint64_t, double> w;
  for (const SimComm& c : m.comm)
    if (c.s != c.r) w[(uint64_t)std::min(c.s, c.r) * m.n + std::max(c.s, c.r)] += 0.5 * c.bytes;
  std::vector<std::vector<int>> nb(m.n);
  for (const SimComm& c : m.comm)
    if (c.s != c.r) nb[c.s].push_back(c.r);
  for (const SimComm& c : m.comm)
    if (c.s != c.r) nb[c.r].push_back(c.s);
  std::vector<int> stamp(m.n, -1);
  for (int i = 0; i < m.n; i++)
  {
    size_t out = 0;
    for (int j : nb[i])
      if (stamp[j] != i) { stamp[j] = i; nb[i][out++] = j; }
    nb[i].resize(out);
  }
  m.xadj.assign(m.n + 1, 0);
  for (int i = 0; i < m.n; i++) m.xadj[i + 1] = m.xadj[i] + (int)nb[i].size();
  m.adj.clear();
  m.adjw.clear();
  m.adj.reserve(m.xadj[m.n]);
  m.adjw.reserve(m.xadj[m.n]);
  for (int i = 0; i < m.n; i++)
    for (int j : nb[i])
    {
      m.adj.push_back(j);
      m.adjw.push_back(w[(uint64_t)std::min(i, j) * m.n + std::max(i, j)]);
    }
  m.graphKind = "comm";
}

// k nearest points per point, found through a uniform grid of cells, then
// symmetrised (an edge when either end lists the other).
std::vector<std::pair<int, int>> lbsimKnnEdges(const std::vector<double>& pos, int n, int d, int k)
{
  std::vector<std::pair<int, int>> e;
  if (d <= 0 || d > 3 || n < 2) return e;
  double lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0};
  for (int a = 0; a < d; a++) lo[a] = hi[a] = pos[a];
  for (int i = 0; i < n; i++)
    for (int a = 0; a < d; a++)
    {
      lo[a] = std::min(lo[a], pos[(size_t)i * d + a]);
      hi[a] = std::max(hi[a], pos[(size_t)i * d + a]);
    }
  int effDims = 0;
  double vol = 1.0;
  for (int a = 0; a < d; a++)
    if (hi[a] > lo[a]) { effDims++; vol *= hi[a] - lo[a]; }
  // About two points per cell.
  const double h = effDims ? std::pow(vol * 2.0 / n, 1.0 / effDims) : 1.0;
  long ncell[3] = {1, 1, 1};
  for (int a = 0; a < d; a++)
    if (hi[a] > lo[a]) ncell[a] = std::max(1L, (long)std::ceil((hi[a] - lo[a]) / h));
  auto cellOf = [&](int i, int a) {
    if (a >= d || hi[a] <= lo[a]) return 0L;
    return std::min(ncell[a] - 1, (long)((pos[(size_t)i * d + a] - lo[a]) / h));
  };
  auto key = [&](long x, long y, long z) { return (x * ncell[1] + y) * ncell[2] + z; };
  std::vector<int> order(n);
  std::vector<long> ck(n);
  for (int i = 0; i < n; i++)
  {
    order[i] = i;
    ck[i] = key(cellOf(i, 0), cellOf(i, 1), cellOf(i, 2));
  }
  std::sort(order.begin(), order.end(), [&](int a, int b) { return ck[a] != ck[b] ? ck[a] < ck[b] : a < b; });
  std::unordered_map<long, std::pair<int, int>> range;
  for (int s = 0; s < n;)
  {
    int t = s;
    while (t < n && ck[order[t]] == ck[order[s]]) t++;
    range[ck[order[s]]] = {s, t};
    s = t;
  }
  auto dist2 = [&](int a, int b) {
    double s = 0;
    for (int x = 0; x < d; x++)
    {
      const double q = pos[(size_t)a * d + x] - pos[(size_t)b * d + x];
      s += q * q;
    }
    return s;
  };
  const int kk = std::min(k, n - 1);
  e.reserve((size_t)n * kk);
  for (int i = 0; i < n; i++)
  {
    const long c[3] = {cellOf(i, 0), cellOf(i, 1), cellOf(i, 2)};
    std::priority_queue<std::pair<double, int>> best;  // max-heap of (dist2, id)
    for (long r = 0;; r++)
    {
      for (long x = c[0] - r; x <= c[0] + r; x++)
        for (long y = c[1] - r; y <= c[1] + r; y++)
          for (long z = c[2] - r; z <= c[2] + r; z++)
          {
            if (std::max({std::labs(x - c[0]), std::labs(y - c[1]), std::labs(z - c[2])}) != r) continue;
            if (x < 0 || y < 0 || z < 0 || x >= ncell[0] || y >= ncell[1] || z >= ncell[2]) continue;
            auto it = range.find(key(x, y, z));
            if (it == range.end()) continue;
            for (int s = it->second.first; s < it->second.second; s++)
            {
              const int j = order[s];
              if (j == i) continue;
              const double dd = dist2(i, j);
              if ((int)best.size() < kk) best.push({dd, j});
              else if (dd < best.top().first || (dd == best.top().first && j < best.top().second))
              {
                best.pop();
                best.push({dd, j});
              }
            }
          }
      const bool allCells = (r >= ncell[0] && r >= ncell[1] && r >= ncell[2]);
      // Anything in ring r+1 is at least r*h away.
      if (allCells || ((int)best.size() == kk && best.top().first <= (r * h) * (r * h))) break;
    }
    while (!best.empty())
    {
      const int j = best.top().second;
      best.pop();
      e.push_back({std::min(i, j), std::max(i, j)});
    }
  }
  std::sort(e.begin(), e.end());
  e.erase(std::unique(e.begin(), e.end()), e.end());
  return e;
}

// k nearest centroids per object, symmetrised. Unit weights.
void lbsimBuildKnnGraph(SimModel& m, int k)
{
  if (m.posDim <= 0 || m.n == 0) return;
  const std::vector<std::pair<int, int>> pe = lbsimKnnEdges(m.pos, m.n, m.posDim, k);
  std::vector<std::pair<std::pair<int, int>, double>> e;
  e.reserve(pe.size());
  for (const auto& x : pe) e.push_back({x, 1.0});
  toCsr(m, e);
  m.graphKind = "knn-" + std::to_string(k);
}

std::vector<int> lbsimMetis(const SimModel& m, const std::vector<double>& load, int nodes,
                            bool kway, double ubvec)
{
  std::vector<int> part(m.n, 0);
  if (nodes <= 1 || m.n == 0) return part;
  double maxw = 0.0;
  for (double x : load) maxw = std::max(maxw, x);
  const double ratio = (maxw == 0) ? 0 : 256.0 / maxw;
  std::vector<idx_t> xadj(m.xadj.begin(), m.xadj.end()), adjncy(m.adj.begin(), m.adj.end());
  if (xadj.empty()) xadj.assign(m.n + 1, 0);
  std::vector<idx_t> vwgt(m.n), adjwgt(adjncy.size()), parts(m.n, 0);
  for (int i = 0; i < m.n; i++) vwgt[i] = std::max((idx_t)1, (idx_t)std::ceil(load[i] * ratio));
  for (size_t e = 0; e < adjncy.size(); e++)
    adjwgt[e] = (idx_t)std::min(std::max(m.adjw[e], 1.0), (double)std::numeric_limits<idx_t>::max() / 64);
  idx_t options[METIS_NOPTIONS];
  METIS_SetDefaultOptions(options);
  options[METIS_OPTION_NUMBERING] = 0;
  idx_t ncon = 1, nvt = m.n, np = nodes, edgecut = 0;
  real_t ub = (real_t)ubvec;
  int rc = kway ? METIS_PartGraphKway(&nvt, &ncon, xadj.data(), adjncy.data(), vwgt.data(), NULL,
                                      adjwgt.data(), &np, NULL, &ub, options, &edgecut, parts.data())
                : METIS_PartGraphRecursive(&nvt, &ncon, xadj.data(), adjncy.data(), vwgt.data(), NULL,
                                           adjwgt.data(), &np, NULL, &ub, options, &edgecut, parts.data());
  if (rc != METIS_OK)
  {
    fprintf(stderr, "lbsim: METIS returned %d\n", rc);
    exit(1);
  }
  for (int i = 0; i < m.n; i++) part[i] = (int)parts[i];
  return part;
}

std::vector<int> lbsimRelabel(const SimModel& m, const std::vector<int>& current,
                              const std::vector<int>& fresh, int nodes)
{
  std::unordered_map<uint64_t, double> overlap;
  for (int i = 0; i < m.n; i++) overlap[(uint64_t)current[i] * nodes + fresh[i]] += m.size[i];
  struct Pair { double w; int oldPart, newPart; };
  std::vector<Pair> pairs;
  pairs.reserve(overlap.size());
  for (auto& kv : overlap) pairs.push_back(Pair{kv.second, (int)(kv.first / nodes), (int)(kv.first % nodes)});
  std::sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b) {
    if (a.w != b.w) return a.w > b.w;
    if (a.oldPart != b.oldPart) return a.oldPart < b.oldPart;
    return a.newPart < b.newPart;
  });
  std::vector<int> labelOf(nodes, -1);
  std::vector<char> taken(nodes, 0);
  for (const Pair& p : pairs)
    if (labelOf[p.newPart] < 0 && !taken[p.oldPart])
    {
      labelOf[p.newPart] = p.oldPart;
      taken[p.oldPart] = 1;
    }
  int spare = 0;
  for (int q = 0; q < nodes; q++)
    if (labelOf[q] < 0)
    {
      while (taken[spare]) spare++;
      labelOf[q] = spare;
      taken[spare] = 1;
    }
  std::vector<int> out(m.n);
  for (int i = 0; i < m.n; i++) out[i] = labelOf[fresh[i]];
  return out;
}

Measures lbsimMeasure(const SimModel& m, const std::vector<double>& load,
                      const std::vector<int>& map, int nodes)
{
  Measures r;
  std::vector<double> nl(nodes, 0.0);
  double heaviest = 0.0, sum = 0.0;
  for (int i = 0; i < m.n; i++)
  {
    nl[map[i]] += load[i];
    heaviest = std::max(heaviest, load[i]);
    sum += load[i];
  }
  r.avgLoad = sum / nodes;
  r.nodeLoad = nl;
  for (double x : nl) r.maxLoad = std::max(r.maxLoad, x);
  r.nodeCut.assign(nodes, 0.0);
  r.maxAvg = r.avgLoad > 0 ? r.maxLoad / r.avgLoad : 0;
  r.boundAvg = r.avgLoad > 0 ? std::max(r.avgLoad, heaviest) / r.avgLoad : 0;

  std::vector<double> surf(nodes, 0.0), nobj(nodes, 0.0);
  for (int i = 0; i < m.n; i++)
  {
    nobj[map[i]] += 1.0;
    for (int e = m.xadj.empty() ? 0 : m.xadj[i]; !m.xadj.empty() && e < m.xadj[i + 1]; e++)
      if (map[m.adj[e]] != map[i])
      {
        surf[map[i]] += 1.0;
        if (m.adj[e] > i)
        {
          r.cutEdges++;
          r.cutWeight += m.adjw[e];
        }
      }
  }
  r.nodeObjs = nobj;
  int nonEmpty = 0;
  for (int q = 0; q < nodes; q++)
    if (nobj[q] > 0)
    {
      const double sv = surf[q] / nobj[q];
      r.svMean += sv;
      r.svMax = std::max(r.svMax, sv);
      nonEmpty++;
    }
  if (nonEmpty) r.svMean /= nonEmpty;
  for (const SimComm& c : m.comm)
    if (map[c.s] != map[c.r])
    {
      r.cutBytes += c.bytes;
      r.nodeCut[map[c.s]] += c.bytes;
    }
  for (double x : r.nodeCut) r.maxNodeCut = std::max(r.maxNodeCut, x);

  if (m.posDim > 0)
  {
    const int d = m.posDim;
    std::vector<double> c(nodes * d, 0.0), cnt(nodes, 0.0);
    for (int i = 0; i < m.n; i++)
    {
      for (int a = 0; a < d; a++) c[map[i] * d + a] += m.pos[i * d + a];
      cnt[map[i]] += 1.0;
    }
    double tot = 0.0;
    for (int i = 0; i < m.n; i++)
    {
      double s = 0.0;
      for (int a = 0; a < d; a++)
      {
        const double q = m.pos[i * d + a] - c[map[i] * d + a] / cnt[map[i]];
        s += q * q;
      }
      tot += std::sqrt(s);
    }
    r.spread = tot / m.n;
  }

  if (!m.xadj.empty())
  {
    std::vector<char> seen(m.n, 0);
    std::vector<int> pieces(nodes, 0), stack;
    for (int s = 0; s < m.n; s++)
    {
      if (seen[s]) continue;
      pieces[map[s]]++;
      seen[s] = 1;
      stack.push_back(s);
      while (!stack.empty())
      {
        const int i = stack.back();
        stack.pop_back();
        for (int e = m.xadj[i]; e < m.xadj[i + 1]; e++)
        {
          const int j = m.adj[e];
          if (!seen[j] && map[j] == map[i]) { seen[j] = 1; stack.push_back(j); }
        }
      }
    }
    for (int q = 0; q < nodes; q++)
    {
      if (pieces[q] > 1) r.pieces += pieces[q] - 1;
      r.maxPieces = std::max(r.maxPieces, pieces[q]);
    }
  }
  return r;
}

MoveStats lbsimMoves(const SimModel& m, const std::vector<int>& from, const std::vector<int>& to,
                     int nodes)
{
  MoveStats s;
  std::vector<double> nb(nodes, 0.0);
  for (int i = 0; i < m.n; i++)
    if (from[i] != to[i])
    {
      s.count++;
      s.bytes += m.size[i];
      nb[from[i]] += m.size[i];
      nb[to[i]] += m.size[i];
    }
  for (double x : nb) s.maxNodeBytes = std::max(s.maxNodeBytes, x);
  if (s.count == 0 || m.xadj.empty()) return s;

  // Node graph of the old mapping, as adjacency lists.
  std::vector<int> start(nodes + 1, 0), objs(m.n);
  for (int i = 0; i < m.n; i++) start[from[i] + 1]++;
  for (int q = 0; q < nodes; q++) start[q + 1] += start[q];
  {
    std::vector<int> fill(start.begin(), start.end() - 1);
    for (int i = 0; i < m.n; i++) objs[fill[from[i]]++] = i;
  }
  std::vector<std::vector<int>> nbr(nodes);
  std::vector<int> stamp(nodes, -1);
  for (int a = 0; a < nodes; a++)
    for (int x = start[a]; x < start[a + 1]; x++)
    {
      const int i = objs[x];
      for (int e = m.xadj[i]; e < m.xadj[i + 1]; e++)
      {
        const int b = from[m.adj[e]];
        if (b != a && stamp[b] != a) { stamp[b] = a; nbr[a].push_back(b); }
      }
    }
  // Breadth-first from each node that loses objects, until every node its
  // objects go to has been reached.
  std::vector<int> dist(nodes, -1), seenBy(nodes, -1), want(nodes, -1), queue;
  long hopSum = 0;
  int reached = 0;
  for (int a = 0; a < nodes; a++)
  {
    int targets = 0;
    for (int x = start[a]; x < start[a + 1]; x++)
    {
      const int i = objs[x];
      if (to[i] != a && want[to[i]] != a) { want[to[i]] = a; targets++; }
    }
    if (targets == 0) continue;
    queue.clear();
    queue.push_back(a);
    seenBy[a] = a;
    dist[a] = 0;
    int found = 0;
    for (size_t h = 0; h < queue.size() && found < targets; h++)
    {
      const int u = queue[h];
      for (int v : nbr[u])
        if (seenBy[v] != a)
        {
          seenBy[v] = a;
          dist[v] = dist[u] + 1;
          queue.push_back(v);
          if (want[v] == a) found++;
        }
    }
    for (int x = start[a]; x < start[a + 1]; x++)
    {
      const int i = objs[x];
      if (to[i] == a) continue;
      if (seenBy[to[i]] != a) { s.hopUnreached++; continue; }
      hopSum += dist[to[i]];
      s.hopMax = std::max(s.hopMax, dist[to[i]]);
      reached++;
    }
  }
  s.hopMean = reached > 0 ? (double)hopSum / reached : 0;
  return s;
}
