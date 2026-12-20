#ifndef DIFFUSION_GRAPH_H
#define DIFFUSION_GRAPH_H

// DiffusionLB's neighbour graph, built once on PE 0 from what each process
// reports. Standard library only, so a simulator can call it
// (doc/internals/diffusion-lb.md).

#include <algorithm>
#include <map>
#include <utility>
#include <vector>

// Returns each process's neighbours, a symmetric graph.
//
//   numProcs  the number of processes
//   want      neighbours per process the communication edges fill up to
//   cand[p]   process p's candidates (diffusionGraphCandidates): pairs of
//             (process, bytes p's objects sent it)
//
// First the ring: each process and the next one (with two processes, one
// edge). Then the candidate edges, an edge added when both ends have fewer
// than `want` neighbours, in this order: by decreasing bytes, those of each
// end that listed the edge added together (an edge one end listed counts
// one direction's bytes); then by the number of ends that listed it, two
// first; then by the distance of its ends around the ring, the farthest
// first; then by the lower process id and the higher. The ring's edges count
// toward `want`, so with `want` at most 2 the graph is the ring; with `want`
// at least numProcs - 1 every process lists every other one outside its ring
// (diffusionGraphCandidates) and the graph is complete.
inline std::vector<std::vector<int>> diffusionBuildGraph(
    int numProcs, int want, const std::vector<std::vector<std::pair<int, double>>>& cand)
{
  std::vector<std::vector<int>> nbors(numProcs);
  auto linked = [&](int a, int b) {
    return std::find(nbors[a].begin(), nbors[a].end(), b) != nbors[a].end();
  };
  auto link = [&](int a, int b) {
    if (a == b || linked(a, b)) return;
    nbors[a].push_back(b);
    nbors[b].push_back(a);
  };
  for (int p = 0; p < numProcs && numProcs > 1; p++) link(p, (p + 1) % numProcs);

  struct Edge
  {
    double bytes = 0.0;
    int listed = 0;
  };
  std::map<std::pair<int, int>, Edge> byPair;
  for (int p = 0; p < numProcs && p < (int)cand.size(); p++)
    for (const std::pair<int, double>& c : cand[p])
    {
      if (c.first < 0 || c.first >= numProcs || c.first == p) continue;
      Edge& e = byPair[std::make_pair(std::min(p, c.first), std::max(p, c.first))];
      e.bytes += c.second;
      e.listed++;
    }
  auto ringDist = [&](const std::pair<int, int>& e) {
    const int d = e.second - e.first;
    return d < numProcs - d ? d : numProcs - d;
  };
  std::vector<std::pair<std::pair<int, int>, Edge>> edges(byPair.begin(), byPair.end());
  std::stable_sort(edges.begin(), edges.end(),
                   [&](const std::pair<std::pair<int, int>, Edge>& x,
                       const std::pair<std::pair<int, int>, Edge>& y) {
                     if (x.second.bytes != y.second.bytes) return x.second.bytes > y.second.bytes;
                     if (x.second.listed != y.second.listed) return x.second.listed > y.second.listed;
                     if (ringDist(x.first) != ringDist(y.first))
                       return ringDist(x.first) > ringDist(y.first);
                     return x.first < y.first;
                   });
  for (const auto& e : edges)
  {
    const int a = e.first.first, b = e.first.second;
    if ((int)nbors[a].size() < want && (int)nbors[b].size() < want) link(a, b);
  }
  return nbors;
}

// Process `me`'s candidates for diffusionBuildGraph: up to `want` processes
// other than itself and its ring neighbours, those its objects sent the most
// bytes to first; among equal bytes (none sent, typically) the farthest
// around the ring first, so that two processes that sent each other nothing
// list each other, then the lower id.
inline std::vector<std::pair<int, double>> diffusionGraphCandidates(
    int me, int want, const std::vector<double>& bytesTo)
{
  const int n = (int)bytesTo.size();
  auto ringDist = [&](int p) {
    const int d = (p - me + n) % n;
    return d < n - d ? d : n - d;
  };
  std::vector<std::pair<int, double>> c;
  for (int p = 0; p < n; p++)
    if (p != me && ringDist(p) > 1) c.push_back(std::make_pair(p, bytesTo[p]));
  std::stable_sort(c.begin(), c.end(),
                   [&](const std::pair<int, double>& x, const std::pair<int, double>& y) {
                     if (x.second != y.second) return x.second > y.second;
                     return ringDist(x.first) > ringDist(y.first);
                   });
  if ((int)c.size() > want) c.resize(want > 0 ? want : 0);
  return c;
}

#endif
