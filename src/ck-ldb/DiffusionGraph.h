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
//   bridge    if not null, set parallel to the result: 1 for an edge added
//             for a process with no candidates or to connect the graph, 0
//             for an edge from communication
//
// First the candidate edges, an edge added when both ends have fewer than
// `want` neighbours, in this order: by decreasing bytes, those of each end
// that listed the edge added together (an edge one end listed counts one
// direction's bytes); then by the number of ends that listed it, two first;
// then by the lower process id and the higher. Then each process with no
// candidates (its objects sent nothing to another process, or it has none),
// in id order, is linked to p + 1, p - 1, p + 2, p - 2, ... around the ring of
// ids, each edge added when both ends have fewer than `want` neighbours,
// until it has `want`. These edges are marked like the connecting ones. Last,
// the graph is connected with as few edges as there are components left
// minus one, whatever the degrees: first the candidate edges between
// components, by decreasing bytes; then, for components with no bytes
// between them, process p and p + 1 for each p whose component differs from
// that of p + 1.
inline std::vector<std::vector<int>> diffusionBuildGraph(
    int numProcs, int want, const std::vector<std::vector<std::pair<int, double>>>& cand,
    std::vector<std::vector<char>>* bridge = nullptr)
{
  std::vector<std::vector<int>> nbors(numProcs);
  std::vector<std::vector<char>> bridged(numProcs);
  std::vector<int> comp(numProcs);
  for (int p = 0; p < numProcs; p++) comp[p] = p;
  auto find = [&](int a) {
    while (comp[a] != a) a = comp[a] = comp[comp[a]];
    return a;
  };
  auto link = [&](int a, int b, char isBridge) {
    nbors[a].push_back(b);
    nbors[b].push_back(a);
    bridged[a].push_back(isBridge);
    bridged[b].push_back(isBridge);
    comp[find(a)] = find(b);
  };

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
  std::vector<std::pair<std::pair<int, int>, Edge>> edges(byPair.begin(), byPair.end());
  std::stable_sort(edges.begin(), edges.end(),
                   [&](const std::pair<std::pair<int, int>, Edge>& x,
                       const std::pair<std::pair<int, int>, Edge>& y) {
                     if (x.second.bytes != y.second.bytes) return x.second.bytes > y.second.bytes;
                     if (x.second.listed != y.second.listed) return x.second.listed > y.second.listed;
                     return x.first < y.first;
                   });
  std::vector<char> used(edges.size(), 0);
  for (size_t i = 0; i < edges.size(); i++)
  {
    const int a = edges[i].first.first, b = edges[i].first.second;
    if ((int)nbors[a].size() < want && (int)nbors[b].size() < want)
    {
      link(a, b, 0);
      used[i] = 1;
    }
  }

  // A process with no candidates: up to `want` processes around it by id.
  auto linked = [&](int a, int b) {
    return std::find(nbors[a].begin(), nbors[a].end(), b) != nbors[a].end();
  };
  for (int p = 0; p < numProcs; p++)
  {
    if (p < (int)cand.size() && !cand[p].empty()) continue;
    for (int d = 1; 2 * d <= numProcs && (int)nbors[p].size() < want; d++)
      for (int q : {(p + d) % numProcs, (p - d + numProcs) % numProcs})
        if (q != p && (int)nbors[p].size() < want && (int)nbors[q].size() < want && !linked(p, q))
          link(p, q, 1);
  }

  // Connectivity: the heaviest candidate edge between two components, until
  // none is left, then the nearest process ids.
  for (size_t i = 0; i < edges.size(); i++)
  {
    const int a = edges[i].first.first, b = edges[i].first.second;
    if (!used[i] && find(a) != find(b)) link(a, b, 1);
  }
  for (int p = 0; p + 1 < numProcs; p++)
    if (find(p) != find(p + 1)) link(p, p + 1, 1);

  if (bridge) *bridge = std::move(bridged);
  return nbors;
}

// Process `me`'s candidates for diffusionBuildGraph: up to `want` processes
// other than itself that its objects sent bytes to, the most bytes first,
// then the lower id.
inline std::vector<std::pair<int, double>> diffusionGraphCandidates(
    int me, int want, const std::vector<double>& bytesTo)
{
  const int n = (int)bytesTo.size();
  std::vector<std::pair<int, double>> c;
  for (int p = 0; p < n; p++)
    if (p != me && bytesTo[p] > 0.0) c.push_back(std::make_pair(p, bytesTo[p]));
  std::stable_sort(c.begin(), c.end(),
                   [&](const std::pair<int, double>& x, const std::pair<int, double>& y) {
                     return x.second > y.second;
                   });
  if ((int)c.size() > want) c.resize(want > 0 ? want : 0);
  return c;
}

#endif
