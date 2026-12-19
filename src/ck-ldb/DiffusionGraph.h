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
//   cand[p]   process p's candidates: (process, bytes p's objects sent it),
//             at most `want` of them
//
// First the ring: each process and the next one (with two processes, one
// edge). Then the candidate edges by decreasing bytes, summed over both
// directions, ties by the lower process id and then the higher: an edge is
// added when both ends have fewer than `want` neighbours. The ring's edges
// count toward `want`, so with `want` at most 2 the graph is the ring.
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

  std::map<std::pair<int, int>, double> bytes;
  for (int p = 0; p < numProcs && p < (int)cand.size(); p++)
    for (const std::pair<int, double>& c : cand[p])
    {
      if (c.first < 0 || c.first >= numProcs || c.first == p) continue;
      bytes[std::make_pair(std::min(p, c.first), std::max(p, c.first))] += c.second;
    }
  std::vector<std::pair<double, std::pair<int, int>>> edges;
  for (const auto& e : bytes) edges.push_back(std::make_pair(e.second, e.first));
  std::stable_sort(edges.begin(), edges.end(),
                   [](const std::pair<double, std::pair<int, int>>& x,
                      const std::pair<double, std::pair<int, int>>& y) {
                     if (x.first != y.first) return x.first > y.first;
                     return x.second < y.second;
                   });
  for (const auto& e : edges)
  {
    const int a = e.second.first, b = e.second.second;
    if ((int)nbors[a].size() < want && (int)nbors[b].size() < want) link(a, b);
  }
  return nbors;
}

// Process `me`'s candidates for diffusionBuildGraph: the `want` processes its
// objects sent the most bytes to, ties by process id, processes it sent
// nothing to included.
inline std::vector<std::pair<int, double>> diffusionGraphCandidates(
    int me, int want, const std::vector<double>& bytesTo)
{
  std::vector<std::pair<int, double>> c;
  for (int p = 0; p < (int)bytesTo.size(); p++)
    if (p != me) c.push_back(std::make_pair(p, bytesTo[p]));
  std::stable_sort(c.begin(), c.end(),
                   [](const std::pair<int, double>& x, const std::pair<int, double>& y) {
                     return x.second > y.second;
                   });
  if ((int)c.size() > want) c.resize(want > 0 ? want : 0);
  return c;
}

#endif
