#ifndef DIFFUSION_WITHIN_H
#define DIFFUSION_WITHIN_H

// DiffusionLB's within-process allocation: once the objects have been
// assigned to processes, which PE of its process each object runs on.
// Standard library only, so a simulator can call it
// (doc/internals/diffusion-lb.md).

#include <algorithm>
#include <functional>
#include <queue>
#include <tuple>
#include <vector>

// Returns the PE rank, 0..pes-1, of every object the process holds.
//
//   load[i]     the object's load (host time: the PEs of a process share
//               its devices)
//   current[i]  its rank now, or -1 for an object arriving from another
//               process
//   movable[i]  0 for an object that stays on current[i]
//   tolerance   an object stays on its rank while the rank stays within
//               (1 + tolerance) of the mean
//
// Fixed objects are placed first. The movable ones follow by decreasing load:
// first every one that fits on its current rank under the cap, then the rest,
// each on the least loaded rank, or on its current rank when that one is
// among the least loaded (doc/internals/diffusion-lb.md, "Within a process").
inline std::vector<int> diffusionWithinAllocate(const std::vector<double>& load,
                                                const std::vector<int>& current,
                                                const std::vector<char>& movable, int pes,
                                                double tolerance)
{
  const int n = (int)load.size();
  std::vector<int> rank(n, -1);
  if (pes <= 0) return rank;
  std::vector<double> rankLoad(pes, 0.0);
  std::vector<int> rankCount(pes, 0);
  auto place = [&](int i, int r) {
    rank[i] = r;
    rankLoad[r] += load[i];
    rankCount[r]++;
  };
  auto valid = [&](int r) { return r >= 0 && r < pes; };

  double total = 0.0;
  for (int i = 0; i < n; i++) total += load[i];
  const double cap = total / pes * (1.0 + tolerance);

  std::vector<int> order;
  for (int i = 0; i < n; i++)
  {
    if (!movable[i] && valid(current[i]))
      place(i, current[i]);
    else
      order.push_back(i);
  }
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return load[a] > load[b]; });

  for (int i : order)
    if (valid(current[i]) && rankLoad[current[i]] + load[i] <= cap) place(i, current[i]);

  // pending[r]: objects on rank r not placed yet.
  std::vector<int> pending(pes, 0);
  for (int i : order)
    if (rank[i] < 0 && valid(current[i])) pending[current[i]]++;

  // The least loaded rank, then the one with fewer objects placed or pending
  // on it, then the lower rank: a min-heap of (load, count, rank), with stale
  // entries skipped.
  typedef std::tuple<double, int, int> Slot;
  auto slot = [&](int r) { return Slot(rankLoad[r], rankCount[r] + pending[r], r); };
  std::priority_queue<Slot, std::vector<Slot>, std::greater<Slot>> least;
  for (int r = 0; r < pes; r++) least.push(slot(r));
  for (int i : order)
  {
    if (rank[i] >= 0) continue;
    while (least.top() != slot(std::get<2>(least.top()))) least.pop();
    const int c = current[i];
    int best = std::get<2>(least.top());
    if (valid(c))
    {
      pending[c]--;
      // A move would not lower the larger of the two ranks' loads.
      if (rankLoad[c] <= rankLoad[best]) best = c;
    }
    place(i, best);
    least.push(slot(best));
    if (valid(c) && c != best) least.push(slot(c));
  }
  return rank;
}

#endif
