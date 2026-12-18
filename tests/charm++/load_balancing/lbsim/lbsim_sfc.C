// lbsim_sfc.C -- space-filling-curve partitioning.
//
// Objects are ordered by the Hilbert (or Morton) key of their centroid, and
// the order is cut into contiguous chunks of equal load with prefix sums.
//
//   sfc     the split from scratch every step: keys, sort and cut. Chunk i goes
//           to node i (the curve's own numbering), or, with relabel, to the
//           current owner it overlaps most (lbsimRelabel).
//   sfcinc  the curve order is computed once and kept; each step moves only
//           the chunk boundaries. Boundary j stays where it is while the load
//           before it is within (tol/2) x mean of j x mean; otherwise it moves
//           to the nearest position inside that window, so every chunk ends
//           within tol of the mean (plus one object). With tol 0 this is the
//           from-scratch split with the chunk numbering kept. At the first
//           step the chunks are taken from the current map when it is N runs
//           along the curve; otherwise they are split from scratch and
//           relabelled.
//
// Keys: positions are scaled into a cube of 2^21 cells per axis (the same
// scale on every axis, the largest extent), so a 2^k lattice maps one point
// per level-k cell and the curve visits the lattice in its own order.
#include "lbsim_model.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <vector>

namespace {

const int kBits = 21;

// Skilling's transform (AIP Conf. Proc. 707, 2004): 3 coordinates of b bits
// to the transposed Hilbert index.
void axesToTranspose(uint32_t* X, int b)
{
  const int n = 3;
  const uint32_t M = 1u << (b - 1);
  for (uint32_t Q = M; Q > 1; Q >>= 1)
  {
    const uint32_t P = Q - 1;
    for (int i = 0; i < n; i++)
    {
      if (X[i] & Q) X[0] ^= P;
      else
      {
        const uint32_t t = (X[0] ^ X[i]) & P;
        X[0] ^= t;
        X[i] ^= t;
      }
    }
  }
  for (int i = 1; i < n; i++) X[i] ^= X[i - 1];
  uint32_t t = 0;
  for (uint32_t Q = M; Q > 1; Q >>= 1)
    if (X[n - 1] & Q) t ^= Q - 1;
  for (int i = 0; i < n; i++) X[i] ^= t;
}

// Bits of X[0], X[1], X[2] interleaved from the most significant.
uint64_t interleave(const uint32_t* X, int b)
{
  uint64_t key = 0;
  for (int j = b - 1; j >= 0; j--)
    for (int i = 0; i < 3; i++) key = (key << 1) | ((X[i] >> j) & 1u);
  return key;
}

}  // namespace

std::vector<int> lbsimSfcOrder(const SimModel& m, bool hilbert)
{
  std::vector<int> order(m.n);
  std::iota(order.begin(), order.end(), 0);
  const int d = m.posDim;
  if (d <= 0 || m.n == 0) return order;
  double lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0};
  for (int a = 0; a < d && a < 3; a++) lo[a] = hi[a] = m.pos[a];
  for (int i = 0; i < m.n; i++)
    for (int a = 0; a < d && a < 3; a++)
    {
      lo[a] = std::min(lo[a], m.pos[(size_t)i * d + a]);
      hi[a] = std::max(hi[a], m.pos[(size_t)i * d + a]);
    }
  double span = 0;
  for (int a = 0; a < d && a < 3; a++) span = std::max(span, hi[a] - lo[a]);
  if (span <= 0) span = 1;
  const double cells = (double)(1u << kBits);
  std::vector<uint64_t> key(m.n);
  for (int i = 0; i < m.n; i++)
  {
    uint32_t X[3] = {0, 0, 0};
    for (int a = 0; a < d && a < 3; a++)
    {
      const double q = (m.pos[(size_t)i * d + a] - lo[a]) / span * cells;
      X[a] = (uint32_t)std::min(cells - 1, std::max(0.0, std::floor(q)));
    }
    if (hilbert) axesToTranspose(X, kBits);
    key[i] = interleave(X, kBits);
  }
  std::sort(order.begin(), order.end(),
            [&](int a, int b) { return key[a] != key[b] ? key[a] < key[b] : a < b; });
  return order;
}

std::vector<int> lbsimSfcBounds(const std::vector<int>& order, const std::vector<double>& load, int nodes)
{
  const int n = (int)order.size();
  std::vector<double> P(n + 1, 0.0);
  for (int k = 0; k < n; k++) P[k + 1] = P[k] + load[order[k]];
  std::vector<int> b(nodes + 1, 0);
  b[nodes] = n;
  int k = 0;
  for (int j = 1; j < nodes; j++)
  {
    const double t = P[n] * j / nodes;
    while (k < n && P[k] < t) k++;
    int c = k;
    if (c > 0 && t - P[c - 1] < P[c] - t) c--;
    b[j] = std::max(c, b[j - 1]);
  }
  return b;
}

std::vector<int> lbsimSfcPartition(const SimModel& m, const std::vector<double>& load, int nodes, bool hilbert)
{
  const std::vector<int> order = lbsimSfcOrder(m, hilbert);
  const std::vector<int> b = lbsimSfcBounds(order, load, nodes);
  std::vector<int> map(m.n, 0);
  for (int j = 0; j < nodes; j++)
    for (int k = b[j]; k < b[j + 1]; k++) map[order[k]] = j;
  return map;
}

namespace {

std::string curveName(bool hilbert) { return hilbert ? "hilbert" : "morton"; }

class SfcStrategy : public SimStrategy
{
public:
  explicit SfcStrategy(const SimOptions& o) : opt(o)
  {
    label = !o.label.empty() ? o.label
                             : "sfc-" + curveName(o.sfcHilbert) + (o.sfcRelabel ? "-relabel" : "");
  }
  const char* name() const override { return label.c_str(); }
  void decide(const StepInput& in, const std::vector<int>& map, std::vector<int>& newMap,
              std::string& note) override
  {
    const std::vector<int> fresh = lbsimSfcPartition(in.model, in.load, in.nodes, opt.sfcHilbert);
    newMap = opt.sfcRelabel ? lbsimRelabel(in.model, map, fresh, in.nodes) : fresh;
    note = curveName(opt.sfcHilbert) + " order, equal-load chunks" +
           (opt.sfcRelabel ? ", relabelled to the current owners" : ", chunk i to node i");
  }

private:
  SimOptions opt;
  std::string label;
};

class SfcIncStrategy : public SimStrategy
{
public:
  explicit SfcIncStrategy(const SimOptions& o) : opt(o)
  {
    if (!o.label.empty()) label = o.label;
    else
    {
      char buf[64];
      snprintf(buf, sizeof(buf), "sfcinc-%s-t%g", curveName(o.sfcHilbert).c_str(), o.sfcTol);
      label = buf;
    }
  }
  const char* name() const override { return label.c_str(); }
  void decide(const StepInput& in, const std::vector<int>& map, std::vector<int>& newMap,
              std::string& note) override
  {
    const SimModel& m = in.model;
    const int N = in.nodes, n = m.n;
    if (order.empty()) order = lbsimSfcOrder(m, opt.sfcHilbert);
    std::string how;
    if (bounds.empty() && !adopt(map, N))
    {
      // The current map is not N runs along the curve: split from scratch and
      // give each chunk to the current owner it overlaps most.
      bounds = lbsimSfcBounds(order, in.load, N);
      std::vector<int> fresh(n);
      for (int j = 0; j < N; j++)
        for (int k = bounds[j]; k < bounds[j + 1]; k++) fresh[order[k]] = j;
      const std::vector<int> lab = lbsimRelabel(m, map, fresh, N);
      owner.assign(N, 0);
      for (int j = 0; j < N; j++)
        if (bounds[j] < bounds[j + 1]) owner[j] = lab[order[bounds[j]]];
      // Empty chunks take the nodes no chunk was given.
      std::vector<char> used(N, 0);
      for (int j = 0; j < N; j++)
        if (bounds[j] < bounds[j + 1]) used[owner[j]] = 1;
      int spare = 0;
      for (int j = 0; j < N; j++)
        if (bounds[j] == bounds[j + 1])
        {
          while (used[spare]) spare++;
          owner[j] = spare;
          used[spare] = 1;
        }
      how = "split from scratch (map not contiguous along the curve), relabelled";
    }
    else
    {
      if (adopted) how = "boundaries taken from the current map";
      adopted = false;
      std::vector<double> P(n + 1, 0.0);
      for (int k = 0; k < n; k++) P[k + 1] = P[k] + in.load[order[k]];
      const double avg = P[n] / N, delta = 0.5 * opt.sfcTol * avg;
      int movedB = 0;
      for (int j = 1; j < N; j++)
      {
        const double t = avg * j;
        // Window: positions whose prefix load is within delta of t.
        const int lo = (int)(std::lower_bound(P.begin(), P.end(), t - delta) - P.begin());
        const int hi = (int)(std::upper_bound(P.begin(), P.end(), t + delta) - P.begin()) - 1;
        int c = bounds[j];
        if (lo <= hi) c = std::min(std::max(c, lo), hi);
        else
        {
          // No position inside the window: the nearest to t.
          c = std::min(lo, n);
          if (c > 0 && t - P[c - 1] < P[c] - t) c--;
        }
        c = std::max(c, bounds[j - 1]);
        if (c != bounds[j]) movedB++;
        bounds[j] = c;
      }
      char buf[160];
      snprintf(buf, sizeof(buf), "%s%s%d of %d boundaries moved (window +-%.3g of the mean)", how.c_str(),
               how.empty() ? "" : "; ", movedB, N - 1, 0.5 * opt.sfcTol);
      how = buf;
    }
    newMap.assign(n, 0);
    for (int j = 0; j < N; j++)
      for (int k = bounds[j]; k < bounds[j + 1]; k++) newMap[order[k]] = owner[j];
    note = curveName(opt.sfcHilbert) + " order kept; " + how;
  }

private:
  // Take the chunks from the map when, along the curve, it is N runs on
  // distinct nodes.
  bool adopt(const std::vector<int>& map, int N)
  {
    std::vector<int> b, own;
    std::vector<char> seen(N, 0);
    for (int k = 0; k < (int)order.size(); k++)
    {
      const int q = map[order[k]];
      if (k == 0 || q != map[order[k - 1]])
      {
        if (seen[q]) return false;
        seen[q] = 1;
        b.push_back(k);
        own.push_back(q);
      }
    }
    if ((int)own.size() != N) return false;
    b.push_back((int)order.size());
    bounds = b;
    owner = own;
    adopted = true;
    return true;
  }

  SimOptions opt;
  std::string label;
  std::vector<int> order, bounds, owner;  // curve order; chunk j is order[bounds[j] .. bounds[j+1]) on owner[j]
  bool adopted = false;
};

}  // namespace

std::unique_ptr<SimStrategy> lbsimMakeSfc(const SimOptions& opt)
{
  return std::unique_ptr<SimStrategy>(new SfcStrategy(opt));
}
std::unique_ptr<SimStrategy> lbsimMakeSfcInc(const SimOptions& opt)
{
  return std::unique_ptr<SimStrategy>(new SfcIncStrategy(opt));
}
