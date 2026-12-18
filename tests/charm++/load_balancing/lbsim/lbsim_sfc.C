// lbsim_sfc.C -- space-filling-curve partitioning, in the per-node form a
// distributed-memory code would run: a node sees only its own objects, and
// every exchange between nodes is counted in StratInfo::g.
//
// Objects are ordered by the Hilbert (or Morton) key of their centroid; the
// order is cut into N chunks of equal load. An object goes to the chunk that
// holds the midpoint of its load interval in the prefix sum along the curve:
// chunk floor((P + l/2) / mean), P the load before it.
//
//   sfc     from scratch every step, by a load-weighted sample sort: each node
//           computes its objects' keys (the bounding box by an allreduce) and
//           sorts them locally; s samples per node, weighted by load, are
//           gathered to one process, which broadcasts N-1 splitters; an
//           all-to-all sends (key, id, load) of each object to the node of
//           its bucket (the node that held chunk b after the previous step,
//           or node b), which sorts them; an exclusive scan over the bucket
//           loads gives every object its prefix; the chunk of each object
//           goes back to its owner in a second all-to-all. Chunk i goes to
//           node i (the curve's own numbering), or, with relabel, to the
//           current owner it overlaps most: the holders send (node, chunk,
//           bytes) for each pair with an overlap to one process, which
//           matches them greedily (lbsimRelabel) and broadcasts the N labels.
//   sfcinc  the chunks stay on their nodes and only the boundaries move. Each
//           node sums its load; an exclusive scan over the nodes in chunk
//           order gives each node the load before its chunk, and an allreduce
//           the total. Boundary k stays while its prefix is within
//           (tol/2) x mean of k x mean, else it moves to the edge of that
//           window. A node can evaluate every boundary that falls in its own
//           range from its scan value, its load and the total, so it decides
//           alone where each of its objects goes (possibly several chunks
//           away). With tol 0 this is the from-scratch split with the
//           numbering kept. At the first step the chunks are taken from the
//           current map when it is N runs along the curve (an SFC start);
//           otherwise the first step is an sfc split, relabelled.
//
// Keys: the curve runs over the axes along which the positions vary (3, 2 or
// 1), scaled into a cube of 2^21 cells per axis in 3-D, 2^31 in 2-D or 1-D (the
// same scale on every axis, the largest extent), so a 2^k lattice maps one
// point per level-k cell and the curve visits the lattice in its own order.
#include "lbsim_model.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <unordered_set>
#include <vector>

namespace {

// Skilling's transform (AIP Conf. Proc. 707, 2004): n coordinates of b bits
// to the transposed Hilbert index.
void axesToTranspose(uint32_t* X, int b, int n)
{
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

// Bits of X[0] .. X[n-1] interleaved from the most significant.
uint64_t interleave(const uint32_t* X, int b, int n)
{
  uint64_t key = 0;
  for (int j = b - 1; j >= 0; j--)
    for (int i = 0; i < n; i++) key = (key << 1) | ((X[i] >> j) & 1u);
  return key;
}

// Curve key of every object. The bounding box is the only global input.
std::vector<uint64_t> curveKeys(const SimModel& m, bool hilbert)
{
  std::vector<uint64_t> key(m.n, 0);
  const int d = m.posDim;
  if (d <= 0 || m.n == 0) return key;
  double lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0};
  for (int a = 0; a < d && a < 3; a++) lo[a] = hi[a] = m.pos[a];
  for (int i = 0; i < m.n; i++)
    for (int a = 0; a < d && a < 3; a++)
    {
      lo[a] = std::min(lo[a], m.pos[(size_t)i * d + a]);
      hi[a] = std::max(hi[a], m.pos[(size_t)i * d + a]);
    }
  double span = 0;
  int axes[3], n = 0;
  for (int a = 0; a < d && a < 3; a++)
  {
    span = std::max(span, hi[a] - lo[a]);
    if (hi[a] > lo[a]) axes[n++] = a;
  }
  if (n == 0) return key;
  const int bits = n == 3 ? 21 : 31;
  const double cells = (double)(1u << bits);
  for (int i = 0; i < m.n; i++)
  {
    uint32_t X[3] = {0, 0, 0};
    for (int c = 0; c < n; c++)
    {
      const double q = (m.pos[(size_t)i * d + axes[c]] - lo[axes[c]]) / span * cells;
      X[c] = (uint32_t)std::min(cells - 1, std::max(0.0, std::floor(q)));
    }
    if (hilbert && n > 1) axesToTranspose(X, bits, n);
    key[i] = interleave(X, bits, n);
  }
  return key;
}

// Objects are ordered by (key, index): the index breaks ties between equal keys.
struct ByKey
{
  const std::vector<uint64_t>& key;
  bool operator()(int a, int b) const { return key[a] != key[b] ? key[a] < key[b] : a < b; }
};

int midpointChunk(double before, double l, double avg, int nodes)
{
  const int c = avg > 0 ? (int)std::floor((before + 0.5 * l) / avg) : 0;
  return std::min(std::max(c, 0), nodes - 1);
}

// Byte sizes in the exchange model.
const double kKeyIdLoad = 24;  // key, object id, load
const double kIdChunk = 12;    // object id, chunk
const double kSample = 24;     // key, object id, weight
const double kSplitter = 16;   // key, object id
const double kPair = 16;       // node, chunk, bytes (relabel summary)

void addOp(GlobalOps& g, const char* w)
{
  if (!g.what.empty()) g.what += "; ";
  g.what += w;
}

// The from-scratch split by load-weighted sample sort. Returns each object's
// chunk; counts the exchanges in g.
// bucketNode[b]: the node that sorts bucket b (empty: node b).
std::vector<int> sampleSortSplit(const SimModel& m, const std::vector<double>& load, const std::vector<int>& map,
                                 int N, const std::vector<uint64_t>& key, int s, GlobalOps& g,
                                 const std::vector<int>& bucketNode = std::vector<int>())
{
  const int n = m.n;
  const ByKey less{key};
  g.allreduces++;
  addOp(g, "allreduce: bounding box and total load");
  // Local sort on every node.
  std::vector<std::vector<int>> local(N);
  for (int o = 0; o < n; o++) local[map[o]].push_back(o);
  double T = 0;
  for (int q = 0; q < N; q++)
  {
    std::sort(local[q].begin(), local[q].end(), less);
    for (int o : local[q]) T += load[o];
  }
  // s samples per node at its local load quantiles, each weighing Lq / s.
  struct Sample { int o; double w; };
  std::vector<Sample> samples;
  samples.reserve((size_t)N * s);
  for (int q = 0; q < N; q++)
  {
    double Lq = 0;
    for (int o : local[q]) Lq += load[o];
    if (local[q].empty() || Lq <= 0) continue;
    double cum = 0;
    size_t k = 0;
    for (int i = 0; i < s; i++)
    {
      const double t = (i + 0.5) / s * Lq;
      while (k + 1 < local[q].size() && cum + load[local[q][k]] < t) cum += load[local[q][k++]];
      samples.push_back(Sample{local[q][k], Lq / s});
    }
  }
  g.gathers++;
  g.gatherBytes += samples.size() * kSample;
  addOp(g, "gather: load-weighted samples");
  // One process sorts the samples and picks N-1 splitters at the load quantiles.
  std::sort(samples.begin(), samples.end(), [&](const Sample& a, const Sample& b) { return less(a.o, b.o); });
  std::vector<int> split;  // splitter objects; bucket b holds objects after split[b-1], up to split[b]
  {
    double cum = 0;
    size_t k = 0;
    for (int j = 1; j < N; j++)
    {
      const double t = T * j / N;
      while (k < samples.size() && cum + samples[k].w < t) cum += samples[k++].w;
      split.push_back(k < samples.size() ? samples[k].o : samples.back().o);
    }
  }
  g.bcasts++;
  g.bcastBytes += split.size() * kSplitter;
  addOp(g, "broadcast: N-1 splitters");
  // All-to-all: each object's (key, id, load) to the node of its bucket.
  std::vector<std::vector<int>> bucket(N);
  std::vector<int> bucketOf(n);
  for (int q = 0; q < N; q++)
    for (int o : local[q])
    {
      const int b = (int)(std::lower_bound(split.begin(), split.end(), o, less) - split.begin());
      bucketOf[o] = bucketNode.empty() ? b : bucketNode[b];
      bucket[b].push_back(o);
      if (bucketOf[o] != q) g.alltoallBytes += kKeyIdLoad;
    }
  g.alltoalls++;
  addOp(g, "all-to-all: (key, id, load) to the bucket's node");
  // Each bucket node sorts what it received; an exclusive scan over the bucket
  // loads gives each object its prefix.
  std::vector<double> Lb(N, 0.0);
  for (int b = 0; b < N; b++)
  {
    std::sort(bucket[b].begin(), bucket[b].end(), less);
    for (int o : bucket[b]) Lb[b] += load[o];
  }
  g.scans++;
  addOp(g, "scan: bucket loads");
  std::vector<int> chunk(n);
  const double avg = T / N;
  double S = 0;
  for (int b = 0; b < N; b++)
  {
    double cum = S;
    for (int o : bucket[b])
    {
      chunk[o] = midpointChunk(cum, load[o], avg, N);
      cum += load[o];
    }
    S += Lb[b];
  }
  // All-to-all: each object's chunk back to its current owner.
  for (int o = 0; o < n; o++)
    if (bucketOf[o] != map[o]) g.alltoallBytes += kIdChunk;
  g.alltoalls++;
  addOp(g, "all-to-all: chunk of each object back to its owner");
  return chunk;
}

// Relabelling from the sparse summary of who holds how much of each chunk.
std::vector<int> relabelFromSummary(const SimModel& m, const std::vector<int>& map, const std::vector<int>& chunk,
                                    int N, GlobalOps& g)
{
  std::unordered_set<uint64_t> pairs;
  for (int o = 0; o < m.n; o++) pairs.insert((uint64_t)map[o] * N + chunk[o]);
  g.gathers++;
  g.gatherBytes += pairs.size() * kPair;
  g.bcasts++;
  g.bcastBytes += 4.0 * N;
  addOp(g, "gather: (node, chunk, bytes) overlap pairs; broadcast: N labels");
  return lbsimRelabel(m, map, chunk, N);
}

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
    info.g = GlobalOps();
    const std::vector<uint64_t> key = curveKeys(in.model, opt.sfcHilbert);
    const std::vector<int> chunk =
        sampleSortSplit(in.model, in.load, map, in.nodes, key, opt.sfcSamples, info.g, nodeOfChunk);
    newMap = opt.sfcRelabel ? relabelFromSummary(in.model, map, chunk, in.nodes, info.g) : chunk;
    if (opt.sfcRelabel)
    {
      // Every node knows the broadcast labels: bucket b goes to chunk b's node next step.
      nodeOfChunk.assign(in.nodes, -1);
      for (int o = 0; o < in.model.n; o++) nodeOfChunk[chunk[o]] = newMap[o];
      if (std::find(nodeOfChunk.begin(), nodeOfChunk.end(), -1) != nodeOfChunk.end()) nodeOfChunk.clear();
    }
    char buf[256];
    snprintf(buf, sizeof(buf), "%s order, sample sort (%d samples per node), equal-load chunks%s; all-to-all %.3g B,"
             " gathered %.3g B", curveName(opt.sfcHilbert).c_str(), opt.sfcSamples,
             opt.sfcRelabel ? ", relabelled to the current owners" : ", chunk i to node i", info.g.alltoallBytes,
             info.g.gatherBytes);
    note = buf;
  }

private:
  SimOptions opt;
  std::string label;
  std::vector<int> nodeOfChunk;  // relabel: the node of each chunk after the previous step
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
    info.g = GlobalOps();
    std::string how;
    if (key.empty())
    {
      // Keys are computed once and travel with the objects.
      key = curveKeys(m, opt.sfcHilbert);
      info.g.allreduces++;
      addOp(info.g, "allreduce: bounding box (first step)");
    }
    if (owner.empty() && !adopt(map, N))
    {
      // Not N runs along the curve: one from-scratch split, relabelled.
      const std::vector<int> chunk = sampleSortSplit(m, in.load, map, N, key, opt.sfcSamples, info.g);
      newMap = relabelFromSummary(m, map, chunk, N, info.g);
      owner.assign(N, -1);
      std::vector<char> used(N, 0);
      for (int o = 0; o < n; o++)
        if (owner[chunk[o]] < 0)
        {
          owner[chunk[o]] = newMap[o];
          used[newMap[o]] = 1;
        }
      int spare = 0;
      for (int c = 0; c < N; c++)
        if (owner[c] < 0)
        {
          while (used[spare]) spare++;
          owner[c] = spare;
          used[spare] = 1;
        }
      note = curveName(opt.sfcHilbert) + " order; first step: split from scratch (map not contiguous along the"
             " curve), relabelled";
      return;
    }
    if (adopted) how = "chunks taken from the current map; ";
    adopted = false;
    // Every node: its objects in curve order and its load.
    std::vector<int> chunkOf(N, -1);
    for (int c = 0; c < N; c++) chunkOf[owner[c]] = c;
    std::vector<std::vector<int>> local(N);
    for (int o = 0; o < n; o++) local[map[o]].push_back(o);
    std::vector<double> L(N, 0.0);  // by chunk
    const ByKey less{key};
    for (int q = 0; q < N; q++)
    {
      std::sort(local[q].begin(), local[q].end(), less);
      for (int o : local[q]) L[chunkOf[q]] += in.load[o];
    }
    // Exclusive scan over the chunks in curve order; allreduce of the total.
    std::vector<double> S(N, 0.0);
    for (int c = 1; c < N; c++) S[c] = S[c - 1] + L[c - 1];
    const double T = S[N - 1] + L[N - 1];
    info.g.scans++;
    info.g.allreduces++;
    addOp(info.g, "scan: node loads in chunk order; allreduce: total load");
    const double avg = T / N, delta = 0.5 * opt.sfcTol * avg;
    // Each node decides alone where its objects go. For a prefix x in node c's
    // range [S_c, E_c), boundary k (1..N-1) is at or below x when
    //   k < c:      k*avg - delta <= x
    //   k = c:      clamp(S_c, c*avg -+ delta) <= x
    //   k = c + 1:  clamp(E_c, (c+1)*avg -+ delta) <= x
    //   k > c + 1:  k*avg + delta <= x
    // (a boundary of another node's chunk can fall in this range only at the
    // edge of its window), and the object goes to the chunk numbered by the
    // boundaries at or below its midpoint.
    newMap.assign(n, 0);
    long hopSum = 0;
    int moved = 0, hopMax = 0;
    for (int q = 0; q < N; q++)
    {
      const int c = chunkOf[q];
      const double Sc = S[c], Ec = S[c] + L[c];
      auto clampTo = [&](double x, int k) { return std::min(std::max(x, k * avg - delta), k * avg + delta); };
      const double Bc = c > 0 ? clampTo(Sc, c) : 0.0;
      const double Bc1 = c + 1 < N ? clampTo(Ec, c + 1) : T;
      double cum = Sc;
      for (int o : local[q])
      {
        const double x = cum + 0.5 * in.load[o];
        cum += in.load[o];
        int dest = 0;
        if (c > 1) dest += std::min(c - 1, std::max(0, (int)std::floor((x + delta) / avg)));
        if (c > 0 && Bc <= x) dest++;
        if (c + 1 < N && Bc1 <= x) dest++;
        if (c + 2 <= N - 1) dest += std::max(0, std::min(N - 1, (int)std::floor((x - delta) / avg)) - (c + 1));
        dest = std::min(std::max(dest, 0), N - 1);
        newMap[o] = owner[dest];
        if (dest != c)
        {
          moved++;
          hopSum += std::abs(dest - c);
          hopMax = std::max(hopMax, std::abs(dest - c));
        }
      }
    }
    info.chunkHopMean = moved ? (double)hopSum / moved : 0.0;
    info.chunkHopMax = hopMax;
    char buf[200];
    snprintf(buf, sizeof(buf), "%s%d objects leave their chunk, %.2f chunks along the curve on average (max %d);"
             " window +-%.3g of the mean", how.c_str(), moved, info.chunkHopMean, hopMax, 0.5 * opt.sfcTol);
    note = curveName(opt.sfcHilbert) + " order kept; " + buf;
  }

private:
  // Take the chunks from the map when, along the curve, it is N runs on
  // distinct nodes. (Simulator bookkeeping: a code that started from an SFC
  // split knows its chunk numbers.)
  bool adopt(const std::vector<int>& map, int N)
  {
    std::vector<int> order(map.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), ByKey{key});
    std::vector<int> own;
    std::vector<char> seen(N, 0);
    for (size_t k = 0; k < order.size(); k++)
    {
      const int q = map[order[k]];
      if (k == 0 || q != map[order[k - 1]])
      {
        if (seen[q]) return false;
        seen[q] = 1;
        own.push_back(q);
      }
    }
    if ((int)own.size() != N) return false;
    owner = own;
    adopted = true;
    return true;
  }

  SimOptions opt;
  std::string label;
  std::vector<uint64_t> key;
  std::vector<int> owner;  // owner[c]: the node of chunk c
  bool adopted = false;
};

}  // namespace

uint64_t lbsimHilbertIndex(const uint32_t* X, int b, int n)
{
  uint32_t Y[3] = {0, 0, 0};
  for (int i = 0; i < n && i < 3; i++) Y[i] = X[i];
  if (n > 1 && b > 0) axesToTranspose(Y, b, n);
  return interleave(Y, b, n);
}

std::vector<int> lbsimSfcOrder(const SimModel& m, bool hilbert)
{
  const std::vector<uint64_t> key = curveKeys(m, hilbert);
  std::vector<int> order(m.n);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), ByKey{key});
  return order;
}

std::vector<int> lbsimSfcPartition(const SimModel& m, const std::vector<double>& load, int nodes, bool hilbert)
{
  const std::vector<int> order = lbsimSfcOrder(m, hilbert);
  double T = 0;
  for (int o : order) T += load[o];
  std::vector<int> map(m.n, 0);
  double cum = 0;
  for (int o : order)
  {
    map[o] = midpointChunk(cum, load[o], T / nodes, nodes);
    cum += load[o];
  }
  return map;
}

std::unique_ptr<SimStrategy> lbsimMakeSfc(const SimOptions& opt)
{
  return std::unique_ptr<SimStrategy>(new SfcStrategy(opt));
}
std::unique_ptr<SimStrategy> lbsimMakeSfcInc(const SimOptions& opt)
{
  return std::unique_ptr<SimStrategy>(new SfcIncStrategy(opt));
}
