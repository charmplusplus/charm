// Asynchronous single-source shortest paths on migratable chares, for
// shrink/expand without iteration boundaries.
//
// The graph's vertices are split into contiguous blocks, many per PE, each an
// array element that owns its vertices' out-edges (CSR) and distances.
// Relaxation is label-correcting: a block works through a local min-heap in
// bounded slices, applies improvements to its own vertices directly, and
// batches improvements for other blocks' vertices -- the batches live in the
// element, so they migrate with it. A block flushes every batch before it
// goes quiet, so a source is finished exactly when the system is quiescent:
// Main detects that with QD alone. Distance updates are min-updates, so the
// order they arrive in never matters, which is what a barrier-less rescale
// asks of an application.
//
// Sources run back to back until the time limit; a rescale lands in the
// middle of one at an arbitrary point. Every source is checked against a
// serial Dijkstra run on PE 0 at startup (reached count, distance sum, and a
// vertex-weighted hash of the distances).
//
// Destinations are half uniform, half skewed toward low vertex ids (the
// destination marginal of R-MAT), and out-degrees are heavy-tailed, so blocks
// carry uneven and shifting load.
//
// Usage: sssp <scale> <avg degree> <blocks> <seconds> [verify sources=4]
//             [batch=256] [slice=2048]
//   V = 2^scale vertices; a run cycles through the verify sources (or
//   picks fresh ones when verify sources is 0).

#include "pup_stl.h"
#include "sssp_types.h"
#include "sssp.decl.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <functional>
#include <queue>
#include <vector>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_Block blocks;
/*readonly*/ int scale;
/*readonly*/ int avgDegree;
/*readonly*/ int numBlocks;
/*readonly*/ int batchSize;
/*readonly*/ int sliceSize;
/*readonly*/ unsigned long long graphSeed;

static const long long INF = LLONG_MAX / 4;

// ---- deterministic graph ---------------------------------------------------
// Vertex v's out-edges are a pure function of (graphSeed, v), so every block
// generates its own and PE 0 can regenerate the whole graph for the check.

static inline unsigned long long splitmix(unsigned long long &x) {
  unsigned long long z = (x += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

static inline double unit(unsigned long long &s) {  // (0, 1]
  return ((splitmix(s) >> 11) + 1) * (1.0 / 9007199254740992.0);
}

static inline long long numVertices() { return 1LL << scale; }
static inline long long blockSize() {
  return (numVertices() + numBlocks - 1) / numBlocks;
}
static inline int ownerOf(long long v) { return (int)(v / blockSize()); }

template <class F>
static void forEachEdge(long long v, F f) {
  unsigned long long s = graphSeed ^ ((unsigned long long)v * 0xD6E8FEB86659FD93ULL);
  splitmix(s);
  // Mean of 0.5/sqrt(u) over (0,1] is 1, so the mean degree is avgDegree.
  long long deg = (long long)(avgDegree * 0.5 / std::sqrt(unit(s)));
  deg = std::min<long long>(deg, 64LL * avgDegree);
  for (long long i = 0; i < deg; i++) {
    long long dst;
    if (splitmix(s) & 1) {
      dst = (long long)(splitmix(s) & (unsigned long long)(numVertices() - 1));
    } else {
      dst = 0;  // each bit set with probability 0.24, as R-MAT's b + d
      for (int b = 0; b < scale; b++)
        if (unit(s) <= 0.24) dst |= 1LL << b;
    }
    const int w = 1 + (int)(splitmix(s) % 100);
    f(dst, w);
  }
}

struct Checksum {
  unsigned long long reached = 0, sum = 0, hash = 0;
  void add(long long v, long long d) {
    if (d >= INF) return;
    reached++;
    sum += (unsigned long long)d;
    unsigned long long x = (unsigned long long)v;
    hash += splitmix(x) * (unsigned long long)d;
  }
  bool operator==(const Checksum &o) const {
    return reached == o.reached && sum == o.sum && hash == o.hash;
  }
};

// ---- Main --------------------------------------------------------------------

class Main : public CBase_Main {
  double runSec = 60.0;
  double t0 = 0.0, runStart = 0.0;
  int epoch = -1;
  std::vector<long long> sources;
  std::vector<Checksum> expected;
  unsigned long long pickState = 0;

  long long sourceFor(int e) {
    if (!sources.empty()) return sources[e % sources.size()];
    return (long long)(splitmix(pickState) & (unsigned long long)(numVertices() - 1));
  }

  // Serial Dijkstra over the whole graph, regenerated here.
  void computeReference(int count) {
    const long long V = numVertices();
    std::vector<long long> off(V + 1, 0);
    std::vector<unsigned> dst;
    std::vector<unsigned short> wt;
    dst.reserve((size_t)V * avgDegree);
    wt.reserve((size_t)V * avgDegree);
    for (long long v = 0; v < V; v++) {
      forEachEdge(v, [&](long long d, int w) {
        dst.push_back((unsigned)d);
        wt.push_back((unsigned short)w);
      });
      off[v + 1] = (long long)dst.size();
    }
    CkPrintf("SSSP graph V=%lld E=%lld blocks=%d (%lld vertices each)\n", V,
             (long long)dst.size(), numBlocks, blockSize());
    unsigned long long s = graphSeed ^ 0x5555;
    std::vector<long long> dist(V);
    typedef std::pair<long long, long long> QE;
    for (int k = 0; k < count; k++) {
      long long src;
      do {  // a source with out-edges, so the run does real work
        src = (long long)(splitmix(s) & (unsigned long long)(V - 1));
      } while (off[src + 1] == off[src]);
      std::fill(dist.begin(), dist.end(), INF);
      std::priority_queue<QE, std::vector<QE>, std::greater<QE>> pq;
      dist[src] = 0;
      pq.push(QE(0, src));
      while (!pq.empty()) {
        QE top = pq.top();
        pq.pop();
        if (top.first > dist[top.second]) continue;
        for (long long i = off[top.second]; i < off[top.second + 1]; i++) {
          const long long nd = top.first + wt[i];
          if (nd < dist[dst[i]]) {
            dist[dst[i]] = nd;
            pq.push(QE(nd, dst[i]));
          }
        }
      }
      Checksum c;
      for (long long v = 0; v < V; v++) c.add(v, dist[v]);
      sources.push_back(src);
      expected.push_back(c);
      CkPrintf("SSSP reference source %lld: reached %llu\n", src, c.reached);
    }
  }

public:
  Main(CkArgMsg *m) {
    // Positional arguments end at the first '+' flag: Reconverse leaves
    // flags it does not parse (+nodeId, +numNodes) in argv.
    int argc = 1;
    while (argc < m->argc && m->argv[argc][0] != '+') argc++;
    if (argc < 5)
      CkAbort("usage: sssp <scale> <avg degree> <blocks> <seconds> "
              "[verify sources=4] [batch=256] [slice=2048]");
    scale = atoi(m->argv[1]);
    avgDegree = atoi(m->argv[2]);
    numBlocks = atoi(m->argv[3]);
    runSec = atof(m->argv[4]);
    const int verify = argc > 5 ? atoi(m->argv[5]) : 4;
    batchSize = argc > 6 ? atoi(m->argv[6]) : 256;
    sliceSize = argc > 7 ? atoi(m->argv[7]) : 2048;
    if (batchSize < 1 || sliceSize < 1) CkAbort("batch and slice must be >= 1");
    graphSeed = 0x2545F4914F6CDD1DULL;
    pickState = graphSeed ^ 0xAAAA;
    delete m;
    if (scale < 1 || scale > 30) CkAbort("scale must be in [1, 30]");
    mainProxy = thisProxy;

    if (verify > 0) computeReference(verify);
    blocks = CProxy_Block::ckNew(numBlocks);
    CkPrintf("SSSP start pes=%d batch=%d slice=%d\n", CkNumPes(), batchSize,
             sliceSize);
    t0 = CkWallTimer();
    next();
  }

  void next() {
    epoch++;
    runStart = CkWallTimer();
    blocks.startSource(epoch, sourceFor(epoch));
    CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }

  void quiet() { blocks.report(epoch); }

  void reported(CkReductionMsg *m) {
    const unsigned long long *r = (const unsigned long long *)m->getData();
    Checksum got;
    got.reached = r[0];
    got.sum = r[1];
    got.hash = r[2];
    const unsigned long long relax = r[3];
    delete m;
    const long long src = sourceFor(epoch);
    if (!expected.empty()) {
      const Checksum &want = expected[epoch % expected.size()];
      if (!(got == want)) {
        CkPrintf("SSSP FAIL run %d src=%lld: reached %llu/%llu sum %llu/%llu "
                 "hash %llx/%llx\n", epoch, src, got.reached, want.reached,
                 got.sum, want.sum, got.hash, want.hash);
        CkAbort("SSSP FAIL: distances differ from Dijkstra");
      }
    }
    const double now = CkWallTimer();
    CkPrintf("SSSP run %d src=%lld ok pes=%d ms=%.1f reached=%llu relax=%llu "
             "t=%.3f\n", epoch, src, CkNumPes(), (now - runStart) * 1e3,
             got.reached, relax, now - t0);
    if (now - t0 >= runSec) {
      CkPrintf("SSSP PASS runs=%d\n", epoch + 1);
      CkExit();
      return;
    }
    next();
  }
};

// ---- Block -------------------------------------------------------------------

class Block : public CBase_Block {
  typedef std::pair<long long, long long> QE;  // (distance, vertex)

  long long vbegin = 0, vend = 0;
  std::vector<long long> off;          // CSR over local vertices
  std::vector<unsigned> dst;
  std::vector<unsigned short> wt;
  std::vector<long long> dist;
  std::vector<QE> heap;                // min-heap via std::greater
  std::vector<std::vector<Update>> out;  // pending batch per destination block
  int epoch = -1;
  bool workQueued = false;
  unsigned long long relaxations = 0;

  void ensureEpoch(int e) {
    if (e <= epoch) return;
    epoch = e;
    std::fill(dist.begin(), dist.end(), INF);
    heap.clear();
    for (auto &b : out) b.clear();
    relaxations = 0;
  }

  bool improve(long long v, long long d) {
    long long &cur = dist[v - vbegin];
    if (d >= cur) return false;
    cur = d;
    heap.push_back(QE(d, v));
    std::push_heap(heap.begin(), heap.end(), std::greater<QE>());
    return true;
  }

  void scheduleWork() {
    if (workQueued) return;
    workQueued = true;
    thisProxy[thisIndex].work();
  }

  void flush(int b) {
    std::vector<Update> &q = out[b];
    if (q.empty()) return;
    thisProxy[b].updates(epoch, (int)q.size(), q.data());
    q.clear();
  }

public:
  Block() {
    vbegin = std::min(numVertices(), (long long)thisIndex * blockSize());
    vend = std::min(numVertices(), vbegin + blockSize());
    off.assign(vend - vbegin + 1, 0);
    for (long long v = vbegin; v < vend; v++) {
      forEachEdge(v, [&](long long d, int w) {
        dst.push_back((unsigned)d);
        wt.push_back((unsigned short)w);
      });
      off[v - vbegin + 1] = (long long)dst.size();
    }
    dist.assign(vend - vbegin, INF);
    out.resize(numBlocks);
  }

  Block(CkMigrateMessage *) {}

  void pup(PUP::er &p) {
    p | vbegin;
    p | vend;
    p | off;
    p | dst;
    p | wt;
    p | dist;
    p | heap;
    p | out;
    p | epoch;
    p | workQueued;
    p | relaxations;
  }

  void startSource(int e, long long src) {
    ensureEpoch(e);
    if (src >= vbegin && src < vend && improve(src, 0)) scheduleWork();
  }

  void updates(int e, int n, Update *u) {
    if (e < epoch) return;  // cannot happen: QD separates sources
    ensureEpoch(e);
    bool any = false;
    for (int i = 0; i < n; i++) any |= improve(u[i].v, u[i].d);
    if (any) scheduleWork();
  }

  // One bounded slice of relaxation; the rest is rescheduled behind whatever
  // else is queued, so a block never holds its PE for long.
  void work() {
    workQueued = false;
    int done = 0;
    while (!heap.empty() && done < sliceSize) {
      std::pop_heap(heap.begin(), heap.end(), std::greater<QE>());
      const QE top = heap.back();
      heap.pop_back();
      const long long u = top.second, d = top.first;
      if (d > dist[u - vbegin]) continue;  // superseded
      done++;
      for (long long i = off[u - vbegin]; i < off[u - vbegin + 1]; i++) {
        const long long v = dst[i], nd = d + wt[i];
        relaxations++;
        if (v >= vbegin && v < vend) {
          improve(v, nd);
        } else {
          const int b = ownerOf(v);
          out[b].push_back(Update{v, nd});
          if ((int)out[b].size() >= batchSize) flush(b);
        }
      }
    }
    if (!heap.empty()) {
      scheduleWork();
    } else {
      // Going quiet: nothing may stay buffered, or QD would fire with
      // updates still owed to other blocks.
      for (int b = 0; b < numBlocks; b++) flush(b);
    }
  }

  void report(int e) {
    Checksum c;
    if (e == epoch)
      for (long long v = vbegin; v < vend; v++) c.add(v, dist[v - vbegin]);
    unsigned long long r[4] = {c.reached, c.sum, c.hash,
                               e == epoch ? relaxations : 0ULL};
    contribute(sizeof(r), r, CkReduction::sum_ulong_long,
               CkCallback(CkIndex_Main::reported(NULL), mainProxy));
  }
};

#include "sssp.def.h"
