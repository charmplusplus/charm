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
#include "sssp_common.h"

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
