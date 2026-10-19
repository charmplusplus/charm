// GPU version of the asynchronous SSSP in ../sssp-rescale, for shrink/expand
// without iteration boundaries on GPU-resident state.
//
// Main, the graph, and the Dijkstra check are shared (sssp_common.h, same
// sssp.ci), so the two versions solve the identical graph and are checked the
// same way. Here each block keeps its CSR, distances, and frontier in device
// memory. One work() call applies the updates received since the last call,
// runs up to kRoundsPerSlice frontier-relaxation rounds on the GPU, and sends
// each round's improvements for other blocks' vertices as batches. Every GPU
// call is synchronous (sssp_gpu.h), so no GPU work is in flight between entry
// methods, and a block's device state migrates with it through PUP's device
// mode. A source finishes when the system is quiescent, detected by QD alone.
//
// Usage: same as ../sssp-rescale/sssp.C (the slice argument is unused here).

#include "pup_stl.h"
#include "sssp_types.h"
#include "sssp.decl.h"
#include "sssp_common.h"
#include "sssp_gpu.h"

static const int kRoundsPerSlice = 4;

class Block : public CBase_Block {
  long long vbegin = 0, vend = 0;
  GpuBlock g;
  int front = 0;                // frontier entries on the device
  std::vector<Update> staged;   // received since the last work()
  int epoch = -1;
  bool workQueued = false;
  unsigned long long relaxations = 0;

  // Scratch, rebuilt after migration rather than carried.
  std::vector<Update> outHost;
  std::vector<std::vector<Update>> batches;

  void ensureEpoch(int e) {
    if (e <= epoch) return;
    epoch = e;
    gpuResetDist(g);
    front = 0;
    staged.clear();
    relaxations = 0;
  }

  void scheduleWork() {
    if (workQueued) return;
    workQueued = true;
    thisProxy[thisIndex].work();
  }

  void setupScratch() {
    outHost.resize(g.edges > 0 ? g.edges : 1);
    batches.assign(numBlocks, std::vector<Update>());
  }

public:
  Block() {
    vbegin = std::min(numVertices(), (long long)thisIndex * blockSize());
    vend = std::min(numVertices(), vbegin + blockSize());
    std::vector<long long> off(vend - vbegin + 1, 0);
    std::vector<unsigned> dst;
    std::vector<unsigned short> wt;
    for (long long v = vbegin; v < vend; v++) {
      forEachEdge(v, [&](long long d, int w) {
        dst.push_back((unsigned)d);
        wt.push_back((unsigned short)w);
      });
      off[v - vbegin + 1] = (long long)dst.size();
    }
    g.n = vend - vbegin;
    g.edges = (long long)dst.size();
    gpuAlloc(g);
    gpuUploadGraph(g, off.data(), dst.data(), wt.data());
    gpuResetDist(g);
    setupScratch();
  }

  Block(CkMigrateMessage *) {}

  ~Block() { gpuFree(g); }

  void pup(PUP::er &p) {
    p | vbegin;
    p | vend;
    p | g.n;
    p | g.edges;
    p | front;
    p | staged;
    p | epoch;
    p | workQueued;
    p | relaxations;
    if (p.isUnpacking()) {
      gpuAlloc(g);
      setupScratch();
    }
    // Device state travels through the host: PUP copies it out of device
    // memory when packing and into the fresh allocation when unpacking.
    p(g.off, (size_t)(g.n + 1), PUP::PUPMode::DEVICE);
    p(g.dst, (size_t)g.edges, PUP::PUPMode::DEVICE);
    p(g.wt, (size_t)g.edges, PUP::PUPMode::DEVICE);
    p(g.dist, (size_t)g.n, PUP::PUPMode::DEVICE);
    p(g.front, (size_t)g.n, PUP::PUPMode::DEVICE);
    p(g.flag, (size_t)g.n, PUP::PUPMode::DEVICE);
  }

  void startSource(int e, long long src) {
    ensureEpoch(e);
    if (src >= vbegin && src < vend) {
      staged.push_back(Update{src, 0});
      scheduleWork();
    }
  }

  void updates(int e, int n, Update *u) {
    if (e < epoch) return;  // cannot happen: QD separates sources
    ensureEpoch(e);
    staged.insert(staged.end(), u, u + n);
    scheduleWork();
  }

  void work() {
    workQueued = false;
    if (!staged.empty()) {
      front = gpuApply(g, staged.data(), (long long)staged.size(), vbegin, front);
      staged.clear();
    }
    for (int r = 0; r < kRoundsPerSlice && front > 0; r++) {
      long long nOut = 0;
      front = gpuRelaxRound(g, front, vbegin, vend, outHost.data(), &nOut,
                            &relaxations);
      for (long long k = 0; k < nOut; k++)
        batches[ownerOf(outHost[k].v)].push_back(outHost[k]);
      for (int b = 0; b < numBlocks; b++) {
        if (batches[b].empty()) continue;
        thisProxy[b].updates(epoch, (int)batches[b].size(), batches[b].data());
        batches[b].clear();
      }
    }
    // Anything still on the frontier gets another slice, behind whatever
    // else is queued; nothing is left buffered for other blocks.
    if (front > 0) scheduleWork();
  }

  void report(int e) {
    Checksum c;
    if (e == epoch) {
      std::vector<long long> d(g.n);
      gpuGetDist(g, d.data());
      for (long long v = vbegin; v < vend; v++) c.add(v, d[v - vbegin]);
    }
    unsigned long long r[4] = {c.reached, c.sum, c.hash,
                               e == epoch ? relaxations : 0ULL};
    contribute(sizeof(r), r, CkReduction::sum_ulong_long,
               CkCallback(CkIndex_Main::reported(NULL), mainProxy));
  }
};

#include "sssp.def.h"
