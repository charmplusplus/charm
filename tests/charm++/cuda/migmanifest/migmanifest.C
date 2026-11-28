// Device migration test: the per-buffer manifest, the device bytes after
// every move, and the edges of pup_buffer_device.
//
// Every element holds three device buffers, pupped in this order:
//   d_a  pup_buffer_device, -kb KB (default 64)
//   d_b  PUPMode::DEVICE, half of that: the element allocates it before the
//        unpack, as that mode requires
//   d_z  pup_buffer_device, always empty and last: it must unpack as nullptr,
//        and freeing it must free nothing
// Each step every element fills its buffers with bytes that name the element
// and the step, and after the balancer has run it checks them where it
// landed. With -kb 0 every buffer is empty, so a move carries no device
// payload at all. -n sets the element count (default 8), -rounds the steps
// (default 4), and -expectmoves 1 fails the run if nothing moved.
//
// Run with a migrating balancer: RotateLB moves every element each step; the
// central ones (GreedyRefineCentralGPULB, MetisLB) go through the memory
// contract's verifier and batches.
//
// Injections, by hand; the run MUST abort with the message given:
//   MIGTEST_INJECT_MISMATCH=1  -> the unpack asks for a wrong size on d_a:
//                                 "Device pup direction mismatch"
//   MIGTEST_INJECT_MISSING=1   -> the unpack skips d_z: the consumed-count
//                                 mismatch ("...consumed only...")

#include "migmanifest.decl.h"
#include "hapi.h"
#include <cstdlib>
#include <cstring>
#include <vector>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ int nElems;
/*readonly*/ int elemKB;
/*readonly*/ int rounds;

class Main : public CBase_Main {
  CProxy_Elem elems;
  int doneCount = 0, round = 0, bad = 0, moves = 0, expectMoves = 0;

 public:
  Main(CkArgMsg* m) {
    nElems = 8;
    elemKB = 64;
    rounds = 4;
    for (int i = 1; i + 1 < m->argc; i += 2) {
      if (!strcmp(m->argv[i], "-n")) nElems = atoi(m->argv[i + 1]);
      else if (!strcmp(m->argv[i], "-kb")) elemKB = atoi(m->argv[i + 1]);
      else if (!strcmp(m->argv[i], "-rounds")) rounds = atoi(m->argv[i + 1]);
      else if (!strcmp(m->argv[i], "-expectmoves")) expectMoves = atoi(m->argv[i + 1]);
    }
    delete m;
    CkPrintf("migmanifest: %d elements, %d KB + %d KB + 0 B of device state each, %d rounds, "
             "%d PEs, device pool %s\n",
             nElems, elemKB, elemKB / 2, rounds, CkNumPes(), hapiDevPoolOn() ? "on" : "off");
    mainProxy = thisProxy;
    elems = CProxy_Elem::ckNew(nElems);
    elems.iterate();
  }

  void done(int ok, int moved) {
    bad += !ok;
    moves += moved;
    if (++doneCount < nElems) return;
    doneCount = 0;
    if (++round < rounds) {
      elems.iterate();
      return;
    }
    if (bad > 0)
      CkAbort("migmanifest: %d element-step(s) found wrong device bytes", bad);
    if (expectMoves && moves == 0)
      CkAbort("migmanifest: no element moved in %d rounds", rounds);
    CkPrintf("TEST PASSED (%d rounds, %d moves, device bytes intact)\n", rounds, moves);
    CkExit();
  }
};

class Elem : public CBase_Elem {
  unsigned char* d_a = nullptr;
  unsigned char* d_b = nullptr;
  unsigned char* d_z = nullptr;
  size_t na = 0, nb = 0;
  int step = 0;
  int lastPe = -1;

  unsigned char pattern(int which) const {
    return (unsigned char)(thisIndex * 31 + step * 7 + which * 3 + 1);
  }

  void fill() {
    if (na) hapiCheck(cudaMemset(d_a, pattern(0), na));
    if (nb) hapiCheck(cudaMemset(d_b, pattern(1), nb));
    hapiCheck(cudaDeviceSynchronize());
  }

  bool check() const {
    std::vector<unsigned char> h(na > nb ? na : nb);
    const unsigned char* bufs[2] = {d_a, d_b};
    const size_t sizes[2] = {na, nb};
    for (int w = 0; w < 2; w++) {
      if (sizes[w] == 0) continue;
      if (bufs[w] == nullptr) return false;
      hapiCheck(cudaMemcpy(h.data(), bufs[w], sizes[w], cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < sizes[w]; i++)
        if (h[i] != pattern(w)) return false;
    }
    return d_z == nullptr;
  }

 public:
  Elem() {
    usesAtSync = true;
    na = (size_t)elemKB * 1024;
    nb = na / 2;
    if (na) hapiCheck(hapiMalloc((void**)&d_a, na));
    if (nb) hapiCheck(hapiMalloc((void**)&d_b, nb));
    lastPe = CkMyPe();
    fill();
  }

  Elem(CkMigrateMessage* m) : CBase_Elem(m) {}

  ~Elem() {
    // Arena-interior after a migration under +gpupool, an ordinary allocation
    // otherwise: hapiFreeMigratable handles both, and nullptr.
    hapiFreeMigratable(d_a);
    hapiFreeMigratable(d_z);
    if (d_b) hapiCheck(hapiFree(d_b));
  }

  void pup(PUP::er& p) {
    static const bool injectMismatch = (getenv("MIGTEST_INJECT_MISMATCH") != NULL);
    static const bool injectMissing = (getenv("MIGTEST_INJECT_MISSING") != NULL);
    p | na;
    p | nb;
    p | step;
    p | lastPe;
    // The injections lie only on the unpack side, which is exactly the
    // direction mismatch the manifest exists to catch.
    if (p.isUnpacking() && injectMismatch && na > 256)
      p.pup_buffer_device(d_a, na - 256);
    else
      p.pup_buffer_device(d_a, na);
    if (p.isUnpacking() && nb) hapiCheck(hapiMalloc((void**)&d_b, nb));
    p(d_b, nb, PUP::PUPMode::DEVICE);
    if (!(p.isUnpacking() && injectMissing)) p.pup_buffer_device(d_z, (size_t)0);
    if (p.isUnpacking() && d_z != nullptr)
      CkAbort("migmanifest: element %d's empty buffer unpacked as %p, not nullptr",
              thisIndex, (void*)d_z);
  }

  void iterate() {
    // Deliberate load imbalance (element i carries ~(i+1) units of walltime)
    // so the central balancers produce real cross-PE migrations.
    const double until = CkWallTimer() + 0.0005 * (thisIndex + 1);
    while (CkWallTimer() < until) { }
    AtSync();
  }

  void ResumeFromSync() {
    const bool ok = check();
    if (!ok)
      CkPrintf("migmanifest: element %d on PE %d (from PE %d) has wrong device bytes at "
               "step %d\n", thisIndex, CkMyPe(), lastPe, step);
    const int moved = (CkMyPe() != lastPe);
    lastPe = CkMyPe();
    step++;
    fill();
    mainProxy.done(ok, moved);
  }
};

#include "migmanifest.def.h"
