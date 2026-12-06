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
// (default 4), and -expectmoves 1 fails the run if nothing moved. Each round
// prints the wall time at which its last element reported.
//
// Run with a migrating balancer: RotateLB moves every element each step; the
// central ones (GreedyRefineCentralGPULB, MetisLB) go through the memory
// contract's verifier and batches.
//
// -migrateme 1 moves without a balancer: each round every element calls
// migrateMe to the next PE. Main starts quiescence detection right after the
// round's broadcast; at quiescence the Probe group counts the elements present
// on each PE, and the run fails unless all of them are, since an element whose
// arrival is held in the admission check (+gpupool) is on no PE and quiescence
// must wait for it. Only then are the bytes checked. Needs 2 or more PEs.
//
// -leave MB fills each device, after the elements are built and before round
// 0, with a raw allocation outside the device pool until only MB megabytes are
// free, so that arrivals have to wait in the admission check for the memory
// departures free. The PEs take it one after another, so a PE that shares a
// device with an earlier one finds it filled and takes nothing. The ballast is
// kept until exit.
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
/*readonly*/ CProxy_Elem elemsProxy;
/*readonly*/ int nElems;
/*readonly*/ int elemKB;
/*readonly*/ int rounds;
/*readonly*/ int useMigrateMe;

class Main : public CBase_Main {
  CProxy_Ballast ballast;
  CProxy_Probe probe;
  int doneCount = 0, round = 0, bad = 0, moves = 0, expectMoves = 0, leaveMB = 0;
  double startTime = 0;

 public:
  Main(CkArgMsg* m) {
    nElems = 8;
    elemKB = 64;
    rounds = 4;
    useMigrateMe = 0;
    for (int i = 1; i + 1 < m->argc; i += 2) {
      if (!strcmp(m->argv[i], "-n")) nElems = atoi(m->argv[i + 1]);
      else if (!strcmp(m->argv[i], "-kb")) elemKB = atoi(m->argv[i + 1]);
      else if (!strcmp(m->argv[i], "-rounds")) rounds = atoi(m->argv[i + 1]);
      else if (!strcmp(m->argv[i], "-expectmoves")) expectMoves = atoi(m->argv[i + 1]);
      else if (!strcmp(m->argv[i], "-leave")) leaveMB = atoi(m->argv[i + 1]);
      else if (!strcmp(m->argv[i], "-migrateme")) useMigrateMe = atoi(m->argv[i + 1]);
    }
    delete m;
    if (useMigrateMe && CkNumPes() < 2)
      CkAbort("migmanifest: -migrateme needs 2 or more PEs; on 1 PE the next PE is the "
              "element's own, so nothing would move");
    startTime = CkWallTimer();
    CkPrintf("migmanifest: %d elements, %d KB + %d KB + 0 B of device state each, %d rounds, "
             "%d PEs, device pool %s\n",
             nElems, elemKB, elemKB / 2, rounds, CkNumPes(), hapiDevPoolOn() ? "on" : "off");
    if (useMigrateMe)
      CkPrintf("migmanifest: every element moves itself to the next PE each round; all must "
               "be present at quiescence\n");
    if (leaveMB > 0)
      CkPrintf("migmanifest: ballast leaves %d MB free on each device before round 0\n",
               leaveMB);
    mainProxy = thisProxy;
    elemsProxy = CProxy_Elem::ckNew(nElems);
    if (leaveMB > 0) ballast = CProxy_Ballast::ckNew();
    if (useMigrateMe) probe = CProxy_Probe::ckNew();
  }

  // Every element is constructed, its device buffers allocated.
  void built() {
    if (leaveMB > 0)
      ballast[0].fill(leaveMB);
    else
      startRound();
  }

  void ballastDone() { startRound(); }

  void startRound() {
    if (useMigrateMe) {
      elemsProxy.hop();
      CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
    } else {
      elemsProxy.iterate();
    }
  }

  void quiet() { probe.count(); }

  // The number of elements on all PEs at quiescence.
  void present(int n) {
    if (n != nElems) {
      CkPrintf("migmanifest: FAIL quiescence detected with %d of %d elements present\n", n,
               nElems);
      CkAbort("migmanifest: quiescence detected while an element was on no PE");
    }
    elemsProxy.verify();
  }

  void done(int ok, int moved) {
    bad += !ok;
    moves += moved;
    if (++doneCount < nElems) return;
    doneCount = 0;
    CkPrintf("migmanifest: round %d done at %.3f s\n", round, CkWallTimer() - startTime);
    if (++round < rounds) {
      startRound();
      return;
    }
    if (bad > 0)
      CkAbort("migmanifest: %d element-step(s) found wrong device bytes", bad);
    if (expectMoves && moves == 0)
      CkAbort("migmanifest: no element moved in %d rounds", rounds);
    if (useMigrateMe && moves != nElems * rounds)
      CkAbort("migmanifest: %d moves in %d rounds of -migrateme, expected %d", moves, rounds,
              nElems * rounds);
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
    if (na) hapiCheck(hapiMemset(d_a, pattern(0), na));
    if (nb) hapiCheck(hapiMemset(d_b, pattern(1), nb));
    hapiCheck(hapiDeviceSynchronize());
  }

  bool check() const {
    std::vector<unsigned char> h(na > nb ? na : nb);
    const unsigned char* bufs[2] = {d_a, d_b};
    const size_t sizes[2] = {na, nb};
    for (int w = 0; w < 2; w++) {
      if (sizes[w] == 0) continue;
      if (bufs[w] == nullptr) return false;
      hapiCheck(hapiMemcpy(h.data(), bufs[w], sizes[w], hapiMemcpyDeviceToHost));
      for (size_t i = 0; i < sizes[w]; i++)
        if (h[i] != pattern(w)) return false;
    }
    return d_z == nullptr;
  }

  // Checks the bytes where the element landed, then fills them for the next
  // step.
  void checkStep() {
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

 public:
  Elem() {
    usesAtSync = !useMigrateMe;
    na = (size_t)elemKB * 1024;
    nb = na / 2;
    if (na) hapiCheck(hapiMalloc((void**)&d_a, na));
    if (nb) hapiCheck(hapiMalloc((void**)&d_b, nb));
    lastPe = CkMyPe();
    fill();
    contribute(CkCallback(CkReductionTarget(Main, built), mainProxy));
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

  void ResumeFromSync() { checkStep(); }

  // -migrateme: migrateMe sends this element the request to move; it leaves
  // when that message runs.
  void hop() { migrateMe((CkMyPe() + 1) % CkNumPes()); }

  // -migrateme: after quiescence, with every element present.
  void verify() { checkStep(); }
};

// -leave: one branch per PE, called in PE order from PE 0. The ballast is the
// vendor's allocation (hapiMallocRaw), outside the device pool, never freed.
class Ballast : public CBase_Ballast {
  void* block = nullptr;

 public:
  Ballast() {}

  void fill(int leaveMB) {
    size_t freeBytes = 0, totalBytes = 0;
    hapiCheck(hapiMemGetInfo(&freeBytes, &totalBytes));
    const size_t leave = (size_t)leaveMB << 20;
    size_t take = 0;
    if (freeBytes > leave) {
      take = freeBytes - leave;
      const hapiError_t err = hapiMallocRaw(&block, take);
      if (err != hapiSuccess)
        CkAbort("migmanifest: PE %d could not allocate %zu MB of ballast (%zu MB free on its "
                "device, -leave %d): %s",
                CkMyPe(), take >> 20, freeBytes >> 20, leaveMB, hapiGetErrorString(err));
      hapiCheck(hapiMemGetInfo(&freeBytes, &totalBytes));
    }
    CkPrintf("migmanifest: PE %d ballast %zu MB, %zu MB left free on its device\n", CkMyPe(),
             take >> 20, freeBytes >> 20);
    if (CkMyPe() + 1 < CkNumPes())
      thisProxy[CkMyPe() + 1].fill(leaveMB);
    else
      mainProxy.ballastDone();
  }
};

// -migrateme: counts this PE's elements at quiescence. An element whose
// arrival is held is counted on no PE.
class Probe : public CBase_Probe {
 public:
  Probe() {}

  void count() {
    int n = (int)elemsProxy.numLocalElements();
    contribute(sizeof(int), &n, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, present), mainProxy));
  }
};

#include "migmanifest.def.h"
