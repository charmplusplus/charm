/* region_device: regions of device memory (CkMem::Device), and puts and gets
 * with a stream, under reconverse's mock device operations
 * (CkPersistentUseMockDeviceForTest: device memory is host memory on two
 * devices, and a copy lands one scheduler iteration after it is issued). In a
 * CUDA or HIP build the native operations are installed instead, and the test
 * prints "skipped" and exits.
 *
 * Element i of E is on PE i. Element 0 owns two device regions with a piece
 * per element: A, of memory it allocates on device 0 (CkRegion(buf, bytes,
 * CkMem::Device, 0)), and B, from CkRegion::alloc on device 1. Each has a
 * counter of nElems whose action takes the round. Every element, element 0
 * included, is an origin of both, so origins are on the owner's PE, on other
 * PEs of its process and, with 2 processes, in the other process. Each PE's
 * mock current device is its rank modulo 2.
 *
 * Round r (1 .. rounds), at each origin:
 *   - a CkGet of its pieces of round r-1 (from round 2 on): A into device
 *     memory with a stream and .local, B into host memory with a stream and
 *     .done; every byte checked once both completed;
 *   - a CkPut into its piece of A from device memory, with .local, with a
 *     stream in odd rounds and without (the default stream) in even ones;
 *   - a CkPut into its piece of B from host memory, with .done, with a
 *     stream in even rounds and without in odd ones.
 * An origin changes its sources only after its .local and .done of the
 * previous round. The owner's actions check every byte of the round in both
 * regions, re-arm, and start the next round (go). After the last round each
 * origin reads it back, then the owner destroys both regions and counters,
 * and the run ends at quiescence (the QD counts of device copies balance).
 *
 * The path between processes (argument expect=): each origin in another
 * process than the owner's reports, after its first puts, the IPC mappings
 * its process holds and whether puts there are staged
 * (CmiRegionPutMessageMaxBytes() == SIZE_MAX):
 *   expect=ipc      two mappings (one per region), not staged (+ipc)
 *   expect=network  no mapping, not staged
 *   expect=staged   no mapping, staged (+nordma)
 * and at least one such origin must report. procs=N checks the process count.
 * The Makefile also checks reconverse's +region_verbose line for the path.
 *
 * -step (at least 2 PEs; run with +balancer RotateLB): after round 2 the
 * owner re-arms B's counter, not A's, and every element calls AtSync; each
 * element migrates to the next PE. B was made with SkipDeadContents and its
 * contents are dead, so its migration skips them (the pack's count, read in
 * the owner's pup, must be 1); B is allocated again on device 1. A is user
 * memory whose contents are live (a fired round not re-armed): the owner's
 * pup carries them as bytes (mock device memory is host memory), allocates a
 * new buffer on its new PE's device and reopens A there, which takes the
 * device from the buffer. At ResumeFromSync the owner checks A's round 2,
 * re-arms and goes on; round 3's gets check A only.
 *
 * Usage: region_device [-r rounds] [-step] [expect=...] [procs=N]
 */
#include "region_device.decl.h"
#include "ckpersistent-impl.h"  // CkPersistentUseMockDeviceForTest, CkPersistentMigrationCountsHere
#include <cstdint>
#include <cstring>
#include <vector>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_E eProxy;
/*readonly*/ int nElems;
/*readonly*/ int rounds;
/*readonly*/ int stepRound;  // 0: no step

static const size_t SA = 4096;  // A's piece
static const size_t SB = 1000;  // B's piece

void useMockDevice() {
#if !CMK_GPU
  CkPersistentUseMockDeviceForTest();
#endif
}
void setMockDevice() {
#if !CMK_GPU
  CmiDeviceOpsMockSetDevice(CkMyRank() % 2);
#endif
}

static const CmiDeviceOps* ops() { return CmiDeviceOpsMock(); }
static int myDev() { return CkMyRank() % 2; }
static void* devAlloc(size_t n, int dev) {
  void* p = ops()->allocDevice(n, dev);
  if (p == nullptr) CkAbort("region_device: no device memory (%zu bytes on device %d)\n", n, dev);
  return p;
}
static uint8_t pat(int region, int r, int i, size_t k) { return (uint8_t)(region * 101 + r * 31 + i * 7 + k); }
static void fill(void* p, size_t n, int region, int r, int i) {
  for (size_t k = 0; k < n; k++) ((uint8_t*)p)[k] = pat(region, r, i, k);
}
// mock device memory is host memory: read directly
static void check(const void* p, size_t n, int region, int r, int i, const char* where) {
  for (size_t k = 0; k < n; k++)
    if (((const uint8_t*)p)[k] != pat(region, r, i, k))
      CkAbort("region_device: %s: region %c, round %d, piece %d, byte %zu is %u, expected %u\n", where,
              region ? 'B' : 'A', r, i, k, ((const uint8_t*)p)[k], pat(region, r, i, k));
}
static void watchdog(void*, double) {
  fflush(stdout);
  CkAbort("region_device: did not finish in 60 s\n");
}

enum Expect { ANY, IPC, NETWORK, STAGED };
static int expectPath = ANY;  // on PE 0 only (Main)

class Main : public CBase_Main {
  int procs = 0, reports = 0, origins = 0;

public:
  Main(CkArgMsg* m) {
    rounds = 4;
    stepRound = 0;
    bool step = false;
    for (int k = 1; k < m->argc; k++) {
      const char* a = m->argv[k];
      if (!strcmp(a, "-r") && k + 1 < m->argc) rounds = atoi(m->argv[++k]);
      else if (!strcmp(a, "-step")) step = true;
      else if (!strcmp(a, "expect=ipc")) expectPath = IPC;
      else if (!strcmp(a, "expect=network")) expectPath = NETWORK;
      else if (!strcmp(a, "expect=staged")) expectPath = STAGED;
      else if (!strncmp(a, "procs=", 6)) procs = atoi(a + 6);
      else CkAbort("region_device: unknown argument %s\n", a);
    }
    delete m;
#if CMK_GPU
    CkPrintf("region_device: skipped: a CUDA or HIP build installs the native device operations, not the mock "
             "this test runs under\n");
    CkExit();
    return;
#endif
    if (procs > 0 && CkNumNodes() != procs)
      CkAbort("region_device: %d processes, expected %d\n", CkNumNodes(), procs);
    if (step && CkNumPes() < 2) CkAbort("region_device: -step needs 2 PEs\n");
    if (step && rounds < 3) rounds = 3;
    if (step) stepRound = 2;
    CkPrintf("region_device: %d processes, %d PEs, %d rounds%s\n", CkNumNodes(), CkNumPes(), rounds,
             step ? ", a migration after round 2" : "");
    mainProxy = thisProxy;
    nElems = CkNumPes();
    eProxy = CProxy_E::ckNew();
    for (int i = 0; i < nElems; i++) eProxy[i].insert(i);
    eProxy.doneInserting();
    eProxy[0].setup();
    CcdCallFnAfter(watchdog, nullptr, 60000.0);
  }
  // an origin in another process than the owner's, after its first puts
  void path(int pe, int mappings, int staged) {
    reports++;
    const bool ok = expectPath == ANY || (expectPath == IPC && mappings == 2 && !staged) ||
                    (expectPath == NETWORK && mappings == 0 && !staged) ||
                    (expectPath == STAGED && mappings == 0 && staged);
    if (!ok)
      CkAbort("region_device: PE %d: %d IPC mappings, staged %d, not the expected path\n", pe, mappings, staged);
  }
  void originDone(int) {
    if (++origins == nElems) eProxy[0].teardown();
  }
  void ownerDone(int skipped) {
    if (stepRound > 0 && skipped != 1)
      CkAbort("region_device: the migration skipped %d dead regions, expected 1\n", skipped);
    if (expectPath != ANY && CkNumNodes() > 1 && reports == 0)
      CkAbort("region_device: no origin in another process reported its path\n");
    CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }
  void quiet() {
    CkPrintf("region_device: PASS (%d origins in other processes reported the path)\n", reports);
    CkExit();
  }
};

class E : public CBase_E {
  // origin
  CkTarget tA, tB;
  CkCounter pl, gl;  // .local of the A put and of the A get
  void* srcA = nullptr;
  void* dstA = nullptr;
  std::vector<uint8_t> srcB, dstB;
  char strm = 0;  // a mock stream: any pointer
  int goRound = 0, phase = 0, pending = 0;
  bool originReady = false;
  // owner (element 0)
  CkRegion regA, regB;
  CkCounter cA, cB;
  void* abuf = nullptr;
  int firedA = 0, firedB = 0, ownerRound = 0, destroys = 0, skipped = 0, liveA = 1;
  uint64_t skipBase = 0;
  bool ownerReady = false;

  CkCallback cb(int ep) const { return CkCallback(ep, thisProxy[thisIndex]); }
  static int roundOf(CkDataMsg* m) {
    uint32_t r;
    memcpy(&r, m->getData(), sizeof(r));
    delete m;
    return (int)r;
  }
  void allocOrigin() {
    srcA = devAlloc(SA, myDev());
    dstA = devAlloc(SA, myDev());
  }

public:
  E() : srcB(SB), dstB(SB) {
    usesAtSync = true;
    allocOrigin();
    pl = CkCounter(1, cb(CkIndex_E::putLocal(NULL)), CkCounter::AutoRearm);
    gl = CkCounter(1, cb(CkIndex_E::getLocal(NULL)), CkCounter::AutoRearm);
  }
  E(CkMigrateMessage* m) : CBase_E(m) {}
  ~E() {
    if (srcA) ops()->freeDevice(srcA);
    if (dstA) ops()->freeDevice(dstA);
    if (abuf) ops()->freeDevice(abuf);
  }
  void pup(PUP::er& p) {
    if (p.isPacking() && thisIndex == 0)
      skipped = (int)(CkPersistentMigrationCountsHere().contentsSkipped - skipBase);
    p | tA;
    p | tB;
    p | pl;
    p | gl;
    p | srcB;
    p | dstB;
    p | goRound;
    p | phase;
    p | pending;
    p | regA;
    p | regB;
    p | cA;
    p | cB;
    p | firedA;
    p | firedB;
    p | ownerRound;
    p | destroys;
    p | skipped;
    if (p.isUnpacking()) allocOrigin();  // new sources and destinations on this PE's device
    int owner = abuf != nullptr;
    p | owner;
    if (!owner) return;
    // A, the owner's own device memory: its contents travel when live
    const size_t n = (size_t)nElems * SA;
    if (p.isUnpacking()) abuf = devAlloc(n, myDev());
    int live = p.isUnpacking() ? 1 : regA.contentsLive();
    p | live;
    liveA = live;
    if (live) p((char*)abuf, n);  // mock device memory is host memory
    if (p.isUnpacking()) regA.reopen(abuf);
  }
  void ckAboutToMigrate() {
    ArrayElement::ckAboutToMigrate();
    skipBase = CkPersistentMigrationCountsHere().contentsSkipped;
  }

  // owner
  void setup() {
    abuf = devAlloc((size_t)nElems * SA, 0);
    regA = CkRegion(abuf, (size_t)nElems * SA, CkMem::Device, 0);
    regB = CkRegion::alloc((size_t)nElems * SB, CkMem::Device, 1, stepRound ? CkRegion::SkipDeadContents : 0);
    if (ops()->pointerDevice(regB.data()) != 1)
      CkAbort("region_device: CkRegion::alloc on device 1 returned memory of device %d\n",
              ops()->pointerDevice(regB.data()));
    cA = CkCounter(nElems, cb(CkIndex_E::actA(NULL)));
    cB = CkCounter(nElems, cb(CkIndex_E::actB(NULL)));
    for (int i = 0; i < nElems; i++) {
      regA.addPiece(i * SA, SA);
      regB.addPiece(i * SB, SB);
    }
    for (int i = 0; i < nElems; i++)
      thisProxy[i].takeTargets(regA.target(i, cA, thisProxy[i]), regB.target(i, cB, thisProxy[i]));
  }
  void actA(CkDataMsg* m) {
    firedA = roundOf(m);
    ownerCheck();
  }
  void actB(CkDataMsg* m) {
    firedB = roundOf(m);
    ownerCheck();
  }
  void ownerCheck() {
    if (firedA <= ownerRound || firedB <= ownerRound) return;
    if (firedA != ownerRound + 1 || firedB != ownerRound + 1)
      CkAbort("region_device: rounds %d and %d fired, expected %d\n", firedA, firedB, ownerRound + 1);
    ownerRound++;
    for (int i = 0; i < nElems; i++) {
      check((char*)regA.data() + i * SA, SA, 0, ownerRound, i, "owner");
      check((char*)regB.data() + i * SB, SB, 1, ownerRound, i, "owner");
    }
    if (ownerRound == stepRound) {  // B dead, A live (a fired round not re-armed)
      cB.rearm(nElems);
      ownerReady = true;
      maybeAtSync();
      return;
    }
    cA.rearm(nElems);
    cB.rearm(nElems);
    eProxy.go(ownerRound + 1);
  }
  void ResumeFromSync() {
    if (thisIndex != 0) return;
    if (!liveA) CkAbort("region_device: A's contents were dead at the migration\n");
    for (int i = 0; i < nElems; i++) check((char*)regA.data() + i * SA, SA, 0, stepRound, i, "owner after migration");
    if (ops()->pointerDevice(regB.data()) != 1)
      CkAbort("region_device: B was allocated again on device %d, not 1\n", ops()->pointerDevice(regB.data()));
    cA.rearm(nElems);
    eProxy.go(stepRound + 1);
  }
  void teardown() {
    regA.destroy(cb(CkIndex_E::destroyed()));
    regB.destroy(cb(CkIndex_E::destroyed()));
    cA.destroy(cb(CkIndex_E::destroyed()));
    cB.destroy(cb(CkIndex_E::destroyed()));
  }
  void destroyed() {
    if (++destroys < 4) return;
    ops()->freeDevice(abuf);  // A's memory, once its destroy has completed
    abuf = nullptr;
    mainProxy.ownerDone(skipped);
  }

  // origin
  void takeTargets(CkTarget a, CkTarget b) {
    tA = a;
    tB = b;
    go(1);
  }
  void go(int r) {
    goRound = r;
    phase = 0;
    advance();
  }
  void putLocal(CkDataMsg* m) { delete m; completed(); }
  void putDone() { completed(); }
  void getLocal(CkDataMsg* m) { delete m; completed(); }
  void getDone() { completed(); }
  void completed() {
    if (--pending < 0) CkAbort("region_device: element %d: a completion too many\n", thisIndex);
    advance();
  }
  void advance() {
    if (pending > 0 || goRound == 0) return;
    const int r = goRound;
    if (phase == 0) {  // read back the previous round
      phase = 1;
      if (r > 1) {
        pending = 2;
        memset(dstA, 0, SA);
        memset(dstB.data(), 0, SB);
        CkGet(dstA, SA, tA, CkPutOpts().stream(&strm).local(&gl));
        CkGet(dstB.data(), SB, tB, CkPutOpts().stream(&strm).done(cb(CkIndex_E::getDone())));
        return;
      }
    }
    if (phase == 1) {
      if (r > 1) {
        check(dstA, SA, 0, r - 1, thisIndex, "origin's get");
        if (r - 1 != stepRound) check(dstB.data(), SB, 1, r - 1, thisIndex, "origin's get");  // B dead there
      }
      phase = 2;
      if (r <= rounds) {
        fill(srcA, SA, 0, r, thisIndex);
        fill(srcB.data(), SB, 1, r, thisIndex);
        pending = 2;
        CkPutOpts oa, ob;
        if (r % 2) oa.stream(&strm);
        else ob.stream(&strm);
        CkPut(tA, srcA, SA, oa.local(&pl));
        CkPut(tB, srcB.data(), SB, ob.done(cb(CkIndex_E::putDone())));
        if (r == 1 && CkMyNode() != 0)
          mainProxy.path(CkMyPe(), CmiRegionDeviceIpcMappings(), CmiRegionPutMessageMaxBytes() == SIZE_MAX);
        return;
      }
    }
    goRound = 0;
    if (r > rounds) {
      mainProxy.originDone(thisIndex);
    } else if (r == stepRound) {
      originReady = true;
      maybeAtSync();
    }
  }
  void maybeAtSync() {
    if (originReady && (thisIndex != 0 || ownerReady)) {
      originReady = ownerReady = false;
      AtSync();
    }
  }
};

#include "region_device.def.h"
