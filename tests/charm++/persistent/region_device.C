/* region_device: regions of device memory (CkMem::Device), and puts and gets
 * with a stream, under reconverse's mock device operations
 * (CkPersistentUseMockDeviceForTest: device memory is host memory on two
 * devices, and a copy lands one scheduler iteration after it is issued). In a
 * CUDA or HIP build the native operations are installed instead, and the test
 * prints "skipped" and exits. Under +region_messages (make test-messages) the
 * transfers through the elements' regions are messages, copied into and out
 * of the device regions at the owner (Message mode, "Device regions"); with
 * expect=, which names one of Converse's paths, it prints "skipped".
 *
 * Element i of E is on PE i; with -elems N there are N elements, elements 0
 * and 1 on PE 0 and element i >= 2 on PE i - 1 (modulo the PEs), so counts
 * are uneven and, for N <= PEs, the last PE (and with one PE per process
 * the last process) starts with none. Element 0 owns two device regions with a piece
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
 * the owner's pup, must be 1); B is allocated again on the device of its new
 * PE (rank modulo 2), and no device contents are copied. A is user
 * memory whose contents are live (a fired round not re-armed): the owner's
 * pup carries them as bytes (mock device memory is host memory), allocates a
 * new buffer on its new PE's device and reopens A there, which takes the
 * device from the buffer. At ResumeFromSync the owner checks A's round 2,
 * re-arms and goes on; round 3's gets check A only.
 *
 * -live (at least 2 PEs; +balancer RotateLB; 7 rounds unless -r): a step
 * after every even round but the last, each migrating every element. B is
 * made without SkipDeadContents, so its contents are live at every step, and
 * element 0 owns a third region, C, from CkRegion::alloc on its PE's device,
 * a piece of SC bytes per PE, with a counter of CkNumPes() whose action takes
 * the round. Its origins are the branches of the group G, which no step
 * stops; the owner sends goC(r) from the action of round r-1, and each
 * branch puts round r into its piece. So element 0 owns two device regions
 * from alloc (B, C) and one of its own device memory (A), and is an origin
 * of A and B. The runtime carries B's and C's contents through host memory
 * (Device contents): two copies from the device at each step's pack
 * (counted at the owner's pack) and two copies to the device at its unpack
 * (counted in the owner's pup), each complete before the pack or the unpack
 * goes on. At each step:
 *   - the owner calls AtSync once rounds k of A, B and C have fired; it
 *     re-arms C's counter before, A's and B's after the step;
 *   - a branch of G puts round k+1 as soon as the protocol allows: when the
 *     owner's count request reaches it (CkPersistentCountReplyHookForTest,
 *     which checks that the target is not ready) it calls whenReady, and
 *     puts once the owner's access update has come. Under +region_messages
 *     there is no count request: the owner sends each branch stepPut right
 *     after its AtSync, and the puts follow it to the new PE. It writes only the first
 *     half of its piece; the second half keeps round k, which reaches the new
 *     PE only through the copy at the unpack. The action of round k+1 checks
 *     every byte: first halves round k+1, second halves round k;
 *   - in ckJustMigrated, and again at ResumeFromSync before any put of
 *     round k+1 by an element, the owner checks B (round k) and C's second
 *     halves on the new PE, and that B and C are on the new PE's device; at
 *     ResumeFromSync also every byte of A (round k). C's round k+2 starts
 *     only after that check;
 *   - the elements' gets of round k+1 read B's round k at its new PE.
 * Element 1 also owns D, from CkRegion::alloc on its PE's device, whose only
 * origin is element 1 itself: it puts each round into D (a piece without a
 * counter; not under +region_messages, where its .done does not say that the
 * put has landed, so a put could land after writeD), and reads it back with
 * the gets of the next round (after a step, writeD's bytes). At each step it
 * calls writeD right after its AtSync, in the same entry method: writeD
 * overwrites all of D through the device
 * operations, with a copy it waits for, after the AtSync and before the
 * migration, as an entry method that runs after AtSync finishes its device
 * work on a region before it returns (the manual's rule). The element
 * cannot be packed while that entry method runs (a migration departs only
 * between entry methods), so the order holds by construction; the pack
 * checks it. Element 1 checks those bytes in ckJustMigrated, and again at
 * ResumeFromSync on the new PE unless it has put round k+1 into D by then:
 * the owner's go(k+1) can reach element 1 before its own ResumeFromSync.
 *
 * -simple: element 0 also owns S, a region of the simple form over device
 * memory it allocates (CkRegion(buf, bytes, CkMem::Device, 0, cb)), whose
 * only origin is the last element. In round r that element puts SS bytes of
 * round r into S from device memory, with .done, with a stream in odd rounds
 * and without in even ones. S's action checks every byte; the owner starts
 * the next round only after the actions of A, B and S of the round have run,
 * so a put of round r+1 into S cannot land before S's action of round r. At a
 * step the owner's pup carries S's buffer and reopens S on the new PE, and
 * ResumeFromSync checks S's last round there.
 *
 * Usage: region_device [-r rounds] [-step | -live] [-simple] [-elems N] [expect=...] [procs=N]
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
/*readonly*/ int stepRound;  // 0: no step; -live: the first step
/*readonly*/ int live;       // -live
/*readonly*/ int simple;     // -simple
/*readonly*/ CProxy_G gProxy;

static const size_t SA = 4096;  // A's piece
static const size_t SB = 1000;  // B's piece
static const size_t SC = 2048;  // C's piece (-live)
static const size_t SD = 512;   // D (-live)
static const size_t SS = 3000;  // S (-simple)

// a step after round r
static bool stepAfter(int r) { return stepRound > 0 && (live ? r % 2 == 0 && r < rounds : r == stepRound); }
static int stepsIn() {
  int n = 0;
  for (int r = 1; r <= rounds; r++) n += stepAfter(r);
  return n;
}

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
// mock device memory is host memory: read directly. p holds the n bytes of
// piece i that start at byte from.
static void check(const void* p, size_t n, int region, int r, int i, const char* where, size_t from = 0) {
  for (size_t k = from; k < from + n; k++)
    if (((const uint8_t*)p)[k - from] != pat(region, r, i, k))
      CkAbort("region_device: %s: region %c, round %d, piece %d, byte %zu is %u, expected %u\n", where,
              "ABCDDS"[region], r, i, k, ((const uint8_t*)p)[k - from], pat(region, r, i, k));
}
static void watchdog(void*, double) {
  fflush(stdout);
  CkAbort("region_device: did not finish in 60 s\n");
}

enum Expect { ANY, IPC, NETWORK, STAGED };
static int expectPath = ANY;  // on PE 0 only (Main)

class Main : public CBase_Main {
  int procs = 0, reports = 0, origins = 0;
  bool cFinished = false;

public:
  Main(CkArgMsg* m) {
    rounds = 0;
    stepRound = 0;
    live = 0;
    simple = 0;
    bool step = false;
    int elems = 0;  // -elems: 0 is one element per PE
    for (int k = 1; k < m->argc; k++) {
      const char* a = m->argv[k];
      if (!strcmp(a, "-r") && k + 1 < m->argc) rounds = atoi(m->argv[++k]);
      else if (!strcmp(a, "-step")) step = true;
      else if (!strcmp(a, "-live")) step = live = 1;
      else if (!strcmp(a, "-simple")) simple = 1;
      else if (!strcmp(a, "expect=ipc")) expectPath = IPC;
      else if (!strcmp(a, "expect=network")) expectPath = NETWORK;
      else if (!strcmp(a, "expect=staged")) expectPath = STAGED;
      else if (!strncmp(a, "procs=", 6)) procs = atoi(a + 6);
      else if (!strcmp(a, "-elems") && k + 1 < m->argc) elems = atoi(m->argv[++k]);
      else CkAbort("region_device: unknown argument %s\n", a);
    }
    delete m;
#if CMK_GPU
    CkPrintf("region_device: skipped: a CUDA or HIP build installs the native device operations, not the mock "
             "this test runs under\n");
    CkExit();
    return;
#endif
    if (CkPersistentMessageMode() && expectPath != ANY) {  // make test-messages
      CkPrintf("region_device: skipped: expect= names a path of Converse's; under +region_messages the transfers "
               "through an array element's regions are messages\n");
      CkExit();
      return;
    }
    if (procs > 0 && CkNumNodes() != procs)
      CkAbort("region_device: %d processes, expected %d\n", CkNumNodes(), procs);
    if (step && CkNumPes() < 2) CkAbort("region_device: -step and -live need 2 PEs\n");
    if (elems != 0 && elems < 2) CkAbort("region_device: -elems needs at least 2 elements\n");
    if (rounds == 0) rounds = live ? 7 : 4;
    if (step && rounds < 3) rounds = 3;
    if (step) stepRound = 2;
    nElems = elems > 0 ? elems : CkNumPes();
    CkPrintf("region_device: %d processes, %d PEs, %d elements%s, %d rounds%s%s\n", CkNumNodes(), CkNumPes(), nElems,
             elems > 0 ? " (two on PE 0)" : "", rounds,
             live   ? ", a migration after every even round, live device contents"
             : step ? ", a migration after round 2"
                    : "",
             simple ? ", a simple-form device region" : "");
    mainProxy = thisProxy;
    gProxy = CProxy_G::ckNew();
    eProxy = CProxy_E::ckNew();
    for (int i = 0; i < nElems; i++) eProxy[i].insert(elems > 0 ? (i < 2 ? 0 : i - 1) % CkNumPes() : i);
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
    if (++origins == nElems && (!live || cFinished)) eProxy[0].teardown();
  }
  void cDone() {
    cFinished = true;
    if (origins == nElems) eProxy[0].teardown();
  }
  void ownerDone(int skipped, int outs, int ins, int steps) {
    if (steps != stepsIn()) CkAbort("region_device: the owner migrated %d times, expected %d\n", steps, stepsIn());
    // -step: B dead (skipped), no copies; -live: B and C copied out and in at each step
    const int dead = stepRound > 0 && !live, copies = live ? 2 * steps : 0;
    if (skipped != dead) CkAbort("region_device: the migrations skipped %d dead regions, expected %d\n", skipped, dead);
    if (outs != copies || ins != copies)
      CkAbort("region_device: %d device regions' contents copied out and %d in, expected %d each\n", outs, ins,
              copies);
    if (expectPath != ANY && CkNumNodes() > 1 && reports == 0)
      CkAbort("region_device: no origin in another process reported its path\n");
    CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }
  void quiet() {
    CkPrintf("region_device: PASS (%d origins in other processes reported the path; %d migrations)\n", reports,
             stepsIn());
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
  CkTarget tS;              // -simple: the last element's target of S
  void* srcS = nullptr;     // its source, device memory
  char strm = 0;  // a mock stream: any pointer
  // -live, element 1: D, an alloc device region whose only origin is its owner
  CkRegion regD;
  CkTarget tD;
  std::vector<uint8_t> srcD, dstD;  // dstD: the get of D, within a round
  int dRound = 0, dWriteRound = 0;  // D's last round put, and the round writeD wrote
  bool dWritten = false;  // writeD ran after the AtSync
  int goRound = 0, phase = 0, pending = 0;
  bool originReady = false;
  // owner (element 0)
  CkRegion regA, regB, regC, regS;
  CkCounter cA, cB, cC;
  void* abuf = nullptr;
  void* sbuf = nullptr;  // S's memory (-simple)
  int firedS = 0;
  int firedA = 0, firedB = 0, firedC = 0, ownerRound = 0, destroys = 0, skipped = 0, liveA = 1;
  int steps = 0, outs = 0, ins = 0;  // migrations, device regions' contents copied out and in
  int resumed = 0, cNext = 0;  // the last step resumed; C's round held until it is (0: none)
  uint64_t skipBase = 0, outBase = 0;
  bool ownerReady = false, abStep = false;

  CkCallback cb(int ep) const { return CkCallback(ep, thisProxy[thisIndex]); }
  static int roundOf(CkDataMsg* m) {
    uint32_t r;
    memcpy(&r, m->getData(), sizeof(r));
    delete m;
    return (int)r;
  }
  bool sOrigin() const { return simple && thisIndex == nElems - 1; }
  void allocOrigin() {
    srcA = devAlloc(SA, myDev());
    dstA = devAlloc(SA, myDev());
    if (sOrigin()) srcS = devAlloc(SS, myDev());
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
    if (srcS) ops()->freeDevice(srcS);
    if (abuf) ops()->freeDevice(abuf);
    if (sbuf) ops()->freeDevice(sbuf);
  }
  void pup(PUP::er& p) {
    const CkPersistentMigrationCounts& counts = CkPersistentMigrationCountsHere();
    if (p.isPacking() && regD.valid() && !dWritten)
      CkAbort("region_device: element 1 was packed before its writeD, which follows its AtSync in the same entry "
              "method, ran\n");
    if (p.isPacking() && thisIndex == 0) {  // the pack (and its copies from the device) is this PE's
      skipped += (int)(counts.contentsSkipped - skipBase);
      outs += (int)(counts.deviceCopiesOut - outBase);
      steps++;
    }
    const uint64_t in0 = counts.deviceCopiesIn;
    p | tA;
    p | tB;
    p | tS;
    p | pl;
    p | gl;
    p | srcB;
    p | dstB;
    p | regD;
    p | tD;
    p | srcD;
    p | dRound;
    p | dWriteRound;
    p | dWritten;
    p | goRound;
    p | phase;
    p | pending;
    p | regA;
    p | regB;
    p | regC;  // the copies to the device run here (B, C)
    p | regS;
    const int inNow = (int)(counts.deviceCopiesIn - in0);
    p | cA;
    p | cB;
    p | cC;
    p | firedA;
    p | firedB;
    p | firedC;
    p | firedS;
    p | ownerRound;
    p | destroys;
    p | skipped;
    p | steps;
    p | outs;
    p | ins;
    p | resumed;
    p | cNext;
    if (p.isUnpacking()) ins += inNow;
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
    // S, of the simple form, the owner's own device memory (-simple)
    int hasS = sbuf != nullptr;
    p | hasS;
    if (!hasS) return;
    if (p.isUnpacking()) sbuf = devAlloc(SS, myDev());
    p((char*)sbuf, SS);
    if (p.isUnpacking()) regS.reopen(sbuf);
  }
  void ckAboutToMigrate() {
    ArrayElement::ckAboutToMigrate();
    // just before this element's pack: another element's pack on this PE
    // (element 1's D under -elems) is not counted
    skipBase = CkPersistentMigrationCountsHere().contentsSkipped;
    outBase = CkPersistentMigrationCountsHere().deviceCopiesOut;
  }

  // owner
  void setup() {
    abuf = devAlloc((size_t)nElems * SA, 0);
    regA = CkRegion(abuf, (size_t)nElems * SA, CkMem::Device, 0);
    regB = CkRegion::alloc((size_t)nElems * SB, CkMem::Device, 1, stepRound && !live ? CkRegion::SkipDeadContents : 0);
    if (ops()->pointerDevice(regB.data()) != 1)
      CkAbort("region_device: CkRegion::alloc on device 1 returned memory of device %d\n",
              ops()->pointerDevice(regB.data()));
    cA = CkCounter(nElems, cb(CkIndex_E::actA(NULL)));
    cB = CkCounter(nElems, cb(CkIndex_E::actB(NULL)));
    for (int i = 0; i < nElems; i++) {
      regA.addPiece(i * SA, SA);
      regB.addPiece(i * SB, SB);
    }
    CkTarget ts;
    if (simple) {
      sbuf = devAlloc(SS, 0);
      regS = CkRegion(sbuf, SS, CkMem::Device, 0, cb(CkIndex_E::actS(NULL)));
      ts = regS.target(thisProxy[nElems - 1]);
    }
    for (int i = 0; i < nElems; i++)
      thisProxy[i].takeTargets(regA.target(i, cA, thisProxy[i]), regB.target(i, cB, thisProxy[i]),
                               i == nElems - 1 ? ts : CkTarget());
    if (!live) return;
    regC = CkRegion::alloc((size_t)CkNumPes() * SC, CkMem::Device, myDev());
    cC = CkCounter(CkNumPes(), cb(CkIndex_E::actC(NULL)));
    for (int pe = 0; pe < CkNumPes(); pe++) regC.addPiece(pe * SC, SC);
    for (int pe = 0; pe < CkNumPes(); pe++) gProxy[pe].takeTarget(regC.target(pe, cC, gProxy[pe]));
  }
  // C: after a step the branches wrote the first halves; the second halves
  // came with the copy at the unpack
  void actC(CkDataMsg* m) {
    const int r = roundOf(m);
    if (r != firedC + 1) CkAbort("region_device: round %d of C fired, expected %d\n", r, firedC + 1);
    firedC = r;
    for (int pe = 0; pe < CkNumPes(); pe++) {
      char* piece = (char*)regC.data() + pe * SC;
      if (r > 1 && stepAfter(r - 1)) {
        check(piece, SC / 2, 2, r, pe, "owner, C after a step");
        check(piece + SC / 2, SC / 2, 2, r - 1, pe, "owner, C after a step (the copy at the unpack)", SC / 2);
      } else {
        check(piece, SC, 2, r, pe, "owner, C");
      }
    }
    if (r == rounds) {
      mainProxy.cDone();
      return;
    }
    cC.rearm(CkNumPes());
    if (stepAfter(r)) maybeOwnerStep();  // the branches put round r+1 at the step (G::replied)
    else if (stepAfter(r - 1) && resumed < r - 1) cNext = r + 1;  // after ResumeFromSync checked C
    else gProxy.goC(r + 1);
  }
  void maybeOwnerStep() {
    if (!abStep || (live && firedC < ownerRound)) return;
    abStep = false;
    ownerReady = true;
    maybeAtSync();
  }
  void actA(CkDataMsg* m) {
    firedA = roundOf(m);
    ownerCheck();
  }
  void actB(CkDataMsg* m) {
    firedB = roundOf(m);
    ownerCheck();
  }
  // S's own counter re-arms itself: its round is the number of puts so far
  void actS(CkDataMsg* m) {
    firedS = roundOf(m);
    check(sbuf, SS, 5, firedS, 0, "owner, S");
    ownerCheck();
  }
  void ownerCheck() {
    if (firedA <= ownerRound || firedB <= ownerRound || (simple && firedS <= ownerRound)) return;
    if (firedA != ownerRound + 1 || firedB != ownerRound + 1 || (simple && firedS != ownerRound + 1))
      CkAbort("region_device: rounds %d, %d and %d (S) fired, expected %d\n", firedA, firedB, firedS,
              ownerRound + 1);
    ownerRound++;
    for (int i = 0; i < nElems; i++) {
      check((char*)regA.data() + i * SA, SA, 0, ownerRound, i, "owner");
      check((char*)regB.data() + i * SB, SB, 1, ownerRound, i, "owner");
    }
    if (stepAfter(ownerRound)) {  // A live (a fired round not re-armed); B dead with -step, live with -live
      if (!live) cB.rearm(nElems);
      abStep = true;
      maybeOwnerStep();
      return;
    }
    cA.rearm(nElems);
    cB.rearm(nElems);
    eProxy.go(ownerRound + 1);
  }
  // The contents of the alloc device regions on the new PE (-live: B, C's
  // second halves, D), and that each is on this PE's device.
  void checkMigrated(const char* where) {
    if (regD.valid()) {
      if (dRound == dWriteRound) check(regD.data(), SD, 4, dRound, thisIndex, where);  // writeD's bytes, no put since
      if (ops()->pointerDevice(regD.data()) != myDev())
        CkAbort("region_device: %s: D was allocated again on device %d, not %d\n", where,
                ops()->pointerDevice(regD.data()), myDev());
    }
    if (thisIndex != 0) return;
    if (ops()->pointerDevice(regB.data()) != myDev())
      CkAbort("region_device: %s: B was allocated again on device %d, not %d\n", where,
              ops()->pointerDevice(regB.data()), myDev());
    if (!live) return;
    for (int i = 0; i < nElems; i++) check((char*)regB.data() + i * SB, SB, 1, ownerRound, i, where);
    for (int pe = 0; pe < CkNumPes(); pe++)  // the first halves may have round k+1 already
      check((char*)regC.data() + pe * SC + SC / 2, SC / 2, 2, ownerRound, pe, where, SC / 2);
    if (ops()->pointerDevice(regC.data()) != myDev())
      CkAbort("region_device: %s: C was allocated again on device %d, not %d\n", where,
              ops()->pointerDevice(regC.data()), myDev());
  }
  // the contents are on the new device before the element runs there
  void ckJustMigrated() {
    ArrayElement::ckJustMigrated();
    if (regD.valid() && dRound != dWriteRound) CkAbort("region_device: element %d put into D after its writeD and before its migration\n", thisIndex);
    checkMigrated("in ckJustMigrated");
  }
  // before any element's put of round k+1: the contents on the new PE
  void ResumeFromSync() {
    checkMigrated("at ResumeFromSync");
    if (thisIndex != 0) return;
    const int k = ownerRound;
    if (!liveA) CkAbort("region_device: A's contents were dead at the migration\n");
    for (int i = 0; i < nElems; i++) check((char*)regA.data() + i * SA, SA, 0, k, i, "owner after migration");
    if (simple) check(sbuf, SS, 5, k, 0, "owner after migration, S");
    if (live) {
      cB.rearm(nElems);
      resumed = k;
      if (cNext > 0) gProxy.goC(cNext);
      cNext = 0;
    }
    cA.rearm(nElems);
    eProxy.go(k + 1);
  }
  void teardown() {
    regA.destroy(cb(CkIndex_E::destroyed()));
    regB.destroy(cb(CkIndex_E::destroyed()));
    cA.destroy(cb(CkIndex_E::destroyed()));
    cB.destroy(cb(CkIndex_E::destroyed()));
    if (simple) regS.destroy(cb(CkIndex_E::destroyed()));
    if (!live) return;
    regC.destroy(cb(CkIndex_E::destroyed()));
    cC.destroy(cb(CkIndex_E::destroyed()));
  }
  void destroyed() {
    if (++destroys < (live ? 6 : 4) + simple) return;
    ops()->freeDevice(abuf);  // A's and S's memory, once their destroys have completed
    abuf = nullptr;
    if (sbuf) ops()->freeDevice(sbuf);
    sbuf = nullptr;
    mainProxy.ownerDone(skipped, outs, ins, steps);
  }

  // origin
  void takeTargets(CkTarget a, CkTarget b, CkTarget s) {
    tA = a;
    tB = b;
    tS = s;
    if (live && thisIndex == 1) {
      regD = CkRegion::alloc(SD, CkMem::Device, myDev());
      regD.addPiece(0, SD);
      tD = regD.target(0, thisProxy[thisIndex]);
      srcD.resize(SD);
    }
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
        if (regD.valid()) {
          dstD.assign(SD, 0);
          pending++;
          CkGet(dstD.data(), SD, tD, CkPutOpts().done(cb(CkIndex_E::getDone())));
        }
        return;
      }
    }
    if (phase == 1) {
      if (r > 1) {
        check(dstA, SA, 0, r - 1, thisIndex, "origin's get");
        if (live || !stepAfter(r - 1)) check(dstB.data(), SB, 1, r - 1, thisIndex, "origin's get");  // -step: B dead
        // D: its own put of round r-1, or writeD's bytes after a step; under
        // +region_messages no put goes into D, which holds writeD's bytes once
        // a step has passed
        if (regD.valid() && !CkPersistentMessageMode()) {
          check(dstD.data(), SD, dWriteRound == r - 1 ? 4 : 3, r - 1, thisIndex, "origin's get of D");
        } else if (regD.valid()) {
          bool stepped = false;
          for (int k = 1; k < r; k++) stepped |= stepAfter(k);
          if (stepped) check(dstD.data(), SD, 4, dWriteRound, thisIndex, "origin's get of D");
        }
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
        if (sOrigin()) {  // S: a stream in odd rounds, the default stream in even ones
          fill(srcS, SS, 5, r, 0);
          pending++;
          CkPutOpts os;
          if (r % 2) os.stream(&strm);
          CkPut(tS, srcS, SS, os.done(cb(CkIndex_E::putDone())));
        }
        // landed once done (within its process); under +region_messages .done
        // says only that the source may be reused, so D gets writeD's bytes only
        if (regD.valid() && !CkPersistentMessageMode()) {
          fill(srcD.data(), SD, 3, r, thisIndex);
          pending++;
          dRound = r;
          CkPut(tD, srcD.data(), SD, CkPutOpts().done(cb(CkIndex_E::putDone())));
        }
        if (r == 1 && CkMyNode() != 0)
          mainProxy.path(CkMyPe(), CmiRegionDeviceIpcMappings(), CmiRegionPutMessageMaxBytes() == SIZE_MAX);
        return;
      }
    }
    goRound = 0;
    if (r > rounds) {
      if (regD.valid()) regD.destroy();
      mainProxy.originDone(thisIndex);
    } else if (stepAfter(r)) {
      originReady = true;
      maybeAtSync();
    }
  }
  void maybeAtSync() {
    if (originReady && (thisIndex != 0 || ownerReady)) {
      originReady = ownerReady = false;
      dWritten = false;
      AtSync();
      // under +region_messages, C's round k+1 (the first halves) at once: no
      // count request, and the puts follow the owner
      if (thisIndex == 0 && live && CkPersistentMessageMode()) gProxy.stepPut();
      // after the AtSync and before the migration, which departs only once
      // this entry method has returned
      if (regD.valid()) writeD();
    }
  }
  // D's last round overwritten through the device operations, waited for
  // here (the mock lands a copy and runs a completion only from its poll)
  void writeD() {
    fill(srcD.data(), SD, 4, dRound, thisIndex);
    dWriteRound = dRound;
    bool done = false;
    if (ops()->copyAsync(regD.data(), srcD.data(), SD, &strm) < 0) CkAbort("region_device: writeD's copy failed\n");
    ops()->onComplete(&strm, myDev(), [](void* a) { *static_cast<bool*>(a) = true; }, &done);
    while (!done) ops()->poll();
    dWritten = true;
  }
};

// -live: C's origin on each PE, which no step stops
class G;
static G* localG[1024];
static void countReplied(const CkObjId& origin, const CkObjId& owner);

class G : public CBase_G {
  CkTarget t;
  std::vector<uint8_t> src;
  int round = 0;
  bool half = false, donePending = false, deferred = false;

  void put() {
    if (donePending) {  // the previous put's source is in use
      deferred = true;
      return;
    }
    const size_t n = half ? SC / 2 : SC;
    fill(src.data(), n, 2, round, CkMyPe());
    donePending = true;
    CkPut(t, src.data(), n, CkPutOpts().done(CkCallback(CkIndex_G::putDone(), thisProxy[CkMyPe()])));
  }

public:
  G() : src(SC) {
    if (!live) return;
    localG[CkMyPe()] = this;
    CkPersistentCountReplyHookForTest = countReplied;
  }
  void takeTarget(CkTarget c) {
    t = c;
    goC(1);
  }
  void goC(int r) {
    round = r;
    half = false;
    put();
  }
  // The owner's count request at a step: round k+1, the first half of the
  // piece, goes as soon as the owner's access update comes.
  void replied() {
    if (t.ready()) CkAbort("region_device: C's target is ready on PE %d after the count reply\n", CkMyPe());
    round++;
    half = true;
    t.whenReady(CkCallback(CkIndex_G::putReady(), thisProxy[CkMyPe()]));
  }
  void putReady() {
    if (!t.ready()) CkAbort("region_device: C's target is not ready on PE %d after whenReady\n", CkMyPe());
    put();
  }
  // under +region_messages, at the owner's AtSync
  void stepPut() {
    round++;
    half = true;
    put();
  }
  void putDone() {
    donePending = false;
    if (deferred) {
      deferred = false;
      put();
    }
  }
};

static void countReplied(const CkObjId& origin, const CkObjId&) {
  if (origin.kind == CkObjId::GroupBranch && origin.mgr == ((CkGroupID)gProxy.ckGetGroupID()).idx)
    localG[CkMyPe()]->replied();
}

#include "region_device.def.h"
