/* region_device_migrate (GPU): owners and origins of device regions that
 * migrate at load-balancing steps (run with +balancer RotateLB, which moves
 * every element one PE onward at each step).
 *
 * Element i of E (n = 2 x PEs elements, element i on PE i mod PEs; with
 * -elems N, n = N with elements 0 and 1 on PE 0 and element i >= 2 on PE
 * i - 1 mod PEs, so counts are uneven and, for N <= PEs, the last PE, and with
 * one PE per process the last process, starts with none) owns, on its PE's
 * device:
 *   U, a region of its own device memory with 2 pieces (CkRegion(buf, bytes,
 *      CkMem::Device, dev)), the memory from the vendor's allocator or, under
 *      -ckmalloc, from CkDeviceMalloc (a block of HAPI's device pool under
 *      +gpupool). pup carries it with pup_buffer_device and calls reopen;
 *   A, a CkRegion::alloc region of device memory with 2 pieces, whose
 *      contents the runtime carries through host memory;
 * each with a counter of 2. Piece 0 of both is written by element i-1, piece
 * 1 by element i+1 (indices modulo n), so every element is an origin of its
 * two neighbours, and owners and origins migrate together.
 * Element 0 also owns Big, a CkRegion::alloc region of -big MiB (default 256)
 * of device memory with one piece whose only origin is element 0 itself, and
 * a counter of 1. Its owner fills it with round 0's bytes at setup; round r
 * writes only its first quarter. So the other three quarters travel at every
 * step only through the runtime's copies (from the device at the pack, to the
 * new PE's device at the unpack, each waited for there).
 *
 * Round r (1 .. rounds, default 6): every element fills its four sources with
 * a kernel on its stream and puts them with .stream(s) and .local; the
 * owners' actions check every byte of both pieces of U and A with a kernel;
 * Big's action checks its first quarter (round r) and the rest (round 0).
 * Each element re-arms its counters once checked and contributes to a
 * reduction once its own puts have completed; the reduction starts the next
 * round (Readiness: a reduction every iteration). After rounds 2, 4, ... (not
 * the last) every element calls AtSync instead. At ResumeFromSync:
 *   - element 0 puts Big's round r+1 at once: Big's contents are on the new
 *     device before ckJustMigrated, so the put lands after the copy to the
 *     device. If it did not, that copy would overwrite the put, or the put
 *     would race with it, and Big's next action would find the wrong bytes
 *     in the first quarter or the rest;
 *   - every element checks with a kernel that U and A hold round r on its new
 *     PE's device, that both are on that device, and that its unpack copied
 *     the contents of each CkRegion::alloc region to the device (counted by
 *     the runtime: A, and Big for element 0).
 * Then the elements destroy their regions and counters and the run ends at
 * quiescence. Arguments: procs=N (checked), nodes=N (see below), -r N, -big MiB,
 * -ckmalloc, -elems N, -migrateme (under +region_messages: at each step
 * round every element calls migrateMe to the next PE instead of AtSync, and
 * goes on in ckJustMigrated as at ResumeFromSync; its device work is
 * complete at the call, the rule for device regions). Under -ckmalloc with +gpupool the elements own U only (no A,
 * no Big): under +gpupool CkRegion::alloc of device memory aborts (refusal
 * P41). Device work the program queued on a region is complete at
 * AtSync (the rule for device regions). It prints "region_device_migrate:
 * skipped: <reason>" and exits 0 when a PE sees no device, and when nodes=N
 * is given and the processes are on another number of hosts. Under
 * +region_messages (make test-messages) the elements' transfers are messages,
 * copied into and out of their device regions at the owner.
 */
#include "region_device_migrate.decl.h"
#include "ckpersistent-impl.h"  // CkPersistentMigrationCountsHere; CkPersistentUseMockDeviceForTest
#include "rdshim.h"
#if CMK_GPU
#include "hapi.h"  // hapiFreeMigratable
#endif
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_E eProxy;
/*readonly*/ int nElems;
/*readonly*/ int rounds;
/*readonly*/ int ckMalloc;
/*readonly*/ size_t bigBytes;
/*readonly*/ int migrateMeMode;  // -migrateme

static const size_t SU = 1 << 15;  // a piece of U
static const size_t SA = 3000;     // a piece of A
static std::string caseName;       // the arguments, for messages (initCase, every process)

enum { RU = 0, RA = 1, RBIG = 2 };  // regions, in rdPat

// once per process: the case's name, and the mock device operations
void initCase() {
  char** argv = CkGetArgv();
  for (int k = 1; argv[k] != nullptr; k++) caseName += (caseName.empty() ? "" : " ") + std::string(argv[k]);
  if (caseName.empty()) caseName = "(no arguments)";
  caseName = "[" + caseName + ", " + std::to_string(CkNumPes()) + " PEs]";
#if !CMK_GPU
  CkPersistentUseMockDeviceForTest();
#endif
}
void setMockDevice() {
#if !CMK_GPU
  CmiDeviceOpsMockSetDevice(CkMyRank() % 2);
#endif
}

static const CmiDeviceOps* ops() {
#if CMK_GPU
  return CmiDeviceOpsNative();
#else
  return CmiDeviceOpsMock();
#endif
}
static void* devAlloc(size_t n, int dev) {
  void* p = rdMalloc(n, dev);
  if (p == nullptr)
    CkAbort("region_device_migrate %s: no device memory (%zu bytes on device %d)\n", caseName.c_str(), n, dev);
  return p;
}
// U's memory: the vendor's or CkDeviceMalloc at setup; after a migration what
// pup_buffer_device allocated or rebound; hapiFreeMigratable frees any of them
static void* uAlloc(size_t n, int dev) {
#if CMK_GPU
  if (ckMalloc) return CkDeviceMalloc(n);
#endif
  return devAlloc(n, dev);
}
static void uFree(void* p) {
#if CMK_GPU
  if (p != nullptr) hapiFreeMigratable(p);
#else
  rdFree(p);
#endif
}
static void devCheck(const void* p, size_t from, size_t to, int region, int r, int piece, int dev, int elem,
                     const char* where) {
  long long first;
  int got;
  unsigned long long bad = rdCheck(p, from, to, region, r, piece, dev, &first, &got);
  if (bad != 0)
    CkAbort("region_device_migrate %s: element %d, %s: region %s, round %d, piece %d, bytes [%zu, %zu): %llu wrong, "
            "the first at %lld is %d, expected %u\n",
            caseName.c_str(), elem, where, region == RU ? "U" : region == RA ? "A" : "Big", r, piece, from, to, bad,
            first, got, rdPat(region, r, piece, (size_t)first));
}
static bool stepAfter(int r) { return r % 2 == 0 && r < rounds; }
// The elements own the CkRegion::alloc regions A and Big, except under
// -ckmalloc with +gpupool, where CkRegion::alloc of device memory aborts (P41)
static bool withAlloc() {
#if CMK_GPU
  return !(ckMalloc && CkDevicePoolOn());
#else
  return true;
#endif
}

class Main : public CBase_Main {
  int procs = 0, nodes = 0, infos = 0, round = 0;
  int elems = 0;  // -elems: 0 is two elements per PE
  bool noDevice = false;

public:
  Main(CkArgMsg* m) {
    rounds = 6;
    ckMalloc = 0;
    migrateMeMode = 0;
    bigBytes = (size_t)256 << 20;
    for (int k = 1; k < m->argc; k++) {
      const char* a = m->argv[k];
      if (!strcmp(a, "-r") && k + 1 < m->argc) rounds = atoi(m->argv[++k]);
      else if (!strcmp(a, "-big") && k + 1 < m->argc) bigBytes = (size_t)atoi(m->argv[++k]) << 20;
      else if (!strcmp(a, "-ckmalloc")) ckMalloc = 1;
      else if (!strcmp(a, "-migrateme")) migrateMeMode = 1;
      else if (!strcmp(a, "-elems") && k + 1 < m->argc) elems = atoi(m->argv[++k]);
      else if (!strncmp(a, "procs=", 6)) procs = atoi(a + 6);
      else if (!strncmp(a, "nodes=", 6)) nodes = atoi(a + 6);
      else CkAbort("region_device_migrate: unknown argument %s\n", a);
    }
    delete m;
    mainProxy = thisProxy;
    if (elems != 0 && elems < 2) CkAbort("region_device_migrate: -elems needs at least 2 elements\n");
    nElems = elems > 0 ? elems : 2 * CkNumPes();
    eProxy = CProxy_E::ckNew();
    CkPrintf("region_device_migrate %s: %d processes on %d hosts, %d PEs, %d elements, %d rounds, Big %zu MiB\n",
             caseName.c_str(), CkNumNodes(), CmiNumPhysicalNodes(), CkNumPes(), nElems, rounds, bigBytes >> 20);
    if (procs > 0 && CkNumNodes() != procs)
      CkAbort("region_device_migrate %s: %d processes, expected %d\n", caseName.c_str(), CkNumNodes(), procs);
    if (nodes > 0 && CmiNumPhysicalNodes() != nodes) {
      CkPrintf("region_device_migrate: skipped: the case needs %d host%s and its processes are on %d\n", nodes,
               nodes == 1 ? "" : "s", CmiNumPhysicalNodes());
      CkExit();
      return;
    }
    if (CkNumPes() < 2) CkAbort("region_device_migrate %s: needs 2 PEs, so that elements migrate\n", caseName.c_str());
    if (rounds < 3) rounds = 3;
    if (bigBytes < 4096) bigBytes = 4096;
#if !CMK_GPU
    if (ckMalloc) {
      CkPrintf("region_device_migrate: skipped: -ckmalloc needs a CUDA or HIP build (CkDeviceMalloc)\n");
      CkExit();
      return;
    }
#endif
    if (ops() == nullptr) {
      CkPrintf("region_device_migrate: skipped: reconverse has no device operations in this build\n");
      CkExit();
      return;
    }
    if (migrateMeMode && !CkPersistentMessageMode())
      CkAbort("region_device_migrate: -migrateme needs +region_messages\n");
    CProxy_Info::ckNew();
  }
  void info(int pe, int ndev) {
    if (ndev == 0 && !noDevice) {
      noDevice = true;
      CkPrintf("region_device_migrate: skipped: PE %d sees no device\n", pe);
      CkExit();
    }
    if (++infos < CkNumPes() || noDevice) return;
    for (int i = 0; i < nElems; i++) eProxy[i].insert((elems > 0 && i > 0 ? i - 1 : i) % CkNumPes());
    eProxy.doneInserting();
    eProxy.setup();
  }
  void setUp() { go(); }
  void go() {
    round++;
    if (round <= rounds) eProxy.go(round);
    else eProxy.teardown();
  }
  void roundDone() {
    if (stepAfter(round)) CkPrintf("region_device_migrate %s: round %d and its migration done\n", caseName.c_str(), round);
    go();
  }
  void tornDown() { CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy)); }
  void quiet() {
    CkPrintf("region_device_migrate %s: PASS (%d rounds, %d migrations of every element)\n", caseName.c_str(), rounds,
             (rounds - 1) / 2);
    CkExit();
  }
};

class Info : public CBase_Info {
public:
  Info() { mainProxy.info(CkMyPe(), rdDeviceCount()); }
};

class E : public CBase_E {
  int dev = 0;              // this PE's device
  // owner
  CkRegion regU, regA, regBig;
  CkCounter cU, cA, cBig;
  char* ubuf = nullptr;     // U's memory (typed: pup_buffer_device takes T*&)
  int firedU = 0, firedA = 0, firedBig = 0, checked = 0, bigChecked = 0, destroys = 0;
  // origin: tX[0] is piece 0 of element i+1, tX[1] piece 1 of element i-1
  CkTarget tU[2], tA[2], tBig;
  CkCounter pl, plBig;      // .local of the four puts of a round, of Big's put
  void* src = nullptr;      // the four sources: U0, U1, A0, A1
  void* bigSrc = nullptr;   // Big's first quarter (element 0)
  int targetsIn = 0, round = 0, putsDone = 0, bigIssued = 0, bigDone = 0, steps = 0, ins = 0;
  bool contributed = true, atSync = false;

  CkCallback cb(int ep) const { return CkCallback(ep, thisProxy[thisIndex]); }
  static int roundOf(CkDataMsg* m) {
    uint32_t r;
    memcpy(&r, m->getData(), sizeof(r));
    delete m;
    return (int)r;
  }
  int left() const { return (thisIndex + nElems - 1) % nElems; }
  int right() const { return (thisIndex + 1) % nElems; }
  size_t quarter() const { return bigBytes / 4; }
  void allocSources() {
    dev = rdCurrentDevice();
    src = devAlloc(2 * (SU + SA), dev);
    if (thisIndex == 0) bigSrc = devAlloc(quarter(), dev);
  }
  void* srcOf(int k) const {  // 0, 1: U's; 2, 3: A's
    return (char*)src + (k < 2 ? k * SU : 2 * SU + (k - 2) * SA);
  }

public:
  E() { usesAtSync = true; }
  E(CkMigrateMessage* m) : CBase_E(m) {}
  ~E() {
    rdFree(src);
    rdFree(bigSrc);
    uFree(ubuf);  // the copy a migration leaves behind frees the old memory
  }

  void pup(PUP::er& p) {
    const CkPersistentMigrationCounts& counts = CkPersistentMigrationCountsHere();
    const uint64_t in0 = counts.deviceCopiesIn;
    p | regU;
    p | regA;
    p | regBig;  // the copies to the device (A, Big) run here
    const int inNow = (int)(counts.deviceCopiesIn - in0);
    p | cU;
    p | cA;
    p | cBig;
    for (int k = 0; k < 2; k++) {
      p | tU[k];
      p | tA[k];
    }
    p | tBig;
    p | pl;
    p | plBig;
    p | firedU;
    p | firedA;
    p | firedBig;
    p | checked;
    p | bigChecked;
    p | destroys;
    p | targetsIn;
    p | round;
    p | putsDone;
    p | bigIssued;
    p | bigDone;
    p | steps;
    p | ins;
    p | contributed;
    p | atSync;
    if (p.isUnpacking()) {
      ins += inNow;
      steps++;
      allocSources();
    }
    // U's memory, carried by the program
#if CMK_GPU
    p.pup_buffer_device(ubuf, 2 * SU);
#else
    if (p.isUnpacking()) ubuf = (char*)devAlloc(2 * SU, dev);
    p((char*)ubuf, 2 * SU);
#endif
    if (p.isUnpacking()) regU.reopen(ubuf);
  }

  void setup() {
    allocSources();
    ubuf = (char*)uAlloc(2 * SU, dev);
    regU = CkRegion(ubuf, 2 * SU, CkMem::Device, dev);
    cU = CkCounter(2, cb(CkIndex_E::actU(NULL)));
    pl = CkCounter(withAlloc() ? 4 : 2, cb(CkIndex_E::putsFree(NULL)), CkCounter::AutoRearm);
    for (int k = 0; k < 2; k++) regU.addPiece(k * SU, SU);
    CkTarget a[2];
    if (withAlloc()) {
      regA = CkRegion::alloc(2 * SA, CkMem::Device, dev);
      cA = CkCounter(2, cb(CkIndex_E::actA(NULL)));
      for (int k = 0; k < 2; k++) regA.addPiece(k * SA, SA);
      a[0] = regA.target(0, cA, thisProxy[left()]);
      a[1] = regA.target(1, cA, thisProxy[right()]);
    }
    thisProxy[left()].takeTargets(0, regU.target(0, cU, thisProxy[left()]), a[0]);
    thisProxy[right()].takeTargets(1, regU.target(1, cU, thisProxy[right()]), a[1]);
    if (thisIndex == 0 && withAlloc()) {  // Big: round 0's bytes, written by the owner
      regBig = CkRegion::alloc(bigBytes, CkMem::Device, dev);
      void* s = rdStream();
      rdFill(regBig.data(), bigBytes, RBIG, 0, 0, 0, s);
      rdSync(s);
      regBig.addPiece(0, bigBytes);
      cBig = CkCounter(1, cb(CkIndex_E::actBig(NULL)));
      plBig = CkCounter(1, cb(CkIndex_E::bigFree(NULL)), CkCounter::AutoRearm);
      tBig = regBig.target(0, cBig, thisProxy[thisIndex]);
    }
    targetsIn++;
    maybeSetUp();
  }
  void takeTargets(int side, CkTarget u, CkTarget a) {
    tU[side] = u;
    tA[side] = a;
    targetsIn++;
    maybeSetUp();
  }
  void maybeSetUp() {
    if (targetsIn == 3) contribute(CkCallback(CkReductionTarget(Main, setUp), mainProxy));
  }

  void go(int r) {
    round = r;
    contributed = false;
    void* s = rdStream();
    for (int side = 0; side < 2; side++) {
      rdFill(srcOf(side), SU, RU, r, thisIndex * 2 + side, 0, s);
      rdFill(srcOf(2 + side), SA, RA, r, thisIndex * 2 + side, 0, s);
    }
    for (int side = 0; side < 2; side++) {
      CkPut(tU[side], srcOf(side), SU, CkPutOpts().stream(s).local(&pl));
      if (withAlloc()) CkPut(tA[side], srcOf(2 + side), SA, CkPutOpts().stream(s).local(&pl));
    }
    if (thisIndex == 0 && withAlloc() && bigIssued < r) putBig(r);
  }
  void putBig(int r) {
    void* s = rdStream();
    rdFill(bigSrc, quarter(), RBIG, r, 0, 0, s);
    CkPut(tBig, bigSrc, quarter(), CkPutOpts().stream(s).local(&plBig));
    bigIssued = r;
  }
  void putsFree(CkDataMsg* m) {
    delete m;
    putsDone = round;
    maybeDone();
  }
  void bigFree(CkDataMsg* m) {
    delete m;
    bigDone = bigIssued;
    maybeDone();
  }

  // owner: kernels check what just landed
  void actU(CkDataMsg* m) {
    firedU = roundOf(m);
    ownerCheck();
  }
  void actA(CkDataMsg* m) {
    firedA = roundOf(m);
    ownerCheck();
  }
  void checkUA(int r, const char* where) {
    const int writer[2] = {left() * 2 + 0, right() * 2 + 1};
    for (int k = 0; k < 2; k++) {
      devCheck((char*)regU.data() + k * SU, 0, SU, RU, r, writer[k], dev, thisIndex, where);
      if (withAlloc()) devCheck((char*)regA.data() + k * SA, 0, SA, RA, r, writer[k], dev, thisIndex, where);
    }
  }
  void ownerCheck() {
    const int fA = withAlloc() ? firedA : firedU;
    if (firedU <= checked || fA <= checked) return;
    if (firedU != checked + 1 || fA != checked + 1)
      CkAbort("region_device_migrate %s: element %d: rounds %d and %d fired, expected %d\n", caseName.c_str(),
              thisIndex, firedU, fA, checked + 1);
    checkUA(checked + 1, "the action");
    checked++;
    cU.rearm(2);
    if (withAlloc()) cA.rearm(2);
    maybeDone();
  }
  void actBig(CkDataMsg* m) {
    const int r = roundOf(m);
    if (r != bigChecked + 1)
      CkAbort("region_device_migrate %s: Big's round %d fired, expected %d\n", caseName.c_str(), r, bigChecked + 1);
    devCheck(regBig.data(), 0, quarter(), RBIG, r, 0, dev, 0, "Big's action, the quarter its put wrote");
    devCheck(regBig.data(), quarter(), bigBytes, RBIG, 0, 0, dev, 0, "Big's action, what only migrations carried");
    bigChecked = r;
    cBig.rearm(1);
    maybeDone();
  }

  // the round is done here once checked and once this element's puts completed
  void maybeDone() {
    if (contributed || checked < round || putsDone < round) return;
    if (thisIndex == 0 && withAlloc() && (bigChecked < round || bigDone < round)) return;
    contributed = true;
    if (stepAfter(round)) {
      atSync = true;
      if (migrateMeMode) migrateMe((CkMyPe() + 1) % CkNumPes());  // as RotateLB migrates it
      else AtSync();
    } else {
      contribute(CkCallback(CkReductionTarget(Main, roundDone), mainProxy));
    }
  }
  // -migrateme: on at the new PE, once the element runs there
  void ckJustMigrated() override {
    ArrayElement::ckJustMigrated();
    if (migrateMeMode) thisProxy[thisIndex].moved();
  }
  void moved() { ResumeFromSync(); }
  void ResumeFromSync() {
    if (!atSync) return;
    atSync = false;
    if (thisIndex == 0 && withAlloc()) putBig(round + 1);  // at once: Big's contents are already on the device
    const int expectSteps = round / 2;
    if (steps != expectSteps)
      CkAbort("region_device_migrate %s: element %d migrated %d times by round %d, expected %d\n", caseName.c_str(),
              thisIndex, steps, round, expectSteps);
    const int expectIns = withAlloc() ? steps * (thisIndex == 0 ? 2 : 1) : 0;
    if (ins != expectIns)
      CkAbort("region_device_migrate %s: element %d: the runtime copied %d device regions' contents to the "
              "device in %d migrations, expected %d\n",
              caseName.c_str(), thisIndex, ins, steps, expectIns);
    const int pdA = withAlloc() ? ops()->pointerDevice(regA.data()) : dev, pdU = ops()->pointerDevice(ubuf);
    if (pdA != dev || pdU != dev)
      CkAbort("region_device_migrate %s: element %d on PE %d (device %d): A is on device %d, U on device %d\n",
              caseName.c_str(), thisIndex, CkMyPe(), dev, pdA, pdU);
    if (thisIndex == 0 && withAlloc() && ops()->pointerDevice(regBig.data()) != dev)
      CkAbort("region_device_migrate %s: Big is on device %d, not %d\n", caseName.c_str(),
              ops()->pointerDevice(regBig.data()), dev);
    checkUA(round, "ResumeFromSync, after the migration");
    contribute(CkCallback(CkReductionTarget(Main, roundDone), mainProxy));
  }

  void teardown() {
    regU.destroy(cb(CkIndex_E::destroyed()));
    cU.destroy(cb(CkIndex_E::destroyed()));
    if (!withAlloc()) return;
    regA.destroy(cb(CkIndex_E::destroyed()));
    cA.destroy(cb(CkIndex_E::destroyed()));
    if (thisIndex != 0) return;
    regBig.destroy(cb(CkIndex_E::destroyed()));
    cBig.destroy(cb(CkIndex_E::destroyed()));
  }
  void destroyed() {
    if (++destroys < (!withAlloc() ? 2 : thisIndex == 0 ? 6 : 4)) return;
    uFree(ubuf);  // once U's destroy has completed
    ubuf = nullptr;
    contribute(CkCallback(CkReductionTarget(Main, tornDown), mainProxy));
  }
};

#include "region_device_migrate.def.h"
