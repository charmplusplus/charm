/* region_device (GPU): regions of device memory (CkMem::Device), and puts and
 * gets with streams, on GPUs, with the native device operations Charm++
 * installs in a CUDA or HIP build. Every byte that lands in device memory is
 * checked by a kernel (rdshim.h).
 *
 * Element i of E is on PE i. Element 0 owns two device regions with a piece
 * per element, both on the device of its PE (as HAPI mapped it):
 *   A, of memory it allocates (CkRegion(buf, bytes, CkMem::Device, dev)):
 *      with the vendor's allocator, or with CkDeviceMalloc under -ckmalloc
 *      (a block of HAPI's device pool under +gpupool);
 *   B, from CkRegion::alloc(bytes, CkMem::Device, dev); under -xdev on
 *      another device than its PE's, so that the action's flush and kernel
 *      run on a device that is not current there. Under -ckmalloc with
 *      +gpupool, B's memory comes from CkDeviceMalloc as A's does: under
 *      +gpupool CkRegion::alloc of device memory aborts (refusal P41).
 * Each has a counter of nElems whose action takes the round. Every element,
 * element 0 included, is an origin of both, so origins are on the owner's
 * PE, on other PEs of its process (on another GPU where the process sees
 * two) and in other processes.
 *
 * Round r (1 .. rounds), at each origin:
 *   - from round 2 on, a CkGet of its pieces of round r-1: A into device
 *     memory with a stream and .local (then a kernel checks every byte), B
 *     into host memory with a stream and .done;
 *   - a CkPut into its piece of A from device memory that a kernel filled on
 *     the origin's stream, with .local: in odd rounds with .stream(s), so the
 *     put must start after the kernel; in even rounds without a stream (the
 *     default stream), after the origin waited for the kernel;
 *   - a CkPut into its piece of B from host memory, with .done, with a
 *     stream in even rounds and without in odd ones.
 * An origin changes its sources only after its .local and .done of the
 * previous round. The owner's actions launch a kernel that checks every byte
 * of the round in both regions (the data that just landed: the runtime makes
 * network writes visible to device work issued in the action), re-arm, and
 * start the next round. After the last round each origin reads it back, the
 * owner destroys both regions and counters, and the run ends at quiescence.
 *
 * Arguments (each failing check aborts, naming the arguments):
 *   procs=N, nodes=N  the number of processes (checked) and of hosts (see below);
 *   expect=ipc|network|staged  the path between processes on the owner's
 *        host or across hosts: each origin in another process reports, after
 *        its first puts, the IPC mappings its process holds and whether puts
 *        are staged (CmiRegionPutMessageMaxBytes() == SIZE_MAX): ipc one
 *        mapping per device allocation holding A or B (two, or one when A
 *        and B are blocks of one pool arena under -ckmalloc +gpupool; the
 *        owner compares the allocations' bases), staged either way (IPC
 *        copies do not consult it, and +lci_no_put_signal in TESTOPTS sets
 *        it); network none, not staged; staged none, staged. The Makefile
 *        also checks
 *        reconverse's +region_verbose line for the path;
 *   -twogpus  PEs 0 and 1 must be in one process on two devices;
 *   -xdev     B on another device than the owner PE's;
 *   -ckmalloc A's memory from CkDeviceMalloc (and B's, under +gpupool);
 *   -r N      rounds (default 4).
 * Under +gpupool without -ckmalloc, B's CkRegion::alloc aborts with the
 * refusal P41's message (the Makefile's expect_abort line).
 * It prints "region_device: skipped: <reason>" and exits 0 under
 * +region_messages with expect= (a path of Converse's), when a PE sees no
 * device, when the devices a case needs are not visible or not peers, when
 * nodes=N is given and the processes are on another number of hosts (a
 * launcher that spreads them over the job's nodes), or, for expect=ipc, when
 * an origin process on the owner's host does not see the owner's devices.
 */
#include "region_device.decl.h"
#include "rdshim.h"
#include "ckpersistent-impl.h"  // CkPersistentMessageMode; CkPersistentUseMockDeviceForTest
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_E eProxy;
/*readonly*/ int nElems;
/*readonly*/ int rounds;
/*readonly*/ int ckMalloc;

static const size_t SA = 1 << 16;  // A's piece
static const size_t SB = 4000;     // B's piece
static std::string caseName;       // the arguments, for messages (initCase, every process)

// once per process: the case's name, and the mock device operations
void initCase() {
  char** argv = CkGetArgv();
  for (int k = 1; argv[k] != nullptr; k++)
    caseName += (caseName.empty() ? "" : " ") + std::string(argv[k]);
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
  if (p == nullptr) CkAbort("region_device %s: no device memory (%zu bytes on device %d)\n", caseName.c_str(), n, dev);
  return p;
}
// A kernel checks bytes [0, n) of piece i of region "AB"[region] in round r.
static void devCheck(const void* p, size_t n, int region, int r, int i, int dev, const char* where) {
  long long first;
  int got;
  unsigned long long bad = rdCheck(p, 0, n, region, r, i, dev, &first, &got);
  if (bad != 0)
    CkAbort("region_device %s: %s: region %c, round %d, piece %d: %llu of %zu bytes wrong, the first at %lld is %d, "
            "expected %u\n",
            caseName.c_str(), where, "AB"[region], r, i, bad, n, first, got, rdPat(region, r, i, (size_t)first));
}
static void hostCheck(const uint8_t* p, size_t n, int region, int r, int i, const char* where) {
  for (size_t k = 0; k < n; k++)
    if (p[k] != rdPat(region, r, i, k))
      CkAbort("region_device %s: %s: region %c, round %d, piece %d, byte %zu is %u, expected %u\n", caseName.c_str(),
              where, "AB"[region], r, i, k, p[k], rdPat(region, r, i, k));
}

enum Expect { ANY, IPC, NETWORK, STAGED };

class Main : public CBase_Main {
  int procs = 0, nodes = 0, expectPath = ANY, reports = 0, origins = 0, infos = 0;
  int allocs = 0;  // distinct device allocations holding A and B (the owner's setup)
  bool twoGpus = false, xdev = false;
  struct Report {
    int pe, mappings, staged;
  };
  std::vector<Report> unchecked;  // path reports that arrived before allocs
  struct PeInfo {
    int node, host, cur, peerOk;
    std::vector<CmiUInt8> keys;
  };
  std::vector<PeInfo> pes;

  void skip(const char* why) {
    CkPrintf("region_device: skipped: %s\n", why);
    CkExit();
  }
  static bool sees(const PeInfo& p, CmiUInt8 key) {
    for (CmiUInt8 k : p.keys)
      if (k == key) return true;
    return false;
  }

public:
  Main(CkArgMsg* m) {
    rounds = 4;
    ckMalloc = 0;
    for (int k = 1; k < m->argc; k++) {
      const char* a = m->argv[k];
      if (!strcmp(a, "-r") && k + 1 < m->argc) rounds = atoi(m->argv[++k]);
      else if (!strcmp(a, "-twogpus")) twoGpus = true;
      else if (!strcmp(a, "-xdev")) xdev = true;
      else if (!strcmp(a, "-ckmalloc")) ckMalloc = 1;
      else if (!strcmp(a, "expect=ipc")) expectPath = IPC;
      else if (!strcmp(a, "expect=network")) expectPath = NETWORK;
      else if (!strcmp(a, "expect=staged")) expectPath = STAGED;
      else if (!strncmp(a, "procs=", 6)) procs = atoi(a + 6);
      else if (!strncmp(a, "nodes=", 6)) nodes = atoi(a + 6);
      else CkAbort("region_device: unknown argument %s\n", a);
    }
    delete m;
    mainProxy = thisProxy;
    nElems = CkNumPes();
    eProxy = CProxy_E::ckNew();
    CkPrintf("region_device %s: %d processes on %d hosts, %d PEs, %d rounds\n", caseName.c_str(), CkNumNodes(),
             CmiNumPhysicalNodes(), CkNumPes(), rounds);
    if (procs > 0 && CkNumNodes() != procs)
      CkAbort("region_device %s: %d processes, expected %d\n", caseName.c_str(), CkNumNodes(), procs);
    if (nodes > 0 && CmiNumPhysicalNodes() != nodes) {
      char why[128];
      snprintf(why, sizeof(why), "the case needs %d host%s and its processes are on %d", nodes, nodes == 1 ? "" : "s",
               CmiNumPhysicalNodes());
      skip(why);
      return;
    }
    if (expectPath != ANY && CkNumNodes() < 2)
      CkAbort("region_device %s: expect= needs 2 processes\n", caseName.c_str());
#if !CMK_GPU
    if (ckMalloc) {
      skip("-ckmalloc needs a CUDA or HIP build (CkDeviceMalloc)");
      return;
    }
#endif
    if (ops() == nullptr) {
      skip("reconverse has no device operations in this build (built without CUDA or HIP)");
      return;
    }
    if (CkPersistentMessageMode() && expectPath != ANY) {
      skip("expect= names a path of Converse's; under +region_messages the transfers through an array element's "
           "regions are messages");
      return;
    }
    pes.resize(CkNumPes());
    CProxy_Info::ckNew();
  }

  // each PE's devices (Info), then the case's conditions
  void info(int pe, int node, int host, int cur, int peerOk, int nkeys, CmiUInt8* keys) {
    pes[pe] = PeInfo{node, host, cur, peerOk, std::vector<CmiUInt8>(keys, keys + nkeys)};
    if (++infos < CkNumPes()) return;
    char why[200];
    for (int p = 0; p < CkNumPes(); p++)
      if (pes[p].keys.empty() || pes[p].cur < 0) {
        snprintf(why, sizeof(why), "PE %d sees no device", p);
        return skip(why);
      }
    const PeInfo& o = pes[0];
    if (twoGpus) {
      if (CkNumPes() < 2 || pes[1].node != 0)
        CkAbort("region_device %s: -twogpus needs PEs 0 and 1 in one process\n", caseName.c_str());
      if (o.keys.size() < 2) {
        snprintf(why, sizeof(why), "-twogpus: the process sees %zu device(s)", o.keys.size());
        return skip(why);
      }
      if (pes[1].cur == o.cur) return skip("-twogpus: PEs 0 and 1 are on the same device");
    }
    int devB = o.cur;
    if (xdev) {
      if (o.keys.size() < 2) {
        snprintf(why, sizeof(why), "-xdev: the owner's process sees %zu device(s)", o.keys.size());
        return skip(why);
      }
      devB = (o.cur + 1) % (int)o.keys.size();
    }
    if ((twoGpus || xdev) && !o.peerOk) return skip("the owner's process has no peer access between its devices");
    if (expectPath == IPC) {
      bool any = false;
      for (int p = 0; p < CkNumPes(); p++) {
        if (pes[p].node == 0 || pes[p].host != o.host) continue;
        any = true;
        if (!sees(pes[p], o.keys[o.cur]) || !sees(pes[p], o.keys[devB])) {
          snprintf(why, sizeof(why), "expect=ipc: PE %d (process %d) does not see the owner's devices", p,
                   pes[p].node);
          return skip(why);
        }
        if (!pes[p].peerOk) {
          snprintf(why, sizeof(why), "expect=ipc: process %d has no peer access between its devices", pes[p].node);
          return skip(why);
        }
      }
      if (!any) CkAbort("region_device %s: expect=ipc needs another process on the owner's host\n", caseName.c_str());
    }
    CkPrintf("region_device %s: the owner (PE 0) is on device %d of %zu; A on device %d, B on device %d%s\n",
             caseName.c_str(), o.cur, o.keys.size(), o.cur, devB, ckMalloc ? ", A from CkDeviceMalloc" : "");
    for (int i = 0; i < nElems; i++) eProxy[i].insert(i);
    eProxy.doneInserting();
    eProxy[0].setup(devB);
  }
  void checkPath(const Report& p) {
    const bool ok = expectPath == ANY || (expectPath == IPC && p.mappings == allocs) ||
                    (expectPath == NETWORK && p.mappings == 0 && !p.staged) ||
                    (expectPath == STAGED && p.mappings == 0 && p.staged);
    if (!ok)
      CkAbort("region_device %s: PE %d: %d IPC mappings (A and B in %d allocations), staged %d, not the expected "
              "path\n",
              caseName.c_str(), p.pe, p.mappings, allocs, p.staged);
  }
  // the owner's setup: A and B are in n distinct device allocations
  void allocations(int n) {
    allocs = n;
    for (const Report& p : unchecked) checkPath(p);
    unchecked.clear();
  }
  // an origin in another process than the owner's, after its first puts
  void path(int pe, int mappings, int staged) {
    reports++;
    CkPrintf("region_device %s: PE %d (process %d) holds %d IPC mappings, staged %d\n", caseName.c_str(), pe,
             CkNodeOf(pe), mappings, staged);
    if (allocs == 0) unchecked.push_back(Report{pe, mappings, staged});
    else checkPath(Report{pe, mappings, staged});
  }
  void originDone(int) {
    if (++origins == nElems) eProxy[0].teardown();
  }
  void ownerDone() {
    if (expectPath != ANY && reports == 0)
      CkAbort("region_device %s: no origin in another process reported its path\n", caseName.c_str());
    CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }
  void quiet() {
    if (allocs == 0) CkAbort("region_device %s: the owner did not report its allocations\n", caseName.c_str());
    CkPrintf("region_device %s: PASS (%d rounds; %d origins in other processes reported the path)\n",
             caseName.c_str(), rounds, reports);
    CkExit();
  }
};

class Info : public CBase_Info {
public:
  Info() {
    const CmiDeviceOps* o = ops();
    const int n = rdDeviceCount();
    std::vector<CmiUInt8> keys;
    int peerOk = 1;
    for (int d = 0; d < n; d++) {
      keys.push_back(o->deviceKey(d));
      for (int e = 0; e < n; e++) peerOk = peerOk && rdCanAccessPeer(d, e);
    }
    mainProxy.info(CkMyPe(), CkMyNode(), CmiPhysicalNodeID(CkMyPe()), n > 0 ? rdCurrentDevice() : -1, peerOk,
                   (int)keys.size(), keys.data());
  }
};

class E : public CBase_E {
  // origin
  CkTarget tA, tB;
  CkCounter pl, gl;  // .local of the A put and of the A get
  void* srcA = nullptr;
  void* dstA = nullptr;
  std::vector<uint8_t> srcB, dstB;
  int dev;  // this PE's device
  int goRound = 0, phase = 0, pending = 0;
  // owner (element 0)
  CkRegion regA, regB;
  CkCounter cA, cB;
  void* abuf = nullptr;
  void* bbuf = nullptr;  // B's memory under -ckmalloc +gpupool, else B is from CkRegion::alloc
  int devA = 0, devB = 0, firedA = 0, firedB = 0, ownerRound = 0, destroys = 0;

  CkCallback cb(int ep) const { return CkCallback(ep, thisProxy[thisIndex]); }
  static int roundOf(CkDataMsg* m) {
    uint32_t r;
    memcpy(&r, m->getData(), sizeof(r));
    delete m;
    return (int)r;
  }

public:
  E() : srcB(SB), dstB(SB) {
    dev = rdCurrentDevice();
    srcA = devAlloc(SA, dev);
    dstA = devAlloc(SA, dev);
    pl = CkCounter(1, cb(CkIndex_E::putLocal(NULL)), CkCounter::AutoRearm);
    gl = CkCounter(1, cb(CkIndex_E::getLocal(NULL)), CkCounter::AutoRearm);
  }
  E(CkMigrateMessage* m) : CBase_E(m) {}
  ~E() {
    rdFree(srcA);
    rdFree(dstA);
  }

  // owner
  void setup(int devB_) {
    const size_t n = (size_t)nElems * SA;
    devA = dev;
    devB = devB_;
#if CMK_GPU
    abuf = ckMalloc ? CkDeviceMalloc(n) : devAlloc(n, devA);
#else
    abuf = devAlloc(n, devA);
#endif
    regA = CkRegion(abuf, n, CkMem::Device, devA);
#if CMK_GPU
    if (ckMalloc && CkDevicePoolOn()) {
      if (devB != devA) CkAbort("region_device %s: -xdev with -ckmalloc +gpupool\n", caseName.c_str());
      bbuf = CkDeviceMalloc((size_t)nElems * SB);
      regB = CkRegion(bbuf, (size_t)nElems * SB, CkMem::Device, devB);
    } else
#endif
      regB = CkRegion::alloc((size_t)nElems * SB, CkMem::Device, devB);
    if (ops()->pointerDevice(regB.data()) != devB)
      CkAbort("region_device %s: region B on device %d is memory of device %d\n", caseName.c_str(), devB,
              ops()->pointerDevice(regB.data()));
    uintptr_t baseA = 0, baseB = 0;
    size_t bytes;
    if (ops()->allocationBase == nullptr || ops()->allocationBase(regA.data(), &baseA, &bytes) != 0 ||
        ops()->allocationBase(regB.data(), &baseB, &bytes) != 0)
      CkAbort("region_device %s: the device operations' allocationBase failed\n", caseName.c_str());
    mainProxy.allocations(baseA == baseB ? 1 : 2);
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
  // in the action of the round's second counter: kernels read what just landed
  void ownerCheck() {
    if (firedA <= ownerRound || firedB <= ownerRound) return;
    if (firedA != ownerRound + 1 || firedB != ownerRound + 1)
      CkAbort("region_device %s: rounds %d and %d fired, expected %d\n", caseName.c_str(), firedA, firedB,
              ownerRound + 1);
    ownerRound++;
    for (int i = 0; i < nElems; i++) {
      devCheck((char*)regA.data() + i * SA, SA, 0, ownerRound, i, devA, "the owner's action");
      devCheck((char*)regB.data() + i * SB, SB, 1, ownerRound, i, devB, "the owner's action");
    }
    cA.rearm(nElems);
    cB.rearm(nElems);
    eProxy.go(ownerRound + 1);
  }
  void teardown() {
    regA.destroy(cb(CkIndex_E::destroyed()));
    regB.destroy(cb(CkIndex_E::destroyed()));
    cA.destroy(cb(CkIndex_E::destroyed()));
    cB.destroy(cb(CkIndex_E::destroyed()));
  }
  void destroyed() {
    if (++destroys < 4) return;
#if CMK_GPU
    if (ckMalloc) CkDeviceFree(abuf);
    else rdFree(abuf);
    if (bbuf != nullptr) CkDeviceFree(bbuf);
    bbuf = nullptr;
#else
    rdFree(abuf);
#endif
    abuf = nullptr;
    mainProxy.ownerDone();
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
    if (--pending < 0) CkAbort("region_device %s: element %d: a completion too many\n", caseName.c_str(), thisIndex);
    advance();
  }
  void advance() {
    if (pending > 0 || goRound == 0) return;
    const int r = goRound;
    void* s = rdStream();
    if (phase == 0) {  // read back the previous round
      phase = 1;
      if (r > 1) {
        pending = 2;
        rdClear(dstA, SA, s);
        memset(dstB.data(), 0, SB);
        CkGet(dstA, SA, tA, CkPutOpts().stream(s).local(&gl));
        CkGet(dstB.data(), SB, tB, CkPutOpts().stream(s).done(cb(CkIndex_E::getDone())));
        return;
      }
    }
    if (phase == 1) {
      if (r > 1) {
        devCheck(dstA, SA, 0, r - 1, thisIndex, dev, "the origin's get");
        hostCheck(dstB.data(), SB, 1, r - 1, thisIndex, "the origin's get");
      }
      phase = 2;
      if (r <= rounds) {
        rdFill(srcA, SA, 0, r, thisIndex, 0, s);
        for (size_t k = 0; k < SB; k++) srcB[k] = rdPat(1, r, thisIndex, k);
        pending = 2;
        CkPutOpts oa, ob;
        if (r % 2) oa.stream(s);
        else {
          rdSync(s);  // the default stream: the fill must be complete
          ob.stream(s);
        }
        CkPut(tA, srcA, SA, oa.local(&pl));
        CkPut(tB, srcB.data(), SB, ob.done(cb(CkIndex_E::putDone())));
        if (r == 1 && CkMyNode() != 0)
          mainProxy.path(CkMyPe(), CmiRegionDeviceIpcMappings(), CmiRegionPutMessageMaxBytes() == SIZE_MAX);
        return;
      }
    }
    goRound = 0;
    if (r > rounds) mainProxy.originDone(thisIndex);
  }
};

#include "region_device.def.h"
