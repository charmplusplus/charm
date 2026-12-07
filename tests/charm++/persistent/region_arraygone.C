/* region_arraygone: arrays destroyed whole while a region's teardown is under
 * way. Each mode ends with quiescence, which must fire (a 20 s timer aborts
 * otherwise).
 *
 * Usage: region_arraygone [mode|all]
 *
 * In control and spin an owner outside an array destroys its region and
 * counter while the array of its origins is destroyed whole. The owner is the
 * branch on PE 0 of a group, with a region of one piece per origin and a
 * counter with no action. The origins are the elements of an array A, element
 * k on PE k + 1 (one element, on PE 0, with one PE); each puts once into its
 * piece. Quiescence starts once the region's destroy has completed.
 *
 *   control  the owner destroys the region and the counter at once; A is
 *            destroyed from the region's destroy callback.
 *   spin     the main chare sends the owner "spin 0.3 s, then destroy", then
 *            destroys A whole. The other PEs destroy A during the spin, so the
 *            owner's detaches reach PEs where A is gone, and the elements'
 *            deletion notices answer the destroy.
 *
 *   owner_gone  the owner is element 0 of an array O, on PE 0, with a region
 *            from CkRegion::alloc; the origin, element 0 of A on the last PE,
 *            puts once. After quiescence the main chare destroys O whole; O's
 *            element spins 0.4 s in its destructor before its region's
 *            teardown sends the detach. 0.1 s after the destroy the origin
 *            puts again (a misuse): O is gone on the origin's PE and the
 *            detach has not arrived. Run with +balancer and +LBCommOn, the put
 *            must not read O's freed location manager for the load balancer's
 *            edge. Quiescence starts after the put.
 *            The wait for quiescence before the destroy avoids a race in the
 *            runtime: a message that reaches a PE after a group is destroyed
 *            there stays in the group table and keeps its quiescence count,
 *            and an array destroyed right after its creation can still have
 *            such messages on their way (CkReductionMgr::AddToInactiveList,
 *            CkArray::remoteDoneInserting).
 */
#include "region_arraygone.decl.h"
#include <cstring>
#include <string>
#include <vector>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ int nOrigins;

enum Mode { CONTROL, SPIN, OWNER_GONE, NMODES };
static const char* modeNames[NMODES] = {"control", "spin", "owner_gone"};
static const size_t B = 4096;
static inline int originPe(int k) { return (k + 1) % CkNumPes(); }

// The quiescence detection pending (PE 0 only), or -1, and its mode.
static int qdPending = -1, qdMode = -1;
static void watchdog(void* arg, double) {
  if (qdPending == (int)(intptr_t)arg)
    CkAbort("region_arraygone: %s: no quiescence 20 s after it was started (a message held in a group table?)\n",
            modeNames[qdMode]);
}

class Main : public CBase_Main {
  std::vector<int> modes;
  size_t next = 0;
  int cur = -1, freed = 0, qdSeq = 0;
  CProxy_Own own;
  CProxy_A origins;
  CProxy_O owners;

  void startQD(const CkCallback& cb) {
    qdPending = ++qdSeq;
    qdMode = cur;
    CcdCallFnAfter(watchdog, (void*)(intptr_t)qdPending, 20000.0);
    CkStartQD(cb);
  }
  void startQD() { startQD(CkCallback(CkIndex_Main::quiet(), thisProxy)); }

public:
  Main(CkArgMsg* m) {
    nOrigins = CkNumPes() > 1 ? CkNumPes() - 1 : 1;
    std::string which = m->argc > 1 ? m->argv[1] : "all";
    for (int k = 0; k < NMODES; k++)
      if (which == "all" || which == modeNames[k]) modes.push_back(k);
    if (modes.empty()) CkAbort("region_arraygone: unknown mode %s\n", which.c_str());
    delete m;
    mainProxy = thisProxy;
    CkPrintf("region_arraygone: %d PEs, %d origins\n", CkNumPes(), nOrigins);
    runNext();
  }
  void runNext() {
    if (next == modes.size()) {
      CkPrintf("region_arraygone: all modes passed\n");
      CkExit();
      return;
    }
    cur = modes[next++];
    freed = 0;
    origins = CProxy_A::ckNew();
    if (cur == OWNER_GONE) {
      origins[0].insert(CkNumPes() - 1);
      origins.doneInserting();
      owners = CProxy_O::ckNew();
      owners[0].insert(origins, 0, 0);  // on PE 0
      owners.doneInserting();
      return;
    }
    for (int k = 0; k < nOrigins; k++) origins[k].insert(originPe(k));
    origins.doneInserting();
    own = CProxy_Own::ckNew();
    own[0].setup(origins);
  }
  // an origin's source may be reused: its put is complete there
  void sourceFree() {
    if (cur == OWNER_GONE) {
      if (++freed == 1) {
        startQD(CkCallback(CkIndex_Main::ownersSettled(), thisProxy));
      } else {
        startQD();  // the late put's source is free
      }
      return;
    }
    if (++freed < nOrigins) return;
    if (cur == SPIN) {
      own[0].destroyAfter(0.3);
      CProxy_CkArray(origins.ckGetArrayID()).ckDestroy();
    } else {
      own[0].destroyAfter(0.0);
    }
  }
  // owner_gone: O's creation has settled (see the header)
  void ownersSettled() {
    qdPending = -1;
    CProxy_CkArray(owners.ckGetArrayID()).ckDestroy();
    origins[0].putLater();
  }
  void destroyed() {
    if (cur == CONTROL) CProxy_CkArray(origins.ckGetArrayID()).ckDestroy();
    startQD();
  }
  void quiet() {
    qdPending = -1;
    CkPrintf("region_arraygone: %s passed\n", modeNames[cur]);
    runNext();
  }
};

class Own : public CBase_Own {
  std::vector<char> buf;
  CkRegion reg;
  CkCounter ctr;

public:
  Own() {}
  void setup(CProxy_A origins) {
    buf.assign(nOrigins * B, 0);
    reg = CkRegion(buf.data(), buf.size());
    for (int k = 0; k < nOrigins; k++) reg.addPiece(k * B, B);
    ctr = CkCounter(nOrigins);
    for (int k = 0; k < nOrigins; k++) origins[k].takeTarget(k, reg.target(k, ctr, origins[k]));
  }
  void destroyAfter(double seconds) {
    const double end = CkWallTimer() + seconds;
    while (CkWallTimer() < end) {
    }
    reg.destroy(CkCallback(CkIndex_Own::destroyed(), thisProxy[CkMyPe()]));
    ctr.destroy();
  }
  // every put has landed
  void destroyed() {
    for (int k = 0; k < nOrigins; k++)
      for (size_t i = 0; i < B; i++)
        if (buf[k * B + i] != (char)(k + 1))
          CkAbort("region_arraygone: piece %d, byte %zu is %d, expected %d\n", k, i, buf[k * B + i], k + 1);
    mainProxy.destroyed();
  }
};

// owner_gone: the owner
class O : public CBase_O {
  CkRegion reg;

public:
  O(CProxy_A origins, int k) {
    reg = CkRegion::alloc(B);
    reg.addPiece(0, B);
    origins[k].takeTarget(k, reg.target(0, origins[k]));
  }
  O(CkMigrateMessage*) {}
  // before reg's destructor starts the teardown
  ~O() {
    const double end = CkWallTimer() + 0.4;
    while (CkWallTimer() < end) {
    }
  }
};

static void wakeFn(void* a, double);

class A : public CBase_A {
  CkTarget tgt;
  std::vector<char> src;

public:
  A() {}
  A(CkMigrateMessage*) {}
  void takeTarget(int k, CkTarget t) {
    tgt = t;
    src.assign(B, (char)(k + 1));
    CkPut(tgt, src.data(), B, CkPutOpts().done(CkCallback(CkIndex_Main::sourceFree(), mainProxy)));
  }
  // owner_gone: the owner's array is destroyed on this PE by the time wakeFn runs
  void putLater() { CcdCallFnAfter(wakeFn, this, 100.0); }
  void wake() { thisProxy[thisIndex].putNow(); }
  void putNow() { CkPut(tgt, src.data(), B, CkPutOpts().done(CkCallback(CkIndex_Main::sourceFree(), mainProxy))); }
};

static void wakeFn(void* a, double) { static_cast<A*>(a)->wake(); }

#include "region_arraygone.def.h"
