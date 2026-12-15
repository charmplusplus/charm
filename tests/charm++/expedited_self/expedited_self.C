// An [expedited] entry method runs ahead of the ordinary messages queued on
// its PE, also when it is sent to the sender's own PE.
//
// Self phases: a chare (one per PE), every group branch and every array
// element (two per PE) runs start(), which sends K ordinary entry methods to
// itself and then one [expedited] entry method to itself. The expedited one
// must run before any of the K, which must run in the order sent.
//
// Peer phase (PE 0 and PE 1 in one process): branch 1 holds its PE until
// branch 0 has sent it K ordinary entry methods and then one [expedited] one,
// so all are queued on PE 1 when hold returns; the expedited one must run
// first.
//
// Poll phases: branch 0 runs an [expedited] entry method that re-sends itself
// to PE 0 until a flag is set. Once the loop runs, another PE sends PE 0 an
// [expedited] message that sets the flag: PE 1 in the same process, then a PE
// in another process. The loop's self-sends must not keep that message from
// running.
//
// Each object aborts as soon as it sees the wrong order. Phases are separated
// by quiescence, and a phase that has not ended after WATCHDOG_S seconds
// aborts, naming the phase.
//
// Not meaningful with +randomized_msgq, which ignores [expedited].

#include <atomic>
#include <cstdint>
#include <vector>
#include "expedited_self.decl.h"

CProxy_G gProxy;
CProxy_A aProxy;

static const int K = 8;  // ordinary messages queued ahead of the expedited one
static const int WATCHDOG_S = 10;
enum Phase { PH_CHARE, PH_GROUP, PH_ARRAY, PH_PEER, PH_POLL_SAME, PH_POLL_OTHER, PH_COUNT };
static const char *phaseName[PH_COUNT] = {
    "chare", "group", "array", "group from another PE",
    "poll stopped from the same process", "poll stopped from another process"};

// Set by the sending branch after its burst, for a target in its process.
static std::atomic<int> burstSent{0};

// The running phase, on PE 0 (Main and the watchdog).
static int currentPhase = -1;
// Self-sends of the last poll phase's loop, on PE 0.
static long spins = 0;

static void watchdog(void *arg, double) {
  const int p = (int)(intptr_t)arg;
  if (p == currentPhase)
    CkAbort("expedited_self: FAIL the %s phase did not end within %d s", phaseName[p], WATCHDOG_S);
}

// Ordering state of one object.
struct Tracker {
  int ran = 0, fastAt = -1, kind = 0;
  bool inOrder = true;
  void reset(int k) {
    ran = 0;
    fastAt = -1;
    inOrder = true;
    kind = k;
  }
  void plain(int i) {
    if (i != ran) inOrder = false;
    ran++;
    check();
  }
  void fast() {
    if (fastAt >= 0) CkAbort("expedited_self: %s fast() ran twice on PE %d", phaseName[kind], CkMyPe());
    fastAt = ran;
    check();
  }
  void check() {
    if (!inOrder)
      CkAbort("expedited_self: FAIL %s on PE %d: the %d ordinary messages ran out of order",
              phaseName[kind], CkMyPe(), K);
    if (fastAt > 0)
      CkAbort("expedited_self: FAIL %s on PE %d: the expedited message ran after %d of the %d "
              "ordinary messages queued before it",
              phaseName[kind], CkMyPe(), fastAt, K);
  }
};

class Main : public CBase_Main {
  int phase = 0;
  std::vector<CProxy_C> chares;

  static bool applies(int p) {
    switch (p) {
      case PH_PEER:
      case PH_POLL_SAME:
        return CkNodeSize(0) > 1;
      case PH_POLL_OTHER:
        return CkNumNodes() > 1;
      default:
        return true;
    }
  }

 public:
  Main(CkArgMsg *m) {
    delete m;
    for (int pe = 0; pe < CkNumPes(); pe++) {
      CkChareID cid;
      CProxy_C::ckNew(&cid, pe);
      chares.push_back(CProxy_C(cid));
    }
    gProxy = CProxy_G::ckNew();
    aProxy = CProxy_A::ckNew(2 * CkNumPes());
    CkPrintf("expedited_self: %d PEs in %d processes, K=%d\n", CkNumPes(), CkNumNodes(), K);
    CkStartQD(CkCallback(CkIndex_Main::startPhase(), thisProxy));
  }

  // Runs at quiescence: the previous phase, if any, has ended.
  void startPhase() {
    if (currentPhase == PH_POLL_SAME || currentPhase == PH_POLL_OTHER)
      CkPrintf("expedited_self: %s: passed after %ld self-sends\n", phaseName[currentPhase], spins);
    else if (currentPhase >= 0)
      CkPrintf("expedited_self: %s: passed\n", phaseName[currentPhase]);
    while (phase < PH_COUNT && !applies(phase)) phase++;
    if (phase == PH_COUNT) {
      CkPrintf("expedited_self: PASS\n");
      CkExit();
      return;
    }
    currentPhase = phase;
    CcdCallFnAfter(watchdog, (void *)(intptr_t)phase, WATCHDOG_S * 1000.0);
    switch (phase) {
      case PH_CHARE:
        for (auto &c : chares) c.start();
        break;
      case PH_GROUP:
        gProxy.start();
        break;
      case PH_ARRAY:
        aProxy.start();
        break;
      case PH_PEER:
        gProxy[1].hold(0);
        break;
      case PH_POLL_SAME:
        gProxy[0].pollStart(1);
        break;
      case PH_POLL_OTHER:
        gProxy[0].pollStart(CkNumPes() - 1);
        break;
    }
    phase++;
    CkStartQD(CkCallback(CkIndex_Main::startPhase(), thisProxy));
  }
};

class C : public CBase_C {
  Tracker t;

 public:
  C() {}
  void start() {
    t.reset(PH_CHARE);
    for (int i = 0; i < K; i++) thisProxy.plain(i);
    thisProxy.fast();
  }
  void plain(int i) { t.plain(i); }
  void fast() { t.fast(); }
};

class G : public CBase_G {
  Tracker t;
  bool stopped = false;
  int stopper = -1;

 public:
  G() {}
  void start() {
    t.reset(PH_GROUP);
    for (int i = 0; i < K; i++) thisProxy[CkMyPe()].plain(i);
    thisProxy[CkMyPe()].fast();
  }
  void plain(int i) { t.plain(i); }
  void fast() { t.fast(); }

  // peer phase, on the target q. Under +old-scheduler this passes only while the
  // 9 messages plus other thread-queue arrivals stay within +thread_queue_max
  // (default 16): past that it gives CsdSchedQueue a turn.
  void hold(int sender) {
    t.reset(PH_PEER);
    burstSent.store(0);
    thisProxy[sender].burst(CkMyPe());
    while (burstSent.load(std::memory_order_acquire) == 0) {
    }
  }
  // peer phase, on the sender p
  void burst(int target) {
    for (int i = 0; i < K; i++) thisProxy[target].plain(i);
    thisProxy[target].fast();
    burstSent.store(1, std::memory_order_release);
  }

  // poll phases, on PE 0
  void pollStart(int pe) {
    stopped = false;
    spins = 0;
    stopper = pe;
    thisProxy[CkMyPe()].spin();
  }
  void spin() {
    if (stopped) return;
    if (spins++ == 0) thisProxy[stopper].sendStop();  // the loop is running
    thisProxy[CkMyPe()].spin();
  }
  void stop() { stopped = true; }
  // poll phases, on the stopper
  void sendStop() { thisProxy[0].stop(); }
};

class A : public CBase_A {
  Tracker t;

 public:
  A() {}
  A(CkMigrateMessage *m) : CBase_A(m) {}
  void start() {
    t.reset(PH_ARRAY);
    for (int i = 0; i < K; i++) thisProxy[thisIndex].plain(i);
    thisProxy[thisIndex].fast();
  }
  void plain(int i) { t.plain(i); }
  void fast() { t.fast(); }
};

#include "expedited_self.def.h"
