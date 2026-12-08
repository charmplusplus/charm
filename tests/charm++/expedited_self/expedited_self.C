// An [expedited] entry method runs ahead of the ordinary messages queued on
// its PE, also when it is sent to the sender's own PE.
//
// Self phases: a chare (one per PE), every group branch and every array
// element (two per PE) runs start(), which sends K ordinary entry methods to
// itself and then one [expedited] entry method to itself. The expedited one
// must run before any of the K, which must run in the order sent.
//
// Peer phase: group branch q holds its PE while branch p sends it K ordinary
// entry methods and then one [expedited] one; all are queued on q when hold
// returns, and the expedited one must run first. The order is checked only
// when p and q share a process (q waits until p has sent all of them);
// messages from another process can reach q's queues one at a time, so there
// the test only checks that every message arrives.
//
// Not meaningful with +randomized_msgq, which ignores [expedited].

#include <atomic>
#include <vector>
#include "expedited_self.decl.h"

CProxy_Main mainProxy;
CProxy_G gProxy;
CProxy_A aProxy;

static const int K = 8;  // ordinary messages queued ahead of the expedited one
enum Kind { KIND_CHARE, KIND_GROUP, KIND_ARRAY, KIND_PEER, NKINDS };
static const char *kindName[NKINDS] = {"chare", "group", "array", "group from another PE"};

// Set by the sending branch after its burst, for a target in its process.
static std::atomic<int> burstSent{0};

// Ordering state of one object; reports to Main once fast and all K ran.
struct Tracker {
  int ran = 0, fastAt = -1;
  bool inOrder = true, strict = true;
  int kind = 0;
  void reset(int k, bool s) {
    ran = 0;
    fastAt = -1;
    inOrder = true;
    strict = s;
    kind = k;
  }
  void plain(int i) {
    if (i != ran) inOrder = false;
    ran++;
    check();
  }
  void fast() {
    if (fastAt >= 0) CkAbort("expedited_self: %s fast() ran twice on PE %d", kindName[kind], CkMyPe());
    fastAt = ran;
    check();
  }
  void check() {
    if (ran == K && fastAt >= 0) mainProxy.report(kind, CkMyPe(), fastAt, inOrder, strict);
  }
};

class Main : public CBase_Main {
  int phase = 0, replies = 0, expected = 0, failures = 0;
  std::vector<CProxy_C> chares;
  std::vector<int> peerTargets;

 public:
  Main(CkArgMsg *m) {
    delete m;
    mainProxy = thisProxy;
    for (int pe = 0; pe < CkNumPes(); pe++) {
      CkChareID cid;
      CProxy_C::ckNew(&cid, pe);
      chares.push_back(CProxy_C(cid));
    }
    gProxy = CProxy_G::ckNew();
    aProxy = CProxy_A::ckNew(2 * CkNumPes());
    // peers of PE 0: one in its process (order checked), one in another
    // process (arrival checked)
    if (CkNodeSize(0) > 1) peerTargets.push_back(1);
    if (CkNumNodes() > 1) peerTargets.push_back(CkNumPes() - 1);
    CkPrintf("expedited_self: %d PEs in %d processes, K=%d\n", CkNumPes(), CkNumNodes(), K);
    CkStartQD(CkCallback(CkIndex_Main::startPhase(), thisProxy));
  }

  void startPhase() {
    replies = 0;
    switch (phase) {
      case KIND_CHARE:
        expected = CkNumPes();
        for (auto &c : chares) c.start();
        break;
      case KIND_GROUP:
        expected = CkNumPes();
        gProxy.start();
        break;
      case KIND_ARRAY:
        expected = 2 * CkNumPes();
        aProxy.start();
        break;
      case KIND_PEER:
        if (!peerTargets.empty()) {
          expected = 1;
          gProxy[peerTargets[0]].hold(0);
          break;
        }
        [[fallthrough]];  // one PE: no peer to test
      default:
        if (failures) CkAbort("expedited_self: %d failures", failures);
        CkPrintf("expedited_self: PASS\n");
        CkExit();
    }
  }

  void report(int kind, int pe, int fastAt, bool inOrder, bool strict) {
    if (!inOrder) {
      CkPrintf("expedited_self: FAIL %s on PE %d: the %d ordinary messages ran out of order\n",
               kindName[kind], pe, K);
      failures++;
    }
    if (fastAt != 0) {
      if (strict) {
        CkPrintf("expedited_self: FAIL %s on PE %d: the expedited message ran after %d of the %d "
                 "ordinary messages queued before it\n",
                 kindName[kind], pe, fastAt, K);
        failures++;
      } else {
        CkPrintf("expedited_self: note: %s on PE %d (another process): expedited ran after %d of %d\n",
                 kindName[kind], pe, fastAt, K);
      }
    }
    if (++replies < expected) return;
    if (kind == KIND_PEER)
      CkPrintf("expedited_self: %s: PE 0 to PE %d checked\n", kindName[kind], pe);
    else
      CkPrintf("expedited_self: %s: %d objects checked\n", kindName[kind], expected);
    if (kind == KIND_PEER) {
      peerTargets.erase(peerTargets.begin());
      if (!peerTargets.empty()) {
        replies = 0;
        gProxy[peerTargets[0]].hold(0);
        return;
      }
    }
    phase++;
    // the next phase starts once this one's messages are all gone
    CkStartQD(CkCallback(CkIndex_Main::startPhase(), thisProxy));
  }
};

class C : public CBase_C {
  Tracker t;

 public:
  C() {}
  void start() {
    t.reset(KIND_CHARE, true);
    for (int i = 0; i < K; i++) thisProxy.plain(i);
    thisProxy.fast();
  }
  void plain(int i) { t.plain(i); }
  void fast() { t.fast(); }
};

class G : public CBase_G {
  Tracker t;

 public:
  G() {}
  void start() {
    t.reset(KIND_GROUP, true);
    for (int i = 0; i < K; i++) thisProxy[CkMyPe()].plain(i);
    thisProxy[CkMyPe()].fast();
  }
  void plain(int i) { t.plain(i); }
  void fast() { t.fast(); }

  // peer phase, on the target q
  void hold(int sender) {
    const bool sameProcess = CkNodeOf(sender) == CkMyNode();
    t.reset(KIND_PEER, sameProcess);
    burstSent.store(0);
    thisProxy[sender].burst(CkMyPe());
    double start = CkWallTimer();
    if (sameProcess) {
      while (burstSent.load(std::memory_order_acquire) == 0) {
        if (CkWallTimer() - start > 30.0) CkAbort("expedited_self: PE %d never sent its burst", sender);
      }
    } else {
      while (CkWallTimer() - start < 0.05) {
      }
    }
  }
  // peer phase, on the sender p
  void burst(int target) {
    for (int i = 0; i < K; i++) thisProxy[target].plain(i);
    thisProxy[target].fast();
    burstSent.store(1, std::memory_order_release);
  }
};

class A : public CBase_A {
  Tracker t;

 public:
  A() {}
  A(CkMigrateMessage *m) : CBase_A(m) {}
  void start() {
    t.reset(KIND_ARRAY, true);
    for (int i = 0; i < K; i++) thisProxy[thisIndex].plain(i);
    thisProxy[thisIndex].fast();
  }
  void plain(int i) { t.plain(i); }
  void fast() { t.fast(); }
};

#include "expedited_self.def.h"
