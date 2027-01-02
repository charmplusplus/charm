/* region_safepoint: a migration that leaves from the element's own safe point
 * (cell M122, Kale's decision Q228). Run with +p2 +balancer RotateLB
 * +region_messages.
 *
 * E[0], on PE 0, owns a region of device memory (reconverse's mock device
 * operations: device memory is host memory) and does not join the
 * load-balancing step (usesAtSync = false). J[0], also on PE 0, joins it with
 * AtSync(), so that RotateLB runs; it migrates both to PE 1. E[0]'s migration
 * is parked in its location record while its window is closed
 * (ReadyMigrate(false)); E[0] then does its "device work" (writes the second
 * half of its region) and calls ReadyMigrate(true), and the migration leaves
 * from that call (CkLocRec::checkBufferedMigration), which M122 accepts. At
 * PE 1 E[0] checks its region's bytes. A migration of E[0] that does not leave
 * that way aborts with [combo M122]. The modes, by where the migration is
 * parked:
 *
 *   (none)   E[0] closes its window before the step: the order is parked
 *            (CkLocRec::recvMigrate).
 *   -posted  run with +LBAsync. E[0]'s window is open at the order, which
 *            posts the migration to the scheduler; E[0] closes its window
 *            before the posted migration runs (the test wraps that message's
 *            handler, to make the order of the two deterministic), so the
 *            posted migration is parked (CkLocRec::takeDeferredMove).
 *   -hold    Wr[0], on PE 1, puts into E[0]'s region; PE 0's test gate holds
 *            the owner's copy into the region, so E[0]'s window is open at the
 *            order but its migration waits for the migration hold. E[0] then
 *            closes its window and opens the gate: the copy completes, and the
 *            resumed migration is parked (CkLocRec::resumeDeferredMigration).
 *            The first half of the region (the put's) is checked at PE 1 too.
 *   -hold-after  as -hold, but E[0]'s window is closed at the order, which is
 *            parked there; E[0] works and calls ReadyMigrate(true) while the
 *            copy is still held, so the migration that left from that call
 *            waits for the hold (CkLocRec::deferredAtSafePoint); E[0] then
 *            opens the gate, and the migration resumes with the window open
 *            and must still count as leaving from the safe point.
 *
 * E[0] polls with messages to itself for the state it waits for. A CUDA or
 * HIP build prints "skipped" and exits.
 */
#include "region_safepoint.decl.h"
#include "ckpersistent-impl.h"  // CkPersistentUseMockDeviceForTest, the copy gate
#include <cstdio>
#include <cstring>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_E eProxy;
/*readonly*/ CProxy_J jProxy;
/*readonly*/ CProxy_Wr wProxy;
/*readonly*/ int mode;

enum { ORDER, POSTED, HOLD, HOLD_AFTER };
static const char* modeNames[] = {"order", "posted", "hold", "hold-after"};
static const int W = 64;  // ints in each half of E[0]'s region
static int putVal(int k) { return 1000 + k; }
static int workVal(int k) { return 5000 + k; }

static bool argGiven(const char* a) {
  for (char** v = CkGetArgv(); *v != nullptr; v++)
    if (strcmp(*v, a) == 0) return true;
  return false;
}

static bool closedAtPost = false;  // -posted, PE 0: the wrapper closed E[0]'s window

static void watchdog(void*, double) { CkAbort("region_safepoint: FAIL: not finished after 60 s\n"); }

class Main : public CBase_Main {
  int jPe = -1, ePe = -1;

 public:
  Main(CkArgMsg* m) {
    mainProxy = thisProxy;
    mode = ORDER;
    for (int a = 1; a < m->argc; a++) {
      if (!strcmp(m->argv[a], "-posted")) mode = POSTED;
      else if (!strcmp(m->argv[a], "-hold")) mode = HOLD;
      else if (!strcmp(m->argv[a], "-hold-after")) mode = HOLD_AFTER;
    }
    delete m;
#if CMK_GPU
    CkPrintf("region_safepoint: skipped (a CUDA or HIP build; the test uses the mock device)\n");
    CkExit();
    return;
#endif
    if (CkNumPes() < 2) CkAbort("region_safepoint: needs 2 PEs or more\n");
    if (!CkPersistentMessageMode()) CkAbort("region_safepoint: run it with +region_messages\n");
    CkPrintf("region_safepoint: %s\n", modeNames[mode]);
    CcdCallFnAfter(watchdog, nullptr, 60000.0);
    wProxy = CProxy_Wr::ckNew();
    if (mode == HOLD || mode == HOLD_AFTER) wProxy[0].insert(1);
    wProxy.doneInserting();
    jProxy = CProxy_J::ckNew();
    jProxy[0].insert(0);
    jProxy.doneInserting();
    eProxy = CProxy_E::ckNew();
    eProxy[0].insert(0);
    eProxy.doneInserting();
    eProxy[0].start();
  }
  // E[0] is set up (-hold: its copy is held): J[0] joins the step
  void eReady() { jProxy[0].start(); }
  void jResumed(int pe) {
    jPe = pe;
    maybeDone();
  }
  void eArrived(int pe) {
    ePe = pe;
    maybeDone();
  }
  void maybeDone() {
    if (jPe < 0 || ePe < 0) return;
    if (ePe == 0) CkAbort("region_safepoint: FAIL: E[0] did not migrate\n");
    CkPrintf("region_safepoint: %s: E[0] migrated from PE 0 to PE %d at its ReadyMigrate(true)\n", modeNames[mode],
             ePe);
    CkPrintf("region_safepoint: PASS\n");
    CkExit();
  }
};

class E : public CBase_E {
  CkRegion reg;
  CkCounter c;
  int stage = 0;  // -hold: 1 once the migration waits for the hold and the window is closed
  bool landedHere = false;

  CkCallback cbOf(int ep) const { return CkCallback(ep, thisProxy[thisIndex]); }
  void check(int from, int to, int (*val)(int), const char* what) const {
    const int* v = (const int*)reg.data();  // mock device memory is host memory
    for (int k = from; k < to; k++)
      if (v[k] != val(k - from))
        CkAbort("region_safepoint: FAIL: %s: %s: int %d is %d, expected %d\n", modeNames[mode], what, k, v[k],
                val(k - from));
  }
  // the device work on the region, then the end of the window
  void workAndGo() {
    int* v = (int*)reg.data();
    for (int k = 0; k < W; k++) v[W + k] = workVal(k);
    ReadyMigrate(true);  // the parked migration leaves when this entry method returns
  }

 public:
  E() {
    usesAtSync = false;  // E[0] does not join the step
    reg = CkRegion::alloc(2 * W * sizeof(int), CkMem::Device, 0);
    reg.addPiece(0, W * sizeof(int));
    memset(reg.data(), 0, 2 * W * sizeof(int));
  }
  E(CkMigrateMessage*) {}
  void pup(PUP::er& p) override {
    p | reg;
    p | c;
    p | stage;
    p | landedHere;
  }
  void start() {
    switch (mode) {
      case ORDER:
        ReadyMigrate(false);  // closed before the step
        mainProxy.eReady();
        break;
      case POSTED:
        mainProxy.eReady();
        break;
      case HOLD_AFTER:
        ReadyMigrate(false);  // closed before the step
        [[fallthrough]];
      case HOLD:
        CkPersistentGateCopiesForTest(1u << CkCopyOwnerPut);  // PE 0's gate; parkedHook tells Main
        c = CkCounter(1, cbOf(CkIndex_E::landed(NULL)));
        wProxy[0].takeTarget(reg.target(0, c, CkOrigin(wProxy[0])));
        break;
    }
    thisProxy[thisIndex].poll();
  }
  void poll() {
    CkLocRec* rec = getCkLocRec();
    if (CkMyPe() != 0) return;  // a poll that followed E[0] to its new PE
    switch (mode) {
      case ORDER:
        if (rec->lbOrderedTo >= 0) {  // the order is parked: the window was closed
          CkPrintf("region_safepoint: order: the migration to PE %d is parked; E[0] works, then ReadyMigrate(true)\n",
                   rec->lbOrderedTo);
          return workAndGo();
        }
        break;
      case POSTED:
        if (closedAtPost) {
          if (rec->pendingMigrateTo != -1 || rec->resumePosted)
            CkAbort("region_safepoint: FAIL: posted: the migration was not parked\n");
          CkPrintf("region_safepoint: posted: E[0] closed its window before the posted migration to PE %d ran; "
                   "it works, then ReadyMigrate(true)\n",
                   rec->lbOrderedTo);
          return workAndGo();
        }
        break;
      case HOLD:
        if (stage == 0 && rec->pendingMigrateTo != -1) {  // the migration waits for the hold
          ReadyMigrate(false);
          stage = 1;
          CkPrintf("region_safepoint: hold: the migration to PE %d waits for the hold; E[0] closes its window "
                   "and opens the gate\n",
                   rec->pendingMigrateTo);
          CkPersistentGateCopiesForTest(0);  // the copy completes, the hold is released
        } else if (stage == 1 && landedHere && rec->pendingMigrateTo == -1 && !rec->resumePosted) {
          CkPrintf("region_safepoint: hold: the resumed migration is parked; E[0] works, then ReadyMigrate(true)\n");
          return workAndGo();  // the resumed migration was parked: E[0] is still here
        }
        break;
      case HOLD_AFTER:
        if (stage == 0 && rec->lbOrderedTo >= 0) {  // parked at the order; the copy is still held
          CkPrintf("region_safepoint: hold-after: the migration to PE %d is parked; E[0] works, then "
                   "ReadyMigrate(true) with its copy still held\n",
                   rec->lbOrderedTo);
          stage = 1;
          thisProxy[thisIndex].poll();
          return workAndGo();
        }
        if (stage == 1 && rec->pendingMigrateTo != -1) {  // the migration that left from ReadyMigrate(true) waits
          CkPrintf("region_safepoint: hold-after: the migration waits for the hold; E[0] opens the gate\n");
          stage = 2;
          CkPersistentGateCopiesForTest(0);
          return;
        }
        if (stage == 2) return;
        break;
    }
    thisProxy[thisIndex].poll();
  }
  // -hold: the put's action
  void landed(CkDataMsg* m) {
    delete m;
    landedHere = true;
  }
  void ckJustMigrated() override {
    ArrayElement::ckJustMigrated();
    check(W, 2 * W, workVal, "the device work at the new PE");
    if (mode == HOLD || mode == HOLD_AFTER) check(0, W, putVal, "the put at the new PE");
    mainProxy.eArrived(CkMyPe());
  }
};

class J : public CBase_J {
 public:
  J() { usesAtSync = true; }
  J(CkMigrateMessage*) {}
  void start() { AtSync(); }
  void ResumeFromSync() override { mainProxy.jResumed(CkMyPe()); }
};

class Wr : public CBase_Wr {
  int src[W];

 public:
  Wr() { setMigratable(false); }
  Wr(CkMigrateMessage*) {}
  void takeTarget(CkTarget t) {
    for (int k = 0; k < W; k++) src[k] = putVal(k);
    CkPut(t, src, sizeof(src));
  }
};

// -posted: the migration the balancer posted (CkLocRec::recvMigrate under
// +LBAsync) is delivered by this handler; the wrapper closes E[0]'s window
// first, once its migration is ordered.
extern int _lbDeferredMoveHandlerIdx;  // cklocation.C
static CmiHandler postedHandler = nullptr;
static void postedWrapper(void* msg) {
  E* e = eProxy[0].ckLocal();
  if (e != nullptr && !closedAtPost && e->getCkLocRec()->lbOrderedTo >= 0) {
    e->ReadyMigrate(false);
    closedAtPost = true;
  }
  postedHandler(msg);
}

// -hold: PE 0's gate held the owner's copy into E[0]'s region
static void parkedHook(const CkObjId&, int kind) {
  if (kind == CkCopyOwnerPut) mainProxy.eReady();
}

void setUp() {
  setvbuf(stdout, nullptr, _IOLBF, 0);  // what was printed survives an abort
#if !CMK_GPU
  CkPersistentUseMockDeviceForTest();
  CkPersistentCopyParkedHookForTest = parkedHook;
  if (argGiven("-posted") && CmiHandlerToFunction(_lbDeferredMoveHandlerIdx) != postedWrapper) {
    postedHandler = CmiHandlerToFunction(_lbDeferredMoveHandlerIdx);
    CmiNumberHandler(_lbDeferredMoveHandlerIdx, postedWrapper);
  }
#endif
}

#include "region_safepoint.def.h"
