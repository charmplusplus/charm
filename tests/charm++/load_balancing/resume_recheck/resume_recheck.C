// A PE with no AtSync element starts the next load-balancing step when every
// registration it held through a step was released before its resume of that
// step, and the next step's kick reached it during that step (TreeLB, which
// holds no registration of its own through a step).
//
//   ./resume_recheck destroy|bound|ahead +pN +balancer RotateLB   (N >= 2)
//
// PEs must resume each on their own (no +LBSyncResume or +LBAsync): PE 0
// resumes the first step while PE 1 is held in it.
//
// E1 (array Elem), on PE 0, is the only AtSync element of the first step and
// is not migratable. H (array Holder), on PE 0, does not use AtSync and closes
// its migration window (ReadyMigrate(false)), so RotateLB's move of H to PE 1
// stays buffered: PE 0 resumes the first step, and PE 1, which has no element,
// stays in it until H's move is made or dropped. When PE 1's barrier fired,
// each location manager there took the step's registration, which its end
// receiver releases at PE 1's resume.
//
// Once E1 has been resumed on PE 0, Main releases every such registration on
// PE 1 before its resume:
//
// destroy: Main destroys E1's array, and H's array on PE 1 only, which deletes
//   both location managers there; then it creates E2 (array Elem, on PE 0,
//   not migratable), whose location manager on PE 1 releases its creation
//   registration in its constructor.
// bound: H's array is bound to E1's, so PE 1 has one location manager. Main
//   creates an array bound to E1's and calls its doneInserting(), whose
//   arrival on PE 1 releases the manager's registration (one flag per
//   manager).
//
// At quiescence the step element (E2, or E1) joins the second step on PE 0,
// whose barrier fires and kicks PE 1; PE 1, still in the first step, records
// the kick. At quiescence Main checks that PE 1 is still in the first step,
// then lets it finish: destroy: H's array is destroyed on the other PEs, which
// drops H's move; bound: H is released and lands on PE 1. Checked: PE 1 then
// fires the second step, which resumes the step element before quiescence.
// If PE 1's resume did not check its barrier, nothing fires it and
// quiescence comes first: the test aborts.
//
// ahead: as destroy, but E2's array has a second element X, migratable. X
//   moves to PE 1 by migrateMe while PE 1 is still in the first step (an
//   arrival the balancer does not count) and calls AtSync() there, joining
//   the second step ahead of PE 1's resume. E2's element on PE 0 does not
//   join yet, so no PE fires the second step and no kick reaches PE 1. When
//   H's move is dropped, PE 1 resumes the first step: its client loop skips
//   X (which waits for the step it joined), no end receiver turns the
//   barrier on, and only the check at the resume can fire the second step,
//   on X's epoch, with no kick. Checked at quiescence: PE 1's resume epoch
//   went up by one and the second step is in flight there. Then E2's element
//   on PE 0 joins, and each of the two is resumed once in the second step.

#include <cstring>

#include "resume_recheck.decl.h"
#include "LBManager.h"
#include "cksyncbarrier.h"

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ int scenario;

enum { kDestroy = 0, kBound = 1, kAhead = 2 };
static const int kScenarios = 3;
static const char* names[] = {"destroy", "bound", "ahead"};
static const int kD = 1;    // the PE held in the first step
static const int kXId = 3;  // ahead: X, E2's index 1
static const char* elemNames[] = {"", "E1", "E2", "X"};

class PeMap : public CkArrayMap {
  int pe;

 public:
  PeMap(int p) : pe(p) {}
  PeMap(CkMigrateMessage* m) : CkArrayMap(m) {}
  int procNum(int, const CkArrayIndex&) override { return pe; }
};

class Probe : public CBase_Probe {
 public:
  Probe() {}
  void inStep() {
    if (!CkSyncBarrier::object()->stepInFlight())
      CkAbort("resume_recheck: PE %d resumed the first step before Main let it", CkMyPe());
    mainProxy.probed();
  }
  // ahead: whether a step is in flight here, and this PE's resume epoch
  void state() {
    mainProxy.peState(CkMyPe(), CkSyncBarrier::object()->stepInFlight() ? 1 : 0,
                      LBManager::Object()->resumeEpoch());
  }
};

class Main : public CBase_Main {
  CProxy_Elem e1, e2;
  CProxy_Holder h;
  CProxy_Bound b;
  CProxy_Probe probe;
  int step = 0;
  int resumes2[4] = {0, 0, 0, 0};  // by element id: resumes in the second step
  int epochInStep1 = -1;           // ahead: PE kD's resume epoch in the first step
  bool e2Joined = false;           // ahead: E2's element on PE 0 was told to join

  static CkArrayOptions onPe0(int n) {
    CkArrayOptions opts(n);
    opts.setMap(CProxy_PeMap::ckNew(0));
    return opts;
  }

  CProxy_Elem& stepElem() { return scenario == kBound ? e1 : e2; }

  // The elements the second step must resume, once each.
  bool secondDone() const {
    if (scenario == kBound) return resumes2[1] == 1;
    if (scenario == kDestroy) return resumes2[2] == 1;
    return resumes2[2] == 1 && resumes2[kXId] == 1;
  }

 public:
  Main(CkArgMsg* m) {
    scenario = -1;
    for (int s = 0; m->argc >= 2 && s < kScenarios; s++)
      if (!strcmp(m->argv[1], names[s])) scenario = s;
    if (scenario < 0)
      CkAbort("usage: resume_recheck destroy|bound|ahead +pN +balancer RotateLB");
    delete m;
    if (CkNumPes() < 2) CkAbort("resume_recheck: needs 2 or more PEs");
    if (LBManager::Object()->getNLoadBalancers() == 0)
      CkAbort("resume_recheck: needs +balancer RotateLB");
    if (_lb_args.syncResume())
      CkAbort("resume_recheck: needs PEs that resume each on their own (no +LBSyncResume "
              "or +LBAsync): PE 0 resumes the first step while PE 1 is held in it");
    mainProxy = thisProxy;
    probe = CProxy_Probe::ckNew();
    if (scenario != kBound) {
      e1 = CProxy_Elem::ckNew(1, onPe0(1));
      h = CProxy_Holder::ckNew(onPe0(1));
    } else {
      CkArrayOptions eopts = onPe0(1);
      eopts.setBounds(2);  // H is index 1 of the same location manager
      e1 = CProxy_Elem::ckNew(1, eopts);
      CkArrayOptions hopts;
      hopts.bindTo(e1);
      h = CProxy_Holder::ckNew(hopts);
      h[1].insert();
      h.doneInserting();
    }
    CkPrintf("[TEST] resume_recheck %s on %d PEs\n", names[scenario], CkNumPes());
    CkStartQD(CkCallback(CkIndex_Main::ready(), thisProxy));
  }

  void ready() {
    step = 1;
    e1[0].step();
  }

  void resumed(int id, int pe, int steps) {
    if (id != kXId && pe != 0)
      CkAbort("resume_recheck: %s resumed on PE %d, expected PE 0", elemNames[id], pe);
    if (step == 1) {
      if (id != 1 || steps != 1)
        CkAbort("resume_recheck: %s resumed in the first step", elemNames[id]);
      // PE 0 has resumed the first step; PE 1 waits for H
      if (scenario != kBound) {
        CProxy_CkArray(e1.ckGetArrayID()).ckDestroy();
        CProxy_CkArray(h.ckGetArrayID())[kD].ckDestroy();
        e2 = CProxy_Elem::ckNew(2, onPe0(scenario == kAhead ? 2 : 1));
      } else {
        CkArrayOptions bopts;
        bopts.bindTo(e1);
        b = CProxy_Bound::ckNew(bopts);
        b.doneInserting();
      }
      CkStartQD(CkCallback(CkIndex_Main::releasedQuiet(), thisProxy));
      return;
    }
    // the second step: each element it must resume, once
    resumes2[id]++;
    const int want = scenario == kBound ? 2 : 1;  // E1 joined both steps
    if (steps != want || resumes2[id] > 1)
      CkAbort("resume_recheck: %s: %s resumed %d times in all (%d in the second step), "
              "expected %d (1 in the second step)",
              names[scenario], elemNames[id], steps, resumes2[id], want);
    if (scenario == kAhead && !e2Joined)
      CkAbort("resume_recheck: ahead: %s resumed on PE %d before E2's element on PE 0 "
              "joined the second step",
              elemNames[id], pe);
  }

  // PE 1 holds no registration
  void releasedQuiet() {
    step = 2;
    if (scenario == kAhead) {
      e2[1].goAhead(kD);  // continues at arrivedAhead
      return;
    }
    stepElem()[0].step();
    CkStartQD(CkCallback(CkIndex_Main::kickedQuiet(), thisProxy));
  }

  // PE 0 fired the second step, and its kick reached PE 1
  void kickedQuiet() {
    if (secondDone()) CkAbort("resume_recheck: the second step resumed before PE 1 fired it");
    probe[kD].inStep();
  }

  // ahead: X, on PE kD, has joined the second step
  void arrivedAhead(int pe) {
    if (pe != kD) CkAbort("resume_recheck: ahead: X joined on PE %d, expected %d", pe, kD);
    CkStartQD(CkCallback(CkIndex_Main::movedQuiet(), thisProxy));
  }
  void movedQuiet() { probe[kD].state(); }
  void resumedQuiet() { probe[kD].state(); }

  void peState(int pe, int inFlight, int epoch) {
    if (epochInStep1 < 0) {  // before PE kD's resume of the first step
      if (!inFlight)
        CkAbort("resume_recheck: ahead: PE %d resumed the first step before Main let it", pe);
      epochInStep1 = epoch;
      // drop H's move: PE kD resumes the first step
      for (int p = 0; p < CkNumPes(); p++)
        if (p != kD) CProxy_CkArray(h.ckGetArrayID())[p].ckDestroy();
      CkStartQD(CkCallback(CkIndex_Main::resumedQuiet(), thisProxy));
      return;
    }
    if (epoch != epochInStep1 + 1)
      CkAbort("resume_recheck: ahead: PE %d's resume epoch is %d, expected %d: it has not "
              "resumed the first step",
              pe, epoch, epochInStep1 + 1);
    if (!inFlight)
      CkAbort("resume_recheck: ahead: PE %d resumed the first step and did not fire the "
              "second, which its only AtSync element (X) had joined",
              pe);
    e2Joined = true;
    e2[0].step();  // PE 0 fires; the second step completes
    CkStartQD(CkCallback(CkIndex_Main::stepQuiet(), thisProxy));
  }

  void probed() {
    if (scenario == kDestroy) {
      for (int pe = 0; pe < CkNumPes(); pe++)
        if (pe != kD) CProxy_CkArray(h.ckGetArrayID())[pe].ckDestroy();
    } else {
      h[1].release();
    }
    CkStartQD(CkCallback(CkIndex_Main::stepQuiet(), thisProxy));
  }

  void stepQuiet() {
    if (!secondDone())
      CkAbort("resume_recheck: %s: quiescence came before the second step resumed its "
              "elements (resumes in it: E1 %d, E2 %d, X %d): PE %d did not fire it after its "
              "resume of the first",
              names[scenario], resumes2[1], resumes2[2], resumes2[kXId], kD);
    CkPrintf("[TEST] resume_recheck %s: PE %d fired the second step after its resume\n",
             names[scenario], kD);
    CkPrintf("[TEST] PASS\n");
    CkExit();
  }
};

class Elem : public CBase_Elem {
  int id, steps = 0;
  bool joinedAhead = false;  // X

 public:
  Elem(int i) : id(i) {
    usesAtSync = true;
    const bool x = scenario == kAhead && thisIndex == 1;
    if (x) id = kXId;
    setMigratable(x);
  }
  // ahead: X moves to a PE still in the first step
  void goAhead(int pe) { migrateMe(pe); }
  void ckJustMigrated() override {
    CBase_Elem::ckJustMigrated();
    if (id == kXId && !joinedAhead) {
      joinedAhead = true;
      thisProxy[thisIndex].joinAhead();
    }
  }
  // Joins the second step on PE kD, which is still in the first.
  void joinAhead() {
    AtSync();
    mainProxy.arrivedAhead(CkMyPe());
  }
  Elem(CkMigrateMessage* m) : CBase_Elem(m) {}
  void step() { AtSync(); }
  void ResumeFromSync() override {
    steps++;
    mainProxy.resumed(id, CkMyPe(), steps);
  }
  void pup(PUP::er& p) override {
    CBase_Elem::pup(p);
    p | id;
    p | steps;
    p | joinedAhead;
  }
};

// Its move stays buffered until Main releases it.
class Holder : public CBase_Holder {
 public:
  Holder() { ReadyMigrate(false); }
  Holder(CkMigrateMessage* m) : CBase_Holder(m) {}
  void release() { ReadyMigrate(true); }
};

class Bound : public CBase_Bound {
 public:
  Bound() {}
  Bound(CkMigrateMessage* m) : CBase_Bound(m) {}
};

#include "resume_recheck.def.h"
