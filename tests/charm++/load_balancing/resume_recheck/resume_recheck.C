// A PE with no AtSync element starts the next load-balancing step when every
// registration it held through a step was released before its resume of that
// step, and the next step's kick reached it during that step (TreeLB, which
// holds no registration of its own through a step).
//
//   ./resume_recheck destroy|bound +pN +balancer RotateLB   (N >= 2)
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

#include <cstring>

#include "resume_recheck.decl.h"
#include "LBManager.h"
#include "cksyncbarrier.h"

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ int scenario;

enum { kDestroy = 0, kBound = 1 };
static const char* names[] = {"destroy", "bound"};
static const int kD = 1;  // the PE held in the first step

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
};

class Main : public CBase_Main {
  CProxy_Elem e1, e2;
  CProxy_Holder h;
  CProxy_Bound b;
  CProxy_Probe probe;
  int step = 0;
  bool resumedSecond = false;

  static CkArrayOptions onPe0(int n) {
    CkArrayOptions opts(n);
    opts.setMap(CProxy_PeMap::ckNew(0));
    return opts;
  }

  CProxy_Elem& stepElem() { return scenario == kDestroy ? e2 : e1; }

 public:
  Main(CkArgMsg* m) {
    scenario = -1;
    for (int s = 0; m->argc >= 2 && s < 2; s++)
      if (!strcmp(m->argv[1], names[s])) scenario = s;
    if (scenario < 0) CkAbort("usage: resume_recheck destroy|bound +pN +balancer RotateLB");
    delete m;
    if (CkNumPes() < 2) CkAbort("resume_recheck: needs 2 or more PEs");
    if (LBManager::Object()->getNLoadBalancers() == 0)
      CkAbort("resume_recheck: needs +balancer RotateLB");
    mainProxy = thisProxy;
    probe = CProxy_Probe::ckNew();
    if (scenario == kDestroy) {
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
    if (pe != 0) CkAbort("resume_recheck: E%d resumed on PE %d, expected PE 0", id, pe);
    if (step == 1) {
      if (id != 1 || steps != 1) CkAbort("resume_recheck: E%d resumed in the first step", id);
      // PE 0 has resumed the first step; PE 1 waits for H
      if (scenario == kDestroy) {
        CProxy_CkArray(e1.ckGetArrayID()).ckDestroy();
        CProxy_CkArray(h.ckGetArrayID())[kD].ckDestroy();
        e2 = CProxy_Elem::ckNew(2, onPe0(1));
      } else {
        CkArrayOptions bopts;
        bopts.bindTo(e1);
        b = CProxy_Bound::ckNew(bopts);
        b.doneInserting();
      }
      CkStartQD(CkCallback(CkIndex_Main::releasedQuiet(), thisProxy));
      return;
    }
    resumedSecond = true;
  }

  // PE 1 holds no registration
  void releasedQuiet() {
    step = 2;
    stepElem()[0].step();
    CkStartQD(CkCallback(CkIndex_Main::kickedQuiet(), thisProxy));
  }

  // PE 0 fired the second step, and its kick reached PE 1
  void kickedQuiet() {
    if (resumedSecond) CkAbort("resume_recheck: the second step resumed before PE 1 fired it");
    probe[kD].inStep();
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
    if (!resumedSecond)
      CkAbort("resume_recheck: %s: quiescence came before the second step resumed: PE %d "
              "did not fire it after its resume of the first, whose kick it had recorded",
              names[scenario], kD);
    CkPrintf("[TEST] resume_recheck %s: PE %d fired the second step after its resume\n",
             names[scenario], kD);
    CkPrintf("[TEST] PASS\n");
    CkExit();
  }
};

class Elem : public CBase_Elem {
  int id, steps = 0;

 public:
  Elem(int i) : id(i) {
    usesAtSync = true;
    setMigratable(false);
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
