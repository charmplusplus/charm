// An AtSync load-balancing step starts and completes after an array was
// destroyed on a PE while the array's location manager there held its
// registration with the PE's load-balancing database (which keeps the PE's
// AtSync barrier off).
//
//   ./array_destroy instep|inserting +pN +balancer RotateLB   (N >= 2)
//
// E (array Elem) is one AtSync element, on PE 0; RotateLB moves every
// migratable element from PE i to PE i + 1 (the last PE's to PE 0) at each
// step.
//
// instep: H (array Holder), on PE 0, does not use AtSync and closes its
//   migration window (ReadyMigrate(false)), so the first step's move of H to
//   PE 1 stays buffered and PE 1 cannot resume that step until Main releases
//   H. W (array Victim) has one element, not migratable, on PE 1. Main starts
//   the first step at quiescence after the setup. When E lands on PE 1, PE 1
//   is in the step: its barrier has fired, and every location manager there,
//   W's included, holds its registration until the PE resumes. Main then
//   destroys W; W's element reports from its destructor, on PE 1, and Main
//   releases H, whose arrival lets PE 1 resume. E then joins a second step
//   on PE 1.
// inserting: W is created for dynamic insertion, with no element, and
//   destroyed without a doneInserting(): its location manager on every PE
//   still holds the registration it took at its creation, as on a PE that
//   the doneInserting() broadcast has not reached yet. At quiescence after the
//   destruction E joins a step.
//
// Checked: the last step resumes E (on the PE RotateLB moved it to) before
// quiescence, which comes once the step is over. If the destruction left a
// PE's barrier off, the step never starts and quiescence comes first: the
// test aborts.

#include <cstring>

#include "array_destroy.decl.h"
#include "LBManager.h"

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ int scenario;

enum { kInStep = 0, kInserting = 1 };
static const char* names[] = {"instep", "inserting"};

class PeMap : public CkArrayMap {
  int pe;

 public:
  PeMap(int p) : pe(p) {}
  PeMap(CkMigrateMessage* m) : CkArrayMap(m) {}
  int procNum(int, const CkArrayIndex&) override { return pe; }
};

class Main : public CBase_Main {
  CProxy_Elem e;
  CProxy_Holder h;
  CProxy_Victim w;
  int step = 0;            // the step E has joined
  int lastResumePe = -1;   // where E was resumed for it
  bool resumedLast = false;

  static CkArrayOptions onPe(int n, int pe) {
    CkArrayOptions opts(n);
    opts.setMap(CProxy_PeMap::ckNew(pe));
    return opts;
  }

  void destroyVictim() { CProxy_CkArray(w.ckGetArrayID()).ckDestroy(); }

  void startStep() {
    step++;
    e[0].step();
    CkStartQD(CkCallback(CkIndex_Main::stepQuiet(), thisProxy));
  }

 public:
  Main(CkArgMsg* m) {
    scenario = -1;
    for (int s = 0; m->argc >= 2 && s < 2; s++)
      if (!strcmp(m->argv[1], names[s])) scenario = s;
    if (scenario < 0) CkAbort("usage: array_destroy instep|inserting +pN +balancer RotateLB");
    delete m;
    if (CkNumPes() < 2) CkAbort("array_destroy: needs 2 or more PEs");
    if (LBManager::Object()->getNLoadBalancers() == 0)
      CkAbort("array_destroy: needs +balancer RotateLB");
    mainProxy = thisProxy;
    e = CProxy_Elem::ckNew(onPe(1, 0));
    if (scenario == kInStep) {
      h = CProxy_Holder::ckNew(onPe(1, 0));
      w = CProxy_Victim::ckNew(onPe(1, 1));
    } else {
      w = CProxy_Victim::ckNew();  // dynamic insertion; no doneInserting()
    }
    CkPrintf("[TEST] array_destroy %s on %d PEs\n", names[scenario], CkNumPes());
    // every array is set up on every PE before the first step, or the destroy
    CkStartQD(CkCallback(CkIndex_Main::ready(), thisProxy));
  }

  void ready() {
    if (scenario == kInStep) {
      step = 1;
      e[0].step();
    } else {
      destroyVictim();
      CkStartQD(CkCallback(CkIndex_Main::destroyedQuiet(), thisProxy));
    }
  }

  // inserting: W is gone on every PE
  void destroyedQuiet() { startStep(); }

  // instep: E landed on PE 1 in the first step, which PE 1 cannot resume
  // before H arrives
  void arrived(int pe) {
    if (scenario != kInStep || step != 1) return;
    if (pe != 1)
      CkAbort("array_destroy: E arrived on PE %d at the first step, expected PE 1 (run with "
              "+balancer RotateLB)",
              pe);
    destroyVictim();
  }

  // instep: the destruction has reached PE 1, inside its step
  void victimGone(int pe) {
    if (pe != 1) CkAbort("array_destroy: W's element was on PE %d, expected PE 1", pe);
    h[0].release();
  }

  void resumed(int pe, int steps) {
    if (steps != step)
      CkAbort("array_destroy: E resumed %d times after joining %d steps", steps, step);
    const int last = scenario == kInStep ? 2 : 1;
    if (step == 1 && scenario == kInStep) {
      if (pe != 1) CkAbort("array_destroy: E resumed on PE %d at the first step, expected PE 1", pe);
      startStep();  // on PE 1, whose step was in progress at W's destruction
      return;
    }
    if (step == last) {
      resumedLast = true;
      lastResumePe = pe;
    }
  }

  void stepQuiet() {
    if (!resumedLast)
      CkAbort("array_destroy: %s: quiescence came before E's step %d resumed: the step did not "
              "start, as when a PE's AtSync barrier stayed off after an array whose location "
              "manager held its registration there was destroyed",
              names[scenario], step);
    CkPrintf("[TEST] array_destroy %s: step %d resumed E on PE %d after W's destruction\n",
             names[scenario], step, lastResumePe);
    CkPrintf("[TEST] PASS\n");
    CkExit();
  }
};

class Elem : public CBase_Elem {
  int steps = 0;

 public:
  Elem() { usesAtSync = true; }
  Elem(CkMigrateMessage* m) : CBase_Elem(m) {}
  void step() { AtSync(); }
  void ResumeFromSync() override {
    steps++;
    mainProxy.resumed(CkMyPe(), steps);
  }
  void ckJustMigrated() override {
    CBase_Elem::ckJustMigrated();
    mainProxy.arrived(CkMyPe());
  }
  void pup(PUP::er& p) override {
    CBase_Elem::pup(p);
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

class Victim : public CBase_Victim {
 public:
  Victim() { setMigratable(false); }
  Victim(CkMigrateMessage* m) : CBase_Victim(m) {}
  ~Victim() override { mainProxy.victimGone(CkMyPe()); }
};

#include "array_destroy.def.h"
