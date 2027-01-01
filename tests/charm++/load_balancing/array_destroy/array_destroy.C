// An AtSync load-balancing step starts and completes after an array was
// destroyed on a PE while the array's location manager there held its
// registration with the PE's load-balancing database (which keeps the PE's
// AtSync barrier off).
//
//   ./array_destroy instep|inserting|held|heldlast +pN +balancer <balancer>   (N >= 2)
//
// instep needs RotateLB; the others run under any balancer.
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
// held: X and W1 are created for dynamic insertion and never given a
//   doneInserting(); W2 is given one, and the setup quiescence lets it reach
//   every PE. So every PE starts with two registrations (X's and W1's) and W2's
//   location manager holds none. E joins a step (AtSync) with the barrier off.
//   Then, each phase ended by quiescence:
//   1. W1 destroyed (it held a registration, X still does): E is not resumed.
//      A release that turned the barrier on while another registration
//      remains would start the step here.
//   2. W2 destroyed (it held none): E is not resumed. Releasing a
//      registration for every deleted location manager would start it here.
//   3. X destroyed on PE 0 only: the release of PE 0's last registration turns
//      PE 0's barrier on, and the barrier fires from the scheduler (E waits at
//      it). PE 0 is on process 0, which broadcasts the kick to every PE; the
//      PEs whose barriers X still holds off record it. E is not resumed.
//   4. X destroyed on every other PE (one message each): every PE recorded
//      the kick, so each release lets its barrier fire from the scheduler
//      with no client there. E is resumed.
//   A Probe group's begin receiver aborts if X's array is still in its PE's
//   group table when the barrier fires there: each fire of phases 3 and 4
//   follows a release of X's registration, and it must run from the
//   scheduler, not inside X's destruction (~CkLocMgr).
// heldlast: as held, with E on the last PE and X destroyed there first, so
//   the kick goes up to process 0 through rank 0s whose barriers X holds off,
//   which must pass it on (CkSyncBarrier::kickUp).
//
// Checked: the last step resumes E (on the PE RotateLB moved it to) before
// quiescence, which comes once the step is over. If the destruction left a
// PE's barrier off, the step never starts and quiescence comes first: the
// test aborts. In instep, quiescence before E's first resume aborts too,
// naming how far the first step got.

#include <cstring>

#include "array_destroy.decl.h"
#include "LBManager.h"
#include "cksyncbarrier.h"

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ int scenario;
/*readonly*/ CkGroupID xId;  // held: X's array

enum { kInStep = 0, kInserting = 1, kHeld = 2, kHeldLast = 3 };
static const int kScenarios = 4;
static const char* names[] = {"instep", "inserting", "held", "heldlast"};
static bool isHeld() { return scenario == kHeld || scenario == kHeldLast; }
// heldlast: E starts on the last PE, whose kick goes up through PEs X holds off
static int ePe() { return scenario == kHeldLast ? CkNumPes() - 1 : 0; }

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
  CProxy_Victim w2, x;  // held
  int heldPhase = 0;
  int step = 0;            // the step E has joined
  int lastResumePe = -1;   // where E was resumed for it
  bool resumedLast = false;
  bool arrivedOn1 = false, victimGoneOn1 = false;  // instep, first step

  static CkArrayOptions onPe(int n, int pe) {
    CkArrayOptions opts(n);
    opts.setMap(CProxy_PeMap::ckNew(pe));
    return opts;
  }

  void destroyVictim() { CProxy_CkArray(w.ckGetArrayID()).ckDestroy(); }
  static void destroyOn(const CProxy_Victim& a, int pe) {
    CProxy_CkArray(a.ckGetArrayID())[pe].ckDestroy();
  }

  void startStep() {
    step++;
    e[0].step();
    CkStartQD(CkCallback(CkIndex_Main::stepQuiet(), thisProxy));
  }

 public:
  Main(CkArgMsg* m) {
    scenario = -1;
    for (int s = 0; m->argc >= 2 && s < kScenarios; s++)
      if (!strcmp(m->argv[1], names[s])) scenario = s;
    if (scenario < 0)
      CkAbort("usage: array_destroy instep|inserting|held|heldlast +pN +balancer <balancer>");
    delete m;
    if (CkNumPes() < 2) CkAbort("array_destroy: needs 2 or more PEs");
    if (LBManager::Object()->getNLoadBalancers() == 0)
      CkAbort("array_destroy: needs a balancer (+balancer RotateLB)");
    mainProxy = thisProxy;
    e = CProxy_Elem::ckNew(onPe(1, ePe()));
    if (scenario == kInStep) {
      h = CProxy_Holder::ckNew(onPe(1, 0));
      w = CProxy_Victim::ckNew(onPe(1, 1));
    } else if (scenario == kInserting) {
      w = CProxy_Victim::ckNew();  // dynamic insertion; no doneInserting()
    } else {
      x = CProxy_Victim::ckNew();   // holds a registration on every PE
      w = CProxy_Victim::ckNew();   // W1: holds one too
      w2 = CProxy_Victim::ckNew();  // W2: released by its doneInserting()
      w2.doneInserting();
      xId = x.ckGetArrayID();
      CProxy_Probe::ckNew();
    }
    CkPrintf("[TEST] array_destroy %s on %d PEs\n", names[scenario], CkNumPes());
    // every array is set up on every PE before the first step, or the destroy
    CkStartQD(CkCallback(CkIndex_Main::ready(), thisProxy));
  }

  void ready() {
    if (scenario == kInStep) {
      step = 1;
      e[0].step();
      CkStartQD(CkCallback(CkIndex_Main::step1Quiet(), thisProxy));
    } else if (isHeld()) {
      step = 1;
      e[0].step();  // E reports joined() once its AtSync() has returned
    } else {
      destroyVictim();
      CkStartQD(CkCallback(CkIndex_Main::destroyedQuiet(), thisProxy));
    }
  }

  // instep: the first step has messages in flight until E's resume on PE 1
  // starts the second (step 2), so quiescence here means it stopped
  void step1Quiet() {
    if (step != 1) return;
    CkAbort("array_destroy instep: quiescence came in the first step, %s",
            !arrivedOn1      ? "before E arrived on PE 1"
            : !victimGoneOn1 ? "after E arrived on PE 1, before W's destruction reached it"
                             : "after W's destruction reached PE 1, before PE 1 resumed E");
  }

  // inserting: W is gone on every PE
  void destroyedQuiet() { startStep(); }

  // held: E waits at a barrier that X and W1 hold off on every PE
  void joined() {
    destroyVictim();  // W1
    CkStartQD(CkCallback(CkIndex_Main::heldQuiet(), thisProxy));
  }

  void heldQuiet() {
    static const char* after[] = {"W1 (X still registering)", "W2 (held no registration)",
                                  "X on E's PE only (the other PEs hold the step)"};
    if (heldPhase < 3) {
      if (resumedLast)
        CkAbort("array_destroy held: E resumed after destroying %s: a PE's barrier came on "
                "while a location manager there still held its registration",
                after[heldPhase]);
    } else {
      stepQuiet();  // aborts unless E was resumed
      return;
    }
    heldPhase++;
    if (heldPhase == 1)
      CProxy_CkArray(w2.ckGetArrayID()).ckDestroy();
    else if (heldPhase == 2)
      destroyOn(x, ePe());
    else
      for (int pe = 0; pe < CkNumPes(); pe++)
        if (pe != ePe()) destroyOn(x, pe);
    CkStartQD(CkCallback(CkIndex_Main::heldQuiet(), thisProxy));
  }

  // instep: E landed on PE 1 in the first step, which PE 1 cannot resume
  // before H arrives
  void arrived(int pe) {
    if (scenario != kInStep || step != 1) return;
    if (pe != 1)
      CkAbort("array_destroy: E arrived on PE %d at the first step, expected PE 1 (run with "
              "+balancer RotateLB)",
              pe);
    arrivedOn1 = true;
    destroyVictim();
  }

  // instep: the destruction has reached PE 1, inside its step
  void victimGone(int pe) {
    if (pe != 1) CkAbort("array_destroy: W's element was on PE %d, expected PE 1", pe);
    victimGoneOn1 = true;
    h[0].release();
  }

  void resumed(int pe, int steps) {
    if (steps != step)
      CkAbort("array_destroy: E resumed %d times after joining %d steps", steps, step);
    const int last = scenario == kInStep ? 2 : 1;
    if (step == 1 && scenario == kInStep) {
      if (pe != 1)
        CkAbort("array_destroy: E resumed on PE %d at the first step, expected PE 1", pe);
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

class Probe : public CBase_Probe {
 public:
  Probe() {
    CkSyncBarrier::object()->addBeginReceiver([] {
      if (CkLocalBranch(xId) != nullptr)
        CkAbort("array_destroy held: PE %d's barrier fired inside X's destruction (X's array "
                "still in the group table); the release must check the barrier from the "
                "scheduler",
                CkMyPe());
    });
  }
  Probe(CkMigrateMessage* m) : CBase_Probe(m) {}
};

class Elem : public CBase_Elem {
  int steps = 0;

 public:
  Elem() { usesAtSync = true; }
  Elem(CkMigrateMessage* m) : CBase_Elem(m) {}
  void step() {
    AtSync();
    if (isHeld()) mainProxy.joined();
  }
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
  ~Victim() override {
    // instep: the destruction must reach PE 1 inside its step, while its
    // location managers hold the step's registrations
    if (scenario == kInStep && !CkSyncBarrier::object()->stepInFlight())
      CkAbort("array_destroy instep: W destroyed on PE %d outside its step", CkMyPe());
    mainProxy.victimGone(CkMyPe());
  }
};

#include "array_destroy.def.h"
