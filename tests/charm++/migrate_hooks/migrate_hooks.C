// Array elements that override ckAboutToMigrate and ckJustMigrated, with and
// without calling the base class, migrate and then contribute to reductions.
//
// The runtime tells the array's listeners that an element leaves or arrives,
// outside the hooks. Leaving: the listeners, then ckAboutToMigrate. Arriving:
// the reduction manager and user listeners, then ckJustMigrated, then the
// broadcasts the element missed. Even elements skip the base class, odd
// elements call it first. A user listener (HookCounter) counts its own calls
// in each element; the hooks check that it ran exactly once before them,
// every report checks listener counts equal hook counts, and ping() checks
// that it does not run between the unpack and ckJustMigrated.
//
// Elements 1 and 4 carry a pup_buffer, so in two processes their arrivals go
// through the zero-copy arrival (processAfterActiveRgetsCompleted). A bound
// array (Partner, no overrides of interest) has the same listener; its hooks
// check that leaving and arriving listener calls alternate.
//
// Phases, each ended by a reduction of {1, index, arrivals, departures, pings,
// pings delivered on arrival, cross-process arrivals of 1 and 4}:
//  0: from the constructors (and the partners', separately).
//  1: elements on PE 0 with index % 4 < 2, and element 3, migrate to the next
//     PE. Element 0 broadcasts ping() from its ckAboutToMigrate, so the
//     broadcast is in flight during the migrations. Element 1 (base first)
//     waits 50 ms in ckJustMigrated, so ping() reaches every PE first, and
//     migrates onward from there, half the machine away: at +pe 2 it must
//     get ping() from the catch-up on its return to PE 0. Element 3 (base first) contributes from inside
//     ckJustMigrated.
//  2: every element not on its first PE migrates back there; then a
//     reduction over the partners.
//  3: an AtSync step (run with +balancer RotateLB), reporting from
//     ResumeFromSync. The mainchare then checks that every element got ping()
//     exactly once and, in more than one process, that 1 or 4 arrived from
//     another process.
// A watchdog aborts after -w seconds (default 20) with no completed reduction.
//
// Nothing follows the AtSync step and no PE is left empty before it:
// migrateMe or a message right after the step, a PE left empty before one,
// and (rarely, in two processes) a second step or a broadcast right after one
// fail on origin/recharm too.
//
// Run: ./migrate_hooks +pe 2 +balancer RotateLB

#include "migrate_hooks.decl.h"

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ int nElems;

static double lastProgress;
static int wdSecs = 20;

static void watchdog(void*, double) {
  if (CkWallTimer() - lastProgress > wdSecs)
    CkAbort("migrate_hooks: no reduction completed for %d s (hang)\n", wdSecs);
  CcdCallFnAfter(watchdog, NULL, 1000);
}

// The counts HookCounter keeps in an element of either array
struct Counts {
  int arrived = 0, left = 0;    // ckJustMigrated, ckAboutToMigrate calls
  int lArrived = 0, lLeft = 0;  // HookCounter's calls
  void pupCounts(PUP::er& p) { p | arrived; p | left; p | lArrived; p | lLeft; }
};

// Counts its calls in the element and checks they come before the hooks
class HookCounter : public CkArrayListener {
public:
  HookCounter() : CkArrayListener(0) {}
  HookCounter(CkMigrateMessage* m) : CkArrayListener(m) {}
  PUPable_decl(HookCounter);
  void ckElementLeaving(ArrayElement* elt);
  bool ckElementArriving(ArrayElement* elt);
};

class Main : public CBase_Main {
  CProxy_Elem elems;
  CProxy_Partner partners;
  int phase = 0, ready = 0;
  long long lastArrivals = 0;

public:
  Main(CkArgMsg* m) {
    nElems = 13;
    CmiGetArgInt(m->argv, "-n", &nElems);
    CmiGetArgInt(m->argv, "-w", &wdSecs);
    delete m;
    if (nElems < 8) CkAbort("migrate_hooks: -n must be at least 8\n");
    mainProxy = thisProxy;
    CkPrintf("migrate_hooks: %d PEs, %d processes, %d elements\n", CkNumPes(),
             CkNumNodes(), nElems);
    lastProgress = CkWallTimer();
    CcdCallFnAfter(watchdog, NULL, 1000);
    CkArrayOptions opts(nElems);
    opts.addListener(new HookCounter());
    elems = CProxy_Elem::ckNew(opts);
    CkArrayOptions popts(nElems);
    popts.bindTo(elems);
    popts.addListener(new HookCounter());
    partners = CProxy_Partner::ckNew(popts);
  }

  void partnerDone(CkReductionMsg* msg) {
    lastProgress = CkWallTimer();
    const long long* v = (const long long*)msg->getData();
    CkPrintf("migrate_hooks: partners: count %lld, arrivals %lld\n", v[0], v[2]);
    if (v[0] != nElems || v[1] != (long long)nElems * (nElems - 1) / 2)
      CkAbort("migrate_hooks: partners: wrong count or index sum\n");
    if (phase == 0) {
      if (++ready == 2) startPhase1();
      return;
    }
    if (v[2] != lastArrivals)  // bound: they migrated with the elements
      CkAbort("migrate_hooks: partners: %lld arrivals, elements %lld\n", v[2], lastArrivals);
    elems.startSync();
  }

  void startPhase1() {
    phase = 1;
    // On one PE nothing migrates; the broadcast comes from here
    if (CkNumPes() == 1) elems.ping();
    elems.migrateOut();
  }

  // The reductiontarget wrapper deletes msg
  void phaseDone(CkReductionMsg* msg) {
    lastProgress = CkWallTimer();
    const long long* v = (const long long*)msg->getData();
    CkPrintf("migrate_hooks: phase %d: count %lld, index sum %lld, arrivals %lld, "
             "departures %lld, pings %lld (%lld on arrival)\n",
             phase, v[0], v[1], v[2], v[3], v[4], v[5]);
    if (v[0] != nElems || v[1] != (long long)nElems * (nElems - 1) / 2)
      CkAbort("migrate_hooks: phase %d: wrong count or index sum\n", phase);
    // On more than one PE phases 1 to 3 migrate elements
    const bool moved =
        CkNumPes() == 1 || phase == 0 ? v[2] == lastArrivals : v[2] > lastArrivals;
    if (v[2] != v[3] || !moved)
      CkAbort("migrate_hooks: phase %d: wrong arrival or departure count\n", phase);
    lastArrivals = v[2];

    if (phase == 0) {
      if (++ready == 2) startPhase1();
      return;
    }
    ++phase;
    if (phase == 4) {
      if (v[4] != nElems)
        CkAbort("migrate_hooks: %lld of %d elements got ping\n", v[4], nElems);
      if (CkNumNodes() > 1 && v[6] == 0)
        CkAbort("migrate_hooks: elements 1 and 4 never arrived from another process\n");
      CkPrintf("migrate_hooks: PASS (%lld cross-process arrivals with a pup_buffer)\n",
               v[6]);
      CkExit();
    } else if (phase == 2) {
      elems.migrateHome();
    } else {
      partners.report();
    }
  }
};

class Elem : public CBase_Elem, public Counts {
  int firstPe = 0;
  int pings = 0, pingsOnArrival = 0;
  int* buf = nullptr;    // elements 1 and 4: 64 ints moved with pup_buffer
  int crossArrivals = 0;  // of an element with buf, from another process
  int packNode = 0;
  bool migrating = false;  // in a migrateOut or migrateHome migration
  bool onward = false;     // element 1: migrate again from ckJustMigrated
  bool pinged = false;     // element 0: broadcast sent
  bool unpacked = false;   // between the unpack and ckJustMigrated
  // The element whose ckJustMigrated ran last on this PE, until the next entry
  // method: a ping() delivered on arrival (a missed broadcast) sees itself
  static thread_local Elem* lastArrival;
  bool callBase() const { return thisIndex % 2 == 1; }
  bool hasBuf() const { return thisIndex == 1 || thisIndex == 4; }

public:
  Elem() : firstPe(CkMyPe()) {
    usesAtSync = true;
    if (hasBuf()) {
      buf = (int*)malloc(64 * sizeof(int));
      for (int i = 0; i < 64; i++) buf[i] = thisIndex * 100 + i;
    }
    report();
  }
  Elem(CkMigrateMessage* m) : CBase_Elem(m) {}
  ~Elem() { free(buf); }
  void pup(PUP::er& p) {
    pupCounts(p);
    p | firstPe; p | pings; p | pingsOnArrival; p | crossArrivals;
    p | migrating; p | onward; p | pinged;
    if (p.isPacking()) packNode = CkMyNode();
    p | packNode;
    if (p.isUnpacking()) unpacked = true;
    if (hasBuf()) {
      p.pup_buffer(buf, 64);
      // The receiver takes the buffer (in one process, this very pointer)
      if (p.isPacking()) buf = nullptr;
      if (p.isUnpacking() && packNode != CkMyNode()) crossArrivals++;
    }
  }

  void ckAboutToMigrate() {
    if (callBase()) CBase_Elem::ckAboutToMigrate();
    left++;
    if (lLeft != left)
      CkAbort("migrate_hooks: element %d: %d leaving listener calls at "
              "ckAboutToMigrate %d\n", thisIndex, lLeft, left);
    if (thisIndex == 0 && !pinged) {
      pinged = true;
      thisProxy.ping();
    }
  }
  void ckJustMigrated() {
    if (callBase()) CBase_Elem::ckJustMigrated();
    arrived++;
    unpacked = false;
    if (lArrived != arrived)
      CkAbort("migrate_hooks: element %d on PE %d: %d arriving listener calls at "
              "ckJustMigrated %d\n", thisIndex, CkMyPe(), lArrived, arrived);
    if (onward) {
      onward = false;
      const double t = CkWallTimer();
      while (CkWallTimer() - t < 0.05) {}
      // Half the machine away: in two processes, to the other one
      migrateMe((CkMyPe() + CkNumPes() / 2) % CkNumPes());
      return;
    }
    lastArrival = this;
    if (migrating) {
      migrating = false;
      if (thisIndex == 3)
        report();
      else
        thisProxy[thisIndex].afterMigrate();
    }
  }

  void migrateOut() {
    lastArrival = nullptr;
    if (CkNumPes() == 1 || !((CkMyPe() == 0 && thisIndex % 4 < 2) || thisIndex == 3)) {
      report();
      return;
    }
    migrating = true;
    onward = thisIndex == 1;
    migrateMe((CkMyPe() + 1) % CkNumPes());
  }
  void migrateHome() {
    lastArrival = nullptr;
    if (CkMyPe() == firstPe) {
      report();
      return;
    }
    migrating = true;
    migrateMe(firstPe);
  }
  void afterMigrate() {
    lastArrival = nullptr;
    // At +pe 2 element 1 returned to PE 0 after ping() reached it
    if (thisIndex == 1 && CkNumPes() == 2 && pings != 1)
      CkAbort("migrate_hooks: element 1 back on PE 0 without ping (catch-up)\n");
    report();
  }
  void startSync() { lastArrival = nullptr; AtSync(); }
  void ResumeFromSync() { lastArrival = nullptr; report(); }

  void ping() {
    if (pings++ != 0)
      CkAbort("migrate_hooks: element %d got ping twice\n", thisIndex);
    if (unpacked)
      CkAbort("migrate_hooks: element %d got ping before ckJustMigrated\n", thisIndex);
    const bool onArrival = lastArrival == this;
    lastArrival = nullptr;
    if (onArrival) pingsOnArrival++;
    CkPrintf("migrate_hooks: element %d got ping on PE %d%s\n", thisIndex, CkMyPe(),
             onArrival ? " on arrival (missed broadcast)" : "");
  }

  void report() {
    if (lArrived != arrived || lLeft != left)
      CkAbort("migrate_hooks: element %d: listener counts %d/%d, hook counts %d/%d "
              "(arriving/leaving)\n", thisIndex, lArrived, lLeft, arrived, left);
    for (int i = 0; buf && i < 64; i++)
      if (buf[i] != thisIndex * 100 + i)
        CkAbort("migrate_hooks: element %d: pup_buffer word %d wrong\n", thisIndex, i);
    long long v[7] = {1, thisIndex, arrived, left, pings, pingsOnArrival, crossArrivals};
    contribute(sizeof(v), v, CkReduction::sum_long_long,
               CkCallback(CkReductionTarget(Main, phaseDone), mainProxy));
  }
};

thread_local Elem* Elem::lastArrival = nullptr;

// Bound to Elem: migrates with it. Leaving and arriving listener calls alternate.
class Partner : public CBase_Partner, public Counts {
public:
  Partner() { report(); }
  Partner(CkMigrateMessage* m) : CBase_Partner(m) {}
  void pup(PUP::er& p) { pupCounts(p); }
  void ckAboutToMigrate() {
    if (lLeft != lArrived + 1)
      CkAbort("migrate_hooks: partner %d: listener %d/%d at ckAboutToMigrate\n",
              thisIndex, lArrived, lLeft);
  }
  void ckJustMigrated() {
    if (lArrived != lLeft)
      CkAbort("migrate_hooks: partner %d: listener %d/%d at ckJustMigrated\n",
              thisIndex, lArrived, lLeft);
  }
  void report() {
    long long v[3] = {1, thisIndex, lArrived};
    contribute(sizeof(v), v, CkReduction::sum_long_long,
               CkCallback(CkReductionTarget(Main, partnerDone), mainProxy));
  }
};

// Only the hooks of Elem are checked against the listener: a bound partner's
// ckJustMigrated does not run where Elem's hook migrates the location onward
void HookCounter::ckElementLeaving(ArrayElement* elt) {
  Counts* c = dynamic_cast<Counts*>(elt);
  if (dynamic_cast<Elem*>(elt) && c->lLeft != c->left)
    CkAbort("migrate_hooks: element %d: leaving listener after ckAboutToMigrate\n",
            elt->thisIndexMax.data()[0]);
  c->lLeft++;
}

bool HookCounter::ckElementArriving(ArrayElement* elt) {
  Counts* c = dynamic_cast<Counts*>(elt);
  if (dynamic_cast<Elem*>(elt) && c->lArrived != c->arrived)
    CkAbort("migrate_hooks: element %d: arriving listener after ckJustMigrated\n",
            elt->thisIndexMax.data()[0]);
  c->lArrived++;
  return true;
}

#include "migrate_hooks.def.h"
