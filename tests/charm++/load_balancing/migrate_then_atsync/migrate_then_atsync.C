// Elements move with migrateMe(), then the array runs AtSync load-balancing
// steps. The balancer must count only the moves it ordered (#4195): before
// that fix the migrateMe arrivals left TreeLB's per-step count stale, and the
// next step asserted (debug) or never resumed its elements (production).
//   which = 0: no migrateMe (control), 1: odd elements move, 2: all move
//
// which = 3, 4, 5: a move the balancer ordered is not made (a dropped move),
// and its destination must stop waiting for it. In the first step every
// element closes its migration window right after AtSync (ReadyMigrate(false)),
// so the moves the balancer orders stay buffered (nextPe). The elements report
// their load (elements 0-3 heavy), so that GreedyLB moves some. Once the
// program is quiescent, Main asks every element where it is and where its
// ordered move goes (CkLocRec::lbOrderedTo), and picks one with an ordered
// move, one whose move crosses processes if there is one (with "cross" as the
// second argument there must be one):
//   3: Main destroys it (ckDestroy);
//   4: it moves itself with migrateMe, its window still closed, to a PE that
//      is neither its own nor the ordered destination (needs 3 PEs);
// and every other element reopens its window, so that its move leaves. At the
// next quiescence every element but the destroyed one must be present exactly
// once and handed the step back (ResumeFromSync) exactly once, the moved one on
// the PE it chose. Two more steps follow, as for 0-2.
//   5: as 3, but the elements join with AtSync(0) and no other element reopens
//      its window: the dropped move is the step's only event. Its destination
//      must abort as it does for an asynchronous arrival, which TreeLB refuses.
#include "migrate_then_atsync.decl.h"
#include "cklocrec.h"

#include <cstring>
#include <vector>

CProxy_Main mainProxy;

static bool dropMode(int which) { return which >= 3; }

class Main : public CBase_Main {
  CProxy_Elem arr;
  int which, period = 0;
  int n;
  bool needCross = false;
  int victim = -1, victimTo = -1;
  static constexpr int periods = 3;

 public:
  Main(CkArgMsg* m) {
    which = m->argc > 1 ? atoi(m->argv[1]) : 1;
    needCross = m->argc > 2 && strcmp(m->argv[2], "cross") == 0;
    delete m;
    if (which == 4 && CkNumPes() < 3) CkAbort("migrate_then_atsync: which=4 needs 3 PEs");
    mainProxy = thisProxy;
    n = 4 * CkNumPes();
    arr = CProxy_Elem::ckNew(which, n, n);
    arr.mig(which);
    CcdCallFnAfter(watchdog, this, 30000);
  }
  void migDone() {
    arr.dosync(period);
    if (dropMode(which) && period == 0)
      CkStartQD(CkCallback(CkIndex_Main::movesBuffered(), thisProxy));
  }
  // Every element has joined the step and its ordered move, if any, is
  // buffered: the program is quiet.
  void movesBuffered() {
    arr.report(CkCallback(CkReductionTarget(Main, reported), thisProxy));
  }
  // r[3i]: element i present; r[3i+1]: its PE + 1; r[3i+2]: its ordered
  // destination + 1, or 0.
  void reported(int len, int* r) {
    for (int i = 0; i < n; i++) {
      if (r[3 * i] != 1)
        CkAbort("migrate_then_atsync: element %d present %d times before the drop", i, r[3 * i]);
      const int pe = r[3 * i + 1] - 1, to = r[3 * i + 2] - 1;
      if (to < 0) continue;
      const bool cross = CkNodeOf(pe) != CkNodeOf(to);
      if (victim < 0 || (cross && CkNodeOf(r[3 * victim + 1] - 1) == CkNodeOf(r[3 * victim + 2] - 1)))
        victim = i;
    }
    if (victim < 0) CkAbort("migrate_then_atsync: the balancer ordered no move in step 1");
    const int pe = r[3 * victim + 1] - 1, ordered = r[3 * victim + 2] - 1;
    if (needCross && CkNodeOf(pe) == CkNodeOf(ordered))
      CkAbort("migrate_then_atsync: the balancer ordered no move between processes in step 1");
    if (which == 4) {
      victimTo = 0;
      while (victimTo == pe || victimTo == ordered) victimTo++;
    }
    CkPrintf("[TEST] element %d on PE %d, ordered to PE %d: %s\n", victim, pe, ordered,
             which == 4 ? "moves elsewhere" : "destroyed");
    if (which == 4)
      arr[victim].moveElsewhere(victimTo);
    else
      arr[victim].ckDestroy();
    if (which != 5)
      for (int i = 0; i < n; i++)
        if (i != victim) arr[i].release();
    CkStartQD(CkCallback(CkIndex_Main::stepOver(), thisProxy));
  }
  void stepOver() {
    if (which == 5) CkAbort("migrate_then_atsync: which=5: the dropped move did not abort");
    arr.check(CkCallback(CkReductionTarget(Main, checked), thisProxy));
  }
  // r[3i]: element i present; r[3i+1]: its PE + 1; r[3i+2]: its resumes.
  void checked(int len, int* r) {
    for (int i = 0; i < n; i++) {
      const int expect = (which == 3 && i == victim) ? 0 : 1;
      if (r[3 * i] != expect)
        CkAbort("migrate_then_atsync: element %d present %d times after the step, expected %d", i,
                r[3 * i], expect);
      if (expect && r[3 * i + 2] != 1)
        CkAbort("migrate_then_atsync: element %d was handed the step back %d times", i,
                r[3 * i + 2]);
    }
    if (which == 4 && r[3 * victim + 1] - 1 != victimTo)
      CkAbort("migrate_then_atsync: element %d is on PE %d, not on PE %d where it moved itself",
              victim, r[3 * victim + 1] - 1, victimTo);
    CkPrintf("[TEST] step 1 complete with the dropped move\n");
    syncDone();
  }
  void syncDone() {
    if (++period == periods) {
      CkPrintf("PASS which=%d\n", which);
      CkExit();
    } else
      arr.dosync(period);
  }
  static void watchdog(void* arg, double) {
    Main* m = (Main*)arg;
    CkAbort("migrate_then_atsync: hung in load balancing step %d of %d (which=%d)", m->period + 1,
            periods, m->which);
  }
};

class Elem : public CBase_Elem {
  bool moving = false;
  int which = 0, n = 0;
  int resumes = 0;
  bool dropStep = false;  // in the step whose ordered moves are buffered

 public:
  Elem(int which_, int n_) : which(which_), n(n_) {
    usesAtSync = true;
    usesAutoMeasure = !dropMode(which);
  }
  Elem(CkMigrateMessage* m) : CBase_Elem(m) {}
  void pup(PUP::er& p) {
    p | moving;
    p | which;
    p | n;
    p | resumes;
    p | dropStep;
  }

  void mig(int which) {
    if (which == 2 || (which == 1 && thisIndex % 2 == 1)) {
      moving = true;
      migrateMe((CkMyPe() + 1) % CkNumPes());
    } else
      contribute(CkCallback(CkReductionTarget(Main, migDone), mainProxy));
  }
  void ckJustMigrated() {
    CBase_Elem::ckJustMigrated();
    if (moving) {
      moving = false;
      contribute(CkCallback(CkReductionTarget(Main, migDone), mainProxy));
    }
  }
  void UserSetLBLoad() { setObjTime(thisIndex < 4 ? 10.0 : 1.0); }
  void dosync(int period) {
    dropStep = dropMode(which) && period == 0;
    AtSync(which == 5 ? 0 : 1);
    if (dropStep) ReadyMigrate(false);  // AtSync(1) opened the window at the join
  }
  void report(const CkCallback& cb) {
    std::vector<int> r(3 * n, 0);
    r[3 * thisIndex] = 1;
    r[3 * thisIndex + 1] = CkMyPe() + 1;
    r[3 * thisIndex + 2] = getCkLocRec()->lbOrderedTo + 1;
    contribute(r, CkReduction::sum_int, cb);
  }
  // The buffered move leaves when this entry method returns.
  void release() { ReadyMigrate(true); }
  // With the window still closed, the ordered move stays buffered and the
  // element leaves when migrateMe's request runs.
  void moveElsewhere(int to) { migrateMe(to); }
  void check(const CkCallback& cb) {
    std::vector<int> r(3 * n, 0);
    r[3 * thisIndex] = 1;
    r[3 * thisIndex + 1] = CkMyPe() + 1;
    r[3 * thisIndex + 2] = resumes;
    contribute(r, CkReduction::sum_int, cb);
  }
  void ResumeFromSync() {
    resumes++;
    if (dropStep) {
      dropStep = false;  // Main waits for quiescence instead
      return;
    }
    contribute(CkCallback(CkReductionTarget(Main, syncDone), mainProxy));
  }
};

#include "migrate_then_atsync.def.h"
