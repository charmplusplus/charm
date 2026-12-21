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
// With "late" (3 and 4), every other element reopens its window first; at the
// next quiescence the destination must still be waiting (its elements not
// handed the step back, the victim still on its PE), and only then is the
// move dropped, so the drop is the destination's last event of the step.
//
// which = 6, 7: the element is gone before the balancer orders its move. The
// last element (H) does not join the first step, so the decision waits for
// its PE's statistics while every other PE has sent its own. At quiescence
// Main picks an element on another PE (the victim), which its PE listed in its
// statistics and which has no ordered move yet (one whose move will cross
// processes, if there is one):
//   6: Main destroys it;
//   7: it moves itself with migrateMe to a PE that is neither its own, nor its
//      destination, nor H's (needs 4 PEs);
// and at the next quiescence H joins the step. The decision then names the
// victim, which its PE no longer has. Every element but the destroyed one
// must be present exactly once, handed the step back exactly once, and on the
// next PE (RotateLB's move, so 6 and 7 need +balancer RotateLB), the moved
// one on the PE it chose. Two more steps follow.
// With "victim=<i>" (6 only), element i is the victim and the PEs are not
// checked, for another balancer: with 4level.json in two processes element 2's
// move goes through load tokens, so its order would come in multicastIDM.
#include "migrate_then_atsync.decl.h"
#include "cklocrec.h"

#include <cstring>
#include <vector>

CProxy_Main mainProxy;

static bool dropMode(int which) { return which >= 3; }
// The drop comes before the decision: one element holds the step back.
static bool holdMode(int which) { return which == 6 || which == 7; }

class Main : public CBase_Main {
  CProxy_Elem arr;
  int which, period = 0;
  int n;
  bool needCross = false, late = false;
  int fixedVictim = -1;
  int victim = -1, victimPe = -1, victimOrdered = -1, victimTo = -1;
  std::vector<int> pes;  // 6, 7: each element's PE before the decision
  static constexpr int periods = 3;

 public:
  Main(CkArgMsg* m) {
    which = m->argc > 1 ? atoi(m->argv[1]) : 1;
    for (int i = 2; i < m->argc; i++) {
      if (strcmp(m->argv[i], "cross") == 0)
        needCross = true;
      else if (strcmp(m->argv[i], "late") == 0)
        late = true;
      else if (strncmp(m->argv[i], "victim=", 7) == 0)
        fixedVictim = atoi(m->argv[i] + 7);
      else
        CkAbort("migrate_then_atsync: unknown argument %s", m->argv[i]);
    }
    delete m;
    if (which == 4 && CkNumPes() < 3) CkAbort("migrate_then_atsync: which=4 needs 3 PEs");
    if (which == 6 && CkNumPes() < 2) CkAbort("migrate_then_atsync: which=6 needs 2 PEs");
    if (which == 7 && CkNumPes() < 4) CkAbort("migrate_then_atsync: which=7 needs 4 PEs");
    if (late && which != 3 && which != 4)
      CkAbort("migrate_then_atsync: late applies to which=3 and which=4");
    if (fixedVictim >= 0 && which != 6)
      CkAbort("migrate_then_atsync: victim= applies to which=6");
    mainProxy = thisProxy;
    n = 4 * CkNumPes();
    arr = CProxy_Elem::ckNew(which, n, n);
    arr.mig(which);
    CcdCallFnAfter(watchdog, this, 30000);
  }
  void migDone() {
    arr.dosync(period);
    if (dropMode(which) && period == 0)
      CkStartQD(CkCallback(
          holdMode(which) ? CkIndex_Main::statsHeld() : CkIndex_Main::movesBuffered(),
          thisProxy));
  }
  static int held(int n) { return n - 1; }
  // 6, 7: every PE but H's has sent its statistics, and the decision waits for
  // H's PE: the program is quiet.
  void statsHeld() {
    arr.report(CkCallback(CkReductionTarget(Main, heldReported), thisProxy));
  }
  // r as in reported().
  void heldReported(int len, int* r) {
    pes.assign(n, -1);
    for (int i = 0; i < n; i++) {
      if (r[3 * i] != 1)
        CkAbort("migrate_then_atsync: element %d present %d times before the drop", i, r[3 * i]);
      if (r[3 * i + 2] != 0)
        CkAbort("migrate_then_atsync: element %d has an ordered move (to PE %d) before the "
                "held PE sent its statistics", i, r[3 * i + 2] - 1);
      pes[i] = r[3 * i + 1] - 1;
    }
    const int h = pes[held(n)];
    if (fixedVictim >= 0) {
      if (fixedVictim >= held(n) || pes[fixedVictim] == h)
        CkAbort("migrate_then_atsync: element %d is not a victim on another PE than PE %d",
                fixedVictim, h);
      victim = fixedVictim;
    }
    // Otherwise the first element on another PE, one whose move will cross
    // processes if there is one.
    for (int i = 0; i < n && fixedVictim < 0; i++) {
      if (pes[i] == h) continue;
      const bool cross = CkNodeOf(pes[i]) != CkNodeOf((pes[i] + 1) % CkNumPes());
      if (victim < 0 ||
          (cross && CkNodeOf(pes[victim]) == CkNodeOf((pes[victim] + 1) % CkNumPes())))
        victim = i;
    }
    if (victim < 0) CkAbort("migrate_then_atsync: every element is on PE %d", h);
    victimPe = pes[victim];
    victimOrdered = (victimPe + 1) % CkNumPes();  // RotateLB
    if (which == 7) {
      // Not H's PE: there the element would be listed in that PE's statistics
      // too, and ordered from there.
      victimTo = 0;
      while (victimTo == victimPe || victimTo == victimOrdered || victimTo == h) victimTo++;
    }
    CkPrintf("[TEST] element %d on PE %d, no move ordered yet (element %d on PE %d holds the "
             "step back): %s\n", victim, victimPe, held(n), h,
             which == 7 ? "moves elsewhere" : "destroyed");
    if (which == 7)
      arr[victim].moveElsewhere(victimTo);
    else
      arr[victim].ckDestroy();
    CkStartQD(CkCallback(CkIndex_Main::dropped(), thisProxy));
  }
  // The victim's PE no longer has it.
  void dropped() {
    arr[held(n)].joinLate();
    CkStartQD(CkCallback(CkIndex_Main::stepOver(), thisProxy));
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
    victimPe = pe;
    victimOrdered = ordered;
    if (which == 4) {
      victimTo = 0;
      while (victimTo == pe || victimTo == ordered) victimTo++;
    }
    CkPrintf("[TEST] element %d on PE %d, ordered to PE %d: %s%s\n", victim, pe, ordered,
             which == 4 ? "moves elsewhere" : "destroyed",
             late ? " after the other moves" : "");
    if (late) {
      for (int i = 0; i < n; i++)
        if (i != victim) arr[i].release();
      CkStartQD(CkCallback(CkIndex_Main::othersMoved(), thisProxy));
      return;
    }
    dropVictim();
    if (which != 5)
      for (int i = 0; i < n; i++)
        if (i != victim) arr[i].release();
    CkStartQD(CkCallback(CkIndex_Main::stepOver(), thisProxy));
  }
  void dropVictim() {
    if (which == 4)
      arr[victim].moveElsewhere(victimTo);
    else
      arr[victim].ckDestroy();
  }
  // late: every move but the victim's has been made.
  void othersMoved() {
    arr.check(CkCallback(CkReductionTarget(Main, waiting), thisProxy));
  }
  // r as in checked(). The destination must still be waiting for the victim's
  // move: none of its elements handed the step back, the victim still on its PE.
  void waiting(int len, int* r) {
    int atDest = 0;
    for (int i = 0; i < n; i++) {
      if (i == victim || r[3 * i + 1] - 1 != victimOrdered) continue;
      atDest++;
      if (r[3 * i + 2] != 0)
        CkAbort("migrate_then_atsync: element %d on PE %d was handed the step back before the "
                "dropped move to that PE", i, victimOrdered);
    }
    if (atDest == 0)
      CkAbort("migrate_then_atsync: no element on PE %d, the dropped move's destination",
              victimOrdered);
    if (r[3 * victim] != 1 || r[3 * victim + 1] - 1 != victimPe)
      CkAbort("migrate_then_atsync: element %d left PE %d before the drop", victim, victimPe);
    CkPrintf("[TEST] PE %d waits with %d arrived elements; element %d handed the step back %d "
             "times on PE %d\n", victimOrdered, atDest, victim, r[3 * victim + 2], victimPe);
    dropVictim();
    CkStartQD(CkCallback(CkIndex_Main::stepOver(), thisProxy));
  }
  void stepOver() {
    if (which == 5) CkAbort("migrate_then_atsync: which=5: the dropped move did not abort");
    arr.check(CkCallback(CkReductionTarget(Main, checked), thisProxy));
  }
  // r[3i]: element i present; r[3i+1]: its PE + 1; r[3i+2]: its resumes.
  void checked(int len, int* r) {
    const bool destroyed = which == 3 || which == 6;
    for (int i = 0; i < n; i++) {
      const int expect = (destroyed && i == victim) ? 0 : 1;
      if (r[3 * i] != expect)
        CkAbort("migrate_then_atsync: element %d present %d times after the step, expected %d", i,
                r[3 * i], expect);
      if (expect && r[3 * i + 2] != 1)
        CkAbort("migrate_then_atsync: element %d was handed the step back %d times", i,
                r[3 * i + 2]);
      if (expect && holdMode(which) && fixedVictim < 0) {
        const int want = (i == victim) ? victimTo : (pes[i] + 1) % CkNumPes();
        if (r[3 * i + 1] - 1 != want)
          CkAbort("migrate_then_atsync: element %d is on PE %d after the step, expected PE %d", i,
                  r[3 * i + 1] - 1, want);
      }
    }
    if ((which == 4 || which == 7) && r[3 * victim + 1] - 1 != victimTo)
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
    if (dropStep && holdMode(which)) {
      if (thisIndex != n - 1) AtSync();  // H joins later, in joinLate()
      return;
    }
    AtSync(which == 5 ? 0 : 1);
    if (dropStep) ReadyMigrate(false);  // AtSync(1) opened the window at the join
  }
  void joinLate() { AtSync(); }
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
