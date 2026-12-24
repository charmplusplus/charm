/* region_msgdestroy: destroys under +region_messages (doc/internals/
 * persistent-family.md, Message mode) with messages still on their way to the
 * owner. Needs +region_messages; the PEs it names in one process (it prints
 * "skipped" and passes otherwise). One mode per run:
 *
 * counter_first, region_first (+p2): P[0] on PE 0 owns a region of two pieces
 * and a counter C of 2 that both pieces' targets name; Q[1] on PE 1 holds the
 * targets. P[0] sends itself tear() and Q[1] the targets; tear() sends itself
 * again until Q[1] has the targets, which then waits in take() until tear()
 * spins (flags in the process); tear() spins until Q[1] has issued its two
 * puts, so the puts are queued on PE 0, behind tear(), when it destroys C and
 * the region in that entry method, in that order (counter_first) or the
 * other (checked with
 * -fifo: fewer than 2 puts applied when tear() runs; under +randomized_msgq
 * tear() may run after them, legally). The manual allows either order
 * without waiting. C's Converse destroy begins before the puts arrive (in
 * counter_first at once; in region_first once the region's detach has gone)
 * and completes after the region's (Converse pairs them at the target's
 * making), so the puts find the counter there, destroying, and are applied
 * without its contribution. Checked: both destroy callbacks come, the two
 * puts are applied (none dropped), C's round does not run its action after
 * the destroys were called, and with -fifo (the lines without
 * +randomized_msgq) at least one put was applied to the destroying counter
 * (msgToDestroying) and C's destroy callback came after the region's (the
 * manual's rule). Without the rule for a destroying counter the puts abort
 * ("which is destroyed (+region_messages)").
 *
 * counter_first_migrated (+p3): as counter_first, but P[0] migrates to PE 2
 * (migrateMe) once Q[1] has the targets, and Q[1] puts only after P[0]'s
 * arrival. Converse's pairing of the region and C is made again at the
 * arrival (sendUpdates), so C's destroy still waits for the region's.
 * Checked as counter_first. Without the pairing C's destroy completes at once
 * and a put finds C gone and aborts.
 *
 * origins_gone_migrated (+p3): Q[1] puts at once; once C's round fires, P[0]
 * destroys Q's array, and once it is gone on PE 0 (which erases P[0]'s origin
 * records) migrates to PE 2 and there destroys C and then the region. No
 * origin record names the pair any more, so only the region's own list of
 * counters (counterIds) pairs them again at the arrival. Checked with -fifo:
 * C's destroy callback comes after the region's. Pairing from the origin
 * records alone leaves C unpaired: its destroy completes at once (its
 * callback first) and frees the Converse counter that the region's destroy
 * still reads.
 *
 * lost_count (+p4): W[0] (PE 0) owns a region of two pieces with targets
 * without a counter: piece 0 for X[3] (PE 3, array X), piece 1 for Y[2]
 * (PE 2, array Y). X puts 4 times; once those are applied W migrates to PE 1
 * (migrateMe); then array X is destroyed whole, so X's report of its 4 puts
 * goes to W's old PE and epoch and is lost. Y puts twice; W's tear() spins
 * until they are issued (they are then queued on PE 1, behind it), destroys
 * the region, and spins until Y has replied to the detach with its count of 2
 * (the hook CkPersistentDetachReplyHookForTest). The reply, a Converse
 * message, is in PE 1's urgent queue, which the scheduler drains first, so
 * it is applied before Y's puts. Checked: the destroy completes after Y's 2 puts are applied
 * (6 applied, none dropped). Without the wait counted per origin, X's 4
 * applied puts make up for Y's 2 in flight, the destroy completes at Y's
 * reply, and Y's puts abort at W ("which is destroyed (+region_messages)").
 *
 * late_report (+p2): LOwner[0] (PE 0, never migrates) owns a region R of one
 * piece and a separate counter C of 2; LOrigin[1] (PE 1) holds the target
 * (R, C), puts twice, and then spins until R's destroy callback has run (a
 * flag in the process), so PE 1 handles its array's destruction after that.
 * Once C's round fires (both puts applied), the owner destroys the origin's
 * array and, once the array is gone on PE 0 (R's destroy then sends no
 * detach), destroys R. The origin's deletion on PE 1 then sends the owner its
 * unrequested count report of 2 puts through (R, C), which arrives after R's
 * balances were dropped (countsUnasked); only then C is destroyed. Checked: C's
 * destroy completes (2 applied, none dropped, one unrequested report). Without
 * the check in applyCounts that the report's region still exists, the report
 * leaves C owing 2 messages for ever and C's destroy never completes (the
 * watchdog aborts after 60 s).
 *
 * A watchdog on PE 0 aborts any mode that has not finished after 60 s.
 */
#include "region_msgdestroy.decl.h"
#include "ckpersistent-impl.h"  // CkPersistentMigrationCountsHere, the hook
#include <atomic>
#include <cstring>
#include <cstdlib>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_Tally tally;
/*readonly*/ int mode;

enum { CounterFirst, RegionFirst, LostCount, LateReport, CounterFirstMigrated, OriginsGoneMigrated, NModes };
static const char* const modeNames[NModes] = {"counter_first", "region_first", "lost_count", "late_report",
                                              "counter_first_migrated", "origins_gone_migrated"};
static bool fifo = false;  // -fifo: the scheduler's queue is FIFO (no +randomized_msgq)
static const int W_INTS = 16;
static std::atomic<int> putsIssued{0}, yReplied{0}, regionGone{0};
static std::atomic<int> taken{0}, tearSpins{0};  // counter_first, region_first: the handshake

static void watchdog(void*, double) {
  CkAbort("region_msgdestroy %s: FAIL: not finished after 60 s\n", modeNames[mode]);
}

// Spins until flag reaches n; aborts after 30 s.
static void spinUntil(const std::atomic<int>& flag, int n, const char* what) {
  const double t0 = CkWallTimer();
  while (flag.load(std::memory_order_acquire) < n)
    if (CkWallTimer() - t0 > 30.0)
      CkAbort("region_msgdestroy %s: FAIL: %s did not happen within 30 s\n", modeNames[mode], what);
}

static void detachReplied(const CkObjId&, const CkObjId&) { yReplied.store(1, std::memory_order_release); }

enum { kApplied, kDropped, kToDestroying, kUnasked, kN };

class Main : public CBase_Main {
  int pes = 2;

 public:
  Main(CkArgMsg* m) {
    mode = -1;
    for (int a = 1; a < m->argc; a++) {
      int k = 0;
      while (k < NModes && strcmp(m->argv[a], modeNames[k])) k++;
      if (k < NModes) mode = k;
      else if (!strcmp(m->argv[a], "-fifo")) fifo = true;
      else if (m->argv[a][0] != '+') CkAbort("region_msgdestroy: unknown argument %s\n", m->argv[a]);
    }
    delete m;
    if (mode < 0)
      CkAbort("region_msgdestroy: give counter_first, region_first, counter_first_migrated, "
              "origins_gone_migrated, lost_count or late_report\n");
    if (!CkPersistentMessageMode()) CkAbort("region_msgdestroy: run it with +region_messages\n");
    mainProxy = thisProxy;
    pes = mode == LostCount ? 4 : mode == CounterFirstMigrated || mode == OriginsGoneMigrated ? 3 : 2;
    if (CkNumPes() < pes || CkNodeOf(pes - 1) != CkNodeOf(0)) {
      CkPrintf("region_msgdestroy: skipped: needs PEs 0 to %d in one process\nregion_msgdestroy: PASS\n", pes - 1);
      CkExit();
      return;
    }
    tally = CProxy_Tally::ckNew();
    CkPersistentDetachReplyHookForTest = detachReplied;  // one process
    CcdCallFnAfter(watchdog, nullptr, 60000.0);
    if (mode == LateReport) {
      CProxy_LOrigin a = CProxy_LOrigin::ckNew();
      a[1].insert(1);
      a.doneInserting();
      CProxy_LOwner o = CProxy_LOwner::ckNew();
      o[0].insert(a.ckGetArrayID(), 0);
      o.doneInserting();
    } else if (mode == LostCount) {
      CProxy_X x = CProxy_X::ckNew();
      x[3].insert(3);
      x.doneInserting();
      CProxy_Y y = CProxy_Y::ckNew();
      y[2].insert(2);
      y.doneInserting();
      xArray = x.ckGetArrayID();
      CProxy_W w = CProxy_W::ckNew();
      w[0].insert(x.ckGetArrayID(), y.ckGetArrayID(), 0);
      w.doneInserting();
      wArray = w.ckGetArrayID();
      yArray = y.ckGetArrayID();
    } else {
      CProxy_Q q = CProxy_Q::ckNew();
      q[1].insert(1);
      q.doneInserting();
      CProxy_P p = CProxy_P::ckNew();
      p[0].insert(q.ckGetArrayID(), 0);
      p.doneInserting();
    }
  }
  CkArrayID xArray, yArray, wArray;

  // lost_count: W[0] has arrived on PE 1
  void moved() {
    CProxy_CkArray(xArray).ckDestroy();  // the whole array
    CkStartQD(CkCallback(CkIndex_Main::originGone(), thisProxy));
  }
  void originGone() {
    CProxy_W(wArray)[0].tear();
    CProxy_Y(yArray)[2].go();
  }
  void done() { CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy)); }
  void quiet() { tally.report(); }
  void counted(CkReductionMsg* msg) {
    const uint64_t* v = (const uint64_t*)msg->getData();
    CkPrintf("region_msgdestroy: applied %llu (to a destroying counter %llu) dropped %llu unrequested count "
             "reports %llu\n",
             (unsigned long long)v[kApplied], (unsigned long long)v[kToDestroying], (unsigned long long)v[kDropped],
             (unsigned long long)v[kUnasked]);
    const uint64_t applied = mode == LostCount ? 6 : 2;
    if (v[kApplied] != applied || v[kDropped] != 0) CkAbort("region_msgdestroy: FAIL: message counts\n");
    if (mode == LateReport && v[kUnasked] != 1)
      CkAbort("region_msgdestroy: FAIL: the origin's report did not come unrequested\n");
    if ((mode == CounterFirst || mode == RegionFirst || mode == CounterFirstMigrated) && fifo && v[kToDestroying] < 1)
      CkAbort("region_msgdestroy: FAIL: no put was applied to the counter after its Converse destroy began\n");
    delete msg;
    CkPrintf("region_msgdestroy: PASS\n");
    CkExit();
  }
};

class Tally : public CBase_Tally {
 public:
  Tally() {}
  void report() {
    const CkPersistentMigrationCounts& c = CkPersistentMigrationCountsHere();
    uint64_t v[kN] = {c.msgApplied, c.msgDropped, c.msgToDestroying, c.countsUnasked};
    contribute(sizeof(v), v, CkReduction::sum_ulong_long, CkCallback(CkIndex_Main::counted(NULL), mainProxy));
  }
};

/* counter_first, region_first, counter_first_migrated */

class P : public CBase_P {
  CProxy_Q q;
  CkRegion reg;
  CkCounter C;
  int destroys = 0;
  bool tearing = false;     // the destroys were called
  bool regionDone = false;  // the region's destroy callback came

 public:
  P(CkArrayID qid) : q(qid) {
    reg = CkRegion::alloc(2 * W_INTS * sizeof(int));
    reg.addPiece(0, W_INTS * sizeof(int));
    reg.addPiece(W_INTS * sizeof(int), W_INTS * sizeof(int));
    C = CkCounter(2, CkCallback(CkIndex_P::fired(NULL), thisProxy[thisIndex]));
    CkOrigin o(q[1]);
    q[1].take(reg.target(0, C, o), reg.target(1, C, o));
    if (mode == CounterFirstMigrated) thisProxy[thisIndex].migrate();
    else if (mode != OriginsGoneMigrated) thisProxy[thisIndex].tear();  // there: after the round (fired)
  }
  P(CkMigrateMessage*) {}
  void pup(PUP::er& p) override {
    p | q;
    p | reg;
    p | C;
    p | destroys;
    p | tearing;
    p | regionDone;
  }
  // counter_first_migrated: to PE 2; Q[1] puts once P[0] is there.
  // origins_gone_migrated: to PE 2 once Q's array is gone here.
  void migrate() {
    if (mode == OriginsGoneMigrated && !CkArrayGoneHere(q.ckGetArrayID())) {
      thisProxy[thisIndex].migrate();
      return;
    }
    migrateMe(2);
  }
  void ckJustMigrated() override {
    ArrayElement::ckJustMigrated();
    if (mode == CounterFirstMigrated) q[1].go();
    thisProxy[thisIndex].tear();
  }
  // Spins until Q[1] has issued its puts, which are then queued on this PE
  // behind this entry and are applied after the destroys.
  void tear() {
    if (mode == CounterFirst || mode == RegionFirst) {
      if (taken.load(std::memory_order_acquire) == 0) {  // Q[1]'s take may need this PE
        thisProxy[thisIndex].tear();
        return;
      }
      tearSpins.store(1, std::memory_order_release);
    }
    spinUntil(putsIssued, 2, "Q[1]'s puts");
    const uint64_t applied = CkPersistentMigrationCountsHere().msgApplied;
    if (fifo && mode != OriginsGoneMigrated && applied >= 2)
      CkAbort("region_msgdestroy %s: FAIL: both puts were applied before the destroys\n", modeNames[mode]);
    tearing = true;
    const CkCallback dr(CkIndex_P::regionDestroyed(), thisProxy[thisIndex]);
    const CkCallback dc(CkIndex_P::counterDestroyed(), thisProxy[thisIndex]);
    if (mode != RegionFirst) {
      C.destroy(dc);
      reg.destroy(dr);
    } else {
      reg.destroy(dr);
      C.destroy(dc);
    }
  }
  // Under +randomized_msgq both puts can be applied before tear() runs again,
  // and the round then fires, legally, before the destroys
  void fired(CkDataMsg* m) {
    delete m;
    if (tearing) CkAbort("region_msgdestroy: FAIL: the counter's action ran after its destroy was called\n");
    if (mode == OriginsGoneMigrated) {  // the origins' transfers have completed
      CProxy_CkArray(q.ckGetArrayID()).ckDestroy();
      thisProxy[thisIndex].migrate();
    }
  }
  void regionDestroyed() {
    regionDone = true;
    destroyed();
  }
  // a counter's destroy completes after the destroys of the regions naming it
  void counterDestroyed() {
    if (fifo && !regionDone)
      CkAbort("region_msgdestroy %s: FAIL: the counter's destroy completed before its region's\n", modeNames[mode]);
    destroyed();
  }
  void destroyed() {
    if (++destroys == 2) mainProxy.done();
  }
};

class Q : public CBase_Q {
  CkTarget a, b;

 public:
  Q() {}
  Q(CkMigrateMessage*) {}
  void take(CkTarget ta, CkTarget tb) {
    a = ta;
    b = tb;
    if (mode == CounterFirstMigrated) return;  // go(), after P[0]'s migration
    if (mode == CounterFirst || mode == RegionFirst) {
      taken.store(1, std::memory_order_release);
      spinUntil(tearSpins, 1, "P[0]'s tear");  // the puts then queue behind it
    }
    go();
  }
  void go() {
    if (!a.valid()) {  // the targets are still on their way (+randomized_msgq)
      thisProxy[thisIndex].go();
      return;
    }
    int buf[W_INTS];
    for (int k = 0; k < W_INTS; k++) buf[k] = k;
    CkPut(a, buf, sizeof(buf));
    CkPut(b, buf, sizeof(buf));
    putsIssued.store(2, std::memory_order_release);
  }
};

/* lost_count */

class W : public CBase_W {
  CkRegion reg;
  bool destroyedOk = false;

 public:
  W(CkArrayID xid, CkArrayID yid) {
    CProxy_X x(xid);
    CProxy_Y y(yid);
    reg = CkRegion::alloc(2 * W_INTS * sizeof(int));
    reg.addPiece(0, W_INTS * sizeof(int));
    reg.addPiece(W_INTS * sizeof(int), W_INTS * sizeof(int));
    x[3].take(reg.target(0, CkOrigin(x[3])), thisProxy.ckGetArrayID());
    y[2].take(reg.target(1, CkOrigin(y[2])));
  }
  W(CkMigrateMessage*) {}
  void pup(PUP::er& p) override {
    p | reg;
    p | destroyedOk;
  }
  // X's 4 puts are applied here (PE 0) before the migration
  void xDone() {
    if (CkPersistentMigrationCountsHere().msgApplied < 4) {
      thisProxy[thisIndex].xDone();
      return;
    }
    migrateMe(1);
  }
  void ckJustMigrated() override {
    ArrayElement::ckJustMigrated();
    mainProxy.moved();
  }
  // Y's puts are then queued on this PE, behind this entry
  void tear() {
    spinUntil(putsIssued, 2, "Y's puts");
    if (fifo && CkPersistentMigrationCountsHere().msgApplied >= 2)  // this PE applies only Y's
      CkAbort("region_msgdestroy lost_count: FAIL: both of Y's puts were applied before the destroy\n");
    reg.destroy(CkCallback(CkIndex_W::destroyed(), thisProxy[thisIndex]));
    spinUntil(yReplied, 1, "Y's detach reply");  // after its puts
  }
  void destroyed() { mainProxy.done(); }
};

class X : public CBase_X {
 public:
  X() {}
  X(CkMigrateMessage*) {}
  void take(CkTarget t, CkArrayID wid) {
    int buf[W_INTS];
    for (int k = 0; k < W_INTS; k++) buf[k] = k;
    for (int i = 0; i < 4; i++) CkPut(t, buf, sizeof(buf));
    CProxy_W(wid)[0].xDone();
  }
};

class Y : public CBase_Y {
  CkTarget t;

 public:
  Y() {}
  Y(CkMigrateMessage*) {}
  void pup(PUP::er& p) override { p | t; }
  void take(CkTarget target) { t = target; }
  void go() {
    int buf[W_INTS];
    for (int k = 0; k < W_INTS; k++) buf[k] = 100 + k;
    CkPut(t, buf, sizeof(buf));
    CkPut(t, buf, sizeof(buf));
    putsIssued.store(2, std::memory_order_release);
  }
};

/* late_report */

class LOwner : public CBase_LOwner {
  CkArrayID aid;
  CkRegion reg;
  CkCounter C;

 public:
  LOwner(CkArrayID a) : aid(a) {
    CProxy_LOrigin origins(aid);
    reg = CkRegion::alloc(W_INTS * sizeof(int));
    reg.addPiece(0, W_INTS * sizeof(int));
    C = CkCounter(2, CkCallback(CkIndex_LOwner::fired(NULL), thisProxy[thisIndex]));
    origins[1].take(reg.target(0, C, CkOrigin(origins[1])));
  }
  LOwner(CkMigrateMessage*) {}
  // both puts applied: the origin's array is destroyed (its transfers have completed)
  void fired(CkDataMsg* m) {
    delete m;
    CProxy_CkArray(aid).ckDestroy();
    thisProxy[thisIndex].tear();
  }
  // once the array is gone on this PE, R's destroy waits for no reply from it
  void tear() {
    if (!CkArrayGoneHere(aid)) {
      thisProxy[thisIndex].tear();
      return;
    }
    reg.destroy(CkCallback(CkIndex_LOwner::regionDone(), thisProxy[thisIndex]));
  }
  void regionDone() {
    regionGone.store(1, std::memory_order_release);
    thisProxy[thisIndex].counterDestroy();
  }
  // after the origin's unrequested report has been applied here
  void counterDestroy() {
    if (CkPersistentMigrationCountsHere().countsUnasked == 0) {
      thisProxy[thisIndex].counterDestroy();
      return;
    }
    C.destroy(CkCallback(CkIndex_LOwner::counterDone(), thisProxy[thisIndex]));
  }
  void counterDone() { mainProxy.done(); }
};

class LOrigin : public CBase_LOrigin {
 public:
  LOrigin() {}
  LOrigin(CkMigrateMessage*) {}
  // PE 1 handles the array's destruction only after R's destroy callback
  void take(CkTarget t) {
    int buf[W_INTS];
    for (int k = 0; k < W_INTS; k++) buf[k] = k;
    CkPut(t, buf, sizeof(buf));
    CkPut(t, buf, sizeof(buf));
    spinUntil(regionGone, 1, "the region's destroy");
  }
};

#include "region_msgdestroy.def.h"
