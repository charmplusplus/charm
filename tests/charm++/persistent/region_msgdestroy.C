/* region_msgdestroy: destroys under +region_messages (doc/internals/
 * persistent-family.md, Message mode) with messages still on their way to the
 * owner. Needs +region_messages; the PEs it names in one process (it prints
 * "skipped" and passes otherwise). One mode per run:
 *
 * counter_first, region_first (+p2): P[0] on PE 0 owns a region of two pieces
 * and a counter C of 2 that both pieces' targets name; Q[1] on PE 1 holds the
 * targets. P[0] sends itself tear() and Q[1] the targets; tear() sends itself
 * again until Q[1] has issued its two puts (a flag in the process), so the
 * puts are queued on PE 0 when it destroys C and the region in one entry method, in
 * that order (counter_first) or the other. The manual allows either order
 * without waiting. Checked: both destroy callbacks come, the two puts are
 * applied (none dropped), C's round does not run its action after the
 * destroys were called, and C's destroy waited for the region naming it
 * (counterWaits). Without that wait the puts find C's Converse destroy begun
 * and abort ("which is destroyed (+region_messages)").
 *
 * lost_count (+p4): W[0] (PE 0) owns a region of two pieces with targets
 * without a counter: piece 0 for X[3] (PE 3, array X), piece 1 for Y[2]
 * (PE 2, array Y). X puts 4 times; once those are applied W migrates to PE 1
 * (migrateMe); then array X is destroyed whole, so X's report of its 4 puts
 * goes to W's old PE and epoch and is lost. Y puts twice; W's tear() sends
 * itself again until they are issued (they are then queued on PE 1), destroys
 * the region, and spins until Y has replied to the detach with its count of 2
 * (the hook CkPersistentDetachReplyHookForTest). The reply, a Converse
 * message, is in PE 1's urgent queue, which the scheduler drains first, so
 * it is applied before Y's puts. Checked: the destroy completes after Y's 2 puts are applied
 * (6 applied, none dropped). Without the wait counted per origin, X's 4
 * applied puts make up for Y's 2 in flight, the destroy completes at Y's
 * reply, and Y's puts abort at W ("which is destroyed (+region_messages)").
 */
#include "region_msgdestroy.decl.h"
#include "ckpersistent-impl.h"  // CkPersistentMigrationCountsHere, the hook
#include <atomic>
#include <cstring>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_Tally tally;
/*readonly*/ int mode;

enum { CounterFirst, RegionFirst, LostCount };
static const int W_INTS = 16;
static std::atomic<int> putsIssued{0}, yReplied{0};

static void detachReplied(const CkObjId&, const CkObjId&) { yReplied.store(1, std::memory_order_release); }

enum { kApplied, kDropped, kWaits, kN };

class Main : public CBase_Main {
  int pes = 2;

 public:
  Main(CkArgMsg* m) {
    mode = -1;
    for (int a = 1; a < m->argc; a++) {
      if (!strcmp(m->argv[a], "counter_first")) mode = CounterFirst;
      else if (!strcmp(m->argv[a], "region_first")) mode = RegionFirst;
      else if (!strcmp(m->argv[a], "lost_count")) mode = LostCount;
      else if (m->argv[a][0] != '+') CkAbort("region_msgdestroy: unknown argument %s\n", m->argv[a]);
    }
    delete m;
    if (mode < 0) CkAbort("region_msgdestroy: give counter_first, region_first or lost_count\n");
    if (!CkPersistentMessageMode()) CkAbort("region_msgdestroy: run it with +region_messages\n");
    mainProxy = thisProxy;
    pes = mode == LostCount ? 4 : 2;
    if (CkNumPes() < pes || CkNodeOf(pes - 1) != CkNodeOf(0)) {
      CkPrintf("region_msgdestroy: skipped: needs PEs 0 to %d in one process\nregion_msgdestroy: PASS\n", pes - 1);
      CkExit();
      return;
    }
    tally = CProxy_Tally::ckNew();
    CkPersistentDetachReplyHookForTest = detachReplied;  // one process
    if (mode == LostCount) {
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
    CkPrintf("region_msgdestroy: applied %llu dropped %llu counter destroys that waited %llu\n",
             (unsigned long long)v[kApplied], (unsigned long long)v[kDropped], (unsigned long long)v[kWaits]);
    const uint64_t applied = mode == LostCount ? 6 : 2;
    if (v[kApplied] != applied || v[kDropped] != 0) CkAbort("region_msgdestroy: FAIL: message counts\n");
    if (mode != LostCount && v[kWaits] != 1)
      CkAbort("region_msgdestroy: FAIL: the counter's destroy did not wait for the region naming it\n");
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
    uint64_t v[kN] = {c.msgApplied, c.msgDropped, c.counterWaits};
    contribute(sizeof(v), v, CkReduction::sum_ulong_long, CkCallback(CkIndex_Main::counted(NULL), mainProxy));
  }
};

/* counter_first, region_first */

class P : public CBase_P {
  CkRegion reg;
  CkCounter C;
  int destroys = 0;
  bool tearing = false;  // the destroys were called

 public:
  P(CkArrayID qid) {
    CProxy_Q q(qid);
    reg = CkRegion::alloc(2 * W_INTS * sizeof(int));
    reg.addPiece(0, W_INTS * sizeof(int));
    reg.addPiece(W_INTS * sizeof(int), W_INTS * sizeof(int));
    C = CkCounter(2, CkCallback(CkIndex_P::fired(NULL), thisProxy[thisIndex]));
    CkOrigin o(q[1]);
    q[1].take(reg.target(0, C, o), reg.target(1, C, o));
    thisProxy[thisIndex].tear();
  }
  P(CkMigrateMessage*) {}
  // Polls by sending itself a message until Q[1] has issued its puts, which
  // are then queued on this PE (sent to it directly) and arrive after the
  // destroys.
  void tear() {
    if (putsIssued.load(std::memory_order_acquire) < 2) {
      thisProxy[thisIndex].tear();
      return;
    }
    tearing = true;
    const CkCallback d(CkIndex_P::destroyed(), thisProxy[thisIndex]);
    if (mode == CounterFirst) {
      C.destroy(d);
      reg.destroy(d);
    } else {
      reg.destroy(d);
      C.destroy(d);
    }
  }
  // Under +randomized_msgq both puts can be applied before tear() runs again,
  // and the round then fires, legally, before the destroys
  void fired(CkDataMsg* m) {
    delete m;
    if (tearing) CkAbort("region_msgdestroy: FAIL: the counter's action ran after its destroy was called\n");
  }
  void destroyed() {
    if (++destroys == 2) mainProxy.done();
  }
};

class Q : public CBase_Q {
 public:
  Q() {}
  Q(CkMigrateMessage*) {}
  void take(CkTarget a, CkTarget b) {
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
  // Y has issued its puts (they wait on PE 0)
  void tear() {
    if (putsIssued.load(std::memory_order_acquire) < 2) {
      thisProxy[thisIndex].tear();
      return;
    }
    reg.destroy(CkCallback(CkIndex_W::destroyed(), thisProxy[thisIndex]));
    while (yReplied.load(std::memory_order_acquire) == 0) {  // Y's reply, after its puts
    }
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

#include "region_msgdestroy.def.h"
