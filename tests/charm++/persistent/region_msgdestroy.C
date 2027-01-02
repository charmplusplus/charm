/* region_msgdestroy: destroys under +region_messages (doc/internals/
 * persistent-family.md, Message mode) with messages still on their way to the
 * owner. Needs +region_messages; the PEs it names in one process, and for the
 * last three modes the last PE in another (it prints "skipped" and passes
 * otherwise). One mode per run:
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
 * (migrateMe); then array X is destroyed whole, and nothing reports X's 4
 * puts to W (an origin reports its messages only in its detach replies). Y
 * puts twice; W's tear() spins
 * until they are issued (they are then queued on PE 1, behind it), destroys
 * the region, and spins until Y has replied to the detach with its count of 2
 * (the hook CkPersistentDetachReplyHookForTest). The reply, a Converse
 * message, is in PE 1's urgent queue, which the scheduler drains first, so
 * it is applied before Y's puts. Checked: the destroy completes after Y's 2 puts are applied
 * (6 applied, none dropped). Without the wait counted per origin, X's 4
 * applied puts make up for Y's 2 in flight, the destroy completes at Y's
 * reply, and Y's puts find the region destroyed and are dropped (W stopped
 * waiting for X's origins when X's destruction reached PE 1, originsGone),
 * so the counts read 4 applied and 2 dropped.
 *
 * origin_deleted (+p2): DOwner[0] (PE 0) owns a region R of one piece and a
 * counter C of 4 that R's target names; GOrigin[1] (PE 1, array A) holds the
 * target. DOwner[0]'s tear() spins until GOrigin[1] has put 4 times and the
 * puts' .done callbacks have run (in message mode at once), so the 4 messages
 * are queued on PE 0 behind tear(), and then until Tally[1] has destroyed A's
 * branch on PE 1, which deletes GOrigin[1] with its 4 messages sent (checked
 * there: 4 sent before the deletion) and none handled (checked in tear(): none
 * applied or dropped on PE 0). tear() then destroys R and C: R's destroy
 * sends GOrigin[1] a detach, which nothing answers, and waits for its reply;
 * tear() then destroys A's branch on PE 0 directly, which ends that wait
 * (CkPersistentArrayGone) and starts R's Converse destroy (checked: one
 * destroy in progress on PE 0 before, none after, CkPersistentLiveCount). The
 * deleted origin reports nothing, so the destroy waits for none of its
 * messages; they are handled after tear() returns, find R destroyed or
 * destroying, and are dropped (their origin's array is gone on PE 0).
 * Checked: both destroy callbacks come, C's round never fires, 4 dropped and
 * none applied.
 *
 * origin_deleted_migrated (+p3): as origin_deleted, but A's branch on PE 2 is
 * destroyed too (Tally[2]) while tear() spins, and once GOrigin[1] is
 * deleted DOwner[0] migrates to PE 2 (ckMigrate, which migrates it before
 * returning) with its origin record for GOrigin[1]; tear() on PE 0 spins
 * until DOwner[0] has destroyed R and C in ckJustMigrated on PE 2, where R's
 * destroy sends no detach (sendDetaches skips GOrigin[1], whose array is gone
 * on PE 2) and waits for no reply (checked: no destroy in progress on PE 2).
 * The 4 messages, which PE 0 forwards after tear() returns, reach DOwner[0]
 * on PE 2 and are dropped there. Checked as origin_deleted.
 *
 * origin_deleted_applied (+p3): as origin_deleted, but GOrigin[1]'s 4 puts
 * are applied first: C's round fires, and DOwner[0]'s record keeps a balance
 * of +4 for GOrigin[1], which its deletion never reports. Then Tally[1] and
 * Tally[2] destroy A's branches on PEs 1 and 2 (GOrigin[1] deleted), and
 * DOwner[0] destroys A's branch on PE 0 directly, which erases that balance
 * (CkPersistentArrayGone; checked with CkPersistentMsgBalancesHere: 1
 * before, 0 after). DOwner[0] then migrates to PE 2 and on to PE 1, and there
 * destroys R and C, which wait for nothing (no origin record is left).
 * Checked: 4 applied, none dropped, both destroy callbacks come, and no
 * region, counter or destroy is left on PE 1 (CkPersistentLiveCount 0).
 * With -device (mock device operations) R is device memory, and PE 0's test
 * gate (CkPersistentGateCopiesForTest) holds the owner's copies of the 4
 * puts into it: A's destruction reaches PEs 1, 2 and then 0 while all 4
 * are held (no balance yet, checked), and the gate then opens. The puts are
 * applied after their origin's array is gone here, so the +4 they add must
 * not stay (checked when C's round has fired: no message balance on PE 0).
 * Without that, the balance stays with DOwner[0] for ever.
 *
 * array_gone_migrated (+p4, two processes): GOwner[0] (PE 0) owns a region
 * R1 whose target GOrigin[1] (PE 1, array A) holds, and a region R2 that stays
 * live until the end. GOwner[0]'s tear() spins until GOrigin[1] has put 4
 * times into R1 and the puts' .done callbacks have all run (in message mode
 * at once), so the 4 messages are queued on PE 0 behind tear(): the
 * transfers have completed, and the program destroys A. Its destruction
 * reaches PE 0 first: tear() destroys A's branch there directly (A's
 * ckDestroy, called on the local branch), which erases GOwner[0]'s origin
 * records for A (CkPersistentArrayGone), and then migrates GOwner[0]
 * (ckMigrate, which migrates it before returning) to the last PE, in the
 * other process, whose branch of A is still there. There ckJustMigrated
 * destroys R1 before any of the messages, which PE 0 forwards, reach it.
 * Each is late (its region is destroyed) and
 * comes from an array not destroyed on that PE; it is dropped because the
 * owner noted A when it stopped waiting for A's origins. Only once the 4 are
 * dropped there does GOwner[0] destroy A's other branches (the destruction
 * reaching those PEs later, an order a broadcast ckDestroy allows) and R2.
 * The run ends by quiescence. Checked: 4 dropped, none applied. Without the
 * owner's note the first message aborts ("which is destroyed
 * (+region_messages)").
 *
 * detach_gone_migrated (+p6, two processes, PEs 0 to 2 in the first): as
 * array_gone_migrated, but A's destruction reaches PE 2 first (Tally[2]
 * destroys A's branch there; tear() spins until it has), GOwner[0] migrates
 * from PE 0, where A is live, to PE 2 with its origin record for GOrigin[1],
 * destroys R1 there in ckJustMigrated (sendDetaches skips GOrigin[1], whose
 * array is gone on PE 2), and once R1's destroy callback has come migrates on
 * to the last PE, in the other process; tear() on PE 0 spins until then. The
 * messages then reach GOwner[0] there and are dropped by the note made in
 * sendDetaches. Checked as array_gone_migrated.
 *
 * teardown_gone_migrated (+p6, two processes, PEs 0 to 2 in the first): as
 * detach_gone_migrated, but A's destruction reaches PE 1 first (Tally[1]
 * destroys A's branch there, deleting GOrigin[1], which then answers no
 * detach; tear() spins until it has). On PE 2, where A is live, ckJustMigrated
 * destroys R1, which sends GOrigin[1] a detach and waits for its reply, and
 * then destroys A's branch there directly, which ends that wait
 * (CkPersistentArrayGone) and lets R1's destroy complete; its callback
 * migrates GOwner[0] on to the last PE. The messages are dropped there by the
 * note made where CkPersistentArrayGone ended the teardown's wait. Checked as
 * array_gone_migrated.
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
/*readonly*/ int device;  // -device (origin_deleted_applied)

enum {
  CounterFirst,
  RegionFirst,
  LostCount,
  OriginDeleted,
  OriginDeletedMigrated,
  CounterFirstMigrated,
  OriginsGoneMigrated,
  ArrayGoneMigrated,
  DetachGoneMigrated,
  TeardownGoneMigrated,
  OriginDeletedApplied,
  NModes
};
static const char* const modeNames[NModes] = {
    "counter_first",          "region_first",          "lost_count",          "origin_deleted",
    "origin_deleted_migrated", "counter_first_migrated", "origins_gone_migrated", "array_gone_migrated",
    "detach_gone_migrated",   "teardown_gone_migrated", "origin_deleted_applied"};
static bool goneModes() {
  return mode == ArrayGoneMigrated || mode == DetachGoneMigrated || mode == TeardownGoneMigrated;
}
static bool fifo = false;  // -fifo: the scheduler's queue is FIFO (no +randomized_msgq)
static const int W_INTS = 16;
static bool originDeletedModes() { return mode == OriginDeleted || mode == OriginDeletedMigrated; }
static bool dOwnerModes() { return originDeletedModes() || mode == OriginDeletedApplied; }
static std::atomic<int> putsIssued{0}, yReplied{0};
// counter_first, region_first, goneModes, originDeletedModes: the handshake
static std::atomic<int> taken{0}, tearSpins{0};
// goneModes, originDeletedModes; goneEarly counts Tally's killArray calls
static std::atomic<int> doneFired{0}, goneEarly{0}, leftMid{0};
static const int G_PUTS = 4;  // goneModes, originDeletedModes: GOrigin[1]'s puts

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

// -device: the mock device operations on every process
void useMockDevice() {
#if !CMK_GPU
  char** argv = CkGetArgv();
  for (int i = 1; argv[i] != nullptr; i++)
    if (!strcmp(argv[i], "-device")) CkPersistentUseMockDeviceForTest();
#endif
}

enum { kApplied, kDropped, kToDestroying, kN };

class Main : public CBase_Main {
  int pes = 2;

 public:
  Main(CkArgMsg* m) {
    mode = -1;
    device = 0;
    for (int a = 1; a < m->argc; a++) {
      int k = 0;
      while (k < NModes && strcmp(m->argv[a], modeNames[k])) k++;
      if (k < NModes) mode = k;
      else if (!strcmp(m->argv[a], "-fifo")) fifo = true;
      else if (!strcmp(m->argv[a], "-device")) device = 1;
      else if (m->argv[a][0] != '+') CkAbort("region_msgdestroy: unknown argument %s\n", m->argv[a]);
    }
    delete m;
    if (mode < 0)
      CkAbort("region_msgdestroy: give counter_first, region_first, counter_first_migrated, "
              "origins_gone_migrated, lost_count, origin_deleted, origin_deleted_migrated, origin_deleted_applied, "
              "array_gone_migrated, detach_gone_migrated or teardown_gone_migrated\n");
    if (!CkPersistentMessageMode()) CkAbort("region_msgdestroy: run it with +region_messages\n");
    if (device && mode != OriginDeletedApplied) CkAbort("region_msgdestroy: -device goes with origin_deleted_applied\n");
#if CMK_GPU
    if (device) {
      CkPrintf("region_msgdestroy: skipped: -device runs under the mock device operations\nregion_msgdestroy: PASS\n");
      CkExit();
      return;
    }
#endif
    mainProxy = thisProxy;
    if (goneModes()) {
      pes = mode == ArrayGoneMigrated ? 2 : 3;  // PEs 0 to pes-1 in PE 0's process
      if (CkNumPes() <= pes || CkNodeOf(pes - 1) != CkNodeOf(0) || CkNodeOf(CkNumPes() - 1) == CkNodeOf(0)) {
        CkPrintf("region_msgdestroy: skipped: needs PEs 0 to %d in one process and PE %d in another\n"
                 "region_msgdestroy: PASS\n", pes - 1, CkNumPes() - 1);
        CkExit();
        return;
      }
    } else {
      const bool three = mode == CounterFirstMigrated || mode == OriginsGoneMigrated ||
                         mode == OriginDeletedMigrated || mode == OriginDeletedApplied;
      pes = mode == LostCount ? 4 : three ? 3 : 2;
      if (CkNumPes() < pes || CkNodeOf(pes - 1) != CkNodeOf(0)) {
        CkPrintf("region_msgdestroy: skipped: needs PEs 0 to %d in one process\nregion_msgdestroy: PASS\n", pes - 1);
        CkExit();
        return;
      }
    }
    tally = CProxy_Tally::ckNew();
    CkPersistentDetachReplyHookForTest = detachReplied;  // one process
    CcdCallFnAfter(watchdog, nullptr, 60000.0);
    if (goneModes()) {
      CProxy_GOrigin a = CProxy_GOrigin::ckNew();
      a[1].insert(1);
      a.doneInserting();
      CProxy_GOwner o = CProxy_GOwner::ckNew();
      o[0].insert(a.ckGetArrayID(), 0);
      o.doneInserting();
    } else if (dOwnerModes()) {
      CProxy_GOrigin a = CProxy_GOrigin::ckNew();
      a[1].insert(1);
      a.doneInserting();
      CProxy_DOwner o = CProxy_DOwner::ckNew();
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
    CkPrintf("region_msgdestroy: applied %llu (to a destroying counter %llu) dropped %llu\n",
             (unsigned long long)v[kApplied], (unsigned long long)v[kToDestroying], (unsigned long long)v[kDropped]);
    const bool allDropped = goneModes() || originDeletedModes();
    const uint64_t applied = mode == LostCount ? 6 : mode == OriginDeletedApplied ? G_PUTS : allDropped ? 0 : 2;
    const uint64_t dropped = allDropped ? G_PUTS : 0;
    if (v[kApplied] != applied || v[kDropped] != dropped) CkAbort("region_msgdestroy: FAIL: message counts\n");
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
    uint64_t v[kN] = {c.msgApplied, c.msgDropped, c.msgToDestroying};
    contribute(sizeof(v), v, CkReduction::sum_ulong_long, CkCallback(CkIndex_Main::counted(NULL), mainProxy));
  }
  // detach_gone_migrated, teardown_gone_migrated, dOwnerModes: the array's
  // destruction reaches this PE (2, or 1) first. On PE 1 it deletes
  // GOrigin[1]; in dOwnerModes all its puts were sent before.
  void killArray(CkArrayID a) {
    if (dOwnerModes() && CkMyPe() == 1 && CkPersistentMigrationCountsHere().msgSent != (uint64_t)G_PUTS)
      CkAbort("region_msgdestroy %s: FAIL: GOrigin[1] is deleted before its %d puts were sent\n", modeNames[mode],
              G_PUTS);
    CProxy_CkArray(a).ckLocalBranch()->ckDestroy();
    if (!CkArrayGoneHere(a)) CkAbort("region_msgdestroy %s: FAIL: the array is not gone here\n", modeNames[mode]);
    goneEarly.fetch_add(1, std::memory_order_acq_rel);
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

/* origin_deleted, origin_deleted_migrated, origin_deleted_applied */

static std::atomic<int> destroysCalled{0};  // origin_deleted_migrated: on PE 2

class DOwner : public CBase_DOwner {
  CkArrayID aid;
  CkRegion reg;
  CkCounter C;
  int destroys = 0;

 public:
  DOwner(CkArrayID a) : aid(a) {
    CProxy_GOrigin origins(aid);
    reg = device ? CkRegion::alloc(W_INTS * sizeof(int), CkMem::Device, 0) : CkRegion::alloc(W_INTS * sizeof(int));
    reg.addPiece(0, W_INTS * sizeof(int));
    C = CkCounter(G_PUTS, CkCallback(CkIndex_DOwner::fired(NULL), thisProxy[thisIndex]));
    if (device) CkPersistentGateCopiesForTest(1u << CkCopyOwnerPut);  // this PE's copies into R
    origins[1].take(reg.target(0, C, CkOrigin(origins[1])));
    if (device) thisProxy[thisIndex].waitParked();
    else if (mode != OriginDeletedApplied) thisProxy[thisIndex].tear();  // there: after the round (fired)
  }
  DOwner(CkMigrateMessage*) {}
  void pup(PUP::er& p) override {
    p | aid;
    p | reg;
    p | C;
    p | destroys;
  }
  // Spins until GOrigin[1]'s puts have completed (.done), their messages then
  // queued on this PE behind this entry, and until GOrigin[1] is deleted.
  void tear() {
    if (taken.load(std::memory_order_acquire) == 0) {
      thisProxy[thisIndex].tear();
      return;
    }
    tearSpins.store(1, std::memory_order_release);
    spinUntil(doneFired, 1, "the .done of GOrigin[1]'s puts");
    tally[1].killArray(aid);  // deletes GOrigin[1]
    if (mode == OriginDeletedMigrated) tally[2].killArray(aid);
    spinUntil(goneEarly, mode == OriginDeletedMigrated ? 2 : 1, "A's destruction on PE 1 (and 2)");
    const CkPersistentMigrationCounts& c = CkPersistentMigrationCountsHere();
    if (c.msgApplied != 0 || c.msgDropped != 0)
      CkAbort("region_msgdestroy %s: FAIL: a put was handled on PE 0 before GOrigin[1]'s deletion\n",
              modeNames[mode]);
    if (mode == OriginDeleted) {
      destroyBoth();  // R's destroy waits for GOrigin[1]'s reply
      const int before = CkPersistentLiveCount();  // R, C and R's destroy in progress
      CProxy_CkArray(aid).ckLocalBranch()->ckDestroy();  // which ends that wait
      if (before != 3 || CkPersistentLiveCount() > 2)
        CkAbort("region_msgdestroy %s: FAIL: R's destroy did not wait for GOrigin[1], or A's destruction on PE 0 "
                "did not end the wait (%d, then %d)\n",
                modeNames[mode], before, CkPersistentLiveCount());
      return;
    }
    ckMigrate(2);  // the element has left
    spinUntil(destroysCalled, 1, "DOwner[0]'s destroys on PE 2");
  }
  // origin_deleted_applied -device, on PE 0: once the copies of the 4 puts
  // are held, A's destruction reaches PEs 1, 2 and 0; then the gate opens
  void waitParked() {
    if (CkPersistentMigrationCountsHere().msgCopiesParked < (uint64_t)G_PUTS) {
      thisProxy[thisIndex].waitParked();
      return;
    }
    tally[1].killArray(aid);  // deletes GOrigin[1]
    tally[2].killArray(aid);
    spinUntil(goneEarly, 2, "A's destruction on PEs 1 and 2");
    CProxy_CkArray(aid).ckLocalBranch()->ckDestroy();
    if (CkPersistentMigrationCountsHere().msgApplied != 0 || CkPersistentMsgBalancesHere() != 0)
      CkAbort("region_msgdestroy %s -device: FAIL: %llu puts applied, %zu message balances on PE 0 before the "
              "gate opens (want 0, 0)\n", modeNames[mode],
              (unsigned long long)CkPersistentMigrationCountsHere().msgApplied, CkPersistentMsgBalancesHere());
    CkPersistentGateCopiesForTest(0);  // the copies complete from the scheduler, and C fires
  }
  // origin_deleted_applied, on PE 0 once C's round has fired (the 4 puts
  // applied): A's destruction reaches PEs 1 and 2 first (GOrigin[1] is
  // deleted), then this PE, which erases GOrigin[1]'s balance of +4
  // (-device: A is gone everywhere, and the 4 left no balance)
  void dropOrigins() {
    if (CkPersistentMigrationCountsHere().msgApplied != (uint64_t)G_PUTS)
      CkAbort("region_msgdestroy %s: FAIL: C fired with %llu puts applied\n", modeNames[mode],
              (unsigned long long)CkPersistentMigrationCountsHere().msgApplied);
    if (device) {
      if (CkPersistentMsgBalancesHere() != 0)
        CkAbort("region_msgdestroy %s -device: FAIL: %zu message balances on PE 0 after the puts of A, gone here, "
                "were applied (want 0)\n", modeNames[mode], CkPersistentMsgBalancesHere());
      ckMigrate(2);  // the element has left
      return;
    }
    tally[1].killArray(aid);  // deletes GOrigin[1]
    tally[2].killArray(aid);
    spinUntil(goneEarly, 2, "A's destruction on PEs 1 and 2");
    const size_t before = CkPersistentMsgBalancesHere();
    CProxy_CkArray(aid).ckLocalBranch()->ckDestroy();
    const size_t after = CkPersistentMsgBalancesHere();
    if (before != 1 || after != 0)
      CkAbort("region_msgdestroy %s: FAIL: message balances on PE 0: %zu before A's destruction there, %zu after "
              "(want 1, 0)\n", modeNames[mode], before, after);
    ckMigrate(2);  // the element has left
  }
  // origin_deleted_applied, on PE 2: on to PE 1
  void hop() { ckMigrate(1); }
  void ckJustMigrated() override {
    ArrayElement::ckJustMigrated();
    if (mode == OriginDeletedApplied) {
      if (CkMyPe() == 2) {
        thisProxy[thisIndex].hop();
        return;
      }
      if (CkMyPe() != 1 || CkPersistentMsgBalancesHere() != 0)
        CkAbort("region_msgdestroy %s: FAIL: DOwner[0] on PE %d with %zu message balances\n", modeNames[mode],
                CkMyPe(), CkPersistentMsgBalancesHere());
      destroyBoth();  // no origin record: R's destroy waits for no reply
      return;
    }
    if (mode != OriginDeletedMigrated || CkMyPe() != 2)
      CkAbort("region_msgdestroy %s: FAIL: DOwner[0] migrated to PE %d\n", modeNames[mode], CkMyPe());
    destroyBoth();  // A is gone here: R's destroy sends GOrigin[1] no detach
    if (CkPersistentLiveCount() > 2)  // R and C, no destroy in progress
      CkAbort("region_msgdestroy %s: FAIL: R's destroy waits on PE 2 (%d)\n", modeNames[mode],
              CkPersistentLiveCount());
    destroysCalled.store(1, std::memory_order_release);
  }
  void destroyBoth() {
    const CkCallback cb(CkIndex_DOwner::destroyed(), thisProxy[thisIndex]);
    reg.destroy(cb);
    C.destroy(cb);
  }
  void fired(CkDataMsg* m) {
    delete m;
    if (mode == OriginDeletedApplied) {
      thisProxy[thisIndex].dropOrigins();
      return;
    }
    CkAbort("region_msgdestroy %s: FAIL: C's round fired: a put of the deleted origin was applied\n",
            modeNames[mode]);
  }
  void destroyed() {
    if (++destroys < 2) return;
    if (mode == OriginDeletedMigrated) CProxy_CkArray(aid)[0].ckDestroy();  // A's last branch
    if (mode == OriginDeletedApplied && CkPersistentLiveCount() != 0)
      CkAbort("region_msgdestroy %s: FAIL: %d regions, counters or destroys left on PE %d\n", modeNames[mode],
              CkPersistentLiveCount(), CkMyPe());
    mainProxy.done();
  }
};

/* array_gone_migrated, detach_gone_migrated, teardown_gone_migrated */

static int farPe() { return CkNumPes() - 1; }  // in another process than PE 0

class GOwner : public CBase_GOwner {
  CkArrayID aid;
  CkRegion r1, r2;
  int destroys = 0;

 public:
  GOwner(CkArrayID a) : aid(a) {
    CProxy_GOrigin origins(aid);
    r1 = CkRegion::alloc(W_INTS * sizeof(int));
    r1.addPiece(0, W_INTS * sizeof(int));
    r2 = CkRegion::alloc(W_INTS * sizeof(int));  // live until the end
    origins[1].take(r1.target(0, CkOrigin(origins[1])));
    thisProxy[thisIndex].tear();
  }
  GOwner(CkMigrateMessage*) {}
  void pup(PUP::er& p) override {
    p | aid;
    p | r1;
    p | r2;
    p | destroys;
  }
  // Spins until GOrigin[1]'s puts have completed (.done); their messages are
  // then queued on this PE behind this entry.
  void tear() {
    if (taken.load(std::memory_order_acquire) == 0) {
      thisProxy[thisIndex].tear();
      return;
    }
    tearSpins.store(1, std::memory_order_release);
    spinUntil(doneFired, 1, "the .done of GOrigin[1]'s puts");
    if (CkPersistentMigrationCountsHere().msgApplied != 0 || CkPersistentMigrationCountsHere().msgDropped != 0)
      CkAbort("region_msgdestroy %s: FAIL: a put reached PE 0 before tear()\n", modeNames[mode]);
    if (mode == ArrayGoneMigrated) {
      CProxy_CkArray(aid).ckLocalBranch()->ckDestroy();  // A's destruction reaches PE 0 first
      ckMigrate(farPe());  // last: the element leaves here
      return;
    }
    // A's destruction reaches PE 2 (detach_gone_migrated) or PE 1 first
    tally[mode == DetachGoneMigrated ? 2 : 1].killArray(aid);
    spinUntil(goneEarly, 1, "A's destruction on its first PE");
    ckMigrate(2);
    // the element has left; the messages stay queued here until it has left PE 2
    spinUntil(leftMid, 1, "GOwner[0]'s migration from PE 2");
  }
  void ckJustMigrated() override {
    ArrayElement::ckJustMigrated();
    // before any of the messages reach it here
    if (CkMyPe() == (mode == ArrayGoneMigrated ? farPe() : 2))
      r1.destroy(CkCallback(CkIndex_GOwner::r1Destroyed(), thisProxy[thisIndex]));
    // teardown_gone_migrated: R1's destroy waits for GOrigin[1], deleted;
    // A's destruction reaching this PE ends the wait
    if (mode == TeardownGoneMigrated && CkMyPe() == 2) CProxy_CkArray(aid).ckLocalBranch()->ckDestroy();
    if (CkMyPe() == farPe()) thisProxy[thisIndex].waitDrops();
  }
  void r1Destroyed() {
    ++destroys;
    if (mode != ArrayGoneMigrated && CkMyPe() == 2) {
      ckMigrate(farPe());
      leftMid.store(1, std::memory_order_release);  // the element has left
      return;
    }
    if (destroys == 2) mainProxy.done();
  }
  // Once the messages were dropped here, A's destruction reaches its other PEs.
  void waitDrops() {
    if (CkPersistentMigrationCountsHere().msgDropped < (uint64_t)G_PUTS) {
      thisProxy[thisIndex].waitDrops();
      return;
    }
    for (int pe = 0; pe < CkNumPes(); pe++) {
      const bool gone = mode == ArrayGoneMigrated ? pe == 0 : pe == 2 || (mode == TeardownGoneMigrated && pe == 1);
      if (!gone) CProxy_CkArray(aid)[pe].ckDestroy();
    }
    r2.destroy(CkCallback(CkIndex_GOwner::r2Destroyed(), thisProxy[thisIndex]));
  }
  void r2Destroyed() {
    if (++destroys == 2) mainProxy.done();
  }
};

class GOrigin : public CBase_GOrigin {
  int done = 0;

 public:
  GOrigin() {}
  GOrigin(CkMigrateMessage*) {}
  void pup(PUP::er& p) override { p | done; }
  // puts while its owner's tear() spins, so their messages queue behind it
  // (origin_deleted_applied: at once)
  void take(CkTarget t) {
    taken.store(1, std::memory_order_release);
    if (mode != OriginDeletedApplied) spinUntil(tearSpins, 1, "GOwner[0]'s tear");
    int buf[W_INTS];
    for (int k = 0; k < W_INTS; k++) buf[k] = k;
    for (int i = 0; i < G_PUTS; i++)
      CkPut(t, buf, sizeof(buf), CkPutOpts().done(CkCallback(CkIndex_GOrigin::putDone(), thisProxy[thisIndex])));
  }
  void putDone() {
    if (++done == G_PUTS) doneFired.store(1, std::memory_order_release);
  }
};

#include "region_msgdestroy.def.h"
