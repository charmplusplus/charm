/* region_async: owners and origins that migrate at any time, under
 * +region_messages (doc/internals/persistent-family.md, Message mode; matrix
 * cells P3, M24, M40, M42). Needs +region_messages and 2 PEs or more; arguments
 * that start with + are ignored (a repeated +region_messages).
 *
 * A ring of n elements of E (-n, at least 3; default 6). Element i owns a
 * region from CkRegion::alloc of three pieces of W ints: piece 0 written by
 * its left neighbor i-1, piece 1 by its right neighbor i+1, both counted by a
 * counter C of 2, and piece 2, the owner's published value, which the right
 * neighbor reads with CkGet through an uncounted target; and a counter S of 2
 * with counter-only targets, through which both neighbors signal. Round r =
 * 1..R (-r, default 12):
 *   - the owner writes g(i, r) into piece 2 and sends go(r) to both neighbors;
 *   - each neighbor j puts f(j, i, r) into its piece with .local of its own
 *     counter `sent` (of 1, AutoRearm: the source completion fires a round of
 *     it at once, whose action has not run when go returns), signals, and the
 *     right neighbor gets piece 2 with .done; once the get's bytes check, it
 *     sends getDone(r);
 *   - the owner checks both pieces' bytes in C's action, counts S's action,
 *     and waits for getDone(r): then round r+1.
 * Migrations, each to the next PE (without -lbasync; every = -every, default 3):
 *   - an owner calls migrateMe right after sending go(r) when (r + i) % every
 *     is 0: the round's puts, signals and get reach it forwarded, and C and S
 *     travel partly filled;
 *   - a neighbor migrates at once (ckMigrate) right after its put to its
 *     right owner when (r + j) % every is 2 and it has no get waiting: the
 *     round of `sent` has fired with its action not run (the hold for an
 *     action pending, alone; with -prio, then queued);
 *   - a neighbor migrates at once (ckMigrate) right after its get when
 *     (r + j) % every is 1:
 *     the get waits for its reply (the hold for gets: its reply writes into
 *     the element's memory) and the round of `sent` has fired with its action
 *     not run (the hold for an action pending: CmiCounterMove aborts on one);
 *     with -prio `sent` has a priority, and the action is then queued (the
 *     hold for a queued action);
 *   - at the end each element destroys its region and counters and migrates
 *     at once (ckMigrate), with the destroys in progress (the hold for a
 *     destroy).
 * With -lbasync (run with +LBAsync +balancer RotateLB) no element calls
 * migrateMe: each calls AtSyncStart() as its round 2 starts, keeps going, and
 * AtSyncWait() after its last round; the balancer moves every element while
 * rounds are in flight. A handshake keeps each element's round 2 open until
 * the balancer has moved it: its neighbors hold their round-2 puts, signals
 * and get into it until it sends them landed() from ckJustMigrated. The step
 * needs only that every element has called AtSyncStart, which each does as
 * its round 2 starts, so the holds cannot stop it. The run checks that the
 * balancer moved every element (ckJustMigrated) and that each was moved with
 * its own round in flight (started, not all of its puts, signals and get in;
 * counted in ckAboutToMigrate).
 * With -nostop (run with +balancer RotateLB, without +LBAsync; cell M42
 * noStopRegionsPost, elements that call AtSync and keep computing, as
 * quinoa's -n option does): as -lbasync, but each element calls the blocking
 * AtSync() as its round 2 starts and goes on with its rounds without waiting
 * for ResumeFromSync, so the balancer's step, a blocking one, migrates
 * elements that are not stopped. The same handshake and checks as -lbasync
 * (every element migrated by the balancer with its own round in flight), and
 * each element's ResumeFromSync runs exactly once; an element
 * that finishes its rounds before its ResumeFromSync contributes to the end
 * of the rounds from ResumeFromSync. Every migration of an owner with live
 * regions is at the step (the teardown's comes after the destroys), so the
 * run checks that no owner was packed outside a step, where the other modes
 * check that one was.
 * The teardown's migration stays.
 * A 120 s watchdog aborts a run that hangs (an action lost by a migration).
 * The counts of the run (summed over PEs: messages sent, applied and answered,
 * nothing dropped, the holds and the packs outside a step) are checked.
 *
 * With -delete (PEs 0 and 1 in one process; skipped otherwise): after the
 * ring, D[0] on PE 0 owns a region with a counter, whose target O[0] on PE 1
 * holds. Tally's branch keeps PE 0 busy until O[0] has issued K puts through
 * it (a flag in the process), then deletes D[0]: the puts reach a deleted
 * owner and are dropped at its home and counted (K, checked), its region's
 * destroy completes, and the run reaches quiescence.
 * -delete-get: as -delete, with one CkGet instead of the puts: it reaches
 * the deleted owner and aborts ("deleted before the get reached it").
 * -delete-origin-get (PEs 0 to 2 in one process; skipped otherwise): D[0]
 * on PE 2, O[0] on PE 1. Tally's branch on PE 2 spins from before O[0]'s
 * CkGet until O's array is gone on PE 1 (a flag Tally's branch there sets
 * once CkArrayGoneHere); Main destroys O's array right after the get. The
 * reply reaches PE 1 after its origin was deleted and is dropped (msgDropped
 * 1, no reply received, the get's .done never runs).
 * -delete-origin-get-local: as -delete-origin-get, but the get names in
 * .local a counter of O[0] (`mine`, of 1), which O[0]'s destructor destroys
 * as its array is destroyed: the deletion stops that destroy waiting for the
 * reply it drops, so the destroy completes (its callback, checked) and the run
 * reaches quiescence; the counter never fires. The destructor also checks
 * that destroy() did not start a wait for .local (localHeld unchanged).
 * -local-get-msgs (layout of -delete-origin-get, nothing deleted): O[0]
 * makes a counter `mine` (of kSig + 2, so it never fires) and a counter-only
 * target of it for itself, signals itself kSig times through it, and once
 * those are applied (kSig contributions, each counted in mine's expected)
 * gets from D[0] with .local(&mine) while Tally's branch keeps PE 2 busy,
 * then destroys mine. The destroy's detach to O[0] itself is handled at once;
 * once its reply, a Converse message to PE 1, is handled, mine's destroy
 * compares its landed count (kSig) with expected kSig + 1 .local issued and
 * waits (localHeld rises by 1). O[0]'s checkHeld waits for that (sending
 * itself again), then releases PE 2, and the get's reply lands; mine's
 * destroy callback checks that the reply came first. Checked after
 * quiescence: nothing dropped, one reply received. Without the expected
 * count of applied messages the destroy completes before the get's reply
 * and its callback aborts.
 * -destroy-get (PEs 0 and 1 in one process): Tally's branch keeps PE 0 busy
 * (D[0] is neither deleted nor answering, so O[0] hears nothing of its
 * region's destroy) while O[0] on PE 1 gets through the target and destroys
 * D's whole array: the destruction on PE 1 finds the get not completed, its
 * region not destroyed, and aborts there ("whose array was destroyed before
 * the get completed").
 * -gone-get: as -destroy-get, but O[0] destroys D's array first and gets once
 * the destruction has run on PE 1: the get aborts there ("whose array is
 * destroyed where the get is issued").
 * -reinsert: as -delete, but Tally's branch deletes D[0] and inserts a new
 * D[0] on PE 0 (a region and a counter of its own, no target) before O[0]
 * puts, then O[0] puts K times through the old target: each put reaches the
 * new element, whose record is not the one the target names (incarnation),
 * and is dropped (K, checked); the new D[0]'s counter never fires (its
 * action aborts) and its region's bytes stay 0 (checked after quiescence).
 * -reinsert-get: as -reinsert, with one CkGet instead of the puts: it reaches
 * the new element, whose record is not the one the target names, and aborts
 * ("deleted, and a new element made at its index, before the get reached
 * it").
 */
#include "region_async.decl.h"
#include "ckpersistent-impl.h"  // CkPersistentMigrationCountsHere
#include <atomic>
#include <cstring>
#include <vector>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_E ring;
/*readonly*/ CProxy_Tally tally;
/*readonly*/ int nElems;
/*readonly*/ int nRounds;
/*readonly*/ int every;
/*readonly*/ int lbAsync;
/*readonly*/ int noStop;
/*readonly*/ int prio;
/*readonly*/ int delKind;  // -delete 0, -delete-get 1, -reinsert 2, -delete-origin-get 3, -destroy-get 4,
                          // -gone-get 5, -reinsert-get 6, -delete-origin-get-local 7, -local-get-msgs 8

static const int W = 64;  // ints per piece
static const int K = 8;   // -delete: puts into the deleted owner
static const int kSig = 3;  // -local-get-msgs: signals O[0] sends itself through mine's target
static std::atomic<int> putsIssued{0}, ownerHeld{0}, newOwner{0}, originGone{0};

static int f(int j, int i, int r, int k) { return j * 1000003 + i * 1009 + r * 31 + k; }
static int g(int i, int r, int k) { return i * 7919 + r * 104729 + k; }
static int nextPe() { return (CkMyPe() + 1) % CkNumPes(); }
static bool byBalancer() { return lbAsync || noStop; }  // -lbasync, -nostop: the balancer migrates
// -delete-origin-get, -delete-origin-get-local, -local-get-msgs: O[0] on PE 1 gets from D[0] on PE 2
static bool originGet() { return delKind == 3 || delKind == 7 || delKind == 8; }

// The counts Main checks, in this order.
enum {
  kSent, kApplied, kReplies, kDropped, kGets, kPending, kQueued, kDestroys, kPacks, kLbMoves, kLbInFlight, kResumes, kN
};
static thread_local uint64_t lbMovesHere = 0;  // -lbasync, -nostop: elements the balancer moved
static thread_local uint64_t lbInFlightHere = 0;  // of those, moved with their own round in flight
static thread_local uint64_t resumesHere = 0;     // ResumeFromSync calls
static void countsHere(uint64_t* v) {
  const CkPersistentMigrationCounts& c = CkPersistentMigrationCountsHere();
  v[kSent] = c.msgSent;
  v[kApplied] = c.msgApplied;
  v[kReplies] = c.msgReplies;
  v[kDropped] = c.msgDropped;
  v[kGets] = c.holdGets;
  v[kPending] = c.holdPending;
  v[kQueued] = c.holdQueued;
  v[kDestroys] = c.holdDestroys;
  v[kPacks] = c.packsAsync;
  v[kLbMoves] = lbMovesHere;
  v[kLbInFlight] = lbInFlightHere;
  v[kResumes] = resumesHere;
}

static void watchdog(void*, double) {
  fflush(stdout);
  CkAbort("region_async: FAIL: not finished after 120 s\n");
}

class Main : public CBase_Main {
  bool deleteMode = false, deletePhase = false, checked = false;
  bool mineGone = false;     // -delete-origin-get-local: the destroy of O[0]'s counter completed
  uint64_t ringReplies = 0;  // get replies of the ring phase
  CProxy_D dProxy;
  CProxy_O oProxy;

 public:
  Main(CkArgMsg* m) {
    nElems = 6;
    nRounds = 12;
    every = 3;
    lbAsync = 0;
    noStop = 0;
    prio = 0;
    delKind = 0;
    for (int a = 1; a < m->argc; a++) {
      if (!strcmp(m->argv[a], "-n") && a + 1 < m->argc) nElems = atoi(m->argv[++a]);
      else if (!strcmp(m->argv[a], "-r") && a + 1 < m->argc) nRounds = atoi(m->argv[++a]);
      else if (!strcmp(m->argv[a], "-every") && a + 1 < m->argc) every = atoi(m->argv[++a]);
      else if (!strcmp(m->argv[a], "-lbasync")) lbAsync = 1;
      else if (!strcmp(m->argv[a], "-nostop")) noStop = 1;
      else if (!strcmp(m->argv[a], "-prio")) prio = 1;
      else if (!strcmp(m->argv[a], "-delete")) deleteMode = true;
      else if (!strcmp(m->argv[a], "-delete-get")) deleteMode = true, delKind = 1;
      else if (!strcmp(m->argv[a], "-delete-origin-get")) deleteMode = true, delKind = 3;
      else if (!strcmp(m->argv[a], "-delete-origin-get-local")) deleteMode = true, delKind = 7;
      else if (!strcmp(m->argv[a], "-local-get-msgs")) deleteMode = true, delKind = 8;
      else if (!strcmp(m->argv[a], "-reinsert")) deleteMode = true, delKind = 2;
      else if (!strcmp(m->argv[a], "-reinsert-get")) deleteMode = true, delKind = 6;
      else if (!strcmp(m->argv[a], "-destroy-get")) deleteMode = true, delKind = 4;
      else if (!strcmp(m->argv[a], "-gone-get")) deleteMode = true, delKind = 5;
      else if (m->argv[a][0] != '+') CkAbort("region_async: unknown argument %s\n", m->argv[a]);
    }
    delete m;
    if (nElems < 3 || nRounds < 3 || every < 3) CkAbort("region_async: -n, -r and -every are at least 3\n");
    if (lbAsync && noStop) CkAbort("region_async: -lbasync and -nostop exclude each other\n");
    if (CkNumPes() < 2) CkAbort("region_async: needs 2 PEs or more\n");
    if (!CkPersistentMessageMode()) CkAbort("region_async: run it with +region_messages\n");
    mainProxy = thisProxy;
    tally = CProxy_Tally::ckNew();
    ring = CProxy_E::ckNew(nElems);
    CkPrintf("region_async: %d elements, %d rounds, every %d%s%s%s\n", nElems, nRounds, every,
             lbAsync ? ", -lbasync" : "", noStop ? ", -nostop" : "", prio ? ", -prio" : "");
    ring.start();
    CcdCallFnAfter(watchdog, nullptr, 120000.0);
  }
  void roundsDone() { ring.teardown(); }
  void tornDown() { tally.report(); }
  void counted(CkReductionMsg* msg) {
    const uint64_t* v = (const uint64_t*)msg->getData();
    if (!deletePhase) {
      const uint64_t perRound = (uint64_t)nElems * nRounds;
      CkPrintf("region_async: sent %llu applied %llu replies %llu dropped %llu; holds: gets %llu pending %llu "
               "queued %llu destroys %llu; packs outside a step %llu; moved by the balancer %llu, with a round in "
               "flight %llu; ResumeFromSync %llu\n",
               (unsigned long long)v[kSent], (unsigned long long)v[kApplied], (unsigned long long)v[kReplies],
               (unsigned long long)v[kDropped], (unsigned long long)v[kGets], (unsigned long long)v[kPending],
               (unsigned long long)v[kQueued], (unsigned long long)v[kDestroys], (unsigned long long)v[kPacks],
               (unsigned long long)v[kLbMoves], (unsigned long long)v[kLbInFlight], (unsigned long long)v[kResumes]);
      // per owner and round: 2 puts, 2 signals, 1 get
      if (v[kSent] != 5 * perRound || v[kApplied] != 5 * perRound || v[kReplies] != perRound || v[kDropped] != 0)
        CkAbort("region_async: FAIL: message counts\n");
      if (!noStop && v[kPacks] == 0) CkAbort("region_async: FAIL: no owner migrated outside a step\n");
      if (noStop && v[kPacks] != 0)
        CkAbort("region_async: FAIL: -nostop: %llu owners were packed outside a step\n", (unsigned long long)v[kPacks]);
      if (!byBalancer() && (v[kGets] == 0 || v[kPending] == 0))
        CkAbort("region_async: FAIL: no migration held for a get or a pending action\n");
      if (!byBalancer() && prio && v[kQueued] == 0)
        CkAbort("region_async: FAIL: no migration held for a queued action\n");
      if (v[kDestroys] == 0) CkAbort("region_async: FAIL: no migration held for a destroy\n");
      const char* mode = lbAsync ? "-lbasync" : "-nostop";
      if (byBalancer() && v[kLbMoves] != (uint64_t)nElems)
        CkAbort("region_async: FAIL: %s: %llu of %d elements were moved by the balancer\n", mode,
                (unsigned long long)v[kLbMoves], nElems);
      if (byBalancer() && v[kLbInFlight] != (uint64_t)nElems)
        CkAbort("region_async: FAIL: %s: %llu of %d balancer migrations happened with the element's round in "
                "flight\n", mode, (unsigned long long)v[kLbInFlight], nElems);
      if (noStop && v[kResumes] != (uint64_t)nElems)
        CkAbort("region_async: FAIL: -nostop: %llu ResumeFromSync calls for %d elements\n",
                (unsigned long long)v[kResumes], nElems);
      ringReplies = v[kReplies];
      delete msg;
      if (deleteMode) {
        const int lastPe = originGet() ? 2 : 1;
        if (CkNumPes() <= lastPe || CkNodeOf(lastPe) != CkNodeOf(0)) {
          CkPrintf("region_async: -delete skipped: PEs 0 to %d are not in one process\n", lastPe);
        } else {
          deletePhase = true;
          oProxy = CProxy_O::ckNew();
          oProxy[0].insert(1);
          oProxy.doneInserting();
          dProxy = CProxy_D::ckNew();
          dProxy[0].insert(oProxy.ckGetArrayID(), 0, originGet() ? 2 : 0);
          dProxy.doneInserting();
          return;  // deletedDone, once D[0] (or O's array) is gone
        }
      }
      CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
      return;
    }
    if (delKind == 8) {
      const uint64_t replies = v[kReplies] - ringReplies;
      CkPrintf("region_async: -local-get-msgs: dropped %llu, replies received %llu\n",
               (unsigned long long)v[kDropped], (unsigned long long)replies);
      if (v[kDropped] != 0 || replies != 1)
        CkAbort("region_async: FAIL: -local-get-msgs: dropped %llu, replies %llu (want 0, 1)\n",
                (unsigned long long)v[kDropped], (unsigned long long)replies);
    } else if (originGet()) {
      const uint64_t replies = v[kReplies] - ringReplies;
      CkPrintf("region_async: %s: dropped %llu, replies received %llu%s\n",
               delKind == 7 ? "-delete-origin-get-local" : "-delete-origin-get", (unsigned long long)v[kDropped],
               (unsigned long long)replies, delKind == 7 && mineGone ? "; the origin's counter destroyed" : "");
      if (v[kDropped] != 1 || replies != 0)
        CkAbort("region_async: FAIL: the get's reply to the deleted origin was not dropped\n");
      if (delKind == 7 && !mineGone)
        CkAbort("region_async: FAIL: -delete-origin-get-local: the destroy of the origin's counter did not complete\n");
    } else {
      CkPrintf("region_async: %s: dropped %llu of %d puts into the deleted owner\n",
               delKind == 2 ? "-reinsert" : "-delete", (unsigned long long)v[kDropped], K);
      if (v[kDropped] != (uint64_t)K) CkAbort("region_async: FAIL: dropped messages\n");
    }
    delete msg;
    CkPrintf("region_async: PASS\n");
    CkExit();
  }
  void deletedDone() { CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy)); }
  // -delete-origin-get-local: the destroy O[0]'s destructor started
  void mineDestroyed() { mineGone = true; }
  // -delete-origin-get: O[0] has issued its get
  void destroyOrigins(CkArrayID oid) {
    CProxy_CkArray(oid).ckDestroy();
    tally[1].watchGone(oid);
  }
  void quiet() {
    if (deletePhase && delKind == 2 && !checked) {  // the new D[0]: nothing landed
      checked = true;
      dProxy[0].check();
      return;
    }
    if (deletePhase) {
      tally.report();
      return;
    }
    CkPrintf("region_async: PASS\n");
    CkExit();
  }
};

class D;
class Tally : public CBase_Tally {
 public:
  Tally() {}
  void report() {
    uint64_t v[kN];
    countsHere(v);
    contribute(sizeof(v), v, CkReduction::sum_ulong_long, CkCallback(CkIndex_Main::counted(NULL), mainProxy));
  }
  // -delete, on PE 0: keeps the PE busy from before O[0]'s first put until
  // D[0], here, is deleted, so that no put is delivered to it.
  void spin(CkArrayID d);
  // -reinsert, on PE 0: D[0] deleted and a new D[0] inserted here
  void reinsert(CkArrayID d, CkArrayID o);
  // -delete-origin-get, on D[0]'s PE: busy from before O[0]'s get until O's
  // array is gone on PE 1, so the get is answered after that (-destroy-get,
  // -gone-get: until D's array is gone on PE 1)
  void spinGet() {
    ownerHeld.store(1, std::memory_order_release);
    const double t0 = CkWallTimer();
    while (originGone.load(std::memory_order_acquire) == 0)
      if (CkWallTimer() - t0 > 30.0) CkAbort("region_async: FAIL: PE %d was not released in 30 s\n", CkMyPe());
  }
  // -delete-origin-get, on PE 1
  void watchGone(CkArrayID o) {
    if (!CkArrayGoneHere(o)) {
      thisProxy[CkMyPe()].watchGone(o);
      return;
    }
    originGone.store(1, std::memory_order_release);
    mainProxy.deletedDone();
  }
};

class E : public CBase_E {
  CkRegion reg;
  CkCounter C, S, sent;
  std::vector<CkTarget> putT, sigT, getT;  // [side]: 0 the left owner, 1 the right owner
  int pub[W];                              // the get's destination (the left owner's piece 2)
  int r = 0;                               // the round this element runs as an owner
  int pubRound = 0;                        // the round of the get in flight
  bool putsOk = false, sigsOk = false, gotOk = false, finished = false, tearing = false;
  bool getWaiting = false;  // a get issued, its .done not run yet
  bool lbMoved = false;                    // -lbasync, -nostop: moved by the balancer
  // -lbasync, -nostop, for the owner on [side]: its landed() came (it has
  // been moved by the balancer); its go(round 2) came first and waits for it
  bool landedIn[2] = {false, false}, goHeld[2] = {false, false};
  bool resumed = false;                    // ResumeFromSync has run
  int targetsIn = 0, started = 0, sentRounds = 0, destroys = 0;

  int left() const { return (thisIndex + nElems - 1) % nElems; }
  int right() const { return (thisIndex + 1) % nElems; }
  int* piece(int k) const { return (int*)reg.data() + k * W; }
  CkCallback cb(int ep) const { return CkCallback(ep, thisProxy[thisIndex]); }

 public:
  E() : putT(2), sigT(2), getT(2) {
    usesAtSync = byBalancer();
    reg = CkRegion::alloc(3 * W * sizeof(int));
    for (int k = 0; k < 3; k++) reg.addPiece(k * W * sizeof(int), W * sizeof(int));
    C = CkCounter(2, cb(CkIndex_E::putsDone(NULL)), CkCounter::AutoRearm);
    S = CkCounter(2, cb(CkIndex_E::sigsDone(NULL)), CkCounter::AutoRearm);
    CkEntryOptions o;
    o.setPriority(-1);
    sent = CkCounter(1, cb(CkIndex_E::sentDone(NULL)), CkCounter::AutoRearm, prio ? &o : nullptr);
    // the left neighbor writes piece 0 and is the owner's side 1; the right
    // one writes piece 1, reads piece 2, and is its side 0
    CkOrigin lo(thisProxy[left()]), ro(thisProxy[right()]);
    thisProxy[left()].takeTargets(1, reg.target(0, C, lo), S.target(lo), CkTarget());
    thisProxy[right()].takeTargets(0, reg.target(1, C, ro), S.target(ro), reg.target(2, ro));
  }
  E(CkMigrateMessage*) : putT(2), sigT(2), getT(2) {}

  void pup(PUP::er& p) {
    p | reg;
    p | C;
    p | S;
    p | sent;
    p | putT;
    p | sigT;
    p | getT;
    PUParray(p, pub, W);
    p | r;
    p | pubRound;
    p | putsOk;
    p | sigsOk;
    p | gotOk;
    p | getWaiting;
    p | finished;
    p | tearing;
    p | targetsIn;
    p | started;
    p | sentRounds;
    p | destroys;
    p | lbMoved;
    PUParray(p, landedIn, 2);
    PUParray(p, goHeld, 2);
    p | resumed;
  }
  void ckAboutToMigrate() override {
    ArrayElement::ckAboutToMigrate();
    // -lbasync, -nostop: the balancer's migration of an element whose own
    // round has started and not all of its puts, signals and get are in
    if (byBalancer() && !tearing && !lbMoved && r > 0 && !(putsOk && sigsOk && gotOk)) lbInFlightHere++;
  }
  void ckJustMigrated() override {
    ArrayElement::ckJustMigrated();
    if (!byBalancer() || tearing || lbMoved) return;
    lbMoved = true;
    lbMovesHere++;
    // its round 2 may now complete: it is the left neighbor's side 1 and the
    // right neighbor's side 0
    thisProxy[left()].landed(1);
    thisProxy[right()].landed(0);
  }
  // -lbasync, -nostop: the owner on `side` has been moved by the balancer
  void landed(int side) {
    landedIn[side] = true;
    if (!goHeld[side]) return;
    goHeld[side] = false;
    go(side, 2);
  }

  void takeTargets(int side, CkTarget put, CkTarget sig, CkTarget get) {
    putT[side] = put;
    sigT[side] = sig;
    getT[side] = get;
    targetsIn++;
    maybeStart();
  }
  void start() {
    started = 1;
    maybeStart();
  }
  void maybeStart() {
    if (started && targetsIn == 2 && r == 0) startRound(1);
  }

  void startRound(int round) {
    r = round;
    putsOk = sigsOk = gotOk = false;
    for (int k = 0; k < W; k++) piece(2)[k] = g(thisIndex, r, k);
    thisProxy[left()].go(1, r);
    thisProxy[right()].go(0, r);
    if (lbAsync && r == 2) AtSyncStart();
    if (noStop && r == 2) AtSync();  // and goes on without waiting for ResumeFromSync
    if (!byBalancer() && (r + thisIndex) % every == 0) migrateMe(nextPe());  // last: the element may leave here
  }

  // From the owner on `side` (0: the left neighbor, 1: the right one).
  void go(int side, int round) {
    if (!putT[side].valid()) {  // the owner's targets are still on their way (+randomized_msgq)
      thisProxy[thisIndex].go(side, round);
      return;
    }
    if (byBalancer() && round == 2 && !landedIn[side]) {  // until the owner's move (landed)
      goHeld[side] = true;
      return;
    }
    const int owner = side == 0 ? left() : right();
    int buf[W];
    for (int k = 0; k < W; k++) buf[k] = f(thisIndex, owner, round, k);
    CkPut(putT[side], buf, sizeof(buf), CkPutOpts().local(&sent));
    CkSignal(sigT[side]);
    if (side == 0) {
      pubRound = round;
      getWaiting = true;
      CkGet(pub, sizeof(pub), getT[0], CkPutOpts().done(cb(CkIndex_E::gotPub())));
      // at once (migrateMe would send itself a message, behind the action's)
      if (!byBalancer() && (round + thisIndex) % every == 1) ckMigrate(nextPe());  // last
    } else if (!byBalancer() && (round + thisIndex) % every == 2 && !getWaiting) {
      ckMigrate(nextPe());  // only the action of `sent` holds it; last
    }
  }
  void gotPub() {
    getWaiting = false;
    for (int k = 0; k < W; k++)
      if (pub[k] != g(left(), pubRound, k))
        CkAbort("region_async: FAIL: element %d's get of round %d from element %d: int %d is %d, not %d\n", thisIndex,
                pubRound, left(), k, pub[k], g(left(), pubRound, k));
    thisProxy[left()].getDone(pubRound);
  }

  void putsDone(CkDataMsg* m) {
    const uint32_t round = *(const uint32_t*)m->getData();
    delete m;
    if ((int)round != r) CkAbort("region_async: FAIL: element %d: C's round %u in round %d\n", thisIndex, round, r);
    for (int k = 0; k < W; k++) {
      if (piece(0)[k] != f(left(), thisIndex, r, k) || piece(1)[k] != f(right(), thisIndex, r, k))
        CkAbort("region_async: FAIL: element %d, round %d, int %d: %d %d\n", thisIndex, r, k, piece(0)[k],
                piece(1)[k]);
    }
    putsOk = true;
    next();
  }
  void sigsDone(CkDataMsg* m) {
    const uint32_t round = *(const uint32_t*)m->getData();
    delete m;
    if ((int)round != r) CkAbort("region_async: FAIL: element %d: S's round %u in round %d\n", thisIndex, round, r);
    sigsOk = true;
    next();
  }
  void getDone(int round) {
    if (round != r) CkAbort("region_async: FAIL: element %d: getDone(%d) in round %d\n", thisIndex, round, r);
    gotOk = true;
    next();
  }
  void next() {
    if (!putsOk || !sigsOk || !gotOk) return;
    if (r < nRounds) {
      startRound(r + 1);
      return;
    }
    finished = true;
    if (lbAsync) AtSyncWait();
    else if (!noStop || resumed) contribute(CkCallback(CkReductionTarget(Main, roundsDone), mainProxy));
  }
  void ResumeFromSync() {
    resumesHere++;
    if (noStop && resumed) CkAbort("region_async: FAIL: -nostop: element %d's ResumeFromSync ran twice\n", thisIndex);
    resumed = true;
    if (finished) contribute(CkCallback(CkReductionTarget(Main, roundsDone), mainProxy));
  }
  void sentDone(CkDataMsg* m) {
    delete m;
    sentRounds++;
    if (tearing && sentRounds == 2 * nRounds) doTeardown();
  }

  // Once every round of `sent` has run its action: destroys, and a migration
  // while they are in progress.
  void teardown() {
    tearing = true;
    if (sentRounds == 2 * nRounds) doTeardown();
  }
  void doTeardown() {
    if (sentRounds != 2 * nRounds) CkAbort("region_async: FAIL: element %d: %d rounds of sent\n", thisIndex, sentRounds);
    const CkCallback d = cb(CkIndex_E::destroyed());
    reg.destroy(d);
    C.destroy(d);
    S.destroy(d);
    sent.destroy(d);
    ckMigrate(nextPe());  // last: the element may leave here
  }
  void destroyed() {
    if (++destroys == 4) contribute(CkCallback(CkReductionTarget(Main, tornDown), mainProxy));
  }
};

// -delete
class O : public CBase_O {
  CkTarget t;
  int got[W];
  CkCounter mine;  // -delete-origin-get-local, -local-get-msgs: the get's .local
  CkTarget self;   // -local-get-msgs: mine's counter-only target, O[0] its own origin
  uint64_t appliedBase = 0, heldBase = 0, repliesBase = 0;  // -local-get-msgs: this PE's counts before

 public:
  O() {}
  O(CkMigrateMessage*) {}
  // -delete-origin-get-local: its array is destroyed with the get's reply
  // not yet come; the deletion has dropped the get, so the destroy completes.
  // mine has no target, so destroy() compares its landed count with what it
  // waits for before it returns (localHeld counts a wait for .local).
  ~O() {
    if (delKind != 7 || !mine.valid()) return;
    const uint64_t held = CkPersistentMigrationCountsHere().localHeld;
    mine.destroy(CkCallback(CkIndex_Main::mineDestroyed(), mainProxy));
    if (CkPersistentMigrationCountsHere().localHeld != held)
      CkAbort("region_async: FAIL: -delete-origin-get-local: the destroy of the deleted origin's counter waits for "
              "the .local completion of the get its deletion dropped\n");
  }
  // -local-get-msgs: once the kSig signals are applied here, the get, held on
  // D[0]'s PE until checkHeld, and mine's destroy
  void afterSignals() {
    if (CkPersistentMigrationCountsHere().msgApplied - appliedBase < (uint64_t)kSig) {
      thisProxy[thisIndex].afterSignals();
      return;
    }
    tally[2].spinGet();
    while (ownerHeld.load(std::memory_order_acquire) == 0) {
    }
    const CkPersistentMigrationCounts& k = CkPersistentMigrationCountsHere();
    heldBase = k.localHeld;
    repliesBase = k.msgReplies;
    CkGet(got, sizeof(got), t, CkPutOpts().local(&mine));
    mine.destroy(CkCallback(CkIndex_O::mineDone(), thisProxy[thisIndex]));
    thisProxy[thisIndex].checkHeld();
  }
  // once mine's destroy waits for the get (localHeld), releases D[0]'s PE
  void checkHeld() {
    const uint64_t held = CkPersistentMigrationCountsHere().localHeld - heldBase;
    if (held == 0) {  // the destroy's reply not yet handled
      thisProxy[thisIndex].checkHeld();
      return;
    }
    if (held != 1)
      CkAbort("region_async: FAIL: -local-get-msgs: %llu counter destroys waited for .local transfers (want 1)\n",
              (unsigned long long)held);
    originGone.store(1, std::memory_order_release);  // the get is answered
  }
  void mineDone() {
    if (CkPersistentMigrationCountsHere().msgReplies - repliesBase != 1)
      CkAbort("region_async: FAIL: -local-get-msgs: mine's destroy completed before the get's reply\n");
    mainProxy.deletedDone();
  }
  void gotLate() { CkAbort("region_async: FAIL: -delete-origin-get: the get completed at a deleted origin\n"); }
  void gotLateLocal(CkDataMsg* m) {
    delete m;
    CkAbort("region_async: FAIL: -delete-origin-get-local: the get's .local counter fired at a deleted origin\n");
  }
  void gotGone() { CkAbort("region_async: FAIL: the get through a target of a destroyed array completed\n"); }
  // -gone-get: once D's array is destroyed on this PE (-destroy-get: once it
  // is, PE 0 may go on: the run has not aborted)
  void getGone(CkArrayID d) {
    if (!CkArrayGoneHere(d)) {
      thisProxy[thisIndex].getGone(d);
      return;
    }
    if (delKind == 5)
      CkGet(got, sizeof(got), t, CkPutOpts().done(CkCallback(CkIndex_O::gotGone(), thisProxy[thisIndex])));
    originGone.store(1, std::memory_order_release);
  }
  // Waits until PE 0 spins (Tally::spin), or, for -reinsert, until the new
  // D[0] is made (Tally::reinsert), then puts (-delete-get: gets).
  void takeTarget(CkTarget target, CkArrayID d) {
    t = target;
    if (delKind == 8) {  // kSig messages applied to mine, then a .local get
      mine = CkCounter(kSig + 2);
      self = mine.target(CkOrigin(thisProxy[thisIndex]));
      appliedBase = CkPersistentMigrationCountsHere().msgApplied;
      for (int i = 0; i < kSig; i++) CkSignal(self);
      thisProxy[thisIndex].afterSignals();
      return;
    }
    if (originGet()) {  // a get in flight as O's array is destroyed
      if (delKind == 7) mine = CkCounter(1, CkCallback(CkIndex_O::gotLateLocal(NULL), thisProxy[thisIndex]));
      tally[2].spinGet();
      while (ownerHeld.load(std::memory_order_acquire) == 0) {
      }
      if (delKind == 7)
        CkGet(got, sizeof(got), t, CkPutOpts().local(&mine));
      else
        CkGet(got, sizeof(got), t, CkPutOpts().done(CkCallback(CkIndex_O::gotLate(), thisProxy[thisIndex])));
      mainProxy.destroyOrigins(thisProxy.ckGetArrayID());
      return;
    }
    if (delKind == 4 || delKind == 5) {  // D's array destroyed with a get not completed, or before a get
      tally[0].spinGet();
      while (ownerHeld.load(std::memory_order_acquire) == 0) {
      }
      if (delKind == 4)
        CkGet(got, sizeof(got), t, CkPutOpts().done(CkCallback(CkIndex_O::gotGone(), thisProxy[thisIndex])));
      CProxy_CkArray(d).ckDestroy();
      thisProxy[thisIndex].getGone(d);
      return;
    }
    const bool reinsert = delKind == 2 || delKind == 6;
    if (reinsert) tally[0].reinsert(d, thisProxy.ckGetArrayID());
    else tally[0].spin(d);
    std::atomic<int>& go = reinsert ? newOwner : ownerHeld;
    while (go.load(std::memory_order_acquire) == 0) {
    }
    int buf[W];
    if (delKind == 1 || delKind == 6) {
      CkGet(got, sizeof(got), t);  // aborts at the deleted owner's home, or at the new owner
    } else {
      for (int k = 0; k < K; k++) {
        for (int x = 0; x < W; x++) buf[x] = k * W + x;
        CkPut(t, buf, sizeof(buf));
      }
    }
    putsIssued.store(K, std::memory_order_release);
    if (delKind == 2) mainProxy.deletedDone();
  }
};

class D : public CBase_D {
  CkRegion reg;
  CkCounter c;

 public:
  // fresh (-reinsert): the new D[0], with no target
  D(CkArrayID id, int fresh) {
    CProxy_O o(id);
    reg = CkRegion::alloc(W * sizeof(int));
    reg.addPiece(0, W * sizeof(int));
    c = CkCounter(1, CkCallback(CkIndex_D::got(NULL), thisProxy[thisIndex]), CkCounter::AutoRearm);
    if (fresh) {
      memset(reg.data(), 0, W * sizeof(int));
      newOwner.store(1, std::memory_order_release);
      return;
    }
    o[0].takeTarget(reg.target(0, c, CkOrigin(o[0])), thisProxy.ckGetArrayID());
  }
  void check() {
    const int* v = (const int*)reg.data();
    for (int x = 0; x < W; x++)
      if (v[x] != 0) CkAbort("region_async: FAIL: -reinsert: int %d of the new D[0]'s region is %d\n", x, v[x]);
    CkPrintf("region_async: -reinsert: the new D[0]'s region is untouched\n");
    tally.report();
  }
  D(CkMigrateMessage*) {}
  void got(CkDataMsg* m) {
    delete m;
    CkAbort("region_async: FAIL: a put reached the owner -delete deletes, or the new one -reinsert makes\n");
  }
};

void Tally::spin(CkArrayID id) {
  CProxy_D d(id);
  ownerHeld.store(1, std::memory_order_release);
  while (putsIssued.load(std::memory_order_acquire) < K) {
  }
  D* owner = d[0].ckLocal();
  if (owner == nullptr) CkAbort("region_async: D[0] is not on PE %d\n", CkMyPe());
  owner->ckDestroy();
  mainProxy.deletedDone();
}

void Tally::reinsert(CkArrayID id, CkArrayID oid) {
  CProxy_D d(id);
  D* owner = d[0].ckLocal();
  if (owner == nullptr) CkAbort("region_async: D[0] is not on PE %d\n", CkMyPe());
  owner->ckDestroy();
  d[0].insert(oid, 1, CkMyPe());
}

#include "region_async.def.h"
