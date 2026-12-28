/* region_holds: an element that is not quiet for the persistent family at a
 * blocking AtSync step has its migration held until the cause clears
 * (doc/internals/persistent-family.md, Step holds; Kale's decision Q53).
 *
 * Usage: region_holds mode [-anylb] [-mayhold] [-exact] [-r R] [-n N] [-delay MS] [-bytes B]
 *                     [-watchdog S] [-nocounter] [-get] [-origins K] [-prior]
 *
 * N elements of array H (default 2 x PEs, at least 4), element i on PE i % P.
 * R rounds (default 4); in each round but the last every element creates the
 * mode's cause and calls AtSync with it present. Run with +balancer RotateLB,
 * which migrates every element at every step (checked), or with -anylb for
 * any other balancer or +MetaLB: the elements on PE 0 report 4 times the load
 * of the others (under +MetaLB, every 10th round's load is imbalanced), an
 * element need not migrate at every step, at least one must, and rounds start
 * after quiescence. A round ends for an element once its step has resumed
 * and its actions of the round have run.
 *
 *   queued   Each element owns a region of its own memory and a counter Q of
 *            1 whose action has priority 1000, after every message of the
 *            step. It puts into the region through a target of Q made for
 *            itself: the round fires at once and its action is queued
 *            (QueuedAction). The branch of Helper on its PE keeps the PE busy
 *            with messages at the default priority until the PE has raised a
 *            hold for each of its elements (or one, under -anylb, where a
 *            balancer may migrate only some of them and synchronized resume
 *            waits for their migration before resuming any element), or one
 *            of them has resumed, so the
 *            step's decision comes first: the migration is held until the
 *            queued action has run. -exact checks that every migration was
 *            held (RotateLB). -spinms MS spins for MS instead (DistributedLB,
 *            whose decision waits for quiescence).
 *   inflight The owner is the branch of group Own on the last PE (it never
 *            migrates), with a region of N pieces of -bytes B and a counter
 *            of N. Each element puts B bytes into its piece and calls AtSync
 *            without waiting for the put's completion. With two processes or
 *            more, each PE of the last process then spins for -delay MS (run
 *            it with 500) once its statistics have gone, so that the process
 *            makes no progress: the puts from the other processes are still
 *            in flight when the step's decision reaches their PEs, and their
 *            migration is held until they complete (heldBy). In one process
 *            a put completes in CkPut.
 *
 *   halo     Each element owns a region of its own memory with one piece of
 *            -bytes B and a counter of 1, filled by the element P / 2
 *            indices further on (in the other process with two processes),
 *            which puts B bytes and calls AtSync at once: the owner's round
 *            has nothing landed while the put is in flight. With two
 *            processes, each PE of the last process spins for -delay MS once
 *            its statistics have gone (run it with 500), and the elements of
 *            the other processes put MS / 2 after the round starts, while it
 *            spins: their puts are still in flight when the decision reaches
 *            their owners in the last process. The
 *            balancer's migration of an owner asks its origins for their
 *            counts of contributions and is held until they have landed
 *            (contributions in flight). Checked: every owner migration asked,
 *            and at its pack what landed equals what its origins reported
 *            (also in one process, where every contribution has landed when
 *            CkPut returns, so no hold is raised). With +nordma the
 *            put travels as one B-byte message, which the decision overtakes;
 *            under +persistent_test_no_count_hold the owner is then packed
 *            before its round's action ran, and ckAboutToMigrate aborts
 *            (make test-holds-timing). Options:
 *            -nocounter  the target names no counter (puts without a
 *                        counter, the case of Ritvik's probe). An owner
 *                        learns that such puts have landed only from
 *                        quiescence detection (the manual), so each owner
 *                        checks its piece once quiescence is detected after
 *                        every element has resumed, with any balancer, in
 *                        both modes. Without +region_messages an owner that
 *                        migrates also checks its piece in ckAboutToMigrate:
 *                        its migration waited for the puts its origins
 *                        reported. Under the option a put still on its way
 *                        at the owner's migration follows it (counted at
 *                        ckAboutToMigrate, printed) and must be in the piece
 *                        after quiescence
 *            -get        with -nocounter: the element gets the owner's piece
 *                        (B bytes, CkGet without a counter, with .done)
 *                        instead of putting, and calls AtSync at once; as the
 *                        owner's count request reaches it, it gets the piece
 *                        again (a hook, CkPersistentCountRequestHookForTest),
 *                        so a get is in flight at the request whenever the
 *                        owner is in another process: the reply goes once the
 *                        owner has applied the detach, after the get's data
 *                        is in place, so the owner is not packed under it
 *                        (checked with two processes and +nordma,
 *                        -deferred: one such reply per request that met a
 *                        get to another process, and at least one). A get
 *                        from the owner's process has completed when CkGet
 *                        returns, so its reply goes at once: always in one
 *                        process, and with two when the origin migrated
 *                        into the owner's process (its own step decision
 *                        came first) before the request reached it. The
 *                        element checks the bytes of each get at its .done;
 *                        once its gets are done and it has resumed, it
 *                        signals the owner (a counter of 1 with no region,
 *                        CkGet's rule), whose action writes the next round's
 *                        bytes: the owner changes the piece only after its
 *                        getter is done, so every get must read exactly the
 *                        round's bytes, with any balancer, in both modes
 *            -origins K  K pieces (1 or 2), the j-th filled by the element
 *                        P / 2 + j indices further on, and a counter of K:
 *                        each owner has K origins (checked: K count replies
 *                        per owner migration with two processes or more)
 *            -prior      before the first round each owner puts once into a
 *                        second region of its own through a target of the
 *                        same counter, and destroys that region once the
 *                        round's action has run: the destroy's count of that
 *                        contribution stays with the counter, and the step's
 *                        counts add to it (a landed count of 1 would match a
 *                        single reported put otherwise)
 *
 * Each element checks in ckAboutToMigrate that the actions of the round have
 * run (queued, halo): the migration came after the cause cleared. Each
 * action checks its pieces' bytes; in inflight the owner checks every piece.
 * At the end the PEs' step-hold counts are summed: every hold raised was
 * released, and, with an element migrated, a hold of the mode's cause was
 * raised (inflight and halo: with two processes or more), unless -mayhold
 * is given:
 * DistributedLB ends its gossip at quiescence, which waits for the queued
 * action and the put in flight (each is counted for quiescence detection), so
 * its decision comes after the cause cleared; +randomized_msgq does not
 * respect priorities, so a queued action may run before the step's decision;
 * and in inflight and halo whether a hold is raised depends on timing (the
 * make test lines give -mayhold; make test-holds-timing runs them with
 * RotateLB without it).
 * A watchdog aborts after -watchdog S seconds (60).
 *
 * Under +region_messages (make test-messages) the elements' regions go by
 * messages (inflight's group owner stays direct). In queued the put to
 * itself is a message at Q's priority (Q206), so the element calls AtSync
 * from an entry method it sends itself after the put at that priority: the
 * round has fired then, and its action is queued. In halo no owner asks for
 * counts (checked: none) and no halo hold exists, since the puts and gets
 * follow the owner; with -get the element's migration waits for its get's
 * reply (a hold, holdGets, printed).
 */
#include "region_holds.decl.h"
#include "ckpersistent-impl.h"  // CkPersistentMigrationCountsHere
#include <atomic>
#include <cstring>
#include <vector>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_Helper helpers;
/*readonly*/ CProxy_Own own;
/*readonly*/ CProxy_H hProxy;
/*readonly*/ int mode;
/*readonly*/ int anyLb;
/*readonly*/ int nElts;
/*readonly*/ double delayMs;
/*readonly*/ double spinMs;
/*readonly*/ int bigBytes;
/*readonly*/ int rounds;
/*readonly*/ int noCounter;  // halo -nocounter
/*readonly*/ int nOrigins;   // halo -origins K
/*readonly*/ int prior;      // halo -prior
/*readonly*/ int getMode;    // halo -nocounter -get

enum Mode { QUEUED, INFLIGHT, HALO, NMODES };
static const char* modeNames[NMODES] = {"queued", "inflight", "halo"};
static bool mayHold = false;  // -mayhold: no hold need be raised
static bool deferred = false; // -deferred: every count reply waited for a get (halo -get)
static bool exact = false;    // -exact: every migration was held
static double watchdogS = 60; // -watchdog S

static inline int ownerPe() { return CkNumPes() - 1; }  // inflight
// inflight, halo: the PEs of the last process spin once their statistics have gone
static inline bool blocksHere() {
  return (mode == INFLIGHT || mode == HALO) && CkNumNodes() > 1 && CkMyNode() == CkNumNodes() - 1;
}
static const size_t B = 4096;

static inline unsigned char pat(int p, int r, size_t k) { return (unsigned char)(p * 37 + r * 11 + k * 7 + 1); }
static void fill(char* b, size_t n, int p, int r) {
  for (size_t k = 0; k < n; k++) b[k] = (char)pat(p, r, k);
}
static bool matches(const char* b, size_t n, int p, int r) {
  for (size_t k = 0; k < n; k++)
    if ((unsigned char)b[k] != pat(p, r, k)) return false;
  return true;
}
static void check(const char* b, size_t n, int p, int r, const char* what) {
  for (size_t k = 0; k < n; k++)
    if ((unsigned char)b[k] != pat(p, r, k))
      CkAbort("region_holds: %s: %s, round %d: byte %zu of %zu is %d, expected %d\n", modeNames[mode], what, r, k, n,
              (unsigned char)b[k], pat(p, r, k));
}

static void requestHook(const CkObjId& origin, const CkObjId& owner);

// halo -get: for each element, the round of its last AtSync in this process
// (shared by the process's PEs). An owner stays on the PE of its AtSync until
// its count replies are in, so at the request of round r it is in the
// origin's process exactly when the entry here is r.
static const int kMaxGetElts = 1024;
static std::atomic<int> syncRoundHere[kMaxGetElts];

static void watchdog(void*, double) {
  fflush(stdout);
  CkAbort("region_holds: %s did not finish in %.0f s\n", modeNames[mode], watchdogS);
}

class Main : public CBase_Main {
  int round = 0, readyN = 0, doneN = 0, moves = 0;
  bool ownerRan = false;

public:
  Main(CkArgMsg* m) {
    mode = -1;
    anyLb = 0;
    nElts = 0;
    delayMs = 200;
    spinMs = 0;
    bigBytes = 16 << 20;
    rounds = 4;
    noCounter = prior = getMode = 0;
    nOrigins = 1;
    for (int a = 1; a < m->argc; a++) {
      const char* s = m->argv[a];
      if (!strcmp(s, "-anylb")) anyLb = 1;
      else if (!strcmp(s, "-mayhold")) mayHold = true;
      else if (!strcmp(s, "-exact")) exact = true;
      else if (!strcmp(s, "-deferred")) deferred = true;
      else if (!strcmp(s, "-watchdog") && a + 1 < m->argc) watchdogS = atof(m->argv[++a]);
      else if (!strcmp(s, "-nocounter")) noCounter = 1;
      else if (!strcmp(s, "-origins") && a + 1 < m->argc) nOrigins = atoi(m->argv[++a]);
      else if (!strcmp(s, "-prior")) prior = 1;
      else if (!strcmp(s, "-get")) getMode = 1;
      else if (!strcmp(s, "-spinms") && a + 1 < m->argc) spinMs = atof(m->argv[++a]);
      else if (!strcmp(s, "-r") && a + 1 < m->argc) rounds = atoi(m->argv[++a]);
      else if (!strcmp(s, "-n") && a + 1 < m->argc) nElts = atoi(m->argv[++a]);
      else if (!strcmp(s, "-delay") && a + 1 < m->argc) delayMs = atof(m->argv[++a]);
      else if (!strcmp(s, "-bytes") && a + 1 < m->argc) bigBytes = atoi(m->argv[++a]);
      else
        for (int k = 0; k < NMODES; k++)
          if (!strcmp(s, modeNames[k])) mode = k;
    }
    if (mode < 0) CkAbort("region_holds: give a mode\n");
    if (nOrigins < 1 || nOrigins > 2) CkAbort("region_holds: -origins is 1 or 2\n");
    if (noCounter && prior) CkAbort("region_holds: -nocounter goes without -prior\n");
    if (getMode && (!noCounter || nOrigins != 1)) CkAbort("region_holds: -get goes with -nocounter and one origin\n");
    delete m;
    const int P = CkNumPes();
    if (nElts <= 0) nElts = 2 * P < 4 ? 4 : 2 * P;
    if (getMode && nElts > kMaxGetElts) CkAbort("region_holds: -get takes at most %d elements\n", kMaxGetElts);
    CkPrintf("region_holds: %s: %d elements, %d rounds, %d PEs, %d processes\n", modeNames[mode], nElts, rounds, P,
             CkNumNodes());
    mainProxy = thisProxy;
    helpers = CProxy_Helper::ckNew();
    own = CProxy_Own::ckNew();
    if (anyLb) {
      hProxy = CProxy_H::ckNew(nElts);  // the default map (MetaLB counts inserted elements wrongly)
    } else {
      hProxy = CProxy_H::ckNew();
      for (int i = 0; i < nElts; i++) hProxy[i].insert(i % P);
      hProxy.doneInserting();
    }
    if (mode == INFLIGHT) own[ownerPe()].setup();
    CcdCallFnAfter(watchdog, nullptr, watchdogS * 1000.0);
  }

  // every element has its targets
  void ready() {
    if (++readyN == nElts) startRound(1);
  }
  void startRound(int r) {
    round = r;
    doneN = 0;
    ownerRan = false;
    hProxy.go(r);
  }
  void ownerDone(int r) {
    if (r != round || ownerRan) CkAbort("region_holds: the owner's action of round %d during round %d\n", r, round);
    ownerRan = true;
    maybeNext();
  }
  void roundDone(int i, int r, int fromPe, int pe) {
    if (r != round) CkAbort("region_holds: element %d finished round %d during round %d\n", i, r, round);
    if (r < rounds && CkNumPes() > 1) {
      if (pe != fromPe) moves++;
      else if (!anyLb) CkAbort("region_holds: %s: element %d stayed on PE %d\n", modeNames[mode], i, pe);
    }
    doneN++;
    maybeNext();
  }
  void maybeNext() {
    if (doneN < nElts || (mode == INFLIGHT && !ownerRan)) return;
    // halo -nocounter: the owners learn that the round's puts have landed
    // from quiescence detection, then check their pieces (checkPiece)
    if (mode == HALO && noCounter && !getMode) CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
    else next();
  }
  void quiet() { hProxy.checkPiece(round); }
  void checked() { next(); }
  void next() {
    if (round == rounds) helpers.count();
    else if (anyLb) CkStartQD(CkCallback(CkIndex_Main::nextRound(), thisProxy));  // MetaLB's samples
    else startRound(round + 1);
  }
  void nextRound() { startRound(round + 1); }

  void counted(CkReductionMsg* m) {
    // see Helper::count
    const unsigned long long* c = (const unsigned long long*)m->getData();
    const unsigned long long raised = c[0] + c[1] + c[2] + c[4] + c[11];
    const bool msg = CkPersistentMessageMode();
    CkPrintf("region_holds: %s: %d migrations; step holds raised: %llu for transfers in flight, %llu for queued "
             "actions, %llu for pending actions, %llu for contributions in flight; %llu released; %llu owner "
             "migrations asked their origins for counts, %llu replies applied, %llu replies waited for the "
             "origin's transfers; %llu packs exact, %llu over\n",
             modeNames[mode], moves, c[0], c[1], c[2], c[4], c[3], c[5], c[6], c[7], c[8], c[9]);
    if (c[3] != raised) CkAbort("region_holds: %llu holds raised, %llu released\n", raised, c[3]);
    if (mode == HALO && msg) {
      // message mode: the puts and gets follow the owner, which asks no counts
      if (c[5] != 0 || c[6] != 0 || c[8] != 0)
        CkAbort("region_holds: halo: %llu count requests, %llu replies, %llu exact packs under +region_messages\n",
                c[5], c[6], c[8]);
      if (getMode) CkPrintf("region_holds: halo -get: %llu migrations held for a get's reply\n", c[12]);
      else if (noCounter)
        CkPrintf("region_holds: halo -nocounter: %llu puts were on their way at their owner's migration\n", c[13]);
    } else if (mode == HALO) {
      // every element owns a region fed by other elements, whose origins are
      // asked also in one process (there every contribution has landed when
      // CkPut returns, so no reply waits)
      const unsigned long long want = (unsigned long long)moves;
      if (c[5] != want)
        CkAbort("region_holds: halo: %llu owner migrations asked for counts, expected %llu\n", c[5], want);
      if (c[6] != want * nOrigins)
        CkAbort("region_holds: halo: %llu count replies applied, expected %llu\n", c[6], want * nOrigins);
      if (c[8] != want || c[9] != 0)
        CkAbort("region_holds: halo: %llu of %llu packs found what landed equal to what was reported, %llu more\n",
                c[8], want, c[9]);
      // -get: a request that found the hook's get to an owner in another
      // process in flight (c[10]) waits for it; a get from the owner's process
      // has completed when CkGet returns (the origin may have migrated into
      // the owner's process before the request reached it)
      if (getMode) CkPrintf("region_holds: halo -get: %llu count requests met a get in flight\n", c[10]);
      if (getMode && (deferred || CkNumNodes() == 1) && c[7] != c[10])
        CkAbort("region_holds: halo -get: %llu count replies waited for the get, expected %llu\n", c[7], c[10]);
      if (getMode && deferred && CkNumNodes() > 1 && c[10] == 0)
        CkAbort("region_holds: halo -get: no count request met a get in flight\n");
    }
    if (CkNumPes() > 1) {
      if (moves == 0) CkAbort("region_holds: %s: no element migrated\n", modeNames[mode]);
      if (!anyLb && moves != nElts * (rounds - 1))
        CkAbort("region_holds: %s: %d migrations, expected %d\n", modeNames[mode], moves, nElts * (rounds - 1));
      const unsigned long long mine = mode == INFLIGHT ? c[0] : mode == HALO ? c[4] + (getMode ? c[0] : 0) : c[1];
      // (message mode has no halo hold: the owner migrates with puts on their way to it)
      if (mine == 0 && !mayHold && (mode == QUEUED || CkNumNodes() > 1) && !(msg && mode == HALO))
        CkAbort("region_holds: %s: no hold of the mode's cause was raised\n", modeNames[mode]);
      if (exact && mine != (unsigned long long)moves)
        CkAbort("region_holds: %s: %llu holds of the mode's cause for %d migrations\n", modeNames[mode], mine, moves);
    }
    delete m;
    CkPrintf("region_holds: %s passed\n", modeNames[mode]);
    CkExit();
  }
};

class Helper : public CBase_Helper {
  double spinEnd = 0;
  int blocked = 0;
  int goRound = 0, localGo = 0, synced = 0;
  uint64_t base = 0;

public:
  int resumedRound = 0;  // queued: an element of this PE resumed in this round
  unsigned long long getsInFlight = 0;  // halo -get: requests here that met a get in flight
  unsigned long long putsCrossed = 0;   // halo -nocounter, +region_messages: puts not landed at the owner's pack
  Helper() {
    if (getMode) CkPersistentCountRequestHookForTest = requestHook;
  }
  // queued: an element of this PE starts round r; the first starts the spin
  // (under +region_messages the last to call AtSync: syncedGo)
  void noteGo(int r) {
    if (goRound != r) {
      goRound = r;
      localGo = synced = 0;
      base = CkPersistentMigrationCountsHere().holdQueued;
      spinEnd = CkWallTimer() + spinMs / 1000.0;
      if (!CkPersistentMessageMode()) thisProxy[CkMyPe()].spin(r);
    }
    localGo++;
  }
  // queued under +region_messages: an element of this PE calls AtSync once
  // its put's message has fired its round; the spin starts after the last,
  // so that it does not keep the others' puts (at Q's priority) waiting
  void syncedGo(int r) {
    if (++synced == localGo) {
      spinEnd = CkWallTimer() + spinMs / 1000.0;
      thisProxy[CkMyPe()].spin(r);
    }
  }
  // messages at the default priority, ahead of a queued action (priority
  // 1000), until this PE has held its migrating elements (all of them for
  // RotateLB; at least one under -anylb, where synchronized resume waits for
  // any held move before resuming staying elements) or one has resumed
  void spin(int r) {
    const uint64_t want = anyLb ? 1 : (uint64_t)localGo;
    const bool done = spinMs > 0 ? CkWallTimer() >= spinEnd
                                 : CkPersistentMigrationCountsHere().holdQueued - base >= want ||
                                       resumedRound == r;
    if (!done) thisProxy[CkMyPe()].spin(r);
  }
  // inflight: this process makes no progress for ms, once per round
  void block(int r, double ms) {
    if (r == blocked) return;
    blocked = r;
    const double end = CkWallTimer() + ms / 1000.0;
    while (CkWallTimer() < end) {
    }
  }
  void count() {
    const CkPersistentMigrationCounts& k = CkPersistentMigrationCountsHere();
    unsigned long long v[14] = {k.holdTransfers, k.holdQueued,    k.holdPending,     k.holdsReleased,
                                k.holdCounts,    k.countRequests, k.countsReported,  k.repliesDeferred,
                                k.packsExact,    k.packsOver,     getsInFlight,      k.holdGets + k.holdDestroys,
                                k.holdGets,      putsCrossed};
    contribute(sizeof(v), v, CkReduction::sum_ulong_long, CkCallback(CkIndex_Main::counted(NULL), mainProxy));
  }
};

// inflight: the owner, on PE 0
class Own : public CBase_Own {
  std::vector<char> buf;
  CkRegion reg;
  CkCounter ctr;
  int r = 0;

public:
  Own() {}
  void setup() {
    buf.assign((size_t)nElts * bigBytes, 0);
    reg = CkRegion(buf.data(), buf.size());
    for (int i = 0; i < nElts; i++) reg.addPiece((size_t)i * bigBytes, bigBytes);
    ctr = CkCounter(nElts, CkCallback(CkIndex_Own::action(NULL), thisProxy[CkMyPe()]));
    for (int i = 0; i < nElts; i++) hProxy[i].take(reg.target(i, ctr, hProxy[i]));
  }
  void action(CkDataMsg* m) {
    r = (int)CkGetRefNum(m);
    delete m;
    for (int i = 0; i < nElts; i++) check(buf.data() + (size_t)i * bigBytes, bigBytes, i, r, "the owner's piece");
    ctr.rearm(nElts);
    mainProxy.ownerDone(r);
  }
};

class H : public CBase_H {
  std::vector<char> buf, src, src2, priorBuf, gbuf;  // gbuf: -get, the get's destination
  CkRegion reg, priorReg;
  CkCounter Q, C;
  CkCounter G;            // halo -get: the getter's signal that its gets of the round are done
  CkTarget tQ, tSelf, t;  // t: inflight, the owner's piece; halo: piece 0
  CkTarget t2;            // halo -origins 2: piece 1 of the element P / 2 + 1 indices back
  CkTarget tSig;          // halo -get: the owner's G
  int round = 0, fromPe = -1, resumed = 0, qRound = 0, cRound = 0, reported = 0, readyParts = 0;
  int gRound = 0, sigRound = 0, getsOut = 0;  // halo -get: G's round, the round signalled, gets not done

  CkCallback cbOf(int ep) const { return CkCallback(ep, thisProxy[thisIndex]); }
  // halo: P / 2 PEs away
  static int half() { return CkNumPes() / 2 > 0 ? CkNumPes() / 2 : 1; }
  // halo: the owner whose piece j this element fills, and the piece's bytes
  int haloOwner(int j) const { return (thisIndex + 2 * nElts - half() - j) % nElts; }
  static int haloPat(int owner, int j) { return 1000 + 2 * owner + j; }
  void partReady() {
    if (++readyParts == nOrigins + (prior ? 1 : 0) + (getMode ? 1 : 0)) mainProxy.ready();
  }
  void checkHalo(int r) {
    for (int j = 0; j < nOrigins; j++)
      check(buf.data() + (size_t)j * bigBytes, bigBytes, haloPat(thisIndex, j), r, "the halo");
  }
  bool haloLanded(int r) const {
    for (int j = 0; j < nOrigins; j++)
      if (!matches(buf.data() + (size_t)j * bigBytes, bigBytes, haloPat(thisIndex, j), r)) return false;
    return true;
  }
  bool actionsRan() const {
    if (mode == QUEUED) return qRound == round;
    if (mode == HALO && getMode) return gRound == round && sigRound == round;
    if (mode == HALO) return cRound == round;
    return true;
  }
  // -get: a get of the owner's piece, checked at its .done (getDone)
  void getPiece() {
    getsOut++;
    CkGet(gbuf.data(), bigBytes, t, CkPutOpts().done(cbOf(CkIndex_H::getDone())));
  }
  // -get: once the round's gets are done and the element has resumed (no get
  // is issued after its ResumeFromSync), it tells the owner, which may then
  // change its piece (CkGet's rule)
  void maybeSignal() {
    if (getsOut > 0 || sigRound == round || (round < rounds && resumed != round)) return;
    sigRound = round;
    CkSignal(tSig);
    maybeDone();
  }
  void maybeDone() {
    if (reported == round || !actionsRan() || (round < rounds && resumed != round)) return;
    reported = round;
    mainProxy.roundDone(thisIndex, round, fromPe, CkMyPe());
  }

public:
  H() {
    usesAtSync = true;
    if (anyLb) usesAutoMeasure = false;  // the load is UserSetLBLoad's
    if (mode == INFLIGHT) return;        // the owner sends the target (take)
    if (mode == HALO) {
      // K pieces of B bytes, the j-th filled by the element P / 2 + j indices further on
      buf.assign((size_t)nOrigins * bigBytes, 0);
      reg = CkRegion(buf.data(), buf.size());
      for (int j = 0; j < nOrigins; j++) reg.addPiece((size_t)j * bigBytes, bigBytes);
      if (!noCounter) C = CkCounter(nOrigins, cbOf(CkIndex_H::cAction(NULL)));
      if (getMode) fill(buf.data(), bigBytes, haloPat(thisIndex, 0), 1);  // what round 1's get reads
      for (int j = 0; j < nOrigins; j++) {
        const int o = (thisIndex + half() + j) % nElts;
        thisProxy[o].takeHalo(j, noCounter ? reg.target(j, thisProxy[o]) : reg.target(j, C, thisProxy[o]));
      }
      if (getMode) {  // the getter signals G once its gets of the round are done
        const int o = (thisIndex + half()) % nElts;
        G = CkCounter(1, cbOf(CkIndex_H::gAction(NULL)));
        thisProxy[o].takeSig(G.target(thisProxy[o]));
      }
      if (prior) {
        // a contribution through a second region, which is then destroyed (cAction)
        priorBuf.assign(B, 0);
        priorReg = CkRegion(priorBuf.data(), B);
        tSelf = priorReg.target(priorReg.addPiece(0, B), C, thisProxy[thisIndex]);
        src.assign(B, 0);
        fill(src.data(), B, -1, 0);
        CkPut(tSelf, src.data(), B);
      }
      return;
    }
    buf.assign(B, 0);  // queued
    src.assign(B, 0);
    reg = CkRegion(buf.data(), buf.size());
    reg.addPiece(0, B);
    CkEntryOptions low;
    low.setPriority(1000);  // after every message of the step
    Q = CkCounter(1, cbOf(CkIndex_H::qAction(NULL)), 0, &low);
    tQ = reg.target(0, Q, thisProxy[thisIndex]);
    mainProxy.ready();
  }
  H(CkMigrateMessage* m) : CBase_H(m) {
    if (anyLb) usesAutoMeasure = false;
  }
  void pup(PUP::er& p) override {
    p | buf;
    p | reg;
    p | Q;
    p | C;
    p | G;
    p | tSig;
    p | gRound;
    p | sigRound;
    p | getsOut;
    p | tQ;
    p | tSelf;
    p | t;
    p | t2;
    p | readyParts;
    p | gbuf;
    p | round;
    p | fromPe;
    p | resumed;
    p | qRound;
    p | cRound;
    p | reported;
    // src is scratch: the source of a put that may be in flight at the step,
    // which the step's hold keeps until the put completes
    if (p.isUnpacking()) {
      src.assign(mode == QUEUED ? B : 0, 0);
      src2.clear();
      reg.reopen(buf.data());
    }
  }
  // the elements on PE 0 look heavier, so that a balancer migrates some
  void UserSetLBLoad() override {
    if (_lb_args.metaLbOn()) setObjTime(round % 10 == 0 ? CkMyPe() : 32.0);
    else setObjTime(CkMyPe() == 0 ? 40.0 : 10.0);
  }
  // the migration came after the cause cleared
  void ckAboutToMigrate() override {
    ArrayElement::ckAboutToMigrate();
    if (mode == HALO && noCounter) {
      if (getMode) return;  // each get is checked at its .done
      // without the option the migration waited for the puts its origins
      // reported; under it a put on its way follows the owner, and every
      // piece is checked after quiescence (checkPiece)
      if (!CkPersistentMessageMode()) checkHalo(round);
      else if (!haloLanded(round)) helpers.ckLocalBranch()->putsCrossed++;
      return;
    }
    // message mode: a put may still be on its way (in queued, a message to
    // itself not yet handled at the step), and follows the owner
    if (CkPersistentMessageMode()) return;
    if (!actionsRan())
      CkAbort("region_holds: %s: element %d is packed in round %d before its action ran (Q's round %d, C's %d)\n",
              modeNames[mode], thisIndex, round, qRound, cRound);
  }

  void take(CkTarget tg) {
    t = tg;
    mainProxy.ready();
  }
  void takeHalo(int j, CkTarget tg) {
    (j == 0 ? t : t2) = tg;
    partReady();
  }
  void takeSig(CkTarget tg) {
    tSig = tg;
    partReady();
  }
  void go(int r) {
    round = r;
    fromPe = CkMyPe();
    if (mode == QUEUED) {
      fill(src.data(), B, thisIndex, r);
      CkPut(tQ, src.data(), B);  // the round fires; its action is queued behind the step
      if (r < rounds) helpers.ckLocalBranch()->noteGo(r);
      if (r < rounds && CkPersistentMessageMode()) {
        // the put is a message at Q's priority (1000): AtSync once it has
        // fired the round (sent after it at that priority), so that the
        // helper's messages then keep the queued action behind the step
        CkEntryOptions low;
        low.setPriority(1000);
        thisProxy[thisIndex].syncQueued(r, &low);
        return;
      }
    } else if (mode == HALO) {
      if (CkNumNodes() > 1 && CkMyNode() != CkNumNodes() - 1 && r < rounds) {
        // into the last process once it spins (blocksHere)
        CcdCallFnAfter(haloLater, new HaloLater{thisProxy[thisIndex], r}, delayMs / 2);
        return;
      }
      haloPut(r);
      return;
    } else {
      src.assign(bigBytes, 0);
      fill(src.data(), bigBytes, thisIndex, r);
      CkPut(t, src.data(), bigBytes);  // perhaps from another process
    }
    if (r < rounds) AtSync();
    else maybeDone();
    if (r < rounds && blocksHere()) {
      CkEntryOptions low;
      low.setPriority(1000);  // after the balancer's messages that send the statistics
      helpers[CkMyPe()].block(r, delayMs, &low);
    }
  }
  // queued under +region_messages: the put's message has fired the round
  void syncQueued(int r) {
    AtSync();
    helpers.ckLocalBranch()->syncedGo(r);
  }
  struct HaloLater {
    CProxyElement_H e;
    int r;
  };
  static void haloLater(void* a, double) {
    auto* h = static_cast<HaloLater*>(a);
    h->e.haloPut(h->r);
    delete h;
  }
  // halo: the puts, then AtSync at once
  void haloPut(int r) {
    for (int j = 0; j < nOrigins; j++) {
      std::vector<char>& s = j == 0 ? src : src2;
      s.assign(bigBytes, 0);
      if (getMode) {  // reads the owner's piece, which the owner's migration then waits for
        gbuf.assign(bigBytes, 0);
        getPiece();
        continue;
      }
      fill(s.data(), bigBytes, haloPat(haloOwner(j), j), r);
      CkPut(j == 0 ? t : t2, s.data(), bigBytes);
    }
    if (r == rounds && noCounter && !getMode) cRound = r;  // nothing to wait for in the last round
    if (getMode) syncRoundHere[thisIndex].store(r);
    if (r < rounds) AtSync();
    else maybeDone();
    if (r < rounds && blocksHere()) {
      CkEntryOptions low;
      low.setPriority(1000);  // after the balancer's messages that send the statistics
      helpers[CkMyPe()].block(r, delayMs, &low);
    }
  }
  // -get: a get in flight as the owner's count request reaches this element,
  // unless the owner is in this process (syncRoundHere)
  void getAgain(int owner) {
    if (round >= rounds) return;
    getPiece();
    if (syncRoundHere[owner].load() != round) helpers.ckLocalBranch()->getsInFlight++;
  }
  void getDone() {
    check(gbuf.data(), bigBytes, haloPat(haloOwner(0), 0), round, "the get");
    getsOut--;
    maybeSignal();
  }
  // halo -nocounter: quiescence was detected after the round, so its puts have landed
  void checkPiece(int r) {
    checkHalo(r);
    contribute(CkCallback(CkReductionTarget(Main, checked), mainProxy));
  }
  void ResumeFromSync() override {
    resumed = round;
    if (mode == HALO && noCounter) {
      if (getMode) maybeSignal();
      else cRound = round;  // its piece is checked after quiescence (checkPiece)
    }
    if (mode == QUEUED) helpers.ckLocalBranch()->resumedRound = round;
    maybeDone();
  }
  void qAction(CkDataMsg* m) {
    const int r = (int)CkGetRefNum(m);
    delete m;
    if (r != round) CkAbort("region_holds: element %d: Q's round %d in round %d\n", thisIndex, r, round);
    check(buf.data(), B, thisIndex, r, "the region");
    qRound = r;
    Q.rearm(1);
    maybeDone();
  }
  // -prior: the second region is destroyed
  void priorGone() {
    tSelf = CkTarget();
    partReady();
  }
  // -get: the getter's gets of round r are done; the next round's get reads
  // the bytes written here (the last round's signal can come before go)
  void gAction(CkDataMsg* m) {
    const int r = (int)CkGetRefNum(m);
    delete m;
    if (r != round && r != round + 1)
      CkAbort("region_holds: element %d: G's round %d in round %d\n", thisIndex, r, round);
    fill(buf.data(), bigBytes, haloPat(thisIndex, 0), r + 1);
    gRound = r;
    G.rearm(1);
    maybeDone();
  }
  void cAction(CkDataMsg* m) {
    const int r = (int)CkGetRefNum(m) - (prior ? 1 : 0);
    delete m;
    if (mode == HALO && prior && r == 0) {  // the prior round: its region goes
      check(priorBuf.data(), B, -1, 0, "the prior region");
      C.rearm(nOrigins);
      priorReg.destroy(cbOf(CkIndex_H::priorGone()));
      return;
    }
    if (r != round) CkAbort("region_holds: element %d: C's round %d in round %d\n", thisIndex, r, round);
    checkHalo(r);
    cRound = r;
    C.rearm(nOrigins);
    maybeDone();
  }
};

static void requestHook(const CkObjId& origin, const CkObjId& owner) {
  if (origin.kind != CkObjId::ArrayElement || origin.mgr != ((CkGroupID)hProxy.ckGetArrayID()).idx) return;
  const int i = ((const CkArrayIndex&)origin.idx).data()[0];
  const int o = ((const CkArrayIndex&)owner.idx).data()[0];
  if (i == o) return;  // the owner's own request
  if (H* h = hProxy[i].ckLocal()) h->getAgain(o);
}

#include "region_holds.def.h"
