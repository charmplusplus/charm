/* region_holds: an element that is not quiet for the persistent family at a
 * blocking AtSync step has its migration held until the cause clears
 * (doc/internals/persistent-family.md, Step holds; Kale's decision Q53).
 *
 * Usage: region_holds mode [-anylb] [-mayhold] [-r R] [-n N] [-delay MS] [-bytes B]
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
 *            with messages at the default priority for -delay MS (default
 *            200), so the step's decision comes first: the migration is held
 *            until the queued action has run.
 *   partial  Each element owns a region of its own memory with two pieces of
 *            4 KB and a counter C of 2. It puts into piece 0 through a target
 *            of C made for itself (one contribution, at once), then calls
 *            AtSync: the round is partly filled. Once every element has
 *            called AtSync, the main chare tells the branches of Helper to
 *            put into piece 1 after -delay MS, each through the target
 *            element i made for the branch on PE (i + 1) % P. The helper's
 *            put stands in for a contribution issued before the step and
 *            still in flight from another process, which this machine's
 *            transport completes before a step's decision arrives; it lands
 *            before the owner's pack because the owner's round has begun
 *            and the hold waits for it. The migration is held until the
 *            round fires and its action has run.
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
 * Each element checks in ckAboutToMigrate that the actions of the round have
 * run (queued, partial): the migration came after the cause cleared. Each
 * action checks its pieces' bytes; in inflight the owner checks every piece.
 * At the end the PEs' step-hold counts are summed: every hold raised was
 * released, and, with an element migrated, a hold of the mode's cause was
 * raised (inflight: with two processes or more), unless -mayhold is given:
 * DistributedLB ends its gossip at quiescence, which waits for the queued
 * action, the partly filled round and the put in flight (each is counted for
 * quiescence detection), so its decision comes after the cause cleared; and
 * +randomized_msgq does not respect priorities, so a queued action may run
 * before the step's decision; and in inflight a central balancer's decision
 * (GreedyRefineCentralLB, often TreeLB's) reaches the PEs only after the
 * last process stops spinning, by when the puts have completed.
 * A 60 s watchdog aborts.
 */
#include "region_holds.decl.h"
#include "ckpersistent-impl.h"  // CkPersistentMigrationCountsHere
#include <cstring>
#include <map>
#include <vector>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_Helper helpers;
/*readonly*/ CProxy_Own own;
/*readonly*/ CProxy_H hProxy;
/*readonly*/ int mode;
/*readonly*/ int anyLb;
/*readonly*/ int nElts;
/*readonly*/ double delayMs;
/*readonly*/ int bigBytes;
/*readonly*/ int rounds;

enum Mode { QUEUED, PARTIAL, INFLIGHT, NMODES };
static const char* modeNames[NMODES] = {"queued", "partial", "inflight"};
static bool mayHold = false;  // -mayhold: no hold need be raised
static inline int ownerPe() { return CkNumPes() - 1; }  // inflight
// inflight: the PEs of the last process spin once their statistics have gone
static inline bool blocksHere() { return mode == INFLIGHT && CkNumNodes() > 1 && CkMyNode() == CkNumNodes() - 1; }
static const size_t B = 4096;

static inline unsigned char pat(int p, int r, size_t k) { return (unsigned char)(p * 37 + r * 11 + k * 7 + 1); }
static void fill(char* b, size_t n, int p, int r) {
  for (size_t k = 0; k < n; k++) b[k] = (char)pat(p, r, k);
}
static void check(const char* b, size_t n, int p, int r, const char* what) {
  for (size_t k = 0; k < n; k++)
    if ((unsigned char)b[k] != pat(p, r, k))
      CkAbort("region_holds: %s: %s, round %d: byte %zu of %zu is %d, expected %d\n", modeNames[mode], what, r, k, n,
              (unsigned char)b[k], pat(p, r, k));
}

static void watchdog(void*, double) {
  fflush(stdout);
  CkAbort("region_holds: %s did not finish in 60 s\n", modeNames[mode]);
}

class Main : public CBase_Main {
  int round = 0, readyN = 0, atSyncN = 0, doneN = 0, moves = 0;
  bool ownerRan = false;

public:
  Main(CkArgMsg* m) {
    mode = -1;
    anyLb = 0;
    nElts = 0;
    delayMs = 200;
    bigBytes = 16 << 20;
    rounds = 4;
    for (int a = 1; a < m->argc; a++) {
      const char* s = m->argv[a];
      if (!strcmp(s, "-anylb")) anyLb = 1;
      else if (!strcmp(s, "-mayhold")) mayHold = true;
      else if (!strcmp(s, "-r") && a + 1 < m->argc) rounds = atoi(m->argv[++a]);
      else if (!strcmp(s, "-n") && a + 1 < m->argc) nElts = atoi(m->argv[++a]);
      else if (!strcmp(s, "-delay") && a + 1 < m->argc) delayMs = atof(m->argv[++a]);
      else if (!strcmp(s, "-bytes") && a + 1 < m->argc) bigBytes = atoi(m->argv[++a]);
      else
        for (int k = 0; k < NMODES; k++)
          if (!strcmp(s, modeNames[k])) mode = k;
    }
    if (mode < 0) CkAbort("region_holds: give a mode\n");
    delete m;
    const int P = CkNumPes();
    if (nElts <= 0) nElts = 2 * P < 4 ? 4 : 2 * P;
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
    CcdCallFnAfter(watchdog, nullptr, 60000.0);
  }

  // every element has its targets
  void ready() {
    if (++readyN == nElts) startRound(1);
  }
  void startRound(int r) {
    round = r;
    atSyncN = doneN = 0;
    ownerRan = false;
    if (mode == QUEUED) helpers.spin(delayMs);
    hProxy.go(r);
  }
  // partial: the second contribution of each round, after every AtSync
  void atSync(int i, int r) {
    if (r != round) CkAbort("region_holds: element %d at round %d during round %d\n", i, r, round);
    if (++atSyncN == nElts) helpers.putLater(r);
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
    if (round == rounds) helpers.count();
    else if (anyLb) CkStartQD(CkCallback(CkIndex_Main::nextRound(), thisProxy));  // MetaLB's samples
    else startRound(round + 1);
  }
  void nextRound() { startRound(round + 1); }

  void counted(CkReductionMsg* m) {
    const unsigned long long* c = (const unsigned long long*)m->getData();
    const unsigned long long raised = c[0] + c[1] + c[2] + c[3];
    CkPrintf("region_holds: %s: %d migrations; step holds raised: %llu for transfers in flight, %llu for queued "
             "actions, %llu for pending actions, %llu for partly filled rounds; %llu released\n",
             modeNames[mode], moves, c[0], c[1], c[2], c[3], c[4]);
    if (c[4] != raised) CkAbort("region_holds: %llu holds raised, %llu released\n", raised, c[4]);
    if (CkNumPes() > 1) {
      if (moves == 0) CkAbort("region_holds: %s: no element migrated\n", modeNames[mode]);
      if (!anyLb && moves != nElts * (rounds - 1))
        CkAbort("region_holds: %s: %d migrations, expected %d\n", modeNames[mode], moves, nElts * (rounds - 1));
      const unsigned long long mine = mode == INFLIGHT ? c[0] : mode == PARTIAL ? c[3] : c[1];
      if (mine == 0 && !mayHold && (mode != INFLIGHT || CkNumNodes() > 1))
        CkAbort("region_holds: %s: no hold of the mode's cause was raised\n", modeNames[mode]);
    }
    delete m;
    CkPrintf("region_holds: %s passed\n", modeNames[mode]);
    CkExit();
  }
};

struct PutLater {
  int pe, r;
};
static void putLaterFn(void* arg, double) {
  PutLater* p = (PutLater*)arg;
  helpers[p->pe].putNow(p->r);
  delete p;
}

class Helper : public CBase_Helper {
  std::map<int, CkTarget> tgts;  // partial: element index -> target of its piece 1
  std::map<int, std::vector<char>> srcs;
  double spinEnd = 0;
  int blocked = 0;

public:
  Helper() {}
  void take(int i, CkTarget t) {
    tgts[i] = t;
    srcs[i].assign(B, 0);
    mainProxy.ready();
  }
  // messages at the default priority, ahead of a queued action (priority 1000)
  void spin(double ms) {
    if (ms > 0) spinEnd = CkWallTimer() + ms / 1000.0;
    if (CkWallTimer() < spinEnd) thisProxy[CkMyPe()].spin(0);
  }
  // partial, inflight: this process makes no progress for ms, once per round
  void block(int r, double ms) {
    if (r == blocked) return;
    blocked = r;
    const double end = CkWallTimer() + ms / 1000.0;
    while (CkWallTimer() < end) {
    }
  }
  void putLater(int r) { CcdCallFnAfter(putLaterFn, new PutLater{CkMyPe(), r}, delayMs); }
  void putNow(int r) {
    for (auto& kv : tgts) {
      std::vector<char>& s = srcs[kv.first];
      fill(s.data(), B, 1000 + kv.first, r);
      CkPut(kv.second, s.data(), B);
    }
  }
  void count() {
    const CkPersistentMigrationCounts& k = CkPersistentMigrationCountsHere();
    unsigned long long v[5] = {k.holdTransfers, k.holdQueued, k.holdPending, k.holdPartial, k.holdsReleased};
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
  std::vector<char> buf, src;
  CkRegion reg;
  CkCounter Q, C;
  CkTarget tQ, tSelf, t;  // t: inflight, the owner's piece
  int round = 0, fromPe = -1, resumed = 0, qRound = 0, cRound = 0, reported = 0;

  CkCallback cbOf(int ep) const { return CkCallback(ep, thisProxy[thisIndex]); }
  bool actionsRan() const {
    if (mode == QUEUED) return qRound == round;
    if (mode == PARTIAL) return cRound == round;
    return true;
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
    buf.assign(2 * B, 0);
    src.assign(B, 0);
    reg = CkRegion(buf.data(), 2 * B);
    reg.addPiece(0, B);
    reg.addPiece(B, B);
    if (mode == PARTIAL) {
      C = CkCounter(2, cbOf(CkIndex_H::cAction(NULL)));
      tSelf = reg.target(0, C, thisProxy[thisIndex]);
      const int pe = (thisIndex + 1) % CkNumPes();
      helpers[pe].take(thisIndex, reg.target(1, C, helpers[pe]));  // the helper reports ready
      return;
    }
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
    p | tQ;
    p | tSelf;
    p | t;
    p | round;
    p | fromPe;
    p | resumed;
    p | qRound;
    p | cRound;
    p | reported;
    // src is scratch: the source of a put that may be in flight at the step,
    // which the step's hold keeps until the put completes
    if (p.isUnpacking()) {
      src.assign(mode == INFLIGHT ? 0 : B, 0);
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
    if (!actionsRan())
      CkAbort("region_holds: %s: element %d is packed in round %d before its action ran (Q's round %d, C's %d)\n",
              modeNames[mode], thisIndex, round, qRound, cRound);
  }

  void take(CkTarget tg) {
    t = tg;
    mainProxy.ready();
  }
  void go(int r) {
    round = r;
    fromPe = CkMyPe();
    if (mode == QUEUED) {
      fill(src.data(), B, thisIndex, r);
      CkPut(tQ, src.data(), B);  // the round fires; its action is queued behind the step
    } else if (mode == PARTIAL) {
      fill(src.data(), B, thisIndex, r);
      CkPut(tSelf, src.data(), B);  // one of the round's two contributions, at once
      mainProxy.atSync(thisIndex, r);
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
  void ResumeFromSync() override {
    resumed = round;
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
  void cAction(CkDataMsg* m) {
    const int r = (int)CkGetRefNum(m);
    delete m;
    if (r != round) CkAbort("region_holds: element %d: C's round %d in round %d\n", thisIndex, r, round);
    check(buf.data(), B, thisIndex, r, "the first piece");
    check(buf.data() + B, B, 1000 + thisIndex, r, "the second piece");
    cRound = r;
    C.rearm(2);
    maybeDone();
  }
};

#include "region_holds.def.h"
