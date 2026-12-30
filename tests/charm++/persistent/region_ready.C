/* region_ready: a group branch (or a chare), which a load-balancing step does
 * not stop, puts into array owners in every round, guarded by
 * CkTarget::whenReady, across steps that migrate the owners
 * (doc/internals/persistent-family.md, Step holds, contributions in flight;
 * Kale's decisions Q60, Q62).
 *
 * Usage: region_ready [-r R] [-step K] [-bytes B] [-split | -late] [-chare | -element]
 *
 * 2 x P owners (at least 4), element i on PE i % P, each with a region of
 * its own memory and a counter, whose targets are held by the origin on PE
 * (i + P / 2) % P (in the other process with two processes): the branch of
 * G there, or with -chare the chare of C there. Each owner's action checks
 * the bytes and re-arms. With -element the origin is element p of an array
 * R, on PE p, which does not join the steps and is not migratable; the owner
 * asks it for counts in one process too, so its targets are not ready while
 * the owner is in transit, and every put of a step round waits as for a group
 * origin (checked: as many waits as migrations). Run with +balancer RotateLB on 2 PEs or more, which
 * migrates every owner at every step (checked).
 *
 * Default: one piece of B bytes (default 1 MB), a counter of 1. After every
 * K-th round (default 3) comes a step round: every origin has started it
 * before the owners call AtSync, and an origin puts into an owner only once
 * the owner's count request has come (a test hook,
 * CkPersistentCountReplyHookForTest, which checks that the owner's targets
 * are not ready), through whenReady, which sends its callback once the
 * owner's access update has come: every put of the round waits (checked: as
 * many waits as migrations).
 * -split: two pieces of B bytes and a counter of 2. In a step round the
 *   origin puts the first piece before the owners call AtSync and the second
 *   once the count request has come: the owner migrates with its round partly
 *   filled (Q62), which the second piece completes at the new PE.
 * -late: the owner keeps its target and calls AtSync before the first round;
 *   the origin first hears of the target in the owner's count request, which
 *   makes its entry, and gets the target from the owner's ResumeFromSync, an
 *   access older than the update the entry has.
 * Every count reply comes once per owner migration, and at every owner's
 * pack what landed matches what its origins reported
 * (CkPersistentMigrationCounts::packsExact; checked). A whenReady callback
 * that finds its target not ready asks again (a retry): never without -split,
 * where every put of a step round waits for the count reply; with -split at
 * most once per migration (checked). A 60 s watchdog aborts.
 *
 * Under +region_messages (make test-messages) the owners' targets go by
 * messages: no count request comes and targets are always ready, so in a
 * step round the origin puts every piece at once, before the owners call
 * AtSync, and the puts follow the owners that migrate (checked: no count
 * reply, no wait, no retry, no exact pack).
 */
#include "region_ready.decl.h"
#include "ckpersistent-impl.h"  // CkPersistentCountReplyHookForTest, CkPersistentMigrationCountsHere
#include <cstring>
#include <map>
#include <vector>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_G gProxy;
/*readonly*/ int nElts;
/*readonly*/ int rounds;
/*readonly*/ int stepEvery;
/*readonly*/ int bytes;
/*readonly*/ int split;
/*readonly*/ int late;
/*readonly*/ int chares;
/*readonly*/ int elements;
/*readonly*/ CProxy_R rProxy;

static inline unsigned char pat(int i, int r, size_t k) { return (unsigned char)(i * 37 + r * 11 + k * 7 + 1); }
static inline int branchOf(int i) { return (i + CkNumPes() / 2) % CkNumPes(); }
static inline bool stepAfter(int r) { return r % stepEvery == 0 && r > 0 && r < rounds; }
static inline int pieces() { return split ? 2 : 1; }
static inline int ownersOf(int pe) {
  int n = 0;
  for (int i = 0; i < nElts; i++) n += branchOf(i) == pe;
  return n;
}

static void watchdog(void*, double) {
  fflush(stdout);
  CkAbort("region_ready: did not finish in 60 s\n");
}

// The origin's part, in a branch of G or a chare of C: the owners' targets
// and the round's puts.
class Puts {
  std::map<int, CkTarget> t[2];
  std::map<int, std::vector<char>> src[2];  // a put's source, kept until the next round
  int round = 0;
  CkCallback doPutCb;

public:
  unsigned long long replies = 0, notReady = 0, lateReplies = 0, waited = 0, retries = 0;
  explicit Puts(const CkCallback& cb) : doPutCb(cb) {}

  void take(int i, int piece, const CkTarget& tg) {
    t[piece][i] = tg;
    src[piece][i].assign(bytes, 0);
    mainProxy.ready();  // per piece: the pieces' take messages arrive in any order
  }
  // whenReady, then the put
  void put(int i, int piece) {
    CkCallback cb = doPutCb;
    cb.setRefnum(i * 2 + piece);
    t[piece].at(i).whenReady(cb);
  }
  // In a step round the last piece waits for the owner's count request
  // (replied), and the owners call AtSync once every origin has started it.
  void go(int r) {
    round = r;
    const bool step = stepAfter(r - 1);
    for (int p = 0; p < pieces(); p++)  // every target came before the first round
      if ((int)t[p].size() != ownersOf(CkMyPe()))
        CkAbort("region_ready: round %d began on PE %d with %zu targets of piece %d, expected %d\n", r, CkMyPe(),
                t[p].size(), p, ownersOf(CkMyPe()));
    // message mode: no count request comes, every piece goes now
    for (int p = 0; p < pieces() - (step && !CkPersistentMessageMode() ? 1 : 0); p++)
      for (auto& kv : t[p]) put(kv.first, p);
    if (stepAfter(r - 1)) mainProxy.pieceOne();
  }
  void doPut(int key) {
    const int i = key / 2, piece = key % 2;
    CkTarget& tg = t[piece].at(i);
    if (!tg.ready()) {  // a count request came after whenReady sent the callback (+randomized_msgq)
      retries++;
      put(i, piece);
      return;
    }
    std::vector<char>& s = src[piece][i];
    for (size_t k = 0; k < s.size(); k++) s[k] = (char)pat(i, round, k + piece * bytes);
    CkPut(tg, s.data(), s.size());
  }
  // the values summed at the end (Main::check), with this PE's pack counts
  std::vector<unsigned long long> values() const {
    const CkPersistentMigrationCounts& k = CkPersistentMigrationCountsHere();
    return {replies, notReady, lateReplies, waited, retries, k.packsExact, k.packsOver};
  }
  // The origin has answered the count request of owner i: its targets are
  // not ready until the owner's access update.
  void replied(int i) {
    replies++;
    if (!t[0].count(i)) {  // -late: the request made the entry
      lateReplies++;
      return;
    }
    for (int p = 0; p < pieces(); p++)
      if (t[p].at(i).ready()) CkAbort("region_ready: owner %d's target %d is ready after the count reply\n", i, p);
    notReady++;
    waited++;
    put(i, pieces() - 1);  // -split: completes the round at the owner's new PE
  }
};

static Puts* localPuts[1024];  // this PE's origin, for the hook

static void hook(const CkObjId& origin, const CkObjId& owner) {
  if (origin.kind != (chares ? CkObjId::Chare : elements ? CkObjId::ArrayElement : CkObjId::GroupBranch)) return;
  if (elements && origin.mgr != ((CkGroupID)rProxy.ckGetArrayID()).idx) return;
  localPuts[CkMyPe()]->replied(((const CkArrayIndex&)owner.idx).data()[0]);
}

class Main : public CBase_Main {
  int readyN = 0, round = 0, acted = 0, pending = 0, stepRound = 0, moves = 0, pieceOnes = 0, charesIn = 0;
  bool finished = false;
  std::vector<unsigned long long> sums;
  std::vector<CProxy_C> cs;
  CProxy_A aProxy;

public:
  Main(CkArgMsg* m) {
    rounds = 10;
    stepEvery = 3;
    bytes = 1 << 20;
    split = late = chares = elements = 0;
    for (int a = 1; a < m->argc; a++) {
      if (!strcmp(m->argv[a], "-r") && a + 1 < m->argc) rounds = atoi(m->argv[++a]);
      else if (!strcmp(m->argv[a], "-step") && a + 1 < m->argc) stepEvery = atoi(m->argv[++a]);
      else if (!strcmp(m->argv[a], "-bytes") && a + 1 < m->argc) bytes = atoi(m->argv[++a]);
      else if (!strcmp(m->argv[a], "-split")) split = 1;
      else if (!strcmp(m->argv[a], "-late")) late = 1;
      else if (!strcmp(m->argv[a], "-chare")) chares = 1;
      else if (!strcmp(m->argv[a], "-element")) elements = 1;
    }
    if (elements && (late || chares)) CkAbort("region_ready: -element goes without -late and -chare\n");
    delete m;
    const int P = CkNumPes();
    if (P < 2 || P > 1024) CkAbort("region_ready: run it on 2 to 1024 PEs\n");
    nElts = 2 * P < 4 ? 4 : 2 * P;
    CkPrintf("region_ready: %d owners, %d rounds, a step after every %d%s%s, %s origins, %d PEs, %d processes\n",
             nElts, rounds, stepEvery, split ? ", split rounds" : "", late ? ", a step before the first round" : "",
             chares ? "chare" : elements ? "array element" : "group", P, CkNumNodes());
    mainProxy = thisProxy;
    gProxy = CProxy_G::ckNew();
    rProxy = CProxy_R::ckNew();
    if (elements)
      for (int p = 0; p < P; p++) rProxy[p].insert(p);
    rProxy.doneInserting();
    if (late) pending = nElts;  // the step before round 1
    CcdCallFnAfter(watchdog, nullptr, 60000.0);
    if (!chares) {
      makeOwners();
      return;
    }
    cs.resize(P);
    for (int p = 0; p < P; p++) CProxy_C::ckNew(p);  // each sends its own thisProxy (chareUp)
  }
  void chareUp(int pe, CProxy_C c) {
    cs[pe] = c;
    if (++charesIn == CkNumPes()) {
      charesIn = 0;
      makeOwners();
    }
  }
  void makeOwners() {
    aProxy = CProxy_A::ckNew();  // Main's own
    for (int i = 0; i < nElts; i++) aProxy[i].insert(cs, i % CkNumPes());
    aProxy.doneInserting();
  }
  void ready() {
    readyN++;
    maybeStart();
  }
  void maybeStart() {
    if (round == 0 && readyN == nElts * pieces() && pending == 0) start(1);
  }
  void start(int r) {
    round = r;
    acted = 0;
    if (chares)
      for (auto& c : cs) c.go(r);
    else if (elements)
      rProxy.go(r);
    else
      gProxy.go(r);
  }
  // every origin has started the step round
  void pieceOne() {
    if (++pieceOnes < CkNumPes()) return;
    pieceOnes = 0;
    aProxy.stepSync(round);
  }
  // The next round starts once this one's actions have run, and after a
  // step's round once every owner has resumed.
  void maybeNext() {
    if (acted < nElts || round == 0) return;
    if (round == rounds) {
      if (pending == 0 && !finished) {
        finished = true;
        if (chares)
          for (auto& c : cs) c.count();
        else if (elements)
          rProxy.count();
        else
          gProxy.count();
      }
      return;
    }
    if (pending > 0) return;
    if (stepAfter(round)) {
      stepRound = round + 1;  // the owners call AtSync in that round (pieceOne)
      pending = nElts;
    }
    start(round + 1);
  }
  void actionDone(int i, int r) {
    if (r != round) CkAbort("region_ready: owner %d's action of round %d in round %d\n", i, r, round);
    acted++;
    maybeNext();
  }
  void resumed(int i, int r, int fromPe, int pe) {
    if (r != stepRound || pending <= 0)
      CkAbort("region_ready: owner %d resumed from the step of round %d, expected %d\n", i, r, stepRound);
    if (pe == fromPe) CkAbort("region_ready: owner %d stayed on PE %d\n", i, pe);
    moves++;
    pending--;
    maybeStart();
    maybeNext();
  }
  void chareCounts(const std::vector<unsigned long long>& v) {
    sums.resize(v.size(), 0);
    for (size_t k = 0; k < v.size(); k++) sums[k] += v[k];
    if (++charesIn == CkNumPes()) check(sums.data());
  }
  void counted(CkReductionMsg* m) {
    check((const unsigned long long*)m->getData());
    delete m;
  }
  void check(const unsigned long long* c) {
    CkPrintf("region_ready: %d migrations; %llu count replies, %llu found the owner's targets not ready, %llu "
             "made the entry; %llu puts waited for whenReady, %llu retried; %llu packs exact, %llu over\n",
             moves, c[0], c[1], c[2], c[3], c[4], c[5], c[6]);
    const int steps = (rounds - 1) / stepEvery + late;
    if (moves != steps * nElts) CkAbort("region_ready: %d migrations, expected %d\n", moves, steps * nElts);
    if (CkPersistentMessageMode()) {  // no count request, wait or retry
      for (int k = 0; k < 7; k++)
        if (c[k] != 0) CkAbort("region_ready: value %d is %llu under +region_messages, expected 0\n", k, c[k]);
      CkPrintf("region_ready passed\n");
      CkExit();
      return;
    }
    const unsigned long long askedN = moves;  // count replies, packs exact
    if (c[0] != askedN) CkAbort("region_ready: %llu count replies for %d owner migrations\n", c[0], moves);
    const unsigned long long made = late ? nElts : 0;
    if (c[2] != made || c[1] + c[2] != c[0])
      CkAbort("region_ready: of %llu count replies %llu found the targets not ready and %llu made the entry "
              "(expected %llu)\n", c[0], c[1], c[2], made);
    // the last piece of every step round waited: one per owner migration after the first round
    if (c[3] != askedN - made)
      CkAbort("region_ready: %llu puts waited for whenReady, expected %llu\n", c[3], askedN - made);
    if (c[4] > (split ? (unsigned long long)moves : 0))
      CkAbort("region_ready: %llu whenReady callbacks found their target not ready (%d migrations)\n", c[4], moves);
    if (c[5] != askedN || c[6] != 0)
      CkAbort("region_ready: %llu of %d packs found what landed equal to what was reported, %llu more\n", c[5],
              moves, c[6]);
    CkPrintf("region_ready passed\n");
    CkExit();
  }
};

class G : public CBase_G {
  Puts o;

public:
  G() : o(CkCallback(CkIndex_G::doPut(NULL), thisProxy[CkMyPe()])) {
    if (!chares && !elements) {
      localPuts[CkMyPe()] = &o;
      CkPersistentCountReplyHookForTest = hook;
    }
  }
  void take(int i, int piece, CkTarget tg) { o.take(i, piece, tg); }
  void go(int r) { o.go(r); }
  void doPut(CkDataMsg* m) {
    const int key = (int)CkGetRefNum(m);
    delete m;
    o.doPut(key);
  }
  void count() {
    const std::vector<unsigned long long> v = o.values();
    contribute(v.size() * sizeof(v[0]), v.data(), CkReduction::sum_ulong_long,
               CkCallback(CkIndex_Main::counted(NULL), mainProxy));
  }
};

class C : public CBase_C {
  Puts o;

public:
  C() : o(CkCallback(CkIndex_C::doPut(NULL), thisProxy)) {
    localPuts[CkMyPe()] = &o;
    CkPersistentCountReplyHookForTest = hook;
    mainProxy.chareUp(CkMyPe(), thisProxy);
  }
  void take(int i, int piece, CkTarget tg) { o.take(i, piece, tg); }
  void go(int r) { o.go(r); }
  void doPut(CkDataMsg* m) {
    const int key = (int)CkGetRefNum(m);
    delete m;
    o.doPut(key);
  }
  void count() { mainProxy.chareCounts(o.values()); }
};

// -element: the origin, element p on PE p, not migratable
class R : public CBase_R {
  Puts o;

public:
  R() : o(CkCallback(CkIndex_R::doPut(NULL), thisProxy[thisIndex])) {
    setMigratable(false);
    localPuts[CkMyPe()] = &o;
    CkPersistentCountReplyHookForTest = hook;
  }
  R(CkMigrateMessage* m) : CBase_R(m), o(CkCallback()) {}
  void take(int i, int piece, CkTarget tg) { o.take(i, piece, tg); }
  void go(int r) { o.go(r); }
  void doPut(CkDataMsg* m) {
    const int key = (int)CkGetRefNum(m);
    delete m;
    o.doPut(key);
  }
  void count() {
    const std::vector<unsigned long long> v = o.values();
    contribute(v.size() * sizeof(v[0]), v.data(), CkReduction::sum_ulong_long,
               CkCallback(CkIndex_Main::counted(NULL), mainProxy));
  }
};

class A : public CBase_A {
  std::vector<char> buf;
  CkRegion reg;
  CkCounter c;
  std::vector<CProxy_C> cs;
  CkTarget kept[2];  // -late: sent from ResumeFromSync
  int fromPe = -1, stepR = 0;

  void send(int b, int piece, const CkTarget& t) {
    if (chares) cs[b].take(thisIndex, piece, t);
    else if (elements) rProxy[b].take(thisIndex, piece, t);
    else gProxy[b].take(thisIndex, piece, t);
  }

public:
  A(const std::vector<CProxy_C>& cs_) : cs(cs_) {
    usesAtSync = true;
    buf.assign((size_t)pieces() * bytes, 0);
    reg = CkRegion(buf.data(), buf.size());
    for (int p = 0; p < pieces(); p++) reg.addPiece((size_t)p * bytes, bytes);
    c = CkCounter(pieces(), CkCallback(CkIndex_A::act(NULL), thisProxy[thisIndex]));
    const int b = branchOf(thisIndex);
    for (int p = 0; p < pieces(); p++) {
      CkTarget t = chares     ? reg.target(p, c, CkOrigin(cs[b]))
                   : elements ? reg.target(p, c, CkOrigin(rProxy[b]))
                              : reg.target(p, c, CkOrigin(gProxy[b]));
      if (late) kept[p] = t;
      else send(b, p, t);
    }
    if (late) {
      fromPe = CkMyPe();
      AtSync();
    }
  }
  A(CkMigrateMessage* m) : CBase_A(m) {}
  void pup(PUP::er& p) override {
    p | buf;
    p | reg;
    p | c;
    p | cs;
    p | kept[0];
    p | kept[1];
    p | fromPe;
    p | stepR;
    if (p.isUnpacking()) reg.reopen(buf.data());
  }
  void act(CkDataMsg* m) {
    const int r = (int)CkGetRefNum(m);
    delete m;
    for (size_t k = 0; k < buf.size(); k++)
      if ((unsigned char)buf[k] != pat(thisIndex, r, k))
        CkAbort("region_ready: owner %d, round %d: byte %zu is %d, expected %d\n", thisIndex, r, k,
                (unsigned char)buf[k], pat(thisIndex, r, k));
    c.rearm(pieces());
    mainProxy.actionDone(thisIndex, r);
  }
  // a step round: called once every origin has started it
  void stepSync(int r) {
    fromPe = CkMyPe();
    stepR = r;
    AtSync();
  }
  void ResumeFromSync() override {
    if (late && stepR == 0) {
      const int b = branchOf(thisIndex);
      for (int p = 0; p < pieces(); p++) send(b, p, kept[p]);
    }
    mainProxy.resumed(thisIndex, stepR, fromPe, CkMyPe());
  }
};

#include "region_ready.def.h"
