/* region_ready: a group branch, which a load-balancing step does not stop,
 * puts into array owners in every round, guarded by CkTarget::whenReady,
 * across steps that migrate the owners (doc/internals/persistent-family.md,
 * Step holds, contributions in flight; Kale's decision Q60).
 *
 * Usage: region_ready [-r R] [-step K] [-bytes B]
 *
 * 2 x P owners (at least 4), element i on PE i % P, each with a region of
 * its own memory of B bytes (default 1 MB) and a counter of 1, whose target
 * is held by the branch of G on PE (i + P / 2) % P (in the other process
 * with two processes). In round r each branch puts B bytes into each of its
 * owners once whenReady says the target is ready; each owner's action checks
 * the bytes and re-arms. After the action of every K-th round (default 3)
 * the owner calls AtSync, and the next round starts as soon as every action
 * of this one has run, so the group's puts of that round are issued during
 * the step. Run with +balancer RotateLB, which migrates every owner at every
 * step (checked).
 *
 * The owner's migration asks each branch for its counts; once a branch has
 * answered, a test hook (CkPersistentCountReplyHookForTest) checks that a
 * target of the branch is not ready, and the reply comes once per owner
 * migration (checked). Each put checks ready() again, since a count request
 * can come between whenReady's callback and its message.
 * A 60 s watchdog aborts.
 */
#include "region_ready.decl.h"
#include "ckpersistent-impl.h"  // CkPersistentCountReplyHookForTest
#include <cstring>
#include <map>
#include <vector>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_G gProxy;
/*readonly*/ CProxy_A aProxy;
/*readonly*/ int nElts;
/*readonly*/ int rounds;
/*readonly*/ int stepEvery;
/*readonly*/ int bytes;

static inline unsigned char pat(int i, int r, size_t k) { return (unsigned char)(i * 37 + r * 11 + k * 7 + 1); }
static inline int branchOf(int i) { return (i + CkNumPes() / 2) % CkNumPes(); }
static inline bool stepAfter(int r) { return r % stepEvery == 0 && r < rounds; }

static void watchdog(void*, double) {
  fflush(stdout);
  CkAbort("region_ready: did not finish in 60 s\n");
}

class Main : public CBase_Main {
  int readyN = 0, round = 0, acted = 0, pending = 0, stepRound = 0, moves = 0;
  bool finished = false;

public:
  Main(CkArgMsg* m) {
    rounds = 10;
    stepEvery = 3;
    bytes = 1 << 20;
    for (int a = 1; a < m->argc; a++) {
      if (!strcmp(m->argv[a], "-r") && a + 1 < m->argc) rounds = atoi(m->argv[++a]);
      else if (!strcmp(m->argv[a], "-step") && a + 1 < m->argc) stepEvery = atoi(m->argv[++a]);
      else if (!strcmp(m->argv[a], "-bytes") && a + 1 < m->argc) bytes = atoi(m->argv[++a]);
    }
    delete m;
    const int P = CkNumPes();
    nElts = 2 * P < 4 ? 4 : 2 * P;
    CkPrintf("region_ready: %d owners, %d rounds, a step after every %d, %d PEs, %d processes\n", nElts, rounds,
             stepEvery, P, CkNumNodes());
    mainProxy = thisProxy;
    gProxy = CProxy_G::ckNew();
    aProxy = CProxy_A::ckNew();
    for (int i = 0; i < nElts; i++) aProxy[i].insert(i % P);
    aProxy.doneInserting();
    CcdCallFnAfter(watchdog, nullptr, 60000.0);
  }
  void ready() {
    if (++readyN == nElts) start(1);
  }
  void start(int r) {
    round = r;
    acted = 0;
    gProxy.go(r);
  }
  // The next round starts once this one's actions have run, so the round
  // after a step's is issued during the step; the round after that waits
  // for the step's resumes.
  void maybeNext() {
    if (acted < nElts) return;
    if (round == rounds) {
      if (pending == 0 && !finished) {
        finished = true;
        gProxy.count();
      }
      return;
    }
    if (pending > 0 && round > stepRound) return;
    if (stepAfter(round)) {
      stepRound = round;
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
      CkAbort("region_ready: owner %d resumed from the step after round %d, expected %d\n", i, r, stepRound);
    if (CkNumPes() > 1 && pe == fromPe) CkAbort("region_ready: owner %d stayed on PE %d\n", i, pe);
    if (pe != fromPe) moves++;
    pending--;
    maybeNext();
  }
  void counted(CkReductionMsg* m) {
    const unsigned long long* c = (const unsigned long long*)m->getData();
    CkPrintf("region_ready: %d migrations; %llu count replies, %llu found a target not ready; %llu puts waited "
             "for whenReady\n",
             moves, c[0], c[1], c[2]);
    if (c[0] != (unsigned long long)moves)
      CkAbort("region_ready: %llu count replies for %d owner migrations\n", c[0], moves);
    if (c[1] != c[0]) CkAbort("region_ready: %llu of %llu count replies found no target not ready\n", c[1], c[0]);
    const int steps = (rounds - 1) / stepEvery;
    if (CkNumPes() > 1 && moves != steps * nElts)
      CkAbort("region_ready: %d migrations, expected %d\n", moves, steps * nElts);
    delete m;
    CkPrintf("region_ready passed\n");
    CkExit();
  }
};

class G : public CBase_G {
  std::map<int, CkTarget> t;
  std::map<int, std::vector<char>> src;  // a put's source, kept until the next round
  int round = 0;
  unsigned long long replies = 0, notReady = 0, waited = 0;

  static void hook(const CkObjId& origin) {
    if (origin.kind != CkObjId::GroupBranch) return;
    gProxy.ckLocalBranch()->replied();
  }

public:
  G() { CkPersistentCountReplyHookForTest = hook; }
  // the branch has answered an owner's count request: that owner's target
  // is not ready until its access update
  void replied() {
    replies++;
    for (auto& kv : t)
      if (!kv.second.ready()) {
        notReady++;
        return;
      }
  }
  void take(int i, CkTarget tg) {
    t[i] = tg;
    src[i].assign(bytes, 0);
    mainProxy.ready();
  }
  void go(int r) {
    round = r;
    for (auto& kv : t) {
      if (!kv.second.ready()) waited++;
      CkCallback cb(CkIndex_G::doPut(NULL), thisProxy[CkMyPe()]);
      cb.setRefnum(kv.first);
      kv.second.whenReady(cb);
    }
  }
  void doPut(CkDataMsg* m) {
    const int i = (int)CkGetRefNum(m);
    delete m;
    CkTarget& tg = t.at(i);
    if (!tg.ready()) {  // a count request came after whenReady sent the callback
      waited++;
      CkCallback cb(CkIndex_G::doPut(NULL), thisProxy[CkMyPe()]);
      cb.setRefnum(i);
      tg.whenReady(cb);
      return;
    }
    std::vector<char>& s = src[i];
    for (size_t k = 0; k < s.size(); k++) s[k] = (char)pat(i, round, k);
    CkPut(tg, s.data(), s.size());
  }
  void count() {
    unsigned long long v[3] = {replies, notReady, waited};
    contribute(sizeof(v), v, CkReduction::sum_ulong_long, CkCallback(CkIndex_Main::counted(NULL), mainProxy));
  }
};

class A : public CBase_A {
  std::vector<char> buf;
  CkRegion reg;
  CkCounter c;
  int fromPe = -1, stepR = 0;

public:
  A() {
    usesAtSync = true;
    buf.assign(bytes, 0);
    reg = CkRegion(buf.data(), buf.size());
    c = CkCounter(1, CkCallback(CkIndex_A::act(NULL), thisProxy[thisIndex]));
    const int b = branchOf(thisIndex);
    gProxy[b].take(thisIndex, reg.target(c, CkOrigin(gProxy[b])));
  }
  A(CkMigrateMessage* m) : CBase_A(m) {}
  void pup(PUP::er& p) override {
    p | buf;
    p | reg;
    p | c;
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
    c.rearm(1);
    mainProxy.actionDone(thisIndex, r);
    if (stepAfter(r)) {
      fromPe = CkMyPe();
      stepR = r;
      AtSync();
    }
  }
  void ResumeFromSync() override { mainProxy.resumed(thisIndex, stepR, fromPe, CkMyPe()); }
};

#include "region_ready.def.h"
