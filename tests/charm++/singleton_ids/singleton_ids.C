// Singleton chares by object id (doc/internals/object-ids.md, section 8).
//
// Phases, each ended by quiescence, after which no PE's table may have an
// entry left:
//  0 messages sent before the chares are placed, from the creator and, with
//    the ids ckNew returned, from every PE;
//  1 chares that delete themselves in the constructor, so that the death
//    notice can reach the home before the location notice (counted);
//  2 a PE that is neither the home nor the chare's learns where it is: one
//    forward by the home, then none;
//  3 chares created with a null CkChareID*, addressed by their own proxies;
//  4 many short-lived chares: the table stays small;
//  5 queens search: an unknown number of answers from children to parents;
//  6 the same, where the root terminates the tree after a few answers, before
//    most of it exists.
//
//   ./singleton_ids +pN [-churn <batches>]
//   ./singleton_ids +pN -late [-own]     a message to a deleted chare: must
//                                        abort ("no longer exists")
#include "singleton_ids.decl.h"
#include "cksingleton.h"
#include <cstdlib>
#include <cstring>
#include <vector>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_Mgr mgr;

static const int kTargets = 40, kHits = 5, kRounds = 50, kBatch = 1000;
static const int kQueens = 7, kSolutions = 40, kEnough = 3;

static CmiUInt8 idOfHandle(const CkChareID &c) { return CkSingletonId(c.objPtr); }

class Main : public CBase_Main {
  int phase = -1, churn = 20, batch = 0;
  int answers = 0, owns = 0;
  bool late = false, own = false, isInPlace = false;
  CProxy_Target target, ownHandle;

 public:
  Main(CkArgMsg *m) {
    for (int i = 1; i < m->argc; i++) {
      if (!strcmp(m->argv[i], "-churn") && i + 1 < m->argc) churn = atoi(m->argv[++i]);
      else if (!strcmp(m->argv[i], "-late")) late = true;
      else if (!strcmp(m->argv[i], "-own")) own = true;
    }
    delete m;
    mainProxy = thisProxy;
    mgr = CProxy_Mgr::ckNew();
    if (late) {
      target = CProxy_Target::ckNew(1, CkNumPes() - 1);
      phase = 100;
      target.hit(0);  // its last
    }
    CkStartQD(CkCallback(CkIndex_Main::next(), thisProxy));
  }

  void next() {
    if (phase == 100) {
      (own ? ownHandle : target).hit(0);
      CkStartQD(CkCallback(CkIndex_Main::next(), thisProxy));
      return;
    }
    mgr.check(phase);
  }

  void checked(CkReductionMsg *m) {
    const long *v = (const long *)m->getData();
    if (v[0] != 0) CkAbort("singleton_ids: phase %d left %ld table entries\n", phase, v[0]);
    if (phase == 0) CkPrintf("phase 0: %d chares got every message sent before they were placed\n", kTargets);
    if (phase == 1) CkPrintf("phase 1: %ld death notices came before the location notice\n", v[1]);
    if (phase == 3 && owns != CkNumPes() * kTargets) CkAbort("singleton_ids: %d of %d chares reported\n", owns, CkNumPes() * kTargets);
    if (phase == 3) CkPrintf("phase 3: %d chares without an id at the creator\n", owns);
    if (phase == 4 && ++batch < churn) phase--;
    else if (phase == 4) CkPrintf("phase 4: %d chares on each PE, the table shrinks to %ld slots\n", churn * kBatch, v[2]);
    if (phase == 4 && v[2] > 16 * kBatch * CkNumPes()) CkAbort("singleton_ids: a table grew to %ld slots\n", v[2]);
    if (phase == 5 && answers != kSolutions) CkAbort("singleton_ids: %d solutions, not %d\n", answers, kSolutions);
    if (phase == 5) CkPrintf("phase 5: %d answers\n", answers);
    if (phase == 6 && answers < kEnough) CkAbort("singleton_ids: %d answers\n", answers);
    if (phase == 6) CkPrintf("phase 6: tree terminated after %d answers\n", answers);
    delete m;
    run(++phase);
  }

  void run(int ph) {
    const int P = CkNumPes();
    switch (ph) {
      case 0: {
        std::vector<CProxy_Target> v;
        for (int i = 0; i < kTargets; i++) {
          const int expect = kHits * (1 + P);
          v.push_back(i % 2 ? CProxy_Target::ckNew(expect) : CProxy_Target::ckNew(expect, (i / 2) % P));
          for (int k = 0; k < kHits; k++) v[i].hit(-1);
        }
        mgr.sendAll(v, kHits);
        // Two handles of one chare are one callback target; two chares are two.
        CkCallback a(CkIndex_Target::die(), v[0]), b(CkIndex_Target::die(), v[0]), c(CkIndex_Target::die(), v[1]);
        if (!(a == b) || a == c) CkAbort("singleton_ids: callback equality\n");
        break;
      }
      case 1:
        for (int i = 0; i < kTargets; i++)
          for (int pe = 0; pe < P; pe++) CProxy_Brief::ckNew(2, pe);
        break;
      case 2:
        if (P < 3) {
          CkPrintf("phase 2: skipped, it needs 3 PEs\n");
          break;
        }
        target = CProxy_Target::ckNew(-1, 1);
        target.hit(-2);  // answers with inPlace
        return CkStartQD(CkCallback(CkIndex_Main::inPlace(), thisProxy));
      case 3: mgr.makeOwn(kTargets); break;
      case 4: mgr.spawn(kBatch); break;
      case 5: case 6:
        answers = 0;
        CProxy_Node::ckNew(thishandle, true, std::vector<int>(), ph == 5 ? kQueens : kQueens + 1);
        break;
      default:
        CkPrintf("singleton_ids: PASS\n");
        CkExit();
        return;
    }
    CkStartQD(CkCallback(CkIndex_Main::next(), thisProxy));
  }

  long forwards = 0;
  void inPlace() {
    forwards = CkpvAccess(_singletons).homeForwards;
    mgr[2].ping(target, kRounds);
  }
  void learned() {
    const long n = CkpvAccess(_singletons).homeForwards - forwards;
    if (n != 1) CkAbort("singleton_ids: the home forwarded %ld of %d messages, not 1\n", n, kRounds);
    CkPrintf("phase 2: the home forwarded %ld of %d messages from a third PE\n", n, kRounds);
    target.die();
    CkStartQD(CkCallback(CkIndex_Main::next(), thisProxy));
  }

  void idOf(CProxy_Target p, int pe) {
    if (!late) return;
    if (idOfHandle(p) != idOfHandle(target)) CkAbort("singleton_ids: the chare's own id differs from ckNew's\n");
    ownHandle = p;
  }
  void ownId(CProxy_Own p, int pe) {
    owns++;
    p.bye();
  }
  void answer(int n) { answers += n; }
};

class Mgr : public CBase_Mgr {
  CProxy_Target target;
  int left = 0;

 public:
  Mgr() {}
  void sendAll(std::vector<CProxy_Target> v, int n) {
    for (int k = 0; k < n; k++)
      for (CProxy_Target &t : v) t.hit(CkMyPe());
  }
  void makeOwn(int n) {
    for (int i = 0; i < n; i++) CProxy_Own::ckNew((CkChareID *)nullptr, (CkMyPe() + i) % CkNumPes());
  }
  void ping(CProxy_Target p, int rounds) {
    target = p;
    left = rounds;
    target.pingBack(CkMyPe());
  }
  void pong() {
    if (--left > 0) target.pingBack(CkMyPe());
    else mainProxy.learned();
  }
  void spawn(int n) {
    for (int i = 0; i < n; i++) CProxy_Brief::ckNew(0);
  }
  void check(int phase) {
    long v[3] = {(long)CkSingletonEntries(), (long)CkpvAccess(_singletons).deathsFirst,
                 (long)CkpvAccess(_singletons).table.capacity()};
    contribute(sizeof(v), v, CkReduction::max_long, CkCallback(CkIndex_Main::checked(NULL), mainProxy));
  }
};

class Target : public CBase_Target {
  int left;

 public:
  Target(int expect) : left(expect) {
    if (expect == 1) mainProxy.idOf(thisProxy, CkMyPe());
  }
  void hit(int) {
    if (--left == 0) delete this;
  }
  void pingBack(int from) { mgr[from].pong(); }
  void die() { delete this; }
};

class Brief : public CBase_Brief {
 public:
  Brief(int depth) {
    if (depth > 0) CProxy_Brief::ckNew(depth - 1, (CkMyPe() + 1) % CkNumPes());
    delete this;
  }
};

class Own : public CBase_Own {
 public:
  Own() { mainProxy.ownId(thisProxy, CkMyPe()); }
  void bye() { delete this; }
};

// A node passes every answer on as it comes, says when no more will come, and
// lives until its parent has terminated it, its children are gone and it has
// every message they sent (in any order), so none reaches a deleted chare.
class Node : public CBase_Node {
  CkChareID parent;
  bool root;
  int n, seen = 0, unfinished = 0, alive = 0;
  int sent = 0, due = 0;  // messages to the parent; from children, still to come
  bool ending = false, expanding = false;
  std::vector<int> board;
  CkEntryOptions opts;
  std::vector<CProxy_Node> kids;

  void sayFinished() {
    if (root) {
      terminate();
      return;
    }
    sent++;
    CProxy_Node(parent).finished(&opts);
  }
  void leave() {
    if (!ending || expanding || alive > 0 || due != 0) return;
    if (!root) CProxy_Node(parent).gone(sent, &opts);
    delete this;
  }

 public:
  Node(CkChareID p, bool isRoot, std::vector<int> b, int size) : parent(p), root(isRoot), n(size) {
    // Depth first: answers and terminate() come while most of the tree does not exist.
    opts.setQueueing(CK_QUEUEING_LIFO);
    if ((int)b.size() == n) {
      sent++;
      CProxy_Node(parent).answer(1, &opts);
      sayFinished();
      return;
    }
    board = b;
    expanding = true;
    CProxy_Node(thishandle).expand(&opts);
  }
  void expand() {
    expanding = false;
    if (ending) {
      leave();
      return;
    }
    const std::vector<int> &b = board;
    for (int c = 0; c < n; c++) {
      bool ok = true;
      for (int r = 0; r < (int)b.size(); r++)
        ok = ok && b[r] != c && abs(b[r] - c) != (int)b.size() - r;
      if (!ok) continue;
      std::vector<int> next(b);
      next.push_back(c);
      kids.push_back(CProxy_Node::ckNew(thishandle, false, next, n, CK_PE_ANY, &opts));
    }
    unfinished = alive = kids.size();
    if (alive == 0) sayFinished();
  }
  void answer(int k) {
    due--;
    if (!root) {
      sent++;
      CProxy_Node(parent).answer(k, &opts);
      leave();
      return;
    }
    mainProxy.answer(k);
    if (++seen == kEnough && n > kQueens) terminate();
    else leave();
  }
  void finished() {
    due--;
    if (--unfinished == 0 && !ending) sayFinished();
    else leave();
  }
  void terminate() {
    if (ending) return;
    ending = true;
    for (CProxy_Node &k : kids) k.terminate(&opts);
    leave();
  }
  void gone(int k) {
    alive--;
    due += k;
    leave();
  }
};

#include "singleton_ids.def.h"
