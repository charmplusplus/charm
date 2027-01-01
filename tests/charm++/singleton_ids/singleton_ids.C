// Singleton chares by object id (doc/internals/object-ids.md, section 8).
//
// Phases, each ended by quiescence, after which no PE's table may have an
// entry left and no home may still wait for a location or a death notice:
//  0 messages sent before the chares are placed, from the creator and, with
//    the ids ckNew returned, from every PE;
//  1 a death notice handled before the location notice, and chares that delete
//    themselves in the constructor, where that can happen (counted);
//  2 a PE that is neither the home nor the chare's learns where it is: a burst
//    of messages through the home causes one location notice, and none goes
//    through the home after it;
//  3 chares created with a null CkChareID*, addressed by their own proxies;
//  4 many short-lived chares: the table shrinks to its smallest size;
//  5 queens search: an unknown number of answers from children to parents;
//  6 the same, where the root terminates the tree after a few answers, before
//    most of it exists;
//  7 a chare whose class has another base before Chare, and which copies
//    itself by value, is addressable until it is deleted, and then gone;
//  8 a zero-copy message through a home that is neither the sender's PE nor
//    the chare's;
//  9 the location cache: which messages ask the home;
// 10 a chare that inherits from two chares, where the constructor of the first
//    runs another chare's: one id, and one deletion.
//
//   ./singleton_ids +pN [-churn <batches>]
//   ./singleton_ids +pN -late [-own]     a message to a deleted chare: must
//                                        abort ("no longer exists")
//   ./singleton_ids +pN -late -mixed     the same for phase 7's class
//   ./singleton_ids +pN -deadheld        a death notice while the home still holds
//                                        a message for the chare: the same abort
//   ./singleton_ids +pN -depgone         creates a chare that depends on a group
//                                        that was destroyed: must abort (P87)
//   ./singleton_ids +pN -badhandle <pe>  a send through a handle without an id
//                                        that names this PE: must abort
#include "singleton_ids.decl.h"
#include "ckcheckpoint.h"
#include "cklocrec.h"
#include "cksingleton.h"
#include <cstdlib>
#include <cstring>
#include <vector>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_Mgr mgr;

static const int kTargets = 40, kHits = 5, kRounds = 50, kBurst = 20, kBatch = 1000;
static const int kQueens = 7, kSolutions = 40, kEnough = 3;

static CmiUInt8 idOfHandle(const CkChareID &c) { return CkSingletonId(c.objPtr); }

// A notice about the chare id, from this PE to itself.
static envelope *notice(int type, CmiUInt8 id) {
  envelope *e = UsrToEnv(_allocMsg(type, 0));
  e->setVidPtr((void *)(uintptr_t)id);
  e->setNoticePe(CkMyPe());
  e->setSrcPe(CkMyPe());
  return e;
}

class Main : public CBase_Main {
  int phase = -1, churn = 20, batch = 0;
  int answers = 0, owns = 0;
  bool late = false, own = false, mixed = false, sentLate = false, depGone = false;
  CProxy_Dep dep;
  CProxy_Target target, ownHandle;
  CProxy_Mixed mixedChare;
  CProxy_Both both;
  int parts = 0;  // of a phase's two checks

  void checkedPart() {
    if (++parts < 2) return;
    parts = 0;
    run(++phase);
  }

 public:
  Main(CkArgMsg *m) {
    for (int i = 1; i < m->argc; i++) {
      if (!strcmp(m->argv[i], "-churn") && i + 1 < m->argc) churn = atoi(m->argv[++i]);
      else if (!strcmp(m->argv[i], "-late")) late = true;
      else if (!strcmp(m->argv[i], "-own")) own = true;
      else if (!strcmp(m->argv[i], "-mixed")) mixed = true;
      else if (!strcmp(m->argv[i], "-depgone")) depGone = true;
      else if (!strcmp(m->argv[i], "-deadheld")) {
        const CmiUInt8 id = CkSingletonReserve();
        CkChareID c;
        c.onPE = -(CkMyPe() + 1);
        c.objPtr = (void *)(uintptr_t)id;
        CProxy_Target(c).hit(0);
        CkMigrationStarted();
        CkSingletonDeathNotice(notice(DeleteVidMsg, id));
        CkAbort("singleton_ids: a message held for a dead chare was dropped\n");
      }
      else if (!strcmp(m->argv[i], "-badhandle") && i + 1 < m->argc) {
        CkChareID c;
        c.onPE = atoi(m->argv[++i]);
        c.objPtr = (void *)3;  // as an older checkpoint's: a table index
        phase = 100;
        sentLate = true;
        CProxy_Target(c).hit(0);
      }
    }
    delete m;
    mainProxy = thisProxy;
    mgr = CProxy_Mgr::ckNew();
    if (late) {
      phase = 100;
      if (mixed) {
        mixedChare = CProxy_Mixed::ckNew(CkNumPes() - 1);
        mixedChare.die();
      } else {
        target = CProxy_Target::ckNew(1, CkNumPes() - 1);
        target.hit(0);  // its last
      }
    }
    if (depGone) {
      phase = 100;
      sentLate = true;
      dep = CProxy_Dep::ckNew();
    }
    CkStartQD(CkCallback(depGone ? CkIndex_Main::destroyDep() : CkIndex_Main::next(), thisProxy));
  }

  void destroyDep() {
    dep.die();
    CkStartQD(CkCallback(CkIndex_Main::createWithDep(), thisProxy));
  }
  void createWithDep() {
    CkEntryOptions opts;
    opts.setGroupDepID(dep.ckGetGroupID());
    CProxy_Target::ckNew(1, CkNumPes() - 1, &opts);
    CkStartQD(CkCallback(CkIndex_Main::next(), thisProxy));
  }

  void next() {
    if (phase == 100) {
      if (sentLate) CkAbort("singleton_ids: a message that must abort was dropped or delivered\n");
      sentLate = true;
      if (mixed) mixedChare.copy(CkCallback(CkIndex_Mixed::die(), mixedChare));
      else (own ? ownHandle : target).hit(0);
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
    if (phase == 4 && v[2] != 1L << ck::singleton::Table::MIN_LOG2)
      CkAbort("singleton_ids: an empty table has %ld slots\n", v[2]);
    if (phase == 5 && answers != kSolutions) CkAbort("singleton_ids: %d solutions, not %d\n", answers, kSolutions);
    if (phase == 5) CkPrintf("phase 5: %d answers\n", answers);
    if (phase == 6 && answers < kEnough) CkAbort("singleton_ids: %d answers\n", answers);
    if (phase == 6) CkPrintf("phase 6: tree terminated after %d answers\n", answers);
    delete m;
    checkedPart();
  }
  void counted(CkReductionMsg *m) {
    const long long *c = (const long long *)m->getData();
    if (c[0] != c[1] || (phase >= 0 && c[0] == 0))
      CkAbort("singleton_ids: phase %d: homes waited for %lld locations and deaths, and got %lld\n",
              phase, c[0], c[1]);
    delete m;
    checkedPart();
  }

  void run(int ph) {
    const int P = CkNumPes();
    switch (ph) {
      case 0: {
        std::vector<CProxy_Target> v;
        const CmiUInt8 holds = CkpvAccess(_singletons).holds;
        for (int i = 0; i < kTargets; i++) {
          const int expect = kHits * (1 + P);
          v.push_back(i % 2 ? CProxy_Target::ckNew(expect) : CProxy_Target::ckNew(expect, (i / 2) % P));
          for (int k = 0; k < kHits; k++) v[i].hit(-1);
        }
        // Held when they are sent, so that no later message can overtake them.
        if (CkpvAccess(_singletons).holds - holds != kTargets * kHits)
          CkAbort("singleton_ids: the creator did not hold its messages\n");
        mgr.sendAll(v, kHits);
        // Two handles of one chare are one callback target; two chares are two.
        CkCallback a(CkIndex_Target::die(), v[0]), b(CkIndex_Target::die(), v[0]), c(CkIndex_Target::die(), v[1]);
        if (!(a == b) || a == c) CkAbort("singleton_ids: callback equality\n");
        break;
      }
      case 1:
        deathFirst();
        for (int i = 0; i < kTargets; i++)
          for (int pe = 0; pe < P; pe++) CProxy_Brief::ckNew(2, pe);
        break;
      case 2:
        if (P < 3) {
          CkPrintf("phase 2: skipped, it needs 3 PEs\n");
          break;
        }
        target = CProxy_Target::ckNew(-1, 1);
        return CkStartQD(CkCallback(CkIndex_Main::inPlace(), thisProxy));
      case 3: mgr.makeOwn(kTargets); break;
      case 4: mgr.spawn(kBatch); break;
      case 5: case 6:
        answers = 0;
        CProxy_Node::ckNew(thishandle, true, std::vector<int>(), ph == 5 ? kQueens : kQueens + 1);
        break;
      case 7:
        mixedChare = CProxy_Mixed::ckNew(P - 1);
        mixedChare.copy(CkCallback(CkIndex_Mixed::die(), mixedChare));
        return CkStartQD(CkCallback(CkIndex_Main::mixedCreated(), thisProxy));
      case 8: mgr[P - 1].sendZc(CProxy_Zc::ckNew(P > 1 ? 1 : 0)); break;
      case 9:
        if (P > 1) mgr[P - 1].cacheSlots();
        else CkPrintf("phase 9: skipped, it needs 2 PEs\n");
        break;
      case 10:
        both = CProxy_Both::ckNew(P - 1);
        return CkStartQD(CkCallback(CkIndex_Main::bothCreated(), thisProxy));
      default:
        CkPrintf("singleton_ids: PASS\n");
        CkExit();
        return;
    }
    CkStartQD(CkCallback(CkIndex_Main::next(), thisProxy));
  }

  // PE 0 is the home of an id whose death notice arrives first. The table is empty.
  void deathFirst() {
    const CmiUInt8 id = CkSingletonReserve();
    envelope *death = notice(DeleteVidMsg, id), *location = notice(FillVidMsg, id);
    const CmiUInt8 first = CkpvAccess(_singletons).deathsFirst;
    CkMigrationStarted();  // as the sender of a death notice counts it
    CkSingletonDeathNotice(death);
    CkSingletonLocationNotice(location);
    if (CkpvAccess(_singletons).deathsFirst != first + 1)
      CkAbort("singleton_ids: the late location notice was not counted\n");
    if (CkLocalSingletons() != 0) CkAbort("singleton_ids: the home kept a dead chare\n");
    CmiFree(death);
    CmiFree(location);
  }

  long forwards = 0;
  long forwarded() const { return CkpvAccess(_singletons).homeForwards - forwards; }
  void inPlace() {
    forwards = CkpvAccess(_singletons).homeForwards;
    mgr[2].burst(target, kBurst);
    CkStartQD(CkCallback(CkIndex_Main::burstDone(), thisProxy));
  }
  void burstDone() {
    if (forwarded() != kBurst) CkAbort("singleton_ids: the home forwarded %ld of the first %d messages\n", forwarded(), kBurst);
    mgr[2].ping(target, kRounds);
  }
  void learned(int notices) {
    if (notices != 1) CkAbort("singleton_ids: %d location notices for a burst, not 1\n", notices);
    if (forwarded() != kBurst) CkAbort("singleton_ids: the home still forwards after its notice\n");
    CkPrintf("phase 2: one location notice for a burst of %d from a third PE; %d later messages went directly\n", kBurst, kRounds);
    target.die();
    CkStartQD(CkCallback(CkIndex_Main::next(), thisProxy));
  }

  void mixedCreated() {
    mixedChare.die();
    CkStartQD(CkCallback(CkIndex_Main::next(), thisProxy));
  }

  void bothCreated() {
    both.die();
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
  CmiUInt8 repairs = 0;
  std::vector<double> zc;

 public:
  Mgr() {}
  void sendAll(std::vector<CProxy_Target> v, int n) {
    for (int k = 0; k < n; k++)
      for (CProxy_Target &t : v) t.hit(CkMyPe());
  }
  void makeOwn(int n) {
    for (int i = 0; i < n; i++) CProxy_Own::ckNew((CkChareID *)nullptr, (CkMyPe() + i) % CkNumPes());
  }
  void burst(CProxy_Target p, int n) {
    repairs = CkpvAccess(_singletons).repairs;
    for (int i = 0; i < n; i++) p.hit(CkMyPe());
  }
  void sendZc(CProxy_Zc p) {
    zc.resize(5000);
    for (size_t i = 0; i < zc.size(); i++) zc[i] = 3.0 * i;
    p.take(zc.size(), CkSendBuffer(zc.data()));
  }
  void ping(CProxy_Target p, int rounds) {
    target = p;
    left = rounds;
    target.pingBack(CkMyPe());
  }
  void pong() {
    if (--left > 0) target.pingBack(CkMyPe());
    else mainProxy.learned(CkpvAccess(_singletons).repairs - repairs);
  }
  void spawn(int n) {
    for (int i = 0; i < n; i++) CProxy_Brief::ckNew(0);
  }
  // Looks up made-up ids whose home is PE 0, and sends nothing. Consecutive
  // serials take consecutive slots of the 1024.
  void cacheSlots() {
    std::vector<ck::singleton::PeState::CacheSlot> &cache = CkpvAccess(_singletons).cache, saved;
    saved.swap(cache);
    auto id = [](int i) { return ck::ObjID::singleton(0, (1 << 20) + i).getID(); };
    auto asks = [&](int from, int to) {
      int n = 0;
      for (int i = from; i < to; i++) {
        bool ask = false;
        CkSingletonDest(id(i), -1, &ask);
        n += ask;
      }
      return n;
    };
    auto want = [](long got, long is, const char *what) {
      if (got != is) CkAbort("singleton_ids: location cache: %s: %ld, not %ld\n", what, got, is);
    };
    want(asks(0, 1024), 1024, "first messages that ask");
    want(asks(0, 1024), 0, "second messages that ask");
    envelope *e = UsrToEnv(_allocMsg(FillVidMsg, 0));
    e->setVidPtr((void *)(uintptr_t)id(1000));
    e->setNoticePe(-(1 + 1));  // the home's answer: PE 1
    e->setSrcPe(0);
    CkSingletonLocationNotice(e);
    CmiFree(e);
    want(asks(1024, 1280), 256, "messages that ask and displace others");
    bool ask = false;
    want(CkSingletonDest(id(1000), -1, &ask), 1, "location that stays");
    want(asks(0, 1024), 256, "displaced ids that ask again");
    want(cache.size(), 1024, "slots");
    if (CkNumPes() > 2) {  // the PE that a handle names comes first
      ask = false;
      want(CkSingletonDest(id(500000), 1, &ask), 1, "PE that the handle names");
      want(ask, 0, "messages to the handle's PE that ask");
    }
    cache.swap(saved);
    CkPrintf("phase 9: the location cache keeps locations, and a displaced id asks again\n");
  }
  void check(int phase) {
    long v[3] = {CkLocalSingletons(), (long)CkpvAccess(_singletons).deathsFirst,
                 (long)CkpvAccess(_singletons).table.capacity()};
    contribute(sizeof(v), v, CkReduction::max_long, CkCallback(CkIndex_Main::checked(NULL), mainProxy));
    long long c[2];
    CkMigrationCounts(&c[0], &c[1]);
    contribute(sizeof(c), c, CkReduction::sum_long_long, CkCallback(CkIndex_Main::counted(NULL), mainProxy));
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

class Dep : public CBase_Dep {
 public:
  Dep() {}
  void die() { delete this; }
};

struct Extra {
  virtual ~Extra() {}
  virtual int extra() { return 17; }
};
class Mixed : public Extra, public CBase_Mixed {
 public:
  Mixed() {
    if ((void *)static_cast<Chare *>(this) == (void *)this) CkAbort("singleton_ids: Chare is the first base\n");
    if (idOfHandle(thishandle) == 0) CkAbort("singleton_ids: the chare has no id\n");
  }
  // die: made from the handle that ckNew returned
  void copy(CkCallback die) {
    if (!(die == CkCallback(CkIndex_Mixed::die(), thisProxy)))
      CkAbort("singleton_ids: callbacks from the two handles of a chare differ\n");
    { Chare byValue(*this); }  // has the same handle; its end is not the chare's
    if (CkSingletonLocal(idOfHandle(thishandle)) == nullptr)
      CkAbort("singleton_ids: destroying a copy of a chare removed the chare\n");
  }
  void die() { delete this; }
};

class Zc : public CBase_Zc {
 public:
  Zc() {}
  void take(int n, double *a) {
    for (int i = 0; i < n; i++)
      if (a[i] != 3.0 * i) CkAbort("singleton_ids: zero-copy element %d is %g\n", i, a[i]);
    CkPrintf("phase 8: %d doubles arrived\n", n);
    delete this;
  }
};

static bool innerRan = false;  // one Both in the run, with its Inner on the same PE
class Inner : public CBase_Inner {
 public:
  Inner() {
    innerRan = true;
    delete this;
  }
};
class First : public CBase_First {
 public:
  First() {
    CProxy_Inner::ckNew(CkMyPe());
    while (!innerRan) CsdSchedulePoll();
  }
  CmiUInt8 id() const { return idOfHandle(thishandle); }
};
class Second : public CBase_Second {
 public:
  Second() {}
  CmiUInt8 id() const { return idOfHandle(thishandle); }
};
class Both : public CBase_Both {
 public:
  Both() {
    if (First::id() == 0 || First::id() != Second::id()) CkAbort("singleton_ids: the two parents of a chare have different ids\n");
  }
  void die() {
    CkPrintf("phase 10: a chare with two parents has one id\n");
    delete this;
  }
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
