// Reductions on a PE that owes the current round nothing and has no local
// contribution to start it.
//
// Usage: ./reduction_while_inserting [rounds] [-kid | -created] [-busy]
//
// Default (any number of PEs; 2 or more to reach the case): a reduction whose
// first round is satisfied on a PE before doneInserting reaches it. Each
// round creates an empty array and inserts one element on every PE. PEs are
// paired (2k, 2k+1): X on PE 2k contributes to reduction 0 and migrates to PE
// 2k+1; Y on PE 2k+1 migrates to PE 2k and contributes there. An unpaired
// last PE holds Z, which contributes and stays. Main sends doneInserting only
// after every migration and contribution has happened, so PE 2k+1 is still
// inserting while it ends up holding X, which owes reduction 0 nothing, and
// no contribution of its own. Once doneInserting arrives, PE 2k+1 must
// complete reduction 0 by itself: nothing else will start it.
//
// Even rounds have X arrive before Y leaves, so PE 2k+1 never has zero
// elements. Odd rounds have Y leave first: PE 2k+1 is empty for a while and,
// with no active tree kids, tells its parent so. A second reduction over all
// elements then checks the counts after doneInserting.
//
// -kid (2 or more processes, 2 or more PEs in the last one; otherwise the
// default layout runs): the same sequence, with the site S, the first PE of
// the last process, an intermediate tree node whose kids are the other PEs of
// its process. Those kids get no element, so they report reduction 0 only
// when S sends them ReductionStarting. X on PE 0 contributes and migrates to
// S; Y on S migrates to PE 0 and contributes there.
//
// -created (2 or more processes, 2 or more PEs in the last one; otherwise the
// test prints a "skipped:" line): an element created on S stamped for the
// next round. Each round creates an array with A on PE 0 and W on K = S + 1,
// calls doneInserting, and runs reduction 0 over both, which cannot complete
// before doneInserting has reached every PE. Then A contributes to reduction
// 1 and inserts E on S. PE 0 is running reduction 1, so E is stamped for
// reduction 2: S, with no element of its own, now holds an element that owes
// reduction 1 nothing. After E's constructor has run, W migrates to PE 0 and
// contributes there; K, now empty, tells S so, and S must complete reduction
// 1 by itself. Reduction 2 then counts all three elements.
//
// -busy (with the default layout; needs +randomized_msgq to reach the case):
// before each round, the PEs that hold X, other than PE 0, spin for 50 ms, and
// Main creates the array only once they have started. So Y can migrate to such
// a PE before the array exists there; the location manager holds it until the
// array's constructor registers, and Y then contributes from ckJustMigrated,
// which needs the array's listeners (#4487). The array's map, HoldProbe,
// records on each PE when the array has been created there (populateInitial),
// so Y knows from ckJustMigrated whether it was held; the run aborts if no Y
// was held in any round. A user listener, Arrivals, aborts if an arrival
// comes before its ckBeginInserting, and counts arrivals in the element, which
// checks in ckJustMigrated that the listener saw each of its arrivals. Only
// rounds in which Y leaves first can hold it. 6 PEs held 7-12 Ys in 20 rounds;
// 4 PEs often held none (the run then aborts), 5 PEs held 12-19 in 40.
//
// A watchdog aborts if a step makes no progress for 30 s.

#include <set>

#include "reduction_while_inserting.decl.h"

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ bool busy;
/*readonly*/ CProxy_HoldProbe probe;

enum Role { X, Y, Z, NONE, INSERTED };

static bool kidMode = false;

// -busy: keeps a PE busy, so the messages that create the next array there
// queue up with the arriving Y (#4487).
class Spin : public CBase_Spin
{
public:
  Spin() {}
  void spin(double ms)
  {
    mainProxy.spinning();
    double end = CkWallTimer() + ms / 1000;
    while (CkWallTimer() < end) {}
  }
};
// -busy: the array map. Places elements as the default map does for 1D
// dynamic insertion, and records the arrays that populateInitial has run for
// on this PE, i.e. the arrays whose constructor has finished registering.
class HoldProbe : public CBase_HoldProbe
{
  std::set<int> created;

public:
  HoldProbe() {}
  int procNum(int, const CkArrayIndex& i) override { return i.data()[0] % CkNumPes(); }
  void populateInitial(int arrayHdl, CkArrayOptions& options, void* ctorMsg,
                       CkArray* mgr) override
  {
    created.insert(mgr->ckGetGroupID().idx);
    CkArrayMap::populateInitial(arrayHdl, options, ctorMsg, mgr);
  }
  bool isCreated(int arrayIdx) const { return created.count(arrayIdx) != 0; }
};

// -busy: a user listener. Aborts if an element arrives before this PE's
// ckBeginInserting, and counts arrivals in the element.
class Arrivals : public CkArrayListener
{
  bool begun = false;

public:
  Arrivals() : CkArrayListener(0) {}
  Arrivals(CkMigrateMessage* m) : CkArrayListener(m) {}
  PUPable_decl(Arrivals);
  void pup(PUP::er& p)
  {
    CkArrayListener::pup(p);
    p | begun;
  }
  void ckBeginInserting() { begun = true; }
  bool ckElementArriving(ArrayElement* elt);
};

static int siteOf() { return CkNodeFirst(CkNumNodes() - 1); }
static bool siteHasKids() { return CkNumNodes() >= 2 && CkNodeSize(CkNumNodes() - 1) >= 2; }

static Role roleOf(int pe)
{
  if (kidMode)
  {
    if (pe == 0) return X;
    if (pe == siteOf()) return Y;
    return CkNodeOf(pe) == CkNumNodes() - 1 ? NONE : Z;
  }
  if (pe % 2 == 1) return Y;
  return pe + 1 < CkNumPes() ? X : Z;
}
static int targetOf(int pe)
{
  if (kidMode) return pe == 0 ? siteOf() : 0;
  return roleOf(pe) == X ? pe + 1 : pe - 1;
}

class Main : public CBase_Main
{
  static const int watchdogMs = 30000;
  CProxy_Elem arr;
  bool createdMode = false;
  bool busyMode = false;
  CProxy_Spin spinner;
  int spins = 0;
  int rounds = 20;
  int round = -1;
  int step = 0;
  int acks = 0;
  int holds = 0;  // -busy: Ys held until their PE created the array
  int progress = 0;
  int wdProgress = -1;

  int count(Role r) const
  {
    int n = 0;
    for (int pe = 0; pe < CkNumPes(); pe++) n += roleOf(pe) == r;
    return n;
  }
  void send(Role r)
  {
    for (int pe = 0; pe < CkNumPes(); pe++)
      if (roleOf(pe) == r)
      {
        if (r == X) arr[pe].contributeAndLeave(targetOf(pe));
        if (r == Y) arr[pe].leave(targetOf(pe));
        if (r == Z) arr[pe].contributeOnly();
      }
  }
  bool yFirst() const { return round % 2 == 1; }

public:
  Main(CkArgMsg* m)
  {
    kidMode = CmiGetArgFlagDesc(m->argv, "-kid", "obligation-free site with element-less tree kids");
    createdMode = CmiGetArgFlagDesc(m->argv, "-created", "element created on the site for the next round");
    busyMode = CmiGetArgFlagDesc(m->argv, "-busy", "Y's target is busy while the array is created there");
    busy = busyMode && !createdMode;
    if (kidMode && !siteHasKids())
    {
      CkPrintf("reduction_while_inserting: -kid needs 2+ processes and 2+ PEs in the last; "
               "running the pair layout\n");
      kidMode = false;
    }
    if (CmiGetArgc(m->argv) > 1) rounds = atoi(m->argv[1]);
    delete m;
    if (createdMode && !siteHasKids())
    {
      CkPrintf("skipped: reduction_while_inserting -created needs 2+ processes and 2+ PEs "
               "in the last\n");
      CkExit();
      return;
    }
    mainProxy = thisProxy;
    if (busyMode)
    {
      spinner = CProxy_Spin::ckNew();
      probe = CProxy_HoldProbe::ckNew();
    }
    CcdCallFnAfter(watchdogTick, this, watchdogMs);
    nextRound();
  }

  static void watchdogTick(void* arg, double) { ((Main*)arg)->watchdog(); }
  void watchdog()
  {
    if (progress == wdProgress)
    {
      if (createdMode)
        CkAbort("reduction_while_inserting -created: no progress in %d s in round %d, step %d "
                "(1: reduction 0; 2: insert on PE %d; 3: reduction 1; 4: reduction 2)",
                watchdogMs / 1000, round, step, siteOf());
      CkAbort("reduction_while_inserting: no progress in %d s in round %d, step %d "
              "(steps 1-2: migrations, %d acks; 3: reduction 0; 4: reduction 1)",
              watchdogMs / 1000, round, step, acks);
    }
    wdProgress = progress;
    CcdCallFnAfter(watchdogTick, this, watchdogMs);
  }

  void nextRound()
  {
    if (++round == rounds)
    {
      if (busy && holds == 0 && count(X) > (roleOf(0) == X))
        CkAbort("-busy: Y never arrived before its PE created the array; the run did not "
                "reach #4487");
      if (busy)
        CkPrintf("reduction_while_inserting -busy: %d rounds passed, %d Ys held\n", rounds,
                 holds);
      else
        CkPrintf("reduction_while_inserting%s: %d rounds passed\n",
                 createdMode ? " -created" : kidMode ? " -kid" : "", rounds);
      CkExit();
      return;
    }
    if (busyMode && !createdMode && count(X) > (roleOf(0) == X))
    {
      spins = 0;
      for (int pe = 1; pe < CkNumPes(); pe++)
        if (roleOf(pe) == X) spinner[pe].spin(50);
      return;  // spinning() starts the round
    }
    startRound();
  }

  // -busy: X's PEs other than PE 0, which Y migrates to, are busy while the
  // array is created, so Y can arrive there before the array exists.
  void spinning()
  {
    if (++spins == count(X) - (roleOf(0) == X)) startRound();
  }

  void startRound()
  {
    if (busy)
    {
      CkArrayOptions opts;
      opts.setMap(probe);
      opts.addListener(new Arrivals());
      arr = CProxy_Elem::ckNew(opts);
    }
    else
      arr = CProxy_Elem::ckNew();  // empty: inserting until doneInserting
    if (createdMode)
    {
      arr[0].insert(X, 0);
      arr[1].insert(Y, siteOf() + 1);
      arr.doneInserting();
      step = 1;
      arr.hit();  // reduction 0
      return;
    }
    for (int pe = 0; pe < CkNumPes(); pe++)
      if (roleOf(pe) != NONE) arr[pe].insert(roleOf(pe), pe);
    step = 0;
    advance();
  }

  // Steps 1 and 2 start X and Z, or Y, in the round's order, and wait for
  // their acks; step 3 waits for reduction 0, step 4 for reduction 1.
  int need() const
  {
    bool ys = (step == 1) == yFirst();
    return ys ? count(Y) : count(X) + count(Z);
  }
  void advance()
  {
    acks = 0;
    if (++step == 3)
    {
      arr.doneInserting();  // reduction 0 can now complete on every PE
      return;
    }
    bool ys = (step == 1) == yFirst();
    if (ys)
      send(Y);
    else
    {
      send(X);
      send(Z);
    }
    if (need() == 0) advance();
  }
  void ack(bool held)
  {
    progress++;
    holds += held;
    if (createdMode) return;  // W's arrival; step 3 waits for reduction 1
    if (++acks == need()) advance();
  }

  // -created: E's constructor has run on S.
  void inserted()
  {
    progress++;
    step = 3;
    arr[1].leave(0);  // W: migrates to PE 0 and contributes to reduction 1 there
  }

  void counted(int n)
  {
    progress++;
    if (createdMode)
    {
      int expected = step == 4 ? 3 : 2;
      if (n != expected)
        CkAbort("reduction_while_inserting -created: round %d step %d counted %d, expected %d",
                round, step, n, expected);
      if (step == 1)
      {
        step = 2;
        arr[0].contributeAndInsert(2, siteOf());  // reduction 1, then E on S
      }
      else if (step == 3)
      {
        step = 4;
        arr.hit();  // reduction 2, from A, W and E
      }
      else
        nextRound();
      return;
    }
    int elems = count(X) + count(Y) + count(Z);
    if (n != elems)
      CkAbort("reduction_while_inserting: round %d reduction %d counted %d, expected %d",
              round, step - 3, n, elems);
    if (step++ == 3)
      arr.hit();  // reduction 1, from every element
    else
      nextRound();
  }
};

class Elem : public CBase_Elem
{
  int role = Z;
  int arrived = 0;   // -busy: ckJustMigrated calls
  int lArrived = 0;  // -busy: Arrivals' calls

  friend class Arrivals;

  void contributeOne()
  {
    int one = 1;
    contribute(sizeof(int), &one, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, counted), mainProxy));
  }

public:
  Elem(int role_) : role(role_)
  {
    if (role == INSERTED) mainProxy.inserted();
  }
  Elem(CkMigrateMessage* m) : CBase_Elem(m) {}
  void pup(PUP::er& p) override
  {
    p | role;
    p | arrived;
    p | lArrived;
  }

  void contributeAndLeave(int to)
  {
    contributeOne();
    migrateMe(to);
  }
  // Contributing first puts this PE in the middle of the round, so the
  // insert is stamped for the next one.
  void contributeAndInsert(int idx, int pe)
  {
    contributeOne();
    thisProxy[idx].insert(INSERTED, pe);
  }
  void contributeOnly()
  {
    contributeOne();
    mainProxy.ack(false);
  }
  void leave(int to) { migrateMe(to); }
  void hit() { contributeOne(); }

  void ckJustMigrated() override
  {
    CBase_Elem::ckJustMigrated();
    bool held = false;
    if (busy)
    {
      if (++arrived != lArrived)
        CkAbort("-busy: element %d arrived %d times, its listener saw %d", thisIndex, arrived,
                lArrived);
      held = role == Y && !probe.ckLocalBranch()->isCreated(
                              ((CkGroupID)thisProxy.ckGetArrayID()).idx);
    }
    if (role == Y) contributeOne();  // after arriving: owes the current round here
    mainProxy.ack(held);
  }
};

bool Arrivals::ckElementArriving(ArrayElement* elt)
{
  if (!begun)
    CkAbort("-busy: element %d arrived on PE %d before the listener's ckBeginInserting",
            elt->thisIndexMax.data()[0], CkMyPe());
  dynamic_cast<Elem*>(elt)->lArrived++;
  return true;
}

#include "reduction_while_inserting.def.h"
