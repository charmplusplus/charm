// A migrating element that reaches a PE before its array's branch exists
// there.
//
// Usage: ./immigrate_before_array [rounds] [spin seconds]
// Needs 6 processes with one PE in the second (lcrun -n 6 ... +pe 6).
//
// A migrant whose array has no branch yet on its new PE waits in the location
// manager until the array's constructor registers with it
// (CkLocMgr::addManager), and the element then arrives inside that
// constructor. Before the fix, the constructor registered before it created
// its broadcaster and reducer, so an element that contributed from
// ckJustMigrated found no reducer (SIGSEGV in CkArrayListener::ckGetOffset).
//
// Each round makes that happen. A group creation reaches every process
// through the spanning tree rooted at the creator's process: with
// CMK_SPANTREE_MAXSPAN 4, process 5 gets it from process 1. PE 1, alone in
// process 1, spins in an expedited entry method, so process 1 relays nothing.
// Meanwhile PE 0 creates an array bound to Base, created at startup, so its
// location manager already exists on T, the first PE of process 5. PE 0
// inserts K elements there and sends each one to T. They reach T directly and
// wait for the array, which arrives once PE 1's spin ends. Each element
// contributes from ckJustMigrated and reports whether
// EarlyMap::populateInitial had already run for its array on T: it must not
// have, which shows the element arrived inside the array's constructor. The
// array uses dynamic insertion (setStaticInsertion(false); with one initial
// element it would otherwise be static, and every branch would end insertion
// at the end of its constructor), so its reduction waits until Main calls
// doneInserting once every element has arrived.
//
// Each round's array also has one initial element, index 0, which
// populateInitial creates on T after the K arrivals; it contributes from its
// constructor, and the reduction must count K+1. The arrivals contribute
// while T's reducer is creating (ckBeginInserting comes before addManager),
// so the first reduction waits for the initial element; otherwise it would
// complete without it and the initial element would be stamped for the next
// reduction.
//
// Each round's array also has a user listener, Arrivals, added through
// CkArrayOptions::addListener. It aborts if an element arrives on a PE before
// its ckBeginInserting there, and counts the arrivals it sees in the element,
// which checks in ckJustMigrated that the listener saw its arrival.

#include <set>

#include "immigrate_before_array.decl.h"

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_EarlyMap mapProxy;

static const int K = 3;

// The initial element (index 0) of each array.
static const int kInitial = 0;

// The first PE of process CMK_SPANTREE_MAXSPAN + 1, a child of process 1.
static int targetPe()
{
  const int targetNode = CMK_SPANTREE_MAXSPAN + 1;
  return CkNumNodes() > targetNode ? CkNodeFirst(targetNode) : 0;
}

class EarlyMap : public CBase_EarlyMap
{
  std::set<int> populated;
  int target = targetPe();

public:
  EarlyMap() {}
  // The initial element goes to the target; the inserted ones are placed explicitly.
  int procNum(int, const CkArrayIndex& idx) override
  {
    return idx.data()[0] == kInitial ? target : 0;
  }
  void populateInitial(int arrayHdl, CkArrayOptions& opts, void* ctorMsg, CkArray* mgr) override
  {
    populated.insert(mgr->ckGetGroupID().idx);
    CkArrayMap::populateInitial(arrayHdl, opts, ctorMsg, mgr);
  }
  bool hasPopulated(CkGroupID array) const { return populated.count(array.idx) > 0; }
};

// A user listener: an arrival must come after this PE's ckBeginInserting, and
// the listener counts arrivals in the element.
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

class Spinner : public CBase_Spinner
{
public:
  Spinner() {}
  void spin(double seconds)
  {
    mainProxy.spinning();
    const double end = CkWallTimer() + seconds;
    while (CkWallTimer() < end) {}
  }
};

class Base : public CBase_Base
{
public:
  Base() {}
  Base(CkMigrateMessage* m) : CBase_Base(m) {}
};

class Main : public CBase_Main
{
  CProxy_Spinner spinner;
  CProxy_Base base;
  CProxy_Elem arr;
  int rounds = 3;
  double spinSeconds = 1.0;
  int round = 0;
  int arrivals = 0;
  int relay, target;

public:
  Main(CkArgMsg* m)
  {
    if (m->argc > 1) rounds = atoi(m->argv[1]);
    if (m->argc > 2) spinSeconds = atof(m->argv[2]);
    delete m;
    const int targetNode = CMK_SPANTREE_MAXSPAN + 1;  // a child of process 1
    if (CkNumNodes() <= targetNode || CkNodeSize(1) != 1)
    {
      CkPrintf("skipped: immigrate_before_array needs %d or more processes and one PE in "
               "process 1\n",
               targetNode + 1);
      CkExit();
      return;
    }
    relay = CkNodeFirst(1);
    target = targetPe();
    mainProxy = thisProxy;
    mapProxy = CProxy_EarlyMap::ckNew();
    CkArrayOptions opts;
    opts.setMap(mapProxy);
    base = CProxy_Base::ckNew(opts);
    spinner = CProxy_Spinner::ckNew();
    spinner[relay].spin(spinSeconds);
  }

  // The relay is spinning: the array's creation will reach the target late.
  void spinning()
  {
    CkArrayOptions opts(1);  // the initial element, on the target
    opts.setStaticInsertion(false);
    opts.bindTo(base);
    opts.addListener(new Arrivals());
    arr = CProxy_Elem::ckNew(-1, opts);
    arrivals = 0;
    for (int k = 0; k < K; k++)
    {
      // Bound elements of earlier rounds are on the target.
      const int idx = 1 + round * K + k;
      arr[idx].insert(idx, 0);
      arr[idx].go(target);
    }
  }

  void arrived(int idx, int pe, bool early)
  {
    if (pe != target)
      CkAbort("immigrate_before_array: round %d: element %d arrived on PE %d, expected %d", round, idx,
              pe, target);
    if (!early)
      CkAbort("immigrate_before_array: round %d: element %d reached PE %d after its array's "
              "constructor, so the case was not reached (the relay spun %.1f s)",
              round, idx, pe, spinSeconds);
    if (++arrivals == K) arr.doneInserting();
  }

  void counted(int n)
  {
    if (n != K + 1)
      CkAbort("immigrate_before_array: round %d counted %d, expected %d (%d arrivals and the "
              "initial element)",
              round, n, K + 1, K);
    if (++round == rounds)
    {
      CkPrintf("immigrate_before_array: %d rounds passed; in each, %d elements arrived on PE %d "
               "inside their array's constructor, and its initial element contributed to the "
               "same reduction\n",
               rounds, K, target);
      CkExit();
      return;
    }
    spinner[relay].spin(spinSeconds);
  }
};

class Elem : public CBase_Elem
{
  int k = -1;
  int arrived = 0;   // ckJustMigrated calls
  int lArrived = 0;  // Arrivals::ckElementArriving calls

  friend class Arrivals;

public:
  // k is -1 for the initial element, which contributes here.
  Elem(int k_) : k(k_)
  {
    if (k < 0)
    {
      if (CkMyPe() != targetPe())
        CkAbort("immigrate_before_array: the initial element is on PE %d, expected %d", CkMyPe(),
                targetPe());
      int one = 1;
      contribute(sizeof(int), &one, CkReduction::sum_int,
                 CkCallback(CkReductionTarget(Main, counted), mainProxy));
    }
  }
  Elem(CkMigrateMessage* m) : CBase_Elem(m) {}
  void pup(PUP::er& p) override
  {
    p | k;
    p | arrived;
    p | lArrived;
  }

  void go(int to) { migrateMe(to); }

  void ckJustMigrated() override
  {
    CBase_Elem::ckJustMigrated();
    if (++arrived != lArrived)
      CkAbort("immigrate_before_array: element %d arrived %d times on PE %d, its listener saw %d",
              k, arrived, CkMyPe(), lArrived);
    const bool early = !mapProxy.ckLocalBranch()->hasPopulated(thisProxy.ckGetArrayID());
    int one = 1;
    contribute(sizeof(int), &one, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, counted), mainProxy));
    mainProxy.arrived(k, CkMyPe(), early);
  }
};

bool Arrivals::ckElementArriving(ArrayElement* elt)
{
  if (!begun)
    CkAbort("immigrate_before_array: element %d arrived on PE %d before the user listener's "
            "ckBeginInserting",
            elt->thisIndexMax.data()[0], CkMyPe());
  dynamic_cast<Elem*>(elt)->lArrived++;
  return true;
}

#include "immigrate_before_array.def.h"
