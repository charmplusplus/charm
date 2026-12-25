/*
 * Rescales that remove PEs from a running job and add PEs to it
 * (CkRescaleRequest), one PE per process.
 *
 *   shrink <list> [<list> ...] +rescalable +balancer GreedyRefineCentralLB
 *
 * Each list names the PEs that leave in one rescale, in the numbering of that
 * moment ("3" or "1,3"), and may end in :<n>: n processes join (":2", "1:1");
 * expand.sh starts them. Main runs iterations. In each, every Cell of a 1D
 * array adds to its value, sends it to the next Cell and contributes the sum
 * of its own value and the one it received; every branch of a group and of a
 * nodegroup contributes 1. Main checks the sum against its own computation and
 * the counts against CkNumPes(). Every second iteration ends with a load
 * balancing step, after which Main counts the Cells on each PE. A request is
 * made at the start of an iteration when none is waiting; after its reply Main
 * checks CkNumPes(). Every PE that joined must hold Cells at the end. At the start and after each rescale every PE creates a
 * group (Late) and inserts elements into an array whose ids are not packed
 * indices (Extra). Four iterations after the last rescale Main counts the
 * Extras and the branches of every Late whose creating PE is still there, waits
 * for quiescence and exits.
 *
 * -section: Main first delegates a section of the Cells to CkMulticastMgr;
 * the first request must be refused for it, and no PE leaves.
 *
 * -early: Main sends a message to an Extra that it inserts only after the
 * second load balancing step. The first request must be postponed until then,
 * and the message must arrive.
 */
#include "ckmulticast.h"
#include "shrink.decl.h"
#include <cstring>
#include <string>
#include <vector>

/* readonly */ CProxy_Main mainProxy;
/* readonly */ CProxy_Cell cells;
/* readonly */ CProxy_Branch branches;
/* readonly */ CProxy_NodeBranch nodeBranches;
/* readonly */ CProxy_Extra extras;
/* readonly */ int numCells;

static const int EXTRAS = 4;  // per PE and round

static CmiInt8 valueAfter(int index, int it) {
  CmiInt8 v = index + 1;
  for (int k = 0; k <= it; k++) v = (3 * v + k + index) % 1000003;
  return v;
}

class Main : public CBase_Main {
  struct Change {
    std::vector<int> leave;
    int join;
  };
  std::vector<Change> lists;
  std::vector<int> latesOf;  // the Late groups made on each PE
  std::vector<int> lastCensus;
  int joined = 0;            // the PEs from here on joined in the last rescale
  size_t requested = 0, carried = 0;
  int it = -1, waiting = 0, after = 0, expectPes;
  size_t made = 0;
  int numExtras = 0, latePings = 0, numLate = 0;
  bool quiet = false, section = false, early = false, gotEarly = false;
  CProxySection_Cell sectionProxy;

  void part() {
    if (--waiting == 0) next();
  }

public:
  Main(CkArgMsg *m) {
    for (int i = 1; i < m->argc; i++) {
      if (!strcmp(m->argv[i], "-early")) {
        early = true;
        continue;
      }
      if (!strcmp(m->argv[i], "-section")) {
        section = true;
        continue;
      }
      Change l = {{}, 0};
      if (char *colon = strchr(m->argv[i], ':')) {
        l.join = atoi(colon + 1);
        *colon = 0;
      }
      for (char *t = strtok(m->argv[i], ","); t != nullptr; t = strtok(nullptr, ","))
        l.leave.push_back(atoi(t));
      lists.push_back(l);
    }
    delete m;
    expectPes = joined = CkNumPes();
    latesOf.assign(CkNumPes(), 0);
    mainProxy = thisProxy;
    numCells = 5 * CkNumPes() + 1;
    cells = CProxy_Cell::ckNew(numCells);
    branches = CProxy_Branch::ckNew();
    nodeBranches = CProxy_NodeBranch::ckNew();
    extras = CProxy_Extra::ckNew();
    if (section) {
      sectionProxy = CProxySection_Cell::ckNew(cells, 0, numCells - 1, 2);
      sectionProxy.ckSectionDelegate(CProxy_CkMulticastMgr(CProxy_CkMulticastMgr::ckNew()).ckLocalBranch());
    }
    CkStartQD(CkCallback(CkIndex_Main::next(), thisProxy));
  }

  void inserted() {
    extras.doneInserting();
    next();
  }

  void earlyArrived() { gotEarly = true; }

  void next() {
    if (quiet) {
      if (waiting != 0 || latePings != numLate)
        CkAbort("shrink: %d of %d Late groups answered\n", latePings, numLate);
      CkPrintf("shrink: PASSED, %d PEs at the end\n", CkNumPes());
      CkExit();
      return;
    }
    if (made <= carried) {  // the first time before any rescale
      if (made > 0) extras.beginInserting();
      branches.make(made++);
      for (int &n : latesOf) n++;
      numExtras += EXTRAS * CkNumPes();
      CkStartQD(CkCallback(CkIndex_Main::inserted(), thisProxy));
      return;
    }
    if (carried == lists.size() && after++ == 4) {
      quiet = true;
      waiting = 1;
      for (int pe = joined; pe < CkNumPes(); pe++)
        if (lastCensus.at(pe) == 0) CkAbort("shrink: PE %d joined and holds no Cells\n", pe);
      extras.count();
      // Every PE has made one in each round it was there for.
      numLate = lateNow();
      branches.pingLate();
      CkStartQD(CkCallback(CkIndex_Main::next(), thisProxy));
      return;
    }
    if (early && it == 3 && numExtras % EXTRAS == 0) {
      extras.beginInserting();
      extras(99, 0, 0, 1, 2, 3).insert();
      numExtras++;
      CkStartQD(CkCallback(CkIndex_Main::inserted(), thisProxy));
      return;
    }
    if (requested == carried && requested < lists.size() && it >= 0 &&
        CkRescaleWaiting() < lists[requested].join) {
      thisProxy.next();
      return;
    }
    it++;
    if (early && it == 0) extras(99, 0, 0, 1, 2, 3).early();
    if (it > 60) CkAbort("shrink: no reply after 60 iterations\n");
    if (requested == carried && requested < lists.size() && it > 0) {
      std::vector<char> keep(CkNumPes(), 1);
      const Change &c = lists[requested++];
      for (int pe : c.leave) keep.at(pe) = 0;
      expectPes = CkNumPes() - c.leave.size() + c.join;
      CkRescaleRequest(expectPes, keep.data(),
                       CkCallback(CkIndex_Main::replied(nullptr), thisProxy));
    }
    const bool balance = it % 2 == 1;
    waiting = balance ? 4 : 3;
    cells.step(it, balance);
    branches.ping(it);
    nodeBranches.ping(it);
  }

  void sum(CmiInt8 s) {
    CmiInt8 expected = 0;
    for (int i = 0; i < numCells; i++) expected += 2 * valueAfter(i, it);
    if (s != expected)
      CkAbort("shrink: iteration %d: sum %lld, expected %lld\n", it, (long long)s,
              (long long)expected);
    if (it % 2 == 1) {
      cells.balance();
      extras.balance();
    }
    part();
  }

  void census(int *n, int len) {
    std::string line;
    int total = 0;
    for (int pe = 0; pe < len; pe++) {
      line += " " + std::to_string(n[pe]);
      total += n[pe];
    }
    lastCensus.assign(n, n + len);
    CkPrintf("shrink: iteration %d, %d PEs, Cells per PE:%s\n", it, CkNumPes(), line.c_str());
    if (total != numCells || len != CkNumPes())
      CkAbort("shrink: %d Cells on %d PEs, expected %d on %d\n", total, len, numCells,
              CkNumPes());
    part();
  }

  void branchCount(int n) {
    if (n != CkNumPes()) CkAbort("shrink: %d branches contributed, expected %d\n", n, CkNumPes());
    part();
  }
  void nodeBranchCount(int n) {
    if (n != CkNumNodes())
      CkAbort("shrink: %d node branches contributed, expected %d\n", n, CkNumNodes());
    part();
  }

  int lateNow() const {
    int n = 0;
    for (int k : latesOf) n += k;
    return n;
  }

  void lateCount(int n) {
    if (n != CkNumPes()) CkAbort("shrink: a Late group counted %d, expected %d\n", n, CkNumPes());
    latePings++;
  }
  void extraCount(int n) {
    if (n != numExtras) CkAbort("shrink: %d Extras, expected %d\n", n, numExtras);
    waiting--;
  }

  void replied(CkDataMsg *m) {
    const CkRescaleReply r = *(CkRescaleReply *)m->getData();
    delete m;
    CkPrintf("shrink: request %d: %s\n", r.seq, r.text);
    if (section) {
      if (r.outcome != CK_RESCALE_REFUSED || !strstr(r.text, "[combo P49]"))
        CkAbort("shrink: the request was not refused for the section\n");
      expectPes = CkNumPes();
      lists.clear();
      requested = 0;
      return;
    }
    if (r.outcome != CK_RESCALE_CARRIED_OUT) CkAbort("shrink: the request was not carried out\n");
    if (CkNumPes() != expectPes || CkNumNodes() != expectPes)
      CkAbort("shrink: %d PEs, expected %d\n", CkNumPes(), expectPes);
    if (early && carried == 0 && (r.postponements == 0 || !gotEarly))
      CkAbort("shrink: %d postponements, early message %s\n", r.postponements,
              gotEarly ? "arrived" : "not arrived");
    const Change &c = lists[carried++];
    std::vector<int> now(CkNumPes(), 0);
    for (int pe = 0; pe < (int)latesOf.size(); pe++) {
      const int k = CmiRescaleNewNode(pe);
      if (k >= 0) now.at(k) = latesOf[pe];
    }
    latesOf = now;
    joined = CkNumPes() - c.join;
  }
};

class Cell : public CBase_Cell {
  CmiInt8 v, got = 0;
  int it = -1, gotIt = -1;

  void done() {
    if (gotIt != it) return;
    CmiInt8 s = v + got;
    contribute(sizeof(s), &s, CkReduction::sum_long_long,
               CkCallback(CkReductionTarget(Main, sum), mainProxy));
  }

public:
  Cell() : v(thisIndex + 1) { usesAtSync = true; }
  Cell(CkMigrateMessage *) {}
  void pup(PUP::er &p) { p | v; p | got; p | it; p | gotIt; }

  void step(int i, bool) {
    if (i != it + 1) CkAbort("shrink: Cell %d: step %d after %d\n", thisIndex, i, it);
    it = i;
    v = (3 * v + i + thisIndex) % 1000003;
    const double t = CkWallTimer();
    while (CkWallTimer() - t < 1e-3) {}
    thisProxy[(thisIndex + 1) % numCells].recv(i, v);
    done();
  }
  void recv(int i, CmiInt8 x) {
    if (x != valueAfter((thisIndex + numCells - 1) % numCells, i))
      CkAbort("shrink: Cell %d received a wrong value in iteration %d\n", thisIndex, i);
    got = x;
    gotIt = i;
    done();
  }
  void balance() { AtSync(); }
  void ResumeFromSync() {
    std::vector<int> n(CkNumPes(), 0);
    n[CkMyPe()] = 1;
    contribute(n, CkReduction::sum_int, CkCallback(CkReductionTarget(Main, census), mainProxy));
  }
};

class Extra : public CBase_Extra {
public:
  Extra() { usesAtSync = true; }
  Extra(CkMigrateMessage *) {}
  void early() { mainProxy.earlyArrived(); }
  void balance() { AtSync(); }
  void ResumeFromSync() {}
  void count() {
    int one = 1;
    contribute(sizeof(int), &one, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, extraCount), mainProxy));
  }
};

class Late : public CBase_Late {
public:
  Late() {}
  Late(CkMigrateMessage *m) : CBase_Late(m) {}
  void ping() {
    int one = 1;
    contribute(sizeof(int), &one, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, lateCount), mainProxy));
  }
};

class Branch : public CBase_Branch {
  std::vector<CProxy_Late> late;

public:
  Branch() {}
  Branch(CkMigrateMessage *m) : CBase_Branch(m) {}
  void make(int round) {
    if (thisIndex != CkMyPe()) CkAbort("shrink: branch %d on PE %d\n", thisIndex, CkMyPe());
    late.push_back(CProxy_Late::ckNew());
    for (int k = 0; k < EXTRAS; k++) extras(round, CkMyPe(), k, 1, 2, 3).insert();
  }
  void pingLate() {
    for (CProxy_Late &l : late) l.ping();
  }
  void ping(int) {
    int one = 1;
    contribute(sizeof(int), &one, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, branchCount), mainProxy));
  }
};

class NodeBranch : public CBase_NodeBranch {
public:
  NodeBranch() {}
  NodeBranch(CkMigrateMessage *m) : CBase_NodeBranch(m) {}
  void ping(int) {
    int one = 1;
    contribute(sizeof(int), &one, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, nodeBranchCount), mainProxy));
  }
};

#include "shrink.def.h"
