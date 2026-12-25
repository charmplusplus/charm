/*
 * Rescales that remove PEs from a running job (CkRescaleRequest), one PE per
 * process.
 *
 *   shrink <list> [<list> ...] +rescalable +balancer GreedyRefineCentralLB
 *
 * Each list names the PEs that leave in one rescale, in the numbering of that
 * moment ("3" or "1,3"). Main runs iterations. In each, every Cell of a 1D
 * array adds to its value, sends it to the next Cell and contributes the sum
 * of its own value and the one it received; every branch of a group and of a
 * nodegroup contributes 1. Main checks the sum against its own computation and
 * the counts against CkNumPes(). Every second iteration ends with a load
 * balancing step, after which Main counts the Cells on each PE. A request is
 * made at the start of an iteration when none is waiting; after its reply Main
 * checks CkNumPes(). Four iterations after the last rescale, Main waits for
 * quiescence and exits.
 */
#include "shrink.decl.h"
#include <cstring>
#include <string>
#include <vector>

/* readonly */ CProxy_Main mainProxy;
/* readonly */ CProxy_Cell cells;
/* readonly */ CProxy_Branch branches;
/* readonly */ CProxy_NodeBranch nodeBranches;
/* readonly */ int numCells;

static CmiInt8 valueAfter(int index, int it) {
  CmiInt8 v = index + 1;
  for (int k = 0; k <= it; k++) v = (3 * v + k + index) % 1000003;
  return v;
}

class Main : public CBase_Main {
  std::vector<std::vector<int>> lists;
  size_t requested = 0, carried = 0;
  int it = -1, waiting = 0, after = 0, expectPes;
  bool quiet = false;

  void part() {
    if (--waiting == 0) next();
  }

public:
  Main(CkArgMsg *m) {
    for (int i = 1; i < m->argc; i++) {
      std::vector<int> l;
      for (char *t = strtok(m->argv[i], ","); t != nullptr; t = strtok(nullptr, ","))
        l.push_back(atoi(t));
      lists.push_back(l);
    }
    delete m;
    expectPes = CkNumPes();
    mainProxy = thisProxy;
    numCells = 5 * CkNumPes() + 1;
    cells = CProxy_Cell::ckNew(numCells);
    branches = CProxy_Branch::ckNew();
    nodeBranches = CProxy_NodeBranch::ckNew();
    CkStartQD(CkCallback(CkIndex_Main::next(), thisProxy));
  }

  void next() {
    if (quiet) {
      CkPrintf("shrink: PASSED, %d PEs at the end\n", CkNumPes());
      CkExit();
      return;
    }
    if (carried == lists.size() && after++ == 4) {
      quiet = true;
      CkStartQD(CkCallback(CkIndex_Main::next(), thisProxy));
      return;
    }
    it++;
    if (it > 60) CkAbort("shrink: no reply after 60 iterations\n");
    if (requested == carried && requested < lists.size() && it > 0) {
      std::vector<char> keep(CkNumPes(), 1);
      for (int pe : lists[requested]) keep.at(pe) = 0;
      requested++;
      expectPes = CkNumPes() - lists[requested - 1].size();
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
    if (it % 2 == 1) cells.balance();
    part();
  }

  void census(int *n, int len) {
    std::string line;
    int total = 0;
    for (int pe = 0; pe < len; pe++) {
      line += " " + std::to_string(n[pe]);
      total += n[pe];
    }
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

  void replied(CkDataMsg *m) {
    const CkRescaleReply r = *(CkRescaleReply *)m->getData();
    delete m;
    CkPrintf("shrink: request %d: %s\n", r.seq, r.text);
    if (r.outcome != CK_RESCALE_CARRIED_OUT) CkAbort("shrink: the request was not carried out\n");
    if (CkNumPes() != expectPes || CkNumNodes() != expectPes)
      CkAbort("shrink: %d PEs, expected %d\n", CkNumPes(), expectPes);
    carried++;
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

class Branch : public CBase_Branch {
public:
  Branch() {}
  void ping(int) {
    int one = 1;
    contribute(sizeof(int), &one, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, branchCount), mainProxy));
  }
};

class NodeBranch : public CBase_NodeBranch {
public:
  NodeBranch() {}
  void ping(int) {
    int one = 1;
    contribute(sizeof(int), &one, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, nodeBranchCount), mainProxy));
  }
};

#include "shrink.def.h"
