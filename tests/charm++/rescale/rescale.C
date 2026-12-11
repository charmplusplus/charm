/*
 * No-op rescales driven from Main, at quiescence, with CkRescaleOrderPoint.
 * Needs a build with --enable-shrinkexpand and a run with +rescalable (one PE
 * per process).
 *
 * Each iteration, every Cell (a 1D array, uneven over the PEs) updates its
 * value, sends it to the next Cell and contributes the sum of its own and the
 * received value; Main compares the sum with the value it computes itself.
 * Main also sends every iteration's number to a group (Tally), a nodegroup
 * (NodeTally) and a plain chare on the last PE (Keeper), which record it.
 *
 * -raw (the default): after every -every iterations, Main waits for
 * quiescence, asks for a second quiescence detection, and orders a rescale
 * point. When the callback reports the rescale carried out, Main checks on
 * PE 0 that CmiRescalePass() went up by one, that CkWallTimer() did not go
 * back and that CkNumPes() is unchanged. Once the second quiescence detection
 * has fired too, Main broadcasts verify(pass, it) to every Cell, Tally branch
 * and NodeTally branch and sends it to the Keeper. Each checks, on its PE,
 * that CmiRescalePass() is pass, that it was constructed on the first pass,
 * that its state holds every iteration up to it (a Cell recomputes its value
 * and history from its index) and that the readonlies are unchanged, and
 * reports to Main, which checks that every one of them reported once. The run
 * ends with "rescale: N rescales carried out" and CkExit(0).
 *
 * -exit: at the first rescale, Main orders the rescale point and calls
 * CkExit(0) in the same entry method. PE 0 holds the exit request until the
 * rescale point has been carried out; the run ends with status 0.
 *
 * -exitthreaded: the same from a threaded entry method, in which CkExit
 * suspends the thread instead of running the scheduler.
 */
#include "rescale.decl.h"

#include <vector>

/* readonly */ CProxy_Main mainProxy;
/* readonly */ CProxy_Cell cellProxy;
/* readonly */ CProxy_Tally tallyProxy;
/* readonly */ CProxy_NodeTally nodeTallyProxy;
/* readonly */ CProxy_Keeper keeperProxy;
/* readonly */ int numCells;
/* readonly */ int stamp;

namespace {

enum Mode { RAW, EXIT, EXIT_THREADED };

long nextValue(long v, int it, int index) {
  return (3 * v + it + index) % 1000003;
}

// The value of Cell index after iteration it.
long valueAfter(int index, int it) {
  long v = index + 1;
  for (int k = 0; k <= it; k++) v = nextValue(v, k, index);
  return v;
}

// The sum of the iteration numbers plus one, up to it: what Tally, NodeTally
// and Keeper hold after it.
long notesAfter(int it) { return (long)(it + 1) * (it + 2) / 2; }

void checkCommon(const char *who, int pass) {
  if (CmiRescalePass() != pass)
    CkAbort("%s on PE %d: CmiRescalePass() is %d, expected %d\n", who,
            CkMyPe(), CmiRescalePass(), pass);
  if (stamp != 7919 * numCells)
    CkAbort("%s on PE %d: readonly stamp is %d, expected %d\n", who, CkMyPe(),
            stamp, 7919 * numCells);
}

// Reports one checked object to Main::verified.
template <class T> void contributeOne(T *obj) {
  int one = 1;
  obj->contribute(sizeof(int), &one, CkReduction::sum_int,
                  CkCallback(CkReductionTarget(Main, verified), mainProxy));
}

} // namespace

class Main : public CBase_Main {
  Mode mode = RAW;
  int iters = 6;
  int every = 2;
  int it = 0;
  int rescales = 0;
  int numPesAtStart;
  double t0 = 0;
  bool waitingRescaled = false, waitingQd = false;
  int verifyArrivals = 0, verifyCount = 0;

public:
  Main(CkArgMsg *m) {
    for (int i = 1; i < m->argc; i++) {
      if (!strcmp(m->argv[i], "-raw")) mode = RAW;
      else if (!strcmp(m->argv[i], "-exit")) mode = EXIT;
      else if (!strcmp(m->argv[i], "-exitthreaded")) mode = EXIT_THREADED;
      else if (!strcmp(m->argv[i], "-iters") && i + 1 < m->argc)
        iters = atoi(m->argv[++i]);
      else if (!strcmp(m->argv[i], "-every") && i + 1 < m->argc)
        every = atoi(m->argv[++i]);
      else
        CkAbort("rescale: unknown option %s\n", m->argv[i]);
    }
    delete m;
    numPesAtStart = CkNumPes();
    numCells = 4 * CkNumPes() + 3;
    stamp = 7919 * numCells;
    mainProxy = thisProxy;
    cellProxy = CProxy_Cell::ckNew(numCells);
    tallyProxy = CProxy_Tally::ckNew();
    nodeTallyProxy = CProxy_NodeTally::ckNew();
    keeperProxy = CProxy_Keeper::ckNew(CkNumPes() - 1);
    CkPrintf("rescale: %d PEs, %d cells, %d iterations, a rescale after every "
             "%d\n",
             CkNumPes(), numCells, iters, every);
    startStep();
  }

  void startStep() {
    if (it == iters) {
      if (rescales != iters / every)
        CkAbort("rescale: %d rescales carried out, expected %d\n", rescales,
                iters / every);
      CkPrintf("rescale: %d rescales carried out, all checks passed\n",
               rescales);
      CkExit(0);
      return;
    }
    cellProxy.step(it);
    tallyProxy.note(it);
    nodeTallyProxy.note(it);
    keeperProxy.note(it);
  }

  void stepDone(long sum) {
    long expected = 0;
    for (int i = 0; i < numCells; i++) expected += 2 * valueAfter(i, it);
    if (sum != expected)
      CkAbort("rescale: iteration %d sum %ld, expected %ld\n", it, sum,
              expected);
    it++;
    if (it % every == 0)
      CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
    else
      startStep();
  }

  void quiet() {
    CkCallback done(CkIndex_Main::rescaled(nullptr), thisProxy);
    if (mode == EXIT_THREADED) {
      thisProxy.orderAndExitThreaded();
      return;
    }
    if (mode == EXIT) {
      CkRescaleOrderPoint(done);
      CkExit(0);
      return;
    }
    t0 = CkWallTimer();
    waitingRescaled = waitingQd = true;
    // requested before the rescale point; must still fire
    CkStartQD(CkCallback(CkIndex_Main::qdAfter(), thisProxy));
    CkRescaleOrderPoint(done);
  }

  void orderAndExitThreaded() {
    CkRescaleOrderPoint(CkCallback(CkIndex_Main::rescaled(nullptr), thisProxy));
    CkExit(0);
    CkAbort("rescale: CkExit returned in a threaded entry method\n");
  }

  void rescaled(CkDataMsg *m) {
    const int outcome = *(int *)m->getData();
    delete m;
    if (mode != RAW) return;
    if (outcome != CK_RESCALE_CARRIED_OUT)
      CkAbort("rescale: rescale %d was postponed\n", rescales + 1);
    rescales++;
    if (CmiRescalePass() != rescales)
      CkAbort("rescale: CmiRescalePass() is %d after rescale %d\n",
              CmiRescalePass(), rescales);
    if (CkWallTimer() < t0)
      CkAbort("rescale: CkWallTimer() went back across rescale %d\n",
              rescales);
    if (CkNumPes() != numPesAtStart)
      CkAbort("rescale: %d PEs after rescale %d, %d before\n", CkNumPes(),
              rescales, numPesAtStart);
    waitingRescaled = false;
    maybeVerify();
  }

  void qdAfter() {
    waitingQd = false;
    maybeVerify();
  }

  void maybeVerify() {
    if (waitingRescaled || waitingQd) return;
    verifyArrivals = verifyCount = 0;
    cellProxy.verify(rescales, it - 1);
    tallyProxy.verify(rescales, it - 1);
    nodeTallyProxy.verify(rescales, it - 1);
    keeperProxy.verify(rescales, it - 1);
  }

  void verified(int n) {
    verifyCount += n;
    if (++verifyArrivals < 4) return;
    const int expected = numCells + CkNumPes() + CkNumNodes() + 1;
    if (verifyCount != expected)
      CkAbort("rescale: %d objects checked after rescale %d, expected %d\n",
              verifyCount, rescales, expected);
    CkPrintf("rescale: rescale %d checked: %d cells, %d group branches, %d "
             "nodegroup branches and the chare kept their state\n",
             rescales, numCells, CkNumPes(), CkNumNodes());
    startStep();
  }
};

class Cell : public CBase_Cell {
  long value;
  int stepsDone = 0;
  int bornPass;
  int lastVerifiedPass = 0;
  std::vector<long> history;
  int stepFor = -1;  // the iteration whose step ran and whose sum is not sent
  int nbrFor = -1;   // the iteration of the last value from the previous Cell
  long nbrVal = 0;

  void tryContribute() {
    if (stepFor < 0 || nbrFor != stepFor) return;
    long s = value + nbrVal;
    stepFor = -1;
    contribute(sizeof(long), &s, CkReduction::sum_long,
               CkCallback(CkReductionTarget(Main, stepDone), mainProxy));
  }

public:
  Cell() : value(thisIndex + 1), bornPass(CmiRescalePass()) {}

  void step(int it) {
    if (it != stepsDone)
      CkAbort("Cell %d: step %d after %d steps\n", thisIndex, it, stepsDone);
    value = nextValue(value, it, thisIndex);
    history.push_back(value);
    stepsDone++;
    stepFor = it;
    thisProxy[(thisIndex + 1) % numCells].neighbor(it, value);
    tryContribute();
  }

  void neighbor(int it, long v) {
    nbrFor = it;
    nbrVal = v;
    tryContribute();
  }

  void verify(int pass, int it) {
    checkCommon("Cell", pass);
    if (pass == lastVerifiedPass)
      CkAbort("Cell %d: verify for pass %d received twice\n", thisIndex, pass);
    lastVerifiedPass = pass;
    if (bornPass != 0)
      CkAbort("Cell %d: constructed on pass %d\n", thisIndex, bornPass);
    if (stepsDone != it + 1 || (int)history.size() != it + 1)
      CkAbort("Cell %d: %d steps, %zu values kept; expected %d\n", thisIndex,
              stepsDone, history.size(), it + 1);
    for (int k = 0; k <= it; k++)
      if (history[k] != valueAfter(thisIndex, k))
        CkAbort("Cell %d: value of iteration %d is %ld, expected %ld\n",
                thisIndex, k, history[k], valueAfter(thisIndex, k));
    if (value != history[it])
      CkAbort("Cell %d: value %ld, expected %ld\n", thisIndex, value,
              history[it]);
    contributeOne(this);
  }
};

class Tally : public CBase_Tally {
  long notes = 0;
  int bornPass;
  int lastVerifiedPass = 0;
  std::vector<int> seen;

public:
  Tally() : bornPass(CmiRescalePass()) {}

  void note(int it) {
    notes += it + 1;
    seen.push_back(it);
  }

  void verify(int pass, int it) {
    checkCommon("Tally", pass);
    if (pass == lastVerifiedPass)
      CkAbort("Tally on PE %d: verify for pass %d received twice\n", CkMyPe(),
              pass);
    lastVerifiedPass = pass;
    if (bornPass != 0 || notes != notesAfter(it) ||
        (int)seen.size() != it + 1)
      CkAbort("Tally on PE %d: born on pass %d, notes %ld, %zu iterations; "
              "expected pass 0, %ld, %d\n",
              CkMyPe(), bornPass, notes, seen.size(), notesAfter(it), it + 1);
    contributeOne(this);
  }
};

class NodeTally : public CBase_NodeTally {
  long notes = 0;
  int bornPass;
  int lastVerifiedPass = 0;

public:
  NodeTally() : bornPass(CmiRescalePass()) {}

  void note(int it) { notes += it + 1; }

  void verify(int pass, int it) {
    checkCommon("NodeTally", pass);
    if (pass == lastVerifiedPass)
      CkAbort("NodeTally on node %d: verify for pass %d received twice\n",
              CkMyNode(), pass);
    lastVerifiedPass = pass;
    if (bornPass != 0 || notes != notesAfter(it))
      CkAbort("NodeTally on node %d: born on pass %d, notes %ld; expected "
              "pass 0, %ld\n",
              CkMyNode(), bornPass, notes, notesAfter(it));
    contributeOne(this);
  }
};

class Keeper : public CBase_Keeper {
  long notes = 0;
  int bornPass;
  int lastVerifiedPass = 0;

public:
  Keeper() : bornPass(CmiRescalePass()) {}

  void note(int it) { notes += it + 1; }

  void verify(int pass, int it) {
    checkCommon("Keeper", pass);
    if (pass == lastVerifiedPass)
      CkAbort("Keeper: verify for pass %d received twice\n", pass);
    lastVerifiedPass = pass;
    if (bornPass != 0 || notes != notesAfter(it))
      CkAbort("Keeper on PE %d: born on pass %d, notes %ld; expected pass 0, "
              "%ld\n",
              CkMyPe(), bornPass, notes, notesAfter(it));
    mainProxy.verified(1);
  }
};

#include "rescale.def.h"
