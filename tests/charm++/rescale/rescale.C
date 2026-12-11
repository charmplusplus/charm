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
 * CkExit(0) in the same entry method. PE 0's copy of the order is queued
 * ahead of the exit request, so the rescale point is handled inside CkExit's
 * scheduler and the exit request runs after the survivor pass; the run ends
 * with status 0.
 *
 * -exitthreaded: the same from a threaded entry method, in which CkExit
 * suspends the thread instead of running the scheduler.
 *
 * -exitheld: at the first rescale, Main sends itself orderNow() and then
 * calls CkExit(0), so the exit request reaches PE 0 while the rescale point
 * is ordered and PE 0 holds it. An exit function checks that the exit ran
 * after rescale 1 was carried out.
 *
 * -postpone: at the first rescale, every PE but 0 contributes to a Converse
 * reduction (CmiReduce) that PE 0 has not joined, and Main then orders the
 * rescale point: it must be postponed, with CmiRescalePass() still 0. PE 0
 * then contributes, which closes the reduction, and Main orders the rescale
 * point again; from there the run goes on as -raw.
 *
 * -postponeexit: as -postpone, but Main orders the rescale point with
 * orderNow() and calls CkExit(0), so PE 0 holds the exit request; the
 * postponement releases it, and an exit function checks that the exit ran on
 * pass 0.
 *
 * -lb: as -raw, with a load balancing step before every rescale: Main
 * broadcasts balance() to the Cells, which call AtSync (the array uses
 * AtSync), and orders the rescale point at quiescence after ResumeFromSync.
 * Run with a central balancer, for example +balancer GreedyRefineCentralLB.
 * The Cells of the lower half of the index range spin for 2 ms in each step,
 * so the balancer has load to move; with more than one PE, Main checks at the
 * end that some Cell migrated. The checks after each rescale see the Cells on
 * the PEs the balancer chose, and the balancing steps after the first
 * rescale run on a survivor pass.
 *
 * -ckpt DIR (with -raw or -postpone): after rescale 1 has been checked, Main
 * writes a disk checkpoint to DIR and goes on. A run restarted from it with
 * +restart DIR +rescalable carries out the remaining rescales, with
 * CmiRescalePass() counting from 0 again, and checks the same state.
 *
 * Expected aborts: -orderinmain orders the rescale point in Main's
 * constructor, before startup has finished; -pollnested orders it and then
 * runs CsdSchedulePoll inside the same entry method, so PE 0 handles the
 * rescale point in a nested scheduler. If the rescale point were carried out
 * there instead, the jump would abandon the polling loop; Main's done callback
 * then aborts with a FAIL text, so the run does not wait forever.
 */
#include "rescale.decl.h"

#include <string>
#include <vector>

#include "pup_stl.h"

/* readonly */ CProxy_Main mainProxy;
/* readonly */ CProxy_Cell cellProxy;
/* readonly */ CProxy_Tally tallyProxy;
/* readonly */ CProxy_NodeTally nodeTallyProxy;
/* readonly */ CProxy_Keeper keeperProxy;
/* readonly */ int numCells;
/* readonly */ int stamp;
/* readonly */ int balanceCells;  // -lb: the Cells use AtSync

namespace {

enum Mode {
  RAW,
  EXIT,
  EXIT_THREADED,
  EXIT_HELD,
  POSTPONE,
  POSTPONE_EXIT,
  ORDER_IN_MAIN,
  POLL_NESTED,
  LB
};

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

// A Converse reduction, to hold a reduction open at the rescale point.
struct RMsg {
  char header[CmiMsgHeaderSizeBytes];
  long v;
};
int reduceResultIdx;

void *sumMerge(int *size, void *local, void **remote, int n) {
  (void)size;
  for (int i = 0; i < n; i++) ((RMsg *)local)->v += ((RMsg *)remote[i])->v;
  return local;
}

void contributeConverse() {
  RMsg *m = (RMsg *)CmiAlloc(sizeof(RMsg));
  m->v = 1;
  CmiSetHandler(m, reduceResultIdx);
  CmiReduce(m, sizeof(RMsg), sumMerge);
}

// Exit functions: the exit ran after the rescale point was carried out
// (-exitheld) or postponed (-postponeexit).
void exitAfterRescale() {
  if (CmiRescalePass() != 1)
    CkAbort("rescale: the exit ran on pass %d; it must be held until rescale 1 "
            "is carried out\n",
            CmiRescalePass());
  CkPrintf("rescale: held exit ran after rescale 1\n");
  CkContinueExit();
}

void exitAfterPostponement() {
  if (CmiRescalePass() != 0)
    CkAbort("rescale: the exit ran on pass %d; rescale 1 must be postponed\n",
            CmiRescalePass());
  CkPrintf("rescale: held exit ran after rescale 1 was postponed\n");
  CkContinueExit();
}

} // namespace

// PE 0, the root of the Converse reduction.
static void reduceResult(void *m) {
  CmiFree(m);
  mainProxy.reduced();
}

void registerReduceHandler() {
  reduceResultIdx = CmiRegisterHandler(reduceResult);
}

class Main : public CBase_Main {
  Mode mode = RAW;
  int iters = 6;
  int every = 2;
  int it = 0;
  int rescales = 0;
  int numPesAtStart;
  double t0 = 0;
  bool waitingRescaled = false, waitingQd = false;
  bool postponedSeen = false;
  std::string ckptDir;
  bool ckptDone = false;
  bool restarted = false;
  int passOffset = 0;  // rescales carried out before a restart
  int verifyArrivals = 0, verifyCount = 0;
  int lbSteps = 0, cellMigrations = 0;  // -lb

public:
  Main(CkArgMsg *m) {
    for (int i = 1; i < m->argc; i++) {
      if (!strcmp(m->argv[i], "-raw")) mode = RAW;
      else if (!strcmp(m->argv[i], "-exit")) mode = EXIT;
      else if (!strcmp(m->argv[i], "-exitthreaded")) mode = EXIT_THREADED;
      else if (!strcmp(m->argv[i], "-exitheld")) mode = EXIT_HELD;
      else if (!strcmp(m->argv[i], "-postpone")) mode = POSTPONE;
      else if (!strcmp(m->argv[i], "-postponeexit")) mode = POSTPONE_EXIT;
      else if (!strcmp(m->argv[i], "-orderinmain")) mode = ORDER_IN_MAIN;
      else if (!strcmp(m->argv[i], "-pollnested")) mode = POLL_NESTED;
      else if (!strcmp(m->argv[i], "-lb")) mode = LB;
      else if (!strcmp(m->argv[i], "-ckpt") && i + 1 < m->argc)
        ckptDir = m->argv[++i];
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
    balanceCells = mode == LB;
    mainProxy = thisProxy;
    cellProxy = CProxy_Cell::ckNew(numCells);
    tallyProxy = CProxy_Tally::ckNew();
    nodeTallyProxy = CProxy_NodeTally::ckNew();
    keeperProxy = CProxy_Keeper::ckNew(CkNumPes() - 1);
    CkPrintf("rescale: %d PEs, %d cells, %d iterations, a rescale after every "
             "%d\n",
             CkNumPes(), numCells, iters, every);
    if (mode == EXIT_HELD) registerExitFn(exitAfterRescale);
    if (mode == POSTPONE_EXIT) registerExitFn(exitAfterPostponement);
    if (mode == ORDER_IN_MAIN) {
      CkRescaleOrderPoint(CkCallback(CkIndex_Main::rescaled(nullptr), thisProxy));
      CkAbort("rescale -orderinmain: ordering in Main's constructor was not "
              "refused\n");
    }
    startStep();
  }

  Main(CkMigrateMessage *m) : CBase_Main(m), restarted(true) {}

  void pup(PUP::er &p) {
    int md = mode;
    p | md;
    mode = (Mode)md;
    p | iters;
    p | every;
    p | it;
    p | rescales;
    p | numPesAtStart;
    p | postponedSeen;
    p | ckptDone;
  }

  // The checkpoint's callback: after the checkpoint, and as the first
  // message of a restarted run.
  void checkpointed() {
    if (restarted) {
      restarted = false;
      passOffset = rescales - CmiRescalePass();
      if (CkNumPes() != numPesAtStart)
        CkAbort("rescale: restarted on %d PEs, checkpointed on %d\n",
                CkNumPes(), numPesAtStart);
      CkPrintf("rescale: restarted after rescale %d\n", rescales);
    } else {
      CkPrintf("rescale: checkpoint written after rescale %d\n", rescales);
    }
    startStep();
  }

  void startStep() {
    if (it == iters) {
      if (rescales != iters / every)
        CkAbort("rescale: %d rescales carried out, expected %d\n", rescales,
                iters / every);
      if (mode == LB) {
        if (lbSteps != rescales)
          CkAbort("rescale: %d load balancing steps, %d rescales\n", lbSteps,
                  rescales);
        if (CkNumPes() > 1 && cellMigrations == 0)
          CkAbort("rescale: %d load balancing steps on %d PEs moved no Cell\n",
                  lbSteps, CkNumPes());
        CkPrintf("rescale: %d load balancing steps, %d Cell migrations\n",
                 lbSteps, cellMigrations);
      }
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
    if (it % every == 0 && mode == LB)
      cellProxy.balance();
    else if (it % every == 0)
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
    if (mode == EXIT_HELD) {
      thisProxy.orderNow();
      CkExit(0);
      return;
    }
    if ((mode == POSTPONE || mode == POSTPONE_EXIT) && !postponedSeen) {
      tallyProxy.openReduce();
      return;
    }
    if (mode == POLL_NESTED) {
      CkRescaleOrderPoint(done);
      const double start = CkWallTimer();
      while (CkWallTimer() - start < 20) CsdSchedulePoll();
      CkAbort("rescale -pollnested: the rescale point in a nested scheduler "
              "was not refused\n");
    }
    orderAtQuiescence();
  }

  // The -raw order: a second quiescence detection requested before the
  // rescale point must still fire.
  void orderAtQuiescence() {
    t0 = CkWallTimer();
    waitingRescaled = waitingQd = true;
    CkStartQD(CkCallback(CkIndex_Main::qdAfter(), thisProxy));
    CkRescaleOrderPoint(CkCallback(CkIndex_Main::rescaled(nullptr), thisProxy));
  }

  void orderNow() {
    CkRescaleOrderPoint(CkCallback(CkIndex_Main::rescaled(nullptr), thisProxy));
  }

  // Every PE but 0 has contributed to the Converse reduction.
  void opened() {
    if (mode == POSTPONE_EXIT) {
      thisProxy.orderNow();
      CkExit(0);
      return;
    }
    CkRescaleOrderPoint(CkCallback(CkIndex_Main::rescaled(nullptr), thisProxy));
  }

  // The Converse reduction closed after the postponement.
  void reduced() { orderAtQuiescence(); }

  void orderAndExitThreaded() {
    CkRescaleOrderPoint(CkCallback(CkIndex_Main::rescaled(nullptr), thisProxy));
    CkExit(0);
    CkAbort("rescale: CkExit returned in a threaded entry method\n");
  }

  void rescaled(CkDataMsg *m) {
    const int outcome = *(int *)m->getData();
    delete m;
    if (mode == POSTPONE && !postponedSeen) {
      if (outcome != CK_RESCALE_POSTPONED || CmiRescalePass() != 0)
        CkAbort("rescale: with a Converse reduction open, rescale 1 had "
                "outcome %d on pass %d; expected postponed on pass 0\n",
                outcome, CmiRescalePass());
      postponedSeen = true;
      contributeConverse();  // closes the reduction: reduced() follows
      return;
    }
    if (mode == POLL_NESTED)
      CkAbort("rescale -pollnested: FAIL: the rescale point in a nested "
              "scheduler was carried out or postponed (outcome %d)\n",
              outcome);
    if (mode != RAW && mode != POSTPONE && mode != LB) return;
    if (outcome != CK_RESCALE_CARRIED_OUT)
      CkAbort("rescale: rescale %d was postponed\n", rescales + 1);
    rescales++;
    if (CmiRescalePass() != rescales - passOffset)
      CkAbort("rescale: CmiRescalePass() is %d after rescale %d, %d of them "
              "before a restart\n",
              CmiRescalePass(), rescales, passOffset);
    if (CkWallTimer() < t0)
      CkAbort("rescale: CkWallTimer() went back across rescale %d\n",
              rescales);
    if (CkNumPes() != numPesAtStart)
      CkAbort("rescale: %d PEs after rescale %d, %d before\n", CkNumPes(),
              rescales, numPesAtStart);
    if (mode == POSTPONE && rescales == 1)
      CkPrintf("rescale: rescale 1 postponed once, then carried out\n");
    waitingRescaled = false;
    maybeVerify();
  }

  // -lb: every Cell has resumed from the load balancing step; moved is the
  // number of migrations of all Cells so far.
  void balanced(int moved) {
    lbSteps++;
    cellMigrations = moved;
    CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }

  void qdAfter() {
    waitingQd = false;
    maybeVerify();
  }

  void maybeVerify() {
    if (waitingRescaled || waitingQd) return;
    verifyArrivals = verifyCount = 0;
    const int pass = rescales - passOffset;
    cellProxy.verify(pass, it - 1);
    tallyProxy.verify(pass, it - 1);
    nodeTallyProxy.verify(pass, it - 1);
    keeperProxy.verify(pass, it - 1);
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
    if (!ckptDir.empty() && !ckptDone) {
      ckptDone = true;  // pupped: a restarted run does not checkpoint again
      CkStartCheckpoint(ckptDir.c_str(),
                        CkCallback(CkIndex_Main::checkpointed(), thisProxy));
      return;
    }
    startStep();
  }
};

class Cell : public CBase_Cell {
  long value;
  int stepsDone = 0;
  int bornPass;
  int lastVerifiedIt = -1;
  std::vector<long> history;
  int stepFor = -1;  // the iteration whose step ran and whose sum is not sent
  int nbrFor = -1;   // the iteration of the last value from the previous Cell
  long nbrVal = 0;
  int migrations = 0;  // times this Cell was unpacked

  void tryContribute() {
    if (stepFor < 0 || nbrFor != stepFor) return;
    long s = value + nbrVal;
    stepFor = -1;
    contribute(sizeof(long), &s, CkReduction::sum_long,
               CkCallback(CkReductionTarget(Main, stepDone), mainProxy));
  }

public:
  Cell() : value(thisIndex + 1), bornPass(CmiRescalePass()) {
    usesAtSync = balanceCells != 0;
  }
  Cell(CkMigrateMessage *m) : CBase_Cell(m) {}

  void pup(PUP::er &p) {
    p | value;
    p | stepsDone;
    p | bornPass;
    p | lastVerifiedIt;
    p | history;
    p | stepFor;
    p | nbrFor;
    p | nbrVal;
    p | migrations;
    if (p.isUnpacking()) migrations++;
  }

  void step(int it) {
    if (it != stepsDone)
      CkAbort("Cell %d: step %d after %d steps\n", thisIndex, it, stepsDone);
    value = nextValue(value, it, thisIndex);
    history.push_back(value);
    stepsDone++;
    stepFor = it;
    if (balanceCells && thisIndex < numCells / 2) {
      const double start = CkWallTimer();
      while (CkWallTimer() - start < 0.002) {}
    }
    thisProxy[(thisIndex + 1) % numCells].neighbor(it, value);
    tryContribute();
  }

  void neighbor(int it, long v) {
    nbrFor = it;
    nbrVal = v;
    tryContribute();
  }

  void balance() { AtSync(); }

  void ResumeFromSync() {
    contribute(sizeof(int), &migrations, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, balanced), mainProxy));
  }

  void verify(int pass, int it) {
    checkCommon("Cell", pass);
    if (it == lastVerifiedIt)
      CkAbort("Cell %d: verify for iteration %d received twice\n", thisIndex, it);
    lastVerifiedIt = it;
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
  int lastVerifiedIt = -1;
  std::vector<int> seen;

public:
  Tally() : bornPass(CmiRescalePass()) {}
  Tally(CkMigrateMessage *m) : CBase_Tally(m) {}

  void pup(PUP::er &p) {
    p | notes;
    p | bornPass;
    p | lastVerifiedIt;
    p | seen;
  }

  void note(int it) {
    notes += it + 1;
    seen.push_back(it);
  }

  // Every PE but 0 joins a Converse reduction, which stays open until PE 0
  // joins too.
  void openReduce() {
    if (CkMyPe() != 0) contributeConverse();
    contribute(CkCallback(CkReductionTarget(Main, opened), mainProxy));
  }

  void verify(int pass, int it) {
    checkCommon("Tally", pass);
    if (it == lastVerifiedIt)
      CkAbort("Tally on PE %d: verify for iteration %d received twice\n", CkMyPe(),
              it);
    lastVerifiedIt = it;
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
  int lastVerifiedIt = -1;

public:
  NodeTally() : bornPass(CmiRescalePass()) {}
  NodeTally(CkMigrateMessage *m) : CBase_NodeTally(m) {}

  void pup(PUP::er &p) {
    p | notes;
    p | bornPass;
    p | lastVerifiedIt;
  }

  void note(int it) { notes += it + 1; }

  void verify(int pass, int it) {
    checkCommon("NodeTally", pass);
    if (it == lastVerifiedIt)
      CkAbort("NodeTally on node %d: verify for iteration %d received twice\n",
              CkMyNode(), it);
    lastVerifiedIt = it;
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
  int lastVerifiedIt = -1;

public:
  Keeper() : bornPass(CmiRescalePass()) {}
  Keeper(CkMigrateMessage *m) : CBase_Keeper(m) {}

  void pup(PUP::er &p) {
    p | notes;
    p | bornPass;
    p | lastVerifiedIt;
  }

  void note(int it) { notes += it + 1; }

  void verify(int pass, int it) {
    checkCommon("Keeper", pass);
    if (it == lastVerifiedIt)
      CkAbort("Keeper: verify for iteration %d received twice\n", it);
    lastVerifiedIt = it;
    if (bornPass != 0 || notes != notesAfter(it))
      CkAbort("Keeper on PE %d: born on pass %d, notes %ld; expected pass 0, "
              "%ld\n",
              CkMyPe(), bornPass, notes, notesAfter(it));
    mainProxy.verified(1);
  }
};

#include "rescale.def.h"
