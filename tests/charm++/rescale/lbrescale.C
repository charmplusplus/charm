/*
 * No-op rescales requested with CkRescaleRequest and carried out at the end
 * of a load balancing step. Needs a build with --enable-shrinkexpand, a run
 * with +rescalable (one PE per process) and a centralized balancer, for
 * example +balancer GreedyRefineCentralLB.
 *
 * Main runs iterations of a 1D array of Cells. The Cells are inserted
 * unevenly (PE p gets 3 + 2p of them) on every PE but the last, which starts
 * with none (with one PE, PE 0 gets 3); every Cell spins for 1 ms per
 * iteration, so the balancer has load to move. In each iteration every
 * Cell updates its value, sends it to the next Cell and contributes the sum
 * of its own and the received value; Main checks the sum against the value
 * it computes itself. Every -every iterations (default 2) the iteration ends
 * with a load balancing step at which every Cell calls AtSync.
 *
 * Main makes -requests requests (default 3), one at a time: a request at the
 * start of an iteration when none is waiting for its final reply. Each reply
 * is checked: its number, its outcome, CmiRescalePass() (one more after each
 * rescale carried out, unchanged after a postponement), CkWallTimer() not
 * going back and CkNumPes() unchanged. After every reply Main sends verify to
 * every Cell, which checks the pass number and its state (its values of every
 * iteration, recomputed from its index), and to every branch of the Tally
 * group, which checks the pass number and, after a postponement, that the
 * request is still announced on its PE (CkRescaleArmed). At the end Main waits
 * for quiescence and checks that no request is announced on any PE. A request
 * that has had no final reply after 8 steps aborts the run.
 *
 * Modes:
 *
 * default: the Cells contribute, Main receives the sum and then tells every
 * Cell to call AtSync, so no reduction round is open at the step. Every
 * request must be carried out without a postponement; with more than one PE
 * some Cell must have migrated.
 *
 * -withhold: while a request has had no reply, the step iterations end with
 * every Cell contributing and calling AtSync in the same entry method, and
 * Cell 0 makes its contribution only in ResumeFromSync. The round is then
 * open at the step's rescale point, which is postponed (reconverse's warning
 * names "reduction rounds"); the reply says postponed, and the request must be
 * carried out at a later step. Exactly one postponement per request.
 *
 * -sameentry: every step iteration ends with every Cell contributing and
 * calling AtSync in the same entry method. Every request must be carried out;
 * the number of postponements is not checked.
 *
 * -supersede: Main makes two requests in a row each time; the first must get
 * the reply "superseded" and the second must be carried out.
 *
 * -oneatsync: only Cell 0 uses AtSync (usesAtSync is false in the others,
 * which the balancer still moves), and at a step iteration only Cell 0 calls
 * AtSync, after the iteration's reduction. Cell 0 does not spin, so the
 * balancer has only the other Cells to move. Every request must be carried
 * out; with more than one PE, some Cell that does not use AtSync must have
 * migrated.
 *
 * Refusals (each prints "lbrescale: request N refused: <text>" and exits 0;
 * any other outcome, or no reply by quiescence, aborts):
 *
 * -refuse: one request at startup, expected to be refused (run it with an
 * option the request refuses, such as +MetaLB, or without +rescalable).
 * -target N and -keep0 change the request.
 *
 * -refusepersistent: the Tally on the last PE creates a Converse persistent
 * channel to PE 0 first; the request is refused at the request.
 *
 * -refuseregion: the same with a counter of the persistent family (CkCounter)
 * owned by the Tally on the last PE.
 *
 * -refusepersistentstep: as -withhold for one request; after its
 * postponement the Tally on the last PE creates a persistent channel, and the
 * request is refused at the next step ("at step").
 */
#include "lbrescale.decl.h"

#include <cstring>
#include <string>
#include <vector>

#include "persistent.h"
#include "pup_stl.h"

/* readonly */ CProxy_Main mainProxy;
/* readonly */ CProxy_Cell cellProxy;
/* readonly */ CProxy_Tally tallyProxy;
/* readonly */ int numCells;
/* readonly */ int oneAtSync;

namespace {

enum Mode { DEFAULT, WITHHOLD, SAMEENTRY, SUPERSEDE, ONEATSYNC, REFUSE, REFUSE_PERSISTENT,
            REFUSE_PERSISTENT_STEP, REFUSE_REGION };

const int kMaxSteps = 8;
const int kMaxIters = 400;

long nextValue(long v, int it, int index) { return (3 * v + it + index) % 1000003; }

long valueAfter(int index, int it) {
  long v = index + 1;
  for (int k = 0; k <= it; k++) v = nextValue(v, k, index);
  return v;
}

const char *outcomeName(int o) {
  switch (o) {
    case CK_RESCALE_CARRIED_OUT: return "carried out";
    case CK_RESCALE_POSTPONED: return "postponed";
    case CK_RESCALE_SUPERSEDED: return "superseded";
    case CK_RESCALE_REFUSED: return "refused";
  }
  return "unknown";
}

}  // namespace

class Main : public CBase_Main {
  Mode mode = DEFAULT;
  int every = 2, wanted = 3;
  int target = -1;
  bool keep0 = true;
  int it = 0, steps = 0;
  bool isStep = false, sameEntry = false;
  bool waitingSum = false, waitingResume = false, waitingVerify = false;
  bool waitingPersistent = false;
  int requestsMade = 0, finals = 0, carried = 0, postponedReplies = 0, supersededReplies = 0;
  int outstanding = 0, expectSuperseded = 0;
  bool postponedThis = false;
  int stepsSinceRequest = 0;
  int migrations = 0;
  bool needVerify = false, finalVerify = false;
  int verifyArmed = -1;
  double t0 = 0;
  bool gotRefusal = false;
  int numPesAtStart = 0;
  int verifyArrivals = 0, verifyCount = 0, verifyMigrations = 0;
  int nonAtSyncMigrations = 0;

public:
  Main(CkArgMsg *m) {
    for (int i = 1; i < m->argc; i++) {
      const char *a = m->argv[i];
      if (!strcmp(a, "-withhold")) mode = WITHHOLD;
      else if (!strcmp(a, "-sameentry")) mode = SAMEENTRY;
      else if (!strcmp(a, "-supersede")) mode = SUPERSEDE;
      else if (!strcmp(a, "-oneatsync")) mode = ONEATSYNC;
      else if (!strcmp(a, "-refuse")) mode = REFUSE;
      else if (!strcmp(a, "-refusepersistent")) mode = REFUSE_PERSISTENT;
      else if (!strcmp(a, "-refusepersistentstep")) mode = REFUSE_PERSISTENT_STEP;
      else if (!strcmp(a, "-refuseregion")) mode = REFUSE_REGION;
      else if (!strcmp(a, "-keep0")) keep0 = false;
      else if (!strcmp(a, "-target") && i + 1 < m->argc) target = atoi(m->argv[++i]);
      else if (!strcmp(a, "-every") && i + 1 < m->argc) every = atoi(m->argv[++i]);
      else if (!strcmp(a, "-requests") && i + 1 < m->argc) wanted = atoi(m->argv[++i]);
      else CkAbort("lbrescale: unknown option %s\n", a);
    }
    delete m;
    if (mode == REFUSE_PERSISTENT_STEP) wanted = 1;
    mainProxy = thisProxy;
    numPesAtStart = CkNumPes();
    oneAtSync = mode == ONEATSYNC;
    numCells = 0;
    const int pes = CkNumPes() > 1 ? CkNumPes() - 1 : 1;
    for (int pe = 0; pe < pes; pe++) numCells += 3 + 2 * pe;
    cellProxy = CProxy_Cell::ckNew();  // empty in the refusal modes
    if (mode != REFUSE && mode != REFUSE_PERSISTENT && mode != REFUSE_REGION) {
      int idx = 0;
      for (int pe = 0; pe < pes; pe++)
        for (int k = 0; k < 3 + 2 * pe; k++) cellProxy[idx++].insert(pe);
    }
    cellProxy.doneInserting();
    tallyProxy = CProxy_Tally::ckNew();
    CkPrintf("lbrescale: %d PEs, %d cells, a step every %d iterations, %d requests\n",
             CkNumPes(), numCells, every, wanted);
    // A request is made after startup.
    CkStartQD(CkCallback(CkIndex_Main::started(), thisProxy));
  }

  int request() {
    std::vector<char> keep(CkNumPes(), 1);
    if (!keep0) keep[0] = 0;
    return CkRescaleRequest(target < 0 ? CkNumPes() : target, keep.data(),
                            CkCallback(CkIndex_Main::replied(nullptr), thisProxy));
  }

  void started() {
    if (mode == REFUSE_PERSISTENT || mode == REFUSE_REGION) {
      tallyProxy[CkNumPes() - 1].makePersistent(mode == REFUSE_REGION);  // persistentMade()
      return;
    }
    if (mode == REFUSE) {
      outstanding = request();
      CkStartQD(CkCallback(CkIndex_Main::refusalQuiet(), thisProxy));
      return;
    }
    next();
  }

  void persistentMade() {
    if (mode == REFUSE_PERSISTENT || mode == REFUSE_REGION) {
      outstanding = request();
      CkStartQD(CkCallback(CkIndex_Main::refusalQuiet(), thisProxy));
      return;
    }
    waitingPersistent = false;
    tryAdvance();
  }

  void refusalQuiet() {
    if (!gotRefusal) CkAbort("lbrescale: no reply to request %d by quiescence\n", outstanding);
    CkExit(0);
  }

  void next() {
    if (needVerify) {
      needVerify = false;
      verifyAll();
      return;
    }
    if (finals == wanted) {
      finish();
      return;
    }
    if (it == kMaxIters) CkAbort("lbrescale: %d iterations, %d final replies\n", it, finals);
    if (outstanding == 0 && requestsMade < wanted) {
      requestsMade++;
      postponedThis = false;
      stepsSinceRequest = 0;
      t0 = CkWallTimer();
      if (mode == SUPERSEDE) {
        expectSuperseded = request();
        outstanding = request();
      } else {
        outstanding = request();
      }
      CkPrintf("lbrescale: iteration %d: request %d\n", it, outstanding);
    }
    isStep = (it + 1) % every == 0;
    const bool withhold = isStep && outstanding != 0 && !postponedThis &&
                          (mode == WITHHOLD || mode == REFUSE_PERSISTENT_STEP);
    sameEntry = isStep && (mode == SAMEENTRY || withhold);
    waitingSum = true;
    waitingResume = isStep;
    cellProxy.step(it, sameEntry, withhold);
  }

  void iterationDone(long sum) {
    long expected = 0;
    for (int i = 0; i < numCells; i++) expected += 2 * valueAfter(i, it);
    if (sum != expected)
      CkAbort("lbrescale: iteration %d sum %ld, expected %ld\n", it, sum, expected);
    waitingSum = false;
    if (isStep && !sameEntry) {
      if (oneAtSync) cellProxy[0].balance();
      else cellProxy.balance();
    }
    tryAdvance();
  }

  void resumed(int moved) {
    waitingResume = false;
    steps++;
    migrations = moved;
    if (outstanding != 0 && ++stepsSinceRequest > kMaxSteps)
      CkAbort("lbrescale: request %d has had no final reply after %d steps\n", outstanding,
              kMaxSteps);
    tryAdvance();
  }

  void tryAdvance() {
    if (waitingSum || waitingResume || waitingPersistent) return;
    it++;
    next();
  }

  void replied(CkDataMsg *m) {
    CkRescaleReply r = *(CkRescaleReply *)m->getData();
    delete m;
    CkPrintf("lbrescale: request %d %s (step %d): %s\n", r.seq, outcomeName(r.outcome), r.step,
             r.text);
    if (mode == REFUSE || mode == REFUSE_PERSISTENT || mode == REFUSE_REGION) {
      if (r.outcome != CK_RESCALE_REFUSED || r.seq != outstanding || gotRefusal)
        CkAbort("lbrescale: request %d: outcome %s, expected one refusal of request %d\n", r.seq,
                outcomeName(r.outcome), outstanding);
      gotRefusal = true;
      CkPrintf("lbrescale: request %d refused: %s\n", r.seq, r.text);
      return;
    }
    if (expectSuperseded != 0 && r.seq == expectSuperseded) {
      if (r.outcome != CK_RESCALE_SUPERSEDED)
        CkAbort("lbrescale: request %d: outcome %s, expected superseded\n", r.seq,
                outcomeName(r.outcome));
      supersededReplies++;
      expectSuperseded = 0;
      return;
    }
    if (r.seq != outstanding)
      CkAbort("lbrescale: reply to request %d while request %d is outstanding\n", r.seq,
              outstanding);
    if (CkNumPes() != numPesAtStart)
      CkAbort("lbrescale: %d PEs after the reply, %d at the start\n", CkNumPes(), numPesAtStart);
    if (CkWallTimer() < t0) CkAbort("lbrescale: CkWallTimer() went back\n");
    if (r.outcome == CK_RESCALE_POSTPONED) {
      postponedReplies++;
      postponedThis = true;
      if (CmiRescalePass() != carried)
        CkAbort("lbrescale: pass %d after a postponement, %d rescales carried out\n",
                CmiRescalePass(), carried);
      needVerify = true;
      verifyArmed = r.seq;
      if (mode == REFUSE_PERSISTENT_STEP) {
        waitingPersistent = true;
        tallyProxy[CkNumPes() - 1].makePersistent(false);  // persistentMade() follows
      }
      return;
    }
    if (r.outcome == CK_RESCALE_REFUSED) {
      if (mode != REFUSE_PERSISTENT_STEP || strstr(r.text, "at step") == nullptr)
        CkAbort("lbrescale: request %d refused: %s\n", r.seq, r.text);
      CkPrintf("lbrescale: request %d refused: %s\n", r.seq, r.text);
      finals++;
      outstanding = 0;
      return;
    }
    if (r.outcome != CK_RESCALE_CARRIED_OUT)
      CkAbort("lbrescale: request %d: outcome %s\n", r.seq, outcomeName(r.outcome));
    if (mode == REFUSE_PERSISTENT_STEP)
      CkAbort("lbrescale: request %d carried out; expected a refusal at the step\n", r.seq);
    carried++;
    finals++;
    outstanding = 0;
    if (CmiRescalePass() != carried)
      CkAbort("lbrescale: CmiRescalePass() is %d after %d rescales\n", CmiRescalePass(),
              carried);
    needVerify = true;
    verifyArmed = -1;  // the request is disarmed with the step's resume, unordered here
  }

  void verifyAll() {
    waitingVerify = true;
    if (!finalVerify) cellProxy.verify(carried, it - 1);
    tallyProxy.verify(carried, verifyArmed);
  }

  // n[0]: objects checked; n[1]: migrations of the Cells that do not use AtSync.
  void verified(int *n, int len) {
    verifyCount += n[0];
    verifyMigrations += n[1];
    if (++verifyArrivals < (finalVerify ? 1 : 2)) return;
    const int expected = finalVerify ? CkNumPes() : numCells + CkNumPes();
    if (verifyCount != expected)
      CkAbort("lbrescale: %d objects checked, expected %d\n", verifyCount, expected);
    const int moved = verifyMigrations;
    verifyArrivals = verifyCount = verifyMigrations = 0;
    if (!finalVerify) {
      nonAtSyncMigrations = moved;
      next();
      return;
    }
    CkPrintf("lbrescale: %d requests, %d carried out, %d postponements, %d superseded, %d "
             "steps, %d Cell migrations; all checks passed\n",
             requestsMade, carried, postponedReplies, supersededReplies, steps,
             oneAtSync ? nonAtSyncMigrations : migrations);
    CkExit(0);
  }

  void finish() {
    if (mode == REFUSE_PERSISTENT_STEP) {
      if (carried != 0) CkAbort("lbrescale: %d rescales carried out, expected 0\n", carried);
    } else if (carried != wanted) {
      CkAbort("lbrescale: %d rescales carried out, expected %d\n", carried, wanted);
    }
    if (mode == SUPERSEDE && supersededReplies != wanted)
      CkAbort("lbrescale: %d superseded replies, expected %d\n", supersededReplies, wanted);
    if ((mode == WITHHOLD || mode == REFUSE_PERSISTENT_STEP) && postponedReplies != wanted)
      CkAbort("lbrescale: %d postponements, expected %d\n", postponedReplies, wanted);
    if ((mode == DEFAULT || mode == SUPERSEDE || mode == ONEATSYNC) && postponedReplies != 0)
      CkAbort("lbrescale: %d postponements, expected none\n", postponedReplies);
    if (mode == DEFAULT && CkNumPes() > 1 && migrations == 0)
      CkAbort("lbrescale: %d steps on %d PEs moved no Cell\n", steps, CkNumPes());
    if (mode == ONEATSYNC && CkNumPes() > 1 && nonAtSyncMigrations == 0)
      CkAbort("lbrescale: %d steps on %d PEs moved no Cell that does not use AtSync\n", steps,
              CkNumPes());
    CkPrintf("lbrescale: %d rescales carried out\n", carried);
    // Every PE has handled its step's resume at quiescence: no request is
    // announced anywhere.
    finalVerify = true;
    verifyArmed = 0;
    CkStartQD(CkCallback(CkIndex_Main::verifyAllFinal(), thisProxy));
  }

  void verifyAllFinal() { verifyAll(); }
};

class Cell : public CBase_Cell {
  long value;
  int stepsDone = 0;
  std::vector<long> history;
  int stepFor = -1;
  int nbrFor = -1;
  long nbrVal = 0;
  bool held = false;
  int atSyncs = 0, resumes = 0, migrations = 0;
  int lastVerifiedIt = -1;

  void tryContribute() {
    if (stepFor < 0 || nbrFor != stepFor || held) return;
    long s = value + nbrVal;
    stepFor = -1;
    contribute(sizeof(long), &s, CkReduction::sum_long,
               CkCallback(CkReductionTarget(Main, iterationDone), mainProxy));
  }

  void callAtSync() {
    atSyncs++;
    AtSync();
  }

public:
  Cell() : value(thisIndex + 1) { usesAtSync = !oneAtSync || thisIndex == 0; }
  Cell(CkMigrateMessage *m) : CBase_Cell(m) {}

  void pup(PUP::er &p) {
    p | value;
    p | stepsDone;
    p | history;
    p | stepFor;
    p | nbrFor;
    p | nbrVal;
    p | held;
    p | atSyncs;
    p | resumes;
    p | migrations;
    p | lastVerifiedIt;
    if (p.isUnpacking()) migrations++;
  }

  void step(int it, bool atSync, bool withhold) {
    if (it != stepsDone)
      CkAbort("Cell %d: step %d after %d steps\n", thisIndex, it, stepsDone);
    value = nextValue(value, it, thisIndex);
    history.push_back(value);
    stepsDone++;
    stepFor = it;
    held = withhold && thisIndex == 0;
    if (!oneAtSync || thisIndex != 0) {
      const double start = CkWallTimer();
      while (CkWallTimer() - start < 0.001) {}
    }
    thisProxy[(thisIndex + 1) % numCells].neighbor(it, value);
    tryContribute();
    if (atSync) callAtSync();
  }

  void neighbor(int it, long v) {
    nbrFor = it;
    nbrVal = v;
    tryContribute();
  }

  void balance() { callAtSync(); }

  void ResumeFromSync() {
    resumes++;
    if (held) {
      held = false;
      tryContribute();
    }
    if (oneAtSync) mainProxy.resumed(migrations);
    else
      contribute(sizeof(int), &migrations, CkReduction::sum_int,
                 CkCallback(CkReductionTarget(Main, resumed), mainProxy));
  }

  void verify(int pass, int it) {
    if (CmiRescalePass() != pass)
      CkAbort("Cell %d on PE %d: CmiRescalePass() is %d, expected %d\n", thisIndex, CkMyPe(),
              CmiRescalePass(), pass);
    if (it == lastVerifiedIt)
      CkAbort("Cell %d: verify for iteration %d received twice\n", thisIndex, it);
    lastVerifiedIt = it;
    if (stepsDone != it + 1 || (int)history.size() != it + 1)
      CkAbort("Cell %d: %d steps, %zu values; expected %d\n", thisIndex, stepsDone,
              history.size(), it + 1);
    for (int k = 0; k <= it; k++)
      if (history[k] != valueAfter(thisIndex, k))
        CkAbort("Cell %d: value of iteration %d is %ld, expected %ld\n", thisIndex, k,
                history[k], valueAfter(thisIndex, k));
    if (atSyncs != resumes)
      CkAbort("Cell %d: %d AtSync calls, %d ResumeFromSync calls\n", thisIndex, atSyncs,
              resumes);
    int n[2] = {1, usesAtSync ? 0 : migrations};
    contribute(sizeof(n), n, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, verified), mainProxy));
  }
};

class Tally : public CBase_Tally {
  CkCounter counter;  // -refuseregion

public:
  Tally() {}

  void verify(int pass, int armed) {
    if (CmiRescalePass() != pass)
      CkAbort("Tally on PE %d: CmiRescalePass() is %d, expected %d\n", CkMyPe(),
              CmiRescalePass(), pass);
    if (armed >= 0 && CkRescaleArmed() != armed)
      CkAbort("Tally on PE %d: CkRescaleArmed() is %d, expected %d\n", CkMyPe(),
              CkRescaleArmed(), armed);
    int n[2] = {1, 0};
    contribute(sizeof(n), n, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, verified), mainProxy));
  }

  // A Converse persistent channel from this PE to PE 0, or a counter of the
  // persistent family owned by this branch, kept until exit.
  void makePersistent(bool makeCounter) {
    if (makeCounter) counter = CkCounter(1);
    else CmiCreatePersistent(0, 1024);
    mainProxy.persistentMade();
  }

};

#include "lbrescale.def.h"
