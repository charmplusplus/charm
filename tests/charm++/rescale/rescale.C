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
 * Charm++'s check at the rescale point. Each of these modes runs as -raw, but
 * at the first rescale Main makes one entry of the check fail when it orders
 * the rescale point: the rescale must be postponed, with CmiRescalePass()
 * still 0 (reconverse's warning names the entry; the Makefile checks it).
 * Main then ends the condition, orders the rescale point again, and the run
 * goes on as -raw.
 *
 * -withhold ("reduction rounds"): every Cell but Cell 0 contributes to an
 * array reduction; at quiescence the round is open. Cell 0 then contributes.
 *
 * -withholdgroup, -withholdnode, -withholdbarrier ("reduction rounds"; 2 or
 * more processes): the same with a group reduction of Tally, a nodegroup
 * reduction of NodeTally, and a Tally barrier (Group::barrier). The branch on
 * the last PE (node) contributes only after the postponement.
 *
 * -section ("section contributions"): Main multicasts to a section of all
 * Cells (CkMulticastMgr); every member but the last Cell contributes to a
 * section reduction, which is open at quiescence. The last Cell then
 * contributes, and Main checks the result.
 *
 * -migratemeearly ("migrations and post messages"): in one entry method Main
 * orders the rescale point and then calls migrateMe on a Cell of PE 0. PE 0's
 * copy of the order is queued ahead of the migrateMe request, so PE 0 votes
 * with the request in progress. At quiescence after the postponement Main
 * orders again; after the rescale the Cell must be on the PE it asked for.
 *
 * -hold ("migration holds"): the Probe group keeps each zero-copy post
 * completion (CkPostTestParkCompletions). A Holder element on the last PE
 * receives a nocopypost message from PE 0's Sender and posts its buffer, so
 * the transfer holds its migration until the kept completion is released;
 * then it tells Main, which orders the rescale point. After the postponement
 * Main releases the completions, and the Holder's regular entry method tells
 * Main to order again.
 *
 * -holddestroy ("migration holds"): the Holder raises two holds of one kind
 * on its record (CkLocRec::noteMigrationHold), so the entry counts one record.
 * After the postponement Main destroys the Holder with its holds open, and the
 * next order at quiescence must be carried out.
 *
 * -region ("regions, counters, targets and channels"): the Tally on the last
 * PE creates a counter of the persistent family (CkCounter), and Main orders
 * the rescale point. After the postponement the Tally destroys the counter,
 * and Main orders again at quiescence after its destroy callback.
 *
 * -destroyarray: at the first rescale, in one entry method, Main destroys the
 * Holder and then the Holder array (its CkArray manager). The element's
 * deletion on the last PE sends AddToInactiveList to its parent PE, which has
 * destroyed its manager by then and drops the message; no rescale may be
 * postponed (the Makefile checks that no postponement warning is printed).
 *
 * -delaymsg ("reduction messages"; 2 or more processes, with the test hook
 * +ckreduction_test_delay_one): the Holder, alone on the last PE, arms the
 * hook and contributes to its array's reduction; its PE completes its part
 * and keeps the partial result back from its parent after counting it as
 * sent. No round is open on any PE, and one manager message is not handled.
 * After the postponement the Probe on the last PE releases it, and Main
 * orders again at quiescence after the reduction's result.
 *
 * -holdwarn (2 or more processes, with a short +migration_hold_warn_seconds):
 * as -hold, but the Holder calls migrateMe after posting, which waits for the
 * hold, and Main orders nothing. Main asks every PE for its count of warnings
 * about migrations held too long until two have been printed (the first, and
 * its repetition 10 s later), then releases the completions; the Holder
 * migrates and the run goes on as -raw. The Makefile checks that at least two
 * warning lines were printed (a third follows if the release is late).
 *
 * Every mode prints a line at each phase of a rescale ("rescale: phase: order
 * 1", "postponed 1", "retry 1", "carried out 1"), and aborts with the last
 * phase when no phase follows within 60 s.
 *
 * -demand (with -raw; 3 or more processes): the last PE creates the elements of
 * Demand by sending to them (createhere). In the entry method that orders
 * rescale 1, Main then sends to them too, so PE 0's requests to create those
 * with a home on PE 1 wait there during the rescale. PE 1 must still know that
 * the elements exist: none may be created a second time.
 *
 * -ckpt DIR (with -raw or -postpone): after rescale 1 has been checked, Main
 * writes a disk checkpoint to DIR and goes on. A run restarted from it with
 * +restart DIR +rescalable carries out the remaining rescales, with
 * CmiRescalePass() counting from 0 again, and checks the same state. At the
 * end, the restarted run makes a rescale request (CkRescaleRequest; the runs
 * need a centralized balancer, for example +balancer GreedyRefineCentralLB),
 * and every Tally branch, which registers its CkRescaleOnRequest callback in
 * its constructor and again in its pup when unpacking, must report the
 * request: at quiescence, Main requires exactly one reduction round of these
 * reports, summing to CkNumPes() (none: a registration lost at the restart;
 * two or more: a branch registered more than once). The request gets no step
 * and no reply: the run exits at quiescence.
 *
 * Expected aborts: -orderinmain orders the rescale point in Main's
 * constructor, before startup has finished; -pollnested orders it and then
 * runs CsdSchedulePoll inside the same entry method, so PE 0 handles the
 * rescale point in a nested scheduler. If the rescale point were carried out
 * there instead, the jump would abandon the polling loop; Main's done callback
 * then aborts with a FAIL text, so the run does not wait forever.
 */
#include "rescale.decl.h"

#include <cstdarg>
#include <cstdint>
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
/* readonly */ CProxy_Holder holderProxy;  // -hold, -holdwarn
/* readonly */ CProxy_Sender senderProxy;
/* readonly */ CProxy_Probe probeProxy;
/* readonly */ CProxy_Demand demandProxy;

// A multicast to a section, from which each member takes its cookie.
class SecMsg : public CkMcastBaseMsg, public CMessage_SecMsg {};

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
  LB,
  WITHHOLD,
  SECTION,
  MIGRATEME_EARLY,
  HOLD,
  HOLD_WARN,
  DELAY_MSG,
  WITHHOLD_GROUP,
  WITHHOLD_NODE,
  WITHHOLD_BARRIER,
  HOLD_DESTROY,
  DESTROY_ARRAY,
  REGION
};

// The modes whose first rescale point must be postponed by Charm++'s check
// or by an open Converse reduction.
bool postponesFirst(Mode m) {
  return m == POSTPONE || m == WITHHOLD || m == SECTION ||
         m == MIGRATEME_EARLY || m == HOLD || m == DELAY_MSG ||
         m == WITHHOLD_GROUP || m == WITHHOLD_NODE || m == WITHHOLD_BARRIER ||
         m == HOLD_DESTROY || m == REGION;
}

// The modes that check the state after every rescale, as -raw does.
bool checksEachRescale(Mode m) {
  return m == RAW || m == LB || postponesFirst(m) || m == HOLD_WARN ||
         m == DESTROY_ARRAY;
}

// The watchdog: Main's last phase and its number. A phase that is not
// followed by another within kPhaseLimitMs aborts the run.
std::string lastPhase;
long phaseNum = 0;
const double kPhaseLimitMs = 60000;

void phaseWatch(void *arg, double) {
  if ((long)(intptr_t)arg == phaseNum)
    CkAbort("rescale: no progress for %.0f s after phase '%s'\n",
            kPhaseLimitMs / 1000, lastPhase.c_str());
}

const int kHoldBytes = 1 << 16;
const int kDemands = 24;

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

// -migratemeearly: Cell idx, on this PE, calls migrateMe(pe).
void moveLocalCell(int idx, int pe);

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
  int movedCell = -1, movedTo = -1;      // -migratemeearly
  int warningPolls = 0;                  // -holdwarn
  bool demand = false;                   // -demand
  int demandsMade = 0, demandsPoked = 0;
  // -ckpt, in the restarted run: the request made at the end, and the number
  // of reduction rounds in which the Tally branches reported it.
  bool afterRestart = false;
  int restartRequest = 0;
  int requestRounds = 0;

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
      else if (!strcmp(m->argv[i], "-withhold")) mode = WITHHOLD;
      else if (!strcmp(m->argv[i], "-section")) mode = SECTION;
      else if (!strcmp(m->argv[i], "-migratemeearly")) mode = MIGRATEME_EARLY;
      else if (!strcmp(m->argv[i], "-hold")) mode = HOLD;
      else if (!strcmp(m->argv[i], "-holdwarn")) mode = HOLD_WARN;
      else if (!strcmp(m->argv[i], "-delaymsg")) mode = DELAY_MSG;
      else if (!strcmp(m->argv[i], "-withholdgroup")) mode = WITHHOLD_GROUP;
      else if (!strcmp(m->argv[i], "-withholdnode")) mode = WITHHOLD_NODE;
      else if (!strcmp(m->argv[i], "-withholdbarrier")) mode = WITHHOLD_BARRIER;
      else if (!strcmp(m->argv[i], "-holddestroy")) mode = HOLD_DESTROY;
      else if (!strcmp(m->argv[i], "-region")) mode = REGION;
      else if (!strcmp(m->argv[i], "-destroyarray")) mode = DESTROY_ARRAY;
      else if (!strcmp(m->argv[i], "-demand")) demand = true;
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
    if (demand) {
      demandProxy = CProxy_Demand::ckNew();
      tallyProxy[CkNumPes() - 1].pokeDemands();
    }
    nodeTallyProxy = CProxy_NodeTally::ckNew();
    keeperProxy = CProxy_Keeper::ckNew(CkNumPes() - 1);
    if ((mode == HOLD_WARN || mode == DELAY_MSG || mode == WITHHOLD_GROUP ||
         mode == WITHHOLD_NODE || mode == WITHHOLD_BARRIER) && CkNumPes() < 2)
      CkAbort("rescale -holdwarn, -delaymsg, -withholdgroup, -withholdnode, "
              "-withholdbarrier: need 2 or more PEs\n");
    if (mode == HOLD || mode == HOLD_WARN || mode == DELAY_MSG ||
        mode == HOLD_DESTROY || mode == DESTROY_ARRAY) {
      senderProxy = CProxy_Sender::ckNew();
      probeProxy = CProxy_Probe::ckNew();
      holderProxy = CProxy_Holder::ckNew();
      holderProxy[0].insert(CkNumPes() - 1);
      holderProxy.doneInserting();
    }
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
    if (!demand) startStep();  // else demandMade does, when all exist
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
      afterRestart = true;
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
      if (afterRestart) {
        restartRequest = CkRescaleRequest(
            CkNumPes(), nullptr,
            CkCallback(CkIndex_Main::requestReplied(nullptr), thisProxy));
        CkStartQD(CkCallback(CkIndex_Main::requestQuiet(), thisProxy));
        return;
      }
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
    if (mode == EXIT_THREADED) {
      thisProxy.orderAndExitThreaded();
      return;
    }
    if (mode == EXIT) {
      orderNow();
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
    if (mode == WITHHOLD && !postponedSeen) {
      cellProxy.openRound();
      CkStartQD(CkCallback(CkIndex_Main::withheldQuiet(), thisProxy));
      return;
    }
    if ((mode == WITHHOLD_GROUP || mode == WITHHOLD_BARRIER) && !postponedSeen) {
      tallyProxy.openRound(mode == WITHHOLD_BARRIER);
      CkStartQD(CkCallback(CkIndex_Main::withheldQuiet(), thisProxy));
      return;
    }
    if (mode == WITHHOLD_NODE && !postponedSeen) {
      nodeTallyProxy.openRound();
      CkStartQD(CkCallback(CkIndex_Main::withheldQuiet(), thisProxy));
      return;
    }
    if (mode == HOLD_DESTROY && !postponedSeen) {
      holderProxy[0].holdTwice();  // transferStarted() follows
      return;
    }
    if (mode == DESTROY_ARRAY && !postponedSeen) {
      postponedSeen = true;  // the destruction is done once
      holderProxy[0].ckDestroy();
      CProxy_CkArray(holderProxy.ckGetArrayID()).ckDestroy();  // the array manager
      CkStartQD(CkCallback(CkIndex_Main::reduced(), thisProxy));
      return;
    }
    if (mode == REGION && !postponedSeen) {
      tallyProxy[CkNumPes() - 1].makeCounter();  // counterMade() follows
      return;
    }
    if (mode == SECTION && !postponedSeen) {
      CProxySection_Cell all =
          CProxySection_Cell::ckNew(cellProxy.ckGetArrayID(), 0, numCells - 1, 1);
      all.joinSection(new SecMsg);
      CkStartQD(CkCallback(CkIndex_Main::withheldQuiet(), thisProxy));
      return;
    }
    if (mode == MIGRATEME_EARLY && !postponedSeen) {
      for (int i = 0; i < numCells && movedCell < 0; i++)
        if (cellProxy[i].ckLocal() != nullptr) movedCell = i;
      if (movedCell < 0) CkAbort("rescale -migratemeearly: no Cell on PE 0\n");
      movedTo = CkNumPes() - 1;
      t0 = CkWallTimer();
      orderNow();
      moveLocalCell(movedCell, movedTo);
      return;
    }
    if ((mode == HOLD || mode == HOLD_WARN) && !postponedSeen) {
      probeProxy.park(true);
      return;
    }
    if (mode == DELAY_MSG && !postponedSeen) {
      holderProxy[0].delayedContribute();
      CkStartQD(CkCallback(CkIndex_Main::withheldQuiet(), thisProxy));
      return;
    }
    if (mode == POLL_NESTED) {
      orderNow();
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
    orderNow();
  }

  void orderNow() {
    phase("%s %d", postponesFirst(mode) && postponedSeen && rescales == 0 ? "retry" : "order",
          rescales + 1);
    CkRescaleOrderPoint(CkCallback(CkIndex_Main::rescaled(nullptr), thisProxy));
    if (demand && rescales == 0)
      for (int i = 0; i < kDemands; i++) demandProxy[i].poke();
  }

  void demandMade() {
    if (++demandsMade > kDemands) CkAbort("rescale -demand: an element that exists was created again\n");
    if (demandsMade == kDemands) startStep();
  }
  void demandPoked() {
    if (++demandsPoked == 2 * kDemands)
      CkPrintf("rescale: %d elements created on demand, %d messages\n", demandsMade, demandsPoked);
  }

  // Prints the phase and arms the watchdog for it.
  void phase(const char *fmt, ...) {
    char b[80];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(b, sizeof(b), fmt, ap);
    va_end(ap);
    lastPhase = b;
    phaseNum++;
    CkPrintf("rescale: phase: %s\n", b);
    CcdCallFnAfter(phaseWatch, (void *)(intptr_t)phaseNum, kPhaseLimitMs);
  }

  // -region: the counter exists.
  void counterMade() {
    t0 = CkWallTimer();
    orderNow();
  }

  // -withhold, -section: quiescence with the round open.
  void withheldQuiet() {
    t0 = CkWallTimer();
    orderNow();
  }

  // -withhold: Cell 0 has contributed too. The order waits for quiescence,
  // as in -raw: messages of the round may still be on their way.
  void roundClosed() { CkStartQD(CkCallback(CkIndex_Main::reduced(), thisProxy)); }

  // -section: the section reduction's result.
  void sectionReduced(int n) {
    if (n != numCells)
      CkAbort("rescale -section: the section reduction summed %d, expected %d\n",
              n, numCells);
    CkStartQD(CkCallback(CkIndex_Main::reduced(), thisProxy));
  }

  // -hold, -holdwarn: completions are kept on every PE.
  void parked() { holderProxy[0].start(mode == HOLD_WARN); }

  // -hold: the Holder's transfer holds its migration.
  void transferStarted() {
    if (mode == HOLD_WARN) {
      pollWarnings();
      return;
    }
    t0 = CkWallTimer();
    orderNow();
  }

  // -holdwarn: asks every PE for its count of warnings.
  void pollWarnings() { probeProxy.countWarnings(); }

  static void pollAgain(void *, double) { mainProxy.pollWarnings(); }

  // -delaymsg: the Holder's reduction, after the kept message was released.
  void holderReduced() { CkStartQD(CkCallback(CkIndex_Main::reduced(), thisProxy)); }

  void warningsCounted(long n) {
    if (n < 2) {
      // a watchdog: the warning is due after +migration_hold_warn_seconds
      if (++warningPolls > 600)
        CkAbort("rescale -holdwarn: no warning about the held migration after "
                "600 polls\n");
      CcdCallFnAfter(pollAgain, nullptr, 100);
      return;
    }
    CkPrintf("rescale: the held migration was reported %ld times\n", n);
    postponedSeen = true;  // the condition is over once the hold is released
    probeProxy.park(false);
  }

  // -hold, -holdwarn: the Holder's regular entry method has run.
  void holdReleased() { CkStartQD(CkCallback(CkIndex_Main::reduced(), thisProxy)); }

  // Every PE but 0 has contributed to the Converse reduction.
  void opened() {
    if (mode == POSTPONE_EXIT) {
      thisProxy.orderNow();
      CkExit(0);
      return;
    }
    orderNow();
  }

  // The Converse reduction closed after the postponement; or quiescence after
  // the condition of another mode's postponement ended.
  void reduced() { orderAtQuiescence(); }

  void orderAndExitThreaded() {
    orderNow();
    CkExit(0);
    CkAbort("rescale: CkExit returned in a threaded entry method\n");
  }

  void rescaled(CkDataMsg *m) {
    const int outcome = *(int *)m->getData();
    delete m;
    phase("%s %d", outcome == CK_RESCALE_POSTPONED ? "postponed" : "carried out",
          rescales + 1);
    if (postponesFirst(mode) && !postponedSeen) {
      if (outcome != CK_RESCALE_POSTPONED || CmiRescalePass() != 0)
        CkAbort("rescale: rescale 1 had outcome %d on pass %d; expected "
                "postponed on pass 0\n",
                outcome, CmiRescalePass());
      postponedSeen = true;
      if (mode == POSTPONE)
        contributeConverse();  // closes the reduction: reduced() follows
      else if (mode == WITHHOLD)
        cellProxy[0].closeRound();  // roundClosed() follows
      else if (mode == WITHHOLD_GROUP || mode == WITHHOLD_BARRIER)
        tallyProxy[CkNumPes() - 1].closeRound(mode == WITHHOLD_BARRIER);  // roundClosed()
      else if (mode == WITHHOLD_NODE)
        nodeTallyProxy[CkNumNodes() - 1].closeRound();  // roundClosed() follows
      else if (mode == HOLD_DESTROY) {
        holderProxy[0].ckDestroy();  // with its holds open
        CkStartQD(CkCallback(CkIndex_Main::reduced(), thisProxy));
      }
      else if (mode == REGION)
        tallyProxy[CkNumPes() - 1].dropCounter();  // reduced() follows
      else if (mode == SECTION)
        cellProxy[numCells - 1].closeSection();  // sectionReduced() follows
      else if (mode == MIGRATEME_EARLY)
        CkStartQD(CkCallback(CkIndex_Main::reduced(), thisProxy));
      else if (mode == HOLD)
        probeProxy.park(false);  // holdReleased() follows
      else if (mode == DELAY_MSG)
        probeProxy[CkNumPes() - 1].releaseDelayed();  // holderReduced() follows
      return;
    }
    if (mode == POLL_NESTED)
      CkAbort("rescale -pollnested: FAIL: the rescale point in a nested "
              "scheduler was carried out or postponed (outcome %d)\n",
              outcome);
    if (!checksEachRescale(mode)) return;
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
    if (postponesFirst(mode) && rescales == 1)
      CkPrintf("rescale: rescale 1 postponed once, then carried out\n");
    if (mode == MIGRATEME_EARLY && rescales == 1)
      cellProxy[movedCell].atPe(movedTo);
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

  // -ckpt, restarted run: one reduction round of the Tally branches' reports
  // of the request. requestQuiet requires exactly one round.
  void requestAnnounced(int n) {
    if (n != CkNumPes())
      CkAbort("rescale: %d Tally branches reported request %d, expected %d\n",
              n, restartRequest, CkNumPes());
    requestRounds++;
  }

  // The request gets no step, so a reply is a refusal.
  void requestReplied(CkDataMsg *m) {
    const CkRescaleReply r = *(CkRescaleReply *)m->getData();
    delete m;
    CkAbort("rescale: request %d after the restart: outcome %d: %s\n", r.seq,
            r.outcome, r.text);
  }

  void requestQuiet() {
    if (requestRounds == 0)
      CkAbort("rescale: request %d was not reported by every Tally branch by "
              "quiescence after the restart (CkRescaleOnRequest callbacks are "
              "not restored by +restart)\n",
              restartRequest);
    if (requestRounds != 1)
      CkAbort("rescale: request %d was reported in %d reduction rounds by "
              "quiescence after the restart, expected 1 (a Tally branch "
              "registered its CkRescaleOnRequest callback more than once)\n",
              restartRequest, requestRounds);
    CkPrintf("rescale: request %d announced on every PE after the restart\n",
             restartRequest);
    CkExit(0);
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
  CkSectionInfo cookie;  // -section; the Cells do not migrate in that mode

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

  // -migratemeearly, called by Main on PE 0.
  void moveTo(int pe) { migrateMe(pe); }

  void atPe(int pe) {
    if (CkMyPe() != pe)
      CkAbort("Cell %d: on PE %d after the rescale; its migrateMe asked for PE %d\n",
              thisIndex, CkMyPe(), pe);
    CkPrintf("rescale: Cell %d reached PE %d through migrateMe\n", thisIndex, pe);
  }

  // -withhold: Cell 0 contributes only from closeRound.
  void openRound() {
    if (thisIndex != 0) closeRound();
  }
  void closeRound() {
    contribute(CkCallback(CkReductionTarget(Main, roundClosed), mainProxy));
  }

  // -section: the last Cell contributes only from closeSection.
  void joinSection(SecMsg *m) {
    CkGetSectionInfo(cookie, m);
    delete m;
    if (thisIndex != numCells - 1) closeSection();
  }
  void closeSection() {
    int one = 1;
    CProxySection_Cell::contribute(sizeof(int), &one, CkReduction::sum_int, cookie,
                                   CkCallback(CkReductionTarget(Main, sectionReduced),
                                              mainProxy));
  }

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
  CkCounter *counter = nullptr;  // -region; not packed

public:
  void pokeDemands() {
    for (int i = 0; i < kDemands; i++) demandProxy[i].poke();
  }
  Tally() : bornPass(CmiRescalePass()) { listen(); }
  Tally(CkMigrateMessage *m) : CBase_Tally(m) {}

  void listen() {
    CkRescaleOnRequest(
        CkCallback(CkIndex_Tally::requestArrived(nullptr), thisProxy[CkMyPe()]));
  }

  void requestArrived(CkDataMsg *m) {
    const int seq = *(int *)m->getData();
    delete m;
    if (CkRescaleArmed() != seq)
      CkAbort("Tally on PE %d: request %d arrived with CkRescaleArmed() %d\n",
              CkMyPe(), seq, CkRescaleArmed());
    const int one = 1;
    contribute(sizeof(int), &one, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, requestAnnounced), mainProxy));
  }

  void pup(PUP::er &p) {
    p | notes;
    p | bornPass;
    p | lastVerifiedIt;
    p | seen;
    // A restart: CkRescaleOnRequest's registrations are not in a checkpoint.
    // Here, unlike in the migration constructor, thisProxy is restored.
    if (p.isUnpacking()) listen();
  }

  void note(int it) {
    notes += it + 1;
    seen.push_back(it);
  }

  // -region: a counter owned by this branch, until dropCounter.
  void makeCounter() {
    counter = new CkCounter(1);
    mainProxy.counterMade();
  }

  void dropCounter() {
    counter->destroy(CkCallback(CkIndex_Main::reduced(), mainProxy));
  }

  // Every PE but 0 joins a Converse reduction, which stays open until PE 0
  // joins too.
  void openReduce() {
    if (CkMyPe() != 0) contributeConverse();
    contribute(CkCallback(CkReductionTarget(Main, opened), mainProxy));
  }

  // -withholdgroup, -withholdbarrier: the branch on the last PE contributes
  // only from closeRound.
  void openRound(bool useBarrier) {
    if (CkMyPe() != CkNumPes() - 1) closeRound(useBarrier);
  }
  void closeRound(bool useBarrier) {
    CkCallback cb(CkReductionTarget(Main, roundClosed), mainProxy);
    if (useBarrier) barrier(cb);
    else contribute(cb);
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

  // -withholdnode: the branch on the last node contributes only from
  // closeRound.
  void openRound() {
    if (CkMyNode() != CkNumNodes() - 1) closeRound();
  }
  void closeRound() {
    contribute(CkCallback(CkReductionTarget(Main, roundClosed), mainProxy));
  }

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

void moveLocalCell(int idx, int pe) { cellProxy[idx].ckLocal()->moveTo(pe); }

// -hold, -holdwarn: the element whose zero-copy post transfer holds its
// migration.
class Holder : public CBase_Holder {
  std::vector<char> buf;
  bool moveAway = false;

public:
  Holder() {}
  Holder(CkMigrateMessage *m) : CBase_Holder(m) {}

  void pup(PUP::er &p) {
    p | buf;
    p | moveAway;
  }

  // -delaymsg
  void delayedContribute() {
    CkReductionTestDelayNextUp();
    contribute(CkCallback(CkReductionTarget(Main, holderReduced), mainProxy));
  }

  // -holddestroy: two holds of one kind on this record
  void holdTwice() {
    getCkLocRec()->noteMigrationHold(CkMigrationHoldKind::RegionWork);
    getCkLocRec()->noteMigrationHold(CkMigrationHoldKind::RegionWork);
    mainProxy.transferStarted();
  }

  void start(bool away) {
    moveAway = away;
    senderProxy[0].send(kHoldBytes);
  }

  // post entry method: the transfer starts, and its completion is kept
  void recv(int n, char *data, CkNcpyBufferPost *ncpyPost) {
    CkMatchBuffer(ncpyPost, 0, 5);
    buf.assign(n, '.');
    CkPostBuffer(buf.data(), n, 5);
    if (moveAway) migrateMe((CkMyPe() + 1) % CkNumPes());  // waits for the hold
    mainProxy.transferStarted();
  }

  // regular entry method
  void recv(int n, char *data) {
    for (int i = 0; i < n; i++)
      if (data[i] != (char)(i % 251))
        CkAbort("Holder: byte %d is %d, expected %d\n", i, data[i], i % 251);
    mainProxy.holdReleased();
  }
};

class Sender : public CBase_Sender {
  std::vector<char> source;  // kept until exit

public:
  Sender() {}
  void send(int n) {
    source.resize(n);
    for (int i = 0; i < n; i++) source[i] = (char)(i % 251);
    holderProxy[0].recv(n, CkSendBuffer(source.data()));
  }
};

class Demand : public CBase_Demand {
public:
  Demand() { mainProxy.demandMade(); }
  Demand(CkMigrateMessage *) {}
  void poke() { mainProxy.demandPoked(); }
};

class Probe : public CBase_Probe {
public:
  Probe() {}
  void park(bool on) {
    CkPostTestParkCompletions(on);
    if (on) contribute(CkCallback(CkReductionTarget(Main, parked), mainProxy));
  }
  void releaseDelayed() { CkReductionTestReleaseDelayed(); }
  void countWarnings() {
    long n = CkMigrationHoldWarnings();
    contribute(sizeof(long), &n, CkReduction::sum_long,
               CkCallback(CkReductionTarget(Main, warningsCounted), mainProxy));
  }
};

#include "rescale.def.h"
