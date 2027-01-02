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
 * start of an iteration when none is waiting for its final reply and -gap
 * steps (default 0) have passed since the previous final reply. Each request
 * gets one reply. Each reply is checked: its number, its outcome, its step
 * (the number of steps resumed so far, or -1), CmiRescalePass() (one more
 * after each rescale carried out), CkWallTimer() not going back and
 * CkNumPes() unchanged. After every final reply Main sends verify to every
 * Cell, which checks the pass number and its state (its values of every
 * iteration, recomputed from its index), and to every branch of the Tally
 * group, which checks the pass number, that the newest request was announced
 * on its PE (the CkRescaleOnRequest callback ran, with CkRescaleArmed() set),
 * and, with more than one PE, that its PE resumed every step together
 * (LBManager::syncResumeSteps(); none counted under +LBNoSyncResume). At the end Main waits for
 * quiescence and checks that no request is announced on any PE. A request
 * that has had no final reply after 8 steps, or a step that has not resumed
 * after -watchdog seconds (default 120), aborts the run.
 *
 * Modes:
 *
 * default: the Cells contribute, Main receives the sum and then tells every
 * Cell to call AtSync, so no reduction round is open at the step. Every
 * request must be carried out without a postponement; with more than one PE
 * some Cell must have migrated.
 *
 * -withhold: at the first -holdsteps (default 1) steps after each request,
 * the iteration ends with every Cell contributing and calling AtSync in the
 * same entry method, and Cell 0 makes its contribution only in
 * ResumeFromSync. The round is then open at the step, which postpones the
 * request ("reduction rounds: 1 open"); it must be carried out at a later
 * step after exactly -holdsteps postponements. With -expectrefused every
 * request must instead be refused after +rescale_max_postponements of them.
 *
 * -sameentry: every step iteration ends with every Cell contributing and
 * calling AtSync in the same entry method. Every request must be carried out;
 * the number of postponements is not checked.
 *
 * -supersede: Main makes two requests in a row each time; the first must get
 * the reply "superseded" and the second must be carried out.
 *
 * -supersedestep: a function registered with AddMigrationDoneFn on PE 0
 * makes a second request at the first step that carries each request, before
 * PE 0's share of the step is done; the first must be superseded and the
 * second carried out at a later step.
 *
 * -supersederefused: Main makes a valid request and then one that is refused
 * at once (one PE more than the run has); the refused one must not supersede
 * the valid one, which must be carried out.
 *
 * -inlineretry: the replies go to a C function on PE 0, which runs inside the
 * runtime's call. One request, withheld at its first step and refused there
 * (run with +rescale_max_postponements 1); the function requests again at
 * once, and that request must be carried out.
 *
 * -oneatsync: only Cell 0 uses AtSync (usesAtSync is false in the others,
 * which the balancer still moves), and at a step iteration only Cell 0 calls
 * AtSync, after the iteration's reduction. Cell 0 does not spin, so the
 * balancer has only the other Cells to move. Every request must be carried
 * out; with more than one PE, some Cell that does not use AtSync must have
 * migrated.
 *
 * -quiet: no Cell uses AtSync; at a step iteration Main starts a quiet step
 * (CkStartQuietStep) after the iteration's reduction, and the step's done
 * callback stands for the resume. Every request must be carried out at a quiet
 * step; with more than one PE, some Cell must have migrated.
 *
 * -asyncjoin: the Cells join each step with ReadyMigrate(false) and
 * AtSync(0), and call ReadyMigrate(true) in ResumeFromSync, so a Cell the
 * balancer moves leaves after the step. The Cells report a fixed load
 * (usesAutoMeasure false) and the run needs +LBNoBackground, so the balancer
 * uses no measured time: with more than one PE the first step moves Cells to
 * the empty last PE and no later step moves any. Request 1 must be postponed
 * once, at the first step, and every request must be carried out.
 *
 * -orderretry: one request. A function registered with AddMigrationDoneFn on
 * PE 0 arms, at the step that carries the request, a Ccd callback on
 * CcdSCHEDLOOP, which PE 0's scheduler raises before it takes each message.
 * The callback calls CkRescaleOrderPoint once the request's rescale point is
 * ordered (_ckRescalePointOrdered()), which is before PE 0 handles that
 * point. Its done is a C function that orders again on CK_RESCALE_POSTPONED
 * (at most 3 times). The first outcome must be CK_RESCALE_POSTPONED, sent
 * after the request's point has ended, and the retry must be carried out; a
 * done that runs inside itself aborts the run.
 *
 * Evacuation, with +rescale_test_evacuate (more than one process): the
 * request drops -keeplast the last PE, -keepmid PE P/2, or both, with the
 * target the number of PEs it keeps. Every PE, the dropped ones included,
 * starts with 3 + 2p Cells. After each step, every Cell reports its PE
 * (census); Main checks that each Cell reports once. The run ends -tail steps
 * (default 2) after the step of the final reply. At the end Main checks the
 * censuses against the steps the replies name (r.step): a dropped PE holds no
 * Cell after the step whose request was carried out, and holds Cells after
 * each later step, which plans from the program's vector again.
 *
 * -keeplast, -keepmid: one request, carried out.
 *
 * -pinned: the first Cell on each dropped PE is not migratable. The request
 * must be refused at its step, naming the pinned Cell of the lowest dropped
 * PE ("(K in all): Cell(k) of array A on PE p, which is not migratable
 * [combo P54]", K the number of dropped PEs), and the census of that step
 * must find the pinned Cell alone on each dropped PE.
 * -pinnedonly: as -pinned, and the dropped PE starts with the pinned Cell
 * only, so no migratable element is on it at the step.
 *
 * -keepall: a second request keeps every PE; both must be carried out.
 *
 * -readylate (with -oneatsync): the Cells on the dropped PE close their
 * migration window (ReadyMigrate(false)) when created, and the Tally there
 * opens it from its MigrationDone function at the request's step, after
 * which the moves the step buffered leave. The request must be postponed
 * once (the moves waited for ReadyMigrate(true)) and then carried out.
 *
 * -slowstep: at the request's step a MigrationDone function on every PE takes
 * 1 s, as a slow rescale would. The next step must not count it as load, or
 * it leaves the dropped PE empty.
 *
 * -avail N: Main makes PE N unavailable with set_avail_vector before the
 * first step. Every census must find PE N empty, and at the end PE 0's
 * vector must still be the program's.
 *
 * -zcpup (more than one process): as default, and every Cell also carries
 * 256 KiB of pup_buffer data, which its new PE fetches with zero-copy gets
 * (every PE is a process of its own here). Run with +balancer
 * RescaleNextPeLB, the test's CentralLB that moves every Cell to the next PE
 * at the first step and none later. A step ends on a PE once its arrivals
 * have unpacked, which can be before their data has landed; the rescale
 * point's vote counts such a migration as in progress until then
 * ("migrations and post messages"), so a rescale point in that time is
 * postponed (cell M124 zcPupWindow). At the first step, which carries request
 * 1, every PE parks its gets (CkZcPupTestParkGets) before the Cells call
 * AtSync, and releases them at quiescence: the moved Cells' resumes wait for
 * their data, request 1 must be postponed once, at that step, and carried
 * out at the next, and the other requests without a postponement. A Cell's
 * data is checked in its ckJustMigrated.
 *
 * Refusals (each prints "lbrescale: request N refused: <text>"):
 *
 * -refuse: one request at startup, refused at the request (run it with an
 * option the request refuses, such as +MetaLB, or without +rescalable);
 * exits 0 at quiescence. -target N, -keep0 and -keeplast change the request.
 *
 * -refusepersistent: the Tally on the last PE creates a Converse persistent
 * channel to PE 0 first, and every step postpones the request: with
 * -expectrefused it must be refused after +rescale_max_postponements steps.
 * With -droplater the Tally destroys the channel after the first step, and the
 * request must be carried out after one postponement.
 *
 * -refuseregion: the same with a counter of the persistent family (CkCounter)
 * owned by the Tally on the last PE.
 *
 * -asyncelsewhere (more than one process): the Tally on the last PE turns on
 * asynchronous load balancing in its process only (as LBManager::setAsyncMode
 * does when CkLBSetAsync's broadcast arrives), before any element is there;
 * the request is refused at the first step from that PE's bit.
 *
 * Aborts: -requestinmain (CkRescaleRequest in Main's constructor) and
 * -requestoffpe0 (on PE 1).
 */
#include "lbrescale.decl.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "CentralLB.h"
#include "LBManager.h"
#include "persistent.h"
#include "pup_stl.h"

/* readonly */ CProxy_Main mainProxy;
/* readonly */ CProxy_Cell cellProxy;
/* readonly */ CProxy_Tally tallyProxy;
/* readonly */ int numCells;
/* readonly */ int oneAtSync;
/* readonly */ int quietSteps;
/* readonly */ int asyncJoin;
/* readonly */ int fixedLoads;
/* readonly */ std::vector<int> pinnedCells;
/* readonly */ int readyLatePe;
/* readonly */ int zcPup;

namespace {

enum Mode { DEFAULT, WITHHOLD, SAMEENTRY, SUPERSEDE, SUPERSEDE_STEP, SUPERSEDE_REFUSED,
            INLINE_RETRY, ONEATSYNC, ASYNCJOIN, ORDER_RETRY, REFUSE, REFUSE_PERSISTENT, REFUSE_REGION, ASYNC_ELSEWHERE,
            REQUEST_IN_MAIN, REQUEST_OFF_PE0, QUIET };

const int kMaxSteps = 8;
const int kMaxIters = 400;
const size_t kZcBytes = 256 * 1024;  // -zcpup: each Cell's pup_buffer data

char zcPattern(size_t i, int index) { return (char)(1 + (i * 131 + index) % 251); }
void *zcAlloc(size_t n) {
  void *b = malloc(n);
  if (b == nullptr) CkAbort("lbrescale: no memory\n");
  memset(b, 0, n);  // so a buffer whose data has not landed shows it
  return b;
}

long nextValue(long v, int it, int index) { return (3 * v + it + index) % 1000003; }

long valueAfter(int index, int it) {
  long v = index + 1;
  for (int k = 0; k <= it; k++) v = nextValue(v, k, index);
  return v;
}

const char *outcomeName(int o) {
  switch (o) {
    case CK_RESCALE_CARRIED_OUT: return "carried out";
    case CK_RESCALE_SUPERSEDED: return "superseded";
    case CK_RESCALE_REFUSED: return "refused";
  }
  return "unknown";
}

int g_stepGen = 0;  // PE 0: the step the watchdog waits for

}  // namespace

class Main;
static Main *g_main = nullptr;  // PE 0

class Main : public CBase_Main {
  Mode mode = DEFAULT;
  int every = 2, wanted = 3, gap = 0, holdSteps = 1;
  double watchdogSeconds = 120;
  bool expectRefused = false;
  int target = -1;
  bool keep0 = true, keepLast = true;
  // Evacuation (+rescale_test_evacuate): the dropped PEs; the census of each
  // step; the steps of the carried-out request that drops PEs and of the P54
  // refusal; -avail's PE and the vector the program set.
  bool keepMid = true, pinned = false, pinnedOnly = false, keepAll = false, evacuating = false;
  bool readyLate = false;
  bool slowStep = false;
  bool dropLater = false;
  std::vector<int> dropPes;
  int tail = 0, availOff = -1, emptiedStep = -1, pinnedStep = -1;
  bool requestDrops = false, waitingCensus = false;
  std::vector<std::vector<int>> censuses;
  std::vector<char> programAvail;
  std::string pinnedName;
  int it = 0, steps = 0;
  bool isStep = false, sameEntry = false;
  bool waitingSum = false, waitingResume = false, waitingVerify = false;
  bool waitingPersistent = false;
  int requestsMade = 0, finals = 0, carried = 0, refusedFinals = 0, totalPostponements = 0;
  int supersededReplies = 0, refusedAtRequest = 0;
  int outstanding = 0, expectSuperseded = 0, expectRefusedSeq = 0;
  int newestAnnounced = 0;
  int stepsSinceRequest = 0, stepsSinceFinal = 0;
  bool retried = false, lateArmed = false, firstOfRetry = false;
  int migrations = 0;
  bool needVerify = false, finalVerify = false;
  int verifyArmed = -1;
  double t0 = 0;
  bool gotRefusal = false;
  int numPesAtStart = 0;
  int verifyArrivals = 0, verifyCount = 0, verifyMigrations = 0;
  int nonAtSyncMigrations = 0;
  // -orderretry: the Ccd callback is armed; the program's orders and their
  // outcomes; rescales carried out at the program's own points.
  bool orderArmed = false, orderCcd = false;
  int programOrders = 0, programAnswers = 0, programCarried = 0, orderDepth = 0;
  std::vector<int> orderOutcomes;
  bool zcParkDone = false;  // -zcpup: the gets were parked at a step

  bool refusedAtStep() const {
    return mode == ASYNC_ELSEWHERE;
  }

  bool makesPersistent() const { return mode == REFUSE_PERSISTENT || mode == REFUSE_REGION; }

  bool stepModes() const {
    return mode != REFUSE && mode != REQUEST_IN_MAIN && mode != REQUEST_OFF_PE0;
  }

public:
  Main(CkArgMsg *m) {
    for (int i = 1; i < m->argc; i++) {
      const char *a = m->argv[i];
      if (!strcmp(a, "-withhold")) mode = WITHHOLD;
      else if (!strcmp(a, "-sameentry")) mode = SAMEENTRY;
      else if (!strcmp(a, "-supersede")) mode = SUPERSEDE;
      else if (!strcmp(a, "-supersedestep")) mode = SUPERSEDE_STEP;
      else if (!strcmp(a, "-supersederefused")) mode = SUPERSEDE_REFUSED;
      else if (!strcmp(a, "-inlineretry")) mode = INLINE_RETRY;
      else if (!strcmp(a, "-oneatsync")) mode = ONEATSYNC;
      else if (!strcmp(a, "-quiet")) mode = QUIET;
      else if (!strcmp(a, "-asyncjoin")) mode = ASYNCJOIN;
      else if (!strcmp(a, "-orderretry")) mode = ORDER_RETRY;
      else if (!strcmp(a, "-zcpup")) zcPup = 1;
      else if (!strcmp(a, "-refuse")) mode = REFUSE;
      else if (!strcmp(a, "-refusepersistent")) mode = REFUSE_PERSISTENT;
      else if (!strcmp(a, "-refuseregion")) mode = REFUSE_REGION;
      else if (!strcmp(a, "-asyncelsewhere")) mode = ASYNC_ELSEWHERE;
      else if (!strcmp(a, "-requestinmain")) mode = REQUEST_IN_MAIN;
      else if (!strcmp(a, "-requestoffpe0")) mode = REQUEST_OFF_PE0;
      else if (!strcmp(a, "-expectrefused")) expectRefused = true;
      else if (!strcmp(a, "-keep0")) keep0 = false;
      else if (!strcmp(a, "-keeplast")) keepLast = false;
      else if (!strcmp(a, "-keepmid")) keepMid = false;
      else if (!strcmp(a, "-pinned")) pinned = true;
      else if (!strcmp(a, "-pinnedonly")) pinned = pinnedOnly = true;
      else if (!strcmp(a, "-readylate")) readyLate = true;
      else if (!strcmp(a, "-slowstep")) slowStep = true;
      else if (!strcmp(a, "-droplater")) dropLater = true;
      else if (!strcmp(a, "-avail") && i + 1 < m->argc) availOff = atoi(m->argv[++i]);
      else if (!strcmp(a, "-keepall")) keepAll = true;
      else if (!strcmp(a, "-tail") && i + 1 < m->argc) tail = atoi(m->argv[++i]);
      else if (!strcmp(a, "-target") && i + 1 < m->argc) target = atoi(m->argv[++i]);
      else if (!strcmp(a, "-every") && i + 1 < m->argc) every = atoi(m->argv[++i]);
      else if (!strcmp(a, "-requests") && i + 1 < m->argc) wanted = atoi(m->argv[++i]);
      else if (!strcmp(a, "-gap") && i + 1 < m->argc) gap = atoi(m->argv[++i]);
      else if (!strcmp(a, "-holdsteps") && i + 1 < m->argc) holdSteps = atoi(m->argv[++i]);
      else if (!strcmp(a, "-watchdog") && i + 1 < m->argc) watchdogSeconds = atof(m->argv[++i]);
      else CkAbort("lbrescale: unknown option %s\n", a);
    }
    delete m;
    if (refusedAtStep() || makesPersistent() || mode == INLINE_RETRY || mode == ORDER_RETRY) wanted = 1;
    g_main = this;
    mainProxy = thisProxy;
    numPesAtStart = CkNumPes();
    if (zcPup && mode != DEFAULT) CkAbort("lbrescale: -zcpup goes with the default mode only\n");
    oneAtSync = mode == ONEATSYNC;
    quietSteps = mode == QUIET;
    asyncJoin = mode == ASYNCJOIN;
    evacuating = stepModes() && (!keepLast || !keepMid);
    if (evacuating) {
      wanted = keepAll ? 2 : 1;
      if (tail == 0) tail = 2;
      if (!keepMid) dropPes.push_back(CkNumPes() / 2);
      if (!keepLast && CkNumPes() - 1 != CkNumPes() / 2) dropPes.push_back(CkNumPes() - 1);
    }
    // Measured loads, on a busy machine, can leave a PE without Cells.
    fixedLoads = asyncJoin || evacuating;
    auto dropped = [&](int pe) {
      return std::find(dropPes.begin(), dropPes.end(), pe) != dropPes.end();
    };
    auto cellsOn = [&](int pe) { return pinnedOnly && dropped(pe) ? 1 : 3 + 2 * pe; };
    if (asyncJoin && !_lb_args.ignoreBgLoad())
      CkAbort("lbrescale: -asyncjoin needs +LBNoBackground\n");
    numCells = 0;
    const int pes = evacuating ? CkNumPes() : CkNumPes() > 1 ? CkNumPes() - 1 : 1;
    readyLatePe = readyLate && evacuating ? dropPes[0] : -1;
    int readyLateFirst = 0;
    for (int pe = 0; pe < pes; pe++) {
      if (pinned && dropped(pe)) pinnedCells.push_back(numCells);
      if (pe == readyLatePe) readyLateFirst = numCells;
      numCells += cellsOn(pe);
    }
    cellProxy = CProxy_Cell::ckNew();  // empty without steps
    if (stepModes()) {
      int idx = 0;
      for (int pe = 0; pe < pes; pe++)
        for (int k = 0; k < cellsOn(pe); k++) cellProxy[idx++].insert(pe);
    }
    cellProxy.doneInserting();
    tallyProxy = CProxy_Tally::ckNew();
    if (slowStep) tallyProxy.slowRequestStep();
    if (readyLatePe >= 0)
      tallyProxy[readyLatePe].requestStepHook(readyLateFirst, cellsOn(readyLatePe));
    CkPrintf("lbrescale: %d PEs, %d cells, a step every %d iterations, %d requests\n",
             CkNumPes(), numCells, every, wanted);
    if (mode == REQUEST_IN_MAIN) request();  // aborts
    // A request is made after startup.
    CkStartQD(CkCallback(CkIndex_Main::started(), thisProxy));
  }

  int request(int pes = -1) {
    std::vector<char> keep(CkNumPes(), 1);
    // -keepall: the second request keeps every PE.
    requestDrops = !(keepAll && requestsMade == 2);
    if (requestDrops) {
      if (!keep0) keep[0] = 0;
      if (!keepLast) keep[CkNumPes() - 1] = 0;
      if (!keepMid) keep[CkNumPes() / 2] = 0;
    }
    int kept = 0;
    for (char k : keep) kept += k;
    if (pes < 0) pes = target >= 0 ? target : evacuating ? kept : CkNumPes();
    CkCallback reply = mode == INLINE_RETRY ? CkCallback(inlineReply, nullptr)
                                            : CkCallback(CkIndex_Main::replied(nullptr), thisProxy);
    return CkRescaleRequest(pes, keep.data(), reply);
  }

  // A reply to a C function on PE 0, which runs inline.
  static void inlineReply(void *, void *msg) {
    CkDataMsg *m = (CkDataMsg *)msg;
    const CkRescaleReply r = *(CkRescaleReply *)m->getData();
    delete m;
    g_main->handleReply(r);
    if (r.outcome == CK_RESCALE_REFUSED && !g_main->retried) {
      g_main->retried = true;
      g_main->outstanding = g_main->request();
      g_main->newestAnnounced = g_main->outstanding;
      g_main->stepsSinceRequest = 0;
      CkPrintf("lbrescale: request %d made inside the reply to request %d\n",
               g_main->outstanding, r.seq);
    }
  }

  // PE 0, inside every step's MigrationDoneImpl, before PE 0's share of a
  // step that carries a request is done.
  void migrationDone() {
    if (!lateArmed || LBManager::Object()->stepRescale() != outstanding) return;
    lateArmed = false;
    expectSuperseded = outstanding;
    outstanding = request();
    newestAnnounced = outstanding;
    CkPrintf("lbrescale: request %d made during the step that carries request %d\n", outstanding,
             expectSuperseded);
  }

  // -orderretry: PE 0, inside every step's MigrationDoneImpl. Arms the Ccd
  // callback at the step that carries the request.
  void armOrder() {
    if (programOrders > 0 || orderArmed || outstanding == 0 ||
        LBManager::Object()->stepRescale() != outstanding)
      return;
    orderArmed = true;
    if (!orderCcd) {
      orderCcd = true;
      CcdCallOnConditionKeep(CcdSCHEDLOOP, orderInPoint, nullptr);
    }
  }

  // Raised before PE 0's scheduler takes each message: orders a rescale
  // point once the request's is ordered and not yet handled here.
  static void orderInPoint(void *) {
    if (!g_main->orderArmed || !_ckRescalePointOrdered()) return;
    g_main->orderArmed = false;
    g_main->programOrders++;
    CkPrintf("lbrescale: CkRescaleOrderPoint called while the rescale point of request %d is "
             "ordered\n", g_main->outstanding);
    CkRescaleOrderPoint(CkCallback(orderDone, nullptr));
  }

  // CkRescaleOrderPoint's done, a C function on PE 0, which runs inline.
  static void orderDone(void *, void *msg) {
    CkDataMsg *m = (CkDataMsg *)msg;
    const int outcome = *(int *)m->getData();
    delete m;
    Main *self = g_main;
    if (++self->orderDepth > 1)
      CkAbort("lbrescale: the done callback of CkRescaleOrderPoint ran inside itself (depth "
              "%d): done was sent inline from the call that the callback made\n",
              self->orderDepth);
    self->orderOutcomes.push_back(outcome);
    CkPrintf("lbrescale: order %zu %s\n", self->orderOutcomes.size(),
             outcome == CK_RESCALE_POSTPONED ? "postponed" : outcomeName(outcome));
    self->programAnswers++;
    if (outcome == CK_RESCALE_CARRIED_OUT) self->programCarried++;
    if (outcome == CK_RESCALE_POSTPONED) {
      if (self->programOrders > 3)
        CkAbort("lbrescale: the program's rescale point was postponed %d times\n",
                self->programOrders);
      self->programOrders++;
      CkRescaleOrderPoint(CkCallback(orderDone, nullptr));
    }
    self->orderDepth--;
  }

  static void watchdog(void *arg, double) {
    if ((int)(intptr_t)arg != g_stepGen) return;
    CkAbort("lbrescale: the load balancing step of iteration %d has not resumed after %g s "
            "(request %d outstanding)\n",
            g_main->it, g_main->watchdogSeconds, g_main->outstanding);
  }

  void started() {
    if (pinned)
      pinnedName = "(" + std::to_string(dropPes.size()) + " in all): Cell(" +
                   std::to_string(pinnedCells[0]) + ") of array " +
                   std::to_string(((CkGroupID)cellProxy.ckGetArrayID()).idx) + " on PE " +
                   std::to_string(dropPes[0]) + ", which is not migratable";
    if (availOff >= 0) {
      programAvail.assign(CkNumPes(), 1);
      programAvail[availOff] = 0;
      LBManager::Object()->set_avail_vector(programAvail);
    }
    if (mode == SUPERSEDE_STEP)
      LBManager::Object()->AddMigrationDoneFn([] { g_main->migrationDone(); });
    if (mode == ORDER_RETRY)
      LBManager::Object()->AddMigrationDoneFn([] { g_main->armOrder(); });
    if (mode == REQUEST_OFF_PE0) {
      tallyProxy[CkNumPes() - 1].requestHere();  // aborts with more than one PE
      return;
    }
    if (refusedAtStep() || makesPersistent()) {
      waitingPersistent = true;
      if (mode == ASYNC_ELSEWHERE) tallyProxy[CkNumPes() - 1].asyncHere();  // persistentMade()
      else tallyProxy[CkNumPes() - 1].makePersistent(mode == REFUSE_REGION);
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
    waitingPersistent = false;
    if (steps > 0) tryAdvance();
    else next();
  }

  void refusalQuiet() {
    if (!gotRefusal) CkAbort("lbrescale: no reply to request %d by quiescence\n", outstanding);
    CkExit(0);
  }

  void next() {
    if (needVerify) {
      if (programOrders > programAnswers) {  // the number of rescales is not final
        thisProxy.next();
        return;
      }
      needVerify = false;
      verifyAll();
      return;
    }
    // Evacuation: the step of the final reply and -tail steps after it.
    const int stepsAfter = evacuating ? tail + 1 : 0;
    if (outstanding == 0 && requestsMade == wanted && stepsSinceFinal >= stepsAfter) {
      finish();
      return;
    }
    if (it == kMaxIters) CkAbort("lbrescale: %d iterations, %d final replies\n", it, finals);
    if (outstanding == 0 && requestsMade < wanted && stepsSinceFinal >= gap) {
      requestsMade++;
      stepsSinceRequest = 0;
      t0 = CkWallTimer();
      if (mode == SUPERSEDE) {
        expectSuperseded = request();
        outstanding = request();
      } else if (mode == SUPERSEDE_REFUSED) {
        outstanding = request();
        expectRefusedSeq = request(CkNumPes() + 1);
      } else {
        outstanding = request();
      }
      newestAnnounced = outstanding;
      lateArmed = mode == SUPERSEDE_STEP;
      CkPrintf("lbrescale: iteration %d: request %d\n", it, outstanding);
    }
    isStep = (it + 1) % every == 0;
    const bool holding = mode == WITHHOLD || (mode == INLINE_RETRY && !retried);
    const bool withhold = isStep && outstanding != 0 && holding && stepsSinceRequest < holdSteps;
    sameEntry = isStep && (mode == SAMEENTRY || withhold);
    waitingSum = true;
    waitingResume = isStep;
    if (isStep) CcdCallFnAfter(watchdog, (void *)(intptr_t)++g_stepGen, 1000 * watchdogSeconds);
    cellProxy.step(it, sameEntry, withhold);
  }

  void iterationDone(long sum) {
    long expected = 0;
    for (int i = 0; i < numCells; i++) expected += 2 * valueAfter(i, it);
    if (sum != expected)
      CkAbort("lbrescale: iteration %d sum %ld, expected %ld\n", it, sum, expected);
    waitingSum = false;
    if (isStep && !sameEntry) {
      if (zcPup && !zcParkDone && outstanding != 0) {
        // the step's arrivals keep their gets parked until quiescence
        zcParkDone = true;
        tallyProxy.parkGets();
        return;
      }
      if (quietSteps) CkStartQuietStep(CkCallback(CkIndex_Main::quietDone(), thisProxy));
      else if (oneAtSync) cellProxy[0].balance();
      else cellProxy.balance();
    }
    tryAdvance();
  }

  // -quiet: the quiet step's done callback, once every PE has left the step; the
  // Cells count their migrations themselves (verify).
  void quietDone() { resumed(0); }

  // -zcpup: every PE parks its gets; the step begins
  void zcParked() {
    cellProxy.balance();
    CkStartQD(CkCallback(CkIndex_Main::zcHeld(), thisProxy));
  }

  // -zcpup: at quiescence the step is over, its rescale point postponed, and
  // the Cells' resumes wait for their data
  void zcHeld() { tallyProxy.unparkGets(); }

  void zcUnparked(int parked) {
    if (parked == 0)
      CkAbort("lbrescale: -zcpup: no gets were parked at the step that carried request %d\n", outstanding);
    CkPrintf("lbrescale: -zcpup: %d gets parked at the step that carries request %d, released at quiescence\n",
             parked, outstanding);
  }

  void resumed(int moved) {
    waitingResume = false;
    g_stepGen++;
    steps++;
    stepsSinceFinal++;
    migrations = moved;
    if (outstanding != 0 && ++stepsSinceRequest > kMaxSteps)
      CkAbort("lbrescale: request %d has had no final reply after %d steps\n", outstanding,
              kMaxSteps);
    if (evacuating) {
      waitingCensus = true;
      cellProxy.census();
    }
    if (dropLater && steps == 1) {
      waitingPersistent = true;
      tallyProxy[CkNumPes() - 1].dropPersistent();  // persistentMade()
    }
    tryAdvance();
  }

  // n[pe]: the Cells on PE pe after the step.
  void censusDone(int *n, int len) {
    waitingCensus = false;
    std::string line;
    int total = 0;
    for (int pe = 0; pe < len; pe++) {
      total += n[pe];
      line += " " + std::to_string(n[pe]);
    }
    CkPrintf("lbrescale: after step %d, Cells per PE:%s\n", steps - 1, line.c_str());
    if (total != numCells)
      CkAbort("lbrescale: %d Cells reported after step %d, expected %d\n", total, steps - 1,
              numCells);
    censuses.emplace_back(n, n + len);
    if ((int)censuses.size() != steps)
      CkAbort("lbrescale: %zu censuses after %d steps\n", censuses.size(), steps);
    tryAdvance();
  }

  // The censuses against the steps the replies named. With -asyncjoin a Cell
  // that a step moves leaves when the census, its first entry method after
  // ResumeFromSync, returns: census s shows the placement of step s - 1.
  void checkCensuses() {
    const int last = (int)censuses.size() - 1, lag = asyncJoin ? 1 : 0;
    for (int s = lag; s <= last && availOff >= 0; s++)
      if (censuses[s][availOff] != 0)
        CkAbort("lbrescale: PE %d holds %d Cells after step %d; set_avail_vector made it "
                "unavailable\n", availOff, censuses[s][availOff], s - lag);
    for (int pe : dropPes) {
      if (pinnedStep >= 0 && censuses[pinnedStep + lag][pe] != 1)
        CkAbort("lbrescale: PE %d holds %d Cells after step %d, which refused the request; "
                "expected the pinned Cell alone\n", pe, censuses[pinnedStep + lag][pe],
                pinnedStep);
      if (emptiedStep < 0) continue;
      if (censuses[emptiedStep + lag][pe] != 0)
        CkAbort("lbrescale: PE %d holds %d Cells after step %d, which carried out the request "
                "that drops it\n", pe, censuses[emptiedStep + lag][pe], emptiedStep);
      for (int s = emptiedStep + 1 + lag; s <= last; s++)
        if (censuses[s][pe] == 0)
          CkAbort("lbrescale: PE %d holds no Cell after step %d; only the steps of the request "
                  "that drops it plan without it\n", pe, s - lag);
      CkPrintf("lbrescale: PE %d was empty after step %d, which carried out its request, and "
               "held Cells after each of the %d steps after it\n", pe, emptiedStep,
               last - lag - emptiedStep);
    }
    if (availOff >= 0) {
      std::vector<char> v;
      LBManager::Object()->get_avail_vector(v);
      v.resize(CkNumPes());
      if (v != programAvail)
        CkAbort("lbrescale: PE 0's vector is not the one the program set\n");
      CkPrintf("lbrescale: PE %d was empty after each of the %d steps, and PE 0's vector is the "
               "program's\n", availOff, last + 1);
    }
  }

  void tryAdvance() {
    if (waitingSum || waitingResume || waitingPersistent || waitingCensus) return;
    it++;
    next();
  }

  void replied(CkDataMsg *m) {
    const CkRescaleReply r = *(CkRescaleReply *)m->getData();
    delete m;
    handleReply(r);
  }

  void handleReply(const CkRescaleReply &r) {
    CkPrintf("lbrescale: request %d %s (step %d, %d postponements): %s\n", r.seq,
             outcomeName(r.outcome), r.step, r.postponements, r.text);
    if (mode == REFUSE) {
      if (r.outcome != CK_RESCALE_REFUSED || r.seq != outstanding || gotRefusal || r.step != -1)
        CkAbort("lbrescale: request %d: outcome %s, expected one refusal of request %d\n", r.seq,
                outcomeName(r.outcome), outstanding);
      gotRefusal = true;
      CkPrintf("lbrescale: request %d refused: %s\n", r.seq, r.text);
      return;
    }
    if (r.step >= 0 && r.step != steps)
      CkAbort("lbrescale: request %d: reply for step %d after %d steps resumed\n", r.seq, r.step,
              steps);
    if (expectSuperseded != 0 && r.seq == expectSuperseded) {
      if (r.outcome != CK_RESCALE_SUPERSEDED)
        CkAbort("lbrescale: request %d: outcome %s, expected superseded\n", r.seq,
                outcomeName(r.outcome));
      supersededReplies++;
      totalPostponements += r.postponements;
      expectSuperseded = 0;
      return;
    }
    if (expectRefusedSeq != 0 && r.seq == expectRefusedSeq) {
      if (r.outcome != CK_RESCALE_REFUSED || r.step != -1 || !strstr(r.text, "[combo P26]"))
        CkAbort("lbrescale: request %d: outcome %s, expected refused at the request\n", r.seq,
                outcomeName(r.outcome));
      refusedAtRequest++;
      expectRefusedSeq = 0;
      return;
    }
    if (r.seq != outstanding)
      CkAbort("lbrescale: reply to request %d while request %d is outstanding\n", r.seq,
              outstanding);
    if (CkNumPes() != numPesAtStart)
      CkAbort("lbrescale: %d PEs after the reply, %d at the start\n", CkNumPes(), numPesAtStart);
    if (CkWallTimer() < t0) CkAbort("lbrescale: CkWallTimer() went back\n");
    totalPostponements += r.postponements;
    finals++;
    outstanding = 0;
    stepsSinceFinal = 0;
    needVerify = true;
    verifyArmed = -1;  // the request is disarmed with the step's resume, unordered here
    if (r.outcome == CK_RESCALE_REFUSED) {
      const bool allowed =
          pinned ? strstr(r.text, (pinnedName + " [combo P54]").c_str()) != nullptr
          : mode == ASYNC_ELSEWHERE ? strstr(r.text, "at step") == r.text &&
                                          strstr(r.text, "[combo M23]") != nullptr
          : (expectRefused || mode == INLINE_RETRY) ? strstr(r.text, "postponed at") != nullptr
                                                    : false;
      if (!allowed) CkAbort("lbrescale: request %d refused: %s\n", r.seq, r.text);
      CkPrintf("lbrescale: request %d refused: %s\n", r.seq, r.text);
      refusedFinals++;
      if (pinned) pinnedStep = r.step;
      return;
    }
    if (r.outcome != CK_RESCALE_CARRIED_OUT)
      CkAbort("lbrescale: request %d: outcome %s\n", r.seq, outcomeName(r.outcome));
    if (refusedAtStep() || expectRefused || pinned)
      CkAbort("lbrescale: request %d carried out; expected a refusal\n", r.seq);
    if (evacuating && requestDrops) emptiedStep = r.step;
    const int wantPostponed = r.seq == 1 && CkNumPes() > 1 ? 1 : 0;
    if (mode == ASYNCJOIN && r.postponements != wantPostponed)
      CkAbort("lbrescale: request %d carried out after %d postponements, expected %d\n", r.seq,
              r.postponements, wantPostponed);
    if (zcPup && r.postponements != wantPostponed)
      CkAbort("lbrescale: -zcpup: request %d carried out after %d postponements, expected %d (the step whose gets "
              "were parked postpones request 1)\n", r.seq, r.postponements, wantPostponed);
    carried++;
    // The program's rescale is counted from its done, which comes after it.
    const int uncounted = CmiRescalePass() - (carried + programCarried);
    if (uncounted < 0 || uncounted > programOrders - programAnswers)
      CkAbort("lbrescale: CmiRescalePass() is %d after %d rescales and %d of the program's\n",
              CmiRescalePass(), carried, programCarried);
  }

  void verifyAll() {
    waitingVerify = true;
    if (!finalVerify) cellProxy.verify(carried + programCarried, it - 1);
    const int expectSync = _lb_args.syncResume() ? steps : 0;
    tallyProxy.verify(carried + programCarried, verifyArmed, newestAnnounced,
                      CkNumPes() > 1 ? expectSync : -1);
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
             "refused, %d steps, %d Cell migrations; all checks passed\n",
             requestsMade, carried, totalPostponements, supersededReplies, refusedFinals, steps,
             oneAtSync || quietSteps ? nonAtSyncMigrations : migrations);
    CkExit(0);
  }

  void finish() {
    const int wantCarried = (refusedAtStep() || expectRefused || pinned)
                                ? 0
                                : wanted;
    if (carried != wantCarried)
      CkAbort("lbrescale: %d rescales carried out, expected %d\n", carried, wantCarried);
    if ((mode == SUPERSEDE || mode == SUPERSEDE_STEP) && supersededReplies != wanted)
      CkAbort("lbrescale: %d superseded replies, expected %d\n", supersededReplies, wanted);
    if (mode != SUPERSEDE && mode != SUPERSEDE_STEP && supersededReplies != 0)
      CkAbort("lbrescale: %d superseded replies, expected none\n", supersededReplies);
    if (mode == SUPERSEDE_REFUSED && refusedAtRequest != wanted)
      CkAbort("lbrescale: %d refusals at the request, expected %d\n", refusedAtRequest, wanted);
    if (mode == INLINE_RETRY && (refusedFinals != 1 || carried != 1))
      CkAbort("lbrescale: %d refused and %d carried out, expected one each\n", refusedFinals,
              carried);
    if (mode == ORDER_RETRY) {
      if (orderOutcomes.size() != 2 || orderOutcomes[0] != CK_RESCALE_POSTPONED ||
          orderOutcomes[1] != CK_RESCALE_CARRIED_OUT)
        CkAbort("lbrescale: the program's orders had %zu outcomes, expected postponed, then "
                "carried out\n", orderOutcomes.size());
      CkPrintf("lbrescale: CkRescaleOrderPoint during request 1's rescale point: postponed "
               "once, then carried out\n");
    }
    if (mode == WITHHOLD && !expectRefused && totalPostponements != wanted * holdSteps)
      CkAbort("lbrescale: %d postponements, expected %d\n", totalPostponements,
              wanted * holdSteps);
    const int wantPostponements = readyLate || dropLater ? 1 : 0;
    if (((mode == DEFAULT && !zcPup) || mode == SUPERSEDE || mode == SUPERSEDE_STEP ||
         mode == SUPERSEDE_REFUSED || mode == ONEATSYNC || mode == QUIET || dropLater) &&
        totalPostponements != wantPostponements)
      CkAbort("lbrescale: %d postponements, expected %d\n", totalPostponements,
              wantPostponements);
    if (mode == DEFAULT && CkNumPes() > 1 && migrations == 0)
      CkAbort("lbrescale: %d steps on %d PEs moved no Cell\n", steps, CkNumPes());
    if ((mode == ONEATSYNC || mode == QUIET) && CkNumPes() > 1 && nonAtSyncMigrations == 0)
      CkAbort("lbrescale: %d steps on %d PEs moved no Cell that does not use AtSync\n", steps,
              CkNumPes());
    if (evacuating) checkCensuses();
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
  char *zcBuf = nullptr;  // -zcpup

  void tryContribute() {
    if (stepFor < 0 || nbrFor != stepFor || held) return;
    long s = value + nbrVal;
    stepFor = -1;
    contribute(sizeof(long), &s, CkReduction::sum_long,
               CkCallback(CkReductionTarget(Main, iterationDone), mainProxy));
  }

  void callAtSync() {
    atSyncs++;
    if (asyncJoin) {
      // A move the balancer orders leaves after ResumeFromSync.
      ReadyMigrate(false);
      AtSync(0);
    } else {
      AtSync();
    }
  }

public:
  Cell() : value(thisIndex + 1) {
    usesAtSync = !quietSteps && (!oneAtSync || thisIndex == 0);
    if (std::find(pinnedCells.begin(), pinnedCells.end(), (int)thisIndex) != pinnedCells.end())
      setMigratable(false);
    if (CkMyPe() == readyLatePe && !usesAtSync) ReadyMigrate(false);
    if (fixedLoads) usesAutoMeasure = false;
    if (zcPup) {
      zcBuf = (char *)zcAlloc(kZcBytes);
      for (size_t i = 0; i < kZcBytes; i++) zcBuf[i] = zcPattern(i, thisIndex);
    }
  }
  Cell(CkMigrateMessage *m) : CBase_Cell(m) {}
  ~Cell() { free(zcBuf); }

  void ckJustMigrated() override {
    for (size_t i = 0; zcPup && i < kZcBytes; i++)
      if (zcBuf == nullptr || zcBuf[i] != zcPattern(i, thisIndex))
        CkAbort("Cell %d on PE %d: its pup_buffer data has not landed at ckJustMigrated\n", thisIndex,
                CkMyPe());
  }

  // fixedLoads: the load every step's statistics give the balancer. -slowstep's
  // 1 s must exceed a PE's share many times.
  void UserSetLBLoad() override { setObjTime(0.01); }  // called at AtSync only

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
    if (zcPup) {
      p.pup_buffer(zcBuf, kZcBytes, zcAlloc, free);
      if (p.isPacking()) zcBuf = nullptr;  // the runtime frees it once the new PE has it
    }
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
    if (fixedLoads && !usesAtSync) UserSetLBLoad();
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

  void open() { ReadyMigrate(true); }  // a buffered move leaves when this returns

  void ResumeFromSync() {
    resumes++;
    if (asyncJoin) ReadyMigrate(true);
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

  void census() {
    std::vector<int> n(CkNumPes(), 0);
    n[CkMyPe()] = 1;
    contribute(n.size() * sizeof(int), n.data(), CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, censusDone), mainProxy));
  }
};

// -zcpup: every Cell to the next PE at the first step; none later.
class RescaleNextPeLB : public CBase_RescaleNextPeLB {
public:
  RescaleNextPeLB(const CkLBOptions &opt) : CBase_RescaleNextPeLB(opt) { lbname = "RescaleNextPeLB"; }
  RescaleNextPeLB(CkMigrateMessage *m) : CBase_RescaleNextPeLB(m) {}
  void work(LDStats *stats) override {
    const int n = (int)stats->nprocs();
    const int shift = step() == 0 ? 1 : 0;
    for (size_t i = 0; i < stats->objData.size(); i++)
      if (stats->objData[i].migratable) stats->to_proc[i] = (stats->from_proc[i] + shift) % n;
  }
};

static void registerRescaleNextPeLB() {
  LBRegisterBalancer<RescaleNextPeLB>("RescaleNextPeLB", "test balancer of lbrescale: every Cell to the next PE");
}

class Tally : public CBase_Tally {
  CkCounter counter;                  // -refuseregion
  PersistentHandle channel = nullptr;  // -refusepersistent
  int newestArrival = 0;
  bool hookRan = false;  // requestStepHook

public:
  Tally() {
    CkRescaleOnRequest(CkCallback(CkIndex_Tally::arrived(nullptr), thisProxy[CkMyPe()]));
  }

  // CkRescaleOnRequest's callback.
  void arrived(CkDataMsg *m) {
    const int seq = *(int *)m->getData();
    delete m;
    if (seq <= newestArrival)
      CkAbort("Tally on PE %d: request %d arrived after request %d\n", CkMyPe(), seq,
              newestArrival);
    if (CkRescaleArmed() < seq)
      CkAbort("Tally on PE %d: request %d arrived with CkRescaleArmed() %d\n", CkMyPe(), seq,
              CkRescaleArmed());
    newestArrival = seq;
  }

  // syncSteps: expected steps resumed together, or -1.
  void verify(int pass, int armed, int announced, int syncSteps) {
    if (CmiRescalePass() != pass)
      CkAbort("Tally on PE %d: CmiRescalePass() is %d, expected %d\n", CkMyPe(),
              CmiRescalePass(), pass);
    if (armed >= 0 && CkRescaleArmed() != armed)
      CkAbort("Tally on PE %d: CkRescaleArmed() is %d, expected %d\n", CkMyPe(),
              CkRescaleArmed(), armed);
    // At quiescence every PE has resumed its last step.
    if (armed == 0 && LBManager::Object()->stepRescale() != 0)
      CkAbort("Tally on PE %d: the last step's request %d is still set after its resume\n",
              CkMyPe(), LBManager::Object()->stepRescale());
    if (newestArrival != announced)
      CkAbort("Tally on PE %d: newest request arrived %d, expected %d\n", CkMyPe(),
              newestArrival, announced);
    if (syncSteps >= 0 && LBManager::Object()->syncResumeSteps() != syncSteps)
      CkAbort("Tally on PE %d: %d steps resumed together, expected %d\n",
              CkMyPe(), LBManager::Object()->syncResumeSteps(), syncSteps);
    int n[2] = {1, 0};
    contribute(sizeof(n), n, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, verified), mainProxy));
  }

  // A Converse persistent channel from this PE to PE 0, or a counter of the
  // persistent family owned by this branch, kept until dropPersistent or exit.
  void makePersistent(bool makeCounter) {
    if (makeCounter) counter = CkCounter(1);
    else channel = CmiCreatePersistent(0, 1024);
    mainProxy.persistentMade();
  }

  void dropPersistent() {
    if (channel == nullptr) {
      counter.destroy(CkCallback(CkIndex_Main::persistentMade(), mainProxy));
      return;
    }
    CmiDestroyPersistent(channel);
    // Its receiving end on PE 0 goes with a message.
    CkStartQD(CkCallback(CkIndex_Main::persistentMade(), mainProxy));
  }

  // At the first step that carries a request, from this PE's MigrationDone
  // function: Cells first .. first+count-1 open their migration window.
  void requestStepHook(int first, int count) {
    LBManager::Object()->AddMigrationDoneFn([this, first, count] {
      if (hookRan || LBManager::Object()->stepRescale() == 0) return;
      hookRan = true;
      for (int i = first; i < first + count; i++) cellProxy[i].open();
    });
  }

  void slowRequestStep() {
    LBManager::Object()->AddMigrationDoneFn([] {
      const double start = CkWallTimer();
      while (LBManager::Object()->stepRescale() != 0 && CkWallTimer() - start < 1.0) {}
    });
  }

  void asyncHere() {
    _lb_args.lbAsync() = true;
    mainProxy.persistentMade();
  }

  void requestHere() {
    CkRescaleRequest(CkNumPes(), nullptr, CkCallback(CkCallback::ignore));
    CkExit(0);  // one PE: PE 0 may request
  }

  // -zcpup: this PE's arrivals keep their zero-copy pup gets unissued
  void parkGets() {
    CkZcPupTestParkGets(true);
    contribute(CkCallback(CkReductionTarget(Main, zcParked), mainProxy));
  }

  void unparkGets() {
    int parked = CkZcPupTestParked();
    CkZcPupTestParkGets(false);
    contribute(sizeof(int), &parked, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, zcUnparked), mainProxy));
  }
};

#include "lbrescale.def.h"
