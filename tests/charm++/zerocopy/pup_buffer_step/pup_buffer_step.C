/* pup_buffer_step: an array element that migrates with pup_buffer data to a
 * PE of another process is in a window until that PE's zero-copy gets have
 * landed and its arrival's work is done (issue #4687; cell M124 zcPupWindow
 * of doc/internals/feature-combinations.md). A load-balancing step's resume
 * that reaches the element in the window is given after the arrival's work,
 * once to each bound element; a migration by a message waits for the gets.
 * A second migration ordered in the window (a periodic step, a step joined
 * ahead with AtSync(0), ckMigrate by a direct call, or one from
 * ckJustMigrated while the step's resume still waits) aborts with
 * [combo M124].
 *
 * Usage: pup_buffer_step <mode>   (period, migrateme: +balancer RotateLB;
 *        atsync0, justmigrated_step, bound_resume, resume_migrate,
 *        resume_migrate_bound: +balancer NextPeLB;
 *        dist: +balancer NextPeDistLB +LBSyncResume)
 *
 * Element 0 of array A, with N bytes in pup_buffer (the unpacking allocator
 * zero-fills the buffer, so the bytes tell whether the data has landed),
 * starts on PE src (1, or 0 with 2 PEs). The Probe group parks every PE's
 * zero-copy pup gets (CkZcPupTestParkGets) before anything moves; parked gets
 * are not counted for quiescence. The element's pup aborts when it is packed
 * with its data not landed, so a migration in the window that the runtime
 * does not refuse fails there.
 *
 *   period   the element does not call AtSync; once the gets are parked, the
 *            Probe sets a load-balancing period (LBManager::SetLBPeriod, as
 *            +LBPeriod does) and RotateLB moves the element at every step.
 *            The step after the one that moved it orders it again in the
 *            window: the run must abort with the message of cell M124 (the
 *            Makefile's expect_abort).
 *   atsync0  the element calls AtSync(0) twice, joining two steps; the test's
 *            CentralLB NextPeLB moves it to the next PE at the first, and the
 *            second, which it has joined already, orders it again in the
 *            window: the run must abort with a message of cell M124. A step
 *            resumed together (the default) waits for the arrival, so the
 *            message is the one for a resume that waits; under
 *            +LBNoSyncResume it is the one for data still arriving.
 *   inline_migrate  Main moves the element with migrateMe; once it has
 *            arrived with parked gets, the Probe on its new PE calls its
 *            [inline] entry method moveNow, which runs at once and calls
 *            ckMigrate back to the source, a direct migration: the run must
 *            abort with the same message.
 *   migrateme  as inline_migrate, but moveNow calls migrateMe, which sends
 *            the element a message: it waits for the gets, which the Probe
 *            releases from a message it sends itself after the call (queued
 *            behind the element's; it checks the element's waits); the
 *            element then moves with its data. (Run also with +balancer
 *            RotateLB loaded: the arrival of a migrateMe is one the balancer
 *            does not count.)
 *   justmigrated  Main moves the element with migrateMe; once it has
 *            arrived with parked gets the Probe releases them, and the
 *            element's ckJustMigrated calls ckMigrate to the next PE, which
 *            is made at once: the data has landed and no step's resume waits.
 *   justmigrated_step  the element calls AtSync() once and NextPeLB moves it
 *            to the next PE; the step's resume reaches it there with its gets
 *            parked and waits for the arrival. At quiescence the Probe checks
 *            that, and releases the gets; the element's ckJustMigrated then
 *            calls ckMigrate before its ResumeFromSync: the run must abort
 *            with the message of cell M124 for a resume that waits.
 *   dist     the element calls AtSync() once; the test's DistBaseLB
 *            NextPeDistLB moves it to the next PE under the move ledger (a
 *            step resumed together: +LBSyncResume). The step ends with the
 *            gets parked, and its resume reaches the element on its new PE
 *            and waits: at quiescence it must not have had ResumeFromSync.
 *            After the release, its ResumeFromSync there ends the run.
 *   bound_resume  array B is bound to A (B's element 0 shares A's record and
 *            has pup_buffer data too), and element 0 of array C, not bound,
 *            is on PE 0; all three use AtSync. A's and B's elements join a
 *            step with AtSync(0); C's does not yet, so the step waits. Main
 *            moves A's element with migrateMe (B's goes with it; an arrival
 *            the balancer does not count). Once both have unpacked with their
 *            gets parked and the run is quiet, C's element joins; the test's
 *            NextPeLB moves nothing in this mode, and the new PE's resume
 *            reaches A's and B's elements with their gets parked. At
 *            quiescence then, neither may have had ResumeFromSync, and the
 *            resume must have reached both (they are no longer in the step).
 *            At quiescence after the release, each element of the three
 *            arrays must have had ResumeFromSync exactly once.
 *   resume_migrate  as justmigrated_step; after the ResumeFromSync that
 *            waited for the arrival, Main orders migrateMe to the next PE at
 *            quiescence (the manual's rule: the program's own
 *            synchronization after ResumeFromSync before an element moves).
 *            The element, its data landed, migrates, and its next arrival
 *            ends the run.
 *   resume_migrate_bound  as bound_resume, but on the new PE the first of
 *            A's and B's ResumeFromSync calls ckMigrate while the other's
 *            resume still waits: the run must abort with the message of cell
 *            M124 for a resume that waits, which CkLocMgr::emigrate gives
 *            before the element is packed (M129 resumeDirectMove refuses any
 *            ckMigrate from ResumeFromSync too).
 *
 * In every mode, an element that arrived from another process must have had
 * ckJustMigrated before its ResumeFromSync.
 *
 * In one process the migrations need no gets (pup_buffer passes the
 * pointer), and every mode passes with nothing parked.
 */
#include "pup_buffer_step.decl.h"
#include "LBManager.h"
#include "CentralLB.h"
#include "DistBaseLB.h"
#include <cstdlib>
#include <cstring>
#include <string>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_Probe probe;
/*readonly*/ int mode;
/*readonly*/ int srcPe;
/*readonly*/ int dstPe;

enum Mode {
  PERIOD,
  ATSYNC0,
  INLINE_MIGRATE,
  MIGRATEME,
  JUSTMIGRATED,
  JUSTMIGRATED_STEP,
  DIST,
  BOUND_RESUME,
  RESUME_MIGRATE,
  RESUME_MIGRATE_BOUND,
  NMODES
};
static const char* modeNames[NMODES] = {"period",       "atsync0",           "inline_migrate", "migrateme",
                                        "justmigrated", "justmigrated_step", "dist",           "bound_resume",
                                        "resume_migrate", "resume_migrate_bound"};
static const char* arrayNames[3] = {"A", "B", "C"};  // by the elements' tag
static bool boundMode() { return mode == BOUND_RESUME || mode == RESUME_MIGRATE_BOUND; }
static const size_t N = 1 << 20;

static void* zeroAlloc(size_t n) {
  void* b = nullptr;
#ifdef _WIN32
  b = malloc(n);  // Windows runs one process: no gets, alignment does not matter
#else
  if (posix_memalign(&b, 64, n) != 0) b = nullptr;
#endif
  if (b == nullptr) CkAbort("pup_buffer_step: no memory\n");
  memset(b, 0, n);
  return b;
}
static char pattern(size_t i) { return (char)(1 + (i * 131) % 251); }
static bool landed(const char* d) {
  if (d == nullptr) return false;
  for (size_t i = 0; i < N; i++)
    if (d[i] != pattern(i)) return false;
  return true;
}

// A run that stops making progress (a lost resume, a step that never ends)
// aborts naming its phase instead of running into the CI time limit. It
// aborts only a run that has stopped: no check waits for it, and a passing
// run ends long before it.
static const char* phase = "start";
static void watchdog(void*, double) {
  CkAbort("pup_buffer_step %s: no progress after 120 s (phase: %s)\n", modeNames[mode], phase);
}

class Main : public CBase_Main {
  enum State { WAIT, HELD, RELEASED, DONE };
  CProxy_A a, b, c;  // bound_resume: B bound to A; C's element on PE 0
  State state = WAIT;
  int heldPe = -1, arrivals = 0;
  int resumes[3] = {0, 0, 0};  // bound_resume: ResumeFromSync calls per array
  bool gets = false;
  bool resumedOnce = false;  // resume_migrate

  void done() {
    state = DONE;
    phase = "done";
    if (mode == PERIOD) probe.stopLB();
    CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }

public:
  Main(CkArgMsg* m) {
    std::string which = m->argc > 1 ? m->argv[1] : "";
    delete m;
    mode = -1;
    for (int k = 0; k < NMODES; k++)
      if (which == modeNames[k]) mode = k;
    if (mode < 0)
      CkAbort("usage: pup_buffer_step period|atsync0|inline_migrate|migrateme|justmigrated|justmigrated_step|dist|"
              "bound_resume|resume_migrate|resume_migrate_bound\n");
    if (CkNumPes() < 2) {
      CkPrintf("pup_buffer_step %s: needs 2 PEs or more; nothing to test\n", modeNames[mode]);
      CkExit();
      return;
    }
    srcPe = CkNumPes() > 2 ? 1 : 0;
    dstPe = srcPe + 1;
    mainProxy = thisProxy;
    probe = CProxy_Probe::ckNew();
    a = CProxy_A::ckNew(0, CkArrayOptions());
    a[0].insert(0, srcPe);
    a.doneInserting();
    if (boundMode()) {
      CkArrayOptions bo;
      bo.bindTo(a);
      b = CProxy_A::ckNew(1, bo);
      b[0].insert(1, srcPe);
      b.doneInserting();
      c = CProxy_A::ckNew(2, CkArrayOptions());
      c[0].insert(2, 0);
      c.doneInserting();
    }
    CkPrintf("pup_buffer_step %s: %d PEs in %d processes, element on PE %d\n", modeNames[mode], CkNumPes(),
             CkNumNodes(), srcPe);
    CcdCallFnAfter(watchdog, nullptr, 120000.0);
    CkStartQD(CkCallback(CkIndex_Main::created(), thisProxy));
  }

  void created() { probe.park(); }

  void parked() {
    phase = "first move";
    if (mode == PERIOD) probe.startLB();
    else if (mode == ATSYNC0) a[0].joinTwice();
    else if (mode == DIST || mode == JUSTMIGRATED_STEP || mode == RESUME_MIGRATE) a[0].syncOnce();
    else if (boundMode()) {
      phase = "A's and B's elements joining the step";
      a[0].syncAsync();
      b[0].syncAsync();
      CkStartQD(CkCallback(CkIndex_Main::boundJoined(), thisProxy));
    } else
      a[0].move(dstPe);
  }

  // bound_resume: the step waits for C's element; A's moves, B's with it
  void boundJoined() {
    phase = "move of A's and B's elements";
    a[0].move(dstPe);
  }

  // bound_resume: both have unpacked on dst (with gets: parked); C's element
  // joins, and the step resumes everywhere
  void boundArrived() {
    phase = "step resuming";
    c[0].syncAsync();
    CkStartQD(CkCallback(CkIndex_Main::boundStepped(), thisProxy));
  }

  void boundStepped() {
    if (resumes[2] != 1)
      CkAbort("pup_buffer_step %s: C's element had %d ResumeFromSync calls when the step was over, not 1\n",
              modeNames[mode], resumes[2]);
    if (!gets) {  // one process: A's and B's elements resumed with the step
      boundDone();
      return;
    }
    if (resumes[0] + resumes[1] != 0)
      CkAbort("pup_buffer_step %s: ResumeFromSync before the zero-copy pup data landed (A %d, B %d)\n",
              modeNames[mode], resumes[0], resumes[1]);
    phase = "step resumed with the gets parked";
    probe[dstPe].checkResumeParked(a.ckGetArrayID(), b.ckGetArrayID(), true);
  }

  void boundRelease() {
    phase = "released, waiting for A's and B's resumes";
    probe.release();
    CkStartQD(CkCallback(CkIndex_Main::boundDone(), thisProxy));
  }

  void boundDone() {
    for (int t = 0; t < 3; t++)
      if (resumes[t] != 1)
        CkAbort("pup_buffer_step %s: array %s's element had %d ResumeFromSync calls by quiescence, not 1 (%s)\n",
                modeNames[mode], arrayNames[t], resumes[t], gets ? "after the release of the parked gets" : "no gets");
    state = DONE;
    quiet();
  }

  // bound_resume: an element's ResumeFromSync
  void resumedEl(int tag, int pe) {
    const int want = tag == 2 ? 0 : dstPe;
    if (pe != want)
      CkAbort("pup_buffer_step %s: array %s's element resumed on PE %d, not %d\n", modeNames[mode], arrayNames[tag],
              pe, want);
    if (++resumes[tag] > 1)
      CkAbort("pup_buffer_step %s: array %s's element had a second ResumeFromSync\n", modeNames[mode],
              arrayNames[tag]);
  }

  // From the element's unpacking pup; g: it came from another process.
  void arriving(int pe, bool g, CmiUInt8 id) {
    arrivals++;
    gets = gets || g;
    if (boundMode()) {
      if (pe != dstPe || arrivals > 2)
        CkAbort("pup_buffer_step %s: arrival %d, on PE %d; expected A's and B's elements on PE %d\n", modeNames[mode],
                arrivals, pe, dstPe);
      if (arrivals == 2) {
        phase = "A's and B's elements unpacked";
        CkStartQD(CkCallback(CkIndex_Main::boundArrived(), thisProxy));
      }
      return;
    }
    if (state == RELEASED) {  // a move after the release, with the element's data
      if (mode != DIST && mode != JUSTMIGRATED_STEP) done();
      return;
    }
    if (state != WAIT) return;
    if (mode == INLINE_MIGRATE || mode == MIGRATEME) {
      // the arrival's gets are parked (in another process): ckMigrate aborts,
      // migrateMe's message waits with the element's messages
      state = RELEASED;
      phase = mode == INLINE_MIGRATE ? "ckMigrate with the gets parked" : "migrateMe with the gets parked";
      probe[pe].migrateInline(a.ckGetArrayID(), srcPe, mode == INLINE_MIGRATE, id);
      return;
    }
    if (mode == JUSTMIGRATED) {
      // ckJustMigrated moves it on once the data has landed
      state = RELEASED;
      phase = "ckMigrate from ckJustMigrated";
      if (g) probe[pe].releaseParked();
      return;
    }
    if (!g) {
      if (CkNumNodes() == 1 && arrivals == 2) done();  // one process: two moves, no gets
      return;
    }
    if (mode == PERIOD || mode == ATSYNC0) {
      phase = "the next step's order with the gets parked";  // must abort
      return;
    }
    // dist, justmigrated_step, resume_migrate: the step's resume reaches the
    // element in the window
    probe[pe].checkParked();
  }

  void parkedSeen(int pe, int n) {
    if (state != WAIT || n == 0) return;  // an arrival whose gets were not parked
    state = HELD;
    heldPe = pe;
    phase = "held, waiting for quiescence";
    CkStartQD(CkCallback(CkIndex_Main::heldQuiet(), thisProxy));
  }

  // dist, justmigrated_step: the step is over with the element's gets parked,
  // and its resume waits on the element's new PE
  void heldQuiet() { probe[heldPe].checkResumeParked(a.ckGetArrayID(), a.ckGetArrayID(), false); }

  void stepHeld() {
    state = RELEASED;
    phase = mode == JUSTMIGRATED_STEP ? "released: ckMigrate from ckJustMigrated before ResumeFromSync"
                                      : "released, waiting for ResumeFromSync";
    probe.release();
  }

  // dist, justmigrated_step, resume_migrate: the element's ResumeFromSync, on
  // the PE the step moved it to
  void resumed(int pe) {
    if (pe != dstPe) CkAbort("pup_buffer_step %s: ResumeFromSync on PE %d, not %d\n", modeNames[mode], pe, dstPe);
    if (gets && (state == WAIT || state == HELD))
      CkAbort("pup_buffer_step %s: the step resumed the element before its zero-copy pup data landed\n",
              modeNames[mode]);
    if (mode == RESUME_MIGRATE) {  // it migrates on once every PE is out of the step; its next arrival ends the run
      if (resumedOnce) CkAbort("pup_buffer_step resume_migrate: a second ResumeFromSync\n");
      resumedOnce = true;
      phase = "resumed: migrateMe at quiescence";
      CkStartQD(CkCallback(CkIndex_Main::resumeQuiet(), thisProxy));
      return;
    }
    done();
  }

  void resumeQuiet() { a[0].move((dstPe + 1) % CkNumPes()); }

  void quiet() {
    if (mode == RESUME_MIGRATE && (!resumedOnce || arrivals != 2))
      CkAbort("pup_buffer_step resume_migrate: %d arrivals, ResumeFromSync %s\n", arrivals,
              resumedOnce ? "run" : "not run");
    const char* what = !gets           ? "no gets: one process"
                       : boundMode()   ? "each bound element resumed once, after its zero-copy gets"
                       : mode == DIST  ? "the step's resume waited for the zero-copy gets"
                       : mode == RESUME_MIGRATE
                           ? "the step's resume waited for the zero-copy gets; migrateMe after it was made"
                       : mode == JUSTMIGRATED
                           ? "ckMigrate from ckJustMigrated made once the first arrival's zero-copy gets landed; the "
                             "second arrival is not waited for"
                           : "the second move came after the zero-copy gets";
    CkPrintf("pup_buffer_step %s: PASS (%d arrivals; %s)\n", modeNames[mode], arrivals, what);
    CkExit();
  }
};

// atsync0, justmigrated_step: every element to the next PE; bound_resume:
// every element stays
class NextPeLB : public CBase_NextPeLB {
public:
  NextPeLB(const CkLBOptions& opt) : CBase_NextPeLB(opt) { lbname = "NextPeLB"; }
  NextPeLB(CkMigrateMessage* m) : CBase_NextPeLB(m) {}
  void work(LDStats* stats) override {
    const int n = (int)stats->nprocs();
    const int shift = boundMode() ? 0 : 1;
    for (size_t i = 0; i < stats->objData.size(); i++) stats->to_proc[i] = (stats->from_proc[i] + shift) % n;
  }
};

// A DistBaseLB that migrates every migratable object to the next PE. Under the
// migration ledger (a step resumed together) DistBaseLB does not read
// migrates_expected. A PE assembles its statistics when its copy of
// DistBaseLB's barrierDone broadcast runs, and an element that another PE
// has already migrated here can register first (immigrate is expedited). It
// would then be in these statistics and be ordered to migrate again while its
// zero-copy pup data is still arriving ([combo M124]). So, as in DistributedLB
// and DiffusionLB, a reduction ensures every PE's statistics are taken before
// any PE orders a migration.
class NextPeDistLB : public CBase_NextPeDistLB {
public:
  NextPeDistLB(const CkLBOptions& opt) : CBase_NextPeDistLB(opt) { lbname = "NextPeDistLB"; }
  NextPeDistLB(CkMigrateMessage* m) : CBase_NextPeDistLB(m) {}
  void Strategy(const LDStats* const) override {
    if (!LBManager::Object()->syncResumeStep())
      CkAbort("pup_buffer_step dist: run with +LBSyncResume (a step resumed together, which the move ledger needs)\n");
    contribute(CkCallback(CkReductionTarget(NextPeDistLB, statsTaken), thisProxy));
  }
  void statsTaken() {
    const LDStats* const s = &myStats;
    int n = 0;
    for (const LDObjData& o : s->objData)
      if (o.migratable) n++;
    LBMigrateMsg* msg = new (n, 0, 0, 0) LBMigrateMsg;
    msg->n_moves = n;
    int k = 0;
    for (const LDObjData& o : s->objData)
      if (o.migratable) {
        MigrateInfo& m = msg->moves[k++];
        m.index = -1;
        m.obj = o.handle;
        m.from_pe = CkMyPe();
        m.to_pe = (CkMyPe() + 1) % CkNumPes();
      }
    migrates_expected = 0;
    ProcessMigrationDecision(msg);
  }
};

static void registerNextPeLB() {
  LBRegisterBalancer<NextPeLB>("NextPeLB", "test balancer of pup_buffer_step: every element to the next PE");
  LBRegisterBalancer<NextPeDistLB>("NextPeDistLB",
                                   "test DistBaseLB of pup_buffer_step: every element to the next PE");
}

// Parks every PE's zero-copy pup gets and releases them; checks the element.
class Probe : public CBase_Probe {
public:
  Probe() {}
  void park() {
    CkZcPupTestParkGets(true);
    contribute(CkCallback(CkReductionTarget(Main, parked), mainProxy));
  }
  void release() { CkZcPupTestParkGets(false); }
  void startLB() { LBManager::SetLBPeriod(0.05); }
  void stopLB() { LBManager::SetLBPeriod(1e9); }
  void checkParked() { mainProxy.parkedSeen(CkMyPe(), CkZcPupTestParked()); }
  // justmigrated: the element's gets are parked here; release them
  void releaseParked() {
    if (CkZcPupTestParked() == 0) CkAbort("pup_buffer_step %s: no gets parked on PE %d\n", modeNames[mode], CkMyPe());
    CkZcPupTestParkGets(false);
  }
  // inline_migrate, migrateme: a direct call into the element, which runs at once
  void migrateInline(CkArrayID aid, int toPe, bool direct, CmiUInt8 id) {
    CProxy_A(aid)[0].moveNow(toPe, direct);
    // migrateme: queued after the element's message from migrateMe
    if (!direct) {
      thisProxy[CkMyPe()].releaseAfterMigrateMe(aid, id);
      return;
    }
    if (CkZcPupTestParked() == 0) return;  // no gets (one process): the element has gone
    CkAbort("pup_buffer_step inline_migrate: ckMigrate of the element with its gets parked on PE %d returned\n",
            CkMyPe());
  }
  // dist, justmigrated_step, bound_resume, at quiescence after the step with
  // the gets parked here: the resume reached the elements (no longer in the
  // step), which wait for their data
  void checkResumeParked(CkArrayID aid, CkArrayID bid, bool bound) {
    if (CkZcPupTestParked() == 0) CkAbort("pup_buffer_step %s: no gets parked on PE %d\n", modeNames[mode], CkMyPe());
    const CkArrayID ids[2] = {aid, bid};
    for (int t = 0; t < (bound ? 2 : 1); t++) {
      ArrayElement* e = CProxy_CkArray(ids[t]).ckLocalBranch()->lookup(CkArrayIndex1D(0));
      if (e == nullptr)
        CkAbort("pup_buffer_step %s: array %s's element is not on PE %d\n", modeNames[mode], arrayNames[t], CkMyPe());
      if (e->AtSyncStepInFlight())
        CkAbort("pup_buffer_step %s: the step's resume did not reach array %s's element on PE %d\n", modeNames[mode],
                arrayNames[t], CkMyPe());
    }
    if (bound) mainProxy.boundRelease();
    else mainProxy.stepHeld();
  }
  // migrateme: migrateMe's message, queued before this one, waits for the
  // gets; release them
  void releaseAfterMigrateMe(CkArrayID aid, CmiUInt8 id) {
    CkLocMgr* mgr = CProxy_ArrayBase(aid).ckLocMgr();
    auto it = mgr->bufferedActiveRgetMsgs.find(id);
    if (it == mgr->bufferedActiveRgetMsgs.end()) return;  // no gets (one process): nothing to release
    if (it->second.empty())
      CkAbort("pup_buffer_step migrateme: migrateMe's message does not wait for the gets on PE %d\n", CkMyPe());
    if (CkZcPupTestParked() == 0) CkAbort("pup_buffer_step migrateme: no gets parked on PE %d\n", CkMyPe());
    CkZcPupTestParkGets(false);
  }
};

// resume_migrate_bound: the first ResumeFromSync of the bound pair on this PE
// orders the migration
static thread_local bool pairMigrationOrdered = false;

class A : public CBase_A {
  char* d = nullptr;
  int hops = 0;  // arrivals so far
  int tag = 0;   // 0 for array A; bound_resume: 1 for B, 2 for C
  bool fromOtherProcess = false;
  bool justMigrated = false;  // not pupped: false after every unpack

public:
  A(int t) : tag(t) {
    d = (char*)zeroAlloc(N);
    for (size_t i = 0; i < N; i++) d[i] = pattern(i);
    usesAtSync = mode == ATSYNC0 || mode == DIST || mode == JUSTMIGRATED_STEP || mode == RESUME_MIGRATE || boundMode();
  }
  A(CkMigrateMessage* m) : CBase_A(m) {}
  ~A() { free(d); }

  void move(int pe) { migrateMe(pe); }
  void moveNow(int pe, bool direct) {
    if (direct) ckMigrate(pe);
    else migrateMe(pe);
  }
  void joinTwice() {
    AtSync(0);
    AtSync(0);
  }
  void syncOnce() { AtSync(); }
  void syncAsync() { AtSync(0); }
  void ResumeFromSync() {
    // a resume that waited for the arrival comes after ckJustMigrated
    if (fromOtherProcess && !justMigrated)
      CkAbort("pup_buffer_step %s: array %s's element resumed on PE %d before its ckJustMigrated\n", modeNames[mode],
              arrayNames[tag], CkMyPe());
    if (mode == DIST || mode == JUSTMIGRATED_STEP || mode == RESUME_MIGRATE) mainProxy.resumed(CkMyPe());
    if (boundMode()) mainProxy.resumedEl(tag, CkMyPe());
    // resume_migrate_bound: a ckMigrate with a bound partner whose resume
    // still waits: must abort with M124's message (emigrate, before the pack)
    if (mode == RESUME_MIGRATE_BOUND && fromOtherProcess && tag != 2 && !pairMigrationOrdered) {
      pairMigrationOrdered = true;
      ckMigrate((CkMyPe() + 1) % CkNumPes());
    }
  }
  void ckJustMigrated() {
    if (!landed(d)) CkAbort("pup_buffer_step: ckJustMigrated before the element's data landed\n");
    justMigrated = true;
    // a migration at once from here; nothing may touch the element after it.
    // justmigrated_step: before the step's ResumeFromSync, which waits for
    // this arrival (with gets; in one process the resume comes later)
    if ((mode == JUSTMIGRATED || (mode == JUSTMIGRATED_STEP && fromOtherProcess)) && hops == 1)
      ckMigrate((CkMyPe() + 1) % CkNumPes());
  }

  void pup(PUP::er& p) {
    if (p.isPacking() && !landed(d))
      CkAbort("pup_buffer_step %s: the element is packed on PE %d for another migration with its zero-copy pup "
              "data not landed\n",
              modeNames[mode], CkMyPe());
    int from = CkMyPe();
    p | from;
    p | hops;
    p | tag;
    p.pup_buffer(d, N, zeroAlloc, free);
    if (p.isPacking()) d = nullptr;  // the runtime frees it once the new PE has it
    if (p.isUnpacking()) {
      hops++;
      fromOtherProcess = CkNodeOf(from) != CkMyNode();
      mainProxy.arriving(CkMyPe(), fromOtherProcess, CkMigratable::ckGetID());
    }
  }
};

#include "pup_buffer_step.def.h"
