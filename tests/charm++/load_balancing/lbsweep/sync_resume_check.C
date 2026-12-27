// Deterministically checks LBManager::syncResumeSteps() on every PE across
// element configurations (all-AtSync, pinned, bound, un-pinned aux, SpECTRE
// single-trigger, pinned trigger, dynamic setMigratable toggle, and manual
// CkStartLB), under the default synchronized resume and under +LBNoSyncResume.
//
// It also checks the resume itself. Each process counts the moves that
// started (ckAboutToMigrate) and landed (the migration constructor) of every
// migratable element, in total and per destination PE. In one process with
// steps resumed together, every ResumeFromSync must see every move to its PE
// landed. (Only the PE's own: the destination reports an arrival when it
// registers the element, before the migration constructor runs, so another
// PE can resume while that constructor is still running on its thread.) Under
// +LBNoSyncResume the program prints how many resumes saw the totals differ, a
// count of moves anywhere still in transit that can include that window. At
// the end the job must have moved something,
// except in mode 5 (nothing is migratable) and with -needmove 0 (DistributedLB,
// whose decisions are randomized).
//
// With -setasync 1 Main calls CkLBSetAsync(true), which needs synchronized
// resume and aborts under +LBNoSyncResume [combo M93].
//
// With -stall 1 (mode 0, RotateLB, 2 PEs or more, run with
// +LBStallReportDelay 0) element 0 calls ReadyMigrate(false) after its first
// AtSync, so the move RotateLB orders for it stays in nextPe and no PE resumes
// the step. Main polls every 50 ms whether PE 0 and PE 1 have printed their
// stall reports (LBManager::arrivalWaitReportedForTest) and, once both have,
// tells element 0 to call ReadyMigrate(true). The poll only reads the flags.
//
// With -hold K (mode 0 or 4, 2 PEs or more) every Work element on PE 0 at step
// K calls ReadyMigrate(false): in mode 0 right after its AtSync, in mode 4
// before the trigger's AtSync. The moves the balancer orders from PE 0 then
// stay in nextPe. Main waits for quiescence and reduces, over the PEs, the
// steps each has resumed (LBManager::resumeEpoch, also per PE) and the ordered
// moves each holds (CkReportHeldLBMoves). Some element on PE 0 must hold a
// move, and the destination of each held move (its lbOrderedTo) must still be
// at K, since it waits for that arrival. The most steps resumed on any PE must
// be K when steps resume together (no PE resumes step K before the held moves
// land), K + 1 under +LBNoSyncResume (a PE that waits for none of them resumes
// it). Main then tells the elements to call ReadyMigrate(true) and the run
// goes on; step K + 1 starts only after that, since under +LBNoSyncResume
// every Work element can be handed back at step K and step K + 1's AtSync
// would reopen the held windows. PE 0 starts with most elements, so at step 0
// every balancer that improves the balance moves some of them.
//
// Uses modelled loads (usesAutoMeasure = false) and uneven initial placement
// (PackedMap leaves the upper half of PEs empty at startup) with zero timing
// dependence.
#include "sync_resume_check.decl.h"
#include "LBManager.h"
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <vector>

/* readonly */ CProxy_Main mainProxy;
/* readonly */ int mode;
/* readonly */ int numSteps;
/* readonly */ int expectSync;
/* readonly */ int stall;
/* readonly */ int hold;

// Per process: moves of this test's elements that started here and landed here,
// and per destination PE (PEs below kMaxPes).
static std::atomic<int> started{0}, landed{0};
static const int kMaxPes = 256;
static std::atomic<int> startedTo[kMaxPes], landedOn[kMaxPes];
// Per process: resumes that ran while a move was in transit (one process only).
static std::atomic<int> earlyResumes{0};

// From every ResumeFromSync.
static void checkResume(const char* who, int index)
{
  if (CkNumNodes() != 1) return;
  const int pe = CkMyPe();
  if (expectSync > 0)
  {
    if (pe >= kMaxPes) return;
    const int s = startedTo[pe].load(), l = landedOn[pe].load();
    if (s != l)
      CkAbort("sync_resume_check: FAIL %s(%d) resumed on PE %d with %d move(s) to it in transit "
              "(%d started, %d landed)",
              who, index, pe, s - l, s, l);
  }
  else if (started.load() != landed.load())
    earlyResumes++;
}

static void noteStarted(CkMigratable* elt)
{
  started++;
  const int to = elt->getCkLocRec()->lbOrderedTo;
  if (to >= 0 && to < kMaxPes) startedTo[to]++;
}

static void noteLanded()
{
  landed++;
  if (CkMyPe() < kMaxPes) landedOn[CkMyPe()]++;
}

enum Mode {
  MODE_ATSYNC = 0,   // all elements usesAtSync=true, migratable
  MODE_PINNED = 1,   // AtSync + non-AtSync setMigratable(false)
  MODE_AUX = 2,      // AtSync + non-AtSync migratable helpers
  MODE_BOUND = 3,    // AtSync + non-AtSync helpers bound via bindTo
  MODE_TRIGGER = 4,  // non-AtSync migratable + 1 pinned AtSync trigger
  MODE_TRIGPIN = 5,  // non-AtSync pinned + 1 pinned AtSync trigger
  MODE_TOGGLE = 6,   // AtSync + non-AtSync helpers toggled migratable on step 2
  MODE_MANUAL = 7,   // TurnManualLBOn + AtSync + CkStartLB from Main
};

static const char* modeName[] = {
    "atsync", "pinned", "aux", "bound", "trigger", "trigpin", "toggle", "manual"};

void syncResumeCheckInitProc(void)
{
  char** argv = CkGetArgv();
  for (int i = 1; argv[i] != nullptr && argv[i + 1] != nullptr; i++)
  {
    if (!strcmp(argv[i], "-mode") && atoi(argv[i + 1]) == MODE_MANUAL)
      TurnManualLBOn();
  }
}

// Uneven initial placement: puts elements on PEs 0..max(0, P/2 - 1), leaving
// the upper half of PEs (and in 3+ processes, the last process) empty.
class PackedMap : public CBase_PackedMap
{
 public:
  PackedMap() {}
  int procNum(int, const CkArrayIndex& idx) override
  {
    const int i = idx.data()[0];
    const int p = CkNumPes();
    if (p < 2) return 0;
    const int half = p / 2;
    return (i % 4 == 0) ? (i / 4) % half : 0;
  }
};

class Main : public CBase_Main
{
  CProxy_Work work;
  CProxy_Helper helper;
  CProxy_Trigger trigger;
  CProxy_Reporter reporter;
  int step = 0;
  int numWork = 0;
  int expectSyncArg = -1;
  bool needMove = true;
  bool setAsync = false;
  int reports = 0;
  bool holdReleased = false;  // -hold: the check ran and released the held moves
  bool holdNextWaits = false;  // -hold: step K + 1 waits for that

  static void stallPoll(void* arg, double)
  {
    static_cast<Main*>(arg)->reporter[1].askStall();
  }
  int totalStarted = 0, totalLanded = 0, totalEarly = 0;

  int expectedSyncSteps() const
  {
    if (expectSyncArg >= 0) return expectSyncArg;
    return _lb_args.syncResume() ? numSteps : 0;
  }

 public:
  Main(CkArgMsg* m)
  {
    mode = MODE_ATSYNC;
    numSteps = 4;
    stall = 0;
    hold = -1;
    int n = 4 * CkNumPes();
    for (int i = 1; i + 1 < m->argc; i += 2)
    {
      if (!strcmp(m->argv[i], "-mode")) mode = atoi(m->argv[i + 1]);
      else if (!strcmp(m->argv[i], "-steps")) numSteps = atoi(m->argv[i + 1]);
      else if (!strcmp(m->argv[i], "-n")) n = atoi(m->argv[i + 1]);
      else if (!strcmp(m->argv[i], "-expectsync")) expectSyncArg = atoi(m->argv[i + 1]);
      else if (!strcmp(m->argv[i], "-needmove")) needMove = atoi(m->argv[i + 1]) != 0;
      else if (!strcmp(m->argv[i], "-setasync")) setAsync = atoi(m->argv[i + 1]) != 0;
      else if (!strcmp(m->argv[i], "-stall")) stall = atoi(m->argv[i + 1]);
      else if (!strcmp(m->argv[i], "-hold")) hold = atoi(m->argv[i + 1]);
    }
    delete m;
    numWork = n;

    if (mode < MODE_ATSYNC || mode > MODE_MANUAL)
      CkAbort("sync_resume_check: invalid -mode %d", mode);
    if (stall && (mode != MODE_ATSYNC || CkNumPes() < 2))
      CkAbort("sync_resume_check: -stall needs -mode 0 and 2 PEs or more");
    if (hold >= 0 && ((mode != MODE_ATSYNC && mode != MODE_TRIGGER) || CkNumPes() < 2 ||
                      hold >= numSteps || stall))
      CkAbort("sync_resume_check: -hold K needs -mode 0 or 4, 2 PEs or more, K below -steps "
              "and no -stall");

    if (setAsync) CkLBSetAsync(true);
    expectSync = expectedSyncSteps();
    mainProxy = thisProxy;

    reporter = CProxy_Reporter::ckNew();
    CProxy_PackedMap map = CProxy_PackedMap::ckNew();
    CkArrayOptions wopts(n);
    wopts.setMap(map);
    work = CProxy_Work::ckNew(wopts);

    if (mode == MODE_PINNED || mode == MODE_AUX || mode == MODE_TOGGLE)
    {
      CkArrayOptions hopts(n);
      hopts.setMap(map);
      helper = CProxy_Helper::ckNew(hopts);
    }
    else if (mode == MODE_BOUND)
    {
      CkArrayOptions hopts(n);
      hopts.bindTo(work);
      helper = CProxy_Helper::ckNew(hopts);
    }

    if (mode == MODE_TRIGGER || mode == MODE_TRIGPIN)
    {
      trigger = CProxy_Trigger::ckNew();
      trigger[0].insert(0);
      trigger.doneInserting();
    }

    CkStartQD(CkCallback(CkIndex_Main::lbDone(), thisProxy));
  }

  void lbDone()
  {
    // -hold: step K + 1 starts only after the hold check has released the held
    // moves, since its AtSync would reopen their windows
    if (hold >= 0 && step == hold + 1 && !holdReleased)
    {
      holdNextWaits = true;
      return;
    }
    if (step == numSteps)
    {
      CkStartQD(CkCallback(CkIndex_Main::allQuiet(), thisProxy));
      return;
    }
    if (mode == MODE_TOGGLE && (step == 2 || step == 3))
    {
      helper.setMig(step == 2);
      return;
    }
    if (stall && step == 0) CcdCallFnAfter(stallPoll, this, 50.0);
    if (mode == MODE_ATSYNC && step == hold)
      CkStartQD(CkCallback(CkIndex_Main::holdQuiet(), thisProxy));
    work.doStep(step++);
  }

  // -hold: the step is stuck on the held moves, or resumed where it could be
  void holdQuiet() { reporter.holdCheck(); }

  void holdChecked(int k, int* v);  // after class Work

  void holdRelease()
  {
    work.release();
    holdReleased = true;
    // Under +LBNoSyncResume step K can be over everywhere already: start step
    // K + 1 once the released moves have landed.
    if (holdNextWaits)
    {
      holdNextWaits = false;
      CkStartQD(CkCallback(CkIndex_Main::lbDone(), thisProxy));
    }
  }

  // PE 1's flag; PE 0's is read here
  void stallSeen(bool pe1)
  {
    if (pe1 && LBManager::Object()->arrivalWaitReportedForTest())
      work[0].release();
    else
      CcdCallFnAfter(stallPoll, this, 50.0);
  }

  void allQuiet() { reporter.report(); }

  void readyForLB() { CkStartLB(); }

  void toggled() { work.doStep(step++); }

  void stepDone()
  {
    if (mode == MODE_TRIGGER || mode == MODE_TRIGPIN)
      CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
    else
      lbDone();
  }

  void quiet()
  {
    if (step - 1 == hold) CkStartQD(CkCallback(CkIndex_Main::holdQuiet(), thisProxy));
    trigger[0].go();
  }

  void reported(int /*k*/, int* v)
  {
    const int syncMax = v[0], syncMin = -v[1];
    const int stepMax = v[2], stepMin = -v[3];
    const int expect = expectSync;
    CkPrintf("sync_resume_check: mode=%s steps=%d syncResumeSteps min=%d max=%d "
             "(expect %d) lbstep min=%d max=%d\n",
             modeName[mode], numSteps, syncMin, syncMax, expect, stepMin, stepMax);
    if (syncMin != expect || syncMax != expect)
      CkAbort("sync_resume_check: FAIL mode=%s syncResumeSteps min=%d max=%d expected=%d",
              modeName[mode], syncMin, syncMax, expect);
    if (stepMin != numSteps || stepMax != numSteps)
      CkAbort("sync_resume_check: FAIL mode=%s lbstep min=%d max=%d expected=%d",
              modeName[mode], stepMin, stepMax, numSteps);
    if (++reports == 2) finish();
  }

  // Summed over the processes (rank 0 of each reports its process's counts).
  void counted(int /*k*/, int* v)
  {
    totalStarted = v[0];
    totalLanded = v[1];
    totalEarly = v[2];
    if (++reports == 2) finish();
  }

  void finish()
  {
    CkPrintf("sync_resume_check: mode=%s moves started=%d landed=%d\n", modeName[mode],
             totalStarted, totalLanded);
    if (totalStarted != totalLanded)
      CkAbort("sync_resume_check: FAIL mode=%s %d move(s) started but %d landed",
              modeName[mode], totalStarted, totalLanded);
    if (totalStarted == 0 && mode != MODE_TRIGPIN && needMove)
      CkAbort("sync_resume_check: FAIL mode=%s no element moved in %d steps", modeName[mode],
              numSteps);
    if (expectSync == 0 && CkNumNodes() == 1)
      CkPrintf("sync_resume_check: mode=%s %d resume(s) ran while a move was in transit\n",
               modeName[mode], totalEarly);
    CkExit();
  }
};

class Work : public CBase_Work
{
  double curLoad = 0.01;
  bool holding = false;  // closed its migration window (-stall, -hold)

  void holdWindow()
  {
    ReadyMigrate(false);
    holding = true;
  }

 public:
  Work()
  {
    usesAutoMeasure = false;
    usesAtSync = (mode != MODE_TRIGGER && mode != MODE_TRIGPIN);
    if (mode == MODE_TRIGPIN) setMigratable(false);
  }
  Work(CkMigrateMessage* m) : CBase_Work(m)
  {
    usesAutoMeasure = false;
    noteLanded();
  }
  void ckAboutToMigrate() override
  {
    CBase_Work::ckAboutToMigrate();
    noteStarted(this);
  }
  void pup(PUP::er& p) override
  {
    CBase_Work::pup(p);
    p | curLoad;
  }
  void UserSetLBLoad() override { setObjTime(curLoad); }
  void doStep(int s)
  {
    curLoad = 0.01 * (1 + (thisIndex + s) % 4);
    setObjTime(curLoad);
    if (mode == MODE_MANUAL)
    {
      AtSync();
      contribute(CkCallback(CkReductionTarget(Main, readyForLB), mainProxy));
    }
    else if (usesAtSync)
    {
      AtSync();
      if (stall && s == 0 && thisIndex == 0) holdWindow();
      if (s == hold && CkMyPe() == 0) holdWindow();
    }
    else
    {
      if (s == hold && CkMyPe() == 0) holdWindow();
      contribute(CkCallback(CkReductionTarget(Main, stepDone), mainProxy));
    }
  }
  void release()
  {
    if (!holding) return;
    holding = false;
    ReadyMigrate(true);
  }
  bool isHolding() const { return holding; }
  void ResumeFromSync() override
  {
    checkResume("Work", thisIndex);
    contribute(CkCallback(CkReductionTarget(Main, stepDone), mainProxy));
  }
};

// v: the most steps resumed on a PE, minus the fewest, the most moves held on a
// PE, then each PE's steps resumed. Every held move is checked at its
// destination: that PE waits for it, so it must not have resumed step K.
void Main::holdChecked(int k, int* v)
{
  CkAssert(k == 3 + CkNumPes());
  const int maxEpoch = v[0], minEpoch = -v[1], held = v[2];
  const int* epochOf = v + 3;
  const int expect = expectSync > 0 ? hold : hold + 1;
  int checked = 0;
  for (int i = 0; i < numWork; i++)
  {
    const Work* w = work[i].ckLocal();  // the holders are on PE 0, Main's PE
    if (w == nullptr || !w->isHolding()) continue;
    const int to = w->getCkLocRec()->lbOrderedTo;
    if (to < 0) continue;  // no move ordered for it
    checked++;
    if (epochOf[to] != hold)
      CkAbort("sync_resume_check: FAIL -hold %d: PE %d has resumed %d step(s) while the move "
              "of Work(%d) to it is held; expected %d",
              hold, to, epochOf[to], i, hold);
  }
  CkPrintf("sync_resume_check: -hold %d: at quiescence the PEs have resumed %d to %d "
           "step(s) (the most must be %d), one PE holds %d move(s), and the destinations "
           "of the %d held moves of PE 0's elements have resumed %d\n",
           hold, minEpoch, maxEpoch, expect, held, checked, hold);
  if (checked == 0)
    CkAbort("sync_resume_check: FAIL -hold %d: no move of PE 0's elements is held at step %d",
            hold, hold);
  if (maxEpoch != expect)
    CkAbort("sync_resume_check: FAIL -hold %d: a PE has resumed %d step(s) while a move of "
            "step %d is held; expected %d",
            hold, maxEpoch, hold, expect);
  holdRelease();
}

class Helper : public CBase_Helper
{
 public:
  Helper()
  {
    usesAutoMeasure = false;
    usesAtSync = false;
    if (mode == MODE_PINNED || mode == MODE_TOGGLE) setMigratable(false);
  }
  Helper(CkMigrateMessage* m) : CBase_Helper(m)
  {
    usesAutoMeasure = false;
    noteLanded();
  }
  void ckAboutToMigrate() override
  {
    CBase_Helper::ckAboutToMigrate();
    noteStarted(this);
  }
  void pup(PUP::er& p) override { CBase_Helper::pup(p); }
  void setMig(bool mig)
  {
    setMigratable(mig);
    contribute(CkCallback(CkReductionTarget(Main, toggled), mainProxy));
  }
};

class Trigger : public CBase_Trigger
{
 public:
  Trigger()
  {
    usesAutoMeasure = false;
    usesAtSync = true;
    setMigratable(false);
  }
  Trigger(CkMigrateMessage* m) : CBase_Trigger(m) { usesAutoMeasure = false; }
  void UserSetLBLoad() override { setObjTime(0.0); }
  void go() { AtSync(); }
  void ResumeFromSync() override
  {
    checkResume("Trigger", thisIndex);
    mainProxy.lbDone();
  }
};

class Reporter : public CBase_Reporter
{
 public:
  Reporter() {}
  void askStall() { mainProxy.stallSeen(LBManager::Object()->arrivalWaitReportedForTest()); }
  void holdCheck()
  {
    const int epoch = LBManager::Object()->resumeEpoch();
    std::vector<int> v(3 + CkNumPes(), 0);
    v[0] = epoch;
    v[1] = -epoch;
    v[2] = CkReportHeldLBMoves(0);
    v[3 + CkMyPe()] = epoch;
    contribute(v.size() * sizeof(int), v.data(), CkReduction::max_int,
               CkCallback(CkReductionTarget(Main, holdChecked), mainProxy));
  }
  void report()
  {
    LBManager* lb = LBManager::Object();
    int v[4] = {lb->syncResumeSteps(), -lb->syncResumeSteps(), lb->step(), -lb->step()};
    contribute(sizeof(v), v, CkReduction::max_int,
               CkCallback(CkReductionTarget(Main, reported), mainProxy));
    const bool first = CkMyRank() == 0;
    int c[3] = {first ? started.load() : 0, first ? landed.load() : 0,
                first ? earlyResumes.load() : 0};
    contribute(sizeof(c), c, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, counted), mainProxy));
  }
};

#include "sync_resume_check.def.h"
