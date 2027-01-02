// Quiet steps (CkStartQuietStep, manual "Quiet steps"): the program stops its
// own elements and starts the load balancing step itself; no element calls
// AtSync. Two migratable arrays A and B with usesAtSync false, fewer elements
// than PEs (empty PEs). Each iteration every element works, then the program
// starts a quiet step, and the step's done callback starts the next iteration;
// 5 steps in a row.
//
//   ./quiet_step [-start reduce|qd] [-steps 5] [-hook 0|1] [-expect rotate|any]
//                [-pinned 1] [-model 1] [-refuse atsync|twice|deliver|pupbuffer|insert|nodone|notpe0] +balancer <LB>
//
// -start reduce: every element contributes to a reduction whose target is the
//   Control group's branch on the last PE, which makes the call. -start qd:
//   Main makes the call from a quiescence detection callback.
// Checked: done runs exactly once per step, and then on every PE the barrier
// is at that step and no quiet step is in flight; no element ran an entry
// method while its PE's quiet step was in flight; with -expect rotate
// (RotateLB) every element is on the next PE after each step; with -hook 1
// every element's predictLBLoad ran once per step. With -pinned 1 a third
// array has one non-migratable element per PE, which runs an entry method
// inside every step (a callback sent from the barrier's begin receiver, which
// goes through the array's delivery path and its check): it must have run there
// once per step on every PE, with no abort. With -model 1 the elements set
// usesAutoMeasure false and their load with setObjTime in each iteration, with
// no UserSetLBLoad (the runtime does not ask for it at a quiet step). Each step
// that has not ended 120 s after it started aborts the run.
// -refuse rows end in an abort: atsync (an AtSync client exists, M136), twice
// (two calls for one step), deliver (a message to an element during the step;
// error-checking builds only, otherwise the run says it skipped), pupbuffer
// (an element with pup_buffer data migrates to another process, M141), insert
// (an array still being inserted into, M142), nodone and notpe0 (done is an
// empty callback, or a group element on the last PE: done must run on PE 0).
// The option refusals (+LBAsync
// M137, +MetaLB M138, +LBPeriod M139, +LBNoSyncResume M140) need no mode.
#include "quiet_step.decl.h"

#include <cstring>

#include "cksyncbarrier.h"

/* readonly */ CProxy_Main mainProxy;
/* readonly */ CProxy_Control controlProxy;
/* readonly */ CProxy_Elem elemA;
/* readonly */ CProxy_Elem elemB;
/* readonly */ CProxy_Pin pinProxy;
/* readonly */ int pinned;
/* readonly */ int modelLoads;
/* readonly */ int numSteps;
/* readonly */ int hookMode;
/* readonly */ int expectRotate;
/* readonly */ int refuseMode;
/* readonly */ int startMode;

enum { REFUSE_NONE, REFUSE_ATSYNC, REFUSE_TWICE, REFUSE_DELIVER, REFUSE_PUPBUFFER, REFUSE_INSERT, REFUSE_NODONE, REFUSE_NOTPE0 };
enum { R_VIOLATIONS, R_ROTATE_BAD, R_HOOK_BAD, R_COUNT, R_POKED, R_PINNED, R_MODEL_BAD, R_N };

static bool inQuietStep() { return LBManager::Object()->quietStepInFlight(); }

// A step that has not ended 120 s after it started aborts the run.
static int watchGen = 0;
static void watchdog(void* gen, double)
{
  if ((int)(intptr_t)gen == watchGen)
    CkAbort("quiet_step: a quiet step's done did not arrive within 120 s\n");
}

class Main : public CBase_Main
{
  int step = 0;
  bool waitingDone = false;
  int reports = 0;
  int sums[R_N] = {0};
  int elems = 0;

 public:
  Main(CkArgMsg* m)
  {
    numSteps = 5;
    hookMode = 0;
    expectRotate = 0;
    refuseMode = REFUSE_NONE;
    startMode = 0;
    pinned = 0;
    modelLoads = 0;
    int nA = CkNumPes() > 1 ? CkNumPes() / 2 : 1, nB = (CkNumPes() + 2) / 3;
    for (int i = 1; i + 1 < m->argc; i += 2)
    {
      const char *o = m->argv[i], *v = m->argv[i + 1];
      if (!strcmp(o, "-start")) startMode = !strcmp(v, "qd");
      else if (!strcmp(o, "-steps")) numSteps = atoi(v);
      else if (!strcmp(o, "-hook")) hookMode = atoi(v);
      else if (!strcmp(o, "-expect")) expectRotate = !strcmp(v, "rotate");
      else if (!strcmp(o, "-n")) nA = nB = atoi(v);
      else if (!strcmp(o, "-pinned")) pinned = atoi(v);
      else if (!strcmp(o, "-model")) modelLoads = atoi(v);
      else if (!strcmp(o, "-refuse"))
      {
        const char* names[] = {"", "atsync", "twice", "deliver", "pupbuffer", "insert", "nodone", "notpe0"};
        for (int r = 1; r < int(sizeof(names) / sizeof(names[0])); r++)
          if (!strcmp(v, names[r])) refuseMode = r;
        if (refuseMode == REFUSE_NONE) CkAbort("quiet_step: unknown -refuse %s\n", v);
      }
      else
        CkAbort("quiet_step: unknown option %s\n", o);
    }
    delete m;
    mainProxy = thisProxy;
    if (pinned) pinProxy = CProxy_Pin::ckNew(CkNumPes());
    controlProxy = CProxy_Control::ckNew();
    elemA = CProxy_Elem::ckNew(0, nA);
    elemB = CProxy_Elem::ckNew(1, nB);
    elems = nA + nB + (pinned ? CkNumPes() : 0);
    if (refuseMode == REFUSE_ATSYNC) CProxy_Client::ckNew(1);
    if (refuseMode == REFUSE_INSERT) CProxy_Elem::ckNew(0, CkArrayOptions());  // no doneInserting()
    CkPrintf("quiet_step: %d PEs, %d + %d elements, %d steps, start by %s\n", CkNumPes(), nA, nB,
             numSteps, startMode ? "quiescence" : "reduction");
    startIteration();
  }

  void startIteration()
  {
    CcdCallFnAfter(watchdog, (void*)(intptr_t)++watchGen, 120000);
    elemA.iterate(step);
    elemB.iterate(step);
    if (startMode == 1) CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }

  void quiet()
  {
    waitingDone = true;
    CkStartQuietStep(CkCallback(CkIndex_Main::stepDone(), thisProxy));
  }

  // The quiet step's done callback: once per step, after every PE left it.
  void stepDone()
  {
    if (startMode == 0)
    {
      if (waitingDone) CkAbort("quiet_step: done ran twice for step %d\n", step + 1);
    }
    else if (!waitingDone)
      CkAbort("quiet_step: done ran twice for step %d\n", step);
    waitingDone = true;
    step++;
    watchGen++;  // this step's watchdog is void
    controlProxy.check(step);
  }

  void checked()
  {
    waitingDone = false;
    if (step < numSteps)
      startIteration();
    else
    {
      elemA.finish();
      elemB.finish();
      if (pinned) pinProxy.finish();
    }
  }

  void report(int r[], int n)
  {
    for (int i = 0; i < R_N; i++) sums[i] += r[i];
    if (++reports < (pinned ? 3 : 2)) return;
    if (sums[R_COUNT] != elems)
      CkAbort("quiet_step: %d of %d elements reported\n", sums[R_COUNT], elems);
    if (refuseMode == REFUSE_DELIVER)
    {
#if CMK_ERROR_CHECKING
      CkAbort("quiet_step: a message reached an element during a quiet step, and nothing aborted\n");
#else
      CkPrintf("quiet_step: the delivery check needs a build with error checking; skipped\n");
      CkExit();
#endif
    }
    if (sums[R_VIOLATIONS] != 0)
      CkAbort("quiet_step: %d entry methods ran during a quiet step\n", sums[R_VIOLATIONS]);
    if (expectRotate && CkNumPes() > 1 && sums[R_ROTATE_BAD] != 0)
      CkAbort("quiet_step: %d element-steps not on the next PE after a RotateLB step\n",
              sums[R_ROTATE_BAD]);
    if (modelLoads && sums[R_MODEL_BAD] != 0)
      CkAbort("quiet_step: %d model loads reached the balancer changed\n", sums[R_MODEL_BAD]);
    if (hookMode && sums[R_HOOK_BAD] != 0)
      CkAbort("quiet_step: %d elements' predictLBLoad did not run once per step\n",
              sums[R_HOOK_BAD]);
    if (pinned && sums[R_PINNED] != numSteps * CkNumPes())
      CkAbort("quiet_step: the non-migratable elements ran %d times inside a quiet step, "
              "expected %d\n", sums[R_PINNED], numSteps * CkNumPes());
    CkPrintf("quiet_step: PASS, %d steps\n", numSteps);
    CkExit();
  }
};

class Control : public CBase_Control
{
  int arrays = 0;

 public:
  Control()
  {
    // -refuse deliver: PE 0's step has begun, and A[0] is still on PE 0 at the
    // first step, so the message runs while the step is in flight there.
    if (refuseMode == REFUSE_DELIVER && CkMyPe() == 0)
      CkSyncBarrier::object()->addBeginReceiver([] { elemA[0].poke(); });
    // -pinned: this PE's non-migratable element runs inside the step.
    if (pinned)
      CkSyncBarrier::object()->addBeginReceiver(
          [] { CkCallback(CkIndex_Pin::ping(), pinProxy[CkMyPe()]).send(); });
  }

  // -start reduce: both arrays' reductions end here, on the last PE.
  void iterDone()
  {
    if (++arrays < 2) return;
    arrays = 0;
    if (refuseMode == REFUSE_NODONE) CkStartQuietStep(CkCallback());
    else if (refuseMode == REFUSE_NOTPE0)  // this group element is on the last PE
      CkStartQuietStep(CkCallback(CkIndex_Control::start(), thisProxy[CkMyPe()]));
    else CkStartQuietStep(CkCallback(CkIndex_Main::stepDone(), mainProxy));
    if (refuseMode == REFUSE_TWICE) controlProxy[0].start();
  }

  void start() { CkStartQuietStep(CkCallback(CkIndex_Main::stepDone(), mainProxy)); }

  void check(int step)
  {
    CkSyncBarrier* b = CkSyncBarrier::object();
    if (inQuietStep() || b->stepInFlight() || b->epoch() != step)
      CkAbort("quiet_step: PE %d after done of step %d: quiet step %d, in a step %d, at step %d\n",
              CkMyPe(), step, (int)inQuietStep(), (int)b->stepInFlight(), b->epoch());
    contribute(CkCallback(CkIndex_Main::checked(), mainProxy));
  }
};

class Elem : public CBase_Elem
{
  int which = 0;
  int lastPe = -1;
  int violations = 0, rotateBad = 0, hookCalls = 0, poked = 0, modelBad = 0;
  char* buf = nullptr;  // -refuse pupbuffer: A[0]'s pup_buffer data
  static const int bufBytes = 4096;

 public:
  Elem(int w) : which(w)
  {
    usesAtSync = false;
    if (modelLoads) usesAutoMeasure = false;
    if (refuseMode == REFUSE_PUPBUFFER && which == 0 && thisIndex == 0)
      buf = (char*)calloc(bufBytes, 1);
  }
  Elem(CkMigrateMessage* m) : CBase_Elem(m)
  {
    if (modelLoads) usesAutoMeasure = false;  // not pupped
  }
  ~Elem() { free(buf); }

  void pup(PUP::er& p) override
  {
    p | which;
    p | lastPe;
    p | violations;
    p | rotateBad;
    p | hookCalls;
    p | modelBad;
    p | poked;
    bool hasBuf = buf != nullptr;
    p | hasBuf;
    if (hasBuf)
    {
      p.pup_buffer(buf, bufBytes);
      if (p.isPacking()) buf = nullptr;
    }
  }

  double predictLBLoad(double measured) override
  {
    if (hookMode) hookCalls++;
    if (modelLoads && measured != 1e-3 * (1 + thisIndex % 3)) modelBad++;
    return measured;
  }

  void iterate(int step)
  {
    if (inQuietStep()) violations++;
    if (step > 0 && lastPe >= 0 && CkMyPe() != (lastPe + 1) % CkNumPes()) rotateBad++;
    lastPe = CkMyPe();
    if (modelLoads) setObjTime(1e-3 * (1 + thisIndex % 3));
    double t0 = CkWallTimer();
    while (CkWallTimer() - t0 < 1e-4 * (1 + thisIndex % 3)) {}
    if (startMode == 0)
      contribute(CkCallback(CkReductionTarget(Control, iterDone), controlProxy[CkNumPes() - 1]));
  }

  void poke()
  {
    if (inQuietStep()) poked++;
  }

  void finish()
  {
    int r[R_N] = {0};
    r[R_VIOLATIONS] = violations;
    r[R_ROTATE_BAD] = rotateBad;
    r[R_HOOK_BAD] = hookMode && hookCalls != numSteps;
    r[R_MODEL_BAD] = modelBad;
    r[R_COUNT] = 1;
    r[R_POKED] = poked;
    contribute(sizeof(r), r, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, report), mainProxy));
  }
};

// -pinned: one non-migratable element per PE, which may run during a step.
class Pin : public CBase_Pin
{
  int inside = 0;

 public:
  Pin() { setMigratable(false); }
  Pin(CkMigrateMessage* m) : CBase_Pin(m) {}
  void ping()
  {
    if (inQuietStep()) inside++;
  }
  void finish()
  {
    int r[R_N] = {0};
    r[R_COUNT] = 1;
    r[R_PINNED] = inside;
    contribute(sizeof(r), r, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, report), mainProxy));
  }
};

// -refuse atsync: an element that uses AtSync, so its PE has a barrier client.
class Client : public CBase_Client
{
 public:
  Client() { usesAtSync = true; }
  Client(CkMigrateMessage* m) : CBase_Client(m) {}
};

#include "quiet_step.def.h"
