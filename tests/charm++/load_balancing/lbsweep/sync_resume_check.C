// Deterministically checks LBManager::syncResumeSteps() on every PE across
// element configurations (all-AtSync, pinned, bound, un-pinned aux, SpECTRE
// single-trigger, pinned trigger, and dynamic setMigratable toggle).
//
// Uses modelled loads (usesAutoMeasure = false) and uneven initial placement
// (PackedMap leaves the upper half of PEs empty at startup) with zero timing
// dependence.
#include "sync_resume_check.decl.h"
#include "LBManager.h"
#include <cstdlib>
#include <cstring>

/* readonly */ CProxy_Main mainProxy;
/* readonly */ int mode;
/* readonly */ int numSteps;

enum Mode {
  MODE_ATSYNC = 0,   // all elements usesAtSync=true, migratable -> expect 0
  MODE_PINNED = 1,   // AtSync + non-AtSync setMigratable(false) -> expect 0
  MODE_AUX = 2,      // AtSync + non-AtSync migratable helpers -> expect steps
  MODE_BOUND = 3,    // AtSync + non-AtSync helpers bound via bindTo -> expect 0
  MODE_TRIGGER = 4,  // non-AtSync migratable + 1 pinned AtSync trigger -> expect steps
  MODE_TRIGPIN = 5,  // non-AtSync pinned + 1 pinned AtSync trigger -> expect 0
  MODE_TOGGLE = 6,   // AtSync + non-AtSync helpers toggled migratable on step 2 only -> expect 1
};

static const char* modeName[] = {
    "atsync", "pinned", "aux", "bound", "trigger", "trigpin", "toggle"};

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

  int expectedSyncSteps() const
  {
    if (mode == MODE_AUX || mode == MODE_TRIGGER) return numSteps;
    if (mode == MODE_TOGGLE) return numSteps > 2 ? 1 : 0;
    return 0;
  }

 public:
  Main(CkArgMsg* m)
  {
    mode = MODE_ATSYNC;
    numSteps = 4;
    int n = 4 * CkNumPes();
    for (int i = 1; i + 1 < m->argc; i += 2)
    {
      if (!strcmp(m->argv[i], "-mode")) mode = atoi(m->argv[i + 1]);
      else if (!strcmp(m->argv[i], "-steps")) numSteps = atoi(m->argv[i + 1]);
      else if (!strcmp(m->argv[i], "-n")) n = atoi(m->argv[i + 1]);
    }
    delete m;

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
    if (step == numSteps)
    {
      reporter.report();
      return;
    }
    if (mode == MODE_TOGGLE && (step == 2 || step == 3))
    {
      helper.setMig(step == 2);
      return;
    }
    work.doStep(step++);
  }

  void toggled() { work.doStep(step++); }

  void stepDone()
  {
    if (mode == MODE_TRIGGER || mode == MODE_TRIGPIN)
      CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
    else
      lbDone();
  }

  void quiet() { trigger[0].go(); }

  void reported(int /*k*/, int* v)
  {
    const int syncMax = v[0], syncMin = -v[1];
    const int stepMax = v[2], stepMin = -v[3];
    const int expect = expectedSyncSteps();
    CkPrintf("sync_resume_check: mode=%s steps=%d syncResumeSteps min=%d max=%d "
             "(expect %d) lbstep min=%d max=%d\n",
             modeName[mode], numSteps, syncMin, syncMax, expect, stepMin, stepMax);
    if (syncMin != expect || syncMax != expect)
      CkAbort("sync_resume_check: FAIL mode=%s syncResumeSteps min=%d max=%d expected=%d",
              modeName[mode], syncMin, syncMax, expect);
    if (expect > 0 && (stepMin != numSteps || stepMax != numSteps))
      CkAbort("sync_resume_check: FAIL mode=%s lbstep min=%d max=%d expected=%d",
              modeName[mode], stepMin, stepMax, numSteps);
    CkExit();
  }
};

class Work : public CBase_Work
{
  double curLoad = 0.01;
 public:
  Work()
  {
    usesAutoMeasure = false;
    usesAtSync = (mode != MODE_TRIGGER && mode != MODE_TRIGPIN);
    if (mode == MODE_TRIGPIN) setMigratable(false);
  }
  Work(CkMigrateMessage* m) : CBase_Work(m) { usesAutoMeasure = false; }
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
    if (usesAtSync) AtSync();
    else contribute(CkCallback(CkReductionTarget(Main, stepDone), mainProxy));
  }
  void ResumeFromSync() override
  {
    contribute(CkCallback(CkReductionTarget(Main, stepDone), mainProxy));
  }
};

class Helper : public CBase_Helper
{
 public:
  Helper()
  {
    usesAutoMeasure = false;
    usesAtSync = false;
    if (mode == MODE_PINNED || mode == MODE_TOGGLE) setMigratable(false);
  }
  Helper(CkMigrateMessage* m) : CBase_Helper(m) { usesAutoMeasure = false; }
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
  void ResumeFromSync() override { mainProxy.lbDone(); }
};

class Reporter : public CBase_Reporter
{
 public:
  Reporter() {}
  void report()
  {
    LBManager* lb = LBManager::Object();
    int v[4] = {lb->syncResumeSteps(), -lb->syncResumeSteps(), lb->step(), -lb->step()};
    contribute(sizeof(v), v, CkReduction::max_int,
               CkCallback(CkReductionTarget(Main, reported), mainProxy));
  }
};

#include "sync_resume_check.def.h"
