// A disk checkpoint started while an asynchronous load balancing step is in
// flight, then a restart from it.
//
//   ./ckpt_async <A|B> <ckptdir> +p4 [+LBAsync] +balancer GreedyRefineCentralGPULB
//   ./ckpt_async +p4 [+LBAsync] +balancer GreedyRefineCentralGPULB +restart <ckptdir>
//
// 8 elements, 12 iterations, each iteration a self-send. Loads are set
// (usesAutoMeasure = false): half the elements are hot and the hot half rotates
// by one element every 4 iterations, so the balancer moves elements.
// Iteration 4: AtSyncStart() joins a step, then every element contributes to a
// reduction whose target calls CkStartCheckpoint(dir, cb); cb broadcasts
// afterCheckpoint(). The checkpoint is written after the step ends.
//   A: the element calls AtSyncWait() right after contributing. It continues to
//      iteration 5 once it has been resumed and afterCheckpoint() has arrived.
//   B: the element waits for afterCheckpoint(), then calls AtSyncWait(). It
//      continues once resumed.
// (Calling ReadyMigrate(false) after AtSyncStart() in B would make the step
// wait for the checkpoint, which waits for the step: the manual's checkpoint
// paragraph says not to.)
// Iteration 8: AtSyncStart(); AtSyncWait(), a plain step, also after a restart.
// Iteration 12: a final reduction; main checks the data, the iteration counts
// and that an element moved, prints how many elements the step at iteration 8
// moved, and exits. With -move8 (given to a restart) it also aborts when that
// step moved none. A restart counts every restored element as moved
// (ckJustMigrated), so only the count at iteration 8 shows the restart's step.
// With -heavy-pe0 the elements on PE 0 carry the load at iteration 8 instead of
// the rotating half; whether a step can improve either depends on where the
// step at iteration 4 put the elements.
// With -pos each element gives its index as its position through lbPosition,
// which reaches a balancer that claims the position slot (SFCLB); without it
// SFCLB takes the array index, the same place on its curve.
// The first run runs all 12 iterations; a restart from the iteration-4
// checkpoint runs 5..12 again. Each element carries 1024 ints filled with a
// pattern of its index and checks them every iteration and at the end.
// A watchdog at 60 s prints main's and every element's state, then aborts.
#include <vector>
#include <cstring>
#include "ckpt_async.decl.h"

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_Elem elems;
/*readonly*/ int variant;

#define NELEM 8
#define NITER 12
#define NDATA 1024
#define WATCHDOG_MS 60000

enum Phase { RUNNING = 0, JOINED_AT4, WAIT_STEP_AT4, WAIT_CKPT_AT4, STEP_AT8, DONE };
static const char* phaseName[] = {"RUNNING", "JOINED_AT4", "WAIT_STEP_AT4(in AtSyncWait)",
                                  "WAIT_CKPT_AT4", "STEP_AT8", "DONE"};

static void abortFn(void*, double) { CkAbort("ckpt_async: no progress after the watchdog's report"); }

// This run's arguments; a restart does not run the constructor.
static bool hasArg(const char* a)
{
  for (char** v = CkGetArgv(); *v; v++)
    if (!strcmp(*v, a)) return true;
  return false;
}

class Main : public CBase_Main
{
  bool fresh;  // not pupped: false after a restart
  char dir[256];
  int ckptStarts = 0;
  double t0 = 0;

  static void watchdogFn(void* arg, double)
  {
    Main* m = (Main*)arg;
    CkPrintf("[WD] watchdog at %.1f s: main fresh=%d ckptStarts=%d; element states follow\n",
             CkWallTimer() - m->t0, (int)m->fresh, m->ckptStarts);
    elems.report();
    CcdCallFnAfter(abortFn, nullptr, 2000);  // after the reports have printed
  }

public:
  Main(CkArgMsg* m) : fresh(true)
  {
    if (m->argc < 3) CkAbort("usage: ckpt_async <A|B> <ckptdir>");
    variant = (m->argv[1][0] == 'B') ? 1 : 0;
    strncpy(dir, m->argv[2], sizeof(dir) - 1);
    dir[sizeof(dir) - 1] = 0;
    delete m;
    mainProxy = thisProxy;
    t0 = CkWallTimer();
    CkPrintf("[CK] variant %c, %d elements, %d iterations, %d PEs, dir %s\n", "AB"[variant],
             NELEM, NITER, CkNumPes(), dir);
    elems = CProxy_Elem::ckNew(NELEM);
    elems.iterate();
    CcdCallFnAfter(watchdogFn, this, WATCHDOG_MS);
  }
  Main(CkMigrateMessage* m) : CBase_Main(m), fresh(false) {}

  void pup(PUP::er& p) override
  {
    CBase_Main::pup(p);
    PUParray(p, dir, sizeof(dir));
    p | ckptStarts;
  }

  void startCkpt()
  {
    ckptStarts++;
    CkPrintf("[CK] starting checkpoint at %.3f s\n", CkWallTimer() - t0);
    CkStartCheckpoint(dir, CkCallback(CkIndex_Main::ckptDone(), mainProxy));
  }

  void ckptDone()
  {
    if (!fresh)
    {
      t0 = CkWallTimer();
      CkPrintf("[CK] restarted from checkpoint on %d PEs\n", CkNumPes());
      CcdCallFnAfter(watchdogFn, this, WATCHDOG_MS);
    }
    else
      CkPrintf("[CK] checkpoint written at %.3f s\n", CkWallTimer() - t0);
    elems.afterCheckpoint();
  }

  void finished(CkReductionMsg* m)
  {
    CkReduction::tupleElement* results = nullptr;
    int n = 0;
    m->toTuple(&results, &n);
    const int* r = (const int*)results[0].data;  // allOk, minIter, -maxIter, -maxMigrations
    const int moved8 = *(const int*)results[1].data;
    const int allOk = r[0], minIter = r[1], negMaxIter = r[2], negMaxMig = r[3];
    delete[] results;
    delete m;
    CkPrintf("[CK] final: allOk=%d iterations %d..%d, most migrations of one element %d, "
             "moved at iteration 8: %d\n",
             allOk, minIter, -negMaxIter, -negMaxMig, moved8);
    if (allOk != 1 || minIter != NITER || -negMaxIter != NITER)
      CkAbort("ckpt_async: final check failed");
    // The loads rotate, so with a balancer and more than one PE some element moves.
    if (CkNumPes() > 1 && -negMaxMig < 1)
      CkAbort("ckpt_async: no element migrated, so the steps tested nothing");
    if (moved8 == 0 && hasArg("-move8"))
      CkAbort("ckpt_async: the step at iteration 8 moved no element (-move8)");
    CkPrintf("[CK] PASS (%s)\n", fresh ? "first run" : "restart");
    CkExit();
  }
};

class Elem : public CBase_Elem
{
  int iter = 0;
  int migrations = 0;
  int movesAt8 = 0;  // arrivals from the step at iteration 8
  int phase = RUNNING;
  bool resumed4 = false;  // the iteration-4 step's ResumeFromSync happened
  bool ckptSeen = false;  // afterCheckpoint arrived
  std::vector<int> data;

  bool hot() const { return (thisIndex + iter / 4) % NELEM < NELEM / 2; }

  bool dataOk() const
  {
    if ((int)data.size() != NDATA) return false;
    for (int i = 0; i < NDATA; i++)
      if (data[i] != thisIndex * 100000 + i) return false;
    return true;
  }

  void next()
  {
    phase = RUNNING;
    thisProxy[thisIndex].iterate();
  }

public:
  Elem()
  {
    usesAtSync = true;
    usesAutoMeasure = false;
    data.resize(NDATA);
    for (int i = 0; i < NDATA; i++) data[i] = thisIndex * 100000 + i;
  }
  Elem(CkMigrateMessage* m) : CBase_Elem(m) {}

  void pup(PUP::er& p) override
  {
    CBase_Elem::pup(p);
    p | iter;
    p | migrations;
    p | movesAt8;
    p | phase;
    p | resumed4;
    p | ckptSeen;
    p | data;
  }

  void UserSetLBLoad() override
  {
    static const bool heavyPe0 = hasArg("-heavy-pe0");
    if (iter == 8 && heavyPe0)
      setObjTime(CkMyPe() == 0 ? 100.0 : 1.0);
    else
      setObjTime(hot() ? 100.0 : 1.0);
  }

  bool lbPosition(float pos[3]) override
  {
    static const bool givePos = hasArg("-pos");
    if (!givePos) return false;
    pos[0] = (float)thisIndex;
    pos[1] = pos[2] = 0.0f;
    return true;
  }

  void ckJustMigrated() override
  {
    CBase_Elem::ckJustMigrated();
    migrations++;
    if (iter == 8) movesAt8++;
  }

  void iterate()
  {
    iter++;
    if (!dataOk()) CkAbort("ckpt_async: element %d data corrupted at iteration %d", thisIndex, iter);
    if (iter == 4)
    {
      phase = JOINED_AT4;
      const AtSyncStatus s = AtSyncStart();
      if (s != AtSyncStatus::Started)
        CkAbort("ckpt_async: element %d: AtSyncStart at iteration 4 returned %d, not Started",
                thisIndex, (int)s);
      contribute(CkCallback(CkReductionTarget(Main, startCkpt), mainProxy));
      if (variant == 0)
      {
        phase = WAIT_STEP_AT4;
        AtSyncWait();
      }
      else
        phase = WAIT_CKPT_AT4;
      return;
    }
    if (iter == 8)
    {
      phase = STEP_AT8;
      AtSyncStart();
      AtSyncWait();
      return;
    }
    if (iter == NITER)
    {
      phase = DONE;
      int r[4] = {dataOk() ? 1 : 0, iter, -iter, -migrations};
      int moved8 = movesAt8;
      CkReduction::tupleElement t[] = {
          CkReduction::tupleElement(sizeof(r), r, CkReduction::min_int),
          CkReduction::tupleElement(sizeof(int), &moved8, CkReduction::sum_int)};
      CkReductionMsg* msg = CkReductionMsg::buildFromTuple(t, 2);
      msg->setCallback(CkCallback(CkIndex_Main::finished(nullptr), mainProxy));
      contribute(msg);
      return;
    }
    next();
  }

  void ResumeFromSync() override
  {
    if (!dataOk())
      CkAbort("ckpt_async: element %d data corrupted at resume, iteration %d", thisIndex, iter);
    if (iter == 4)
    {
      if (resumed4) CkAbort("ckpt_async: element %d resumed twice at iteration 4", thisIndex);
      resumed4 = true;
      if (variant == 0)
      {
        if (ckptSeen) next();
        else phase = WAIT_CKPT_AT4;
      }
      else
        next();
      return;
    }
    if (iter == 8)
    {
      next();
      return;
    }
    CkAbort("ckpt_async: element %d resumed at iteration %d", thisIndex, iter);
  }

  void afterCheckpoint()
  {
    if (ckptSeen) CkAbort("ckpt_async: element %d got afterCheckpoint twice", thisIndex);
    ckptSeen = true;
    if (variant == 0)
    {
      if (resumed4) next();
    }
    else
    {
      phase = WAIT_STEP_AT4;
      AtSyncWait();
    }
  }

  void report()
  {
    CkPrintf("[WD] element %d PE %d iter %d phase %s resumed4=%d ckptSeen=%d stepInFlight=%d "
             "migrations=%d\n",
             thisIndex, CkMyPe(), iter, phaseName[phase], (int)resumed4, (int)ckptSeen,
             (int)AtSyncStepInFlight(), migrations);
  }
};

#include "ckpt_async.def.h"
