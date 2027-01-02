// MetaBalancer closes a sample index on a PE once every element there that
// uses AtSync has sampled it. The AtSync elements (OBJS_PER_PE per PE) call
// AtSync once per iteration; in these runs some of them are non-migratable, or
// elements that do not use AtSync sit beside them. Every run must complete its
// MAX_ITER iterations:
//
//   -pin K   From iteration K on, the pinned elements (every OBJS_PER_PE-th
//            index) are non-migratable while the others sample: they call
//            setMigratable(false) in the ResumeFromSync of the iteration
//            before, skip AtSync when the iteration starts, and once the other
//            elements have sampled its index (at quiescence) call
//            setMigratable(true) and then AtSync. A language binding keeps an
//            element whose coroutine waits from migrating this way (charm4py).
//   -pinall  The pinned elements call setMigratable(false) in their
//            constructor, stay non-migratable, and call AtSync every
//            iteration.
//   -idle    A second array, one element per PE, does not use AtSync and
//            never calls it.
//   -drop    (with -pin K) In iteration K, element OBJS_PER_PE, pinned, is
//            destroyed instead of calling AtSync, after the other elements of
//            its PE have sampled the index: its departure must close the index.
//   -extra   (with -pin K) In iteration K, while the pinned elements wait,
//            Main inserts on every PE an element that uses AtSync and one that
//            does not, and at the next quiescence destroys the first kind. The
//            new AtSync element is credited for the open index, which must
//            still wait for the pinned element; the other is not counted.
//   -localclient  A group calls LBManager::AddLocalBarrierClient, which
//            +MetaLB refuses [combo M150].
//
// With +LBObjOnly the load balancing database counts only the migratable
// objects. An element's load is DEFAULT_LOAD, and CkMyPe() from every
// ITER_MOD-th iteration until it migrates, so MetaBalancer sees an imbalance
// and calls balancing steps. With more than one PE the run checks that every
// PE resumed the same number of steps, and at least one. A run that makes no
// progress for 60 s aborts and names the iteration.

#include <string.h>
#include "contributors.decl.h"

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_Worker workers;
/*readonly*/ int pinMode;   // 0 off, 1 -pin K, 2 -pinall
/*readonly*/ int pinFirst;  // -pin: K
/*readonly*/ bool dropMode;
/*readonly*/ bool localClient;

#define MAX_ITER 60
#define ITER_MOD 10
#define DEFAULT_LOAD 32
#define OBJS_PER_PE 8
#define WATCHDOG_MS 60000

static bool pinnedIndex(int index) { return pinMode != 0 && index % OBJS_PER_PE == 0; }

static bool pinIteration(int iteration) { return pinMode == 1 && iteration >= pinFirst; }

class Main : public CBase_Main {
  int iteration = 0;
  int watchedIteration = -1;
  CProxy_StepCount stepCount;
  bool extraMode = false;
  int extraPhase = 0;  // -extra: 1 inserted, 2 the AtSync ones destroyed
  CProxy_Extra extras;

public:
  Main(CkArgMsg* msg) {
    pinMode = 0;
    pinFirst = -1;
    dropMode = false;
    localClient = false;
    bool idle = false;
    for (int a = 1; a < msg->argc; a++) {
      if (!strcmp(msg->argv[a], "-pin") && a + 1 < msg->argc) {
        pinMode = 1;
        pinFirst = atoi(msg->argv[++a]);
      } else if (!strcmp(msg->argv[a], "-pinall")) {
        pinMode = 2;
      } else if (!strcmp(msg->argv[a], "-idle")) {
        idle = true;
      } else if (!strcmp(msg->argv[a], "-drop")) {
        dropMode = true;
      } else if (!strcmp(msg->argv[a], "-extra")) {
        extraMode = true;
      } else if (!strcmp(msg->argv[a], "-localclient")) {
        localClient = true;
      }
    }
    delete msg;
    if (pinMode == 1 && (pinFirst < 1 || pinFirst >= MAX_ITER))
      CkAbort("contributors: -pin K needs 1 <= K < %d\n", MAX_ITER);
    if ((dropMode || extraMode) && pinMode != 1)
      CkAbort("contributors: -drop and -extra need -pin K\n");
    if (dropMode && CkNumPes() < 2) CkAbort("contributors: -drop needs 2 or more PEs\n");
    mainProxy = thisProxy;
    workers = CProxy_Worker::ckNew(CkNumPes() * OBJS_PER_PE);
    if (idle) CProxy_Idle::ckNew(CkNumPes());
    if (extraMode) {
      extras = CProxy_Extra::ckNew();
      extras.doneInserting();
    }
    stepCount = CProxy_StepCount::ckNew();
    CkPrintf("contributors: %d AtSync elements, %s, %s\n", CkNumPes() * OBJS_PER_PE,
             pinMode == 1 ? "pinned in some iterations (-pin)"
                          : pinMode == 2 ? "some pinned throughout (-pinall)" : "none pinned",
             idle ? "and one element per PE without AtSync (-idle)" : "no other elements");
    CcdCallFnAfter(watchdog, this, WATCHDOG_MS);
    start();
  }

  static void watchdog(void* arg, double t) {
    Main* m = (Main*)arg;
    if (m->iteration == m->watchedIteration)
      CkAbort("contributors: no progress in %d s, in iteration %d of %d\n", WATCHDOG_MS / 1000,
              m->iteration, MAX_ITER);
    m->watchedIteration = m->iteration;
    CcdCallFnAfter(watchdog, m, WATCHDOG_MS);
  }

  void start() {
    workers.step(iteration);
    // The pinned elements wait until the others have sampled this index.
    if (pinIteration(iteration)) CkStartQD(CkCallback(CkIndex_Main::late(), mainProxy));
  }

  // Called at quiescence in a pinned iteration: every element but the pinned
  // ones has sampled its index.
  void late() {
    if (extraMode && iteration == pinFirst && extraPhase < 2) {
      extraPhase++;
      for (int pe = 0; pe < CkNumPes(); pe++) {
        if (extraPhase == 1) {
          extras[2 * pe].insert(true, pe);
          extras[2 * pe + 1].insert(false, pe);
        } else {
          // It never calls AtSync: it must not be left to hold a step.
          extras[2 * pe].ckDestroy();
        }
      }
      if (extraPhase == 1) extras.doneInserting();
      CkStartQD(CkCallback(CkIndex_Main::late(), mainProxy));
      return;
    }
    workers.late(iteration);
  }

  void resume() { CkStartQD(CkCallback(CkIndex_Main::next(), mainProxy)); }

  void next() {
    if (++iteration < MAX_ITER)
      start();
    else
      stepCount.report();
  }

  // counts: the largest number of steps a PE resumed, and minus the smallest
  void steps(int n, int counts[]) {
    CkPrintf("contributors: %d iterations; PEs resumed %d to %d balancing steps\n", iteration,
             -counts[1], counts[0]);
    if (counts[0] != -counts[1]) CkAbort("contributors: PEs resumed different numbers of steps\n");
    if (CkNumPes() > 1 && counts[0] < 1) CkAbort("contributors: no balancing step\n");
    CkExit();
  }
};

class StepCount : public CBase_StepCount {
public:
  StepCount() {
    if (localClient) LBManager::Object()->AddLocalBarrierClient((Chare*)this, [] {});
  }
  void report() {
    const int resumed = LBManager::Object()->resumeEpoch();
    int counts[2] = {resumed, -resumed};
    contribute(sizeof(counts), counts, CkReduction::max_int,
               CkCallback(CkReductionTarget(Main, steps), mainProxy));
  }
};

class Worker : public CBase_Worker {
  int load = DEFAULT_LOAD;
  int iteration = -1;    // the last one started
  bool waiting = false;  // -pin: pinned, AtSync not called yet this iteration

public:
  Worker() {
    usesAtSync = true;
    usesAutoMeasure = false;
    if (pinMode == 2 && pinnedIndex(thisIndex)) setMigratable(false);
  }
  Worker(CkMigrateMessage* msg) { delete msg; }

  void step(int iteration) {
    this->iteration = iteration;
    if (iteration && iteration % ITER_MOD == 0) load = CkMyPe();
    if (pinIteration(iteration) && pinnedIndex(thisIndex)) {
      waiting = true;  // non-migratable since the last ResumeFromSync
      return;
    }
    AtSync();
  }

  void late(int iteration) {
    if (!waiting) return;
    waiting = false;
    if (dropMode && iteration == pinFirst && thisIndex == OBJS_PER_PE) {
      thisProxy[thisIndex].ckDestroy();  // leaves without sampling this index
      return;
    }
    setMigratable(true);
    AtSync();
  }

  void ResumeFromSync() override {
    if (pinIteration(iteration + 1) && pinnedIndex(thisIndex)) setMigratable(false);
    contribute(CkCallback(CkReductionTarget(Main, resume), mainProxy));
  }

  void UserSetLBLoad() override { setObjTime(load); }

  void pup(PUP::er& p) override {
    p | load;
    p | iteration;
    p | waiting;
    if (p.isUnpacking()) load = DEFAULT_LOAD;
  }
};

class Idle : public CBase_Idle {
public:
  Idle() {}
  Idle(CkMigrateMessage* msg) { delete msg; }
};

class Extra : public CBase_Extra {
public:
  Extra(bool atSync) { usesAtSync = atSync; }
  Extra(CkMigrateMessage* msg) { delete msg; }
};

#include "contributors.def.h"
