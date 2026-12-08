// This program is designed to artificially test MetaBalancer period
// selection. It creates a chare array which calls AtSync() repeatedly and
// specifies its own custom load so we can control what MetaBalancer sees.

// Every ITER_MOD iterations, each array element sets its load to the value of
// CkMyPe(), which will cause load to look imbalanced to MetaBalancer. This
// should cause MetaBalancer to trigger LB. After migration, each element sets
// its load back to balanced until the next imbalanced iteration occurs.

// Because of this we expect MetaBalancer to trigger load balancing once every
// ITER_MOD iterations (with some delay as MetaBalancer determines trends).

// NOTE: This test must be run with RotateLB to ensure that when MetaBalancer
// triggers LB, every chare is migrated, and the number of chares per PE remains
// constant.
//
// With -emptype (3 or more PEs), PE 0 starts with no elements, so after each
// RotateLB step a different PE has none. The load then always looks
// imbalanced and MetaBalancer triggers LB more often, about every 8
// iterations; the run checks for at least the number of migrations expected
// without an empty PE.
//
// With -anylb (for +MetaLBModelDir, where MetaBalancer's random forest model
// picks the strategy and +balancer is ignored) migrations are not counted:
// the strategy may move only some elements. The run then checks that all
// MAX_ITER iterations complete.
//
// With -steps S every PE must also have resumed the same number of balancing
// steps by the end, and at least S.
//
// With -arrive (with -emptype and -anylb), in the second iteration after the
// first balancing step one element moves itself (migrateMe) to the PE that
// step left without elements, and finishes that iteration without AtSync. No
// PE has sampled since the step when it arrives, and its next AtSync must take
// the index the others take: its new PE must credit it with index 1. Main
// finds the PE by a reduction, and starts the iteration when the element has
// reported its arrival.
//
// Every run checks MetaBalancer's sample index: an element is constructed on a
// PE whose index is still -1 (no PE reports itself empty before the elements
// exist), and until the first balancing step PE 0 has contributed exactly the
// index of the iteration that just reached quiescence (the next one if it has
// no elements, since it is asked for it ahead). A run that makes no progress
// for 60 s aborts and names the iteration.

#include <string.h>
#include "period_selection.decl.h"
#include "MetaBalancer.h"

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_TestArray arrayProxy;
/*readonly*/ bool countMigrations;

#define MAX_ITER 100
#define ITER_MOD 10
#define DEFAULT_LOAD 32
#define OBJS_PER_PE 8
#define WATCHDOG_MS 60000

class Main : public CBase_Main {
private:
  int iteration;
  int migrations;
  bool emptyPe;
  int minSteps;
  int watchedIteration;
  int arriveStage;  // -arrive: 0 off, 1 waiting for a step, 2 step seen, 3 moving, 4 done
  CProxy_StepCount stepCount;
public:
  Main(CkArgMsg* msg) : iteration(0), migrations(0), emptyPe(false), minSteps(0), watchedIteration(-1), arriveStage(0) {
    countMigrations = true;
    for (int a = 1; a < msg->argc; a++) {
      if (!strcmp(msg->argv[a], "-anylb")) countMigrations = false;
      if (!strcmp(msg->argv[a], "-emptype")) emptyPe = true;
      if (!strcmp(msg->argv[a], "-arrive")) arriveStage = 1;
      if (!strcmp(msg->argv[a], "-steps") && a + 1 < msg->argc) minSteps = atoi(msg->argv[++a]);
    }
    delete msg;
    if (CkNumPes() == 1) emptyPe = false;
    if (arriveStage && (!emptyPe || countMigrations))
      CkAbort("period_selection: -arrive needs -emptype, -anylb and 3 or more PEs\n");
    if (minSteps > 0 || arriveStage) stepCount = CProxy_StepCount::ckNew();
    if (emptyPe) {
      // OBJS_PER_PE elements on every PE except PE 0
      arrayProxy = CProxy_TestArray::ckNew();
      for (int i = 0; i < (CkNumPes() - 1) * OBJS_PER_PE; i++)
        arrayProxy[i].insert(1 + i % (CkNumPes() - 1));
      arrayProxy.doneInserting();
    } else {
      arrayProxy = CProxy_TestArray::ckNew(CkNumPes() * OBJS_PER_PE);
    }
    CcdCallFnAfter(watchdog, this, WATCHDOG_MS);
    arrayProxy.balance(iteration);
  }

  // Aborts unless an iteration completed since the last check.
  static void watchdog(void* arg, double t) {
    Main* m = (Main*)arg;
    if (m->iteration == m->watchedIteration)
      CkAbort("period_selection: no progress in %d s, in iteration %d of %d\n",
              WATCHDOG_MS / 1000, m->iteration, MAX_ITER);
    m->watchedIteration = m->iteration;
    CcdCallFnAfter(watchdog, m, WATCHDOG_MS);
  }

  // Until the first balancing step, iteration j samples index j, and index 0
  // is not contributed.
  void checkSampleIndex() {
    if (LBManager::Object()->resumeEpoch() != 0 || iteration == 0) return;
    const int expected = emptyPe ? iteration + 1 : iteration;
    const int finished = MetaBalancer::Object()->get_finished_iteration();
    if (finished != expected)
      CkAbort("period_selection: after iteration %d PE 0 has contributed sample index %d, "
              "expected %d\n", iteration, finished, expected);
  }

  void resume() {
    CkStartQD(CkCallback(CkIndex_Main::next(), mainProxy));
  }

  void next() {
    checkSampleIndex();
    iteration++;
    if (arriveStage == 1 && LBManager::Object()->resumeEpoch() >= 1) {
      arriveStage = 2;
    } else if (arriveStage == 2) {
      arriveStage = 3;
      stepCount.findEmptyPe();
      return;
    }
    if (iteration < MAX_ITER) {
      arrayProxy.balance(iteration);
    } else if (minSteps > 0) {
      stepCount.report();
    } else {
      finish();
    }
  }

  // -arrive: pe is the highest PE without elements, or -1.
  void emptyPeIs(int pe) {
    if (pe < 0) CkAbort("period_selection: -arrive found no PE without elements\n");
    arrayProxy[0].moveTo(pe);
  }

  // -arrive: the element is on its new PE, which credited it with index.
  void arrived(int index, int pe) {
    if (index != 1)
      CkAbort("period_selection: element 0 arrived on PE %d, which has no other elements, "
              "in iteration %d and was credited sample index %d, expected 1\n",
              pe, iteration, index);
    arriveStage = 4;
    arrayProxy.balance(iteration);
  }

  // counts: the largest number of steps a PE resumed, and minus the smallest
  void steps(int n, int counts[]) {
    CkPrintf("PEs resumed %d to %d balancing steps\n", -counts[1], counts[0]);
    if (counts[0] != -counts[1]) CkAbort("PEs resumed different numbers of balancing steps\n");
    if (counts[0] < minSteps) CkAbort("Fewer balancing steps than -steps asks for\n");
    finish();
  }

  void finish() {
    if (arriveStage && arriveStage != 4)
      CkAbort("period_selection: -arrive made no move: no balancing step in time\n");
    int expected_migrations = MAX_ITER / ITER_MOD;
    if (MAX_ITER % ITER_MOD == 0) {
      expected_migrations--;
    }
    if (CkNumPes() == 1) {
      expected_migrations = 0;
    }
    if (!countMigrations) {
      CkPrintf("Completed %d iterations\n", iteration);
    } else if (emptyPe ? migrations < expected_migrations
                       : migrations != expected_migrations) {
      CkAbort("Did not do expected number of migrations!\n");
    }
    CkExit();
  }

  void migrated() {
    migrations++;
    CkPrintf("On iteration %i, migrations done: %i\n", iteration, migrations);
  }
};

class StepCount : public CBase_StepCount {
public:
  void findEmptyPe() {
    int pe = LBManager::Object()->GetObjDataSz() == 0 ? CkMyPe() : -1;
    contribute(sizeof(int), &pe, CkReduction::max_int,
               CkCallback(CkReductionTarget(Main, emptyPeIs), mainProxy));
  }

  void report() {
    int resumed = LBManager::Object()->resumeEpoch();
    int counts[2] = {resumed, -resumed};
    contribute(sizeof(counts), counts, CkReduction::max_int,
               CkCallback(CkReductionTarget(Main, steps), mainProxy));
  }
};

class TestArray : public CBase_TestArray {
private:
  int load;
  bool moved;  // -arrive: finish the iteration of the move without AtSync
public:
  TestArray() : load(DEFAULT_LOAD), moved(false) {
    usesAtSync = true;
    usesAutoMeasure = false;
    const int index = MetaBalancer::Object()->get_iteration();
    if (index != -1)
      CkAbort("period_selection: element %d created on PE %d, whose sample index is "
              "already %d\n", thisIndex, CkMyPe(), index);
  }
  TestArray(CkMigrateMessage* msg) { delete msg; }

  void balance(int iteration) {
    if (moved) {
      moved = false;
      contribute(CkCallback(CkReductionTarget(Main, resume), mainProxy));
      return;
    }
    // Cause artificial imbalance every ITER_MOD iterations
    // This should trigger MetaBalancer to run the balancer
    if (iteration && iteration % ITER_MOD == 0) {
      load = CkMyPe();
    }
    AtSync();
  }

  void moveTo(int pe) {
    moved = true;
    migrateMe(pe);
  }

  void ckJustMigrated() override {
    CBase_TestArray::ckJustMigrated();
    if (moved) mainProxy.arrived(MetaBalancer::Object()->get_iteration(), CkMyPe());
  }

  void ResumeFromSync() {
    contribute(CkCallback(CkReductionTarget(Main, resume), mainProxy));
  }

  void resetLoad() {
    load = DEFAULT_LOAD;
  }

  // This is called by the RTS when AtSync is called and ready to do LB
  virtual void UserSetLBLoad() {
    setObjTime(load);
  }

  virtual void pup(PUP::er& p) {
    p | load;
    p | moved;

    if (p.isUnpacking()) {
      // When migration occurs, set all loads to balanced to make it appear
      // as though load balancing worked. MetaLB will not trigger again until
      // load becomes imbalanced.
      resetLoad();
      // Inform main that a migration occured
      if (countMigrations)
        contribute(CkCallback(CkReductionTarget(Main, migrated), mainProxy));
    }
  }
};

#include "period_selection.def.h"
