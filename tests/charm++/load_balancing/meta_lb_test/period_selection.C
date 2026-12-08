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

#include <string.h>
#include "period_selection.decl.h"

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_TestArray arrayProxy;
/*readonly*/ bool countMigrations;

#define MAX_ITER 100
#define ITER_MOD 10
#define DEFAULT_LOAD 32
#define OBJS_PER_PE 8
#define EMPTY_PE_HOLD_MS 100

class Main : public CBase_Main {
private:
  int iteration;
  int migrations;
  bool emptyPe;
  int minSteps;
  CProxy_StepCount stepCount;
public:
  Main(CkArgMsg* msg) : iteration(0), migrations(0), emptyPe(false), minSteps(0) {
    countMigrations = true;
    for (int a = 1; a < msg->argc; a++) {
      if (!strcmp(msg->argv[a], "-anylb")) countMigrations = false;
      if (!strcmp(msg->argv[a], "-emptype")) emptyPe = true;
      if (!strcmp(msg->argv[a], "-steps") && a + 1 < msg->argc) minSteps = atoi(msg->argv[++a]);
    }
    delete msg;
    if (CkNumPes() == 1) emptyPe = false;
    if (minSteps > 0) stepCount = CProxy_StepCount::ckNew();
    if (emptyPe) {
      // OBJS_PER_PE elements on every PE except PE 0
      arrayProxy = CProxy_TestArray::ckNew();
      for (int i = 0; i < (CkNumPes() - 1) * OBJS_PER_PE; i++)
        arrayProxy[i].insert(1 + i % (CkNumPes() - 1));
      arrayProxy.doneInserting();
    } else {
      arrayProxy = CProxy_TestArray::ckNew(CkNumPes() * OBJS_PER_PE);
    }
    arrayProxy.balance(iteration);
  }

  static void thirdIteration(void* arg, double t) { arrayProxy.balance(2); }

  void resume() {
    CkStartQD(CkCallback(CkIndex_Main::next(), mainProxy));
  }

  void next() {
    iteration++;
    if (iteration == 2 && emptyPe) {
      // Elements contribute MetaBalancer statistics from iteration 1 on. PE 0,
      // which has none, contributes when its no-object timer (10 ms) fires:
      // holding iteration 2 lets that contribution complete the reduction, so
      // PE 0 can handle the result before its own registration (#4343).
      CcdCallFnAfter(thirdIteration, NULL, EMPTY_PE_HOLD_MS);
    } else if (iteration < MAX_ITER) {
      arrayProxy.balance(iteration);
    } else if (minSteps > 0) {
      stepCount.report();
    } else {
      finish();
    }
  }

  // counts: the largest number of steps a PE resumed, and minus the smallest
  void steps(int n, int counts[]) {
    CkPrintf("PEs resumed %d to %d balancing steps\n", -counts[1], counts[0]);
    if (counts[0] != -counts[1]) CkAbort("PEs resumed different numbers of balancing steps\n");
    if (counts[0] < minSteps) CkAbort("Fewer balancing steps than -steps asks for\n");
    finish();
  }

  void finish() {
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
public:
  TestArray() : load(DEFAULT_LOAD) {
    usesAtSync = true;
    usesAutoMeasure = false;
  }
  TestArray(CkMigrateMessage* msg) { delete msg; }

  void balance(int iteration) {
    // Cause artificial imbalance every ITER_MOD iterations
    // This should trigger MetaBalancer to run the balancer
    if (iteration && iteration % ITER_MOD == 0) {
      load = CkMyPe();
    }
    AtSync();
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
