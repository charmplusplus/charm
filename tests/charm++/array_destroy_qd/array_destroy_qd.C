/* Quiescence detection after a chare array is destroyed.
 *
 * Part 1 (argv[1] rounds, default 20): an array with one element on PE 0 is
 * created, doneInserting is called, and as soon as the element exists the
 * array is destroyed whole and quiescence detection is started. The array's
 * own messages (remoteDoneInserting, AddToInactiveList) can reach a PE after
 * that PE has destroyed the array. Before the fix they stayed buffered in the
 * group table and quiescence never came.
 *
 * Part 2: every PE inserts an element into the last array, which is already
 * destroyed on every PE. The insert is dropped, no element is constructed, and
 * quiescence still comes.
 *
 * A 10 s timer aborts if a quiescence does not come. */
#include "array_destroy_qd.decl.h"
#include <cstdlib>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_Inserter inserters;

static int pendingStep = -1;
static void watchdog(void* arg, double) {
  if (pendingStep == (int)(intptr_t)arg)
    CkAbort("array_destroy_qd: step %d: no quiescence after 10 s\n", pendingStep);
}
static void armWatchdog(int step) {
  pendingStep = step;
  CcdCallFnAfter(watchdog, (void*)(intptr_t)step, 10000.0);
}

class Main : public CBase_Main {
  int round = 0, rounds = 20;
  bool inserting = false;
  CProxy_E a;

public:
  Main(CkArgMsg* m) {
    if (m->argc > 1) rounds = atoi(m->argv[1]);
    delete m;
    mainProxy = thisProxy;
    inserters = CProxy_Inserter::ckNew();
    next();
  }
  void next() {
    if (round < rounds) {
      a = CProxy_E::ckNew();
      a[0].insert(0);
      a.doneInserting();
      return;
    }
    inserting = true;
    armWatchdog(rounds);
    inserters.insertIntoDestroyed(a);
    CkStartQD(CkCallback(CkIndex_Main::quietAfterInserts(), thisProxy));
  }
  void created() {
    if (inserting)
      CkAbort("array_destroy_qd: an insert into a destroyed array constructed an element\n");
    CProxy_CkArray(a.ckGetArrayID()).ckDestroy();
    armWatchdog(round);
    CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }
  void quiet() {
    pendingStep = -1;
    round++;
    next();
  }
  void quietAfterInserts() {
    pendingStep = -1;
    CkPrintf("array_destroy_qd: %d rounds and the inserts into a destroyed array passed on %d PEs\n",
             rounds, CkNumPes());
    CkExit();
  }
};

class Inserter : public CBase_Inserter {
public:
  Inserter() {}
  void insertIntoDestroyed(CProxy_E a) { a[100 + CkMyPe()].insert(CkMyPe()); }
};

class E : public CBase_E {
public:
  E() { mainProxy.created(); }
  E(CkMigrateMessage*) {}
};

#include "array_destroy_qd.def.h"
