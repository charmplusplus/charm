/* Quiescence detection after a chare array is destroyed.
 *
 * The parts run in the order 0, 3, 1, 2.
 *
 * Part 0: an insert made on a PE before the array's branch exists there. Main
 * creates the group EarlyInserter and then the array earlyArr. At startup a PE
 * other than 0 runs the group constructors in creation order, so
 * EarlyInserter's constructor runs before earlyArr's CkArray branch exists on
 * the PE; it inserts earlyArr[pe] there. ckInsertIdx holds the insert in
 * deferredArraySends, and CkCreateLocalGroup performs it when it creates the
 * branch (_ckArrayFlushDeferredSends). The test checks that the branch was
 * absent on every PE other than 0 (the held path was taken), that every
 * element was constructed on its PE, and that quiescence comes.
 *
 * Part 3: an array with 2*P+1 elements (uneven per PE) is destroyed while PE 0
 * keeps its branch for 0.5 s (inside one entry method); PE 0 then pings every
 * element and sends a second destroy. On every PE one of the two destroys
 * finds the array already destroyed (a group message for a destroyed group),
 * and a ping to an element on another PE normally reaches that PE after its
 * destroy (an array element message for a destroyed array). Both are freed and
 * counted processed, or quiescence never comes. A ping that reached its
 * element because a PE had not yet run the destroy is printed as a note, not
 * an error.
 *
 * Part 1 (argv[1] rounds, at least 1, default 20): an array with one element
 * on PE 0 is created, doneInserting is called, and as soon as the element
 * exists the array is destroyed whole and quiescence detection is started.
 * The array's own messages (remoteDoneInserting, AddToInactiveList) can reach
 * a PE after that PE has destroyed the array. Before the fix they stayed
 * buffered in the group table and quiescence never came.
 *
 * Part 2: every PE inserts an element into the last array, which is already
 * destroyed on every PE. ckInsertIdx finds no branch, and deferArraySend frees
 * the constructor message because the array's group-table entry is ready: no
 * element is constructed, and quiescence still comes.
 *
 * A 10 s timer aborts if a quiescence does not come. */
#include "array_destroy_qd.decl.h"
#include <cstdlib>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_Inserter inserters;
/*readonly*/ CProxy_Early earlyArr;

enum { EARLY_STEP = 1000, LATE_STEP = 1001 };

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
  int earlyIssuedCount = 0, earlyAbsent = 0, earlyCreatedCount = 0;
  CProxy_L late;
  int nLate = 0, remoteDelivered = 0;

public:
  Main(CkArgMsg* m) {
    if (m->argc > 1) rounds = atoi(m->argv[1]);
    delete m;
    mainProxy = thisProxy;
    // Part 0. EarlyInserter is created before earlyArr; on PE 0 its constructor
    // runs here, before earlyArr is assigned, and does nothing.
    CProxy_EarlyInserter::ckNew();
    earlyArr = CProxy_Early::ckNew();
    earlyArr[0].insert(0);
    inserters = CProxy_Inserter::ckNew();
    armWatchdog(EARLY_STEP);
    CkStartQD(CkCallback(CkIndex_Main::earlyQuiet(), thisProxy));
  }
  void earlyIssued(int pe, bool absent) {
    earlyIssuedCount++;
    if (absent) earlyAbsent++;
  }
  void earlyCreated(int idx, int pe) {
    if (idx != pe)
      CkAbort("array_destroy_qd: early element %d was constructed on PE %d\n", idx, pe);
    earlyCreatedCount++;
  }
  void earlyQuiet() {
    pendingStep = -1;
    if (earlyCreatedCount != CkNumPes() || earlyIssuedCount != CkNumPes() - 1)
      CkAbort("array_destroy_qd: part 0: %d of %d early elements constructed, %d of %d inserts issued\n",
              earlyCreatedCount, CkNumPes(), earlyIssuedCount, CkNumPes() - 1);
    if (earlyAbsent != CkNumPes() - 1)
      CkAbort("array_destroy_qd: part 0: the array's branch already existed on %d of %d PEs at the "
              "insert, so the buffered-insert path was not taken there\n",
              CkNumPes() - 1 - earlyAbsent, CkNumPes() - 1);
    // Part 3 next: without the fix it fails here, at a fixed step, whatever the
    // timing of part 1.
    nLate = 2 * CkNumPes() + 1;
    late = CProxy_L::ckNew(nLate);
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
    CkPrintf("array_destroy_qd: the early inserts, the messages after a destroy, %d rounds and the "
             "inserts into a destroyed array passed on %d PEs\n", rounds, CkNumPes());
    CkExit();
  }
  void lateCreated() {  // every element of late exists
    const CkArrayID id = late.ckGetArrayID();
    CProxy_CkArray(id).ckDestroy();
    // This PE's branch stays until this entry method returns; meanwhile the
    // other PEs run the destroy.
    const double t0 = CkWallTimer();
    while (CkWallTimer() - t0 < 0.5) CmiNetworkProgress();
    for (int i = 0; i < nLate; i++) late[i].ping();
    CProxy_CkArray(id).ckDestroy();  // on every PE, one of the two copies finds it destroyed
    armWatchdog(LATE_STEP);
    CkStartQD(CkCallback(CkIndex_Main::lateQuiet(), thisProxy));
  }
  void pinged(int idx, int pe) {
    if (pe != 0) remoteDelivered++;
  }
  void lateQuiet() {
    pendingStep = -1;
    if (remoteDelivered > 0)  // a PE was slow to run the destroy; not an error
      CkPrintf("array_destroy_qd: note: part 3: %d pings were delivered to elements on other PEs "
               "before their destroy\n", remoteDelivered);
    next();  // part 1
  }
};

class EarlyInserter : public CBase_EarlyInserter {
public:
  EarlyInserter() {
    if (CkMyPe() == 0) return;
    const bool absent = earlyArr.ckLocalBranch() == nullptr;
    earlyArr[CkMyPe()].insert(CkMyPe());
    mainProxy.earlyIssued(CkMyPe(), absent);
  }
};

class Early : public CBase_Early {
public:
  Early() { mainProxy.earlyCreated(thisIndex, CkMyPe()); }
  Early(CkMigrateMessage*) {}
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

class L : public CBase_L {
public:
  L() { contribute(CkCallback(CkReductionTarget(Main, lateCreated), mainProxy)); }
  L(CkMigrateMessage*) {}
  void ping() { mainProxy.pinged(thisIndex, CkMyPe()); }
};

#include "array_destroy_qd.def.h"
