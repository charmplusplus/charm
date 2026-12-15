/* Quiescence detection after a chare array is destroyed.
 *
 * The parts run in the order 0, 3, 1, 2.
 *
 * Part 0: inserts and sends made on a PE before the array's branch exists
 * there. Main creates the group EarlyInserter, then the array earlyArr, then
 * the group Inserter. At startup a PE other than 0 runs the group
 * constructors in creation order, so EarlyInserter's constructor runs before
 * earlyArr's CkArray branch exists on the PE; it inserts earlyArr[pe] onto its
 * own PE and earlyArr[pe+P] onto the next PE, both with its PE as the
 * constructor argument, and then sends hello to each (Main makes PE 0's two
 * inserts, without sends, after creating Inserter). All four are held in
 * deferredArraySends (inserts through ckInsertIdx, sends through
 * CProxyElement_ArrayBase::ckSend). When CkCreateLocalGroup creates the
 * branch, _ckArrayFlushDeferredSends re-issues the sends and queues each
 * insert as a local message counted for quiescence. The inserts run on later
 * scheduler turns, after _processBufferedBocInits has created every group of
 * the main chare on the PE, so each element's constructor finds a branch of
 * Inserter, created after the array. The map (RRMap, idx % P) would put
 * element pe+P on PE pe, so finding it on PE pe+1 shows that the held insert
 * kept its PE; both hellos are re-issued on PE pe, the elements' home, which
 * holds them until the elements' locations are known. The test checks that
 * the branch was absent on every PE other than 0 (the held path was taken),
 * that every element was constructed on the PE given to insert() with the
 * argument given and found Inserter's branch there, that every held hello
 * reached its element, and that quiescence comes.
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
  int earlyIssuedCount = 0, earlyAbsent = 0, earlyCreatedCount = 0, earlyHelloCount = 0;
  int earlyLaterAbsent = 0;
  CProxy_L late;
  int nLate = 0, remoteDelivered = 0;

public:
  Main(CkArgMsg* m) {
    if (m->argc > 1) rounds = atoi(m->argv[1]);
    delete m;
    mainProxy = thisProxy;
    // Part 0. EarlyInserter is created before earlyArr; on PE 0 its constructor
    // runs here, before earlyArr is assigned, and does nothing. PE 0 inserts
    // after creating Inserter, which every Early constructor looks up.
    CProxy_EarlyInserter::ckNew();
    earlyArr = CProxy_Early::ckNew();
    inserters = CProxy_Inserter::ckNew();
    earlyArr[0].insert(0, 0);
    earlyArr[CkNumPes()].insert(0, 1 % CkNumPes());
    armWatchdog(EARLY_STEP);
    CkStartQD(CkCallback(CkIndex_Main::earlyQuiet(), thisProxy));
  }
  void earlyIssued(int pe, bool absent) {
    earlyIssuedCount++;
    if (absent) earlyAbsent++;
  }
  // Element idx < P was inserted by PE idx onto PE idx, element idx >= P by
  // PE idx-P onto PE idx-P+1; from is the inserting PE.
  void checkEarly(const char* what, int idx, int pe, int from) {
    const int P = CkNumPes(), src = idx % P;
    const int want = idx < P ? src : (src + 1) % P;
    if (pe != want || from != src)
      CkAbort("array_destroy_qd: part 0: early element %d: %s on PE %d with from=%d; expected PE %d "
              "and from=%d (the held insert lost its PE or its constructor message)\n",
              idx, what, pe, from, want, src);
  }
  void earlyCreated(int idx, int pe, int from, bool laterGroupAbsent) {
    checkEarly("constructed", idx, pe, from);
    earlyCreatedCount++;
    if (laterGroupAbsent) earlyLaterAbsent++;
  }
  void earlyHello(int idx, int pe, int from) {
    checkEarly("hello delivered", idx, pe, from);
    earlyHelloCount++;
  }
  void earlyQuiet() {
    pendingStep = -1;
    if (earlyCreatedCount != 2 * CkNumPes() || earlyIssuedCount != CkNumPes() - 1 ||
        earlyHelloCount != 2 * (CkNumPes() - 1))
      CkAbort("array_destroy_qd: part 0: %d of %d early elements constructed, %d of %d inserting PEs "
              "reported, %d of %d held hellos delivered\n",
              earlyCreatedCount, 2 * CkNumPes(), earlyIssuedCount, CkNumPes() - 1, earlyHelloCount,
              2 * (CkNumPes() - 1));
    if (earlyLaterAbsent > 0)
      CkAbort("array_destroy_qd: part 0: %d of %d early elements found no branch of Inserter, created "
              "after the array, on their PE in their constructor (a held insert ran before startup "
              "finished on the PE)\n",
              earlyLaterAbsent, 2 * CkNumPes());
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
    const int me = CkMyPe(), P = CkNumPes();
    const bool absent = earlyArr.ckLocalBranch() == nullptr;
    // One element onto this PE, one onto the next PE where the map would
    // choose this one; this PE is the constructor argument. Then a send to each.
    earlyArr[me].insert(me, me);
    earlyArr[me + P].insert(me, (me + 1) % P);
    earlyArr[me].hello(me);
    earlyArr[me + P].hello(me);
    mainProxy.earlyIssued(me, absent);
  }
};

class Early : public CBase_Early {
  int from_;

public:
  Early(int from) : from_(from) {
    mainProxy.earlyCreated(thisIndex, CkMyPe(), from, inserters.ckLocalBranch() == nullptr);
  }
  Early(CkMigrateMessage*) {}
  void hello(int from) { mainProxy.earlyHello(thisIndex, CkMyPe(), from == from_ ? from : -1); }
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
