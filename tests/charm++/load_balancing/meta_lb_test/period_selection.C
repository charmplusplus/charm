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
// With -move E K ORDER DEST (with -anylb and 3 or more PEs; may be given
// twice, in order), element 0 moves itself (migrateMe) in resume epoch E (0
// before the first balancing step) at iteration K of that epoch (counted from
// 0 at the start or at the step's resume; iteration K samples index K):
//   ORDER first: element 0 runs iteration K alone, then moves; the others run
//                it once element 0 has arrived, so its destination has not
//                sampled index K yet.
//   ORDER after: element 0 moves after iteration K, before iteration K + 1. A
//                destination without elements has then contributed index
//                K + 1 already.
//   DEST empty:  the highest PE without elements (needs -emptype).
//   DEST full:   the next PE after element 0's that has elements.
// Element 0's MetaBalancer sample count must be the same on arrival as before
// it left, and the run must go on balancing. Main learns the PEs' element
// counts by a reduction, and holds the broadcast of the iteration until
// element 0 has reported its arrival. With -alone element 0 must be the only
// element on its PE when it makes its last move, which leaves that PE without
// elements in mid-epoch.
//
// With -insert E K (with -anylb, no -emptype unless -single), Main inserts one
// more element on PE 1 after iteration K of epoch E (K >= 1, so that PE's
// index is the count of its elements), and -move then moves that element
// instead of element 0. With -replace, element 0 destroys itself, and once
// that is quiescent Main inserts the new element on the PE it left: with
// -single the PEs then contribute an index with no object anywhere, and the
// new element's PE must get the others going again.
//
// With -insert resume (with -anylb, no -emptype), element 1 inserts an element
// on its own PE from its ResumeFromSync after the first balancing step, while
// that PE's resume hands back its elements. The new element must not be
// handed that step's ResumeFromSync, with or without MetaBalancer; it reports
// how many it was handed before its first AtSync.
//
// With -single (with -emptype and -anylb) the array has one element, on PE 1.
//
// With -idle a second array has one element per PE that does not use AtSync.
// MetaBalancer does not count it, so with -emptype the PE that holds only that
// element is a PE without objects. The element and PE counts below are of the
// elements that use AtSync (MetaBalancer::contributors()).
//
// With -destroy end, Main destroys the array once the run is over, and with
// -destroy resume right after the first balancing step's resume; it then waits
// for quiescence. PE 0 may contribute one more sample index after the destroy
// (its PE's last element leaving reports it empty), and no more: with no
// element left, the PEs' empty samples must not keep each other going.
//
// With -ahead [far|ring|ringmove] (with -anylb, no -emptype, 4 PEs), the first balancing step's
// move of element 0 (h) from PE 0 to PE 1 is held (ReadyMigrate(false) at its
// stop), so PE 1 cannot resume that step. Another element (x), resumed on
// another PE, runs the next iteration alone, moves itself to PE 1, runs the
// iteration after it there, and only then is h released. x must arrive while
// PE 1 has not resumed (an arrival ahead of its PE), keep its sample count,
// and not be resumed again by PE 1's resume, which credits its count there;
// the run must go on balancing. With -ahead far, x runs on PE 1 past the
// period PE 1 still holds (from the step it has not resumed), which must not
// stop it. With -ahead ring, x runs on PE 1 until it stops, which it must do
// at the last index of MetaBalancer's ring of sample slots; PE 1's resume then
// hands it back. With -ahead ringmove, x, stopped there, moves on to PE 2, and
// must be handed back there: on arrival if PE 2 has resumed the step (it
// normally has), else at PE 2's resume. In every -ahead mode, x's
// AtSyncPending() before each iteration on PE 1 must say whether that
// iteration's AtSync stops it.
//
// On every migration an element checks that its PE's highest sample index is
// at least its count: an arrival is credited for the indices it has passed.
//
// Every run checks MetaBalancer's sample index: an element is constructed on a
// PE whose index is still -1 (no PE reports itself empty before the elements
// exist), and until the first balancing step PE 0 has contributed exactly the
// index of the iteration that just reached quiescence (the next one if it has
// no elements, since it is asked for it ahead). A run that makes no progress
// for 60 s aborts and names the iteration.

#include <string.h>
#include <algorithm>
#include <vector>
#include "period_selection.decl.h"
#include "MetaBalancer.h"

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_TestArray arrayProxy;
/*readonly*/ bool countMigrations;
/*readonly*/ int moverIndex;
/*readonly*/ int initialElements;
/*readonly*/ int aheadMode;  // -ahead: 0 off, 1 near, 2 far, 3 ring, 4 ringmove
/*readonly*/ int insertMode; // -insert: 0 off, 1 by Main, 2 from a ResumeFromSync
/*readonly*/ bool singleMode;

#define MAX_ITER 100
#define ITER_MOD 10
#define DEFAULT_LOAD 32
#define OBJS_PER_PE 8
#define WATCHDOG_MS 60000
#define RING_TRIES 60  // -ahead ring: x must stop before this many iterations

// -move: one move of element 0.
struct Move {
  int epoch, k;
  bool first;  // ORDER first, else after
  bool empty;  // DEST empty, else full
};

class Main : public CBase_Main {
private:
  int iteration;
  int migrations;
  bool emptyPe;
  int minSteps;
  int watchedIteration;
  std::vector<Move> moves;
  int moved;              // -move: moves made
  bool lastAlone;         // -alone
  int epochSeen;          // resume epoch of the last iteration started
  int epochStart;         // the iteration that started it
  std::vector<int> objs;  // -move: elements per PE
  int insertEpoch, insertK;  // -insert, or -1
  bool inserted;
  int destroyMode;        // -destroy: 0 off, 1 end, 2 resume
  bool destroying;
  int finishedAtDestroy;
  int aheadX;             // -ahead: x, or -1
  bool aheadDone;         // -ahead: h released after x's arrival
  bool handedBack;        // -ahead ring: x handed back after its stop
  int aheadLeft;          // -ahead: iterations x still runs on PE 1
  int aheadIter;          // -ahead: the next one
  bool replace;           // -replace
  int insertPe;           // -insert: where
  bool childReported;     // -insert resume
  CProxy_StepCount stepCount;
public:
  Main(CkArgMsg* msg) : iteration(0), migrations(0), emptyPe(false), minSteps(0), watchedIteration(-1),
                        moved(0), lastAlone(false), epochSeen(0), epochStart(0), insertEpoch(-1),
                        insertK(-1), inserted(false), destroyMode(0), destroying(false),
                        finishedAtDestroy(-1), aheadX(-1), aheadDone(false), handedBack(false), aheadLeft(0),
                        aheadIter(0), replace(false), insertPe(1), childReported(false) {
    countMigrations = true;
    aheadMode = 0;
    insertMode = 0;
    singleMode = false;
    bool idleMode = false;
    for (int a = 1; a < msg->argc; a++) {
      if (!strcmp(msg->argv[a], "-ahead")) {
        aheadMode = 1;
        if (a + 1 < msg->argc && !strcmp(msg->argv[a + 1], "far")) aheadMode = 2, a++;
        else if (a + 1 < msg->argc && !strcmp(msg->argv[a + 1], "ring")) aheadMode = 3, a++;
        else if (a + 1 < msg->argc && !strcmp(msg->argv[a + 1], "ringmove")) aheadMode = 4, a++;
      }
      if (!strcmp(msg->argv[a], "-single")) singleMode = true;
      if (!strcmp(msg->argv[a], "-idle")) idleMode = true;
      if (!strcmp(msg->argv[a], "-replace")) replace = true;
      if (!strcmp(msg->argv[a], "-insert") && a + 1 < msg->argc &&
          !strcmp(msg->argv[a + 1], "resume")) {
        insertMode = 2;
        a += 1;
      } else if (!strcmp(msg->argv[a], "-insert") && a + 2 < msg->argc) {
        insertMode = 1;
        insertEpoch = atoi(msg->argv[a + 1]);
        insertK = atoi(msg->argv[a + 2]);
        a += 2;
      }
      if (!strcmp(msg->argv[a], "-destroy") && a + 1 < msg->argc)
        destroyMode = !strcmp(msg->argv[++a], "resume") ? 2 : 1;
      if (!strcmp(msg->argv[a], "-anylb")) countMigrations = false;
      if (!strcmp(msg->argv[a], "-emptype")) emptyPe = true;
      if (!strcmp(msg->argv[a], "-alone")) lastAlone = true;
      if (!strcmp(msg->argv[a], "-move") && a + 4 < msg->argc) {
        Move m;
        m.epoch = atoi(msg->argv[a + 1]);
        m.k = atoi(msg->argv[a + 2]);
        m.first = !strcmp(msg->argv[a + 3], "first");
        m.empty = !strcmp(msg->argv[a + 4], "empty");
        moves.push_back(m);
        a += 4;
      }
      if (!strcmp(msg->argv[a], "-steps") && a + 1 < msg->argc) minSteps = atoi(msg->argv[++a]);
    }
    delete msg;
    if (CkNumPes() == 1) emptyPe = false;
    if (!moves.empty() && (countMigrations || CkNumPes() < 3))
      CkAbort("period_selection: -move needs -anylb and 3 or more PEs\n");
    for (const Move& m : moves)
      if (m.empty && !emptyPe) CkAbort("period_selection: -move ... empty needs -emptype\n");
    if ((insertMode || aheadMode) && ((emptyPe && !singleMode) || countMigrations || CkNumPes() < 3))
      CkAbort("period_selection: -insert and -ahead need -anylb, 3 or more PEs, no -emptype\n");
    if (insertMode == 1 && insertK < 1) CkAbort("period_selection: -insert needs K >= 1\n");
    if (singleMode && (!emptyPe || countMigrations || aheadMode))
      CkAbort("period_selection: -single needs -emptype and -anylb, and no -ahead\n");
    if (replace && (!singleMode || insertMode != 1))
      CkAbort("period_selection: -replace needs -single and -insert E K\n");
    if (minSteps > 0 || !moves.empty()) stepCount = CProxy_StepCount::ckNew();
    if (idleMode) CProxy_Idle::ckNew(CkNumPes());
    initialElements = singleMode ? 1 : (emptyPe ? CkNumPes() - 1 : CkNumPes()) * OBJS_PER_PE;
    moverIndex = insertMode == 1 ? initialElements : 0;
    if (singleMode) {
      arrayProxy = CProxy_TestArray::ckNew();
      arrayProxy[0].insert(1);
      arrayProxy.doneInserting();
    } else if (emptyPe) {
      // OBJS_PER_PE elements on every PE except PE 0
      arrayProxy = CProxy_TestArray::ckNew();
      for (int i = 0; i < (CkNumPes() - 1) * OBJS_PER_PE; i++)
        arrayProxy[i].insert(1 + i % (CkNumPes() - 1));
      arrayProxy.doneInserting();
    } else {
      // Bounds one past the initial elements: -insert adds element
      // initialElements (the array's id scheme requires inserted indices
      // within the declared bounds).
      CkArrayOptions opts(CkNumPes() * OBJS_PER_PE);
      opts.setBounds(CkNumPes() * OBJS_PER_PE + 1);
      arrayProxy = CProxy_TestArray::ckNew(opts);
    }
    CcdCallFnAfter(watchdog, this, WATCHDOG_MS);
    arrayProxy.balance(iteration);
  }

  // Aborts unless an iteration completed since the last check.
  static void watchdog(void* arg, double t) {
    Main* m = (Main*)arg;
    if (m->destroying)
      CkAbort("period_selection: -destroy: no quiescence in %d s after the destroy\n",
              WATCHDOG_MS / 1000);
    if (m->iteration == m->watchedIteration)
      CkAbort("period_selection: no progress in %d s, in iteration %d of %d\n",
              WATCHDOG_MS / 1000, m->iteration, MAX_ITER);
    m->watchedIteration = m->iteration;
    CcdCallFnAfter(watchdog, m, WATCHDOG_MS);
  }

  // Until the first balancing step, iteration j samples index j, and index 0
  // is not contributed.
  void checkSampleIndex() {
    if (!_lb_args.metaLbOn() || LBManager::Object()->resumeEpoch() != 0 || iteration == 0) return;
    const bool empty = MetaBalancer::Object()->contributors() == 0;
    const int expected = empty ? iteration + 1 : iteration;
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
    const int epoch = LBManager::Object()->resumeEpoch();
    if (epoch != epochSeen) {
      epochSeen = epoch;
      epochStart = iteration;
      if (destroyMode == 2) {
        destroyArray();
        return;
      }
    }
    if (insertMode == 1 && !inserted && epoch == insertEpoch &&
        iteration == epochStart + insertK + 1) {
      inserted = true;
      if (replace) {
        arrayProxy[0].replaceMe();
      } else {
        insertOne();
      }
      return;  // born() starts the iteration
    }
    if (moved < (int)moves.size() && iteration < MAX_ITER) {
      const Move& m = moves[moved];
      const int at = epochStart + m.k + (m.first ? 0 : 1);
      if (epoch > m.epoch || (epoch == m.epoch && iteration > at))
        CkAbort("period_selection: -move %d %d missed: the run is in iteration %d of epoch %d\n",
                m.epoch, m.k, iteration - epochStart, epoch);
      if (epoch == m.epoch && iteration == at) {
        stepCount.countObjs();
        return;
      }
    }
    if (iteration < MAX_ITER) {
      arrayProxy.balance(iteration);
    } else if (minSteps > 0) {
      stepCount.report();
    } else {
      finish();
    }
  }

  void insertOne() {
    CkPrintf("period_selection: iteration %d (%d of epoch %d): element %d inserted on PE %d\n",
             iteration, iteration - epochStart, epochSeen, moverIndex, insertPe);
    arrayProxy[moverIndex].insert(insertPe);
  }

  // -replace: element 0, on PE pe, is destroying itself; insert its successor
  // there once that is done.
  void replacing(int pe) {
    CkPrintf("period_selection: iteration %d (%d of epoch %d): element 0 destroyed on PE %d\n",
             iteration, iteration - epochStart, epochSeen, pe);
    insertPe = pe;
    CkStartQD(CkCallback(CkIndex_Main::insertOne(), mainProxy));
  }

  // -insert: the element exists.
  void born() { arrayProxy.balance(iteration); }

  // -insert resume: the new element got `resumes` ResumeFromSync calls before
  // its first AtSync.
  void childReport(int resumes) {
    CkPrintf("period_selection: -insert resume: the new element was handed %d ResumeFromSync "
             "before its first AtSync\n", resumes);
    if (resumes != 0)
      CkAbort("period_selection: -insert resume: the new element was handed %d ResumeFromSync "
              "for the step it was created in, expected 0\n", resumes);
    childReported = true;
  }

  // -move: the elements on each PE.
  void objCounts(int n, int counts[]) {
    objs.assign(counts, counts + n);
    arrayProxy[moverIndex].whereAreYou();
  }

  // -move: element 0 is on PE `from`.
  void moverAt(int from) {
    const Move& m = moves[moved];
    const int n = CkNumPes();
    int to = -1;
    for (int i = 0; i < n && to < 0; i++) {
      const int pe = m.empty ? n - 1 - i : (from + 1 + i) % n;
      if (pe != from && (objs[pe] == 0) == m.empty) to = pe;
    }
    if (to < 0)
      CkAbort("period_selection: -move %d %d found no PE %s elements\n", m.epoch, m.k,
              m.empty ? "without" : "with");
    if (lastAlone && moved + 1 == (int)moves.size() && objs[from] != 1)
      CkAbort("period_selection: -alone: element %d leaves PE %d, which has %d elements\n",
              moverIndex, from, objs[from]);
    CkPrintf("period_selection: iteration %d (%d of epoch %d): element %d moves from PE %d "
             "(%d elements) to PE %d (%d), %s\n", iteration, iteration - epochStart, epochSeen,
             moverIndex, from, objs[from], to, objs[to], m.first ? "first" : "after");
    if (m.first)
      arrayProxy[moverIndex].balanceAndMove(iteration, to);
    else
      arrayProxy[moverIndex].moveTo(to);
  }

  // -move: the mover is on PE pe with sample count `after`; it left with
  // `before`.
  void arrived(int before, int after, int pe) {
    if (after != before)
      CkAbort("period_selection: element %d left with sample count %d and arrived on PE %d "
              "with %d\n", moverIndex, before, pe, after);
    moved++;
    arrayProxy.balance(iteration);
  }

  // counts: the largest number of steps a PE resumed, and minus the smallest
  void steps(int n, int counts[]) {
    CkPrintf("PEs resumed %d to %d balancing steps\n", -counts[1], counts[0]);
    if (counts[0] != -counts[1]) CkAbort("PEs resumed different numbers of balancing steps\n");
    if (counts[0] < minSteps) CkAbort("Fewer balancing steps than -steps asks for\n");
    finish();
  }

  // -ahead: element idx was resumed after the first step, on PE pe (not PE 1,
  // which waits for h). The first such element is x.
  void resumedEarly(int idx, int pe) {
    if (aheadX >= 0) return;
    aheadX = idx;
    CkPrintf("period_selection: -ahead: element %d, resumed on PE %d, runs iteration %d alone "
             "and moves to PE 1\n", idx, pe, iteration + 1);
    arrayProxy[idx].goAhead(iteration + 1, 1);
  }

  // -ahead: x is on PE 1, which has not resumed the step x has and holds the
  // period `period` of that step.
  void aheadArrived(int before, int after, int period) {
    if (after != before)
      CkAbort("period_selection: -ahead: element %d left with sample count %d and arrived "
              "with %d\n", aheadX, before, after);
    aheadLeft = aheadMode == 1 ? 1 : aheadMode == 2 ? period - after + 1 : RING_TRIES;
    CkPrintf("period_selection: -ahead: x arrived with count %d on PE 1, whose period is %d; "
             "it runs up to %d iterations there\n", after, period, aheadLeft);
    aheadIter = iteration + 2;
    arrayProxy[aheadX].runAhead(aheadIter);
  }

  // -ahead: x has run an iteration on PE 1 before PE 1's resume (count), or
  // stopped there; release h once it is done.
  void aheadRan(int count, bool stopped) {
    if (stopped) {
      if (aheadMode < 3)
        CkAbort("period_selection: -ahead: x stopped on PE 1 at count %d\n", count);
      if (count != MetaBalancer::SampleRingSize() - 1)
        CkAbort("period_selection: -ahead ring: x stopped at count %d, expected %d\n", count,
                MetaBalancer::SampleRingSize() - 1);
      CkPrintf("period_selection: -ahead ring: x stopped at count %d\n", count);
      if (aheadMode == 4) {
        arrayProxy[aheadX].moveStopped(2);
        return;
      }
    } else if (--aheadLeft > 0) {
      arrayProxy[aheadX].runAhead(++aheadIter);
      return;
    } else if (aheadMode >= 3) {
      CkAbort("period_selection: -ahead ring: x ran to count %d on PE 1 without stopping\n",
              count);
    }
    aheadDone = true;
    arrayProxy[0].release();
  }

  // -ahead ring: x was handed back after its stop.
  void aheadHandedBack(int pe) {
    CkPrintf("period_selection: -ahead ring: x handed back on PE %d\n", pe);
    handedBack = true;
  }

  // -ahead ringmove: x, stopped, is on PE pe; its hand-back must follow.
  void stoppedMoved(int pe) {
    CkStartQD(CkCallback(CkIndex_Main::checkStoppedHandBack(), mainProxy));
  }

  void checkStoppedHandBack() {
    if (!handedBack)
      CkAbort("period_selection: -ahead ringmove: x, stopped at the end of the sample ring "
              "and moved to PE 2, was not handed back\n");
    aheadDone = true;
    arrayProxy[0].release();
  }

  void destroyArray() {
    destroying = true;
    finishedAtDestroy = MetaBalancer::Object()->get_finished_iteration();
    arrayProxy.ckDestroy();
    CkStartQD(CkCallback(CkIndex_Main::destroyed(), mainProxy));
  }

  // -destroy: quiescence after the destroy.
  void destroyed() {
    const int now = MetaBalancer::Object()->get_finished_iteration();
    CkPrintf("period_selection: -destroy: PE 0 had contributed sample index %d at the destroy, "
             "%d at quiescence\n", finishedAtDestroy, now);
    if (now > std::max(finishedAtDestroy, 0) + 1)
      CkAbort("period_selection: -destroy: PE 0 contributed up to sample index %d after the "
              "array was destroyed at %d\n", now, finishedAtDestroy);
    CkExit();
  }

  void finish() {
    if (aheadMode && !aheadDone)
      CkAbort("period_selection: -ahead: no balancing step held an arrival\n");
    if (aheadMode >= 3 && !handedBack)
      CkAbort("period_selection: -ahead ring: x was not handed back after its stop\n");
    if (insertMode == 2 && !childReported)
      CkAbort("period_selection: -insert resume: no element was inserted\n");
    if (insertMode == 1 && !inserted)
      CkAbort("period_selection: -insert made no insertion\n");
    if (moved != (int)moves.size())
      CkAbort("period_selection: %d of %d -move moves made: too few balancing steps\n", moved,
              (int)moves.size());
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
    if (destroyMode == 1)
      destroyArray();
    else
      CkExit();
  }

  void migrated() {
    migrations++;
    CkPrintf("On iteration %i, migrations done: %i\n", iteration, migrations);
  }
};

class StepCount : public CBase_StepCount {
public:
  void countObjs() {
    std::vector<int> counts(CkNumPes(), 0);
    counts[CkMyPe()] = MetaBalancer::Object()->contributors();
    contribute(counts, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, objCounts), mainProxy));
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
  int done;          // -move ... first: the iteration this element ran alone
  int countBefore;   // -move: its sample count when it left
  bool moving;       // -move: on its way, reports its arrival
  bool resumed;      // ResumeFromSync ran since the last AtSync
  bool inBalance;    // in its own AtSync
  int ahead;         // -ahead: 1 x moving to PE 1, 2 x waiting for PE 1's resume,
                     // 3 x stopped there (-ahead ring)
  bool held;         // -ahead: h, its move held
  int earlyResumes;  // -insert resume: ResumeFromSync calls before the first AtSync
  bool synced;       // has called AtSync
  bool inserter;     // -insert resume: this element has inserted
  bool movingStopped;  // -ahead ringmove: x on its way to PE 2
public:
  TestArray() : load(DEFAULT_LOAD), done(-1), countBefore(-1), moving(false), resumed(false),
                inBalance(false), ahead(0), held(false), earlyResumes(0), synced(false),
                inserter(false), movingStopped(false) {
    usesAtSync = true;
    usesAutoMeasure = false;
    const int index = _lb_args.metaLbOn() ? MetaBalancer::Object()->get_iteration() : -1;
    if (thisIndex < initialElements && index != -1)
      CkAbort("period_selection: element %d created on PE %d, whose sample index is "
              "already %d\n", thisIndex, CkMyPe(), index);
    if (thisIndex >= initialElements && insertMode == 1) mainProxy.born();
  }
  TestArray(CkMigrateMessage* msg) { delete msg; }

  void balance(int iteration) {
    if (iteration <= done) return;  // ran it before the others (-move ... first, -ahead)
    ahead = 0;
    if (!synced && insertMode == 2 && thisIndex >= initialElements)
      mainProxy.childReport(earlyResumes);
    synced = true;
    // Cause artificial imbalance every ITER_MOD iterations
    // This should trigger MetaBalancer to run the balancer
    if (iteration && iteration % ITER_MOD == 0) {
      load = CkMyPe();
    }
    resumed = false;
    inBalance = true;
    AtSync();
    inBalance = false;
    // -ahead: h stops for the first step, and holds the move it will be given.
    if (aheadMode && thisIndex == 0 && !resumed && LBManager::Object()->resumeEpoch() == 0 &&
        CkMyPe() == 0) {
      held = true;
      ReadyMigrate(false);
    }
  }

  // -ahead: x runs iteration `iteration` alone, then moves to PE pe.
  void goAhead(int iteration, int pe) {
    balance(iteration);
    if (!resumed) CkAbort("period_selection: -ahead: x stopped in iteration %d\n", iteration);
    done = iteration;
    ahead = 1;
    countBefore = metaLBSampleCount();
    migrateMe(pe);
  }

  // -ahead: x runs iteration `iteration` on PE 1, before PE 1's resume.
  void runAhead(int iteration) {
    if (LBManager::Object()->resumeEpoch() != 0)
      CkAbort("period_selection: -ahead: PE %d resumed before x ran there\n", CkMyPe());
    const bool pending = AtSyncPending();
    balance(iteration);
    done = iteration;
    if (pending == resumed)
      CkAbort("period_selection: -ahead: x's AtSyncPending() said %d before iteration %d "
              "(count %d), whose AtSync %s it\n",
              pending, iteration, metaLBSampleCount(), resumed ? "did not stop" : "stopped");
    if (!resumed) {
      ahead = 3;  // PE 1's resume hands it back
      mainProxy.aheadRan(metaLBSampleCount(), true);
      return;
    }
    ahead = 2;
    mainProxy.aheadRan(metaLBSampleCount(), false);
  }

  // -ahead ringmove: x, stopped on PE 1, moves on.
  void moveStopped(int pe) {
    movingStopped = true;
    migrateMe(pe);
  }

  // -ahead: h's held move leaves when this entry method returns.
  void release() {
    held = false;
    ReadyMigrate(true);
  }

  void whereAreYou() { mainProxy.moverAt(CkMyPe()); }

  // -replace
  void replaceMe() {
    mainProxy.replacing(CkMyPe());
    ckDestroy();
  }

  void moveTo(int pe) {
    countBefore = metaLBSampleCount();
    moving = true;
    migrateMe(pe);
  }

  // -move ... first: no step is due, so AtSync resumes the element inline.
  void balanceAndMove(int iteration, int pe) {
    balance(iteration);
    if (!resumed)
      CkAbort("period_selection: -move ... first: iteration %d stopped element 0 for a "
              "balancing step\n", iteration);
    done = iteration;
    moveTo(pe);
  }

  void ckJustMigrated() override {
    CBase_TestArray::ckJustMigrated();
    // (x in -ahead ringmove can land on a PE that has not resumed its step:
    // credited at that resume.)
    const int index = _lb_args.metaLbOn() ? MetaBalancer::Object()->get_iteration() : -1;
    if (_lb_args.metaLbOn() && !movingStopped && index < metaLBSampleCount())
      CkAbort("period_selection: element %d arrived on PE %d with sample count %d, but the "
              "PE's highest index is %d: not credited\n", thisIndex, CkMyPe(),
              metaLBSampleCount(), index);
    if (ahead == 1) {
      if (LBManager::Object()->resumeEpoch() != 0)
        CkAbort("period_selection: -ahead: PE %d resumed the step before x arrived\n",
                CkMyPe());
      bool tentative;
      mainProxy.aheadArrived(countBefore, metaLBSampleCount(),
                             MetaBalancer::Object()->getPredictedLBPeriod(tentative));
    }
    if (moving) {
      moving = false;
      mainProxy.arrived(countBefore, metaLBSampleCount(), CkMyPe());
    }
    if (movingStopped) {
      movingStopped = false;
      mainProxy.stoppedMoved(CkMyPe());
    }
  }

  void ResumeFromSync() {
    if (insertMode == 2 && thisIndex >= initialElements && !synced) {
      earlyResumes++;  // not part of the iteration's reduction
      return;
    }
    if (ahead == 3 && !inBalance) {
      ahead = 2;  // -ahead ring: the hand-back of the stop
      mainProxy.aheadHandedBack(CkMyPe());
    } else if (ahead == 2 && !inBalance) {
      CkAbort("period_selection: -ahead: element %d resumed again on PE %d for the step it "
              "had resumed\n", thisIndex, CkMyPe());
    }
    // -ahead: the first resumes after the first step, while PE 1 waits for h.
    if (aheadMode && thisIndex != 0 && !inBalance && LBManager::Object()->resumeEpoch() == 1 &&
        CkMyPe() != 1)
      mainProxy.resumedEarly(thisIndex, CkMyPe());
    resumed = true;
    contribute(CkCallback(CkReductionTarget(Main, resume), mainProxy));
    // -insert resume: a local insertion, made while this PE's resume hands back
    // its elements.
    if (insertMode == 2 && thisIndex == 1 && !inserter && !inBalance &&
        LBManager::Object()->resumeEpoch() == 1) {
      inserter = true;
      CkPrintf("period_selection: -insert resume: element 1 inserts element %d on PE %d\n",
               initialElements, CkMyPe());
      thisProxy[initialElements].insert(CkMyPe());
    }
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
    p | done;
    p | countBefore;
    p | moving;
    p | resumed;
    p | inBalance;
    p | ahead;
    p | held;
    p | earlyResumes;
    p | synced;
    p | inserter;
    p | movingStopped;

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

class Idle : public CBase_Idle {
public:
  Idle() {}
  Idle(CkMigrateMessage* msg) { delete msg; }
};

#include "period_selection.def.h"
