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
// Every run checks MetaBalancer's sample index: an element is constructed on a
// PE whose index is still -1 (no PE reports itself empty before the elements
// exist), and until the first balancing step PE 0 has contributed exactly the
// index of the iteration that just reached quiescence (the next one if it has
// no elements, since it is asked for it ahead). A run that makes no progress
// for 60 s aborts and names the iteration.

#include <string.h>
#include <vector>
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
  CProxy_StepCount stepCount;
public:
  Main(CkArgMsg* msg) : iteration(0), migrations(0), emptyPe(false), minSteps(0), watchedIteration(-1),
                        moved(0), lastAlone(false), epochSeen(0), epochStart(0) {
    countMigrations = true;
    for (int a = 1; a < msg->argc; a++) {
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
    if (minSteps > 0 || !moves.empty()) stepCount = CProxy_StepCount::ckNew();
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
    const bool empty = LBManager::Object()->GetObjDataSz() == 0;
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

  // -move: the elements on each PE.
  void objCounts(int n, int counts[]) {
    objs.assign(counts, counts + n);
    arrayProxy[0].whereAreYou();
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
      CkAbort("period_selection: -alone: element 0 leaves PE %d, which has %d elements\n",
              from, objs[from]);
    CkPrintf("period_selection: iteration %d (%d of epoch %d): element 0 moves from PE %d "
             "(%d elements) to PE %d (%d), %s\n", iteration, iteration - epochStart, epochSeen,
             from, objs[from], to, objs[to], m.first ? "first" : "after");
    if (m.first)
      arrayProxy[0].balanceAndMove(iteration, to);
    else
      arrayProxy[0].moveTo(to);
  }

  // -move: element 0 is on PE pe with sample count `after`; it left with
  // `before`.
  void arrived(int before, int after, int pe) {
    if (after != before)
      CkAbort("period_selection: element 0 left with sample count %d and arrived on PE %d "
              "with %d\n", before, pe, after);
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

  void finish() {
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
    counts[CkMyPe()] = LBManager::Object()->GetObjDataSz();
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
public:
  TestArray() : load(DEFAULT_LOAD), done(-1), countBefore(-1), moving(false), resumed(false) {
    usesAtSync = true;
    usesAutoMeasure = false;
    const int index = MetaBalancer::Object()->get_iteration();
    if (index != -1)
      CkAbort("period_selection: element %d created on PE %d, whose sample index is "
              "already %d\n", thisIndex, CkMyPe(), index);
  }
  TestArray(CkMigrateMessage* msg) { delete msg; }

  void balance(int iteration) {
    if (iteration <= done) return;  // ran it before the others (-move ... first)
    // Cause artificial imbalance every ITER_MOD iterations
    // This should trigger MetaBalancer to run the balancer
    if (iteration && iteration % ITER_MOD == 0) {
      load = CkMyPe();
    }
    resumed = false;
    AtSync();
  }

  void whereAreYou() { mainProxy.moverAt(CkMyPe()); }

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
    if (moving) {
      moving = false;
      mainProxy.arrived(countBefore, metaLBSampleCount(), CkMyPe());
    }
  }

  void ResumeFromSync() {
    resumed = true;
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
    p | done;
    p | countBefore;
    p | moving;
    p | resumed;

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
