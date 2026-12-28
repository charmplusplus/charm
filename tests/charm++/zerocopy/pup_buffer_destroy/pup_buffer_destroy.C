/* pup_buffer_destroy: an array element migrates with pup_buffer data to a PE
 * of another process, and is deleted, or its array destroyed, while that PE
 * still fetches the data with zero-copy gets (issue #4687; cell M124
 * zcPupWindow of doc/internals/feature-combinations.md). A deletion by a
 * message waits for the gets; a whole-array destroy and a deletion by a
 * direct call in that window abort with [combo M124]; a destroy after the
 * step's ResumeFromSync or at quiescence, and a deletion from ckJustMigrated,
 * find the element arrived. A whole-array destroy that the PE handles in that
 * window while it is in CkExit is skipped.
 *
 * Usage: pup_buffer_destroy <mode>   (owner, resumed, resumed_exit: +balancer
 *        RotateLB)
 *
 * Element 0 of array A starts on PE src (1, or 0 with 2 PEs) and migrates to
 * PE dst = src + 1. Its pup carries N bytes with pup_buffer, whose unpacking
 * allocator zero-fills the buffer, so the bytes tell whether the data has
 * landed. The gets are kept in flight by the Probe group, not by a delay: it
 * parks them on every PE (CkZcPupTestParkGets) before the migration and
 * releases them later. Parked gets are not counted for quiescence. The
 * element's destructor tells Main whether its data had landed and its
 * ckJustMigrated had run; both must hold.
 *
 *   plain    the element moves with migrateMe; its unpacking pup tells Main,
 *            which destroys A whole (the issue's reproducer): the run must
 *            abort on dst with the whole-array destroy's message of cell
 *            M124 (the Makefile's expect_abort).
 *   owner    as plain, but the element also owns a CkRegion (from alloc) and
 *            a CkCounter, so it migrates at a load-balancing step (AtSync,
 *            RotateLB): the run must abort with the same message, not with
 *            the region teardown's ([combo M4]).
 *   element  the element's unpacking pup sends ckDestroy to the element
 *            itself; no whole-array destroy. The message waits for the gets
 *            with the element's other messages; the Probe releases the gets
 *            once it sees the message waiting.
 *   inline   once the element has unpacked, the Probe on dst calls its
 *            [inline] entry method destroyNow, which runs at once and calls
 *            ckDestroy while the gets are parked: the run must abort with the
 *            direct deletion's message of cell M124.
 *   inline-bound  as inline, for B's element of bound arrays A and B (A's
 *            element keeps the shared record): the run must abort with the
 *            same message.
 *   justmigrated  the element deletes itself with ckDestroy() in its
 *            ckJustMigrated, the remedy the direct-deletion abort names; the
 *            Probe releases the parked gets once the element has unpacked.
 *   quiet    nothing is parked; Main destroys A whole at quiescence after the
 *            migration (a remedy the whole-array abort names): the gets and
 *            the message that runs the arrival are counted for quiescence,
 *            so the element has arrived.
 *   resumed  the element calls AtSync() and RotateLB moves it; its step's
 *            resume reaches it with the gets parked and waits for the
 *            arrival. At quiescence it must not have had ResumeFromSync; the
 *            Probe releases the gets, and Main destroys A whole from the
 *            reduction the element contributes in ResumeFromSync (the other
 *            remedy).
 *   resumed_exit  as resumed, but the element's ResumeFromSync, the resume
 *            that waited and is given at the end of the arrival, sends the
 *            whole-array destroy itself and calls CkExit() at once. CkExit
 *            handles the destroy inside the arrival's work, where the PE
 *            skips it instead of aborting with M124: the run must exit 0.
 *            The element first checks that its ckJustMigrated ran and its
 *            data landed, and prints PASS before the destroy is handled.
 *   insert-bound  array B is bound to A and has no element; once A's element
 *            has unpacked with its gets parked, the Probe on dst inserts B's
 *            element 0 there: the insertion must abort with the message of
 *            cell M95 (insert a bound element after the migration has
 *            completed).
 *   create-bound  as insert-bound, but the Probe on dst sends a
 *            [createhere] message to B's element 0, which does not exist:
 *            it is not held, and its demand creation must abort with the
 *            same message.
 *
 * In one process the migration needs no gets (pup_buffer passes the
 * pointer): every mode deletes the element after its arrival and passes.
 */
#include "pup_buffer_destroy.decl.h"
#include <cstdlib>
#include <cstring>
#include <string>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_Probe probe;
/*readonly*/ int mode;
/*readonly*/ int srcPe;
/*readonly*/ int dstPe;

enum Mode { PLAIN, OWNER, ELEMENT, INLINE, INLINE_BOUND, JUSTMIGRATED, QUIET, RESUMED, INSERT_BOUND, CREATE_BOUND,
            RESUMED_EXIT, NMODES };
static const char* modeNames[NMODES] = {"plain",        "owner",        "element", "inline",       "inline-bound",
                                        "justmigrated", "quiet",        "resumed", "insert-bound", "create-bound",
                                        "resumed_exit"};
static const size_t N = 1 << 20;

static void* zeroAlloc(size_t n) {
  void* b = nullptr;
#ifdef _WIN32
  b = malloc(n);  // Windows runs one process: no gets, alignment does not matter
#else
  if (posix_memalign(&b, 64, n) != 0) b = nullptr;
#endif
  if (b == nullptr) CkAbort("pup_buffer_destroy: no memory\n");
  memset(b, 0, n);
  return b;
}
static char pattern(size_t i, int tag) { return (char)(1 + (i * 131 + tag) % 251); }
static bool landed(const char* d, int tag) {
  if (d == nullptr) return false;
  for (size_t i = 0; i < N; i++)
    if (d[i] != pattern(i, tag)) return false;
  return true;
}

// A run that stops making progress (a lost resume or arrival) aborts naming
// its phase instead of running into the CI time limit. No check waits for it,
// and a passing run ends long before it.
static const char* phase = "start";
static void watchdog(void*, double) {
  CkAbort("pup_buffer_destroy %s: no progress after 120 s (phase: %s)\n", modeNames[mode], phase);
}

class Main : public CBase_Main {
  CProxy_A a, b;
  bool gets = false, released = false, resumedEarly = false;
  int reports = 0;
  int born = 0;  // create-bound: B's element ran its creating message

  static void destroyWhole(const CProxy_A& arr) { CProxy_CkArray(arr.ckGetArrayID()).ckDestroy(); }

public:
  Main(CkArgMsg* m) {
    std::string which = m->argc > 1 ? m->argv[1] : "";
    delete m;
    mode = -1;
    for (int k = 0; k < NMODES; k++)
      if (which == modeNames[k]) mode = k;
    if (mode < 0)
      CkAbort("usage: pup_buffer_destroy plain|owner|element|inline|inline-bound|justmigrated|quiet|resumed|"
              "insert-bound|create-bound|resumed_exit\n");
    if (CkNumPes() < 2) {
      CkPrintf("pup_buffer_destroy %s: needs 2 PEs or more; nothing to test\n", modeNames[mode]);
      CkExit();
      return;
    }
    srcPe = CkNumPes() > 2 ? 1 : 0;
    dstPe = srcPe + 1;
    mainProxy = thisProxy;
    probe = CProxy_Probe::ckNew();
    CkArrayOptions ao;
    ao.setBounds(1);
    a = CProxy_A::ckNew(0, ao);
    a[0].insert(0, srcPe);
    a.doneInserting();
    if (mode == INLINE_BOUND || mode == INSERT_BOUND || mode == CREATE_BOUND) {
      CkArrayOptions bo;
      bo.setBounds(1);
      bo.bindTo(a);
      b = CProxy_A::ckNew(1, bo);
      if (mode == INLINE_BOUND) b[0].insert(1, srcPe);  // insert-bound, create-bound: made on dst later
      b.doneInserting();
    }
    CkPrintf("pup_buffer_destroy %s: %d PEs in %d processes, element from PE %d to PE %d\n", modeNames[mode],
             CkNumPes(), CkNumNodes(), srcPe, dstPe);
    CcdCallFnAfter(watchdog, nullptr, 120000.0);
    CkStartQD(CkCallback(CkIndex_Main::created(), thisProxy));
  }

  void created() {
    if (mode != QUIET) {
      phase = "parking the gets";
      probe.park();
      return;
    }
    // quiet: nothing parked; the whole-array destroy comes at quiescence
    phase = "move, then quiescence";
    a[0].move(dstPe);
    CkStartQD(CkCallback(CkIndex_Main::quietDestroy(), thisProxy));
  }

  void parked() {
    phase = "move";
    if (mode == OWNER || mode == RESUMED || mode == RESUMED_EXIT) a[0].step();  // RotateLB moves it from src to dst
    else a[0].move(dstPe);
  }

  // From the element's unpacking pup on dst; g: it came from another process.
  void arriving(int pe, bool g, CmiUInt8 id) {
    if (pe != dstPe) CkAbort("pup_buffer_destroy: the element arrived on PE %d, not %d\n", pe, dstPe);
    gets = gets || g;
    switch (mode) {
      case ELEMENT:  // the element sent itself ckDestroy from the same pup
        phase = "the element's ckDestroy message waiting for the gets";
        if (gets) probe[dstPe].releaseWhenBuffered(a.ckGetArrayID(), id);
        return;
      case JUSTMIGRATED:  // its ckJustMigrated deletes it once the data has landed
        phase = "ckDestroy from ckJustMigrated";
        if (gets) {
          released = true;
          probe[dstPe].releaseParked();
        }
        return;
      case QUIET:
        return;
      case RESUMED:  // the step's resume waits for the data
      case RESUMED_EXIT:
        phase = "the step's resume waiting for the gets";
        if (gets) CkStartQD(CkCallback(CkIndex_Main::resumeHeld(), thisProxy));
        return;
      case INSERT_BOUND:  // B's element inserted beside A's while its gets are parked
        phase = "insertion of B's element on the element's new PE";
        probe[dstPe].insertSibling(b.ckGetArrayID());
        CkStartQD(CkCallback(CkIndex_Main::insertReached(), thisProxy));
        return;
      case CREATE_BOUND:  // a [createhere] message to B's element, which does not exist, sent from dst
        phase = "creating message to B's element on the element's new PE";
        probe[dstPe].createSibling(b.ckGetArrayID());
        CkStartQD(CkCallback(CkIndex_Main::createReached(), thisProxy));
        return;
      case INLINE:
      case INLINE_BOUND:
        probe[dstPe].destroyInline((mode == INLINE ? a : b).ckGetArrayID());
        break;
      default:  // plain, owner
        destroyWhole(a);
        break;
    }
    phase = "deletion with the gets parked";
    CkStartQD(CkCallback(CkIndex_Main::destroyReached(), thisProxy));
  }

  // plain, owner, inline, inline-bound: the deletion has been handled everywhere
  void destroyReached() {
    if (gets)
      CkAbort("pup_buffer_destroy %s: the deletion reached the element's PE with its gets parked and did not abort\n",
              modeNames[mode]);
    released = true;
    phase = "deleted, waiting for quiescence";
    probe.release();
    CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }

  // insert-bound: the insertion has been handled on the element's new PE
  void insertReached() {
    if (gets)
      CkAbort("pup_buffer_destroy insert-bound: the insertion reached the element's PE with its gets parked and did "
              "not abort\n");
    CkPrintf("pup_buffer_destroy insert-bound: PASS (no gets: one process; B's element inserted after the arrival)\n");
    CkExit();
  }

  // create-bound: the creating message has been handled on the element's new PE
  void createReached() {
    if (gets)
      CkAbort("pup_buffer_destroy create-bound: the creating message reached the element's PE with its gets parked "
              "and did not abort\n");
    if (born != 1) CkAbort("pup_buffer_destroy create-bound: B's element ran its creating message %d times\n", born);
    CkPrintf("pup_buffer_destroy create-bound: PASS (no gets: one process; B's element created on PE %d after the "
             "arrival)\n",
             dstPe);
    CkExit();
  }

  void bornAt(int pe) {
    if (pe != dstPe) CkAbort("pup_buffer_destroy create-bound: B's element created on PE %d, not %d\n", pe, dstPe);
    born++;
  }

  // quiet: every migration has completed
  void quietDestroy() {
    phase = "destroy at quiescence";
    destroyWhole(a);
    CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }

  // resumed, resumed_exit: at quiescence with the gets parked; the step's
  // resume waits
  void resumeHeld() {
    if (resumedEarly)
      CkAbort("pup_buffer_destroy %s: ResumeFromSync ran before the element's zero-copy pup data landed\n",
              modeNames[mode]);
    released = true;
    phase = "released, waiting for ResumeFromSync";
    probe[dstPe].checkParkedRelease();
  }

  // resumed: the reduction the element contributed in ResumeFromSync
  void stepResumed() {
    if (gets && !released) resumedEarly = true;
    phase = "destroy from the reduction contributed in ResumeFromSync";
    destroyWhole(a);
    CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }

  void destroyed(int tag, int pe, bool dataLanded, bool justMigrated) {
    if (!dataLanded || !justMigrated)
      CkAbort("pup_buffer_destroy %s: element of array %c deleted on PE %d with its data %s and ckJustMigrated %s\n",
              modeNames[mode], tag == 1 ? 'B' : 'A', pe, dataLanded ? "landed" : "not landed",
              justMigrated ? "run" : "not run");
    if (pe != dstPe) CkAbort("pup_buffer_destroy: element deleted on PE %d, not %d\n", pe, dstPe);
    reports++;
    phase = "deleted, waiting for quiescence";
    if (mode == ELEMENT || mode == JUSTMIGRATED) CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }

  void quiet() {
    if (reports != 1)
      CkAbort("pup_buffer_destroy %s: %d deletions reported at quiescence, expected 1\n", modeNames[mode], reports);
    if (resumedEarly)
      CkAbort("pup_buffer_destroy resumed: ResumeFromSync ran before the element's zero-copy pup data landed\n");
    if (gets && (mode == JUSTMIGRATED || mode == RESUMED) && !released)
      CkAbort("pup_buffer_destroy %s: quiescence before the gets were released\n", modeNames[mode]);
    CkPrintf("pup_buffer_destroy %s: PASS (%s)\n", modeNames[mode],
             gets ? "the element was deleted after its zero-copy gets" : "no gets: one process");
    CkExit();
  }
};

// Parks every PE's zero-copy pup gets, and releases them.
class Probe : public CBase_Probe {
public:
  Probe() {}
  void park() {
    CkZcPupTestParkGets(true);
    contribute(CkCallback(CkReductionTarget(Main, parked), mainProxy));
  }
  void release() { CkZcPupTestParkGets(false); }
  // on the element's new PE: its gets are still parked; release every PE's
  void checkParkedRelease() {
    if (CkZcPupTestParked() == 0)
      CkAbort("pup_buffer_destroy %s: no gets parked on PE %d at the release\n", modeNames[mode], CkMyPe());
    thisProxy.release();
  }
  // justmigrated: the element has unpacked here with its gets parked
  void releaseParked() {
    if (CkZcPupTestParked() == 0) CkAbort("pup_buffer_destroy justmigrated: no gets parked on PE %d\n", CkMyPe());
    CkZcPupTestParkGets(false);
  }
  // element: once the element's ckDestroy waits for the gets, release them
  void releaseWhenBuffered(CkArrayID aid, CmiUInt8 id) {
    CkLocMgr* mgr = CProxy_ArrayBase(aid).ckLocMgr();
    auto it = mgr->bufferedActiveRgetMsgs.find(id);
    if (it == mgr->bufferedActiveRgetMsgs.end())
      CkAbort("pup_buffer_destroy element: the element has no gets waiting on PE %d\n", CkMyPe());
    if (it->second.empty()) {
      thisProxy[CkMyPe()].releaseWhenBuffered(aid, id);  // not yet: look again after the next messages
      return;
    }
    if (CkZcPupTestParked() == 0) CkAbort("pup_buffer_destroy element: no gets parked on PE %d\n", CkMyPe());
    CkZcPupTestParkGets(false);
  }
  // inline, inline-bound: a direct call into the element, which runs at once
  void destroyInline(CkArrayID aid) { CProxy_A(aid)[0].destroyNow(); }
  // insert-bound: on the element's new PE, while its gets are parked; the
  // insertion message is handled here
  void insertSibling(CkArrayID bid) { CProxy_A(bid)[0].insert(1, CkMyPe()); }
  // create-bound: on the element's new PE, while its gets are parked; B's
  // element does not exist, and a [createhere] message creates it here
  void createSibling(CkArrayID bid) { CProxy_A(bid)[0].born(); }
};

class A : public CBase_A {
  int tag = 0;
  char* d = nullptr;
  bool arrived = false, justMigrated = false;
  bool fromOtherProcess = false;  // unpacked here from another process: its data came by gets
  CkRegion r;
  CkCounter c;

public:
  A(int t) : tag(t) {
    d = (char*)zeroAlloc(N);
    for (size_t i = 0; i < N; i++) d[i] = pattern(i, tag);
    usesAtSync = mode == OWNER || mode == RESUMED || mode == RESUMED_EXIT;
    if (mode == OWNER) {
      r = CkRegion::alloc(4096);
      c = CkCounter(1);
    }
  }
  A() : A(1) {}  // create-bound: B's element
  A(CkMigrateMessage* m) : CBase_A(m) {}
  ~A() {
    // the copy that arrived reports; the one a migration leaves behind does not
    if (arrived) mainProxy.destroyed(tag, CkMyPe(), landed(d, tag), justMigrated);
    free(d);
  }

  void move(int pe) { migrateMe(pe); }
  void step() { AtSync(); }
  void ResumeFromSync() {
    if (mode == RESUMED) contribute(CkCallback(CkReductionTarget(Main, stepResumed), mainProxy));
    if (mode != RESUMED_EXIT) return;
    // the resume that waited for the arrival: destroy A whole, then CkExit
    // at once, whose scheduler handles the destroy inside the arrival's work
    if (!arrived || CkMyPe() != dstPe)
      CkAbort("pup_buffer_destroy resumed_exit: ResumeFromSync on PE %d, %s\n", CkMyPe(),
              arrived ? "not the element's new PE" : "without a migration");
    const bool dataLanded = landed(d, tag);
    if (!justMigrated || !dataLanded)
      CkAbort("pup_buffer_destroy resumed_exit: ResumeFromSync with ckJustMigrated %s and the data %s\n",
              justMigrated ? "run" : "not run", dataLanded ? "landed" : "not landed");
    CProxy_CkArray(thisArrayID).ckDestroy();
    if (fromOtherProcess)
      CkPrintf("pup_buffer_destroy resumed_exit: PASS (the element arrived on PE %d from another process with "
               "zero-copy gets, and its ckJustMigrated ran and its data landed before its ResumeFromSync, which sent "
               "the whole-array destroy and called CkExit)\n",
               CkMyPe());
    else
      CkPrintf("pup_buffer_destroy resumed_exit: PASS (no gets: one process; its ckJustMigrated ran before its "
               "ResumeFromSync, which sent the whole-array destroy and called CkExit)\n");
    CkExit();
  }
  void ckJustMigrated() {
    if (!landed(d, tag)) CkAbort("pup_buffer_destroy: ckJustMigrated before the element's data landed\n");
    justMigrated = true;
    // the remedy the direct-deletion abort names; nothing may touch the element after it
    if (mode == JUSTMIGRATED && tag == 0) ckDestroy();
  }
  void destroyNow() { ckDestroy(); }
  void born() { mainProxy.bornAt(CkMyPe()); }

  void pup(PUP::er& p) {
    p | tag;
    int from = CkMyPe();
    p | from;
    if (mode == OWNER) {
      p | r;
      p | c;
    }
    p.pup_buffer(d, N, zeroAlloc, free);
    if (p.isPacking()) d = nullptr;  // the runtime frees it once the new PE has it
    if (p.isUnpacking()) {
      arrived = true;
      fromOtherProcess = CkNodeOf(from) != CkMyNode();
      if (tag == 0) {  // A's element; B's (tag 1) moves with it
        if (mode == ELEMENT) thisProxy[thisIndex].ckDestroy();
        mainProxy.arriving(CkMyPe(), CkNodeOf(from) != CkMyNode(), CkMigratable::ckGetID());
      }
    }
  }
};

#include "pup_buffer_destroy.def.h"
