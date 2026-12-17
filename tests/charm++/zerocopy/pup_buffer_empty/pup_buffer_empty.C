// An array element whose pup has two empty pup_buffers (0 elements, one with
// the default allocator and one with a custom allocator) and one non-empty
// pup_buffer as a control migrates with migrateMe((CkMyPe()+1)%CkNumPes()).
// Run with two processes of two PEs each, so some of these migrations go to
// another process, where a pup_buffer normally travels as a zero-copy get, and
// some stay in their process, where the destination takes the source's pointer.
// Main aborts if, with more than one process, no migration crossed processes,
// or, with more PEs than processes, none stayed in its process.
//
// The test checks that the control buffer arrives intact and that, once the
// migrations are over, every PE sees the same count of registered buffers in
// its process (reconverse's CmiRegisteredBuffers) as before them.
//
// "Over" is two events, not a delay: every element has run ckJustMigrated
// (reduction to Main::arrived, which also counts the migrations that crossed
// processes and those that stayed in one), and the control buffer's deallocate
// has run on the source PE once per migration that crossed processes
// (Main::sourceReleased). The runtime releases the
// source registration just before it calls deallocate. Main then waits for
// quiescence, which covers the destination's get completion and the release
// of the destination registration, and has every PE compare its count.
#include "pup_buffer_empty.decl.h"
#include <climits>

// LONG_MIN: not counted (a reconverse without CmiRegisteredBuffers)
#if defined(__ELF__) || defined(__APPLE__)
long CmiRegisteredBuffers(void) __attribute__((weak));
static long registeredBuffers() { return CmiRegisteredBuffers ? CmiRegisteredBuffers() : LONG_MIN; }
#else
static long registeredBuffers() { return LONG_MIN; }
#endif

CProxy_Main mainProxy;
CProxy_Checker checkerProxy;
int numElems;

static const int controlSize = 4096;

static int pattern(int index, int i) { return index * 7919 + i; }

static void *allocInts(size_t n) { return new int[n]; }
static void freeInts(void *p) { delete[] (int *)p; }

// The control buffer's deallocate: runs on the source PE after the source
// registration is released, once the destination has fetched the buffer.
static void freeControl(void *p) {
  delete[] (int *)p;
  mainProxy.sourceReleased();
}

class Main : public CBase_Main {
  bool allArrived = false;
  int crossed = 0;
  int stayed = 0;
  int released = 0;
  bool waiting = false;

  void maybeQuiet() {
    if (!allArrived || released != crossed || waiting) return;
    waiting = true;
    CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }

public:
  Main(CkArgMsg* m) {
    delete m;
    mainProxy = thisProxy;
    numElems = 2 * CkNumPes();
    CkPrintf("pup_buffer_empty: %d elements on %d PEs in %d processes\n",
             numElems, CkNumPes(), CkNumNodes());
    checkerProxy = CProxy_Checker::ckNew();
  }

  // Every PE has its count from before any migration.
  void ready() {
    CProxy_Elem elems = CProxy_Elem::ckNew(numElems);
    elems.go();
  }

  void arrived(int nCrossed, int nStayed) {
    crossed = nCrossed;
    stayed = nStayed;
    allArrived = true;
    if (CkNumNodes() > 1 && crossed == 0)
      CkAbort("pup_buffer_empty: no migration crossed processes\n");
    if (CkNumPes() > CkNumNodes() && stayed == 0)
      CkAbort("pup_buffer_empty: no migration stayed in its process\n");
    maybeQuiet();
  }

  void sourceReleased() {
    released++;
    maybeQuiet();
  }

  void quiet() { checkerProxy.check(); }

  void checked(int mismatches) {
    if (mismatches != 0)
      CkAbort("pup_buffer_empty: %d PEs see a changed count of registered buffers\n", mismatches);
    CkPrintf("pup_buffer_empty: %d migrations, %d between processes, %d within one: PASS\n",
             numElems, crossed, stayed);
    CkExit();
  }
};

class Checker : public CBase_Checker {
  long before;

public:
  Checker() : before(registeredBuffers()) {
    contribute(CkCallback(CkReductionTarget(Main, ready), mainProxy));
  }

  void check() {
    long after = registeredBuffers();
    int mismatch = 0;
    if (before == LONG_MIN) {
      if (CkMyPe() == 0) CkPrintf("pup_buffer_empty: registrations not counted (no CmiRegisteredBuffers)\n");
    } else if (after != before) {
      CkPrintf("pup_buffer_empty: PE %d: %ld registered buffers before the migrations, %ld after\n",
               CkMyPe(), before, after);
      mismatch = 1;
    }
    contribute(sizeof(int), &mismatch, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, checked), mainProxy));
  }
};

class Elem : public CBase_Elem {
  int *control = nullptr;
  int *emptyDefault = nullptr;
  int *emptyCustom = nullptr;
  int origin = -1;

public:
  Elem() {
    control = new int[controlSize];
    for (int i = 0; i < controlSize; i++) control[i] = pattern(thisIndex, i);
  }
  Elem(CkMigrateMessage*) {}

  void pup(PUP::er& p) {
    p | origin;
    p.pup_buffer(emptyDefault, 0);
    p.pup_buffer(emptyCustom, 0, allocInts, freeInts);
    p.pup_buffer(control, controlSize, allocInts, freeControl);
  }

  void go() {
    origin = CkMyPe();
    migrateMe((CkMyPe() + 1) % CkNumPes());
  }

  void ckJustMigrated() {
    if (CkMyPe() != (origin + 1) % CkNumPes())
      CkAbort("pup_buffer_empty: element %d is on PE %d, not %d\n", thisIndex, CkMyPe(),
              (origin + 1) % CkNumPes());
    for (int i = 0; i < controlSize; i++)
      if (control[i] != pattern(thisIndex, i))
        CkAbort("pup_buffer_empty: element %d: control[%d] is %d, not %d\n", thisIndex, i,
                control[i], pattern(thisIndex, i));
    const int crossed = CkNodeOf(origin) != CkMyNode() ? 1 : 0;
    int counts[2] = {crossed, 1 - crossed};  // crossed processes, stayed in one
    contribute(sizeof(counts), counts, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, arrived), mainProxy));
  }
};

#include "pup_buffer_empty.def.h"
