// Kernels and completions in a known order, for +gputrace; check.py compares
// the file with it. Nothing depends on the speed of the GPU or the host: a
// kernel runs until the worker opens its gate, so the program decides which
// entry method is running when the work ends, and what is queued by then.
//
// The worker is on the last PE, Main on PE 0. After every callback the worker
// prints the callback's name and its time, in us of the trace clock.
#include "hapi.h"
#include "gputrace.decl.h"

extern double CmiTraceTimer();
void launchGated(const int* gate, int turn, hapiStream_t stream);  // gputrace.cu

static const int kEach = 20;
static const int kFillers = 5;
static CProxy_Main mainProxy;

static double us() { return CmiTraceTimer() * 1e6; }

// Room for the error of matching the GPU's clock to the trace clock, around an
// event that check.py looks for inside an entry method.
static void margin() {
  const double start = us();
  while (us() - start < 100) {}
}

struct Main : CBase_Main {
  int step = 0;
  CProxy_Worker worker;

  Main(CkArgMsg* m) {
    delete m;
    mainProxy = thisProxy;
    worker = CProxy_Worker::ckNew();
    worker[0].insert(CkNumPes() - 1);
    worker.doneInserting();
    thisProxy.next();
  }

  void next() {
    const int phase = step / kEach;
    const bool first = step % kEach == 0;
    step++;
    switch (phase) {
      case 0: worker[0].idle(); break;
      case 1: worker[0].busy(); break;
      case 2: worker[0].queued(); break;
      case 3:
        if (first) traceEnd();
        worker[0].partly();
        break;
      case 4: worker[0].untraced(first); break;
      case 5:
        if (first) traceBegin();
        worker[0].again(first);
        break;
      default: CkExit();
    }
  }
};

struct Worker : CBase_Worker {
  hapiStream_t stream;
  int* gate;
  int turn = 0;

  Worker() {
    hapiCheck(hapiStreamCreate(&stream));
    hapiCheck(hapiMallocHost((void**)&gate, sizeof(*gate)));
    *gate = 0;
  }

  void launch(int callback) {
    launchGated(gate, ++turn, stream);
    hapiAddCallback(stream, new CkCallback(callback, thisProxy[thisIndex]));
  }
  void open() { __atomic_store_n(gate, turn, __ATOMIC_SEQ_CST); }
  // The kernel ends, and HAPI's flag is written, inside the caller.
  void finish() {
    margin();
    open();
    while (hapiStreamQuery(stream) == hapiErrorNotReady) {}
    margin();
  }

  void idle() {
    launch(CkIndex_Worker::idleDone());
    open();
  }
  void busy() {
    launch(CkIndex_Worker::busyDone());
    finish();
  }
  void queued() {
    launch(CkIndex_Worker::queuedDone());
    for (int i = 0; i < kFillers; i++) thisProxy[thisIndex].filler(i);
  }
  // The callback's message is sent after the first: behind all the others.
  void filler(int i) {
    if (i == 0) finish();
    else margin();
  }
  void partly() {
    launch(CkIndex_Worker::partlyDone());
    open();
  }
  void untraced(bool first) {
    if (first) traceEnd();
    launch(CkIndex_Worker::untracedDone());
    open();
  }
  void again(bool first) {
    if (first) traceBegin();
    launch(CkIndex_Worker::againDone());
    open();
  }

  void done(const char* name) {
    CkPrintf("SAW %s %.3f\n", name, us());
    margin();
    mainProxy.next();
  }
  void idleDone() { done("idleDone"); }
  void busyDone() { done("busyDone"); }
  void queuedDone() { done("queuedDone"); }
  void partlyDone() { done("partlyDone"); }
  void untracedDone() { done("untracedDone"); }
  void againDone() { done("againDone"); }
};

#include "gputrace.def.h"
