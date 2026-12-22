// Kernels and completion delays of known length, for +gputrace. After every
// callback the program prints what it saw itself, for check.py: the callback's
// name and, in us of the trace clock, the launch and the callback's start.
#include "hapi.h"
#include "gputrace.decl.h"

extern double CmiTraceTimer();
void launchSpin(long long ns, hapiStream_t stream);  // gputrace.cu

static const int kEach = 20;
static CProxy_Main mainProxy;

static double us() { return CmiTraceTimer() * 1e6; }

static void spin(double length) {
  const double start = us();
  while (us() - start < length) {}
}

struct Main : CBase_Main {
  int step = 0;
  CProxy_Worker worker;

  Main(CkArgMsg* m) {
    delete m;
    mainProxy = thisProxy;
    worker = CProxy_Worker::ckNew(1);
    thisProxy.next();
  }

  void next() {
    const int phase = step / kEach, first = step % kEach == 0;
    step++;
    switch (phase) {
      case 0: worker[0].idle(); break;
      case 1: worker[0].busy(); break;
      case 2: worker[0].queued(); break;
      case 3:
        if (first) traceEnd();
        worker[0].untraced();
        break;
      case 4:
        if (first) traceBegin();
        worker[0].again();
        break;
      default: CkExit();
    }
  }
};

struct Worker : CBase_Worker {
  hapiStream_t stream;
  double launched = 0;

  Worker() { hapiCheck(hapiStreamCreate(&stream)); }

  void launch(int callback) {
    launched = us();
    launchSpin(100000, stream);
    hapiAddCallback(stream, new CkCallback(callback, thisProxy[thisIndex]));
  }

  void idle() { launch(CkIndex_Worker::idleDone()); }
  void busy() {
    launch(CkIndex_Worker::busyDone());
    spin(600);
  }
  void queued() {
    launch(CkIndex_Worker::queuedDone());
    for (int i = 0; i < 5; i++) thisProxy[thisIndex].filler();
  }
  void untraced() { launch(CkIndex_Worker::untracedDone()); }
  void again() { launch(CkIndex_Worker::againDone()); }
  void filler() { spin(200); }

  void done(const char* name) {
    CkPrintf("SAW %s %.1f %.1f\n", name, launched, us());
    mainProxy.next();
  }
  void idleDone() { done("idleDone"); }
  void busyDone() { done("busyDone"); }
  void queuedDone() { done("queuedDone"); }
  void untracedDone() { done("untracedDone"); }
  void againDone() { done("againDone"); }
};

#include "gputrace.def.h"
