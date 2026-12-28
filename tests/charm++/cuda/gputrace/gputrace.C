// Kernels and completions in a known order, for +gputrace; check.py compares
// the file with it. Nothing depends on the speed of the GPU or the host: a
// kernel runs until the worker opens its gate, so the program decides which
// entry method is running when the work ends, and what is queued by then.
//
// The worker is on the last PE, Main on PE 0. After every callback the worker
// prints the callback's name, its PE and its time, in us of the trace clock.
//
//   -stream legacy, -stream thread   launch on one of CUDA's default streams,
//                                    and name it to hapiAddCallback as stream 0
//   -shared                          a second worker, on PE 0, takes turns with
//                                    the first on one stream (one device only)
//   -untraced                        only 20 callbacks while the worker's PE is
//                                    not tracing and PE 0 is, then 20 while
//                                    both are
//   -exit                            only a kernel that still runs at CkExit,
//                                    with a callback that never does
#include "hapi.h"
#include "gputrace.decl.h"
#include <cstdlib>
#include <cstring>
#include <thread>
#include <unistd.h>

extern double CmiTraceTimer();
void launchGated(const int* gate, int turn, hapiStream_t stream);  // gputrace.cu

static const int kEach = 20;
static const int kFillers = 5;
static CProxy_Main mainProxy;
/*readonly*/ int streamKind;  // 0: created, 1: legacy default, 2: per-thread default

static double us() { return CmiTraceTimer() * 1e6; }

// Room for the error of matching the GPU's clock to the trace clock, around an
// event that check.py looks for inside an entry method.
static void margin() {
  const double start = us();
  while (us() - start < 100) {}
}

// The stream and the gate of the process's workers.
struct Gated {
  hapiStream_t launch, callback;
  int* gate;
  int turn = 0;

  Gated() {
    launch = streamKind == 1 ? cudaStreamLegacy : cudaStreamPerThread;
    callback = 0;
    if (streamKind == 0) {
      hapiCheck(hapiStreamCreate(&launch));
      callback = launch;
    }
    hapiCheck(hapiMallocHost((void**)&gate, sizeof(*gate)));
    *gate = 0;
  }
  void start() { launchGated(gate, ++turn, launch); }
  void open() { __atomic_store_n(gate, turn, __ATOMIC_SEQ_CST); }
  static bool busy(hapiStream_t s) { return hapiStreamQuery(s) == hapiErrorNotReady; }
  // HAPI writes the flag of stream 0 on the thread's default stream.
  bool busy() const { return busy(launch) || busy(cudaStreamPerThread); }
};
static Gated& gated() {
  static Gated g;
  return g;
}

struct Main : CBase_Main {
  int step = 0;
  bool shared = false, untraced = false;
  CProxy_Worker worker;

  Main(CkArgMsg* m) {
    bool atExit = false;
    streamKind = 0;
    for (int i = 1; i < m->argc; i++) {
      if (!strcmp(m->argv[i], "-shared")) shared = true;
      else if (!strcmp(m->argv[i], "-untraced")) untraced = true;
      else if (!strcmp(m->argv[i], "-exit")) atExit = true;
      else if (!strcmp(m->argv[i], "-stream") && i + 1 < m->argc)
        streamKind = strcmp(m->argv[++i], "legacy") ? 2 : 1;
    }
    delete m;
    if (atExit) {
      stillRunning();
      return;
    }
    mainProxy = thisProxy;
    worker = CProxy_Worker::ckNew();
    worker[0].insert(CkNumPes() - 1);
    if (shared) worker[1].insert(0);
    worker.doneInserting();
    thisProxy.next();
  }

  // On the last device, which +gpumap none leaves to the program. If the exit
  // does not wait for the kernel, it comes long before the gate opens.
  void stillRunning() {
    int devices;
    hapiCheck(hapiGetDeviceCount(&devices));
    hapiCheck(hapiSetDevice(devices - 1));
    gated().start();
    hapiAddCallback(gated().callback, new CkCallback(CkCallback::ignore));
    std::thread([] { sleep(2); gated().open(); }).detach();
    CkExit();
  }

  void next() {
    const int phase = step / kEach;
    const bool first = step % kEach == 0;
    step++;
    if (shared) {
      if (phase == 0) worker[step % 2].idle();
      else if (phase == 1) worker[step % 2].busy();
      else CkExit();
      return;
    }
    if (untraced) {
      if (phase == 0) worker[0].unlogged(first);
      else if (phase == 1) worker[0].again(first);
      else CkExit();
      return;
    }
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
      case 6: worker[0].unlogged(first); break;
      default: CkExit();
    }
  }
};

struct Worker : CBase_Worker {
  Worker() {}

  void launch(int callback) {
    gated().start();
    hapiAddCallback(gated().callback, new CkCallback(callback, thisProxy[thisIndex]));
  }
  void open() { gated().open(); }
  // The kernel ends, and HAPI's flag is written, inside the caller.
  void finish() {
    margin();
    open();
    while (gated().busy()) {}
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
  // If another PE of the process is still tracing, its kernels are recorded,
  // and the first callback is pending when this PE stops.
  void unlogged(bool first) {
    const bool others = CkMyNodeSize() > 1;
    if (first && !others) traceEnd();
    launch(CkIndex_Worker::unloggedDone());
    if (first && others) traceEnd();
    open();
  }

  void done(const char* name) {
    CkPrintf("SAW %s %d %.3f\n", name, CkMyPe(), us());
    margin();
    mainProxy.next();
  }
  void idleDone() { done("idleDone"); }
  void busyDone() { done("busyDone"); }
  void queuedDone() { done("queuedDone"); }
  void partlyDone() { done("partlyDone"); }
  void untracedDone() { done("untracedDone"); }
  void againDone() { done("againDone"); }
  void unloggedDone() { done("unloggedDone"); }
};

#include "gputrace.def.h"
