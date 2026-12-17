// PE 0 sends two messages to the last PE through an entry method with a
// nocopy parameter, each source made with CkSendBuffer and the default modes:
// one with an empty array (0 bytes) and one with a non-empty array as a
// control. Run with two processes, the last PE is in the other process.
//
// The receiver checks each array's size and the control's bytes; the sender's
// source callback must fire once per message; and every PE must see the same
// count of registered buffers in its process (reconverse's
// CmiRegisteredBuffers) at the end as before the sends.
//
// The end is an event, not a delay: Main has both messages and both source
// callbacks, then waits for quiescence, so that a second firing of a source
// callback or a release still in flight would arrive before the check.
#include "nocopy_empty.decl.h"
#include <climits>

// LONG_MIN: not counted (a reconverse without CmiRegisteredBuffers)
#if defined(__ELF__) || defined(__APPLE__)
long CmiRegisteredBuffers(void) __attribute__((weak));
static long registeredBuffers() { return CmiRegisteredBuffers ? CmiRegisteredBuffers() : LONG_MIN; }
#else
static long registeredBuffers() { return LONG_MIN; }
#endif

CProxy_Main mainProxy;
CProxy_Peer peerProxy;

enum { EMPTY = 0, CONTROL = 1 };
static const int controlSize = 64 * 1024;

static char pattern(int i) { return (char)(i * 13 + 5); }

class Main : public CBase_Main {
  int receivedCount[2] = {0, 0};
  int sourceCount[2] = {0, 0};
  bool waiting = false;

  void maybeQuiet() {
    for (int w = 0; w < 2; w++)
      if (receivedCount[w] == 0 || sourceCount[w] == 0) return;
    if (waiting) return;
    waiting = true;
    CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }

public:
  Main(CkArgMsg* m) {
    delete m;
    mainProxy = thisProxy;
    CkPrintf("nocopy_empty: PE 0 to PE %d, %d PEs in %d processes\n", CkNumPes() - 1,
             CkNumPes(), CkNumNodes());
    peerProxy = CProxy_Peer::ckNew();
  }

  // Every PE has its count from before the sends.
  void ready() { peerProxy[0].start(); }

  void received(int which) {
    receivedCount[which]++;
    maybeQuiet();
  }

  void sourceDone(int which) {
    sourceCount[which]++;
    maybeQuiet();
  }

  void quiet() { peerProxy.check(); }

  void checked(int mismatches) {
    for (int w = 0; w < 2; w++)
      if (receivedCount[w] != 1 || sourceCount[w] != 1)
        CkAbort("nocopy_empty: %s message: received %d times, source callback fired %d times\n",
                w == EMPTY ? "empty" : "control", receivedCount[w], sourceCount[w]);
    if (mismatches != 0)
      CkAbort("nocopy_empty: %d PEs see a changed count of registered buffers\n", mismatches);
    CkPrintf("nocopy_empty: PASS\n");
    CkExit();
  }
};

class Peer : public CBase_Peer {
  long before;
  char emptyBuf[1];
  std::vector<char> control;

public:
  Peer() : before(registeredBuffers()) {
    contribute(CkCallback(CkReductionTarget(Main, ready), mainProxy));
  }

  void start() {
    const int dest = CkNumPes() - 1;
    control.resize(controlSize);
    for (int i = 0; i < controlSize; i++) control[i] = pattern(i);
    CkCallback emptyCb(CkIndex_Peer::emptySent(nullptr), thisProxy[CkMyPe()]);
    CkCallback controlCb(CkIndex_Peer::controlSent(nullptr), thisProxy[CkMyPe()]);
    thisProxy[dest].recv(EMPTY, CkSendBuffer(emptyBuf, emptyCb), 0);
    thisProxy[dest].recv(CONTROL, CkSendBuffer(control.data(), controlCb), controlSize);
  }

  void recv(int which, char* data, int n) {
    const int expected = which == EMPTY ? 0 : controlSize;
    if (n != expected)
      CkAbort("nocopy_empty: %s message has %d bytes, not %d\n",
              which == EMPTY ? "empty" : "control", n, expected);
    for (int i = 0; i < n; i++)
      if (data[i] != pattern(i))
        CkAbort("nocopy_empty: control byte %d is %d, not %d\n", i, data[i], pattern(i));
    mainProxy.received(which);
  }

  void emptySent(CkDataMsg* m) {
    delete m;
    mainProxy.sourceDone(EMPTY);
  }

  void controlSent(CkDataMsg* m) {
    delete m;
    mainProxy.sourceDone(CONTROL);
  }

  void check() {
    long after = registeredBuffers();
    int mismatch = 0;
    if (before == LONG_MIN) {
      if (CkMyPe() == 0) CkPrintf("nocopy_empty: registrations not counted (no CmiRegisteredBuffers)\n");
    } else if (after != before) {
      CkPrintf("nocopy_empty: PE %d: %ld registered buffers before the sends, %ld after\n",
               CkMyPe(), before, after);
      mismatch = 1;
    }
    contribute(sizeof(int), &mismatch, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, checked), mainProxy));
  }
};

#include "nocopy_empty.def.h"
