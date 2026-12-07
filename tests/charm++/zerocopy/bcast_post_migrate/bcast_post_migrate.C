// An element of an array arrives by migration on a PE of a zero-copy Post API
// broadcast to the array while the broadcast is in flight there, without
// having received it on the PE it left. One process; the mover spins in
// hold() on its PE so that the PE does not take the broadcast while the mover
// is there, then moves at once.
//
//   a (+p2): elements 0, 1 on PE 0 (the first receiving PE), 2 (the mover)
//      and 3 on PE 1. Element 1 posts in delayedPost(), which lets the mover go
//      and waits until it has left, so the mover's arrival on PE 0 is queued
//      ahead of the ALL_DONE message that the last post queues.
//   b (+p2): as a, but element 0, which starts the transfer, posts late: the
//      mover arrives on PE 0 while the transfer has not read the data yet, so
//      it is counted and runs its post entry method.
//   c (+p3): elements 0, 1 on PE 0, 2 on PE 1, the mover 3 and 4 on PE 2.
//      Element 2 spins in pause() until PE 0 has started the transfer, so PE 1
//      is a peer of PE 0; the mover goes to PE 1 once PE 1 has taken its part.
//
// In a and c the mover receives the regular entry method with the data, without
// its post entry method; every element receives the broadcast once. Plain broadcasts
// follow so that, with +bcastEpochBits 8, each PE's store frees what it keeps
// of the zero-copy broadcast.
//
// The flags are process-wide atomics, so the test needs one process.
#include <atomic>
#include <thread>
#include "bcast_post_migrate.decl.h"

static constexpr int N = 1024;
static constexpr int numPings = 80; // past two cleaning passes at 8 epoch bits

CProxy_Main mainProxy;
CProxy_Elem elems;
int scenario;

static std::atomic<bool> holding{false};
static std::atomic<bool> go{false};
static std::atomic<bool> left{false};
static std::atomic<bool> arrived{false};
static std::atomic<bool> pausing{false};
static std::atomic<bool> started{false};

static int srcValue(int i) { return 7 * i + 3; }
static void watchdog(void *, double)
{
  CkAbort("bcast_post_migrate %c: not finished in 60 s\n", scenario);
}
static int numElems() { return scenario == 'c' ? 5 : 4; }
static int mover() { return scenario == 'c' ? 3 : 2; }
static int moverDest() { return scenario == 'c' ? 1 : 0; }
static int homePe(int i) { return scenario == 'c' ? (i < 2 ? 0 : i == 2 ? 1 : 2) : (i < 2 ? 0 : 1); }
// The element that posts in delayedPost()
static int latePoster() { return scenario == 'a' ? 1 : scenario == 'b' ? 0 : -1; }

class Main : public CBase_Main {
  int *src;

public:
  Main(CkArgMsg *m) {
    scenario = m->argc > 1 ? m->argv[1][0] : 'a';
    delete m;
    if (CkNumNodes() != 1) {
      CkPrintf("bcast_post_migrate: needs one process, skipped\n");
      CkExit();
      return;
    }
    if (scenario != 'a' && scenario != 'b' && scenario != 'c')
      CkAbort("bcast_post_migrate: scenario a, b or c\n");
    if (CkNumPes() != (scenario == 'c' ? 3 : 2))
      CkAbort("bcast_post_migrate: scenario %c runs with +p%d\n", scenario,
              scenario == 'c' ? 3 : 2);
    mainProxy = thisProxy;
    src = new int[N];
    for (int i = 0; i < N; i++) src[i] = srcValue(i);
    elems = CProxy_Elem::ckNew();
    for (int i = 0; i < numElems(); i++) elems[i].insert(homePe(i));
    elems.doneInserting();
  }

  void ready() {
    elems[mover()].hold(moverDest());
    while (!holding.load()) std::this_thread::yield();
    if (scenario == 'c') {
      elems[2].pause();
      while (!pausing.load()) std::this_thread::yield();
    }
    CcdCallFnAfter(watchdog, nullptr, 60000);
    elems.recv(CkSendBuffer(src), N);
  }

  void done() {
    for (int i = 0; i < numPings; i++) elems.ping();
  }

  void cleaned() {
    CkPrintf("bcast_post_migrate %c: all %d elements received the broadcast\n", scenario,
             numElems());
    delete[] src;
    CkExit();
  }
};

class Elem : public CBase_Elem {
  int *buf = nullptr;
  bool posted = false;
  bool received = false;
  int pings = 0;
  int tag() const { return 100 + thisIndex; }

public:
  Elem() {
    buf = new int[N];
    for (int i = 0; i < N; i++) buf[i] = -1;
    contribute(CkCallback(CkReductionTarget(Main, ready), mainProxy));
  }
  Elem(CkMigrateMessage *m) : CBase_Elem(m) {}
  ~Elem() { delete[] buf; }

  void pup(PUP::er &p) {
    p | posted;
    p | received;
    p | pings;
    if (p.isUnpacking()) buf = new int[N];
    PUParray(p, buf, N);
  }

  void ckJustMigrated() {
    CBase_Elem::ckJustMigrated();
    arrived.store(true);
  }

  // Moves at once (migrateMe would queue the move behind the broadcast that
  // reaches this PE while this spins)
  void hold(int toPe) {
    holding.store(true);
    while (!go.load()) std::this_thread::yield();
    ckEmigrate(toPe);
    left.store(true); // the element is gone: no member access from here
  }

  void pause() {
    pausing.store(true);
    while (!started.load()) std::this_thread::yield();
  }

  void delayedPost() {
    if (scenario == 'a') {
      go.store(true);
      while (!left.load()) std::this_thread::yield();
    } else if (!arrived.load()) { // b: the mover's arrival is queued on this PE
      thisProxy[thisIndex].delayedPost();
      return;
    }
    CkPostBuffer(buf, (size_t)N, tag());
  }

  void recv(int *data, int n, CkNcpyBufferPost *ncpyPost) {
    posted = true;
    started.store(true);
    CkMatchBuffer(ncpyPost, 0, tag());
    if (scenario == 'b' && thisIndex == 0) go.store(true);
    if (thisIndex == latePoster())
      thisProxy[thisIndex].delayedPost();
    else
      CkPostBuffer(buf, (size_t)N, tag());
  }

  void recv(int *data, int n) {
    if (received) CkAbort("element %d received the broadcast twice\n", thisIndex);
    received = true;
    if (scenario == 'c' && thisIndex == 2) go.store(true);
    // In a and c the mover must have missed the post entry, or the test did
    // not set up the arrival it is about
    if (posted == (thisIndex == mover() && scenario != 'b'))
      CkAbort("element %d on PE %d: post entry %s\n", thisIndex, CkMyPe(),
              posted ? "ran" : "did not run");
    if (n != N) CkAbort("element %d received n %d, expected %d\n", thisIndex, n, N);
    for (int i = 0; i < N; i++)
      if (data[i] != srcValue(i) || (posted && buf[i] != srcValue(i)))
        CkAbort("element %d: data[%d] = %d, buf[%d] = %d, expected %d\n", thisIndex, i,
                data[i], i, buf[i], srcValue(i));
    contribute(CkCallback(CkReductionTarget(Main, done), mainProxy));
  }

  void ping() {
    if (++pings == numPings)
      contribute(CkCallback(CkReductionTarget(Main, cleaned), mainProxy));
  }
};

#include "bcast_post_migrate.def.h"
