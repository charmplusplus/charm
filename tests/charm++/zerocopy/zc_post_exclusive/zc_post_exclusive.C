// A post message's regular delivery to an [exclusive] nodegroup entry method
// while another PE of the process holds the nodegroup's lock. The generated
// wrapper re-sends a copy of the message to the node and the original is
// freed, so the wrapper must end the original's tracking there
// (CkRdmaPostDelivered): otherwise the PEs' migration counts (CkMigrationCounts,
// which a disk checkpoint and a rescale point wait on) show one migration
// started and never finished.
//
// The order is fixed by messages, with no timer:
//  1. PE 0 sends NG.recv to node 0; its post entry method runs on some PE P of
//     node 0 and matches the tag without a buffer (an async post).
//  2. Locker on another PE A of node 0 takes the nodegroup's lock, asks
//     Locker on P to post the buffer, and spins until P releases it.
//  3. Locker on P posts the buffer: the transfer is a copy within the process
//     and pushes the regular delivery onto P's queue. P then pushes a Converse
//     message behind it onto the same queue. The scheduler moves the delivery
//     into P's priority queue (CsdSchedQueue) when it takes it, so the Converse
//     message, taken next, puts itself at the back of that queue once more.
//     P runs the delivery first: the lock is taken, so the wrapper re-sends a
//     copy. Then the Converse message lets A go.
//  4. A releases the lock; the copy runs the regular entry method. After
//     quiescence the summed counts must show as many finished as started.
// The test also checks that step 3 took the re-send path: the delivery's
// tracking ended on P before the Converse message let A go, and the regular
// entry method ran after it. Were the delivery to run after that message, the
// lock could be free and the counts would balance without the re-send path
// being reached.
#include "zc_post_exclusive.decl.h"
#include <atomic>
#include <cstring>

CProxy_Main mainProxy;
CProxy_Locker lockers;
CProxy_NG ngProxy;

static const int bufSize = 4096;
static const int TAG = 7;
static char srcBuf[bufSize];
static char postBuf[bufSize];
static std::atomic<int> g_release{0};
// on P: finished migrations after the post, and the change when A is let go
static long long g_finishedAtPost = 0;
static std::atomic<long long> g_endedUnderLock{-1};
static int releaseHandlerIdx;

static char pattern(int i) { return (char)(i * 13 + 5); }

struct ReleaseMsg {
  char header[CmiMsgHeaderSizeBytes];
  int hops;
};

// first run: behind the delivery in CsdSchedQueue; second run: let A go
static void releaseHandler(void *msg) {
  ReleaseMsg *m = (ReleaseMsg *)msg;
  if (m->hops++ == 0) {
    CsdEnqueue(msg);
    return;
  }
  CmiFree(msg);
  long long started, finished;
  CkMigrationCounts(&started, &finished);
  g_endedUnderLock.store(finished - g_finishedAtPost);
  g_release.store(1, std::memory_order_release);
}

void registerReleaseHandler() { releaseHandlerIdx = CmiRegisterHandler((CmiHandler)releaseHandler); }

class Main : public CBase_Main {
  long started0 = 0, finished0 = 0;
  int postPe = -1, events = 0;

  static void sums(CkReductionMsg *m, long &started, long &finished) {
    const long *v = (const long *)m->getData();
    started = v[0];
    finished = v[1];
    delete m;
  }

  // the regular entry method, the lock holder and the source callback
  void event() {
    if (++events == 3) CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }

public:
  Main(CkArgMsg *m) {
    delete m;
    mainProxy = thisProxy;
    if (CkNodeSize(0) < 2) {
      CkPrintf("zc_post_exclusive: process 0 has %d PE; the test needs 2. Passing without a run\n", CkNodeSize(0));
      CkExit();
      return;
    }
    CkPrintf("zc_post_exclusive: %d PEs in %d processes\n", CkNumPes(), CkNumNodes());
    for (int i = 0; i < bufSize; i++) srcBuf[i] = pattern(i);
    lockers = CProxy_Locker::ckNew();
    ngProxy = CProxy_NG::ckNew();
    lockers.counts(CkCallback(CkIndex_Main::counts0(NULL), thisProxy));
  }

  void counts0(CkReductionMsg *m) {
    sums(m, started0, finished0);
    CkCallback cb(CkIndex_Main::sourceDone(NULL), thisProxy);
    ngProxy[0].recv(CkSendBuffer(srcBuf, cb), bufSize);
  }

  // The post entry method ran on pe, which holds the match; another PE of
  // process 0 takes the lock.
  void posted(int pe) {
    postPe = pe;
    const int first = CkNodeFirst(0);
    int a = first + (pe - first + 1) % CkNodeSize(0);
    lockers[a].hold(pe);
  }

  void released() { event(); }

  void got(int pe) {
    CkPrintf("zc_post_exclusive: the regular entry method ran on PE %d (the post on PE %d)\n", pe, postPe);
    event();
  }

  void sourceDone(CkDataMsg *m) {
    delete m;
    event();
  }

  void quiet() { lockers.counts(CkCallback(CkIndex_Main::counts1(NULL), thisProxy)); }

  void counts1(CkReductionMsg *m) {
    long started, finished;
    sums(m, started, finished);
    started -= started0;
    finished -= finished0;
    if (started != 1 || finished != 1)
      CkAbort("zc_post_exclusive: the PEs' migration counts changed by %ld started and %ld finished; expected 1 "
              "and 1 (the post message re-sent under the taken lock was not ended)\n", started, finished);
    // The delivery's tracking ends when the entry method has run, or, under a
    // taken lock, when the wrapper re-sends a copy. The entry method ran after
    // A was let go (NG::recv checks), so an end before is the re-send.
    if (g_endedUnderLock.load() != 1)
      CkAbort("zc_post_exclusive: %lld tracking ends on PE %d before the lock holder was let go; expected 1 "
              "(the regular delivery did not run under the taken lock, so the [exclusive] re-send path was "
              "not reached, or the re-send did not end the tracking)\n", g_endedUnderLock.load(), postPe);
    CkPrintf("zc_post_exclusive: passed\n");
    CkExit();
  }
};

class NG : public CBase_NG {
public:
  NG() {}

  // first delivery: match the tag, post the buffer later (Locker::go)
  void recv(char *data, int n, CkNcpyBufferPost *ncpyPost) {
    CkMatchBuffer(ncpyPost, 0, TAG);
    mainProxy.posted(CkMyPe());
  }

  void recv(char *data, int n) {
    if (g_release.load(std::memory_order_acquire) == 0)
      CkAbort("zc_post_exclusive: the regular entry method ran before the lock holder was let go\n");
    if (data != postBuf || n != bufSize) CkAbort("zc_post_exclusive: received %p (%d bytes), posted %p\n", data, n, postBuf);
    for (int i = 0; i < n; i++)
      if (data[i] != pattern(i)) CkAbort("zc_post_exclusive: byte %d wrong\n", i);
    mainProxy.got(CkMyPe());
  }
};

class Locker : public CBase_Locker {
public:
  Locker() {}

  // On another PE of process 0 than the post: take the lock, let the post PE
  // deliver into it, and hold it until that PE has tried.
  void hold(int postPe) {
    NG *ng = ngProxy.ckLocalBranch();
    CmiLock(ng->__nodelock);
    thisProxy[postPe].go();
    while (g_release.load(std::memory_order_acquire) == 0) {
    }
    CmiUnlock(ng->__nodelock);
    mainProxy.released();
  }

  // On the post PE: the transfer is a copy, which pushes the regular delivery
  // onto this PE's queue; the release message goes behind it.
  void go() {
    CkPostBuffer(postBuf, bufSize, TAG, ngProxy.ckLocalBranch());
    long long started;
    CkMigrationCounts(&started, &g_finishedAtPost);
    ReleaseMsg *msg = (ReleaseMsg *)CmiAlloc(sizeof(ReleaseMsg));
    msg->hops = 0;
    CmiSetHandler(msg, releaseHandlerIdx);
    CmiPushPE(CmiMyRank(), msg);
  }

  void counts(CkCallback cb) {
    long long started, finished;
    CkMigrationCounts(&started, &finished);
    long v[2] = {(long)started, (long)finished};
    contribute(sizeof(v), v, CkReduction::sum_long, cb);
  }
};

#include "zc_post_exclusive.def.h"
