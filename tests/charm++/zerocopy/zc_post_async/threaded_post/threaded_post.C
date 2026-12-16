// A [threaded] entry method with a nocopypost parameter (charm#4465).
//
// Usage: ./threaded_post [leakRounds]     (any number of PEs; default about 1600)
//        ./threaded_post suspend-in-post  (expected to abort; see below)
//        ./threaded_post bcast-array      (expected to abort; see below)
//        ./threaded_post bcast-group      (expected to abort; see below)
//        ./threaded_post bcast-nodegroup  (expected to abort; see below)
//
// The post entry method of a [threaded] entry runs without a thread; only
// the regular entry method runs in the entry's thread, and the zero-copy code
// keeps the message between the two deliveries. Such an entry takes
// point-to-point messages only. Each round sends once to one kind of receiver:
//   CHARE_P2P    a singleton chare on the last PE;
//   GROUP_P2P    the group's branch on the last PE;
//   NGROUP_P2P   the nodegroup's branch on the last node;
//   ARRAY_P2P    the last element of an array with kElemsPerPe per PE;
// and posts the receiver's buffer in one of three modes:
//   INLINE  the post entry method sets the pointer to the receiver's buffer;
//   EARLY   the receiver posts with CkPostBuffer before the message, and the
//           post entry method calls CkMatchBuffer, which finds it;
//   LATE    the post entry method calls CkMatchBuffer, and the receiver posts
//           later with CkPostBuffer from a separate entry method.
// The post entry method checks that it runs in the scheduler's thread of its
// PE (recorded at startup), not in a thread of its own. The regular entry
// method checks that it got its own buffer, the values sent
// and the plain array parameter check (which lives in the message), then
// suspends in a [sync] call to its own ping and checks that ping ran while it
// was suspended. After it resumes it checks the data and check again, so a
// message freed under it shows, then writes a marker into its buffer.
//
// The first kCheckRounds rounds cycle through every kind and mode. Then come
// four leak phases of leakRounds rounds, one per kind, cycling through the
// modes. Each phase is measured in kSegments segments; a segment's growth is
// the difference of the memory usage (CmiMemoryUsage) at its two ends, taken
// at quiescence, when every thread of the last round has ended. In a run with
// one process, a phase whose smallest segment grows kRoundLeakBytes or more per
// round aborts: a leaked message is over 250 bytes, in every segment. So it
// catches a leak in every round, not one that leaves a segment flat. Now
// and then the usage steps up by one thread stack and stays there, with a
// threaded entry method without zero-copy parameters as well; the .ci file
// gives recv a 32 KB stack, so that a step adds about 110 bytes per round to
// the segment it falls in. Steps can fall in most segments of a phase (one run
// in 49 had three at about 200 bytes per round), but not in all. With several
// processes messages come from the comm backend's pool, which the probe does
// not see.
//
// suspend-in-post: the post entry method of a chare receiver makes the
// [sync] call. With error checking this aborts with a message naming the
// entry method; without, the program prints that it skipped the case.
//
// bcast-array, bcast-group, bcast-nodegroup: one round broadcasts to the
// [threaded] entry of the array, the group or the nodegroup; the broadcast
// call aborts on the sender in every build, with a message naming the entry
// method.
//
// Covers: Entry::genThreadedPostDispatch, Entry::genPostCall, ParamList::size (broadcast abort),
//   CkDeliverMessageReadonly, CkThreadedPostScope, CkThreadedPostCheckSuspend,
//   CkChareThreadListener_suspend, CkRdmaIssueRgets, CkPostBufferInternal, CkMatchBuffer
// Rules: the post entry method of a [threaded] entry runs in the scheduler's thread and only the
//   regular one in a thread (all kinds and modes); the thread does not free the message the
//   zero-copy code keeps (leak phases); a suspend in the post entry method aborts in
//   error-checking builds (suspend-in-post); a broadcast to such an entry, as to any entry
//   with nocopypost parameters, aborts at the sender, Q78 (bcast-array, bcast-group,
//   bcast-nodegroup)
// From: #4471 (fixes #4465), #4483

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "threaded_post.decl.h"

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ int leakRounds;
/*readonly*/ bool suspendInPost;
/*readonly*/ int bcastCase;  // a *_BCAST kind in a bcast-* run, else -1

// The thread that runs this PE's scheduler, recorded at startup.
CkpvDeclare(CthThread, schedulerThread);
void recordSchedulerThread() {
  CkpvInitialize(CthThread, schedulerThread);
  CkpvAccess(schedulerThread) = CthSelf();
}

static const int kElemsPerPe = 3;
static const int kSize = 256;
static const double kRoundLeakBytes = 128;
static const int kCheckRounds = 30;
static const int kWarmRounds = 8;
static const int kSegments = 5;
/*readonly*/ int segRounds;

// The broadcast kinds run only in the bcast-* cases, which abort.
enum Kind {
  CHARE_P2P = 0, GROUP_P2P, NGROUP_P2P, ARRAY_P2P, NUM_KINDS,
  ARRAY_BCAST = NUM_KINDS, GROUP_BCAST, NGROUP_BCAST
};
enum Mode { INLINE = 0, EARLY = 1, LATE = 2 };
static const char *kindName[NUM_KINDS + 3] = {"chare p2p",   "group p2p",   "nodegroup p2p",
                                              "array p2p",   "array bcast", "group bcast",
                                              "nodegroup bcast"};

static int phaseOf(int round) { return (round - kCheckRounds) / leakRounds; }
static Kind kindOf(int round) {
  if (bcastCase >= 0) return (Kind)bcastCase;
  if (round < kCheckRounds) return (Kind)((round / 3) % NUM_KINDS);
  return (Kind)phaseOf(round);
}
static Mode modeOf(int round) { return (Mode)(round % 3); }
static int value(int round, int i) { return round * 7 + i; }
static int marker(int id, int round) { return -(id + 1) - round * 1000; }

// The receiver side, the same for the three kinds of object.
struct Receiver {
  std::vector<int> buf;
  int expected = -1, lateRound = -1;
  CthThread pingThread = nullptr;

  Receiver() : buf(kSize) {}
  virtual ~Receiver() {}
  virtual int id() const = 0;  // unique on its PE among receivers of a round
  virtual void sendLatePost() = 0;
  virtual void syncPing() = 0;  // a [sync] call to this object's ping
  virtual bool onNode() const { return false; }  // a nodegroup posts node buffers

  int tag(int round) const { return round * (kElemsPerPe * CkNumPes() + 3) + id(); }
  void postBuffer(int round) {
    if (onNode()) CkPostNodeBuffer(buf.data(), kSize, tag(round));
    else CkPostBuffer(buf.data(), kSize, tag(round));
  }
  void matchBuffer(CkNcpyBufferPost *ncpyPost, int round) {
    if (onNode()) CkMatchNodeBuffer(ncpyPost, 0, tag(round));
    else CkMatchBuffer(ncpyPost, 0, tag(round));
  }

  void doPrepare(int round) {
    expected = round;
    std::fill(buf.begin(), buf.end(), -7);
    if (modeOf(round) == EARLY) postBuffer(round);
    mainProxy.prepared();
  }

  void doPost(int round, int *&data, int n, CkNcpyBufferPost *ncpyPost) {
    if (n != kSize) CkAbort("threaded_post: post entry method got n=%d", n);
    if (CthSelf() != CkpvAccess(schedulerThread))
      CkAbort("threaded_post: receiver %d on PE %d round %d (%s): the post entry method runs in "
              "a thread, not in the scheduler's thread",
              id(), CkMyPe(), round, kindName[kindOf(round)]);
    if (suspendInPost) {
      syncPing();
      CkAbort("threaded_post: the post entry method suspended without an abort");
    }
    switch (modeOf(round)) {
      case INLINE:
        data = buf.data();
        break;
      case EARLY:
        matchBuffer(ncpyPost, round);
        break;
      case LATE:
        matchBuffer(ncpyPost, round);
        lateRound = round;
        sendLatePost();
        break;
    }
  }

  void doLatePost() { postBuffer(lateRound); }

  void checkData(const char *when, int round, const int *check, const int *data, int n) {
    if (round != expected || n != kSize)
      CkAbort("threaded_post: receiver %d on PE %d (%s) expected round %d, got round %d n=%d",
              id(), CkMyPe(), when, expected, round, n);
    if (data != buf.data())
      CkAbort("threaded_post: receiver %d on PE %d round %d (%s, %s, mode %d) got buffer %p, "
              "not its posted buffer %p",
              id(), CkMyPe(), round, when, kindName[kindOf(round)], (int)modeOf(round),
              (const void *)data, (void *)buf.data());
    if (check[0] != round || check[1] != ~round)
      CkAbort("threaded_post: receiver %d on PE %d round %d (%s): check is %d %d", id(), CkMyPe(),
              round, when, check[0], check[1]);
    for (int i = 0; i < n; i++)
      if (data[i] != value(round, i))
        CkAbort("threaded_post: receiver %d on PE %d round %d (%s, %s, mode %d) value %d is %d, "
                "expected %d",
                id(), CkMyPe(), round, when, kindName[kindOf(round)], (int)modeOf(round), i,
                data[i], value(round, i));
  }

  void doRecv(int round, int *check, int *data, int n) {
    checkData("before suspending", round, check, data, n);
    CthThread me = CthSelf();
    pingThread = nullptr;
    syncPing();
    if (pingThread == nullptr || pingThread == me)
      CkAbort("threaded_post: receiver %d on PE %d round %d: the regular entry method did not "
              "suspend in its [sync] call",
              id(), CkMyPe(), round);
    checkData("after resuming", round, check, data, n);
    std::fill(buf.begin(), buf.end(), marker(id(), round));  // modify in place
    mainProxy.received();
  }

  void doPing() { pingThread = CthSelf(); }
};

class Solo : public CBase_Solo, public Receiver {
public:
  Solo() {}
  int id() const override { return kElemsPerPe * CkNumPes(); }
  void sendLatePost() override { thisProxy.latePost(); }
  void syncPing() override { thisProxy.ping(); }
  void prepare(int round) { doPrepare(round); }
  void recv(int &round, int *&check, int *&data, int &n, CkNcpyBufferPost *ncpyPost) {
    doPost(round, data, n, ncpyPost);
  }
  void recv(int round, int *check, int *data, int n) { doRecv(round, check, data, n); }
  void latePost() { doLatePost(); }
  void ping() { doPing(); }
};

class Grp : public CBase_Grp, public Receiver {
public:
  Grp() {}
  int id() const override { return kElemsPerPe * CkNumPes() + 1; }
  void sendLatePost() override { thisProxy[CkMyPe()].latePost(); }
  void syncPing() override { thisProxy[CkMyPe()].ping(); }
  void prepare(int round) { doPrepare(round); }
  void recv(int &round, int *&check, int *&data, int &n, CkNcpyBufferPost *ncpyPost) {
    doPost(round, data, n, ncpyPost);
  }
  void recv(int round, int *check, int *data, int n) { doRecv(round, check, data, n); }
  void latePost() { doLatePost(); }
  void ping() { doPing(); }
};

class NGrp : public CBase_NGrp, public Receiver {
public:
  NGrp() {}
  int id() const override { return kElemsPerPe * CkNumPes() + 2; }
  bool onNode() const override { return true; }
  void sendLatePost() override { thisProxy[CkMyNode()].latePost(); }
  void syncPing() override { thisProxy[CkMyNode()].ping(); }
  void prepare(int round) { doPrepare(round); }
  void recv(int &round, int *&check, int *&data, int &n, CkNcpyBufferPost *ncpyPost) {
    doPost(round, data, n, ncpyPost);
  }
  void recv(int round, int *check, int *data, int n) { doRecv(round, check, data, n); }
  void latePost() { doLatePost(); }
  void ping() { doPing(); }
};

class Elem : public CBase_Elem, public Receiver {
public:
  Elem() {}
  int id() const override { return thisIndex; }
  void sendLatePost() override { thisProxy[thisIndex].latePost(); }
  void syncPing() override { thisProxy[thisIndex].ping(); }
  void prepare(int round) { doPrepare(round); }
  void recv(int &round, int *&check, int *&data, int &n, CkNcpyBufferPost *ncpyPost) {
    doPost(round, data, n, ncpyPost);
  }
  void recv(int round, int *check, int *data, int n) { doRecv(round, check, data, n); }
  void latePost() { doLatePost(); }
  void ping() { doPing(); }
};

class Main : public CBase_Main {
  CProxy_Solo solo;
  CProxy_Grp grp;
  CProxy_NGrp ngrp;
  CProxy_Elem elems;
  std::vector<int> src;
  int numElems, round = 0, numRounds, acks = 0, expectedAcks = 0;
  // The usage at each segment boundary of each leak phase, at quiescence.
  CmiUInt8 low[NUM_KINDS][kSegments + 1];
  int sampleAt = 0;

public:
  Main(CkArgMsg *m) {
    suspendInPost = m->argc > 1 && !strcmp(m->argv[1], "suspend-in-post");
    bcastCase = -1;
    if (m->argc > 1 && !strcmp(m->argv[1], "bcast-array")) bcastCase = ARRAY_BCAST;
    if (m->argc > 1 && !strcmp(m->argv[1], "bcast-group")) bcastCase = GROUP_BCAST;
    if (m->argc > 1 && !strcmp(m->argv[1], "bcast-nodegroup")) bcastCase = NGROUP_BCAST;
    const bool oneRound = suspendInPost || bcastCase >= 0;
    leakRounds = (m->argc > 1 && !oneRound) ? atoi(m->argv[1]) : 1600;
    delete m;
    if (suspendInPost) {
#if !CMK_ERROR_CHECKING
      CkPrintf("threaded_post suspend-in-post: skipped, the check needs an error-checking "
               "build\n");
      CkExit();
      return;
#endif
    }
    if (oneRound) leakRounds = 0;
    if (leakRounds > 0) {
      segRounds = (leakRounds - kWarmRounds) / kSegments;
      if (segRounds < 1) segRounds = 1;
      leakRounds = kWarmRounds + kSegments * segRounds;
    }
    numRounds = oneRound ? 1 : kCheckRounds + NUM_KINDS * leakRounds;
    mainProxy = thisProxy;
    src.resize(kSize);
    numElems = kElemsPerPe * CkNumPes();
    solo = CProxy_Solo::ckNew(CkNumPes() - 1);
    grp = CProxy_Grp::ckNew();
    ngrp = CProxy_NGrp::ckNew();
    elems = CProxy_Elem::ckNew(numElems);
    startRound();
  }

  void startRound() {
    acks = 0;
    switch (kindOf(round)) {
      case CHARE_P2P: expectedAcks = 1; solo.prepare(round); break;
      case GROUP_P2P: expectedAcks = 1; grp[CkNumPes() - 1].prepare(round); break;
      case NGROUP_P2P: expectedAcks = 1; ngrp[CkNumNodes() - 1].prepare(round); break;
      case ARRAY_P2P: expectedAcks = 1; elems[numElems - 1].prepare(round); break;
      case ARRAY_BCAST: expectedAcks = numElems; elems.prepare(round); break;
      case GROUP_BCAST: expectedAcks = CkNumPes(); grp.prepare(round); break;
      case NGROUP_BCAST: expectedAcks = CkNumNodes(); ngrp.prepare(round); break;
      default: CkAbort("threaded_post: bad kind");
    }
  }

  void prepared() {
    if (++acks < expectedAcks) return;
    acks = 0;
    for (int i = 0; i < kSize; i++) src[i] = value(round, i);
    int check[2] = {round, ~round};
    switch (kindOf(round)) {
      case CHARE_P2P: solo.recv(round, check, CkSendBuffer(src.data()), kSize); break;
      case GROUP_P2P: grp[CkNumPes() - 1].recv(round, check, CkSendBuffer(src.data()), kSize); break;
      case NGROUP_P2P:
        ngrp[CkNumNodes() - 1].recv(round, check, CkSendBuffer(src.data()), kSize);
        break;
      case ARRAY_P2P: elems[numElems - 1].recv(round, check, CkSendBuffer(src.data()), kSize); break;
      case ARRAY_BCAST: elems.recv(round, check, CkSendBuffer(src.data()), kSize); break;
      case GROUP_BCAST: grp.recv(round, check, CkSendBuffer(src.data()), kSize); break;
      case NGROUP_BCAST: ngrp.recv(round, check, CkSendBuffer(src.data()), kSize); break;
      default: CkAbort("threaded_post: bad kind");
    }
  }

  void received() {
    if (++acks < expectedAcks) return;
    ++round;
    if (leakRounds > 0 && round > kCheckRounds) {
      // Boundary b is after round kWarmRounds + b * segRounds of the phase.
      const int phase = phaseOf(round - 1), inPhase = round - kCheckRounds - phase * leakRounds;
      const int d = inPhase - kWarmRounds;
      if (d >= 0 && d % segRounds == 0) {
        sampleAt = d / segRounds;
        CkStartQD(CkCallback(CkIndex_Main::sample(), thisProxy));
        return;
      }
    }
    next();
  }

  // At quiescence the threads of the round have ended on every PE, so the
  // usage does not depend on how far they got.
  void sample() {
    low[phaseOf(round - 1)][sampleAt] = CmiMemoryUsage();
    next();
  }

  void next() {
    if (round < numRounds) {
      startRound();
      return;
    }
    if (leakRounds > 0) checkLeaks();
    CkPrintf("All tests passed\n");
    CkExit();
  }

  void checkLeaks() {
    // Only a malloc-level probe is precise enough; a resident size moves by pages.
    const char *probe = CmiMemoryUsageReporter();
    const bool precise = !strcmp(probe, "mallinfo2") || !strcmp(probe, "malloc_zone_statistics");
    // One process only: see the comment at the top.
    const bool check = precise && CkNumNodes() == 1;
    for (int k = 0; k < NUM_KINDS; k++) {
      double seg[kSegments];
      for (int i = 0; i < kSegments; i++)
        seg[i] = ((double)low[k][i + 1] - (double)low[k][i]) / segRounds;
      std::sort(seg, seg + kSegments);
      const double perRound = seg[0];
      CkPrintf("threaded_post: %s: %.1f bytes per round (smallest segment; median %.1f, "
               "largest %.1f; %s%s)\n",
               kindName[k], perRound, seg[kSegments / 2], seg[kSegments - 1], probe,
               check ? "" : "; not checked");
      if (check && perRound >= kRoundLeakBytes)
        CkAbort("threaded_post: a %s round grew memory %.1f bytes; a message leaks", kindName[k],
                perRound);
    }
  }
};

#include "threaded_post.def.h"
