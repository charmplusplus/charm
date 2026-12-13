// Zerocopy entry methods (nocopypost and nocopy) on a singleton chare and on
// a mainchare.
//
// Usage: ./chare_post [leakRounds] (any number of PEs)
//
// Each transfer sends a small or a large buffer; transfer ids 0-7 select the
// size (id % 2) and the byte pattern. Main sends to a Receiver chare on the
// last PE:
//   0, 1  a nocopypost entry method
//   2, 3  a nocopypost parameter of an SDAG when
// The Receiver sends back to Main:
//   4, 5  a nocopypost entry method of the mainchare
//   6, 7  a nocopy entry method of the mainchare
// Every receive checks that the bytes arrived in the posted buffer (for
// nocopypost) and checks every byte. Once all 8 receives are checked and all
// 8 source buffers are released, Main sends leakRounds transfers (default
// 4000), one at a time, to another nocopypost parameter of an SDAG when. The
// Receiver measures the process's malloc usage (CmiMemoryUsage) after a
// quarter of them and after the last, and aborts if it grew by
// kLeakBytesPerRound or more per transfer: each delivery to an SDAG when makes
// a closure that holds a reference to the message, for the post entry method
// and again for the regular one, and both must be released (charm#4462).

// Covers: Entry::genCall, ParamList::marshall, ParamList::size (nocopypost on a singleton chare and a
//   mainchare), Entry::genRegularCall (SDAG when closure release), CkRdmaIssueRgets
// Rules: transfers 0-7: nocopypost and nocopy on a singleton chare and a mainchare arrive in the posted
//   buffer; leak phase: a point-to-point SDAG when delivery releases its closure and message (#4462)
// From: PR #4277 (added); PR #4469 (leak phase; issue #4462)

#include <cstdlib>
#include <cstring>
#include <vector>
#include "chare_post.decl.h"

/*readonly*/ CProxy_Main mainProxy;

static const int kNumIds = 8;
static const int kLeakSize = 64;
// A closure plus the message it holds is well over 100 bytes; malloc noise
// over thousands of rounds is a few bytes per round.
static const CmiUInt8 kLeakBytesPerRound = 32;
static int sizeOf(int which) { return which % 2 ? 1 << 20 : 1000; }
static char pattern(int which, int i) { return (char)(i * 7 + which * 13 + 3); }

static void fill(std::vector<char> &v, int which) {
  v.resize(sizeOf(which));
  for (int i = 0; i < (int)v.size(); i++) v[i] = pattern(which, i);
}

static void check(int which, const char *d, int n) {
  if (which < 0 || which >= kNumIds || n != sizeOf(which))
    CkAbort("chare_post: transfer %d arrived with n=%d", which, n);
  for (int i = 0; i < n; i++)
    if (d[i] != pattern(which, i))
      CkAbort("chare_post: transfer %d byte %d is %d, expected %d", which, i, d[i],
              pattern(which, i));
}

class Main : public CBase_Main {
  std::vector<char> src[4];
  std::vector<char> dst[kNumIds];
  std::vector<char> leakSrc;
  int pending = 2 * kNumIds;  // one source release and one checked receive per id
  int leakRounds = 4000;
  CProxy_Receiver r;

public:
  Main(CkArgMsg *m) {
    if (m->argc > 1) leakRounds = atoi(m->argv[1]);
    delete m;
    mainProxy = thisProxy;
    r = CProxy_Receiver::ckNew(CkNumPes() - 1);
    r.run();
    CkCallback cb(CkIndex_Main::sourceDone(NULL), thisProxy);
    for (int w = 0; w < 4; w++) {
      fill(src[w], w);
      if (w < 2)
        r.recv(w, CkSendBuffer(src[w].data(), cb), sizeOf(w));
      else
        r.sdagRecv(w, CkSendBuffer(src[w].data(), cb), sizeOf(w));
    }
    r.sendToMain();
  }

  void sourceDone(CkDataMsg *m) {
    delete m;
    finishOne();
  }

  void received(int which) { finishOne(); }

  // Post entry: name the buffer each transfer lands in.
  void mainRecv(int &which, char *&d, int &n, CkNcpyBufferPost *ncpyPost) {
    if (which < 4 || which > 5 || n != sizeOf(which))
      CkAbort("chare_post: mainRecv post entry got which=%d n=%d", which, n);
    dst[which].assign(n, 0);
    d = dst[which].data();
  }

  void mainRecv(int which, char *d, int n) {
    if (d != dst[which].data())
      CkAbort("chare_post: transfer %d did not arrive in the posted buffer", which);
    check(which, d, n);
    finishOne();
  }

  void mainRecvNocopy(int which, char *d, int n) {
    if (which < 6 || which > 7)
      CkAbort("chare_post: mainRecvNocopy got which=%d", which);
    check(which, d, n);
    finishOne();
  }

  void finishOne() {
    if (--pending == 0) {
      if (leakRounds > 0) {
        fill(leakSrc, 0);
        leakSrc.resize(kLeakSize);
        r.leakRun(leakRounds);
        sendLeak(0);
      } else {
        done();
      }
    }
  }

  void sendLeak(int round) { r.sdagLeak(round, CkSendBuffer(leakSrc.data()), kLeakSize); }

  void leakAck(int round) {
    if (round + 1 < leakRounds)
      sendLeak(round + 1);
    else
      done();
  }

  void done() {
    CkPrintf("All tests passed\n");
    CkExit();
  }
};

class Receiver : public CBase_Receiver {
  Receiver_SDAG_CODE
  int k, r;
  std::vector<char> dst[4];
  std::vector<char> src[kNumIds];
  std::vector<char> leakDst;
  CmiUInt8 leakBase = 0;

public:
  Receiver() {}

  // Post entries: name the buffer each transfer lands in.
  void recv(int &which, char *&d, int &n, CkNcpyBufferPost *ncpyPost) { post(which, d, n, 0); }
  void sdagRecv(int &which, char *&d, int &n, CkNcpyBufferPost *ncpyPost) { post(which, d, n, 2); }
  void sdagLeak(int &round, char *&d, int &n, CkNcpyBufferPost *ncpyPost) {
    leakDst.assign(n, 0);
    d = leakDst.data();
  }

  void leakReceived(int round, char *d, int n, int rounds) {
    if (round != r || d != leakDst.data())
      CkAbort("chare_post: leak round %d arrived as round %d, buffer %p (posted %p)", r, round,
              (void *)d, (void *)leakDst.data());
    for (int i = 0; i < n; i++)
      if (d[i] != pattern(0, i)) CkAbort("chare_post: leak round %d byte %d is wrong", round, i);
    const int warm = rounds / 4;
    if (round == warm) leakBase = CmiMemoryUsage();
    if (round == rounds - 1 && round > warm) {
      // Only a malloc-level probe is precise enough; a resident size moves by pages.
      const char *probe = CmiMemoryUsageReporter();
      bool precise = !strcmp(probe, "mallinfo2") || !strcmp(probe, "malloc_zone_statistics");
      CmiUInt8 now = CmiMemoryUsage();
      CmiUInt8 grown = now > leakBase ? now - leakBase : 0;
      double perRound = (double)grown / (round - warm);
      CkPrintf("chare_post: SDAG nocopypost deliveries: %.1f bytes per round over %d rounds (%s)\n",
               perRound, round - warm, probe);
      if (precise && grown >= kLeakBytesPerRound * (CmiUInt8)(round - warm))
        CkAbort("chare_post: memory grew %llu bytes over %d SDAG nocopypost deliveries; a closure "
                "or a message leaks",
                (unsigned long long)grown, round - warm);
    }
    mainProxy.leakAck(round);
  }

  void post(int which, char *&d, int n, int first) {
    if (which < first || which > first + 1 || n != sizeOf(which))
      CkAbort("chare_post: post entry got which=%d n=%d", which, n);
    dst[which].assign(n, 0);
    d = dst[which].data();
  }

  void recv(int which, char *d, int n) {
    if (d != dst[which].data())
      CkAbort("chare_post: transfer %d did not arrive in the posted buffer", which);
    check(which, d, n);
    mainProxy.received(which);
  }

  void sendToMain() {
    CkCallback cb(CkIndex_Main::sourceDone(NULL), mainProxy);
    for (int w = 4; w < kNumIds; w++) {
      fill(src[w], w);
      if (w < 6)
        mainProxy.mainRecv(w, CkSendBuffer(src[w].data(), cb), sizeOf(w));
      else
        mainProxy.mainRecvNocopy(w, CkSendBuffer(src[w].data(), cb), sizeOf(w));
    }
  }
};

#include "chare_post.def.h"
