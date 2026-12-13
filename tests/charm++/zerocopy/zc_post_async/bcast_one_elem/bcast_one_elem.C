// Broadcasts to a nocopypost entry method of a group, a nodegroup, an array
// with one element per PE and an array with two, each element posting its
// buffer in the post entry method. When a process has one element of the
// receiver (a group or a nodegroup in a process with one PE, an array with one
// element on a PE that is alone in its process), the runtime must free the
// transfer's bookkeeping (NcpyEmInfo, with its tag array and peer counter) when
// it delivers the regular entry method.
//
// Usage: ./bcast_one_elem [rounds] (default 1650 per receiver)
//
// Main measures the growth of the process's malloc usage (CmiMemoryUsage) over
// the rounds after kWarmRounds, for each receiver in turn, and aborts if
//   - a broadcast to the group or the nodegroup grows kLeakBytes or more, in a
//     run with one process or in a process with one PE. In a process with
//     several PEs a group broadcast's message is shared by the PEs, one
//     reference each, and each PE must release its reference. With several
//     processes and several PEs each, messages come from the comm backend's
//     memory pool (LCI), whose blocks the malloc-level probe does not see;
//   - a broadcast to the one-per-PE array grows kLeakBytes or more beyond one to
//     the two-per-PE array. With two elements the second one frees the
//     bookkeeping, so growth common to both arrays cancels.
// The array keeps each broadcast until a cleaning pass, normally once a minute,
// so the check is made only under +bcastEpochBits (the Makefile passes 8),
// which runs the pass every 32 broadcasts. Only a malloc-level probe
// (malloc_zone_statistics, mallinfo2) is precise enough for the check.

// Covers: CkRdmaIssueRgets, handleMsgOnChildPostCompletionForRecvBcast,
//   handleArrayMsgOnChildPostCompletionForRecvBcast, handleGroupMsgOnChildPostCompletionForRecvBcast,
//   handleNGMsgOnChildPostCompletionForRecvBcast, updatePeerCounter, sendBcastRecvAllDone
// Rules: group, nodegroup, arrays: with one receiver per process, the inline-posted transfer's
//   NcpyEmInfo is freed; group with several PEs per process: each peer drops its message reference
// From: PR #4469

#include <cstdlib>
#include <cstring>
#include <vector>
#include "bcast_one_elem.decl.h"

/*readonly*/ CProxy_Main mainProxy;

static const int kSize = 256;
static const int kWarmRounds = 50;
static const int kCleaningPeriod = 32;  // broadcasts per cleaning pass under +bcastEpochBits 8
static const CmiUInt8 kLeakBytes = 32;

static int value(int round, int i) { return round * 3 + i; }

// The receivers, in the order Main broadcasts to them.
enum Target { T_GROUP, T_NODEGROUP, T_ARRAY1, T_ARRAY2, T_COUNT };
static const char *targetName[T_COUNT] = {"group", "nodegroup", "array (1 per PE)",
                                              "array (2 per PE)"};

class Main : public CBase_Main {
  std::vector<int> src;
  CProxy_Grp grp;
  CProxy_NodeGrp nodeGrp;
  CProxy_Arr arr1, arr2;
  int rounds, round = 0, target = T_GROUP;
  CmiUInt8 base = 0;
  double perRound[T_COUNT];

  void send() {
    for (int i = 0; i < kSize; i++) src[i] = value(round, i);
    switch (target) {
      case T_GROUP: grp.recv(round, CkSendBuffer(src.data()), kSize); break;
      case T_NODEGROUP: nodeGrp.recv(round, CkSendBuffer(src.data()), kSize); break;
      case T_ARRAY1: arr1.recv(round, CkSendBuffer(src.data()), kSize); break;
      case T_ARRAY2: arr2.recv(round, CkSendBuffer(src.data()), kSize); break;
    }
  }

public:
  Main(CkArgMsg *m) {
    // The measured window, rounds - kWarmRounds, is a whole number of cleaning
    // periods, and long: one-time allocations during it spread over its rounds.
    rounds = m->argc > 1 ? atoi(m->argv[1]) : kWarmRounds + 1600;
    {
      int periods = (rounds - kWarmRounds + kCleaningPeriod - 1) / kCleaningPeriod;
      rounds = kWarmRounds + (periods < 1 ? 1 : periods) * kCleaningPeriod;
    }
    delete m;
    mainProxy = thisProxy;
    src.resize(kSize);
    grp = CProxy_Grp::ckNew();
    nodeGrp = CProxy_NodeGrp::ckNew();
    arr1 = CProxy_Arr::ckNew(CkNumPes());
    arr2 = CProxy_Arr::ckNew(2 * CkNumPes());
    send();
  }

  void done() {
    ++round;
    if (round == kWarmRounds) base = CmiMemoryUsage();
    if (round == rounds) {
      perRound[target] = ((double)CmiMemoryUsage() - (double)base) / (rounds - kWarmRounds);
      if (++target == T_COUNT) {
        finish();
        return;
      }
      round = 0;
    }
    send();
  }

  void finish() {
    const char *probe = CmiMemoryUsageReporter();
    bool precise = !strcmp(probe, "mallinfo2") || !strcmp(probe, "malloc_zone_statistics");
    // _ckBcastEpochSpareBits is nonzero under +bcastEpochBits.
    bool check = precise && _ckBcastEpochSpareBits != 0;
    CkPrintf("bcast_one_elem: bytes per broadcast:");
    for (int t = 0; t < T_COUNT; t++) CkPrintf(" %s %.1f,", targetName[t], perRound[t]);
    CkPrintf(" (%s%s)\n", probe,
             _ckBcastEpochSpareBits != 0 ? "" : "; not checked without +bcastEpochBits");
    // See the comment at the top for when the absolute check applies.
    if (CkNumNodes() == 1 || CkMyNodeSize() == 1)
      for (int t = T_GROUP; t <= T_NODEGROUP; t++)
        if (check && perRound[t] >= kLeakBytes)
          CkAbort("bcast_one_elem: memory grew %.1f bytes per broadcast to the %s; the "
                  "message or the transfer's bookkeeping leaks",
                  perRound[t], targetName[t]);
    const double arrayDiff = perRound[T_ARRAY1] - perRound[T_ARRAY2];
    if (check && arrayDiff >= kLeakBytes)
      CkAbort("bcast_one_elem: a broadcast to one element per PE grew memory %.1f bytes more "
              "than one to two elements per PE; the transfer's bookkeeping leaks",
              arrayDiff);
    CkPrintf("All tests passed\n");
    CkExit();
  }
};

// The receivers post in the post entry method, then check that the values
// arrived in the posted buffer.
static void postBuffer(std::vector<int> &buf, int *&data, int n) {
  if (n != kSize) CkAbort("bcast_one_elem: post entry method got n=%d", n);
  data = buf.data();
}

static void checkBuffer(const std::vector<int> &buf, int round, const int *data, int n) {
  if (data != buf.data()) CkAbort("bcast_one_elem: data did not arrive in the posted buffer");
  for (int i = 0; i < n; i++)
    if (data[i] != value(round, i))
      CkAbort("bcast_one_elem: round %d value %d is %d, expected %d", round, i, data[i],
              value(round, i));
}

class Grp : public CBase_Grp {
  std::vector<int> buf;

public:
  Grp() : buf(kSize) {}
  void recv(int &round, int *&data, int &n, CkNcpyBufferPost *ncpyPost) { postBuffer(buf, data, n); }
  void recv(int round, int *data, int n) {
    checkBuffer(buf, round, data, n);
    contribute(CkCallback(CkReductionTarget(Main, done), mainProxy));
  }
};

class NodeGrp : public CBase_NodeGrp {
  std::vector<int> buf;

public:
  NodeGrp() : buf(kSize) {}
  void recv(int &round, int *&data, int &n, CkNcpyBufferPost *ncpyPost) { postBuffer(buf, data, n); }
  void recv(int round, int *data, int n) {
    checkBuffer(buf, round, data, n);
    contribute(CkCallback(CkReductionTarget(Main, done), mainProxy));
  }
};

class Arr : public CBase_Arr {
  std::vector<int> buf;

public:
  Arr() : buf(kSize) {}
  void recv(int &round, int *&data, int &n, CkNcpyBufferPost *ncpyPost) { postBuffer(buf, data, n); }
  void recv(int round, int *data, int n) {
    checkBuffer(buf, round, data, n);
    contribute(CkCallback(CkReductionTarget(Main, done), mainProxy));
  }
};

#include "bcast_one_elem.def.h"
