// A broadcast to a nocopypost entry method of an array with two elements on
// each PE, one PE per process, where the second element on the last PE is
// destroyed while the first element on that PE (the PE's first receiver,
// which receives the transfer for both) is still receiving. The first
// receiver's regular entry method must still run once its transfer completes.
//
// The runtime used to decide whether the first receiver was the only element
// on its PE from the element count recorded when its transfer began. The
// destroyed element was still in that count and nothing removed it, so with
// one PE per process the first receiver's regular entry method never ran and
// the program reached quiescence without it.
//
// Modes:
//   async   The first receiver on the last PE calls CkMatchBuffer in its post
//           entry method and sends the other element on its PE a message. That
//           element asks the first receiver to post its buffer, then calls
//           ckDestroy(); the first receiver then calls CkPostBuffer. The
//           destruction always comes before the transfer.
//   inline  The first receiver on the last PE posts its buffer in its post
//           entry method and sends the other element on its PE a message, on
//           which that element calls ckDestroy(). With two or more processes
//           the transfer to the last PE is an RDMA get from process 0, and the
//           destruction normally comes before the get completes; the program
//           says so when it did not.
//
// Main waits for the regular entry method of every element other than the
// destroyed one, and aborts if the program reaches quiescence first.
//
// Usage: ./bcast_departure async|inline +pe N, with one PE per process
// (a process with several PEs prints a note and exits).

// Covers: handleArrayMsgOnChildPostCompletionForRecvBcast, CkRdmaAsyncPostPreprocess, CkMatchBuffer,
//   CkPostBufferInternal, CkPerformRget, CkRdmaIssueRgets
// Rules: async, inline: with one PE per process, the first receiver's regular entry method runs when its
//   PE-mate is destroyed during its transfer (the "only element" decision)
// From: PR #4469 (found in its review)

#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "bcast_departure.decl.h"

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ int mode;

enum { MODE_ASYNC, MODE_INLINE };

static const int kSize = 64;
static const int kTag = 7;

static int value(int i) { return 3 * i + 1; }

// Per process; the test runs one PE per process.
static bool firstSeen = false;  // the first receiver's post entry method has run here
static bool departureDone = false;  // the other element on this PE has been destroyed

// Elements 2p and 2p+1 on PE p.
class PairMap : public CkArrayMap {
public:
  PairMap() {}
  PairMap(CkMigrateMessage *m) : CkArrayMap(m) {}
  int procNum(int, const CkArrayIndex &idx) { return (idx.data()[0] / 2) % CkNumPes(); }
};

class Main : public CBase_Main {
  std::vector<int> src;
  std::vector<bool> reported;
  int numElems, departedIndex = -1;
  bool departureFirst = false, done = false;

  bool complete() const {
    if (departedIndex < 0) return false;
    for (int i = 0; i < numElems; i++)
      if (i != departedIndex && !reported[i]) return false;
    return true;
  }

  void finishIfComplete() {
    if (!complete()) return;
    done = true;
    if (!departureFirst)
      CkPrintf("skipped: bcast_departure: element %d was destroyed after the first receiver's "
               "transfer completed, so this run did not exercise the case\n",
               departedIndex);
    CkPrintf("bcast_departure (%s): the regular entry method ran on each of the %d elements other than "
             "the destroyed element %d\n",
             mode == MODE_ASYNC ? "async" : "inline", numElems - 1, departedIndex);
    CkPrintf("All tests passed\n");
    CkExit();
  }

public:
  Main(CkArgMsg *m) {
    if (m->argc < 2 || (strcmp(m->argv[1], "async") && strcmp(m->argv[1], "inline")))
      CkAbort("Usage: bcast_departure async|inline");
    mode = strcmp(m->argv[1], "async") ? MODE_INLINE : MODE_ASYNC;
    delete m;
    if (CkMyNodeSize() > 1) {
      CkPrintf("skipped: bcast_departure needs one PE per process; nothing to check with %d PEs in a "
               "process\n",
               CkMyNodeSize());
      CkExit();
      return;
    }
    mainProxy = thisProxy;
    numElems = 2 * CkNumPes();
    reported.assign(numElems, false);
    src.resize(kSize);
    for (int i = 0; i < kSize; i++) src[i] = value(i);
    CkArrayOptions opts(numElems);
    opts.setMap(CProxy_PairMap::ckNew());
    CProxy_Elem elems = CProxy_Elem::ckNew(opts);
    CkStartQD(CkCallback(CkIndex_Main::quiescent(), thisProxy));
    elems.recv(0, CkSendBuffer(src.data()), kSize);
  }

  void received(int index, bool first) {
    if (reported[index]) CkAbort("bcast_departure: element %d reported twice", index);
    reported[index] = true;
    if (first) departureFirst = true;
    finishIfComplete();
  }

  void departed(int index) {
    departedIndex = index;
    finishIfComplete();
  }

  void quiescent() {
    if (done) return;
    std::string missing;
    for (int i = 0; i < numElems; i++)
      if (i != departedIndex && !reported[i]) missing += " " + std::to_string(i);
    CkAbort("bcast_departure (%s): reached quiescence without the regular entry method of "
            "element(s)%s (element %d was destroyed)",
            mode == MODE_ASYNC ? "async" : "inline", missing.c_str(), departedIndex);
  }
};

class Elem : public CBase_Elem {
  std::vector<int> buf;
  bool firstReceiverHere = false;

public:
  Elem() : buf(kSize, -1) {}

  // Post entry method.
  void recv(int &round, int *&data, int &n, CkNcpyBufferPost *ncpyPost) {
    if (n != kSize) CkAbort("bcast_departure: post entry method got n=%d", n);
    const bool first = !firstSeen;
    firstSeen = true;
    if (first && CkMyPe() == CkNumPes() - 1) {
      firstReceiverHere = true;
      const int other = thisIndex % 2 ? thisIndex - 1 : thisIndex + 1;
      thisProxy[other].leave(thisIndex);
      if (mode == MODE_ASYNC) {
        CkMatchBuffer(ncpyPost, 0, kTag);
        return;
      }
    }
    data = buf.data();
  }

  void recv(int round, int *data, int n) {
    if (data != buf.data()) CkAbort("bcast_departure: element %d: data not in its buffer", thisIndex);
    for (int i = 0; i < n; i++)
      if (data[i] != value(i))
        CkAbort("bcast_departure: element %d value %d is %d, expected %d", thisIndex, i, data[i],
                value(i));
    mainProxy.received(thisIndex, firstReceiverHere && departureDone);
  }

  // On the other element of the last PE.
  void leave(int firstReceiver) {
    if (CkMyPe() != CkNumPes() - 1)
      CkAbort("bcast_departure: element %d is on PE %d, not PE %d", thisIndex, CkMyPe(),
              CkNumPes() - 1);
    mainProxy.departed(thisIndex);
    if (mode == MODE_ASYNC) thisProxy[firstReceiver].postNow();
    departureDone = true;
    ckDestroy();
  }

  void postNow() { CkPostBuffer(buf.data(), (size_t)kSize, kTag); }
};

#include "bcast_departure.def.h"
