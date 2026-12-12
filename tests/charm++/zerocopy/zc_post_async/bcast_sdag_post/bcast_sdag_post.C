// Broadcasts to a nocopypost parameter of an SDAG when, on an array with
// kElemsPerPe elements per PE.
//
// Usage: ./bcast_sdag_post [leakRounds] (any number of PEs; default 200)
//
// Each round broadcasts once and posts the buffers in one of three modes:
//   INLINE  the post entry method sets the pointer to the element's buffer;
//   EARLY   the element posts with CkPostBuffer before the broadcast, and
//           the post entry method calls CkMatchBuffer, which finds it;
//   LATE    the post entry method calls CkMatchBuffer, and the element
//           posts later with CkPostBuffer from a separate entry method.
// Within a PE only the first element's buffer receives the transfer; the
// others get a copy of it. The when body checks that it got the element's own
// buffer and the broadcast values, then writes the element's marker into the
// buffer. Once every element is done, each checks that its buffer still holds
// its own marker (charm#4461).
//
// The first kCheckRounds rounds cycle through the three modes. Then come
// leakRounds INLINE rounds and leakRounds LATE rounds, and Main compares the
// growth of the process's malloc usage (CmiMemoryUsage) over the two. LATE
// sends every secondary element through the branch where its buffer is not
// posted yet; that delivery makes a closure holding a reference to the message
// and must release it (charm#4462). The test aborts if a LATE round grows
// kLeakBytes or more per secondary delivery beyond an INLINE round.
//
// The array keeps each broadcast until a cleaning pass, normally once a
// minute, in storage that doubles as it fills, so usage jumps unevenly from
// round to round. The check is made only under +bcastEpochBits (the Makefile
// passes 8), which runs the pass every 32 broadcasts. Even then usage grows
// by a fixed amount per broadcast, whatever the posting mode; comparing the
// two phases cancels it.

#include <cstdlib>
#include <cstring>
#include <vector>
#include "bcast_sdag_post.decl.h"

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ int numRounds;
/*readonly*/ int leakRounds;

static const int kElemsPerPe = 4;
static const int kSize = 256;
static const CmiUInt8 kLeakBytes = 32;
static const int kCheckRounds = 30;
static const int kWarmRounds = 20;  // skipped at the start of each leak phase

enum Mode { INLINE = 0, EARLY = 1, LATE = 2 };
static Mode modeOf(int round) {
  if (round < kCheckRounds) return (Mode)(round % 3);
  return round < kCheckRounds + leakRounds ? INLINE : LATE;
}
static int value(int round, int i) { return round * 7 + i; }
static int marker(int index, int round) { return -(index + 1) - round * 1000; }

class Main : public CBase_Main {
  CProxy_Elem elems;
  std::vector<int> src;
  int round = 0;
  CmiUInt8 mark[4];  // usage at the start and end of the two leak phases

public:
  Main(CkArgMsg *m) {
    leakRounds = m->argc > 1 ? atoi(m->argv[1]) : 200;
    if (leakRounds != 0 && leakRounds <= kWarmRounds) leakRounds = kWarmRounds + 1;
    numRounds = kCheckRounds + 2 * leakRounds;
    delete m;
    mainProxy = thisProxy;
    src.resize(kSize);
    elems = CProxy_Elem::ckNew(kElemsPerPe * CkNumPes());
    elems.run();
    elems.prepare(round);
  }

  void prepared() {
    for (int i = 0; i < kSize; i++) src[i] = value(round, i);
    elems.recv(round, CkSendBuffer(src.data()), kSize);
  }

  void received() { elems.verify(round); }

  void verified() {
    ++round;
    const int inlineStart = kCheckRounds, lateStart = kCheckRounds + leakRounds;
    if (round == inlineStart + kWarmRounds) mark[0] = CmiMemoryUsage();
    if (round == lateStart) mark[1] = CmiMemoryUsage();
    if (round == lateStart + kWarmRounds) mark[2] = CmiMemoryUsage();
    if (round < numRounds) {
      elems.prepare(round);
      return;
    }
    if (leakRounds > 0) {
      mark[3] = CmiMemoryUsage();
      // Only a malloc-level probe is precise enough; a resident size moves by pages.
      const char *probe = CmiMemoryUsageReporter();
      bool precise = !strcmp(probe, "mallinfo2") || !strcmp(probe, "malloc_zone_statistics");
      double perRoundInline = ((double)mark[1] - (double)mark[0]) / (leakRounds - kWarmRounds);
      double perRoundLate = ((double)mark[3] - (double)mark[2]) / (leakRounds - kWarmRounds);
      // Secondary elements in this process, each delivered once per round.
      int secondaries = (kElemsPerPe - 1) * CkMyNodeSize();
      double perDelivery = (perRoundLate - perRoundInline) / secondaries;
      CkPrintf("bcast_sdag_post: %.1f bytes per round INLINE, %.1f LATE: %.1f bytes per "
               "secondary delivery (%s%s)\n",
               perRoundInline, perRoundLate, perDelivery, probe,
               _ckBcastEpochSpareBits != 0 ? "" : "; not checked without +bcastEpochBits");
      // _ckBcastEpochSpareBits is nonzero under +bcastEpochBits.
      if (precise && _ckBcastEpochSpareBits != 0 && perDelivery >= kLeakBytes)
        CkAbort("bcast_sdag_post: a LATE round grew memory %.1f bytes per secondary delivery "
                "more than an INLINE round; a closure or a message leaks",
                perDelivery);
    }
    CkPrintf("All tests passed\n");
    CkExit();
  }
};

class Elem : public CBase_Elem {
  Elem_SDAG_CODE
  int r, lateRound = -1;
  std::vector<int> buf;

  int tag(int round) const { return round * kElemsPerPe * CkNumPes() + thisIndex; }

public:
  Elem() : buf(kSize) {}

  void prepare(int round) {
    std::fill(buf.begin(), buf.end(), -7);
    if (modeOf(round) == EARLY) CkPostBuffer(buf.data(), kSize, tag(round));
    contribute(CkCallback(CkReductionTarget(Main, prepared), mainProxy));
  }

  // Post entry method.
  void recv(int &round, int *&data, int &n, CkNcpyBufferPost *ncpyPost) {
    if (n != kSize) CkAbort("bcast_sdag_post: post entry method got n=%d", n);
    switch (modeOf(round)) {
      case INLINE:
        data = buf.data();
        break;
      case EARLY:
        CkMatchBuffer(ncpyPost, 0, tag(round));
        break;
      case LATE:
        CkMatchBuffer(ncpyPost, 0, tag(round));
        lateRound = round;
        thisProxy[thisIndex].latePost();
        break;
    }
  }

  void latePost() { CkPostBuffer(buf.data(), kSize, tag(lateRound)); }

  void received(int round, int *data, int n) {
    if (round != r || n != kSize)
      CkAbort("bcast_sdag_post: element %d expected round %d, got round %d n=%d", thisIndex, r,
              round, n);
    if (data != buf.data())
      CkAbort("bcast_sdag_post: element %d round %d (mode %d) got buffer %p, not its posted "
              "buffer %p",
              thisIndex, round, (int)modeOf(round), (void *)data, (void *)buf.data());
    for (int i = 0; i < n; i++)
      if (data[i] != value(round, i))
        CkAbort("bcast_sdag_post: element %d round %d value %d is %d, expected %d", thisIndex,
                round, i, data[i], value(round, i));
    std::fill(buf.begin(), buf.end(), marker(thisIndex, round));  // modify in place
    contribute(CkCallback(CkReductionTarget(Main, received), mainProxy));
  }

  void verify(int round) {
    for (int i = 0; i < kSize; i++)
      if (buf[i] != marker(thisIndex, round))
        CkAbort("bcast_sdag_post: element %d round %d: its buffer was overwritten (%d at %d)",
                thisIndex, round, buf[i], i);
    contribute(CkCallback(CkReductionTarget(Main, verified), mainProxy));
  }
};

#include "bcast_sdag_post.def.h"
