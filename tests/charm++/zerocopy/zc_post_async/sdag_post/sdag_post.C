// Point-to-point sends to a nocopypost parameter of an SDAG when, and of a
// plain entry method (the twin), on an array with kElemsPerPe elements per PE.
//
// Usage: ./sdag_post [leakRounds] (any number of PEs; default 200)
//        ./sdag_post -writelen: one INLINE round to the when whose post entry
//        method also sets the length to kSize + 1; must abort (the Makefile
//        checks the message)
//
// Each round sends once to every element, all to the when or all to the twin,
// and posts the buffers in one of three modes:
//   INLINE  the post entry method sets the pointer to the element's buffer;
//   EARLY   the element posts with CkPostBuffer before the send, and the post
//           entry method calls CkMatchBuffer, which finds it;
//   LATE    the post entry method calls CkMatchBuffer, and the element
//           posts later with CkPostBuffer from a separate entry method.
// The receiver checks that it got the element's own buffer and the sent
// values, then writes the element's marker into the buffer. Once every
// element is done, each checks that its buffer still holds its own marker
// (charm#4461).
//
// The first kCheckRounds rounds cycle through the three modes, for the when
// and for the twin. Then come four leak phases of leakRounds rounds each:
// INLINE and LATE to the when, then INLINE and LATE to the twin. Main measures
// the growth of the process's malloc usage (CmiMemoryUsage) in each and
// aborts if
//   - a LATE round to the when grows kLeakBytes or more per delivery beyond an
//     INLINE round: LATE sends every delivery through the branch where its
//     buffer is not posted yet;
//   - a round to the when grows kLeakBytes or more per delivery beyond the
//     same round to the twin, in either mode;
//   - in a run with one process, a round of any phase grows kRoundLeakBytes or
//     more in every measured period of the phase. A leaked message or closure
//     (one each per delivery) is over 250 bytes.
// Each delivery to the when makes a closure holding a reference to the
// message, and must release it (charm#4462); the twin makes none.
//
// Each round still broadcasts prepare and verify to the array, which keeps
// each broadcast until a cleaning pass, normally once a minute, in storage
// that doubles as it fills, so usage jumps unevenly from round to round. The
// checks are made only under +bcastEpochBits (the Makefile passes 8), which
// runs the pass every 32 broadcasts; a measured period of kCleaningPeriod
// rounds holds two passes, and each measured window is a whole number of
// periods. Usage is recorded at the end of each period, and every check uses
// each phase's period that grew least. A leak grows every period by about the
// same amount; the process's own structures grow in steps that land in one
// period or a few, of whichever phase runs first. For example, the
// zero-priority level of each PE's scheduler queue is a std::deque, which
// takes a second 4096-byte block once that PE has queued about 512 messages,
// in whichever phase that happens. Elements never leave the SDAG loop in
// run(), whose end would free their SDAG state within a measured period and
// offset a leak. The bound on a phase's own growth is checked only with one
// process: with several, messages come from the comm backend's memory pool
// (LCI), whose blocks the malloc-level probe does not see, so a leaked message
// would not show there.

// Covers: Parameter::extractPostedPtrs, Entry::genCall, Entry::genRegularCall,
//   CkPostBufferInternal, CkMatchBuffer, CkPerformRget, _invokeEntryNoTrace
// Rules: inline, early, late: each receiver of a when or its twin gets its own buffer (#4461); leak
//   phases: a when delivery releases its closure and message reference (#4462), and the message is
//   freed; -writelen: a post entry method of a when that writes its length parameter aborts
// From: PR #4469 (as bcast_sdag_post), PR #4483 (point to point); issues #4461, #4462

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "sdag_post.decl.h"

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ int numRounds;
/*readonly*/ int leakRounds;
/*readonly*/ bool writeLen;

static const int kElemsPerPe = 4;
static const int kSize = 256;
static const CmiUInt8 kLeakBytes = 32;
static const double kRoundLeakBytes = 128;
static const int kCheckRounds = 30;
static const int kWarmRounds = 8;  // skipped at the start of each leak phase
static const int kCleaningPeriod = 32;  // rounds per measured period (two cleaning passes)

enum Mode { INLINE = 0, EARLY = 1, LATE = 2 };
// Leak phases, in order: when INLINE, when LATE, twin INLINE, twin LATE.
static int phaseOf(int round) { return (round - kCheckRounds) / leakRounds; }
static Mode modeOf(int round) {
  if (round < kCheckRounds) return (Mode)(round % 3);
  return phaseOf(round) % 2 == 0 ? INLINE : LATE;
}
static bool toWhen(int round) {
  if (round < kCheckRounds) return (round / 3) % 2 == 0;
  return phaseOf(round) < 2;
}
static int value(int round, int i) { return round * 7 + i; }
static int marker(int index, int round) { return -(index + 1) - round * 1000; }

class Main : public CBase_Main {
  CProxy_Elem elems;
  std::vector<int> src;
  int round = 0;
  // usage after the warm rounds of each leak phase and at the end of each of
  // its cleaning periods
  std::vector<CmiUInt8> mark[4];

public:
  Main(CkArgMsg *m) {
    writeLen = m->argc > 1 && !strcmp(m->argv[1], "-writelen");
    leakRounds = writeLen ? 0 : m->argc > 1 ? atoi(m->argv[1]) : 200;
    // The measured window, leakRounds - kWarmRounds, is a whole number of
    // cleaning periods.
    if (leakRounds > 0) {
      int periods = (leakRounds - kWarmRounds + kCleaningPeriod - 1) / kCleaningPeriod;
      leakRounds = kWarmRounds + (periods < 1 ? 1 : periods) * kCleaningPeriod;
    }
    // reserved here so that recording a mark does not allocate
    for (int p = 0; p < 4; p++) mark[p].reserve((leakRounds - kWarmRounds) / kCleaningPeriod + 1);
    numRounds = writeLen ? 1 : kCheckRounds + 4 * leakRounds;
    delete m;
    mainProxy = thisProxy;
    src.resize(kSize);
    elems = CProxy_Elem::ckNew(kElemsPerPe * CkNumPes());
    elems.run();
    elems.prepare(round);
  }

  void prepared() {
    for (int i = 0; i < kSize; i++) src[i] = value(round, i);
    for (int e = 0; e < kElemsPerPe * CkNumPes(); e++) {
      if (toWhen(round))
        elems[e].recv(round, CkSendBuffer(src.data()), kSize);
      else
        elems[e].recvPlain(round, CkSendBuffer(src.data()), kSize);
    }
  }

  void received() { elems.verify(round); }

  void verified() {
    ++round;
    if (leakRounds > 0 && round > kCheckRounds) {
      const int phase = phaseOf(round - 1), inPhase = round - kCheckRounds - phase * leakRounds;
      if (inPhase >= kWarmRounds && (inPhase - kWarmRounds) % kCleaningPeriod == 0)
        mark[phase].push_back(CmiMemoryUsage());
    }
    if (round < numRounds) {
      elems.prepare(round);
      return;
    }
    if (leakRounds > 0) checkLeaks();
    CkPrintf("All tests passed\n");
    CkExit();
  }

  void checkLeaks() {
    // Only a malloc-level probe is precise enough; a resident size moves by pages.
    const char *probe = CmiMemoryUsageReporter();
    bool precise = !strcmp(probe, "mallinfo2") || !strcmp(probe, "malloc_zone_statistics");
    // _ckBcastEpochSpareBits is nonzero under +bcastEpochBits.
    bool check = precise && _ckBcastEpochSpareBits != 0;
    static const char *phaseName[4] = {"when INLINE", "when LATE", "twin INLINE", "twin LATE"};
    // perRound: the phase's mean growth per round (printed only); minRound: that
    // of its cleaning period that grew least, which every check uses, because
    // one-time growth lands in whichever phase runs first; a period that shrank
    // (a structure freed) counts as 0
    double perRound[4], minRound[4];
    for (int p = 0; p < 4; p++) {
      perRound[p] = ((double)mark[p].back() - (double)mark[p].front()) / (leakRounds - kWarmRounds);
      minRound[p] = std::max(0.0, perRound[p]);
      for (size_t k = 1; k < mark[p].size(); k++)
        minRound[p] = std::min(
            minRound[p],
            std::max(0.0, ((double)mark[p][k] - (double)mark[p][k - 1]) / kCleaningPeriod));
    }
    // Deliveries in this process per round.
    const int deliveries = kElemsPerPe * CkMyNodeSize();
    const double lateVsInline = (minRound[1] - minRound[0]) / deliveries;
    const double whenVsTwin[2] = {(minRound[0] - minRound[2]) / deliveries,
                                  (minRound[1] - minRound[3]) / deliveries};
    CkPrintf("sdag_post: bytes per round: when INLINE %.1f, when LATE %.1f, twin INLINE "
             "%.1f, twin LATE %.1f (%s%s)\n",
             perRound[0], perRound[1], perRound[2], perRound[3], probe,
             _ckBcastEpochSpareBits != 0 ? "" : "; not checked without +bcastEpochBits");
    for (int p = 0; p < 4; p++) {
      std::string growth;
      for (size_t k = 1; k < mark[p].size(); k++)
        growth += " " + std::to_string((long long)mark[p][k] - (long long)mark[p][k - 1]);
      CkPrintf("sdag_post: %s: bytes grown in each cleaning period:%s\n", phaseName[p],
               growth.c_str());
    }
    CkPrintf("sdag_post: least bytes per round in a cleaning period: when INLINE %.1f, when "
             "LATE %.1f, twin INLINE %.1f, twin LATE %.1f\n",
             minRound[0], minRound[1], minRound[2], minRound[3]);
    CkPrintf("sdag_post: when LATE - INLINE: %.1f bytes per delivery; when - "
             "twin: %.1f (INLINE), %.1f (LATE) bytes per delivery\n",
             lateVsInline, whenVsTwin[0], whenVsTwin[1]);
    if (check && lateVsInline >= kLeakBytes)
      CkAbort("sdag_post: a LATE round to the when grew memory %.1f bytes per delivery "
              "more than an INLINE round; a closure or a message leaks",
              lateVsInline);
    // One process only: see the comment at the top.
    const bool checkAbsolute = check && CkNumNodes() == 1 &&
                               (1 << (29 - _ckBcastEpochSpareBits)) == kCleaningPeriod;
    for (int p = 0; p < 4; p++)
      if (checkAbsolute && minRound[p] >= kRoundLeakBytes)
        CkAbort("sdag_post: a %s round grew memory at least %.1f bytes in every cleaning "
                "period; a message or a closure leaks",
                phaseName[p], minRound[p]);
    for (int m = 0; m < 2; m++)
      if (check && whenVsTwin[m] >= kLeakBytes)
        CkAbort("sdag_post: a %s round to the when grew memory %.1f bytes per delivery "
                "more than the same round to the twin; a closure or a message leaks",
                m == 0 ? "INLINE" : "LATE", whenVsTwin[m]);
  }
};

class Elem : public CBase_Elem {
  Elem_SDAG_CODE
  int lateRound = -1, expected = -1;
  bool inWhen = false;  // set by the when body around its call to received
  std::vector<int> buf;

  int tag(int round) const { return round * kElemsPerPe * CkNumPes() + thisIndex; }

public:
  Elem() : buf(kSize) {}

  void prepare(int round) {
    expected = round;
    std::fill(buf.begin(), buf.end(), -7);
    if (modeOf(round) == EARLY) CkPostBuffer(buf.data(), kSize, tag(round));
    contribute(CkCallback(CkReductionTarget(Main, prepared), mainProxy));
  }

  // Post entry methods of the when and of the twin.
  void recv(int &round, int *&data, int &n, CkNcpyBufferPost *ncpyPost) {
    post(round, data, n, ncpyPost);
  }
  void recvPlain(int &round, int *&data, int &n, CkNcpyBufferPost *ncpyPost) {
    post(round, data, n, ncpyPost);
  }

  void post(int round, int *&data, int &n, CkNcpyBufferPost *ncpyPost) {
    if (n != kSize) CkAbort("sdag_post: post entry method got n=%d", n);
    switch (modeOf(round)) {
      case INLINE:
        data = buf.data();
        if (writeLen) n = kSize + 1;  // not allowed: aborts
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

  // The twin's regular entry method.
  void recvPlain(int round, int *data, int n) { received(round, data, n); }

  void received(int round, int *data, int n) {
    if (round != expected || n != kSize)
      CkAbort("sdag_post: element %d expected round %d, got round %d n=%d", thisIndex,
              expected, round, n);
    if (data != buf.data())
      CkAbort("sdag_post: element %d round %d (mode %d) got buffer %p, not its posted "
              "buffer %p",
              thisIndex, round, (int)modeOf(round), (void *)data, (void *)buf.data());
    if (toWhen(round) != inWhen)
      CkAbort("sdag_post: element %d round %d arrived at the wrong receiver", thisIndex,
              round);
    for (int i = 0; i < n; i++)
      if (data[i] != value(round, i))
        CkAbort("sdag_post: element %d round %d value %d is %d, expected %d", thisIndex,
                round, i, data[i], value(round, i));
    std::fill(buf.begin(), buf.end(), marker(thisIndex, round));  // modify in place
    contribute(CkCallback(CkReductionTarget(Main, received), mainProxy));
  }

  void verify(int round) {
    for (int i = 0; i < kSize; i++)
      if (buf[i] != marker(thisIndex, round))
        CkAbort("sdag_post: element %d round %d: its buffer was overwritten (%d at %d)",
                thisIndex, round, buf[i], i);
    contribute(CkCallback(CkReductionTarget(Main, verified), mainProxy));
  }
};

#include "sdag_post.def.h"
