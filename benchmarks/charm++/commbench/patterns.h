// PatBlock: one element of the collective patterns; included by driver.C,
// which holds commbench.def.h. Free functions are in patterns.C.
// The collective patterns halo3d and transpose (--pattern), in two methods:
//
//   marshal  each piece is an entry method call recv(round, piece, n, d[n]);
//            the receiver counts the round's arrivals by hand and copies each
//            piece into its ghost buffer (the runtime copied it into the
//            message at the send: marshalling).
//   region   the ghost buffer is a CkRegion with one piece per partner, and a
//            CkCounter of K counts the round; each partner holds a CkTarget of
//            its piece and the counter, and writes its piece with CkPut. The
//            counter's action (an entry method, run inline when the last piece
//            of the round has landed) ends the round.
//
// Both methods double the ghost buffers, regions and counters by round parity
// (design note 4.9, pattern 2), so no message or reduction is needed to say
// that a buffer may be written again: element X sends round r+1 only after it
// has every round r piece, including the one from its partner Y, which Y sent
// after its round r-1 had ended, that is after Y had read and re-armed parity
// (r+1)%2. The same argument covers the sources, also doubled by parity:
// X's round r-1 piece had landed at Y (Y's round r-1 ended) before X can end
// round r and send round r+1 from that parity's buffer again.
//
// A round may end on an element only after it has sent its own pieces of that
// round; a neighbor's pieces (or the counter's action) for round r+1 can
// arrive before round r ends here, and are kept until then.
#ifndef COMMBENCH_PATTERNS_H
#define COMMBENCH_PATTERNS_H

#include <cstring>
#include <vector>

#include "commbench.h"

class PatBlock : public CBase_PatBlock {
  int pattern = P_HALO3D, method = PM_MARSHAL, K = 0, me = 0;
  size_t B = 0;
  std::vector<int> dest;    // slot s sends to dest[s]
  std::vector<int> source;  // piece p is filled by source[p]
  std::vector<char> ghostBuf[2], src[2];
  char *ghost[2] = {nullptr, nullptr};  // ghostBuf, or the region's memory (region.alloc)
  CkRegion reg[2];
  CkCounter ctr[2];
  std::vector<CkTarget> tgt[2];  // [parity][slot]
  int targetsGot = 0;
  CkFuture exchangeF;
  bool exchanging = false;

  // rounds: the last one this element sent and the last one that ended here;
  // a run ends at goal.
  int sent = 0, ended = 0, goal = 0;
  int arrived[2] = {0, 0};      // marshal: pieces of the pending round of each parity
  bool fired[2] = {false, false};  // region: the parity's counter action has run
  bool validating = false;
  double t0 = 0;
  CkFuture runF;
  CmiInt8 checked = 0, mismatches = 0;

  int destroysPending = 0;
  CkFuture teardownF;

  void check(int round) {
    const char *g = ghost[round % 2];
    for (int p = 0; p < K; p++) {
      int origin = source[p], slot = patOriginSlot(pattern, me, p);
      for (size_t k = 0; k < B; k++) {
        if ((unsigned char)g[p * B + k] != patByte(origin, slot, round, k)) mismatches++;
        checked++;
      }
    }
  }

  void sendRound(int r) {
    sent = r;
    char *s = src[r % 2].data();
    for (int slot = 0; slot < K; slot++) {
      char *piece = s + slot * B;
      int to = dest[slot], at = patPieceAt(pattern, me, slot);
      if (validating)
        for (size_t k = 0; k < B; k++) piece[k] = (char)patByte(me, slot, r, k);
      if (isRegionMethod(method))
        CkPut(tgt[r % 2][slot], piece, B);
      else
        thisProxy[to].recv(r, at, (int)B, piece);
    }
  }

  bool roundComplete(int r) {
    int p = r % 2;
    return isRegionMethod(method) ? fired[p] : arrived[p] == K;
  }

  // Ends every round that is complete and already sent from here.
  void progress() {
    while (ended < sent && roundComplete(ended + 1)) {
      int r = ++ended, p = r % 2;
      if (validating) check(r);
      if (isRegionMethod(method)) {
        fired[p] = false;
        ctr[p].rearm(K);
      } else {
        arrived[p] = 0;
      }
      if (ended == goal) {
        double v[2] = {CmiWallTimer() - t0, (double)mismatches};
        contribute(2 * sizeof(double), v, CkReduction::max_double, CkCallback(runF));
        return;
      }
      sendRound(r + 1);
    }
  }

  void fire(int p, CkDataMsg *m) {
    delete m;
    if (fired[p]) CkAbort("commbench %s: element %d: parity %d fired twice\n", kPatternName[pattern], me, p);
    fired[p] = true;
    progress();
  }

  void destroyRegions() {
    destroysPending = 0;
    for (int p = 0; p < 2; p++) {
      tgt[p].clear();
      if (reg[p].valid()) destroysPending++;
      if (ctr[p].valid()) destroysPending++;
    }
    CkCallback cb(CkIndex_PatBlock::destroyed(), thisProxy[thisIndex]);
    for (int p = 0; p < 2; p++) {
      if (reg[p].valid()) reg[p].destroy(cb);
      if (ctr[p].valid()) ctr[p].destroy(cb);
    }
  }

 public:
  PatBlock() : me(thisIndex) {}

  // Buffers, regions and counters for (pattern, method, size).
  void setup(int pattern_, int method_, int size, int gx, int gy, int gz, CkFuture f) {
    pattern = pattern_, method = method_, B = (size_t)size;
    int g[3] = {gx, gy, gz};
    int n = CkNumPes();
    dest = patPartners(pattern, me, n, g);
    K = (int)dest.size();
    // Piece p is filled by dest[p]: halo3d's -x neighbor fills piece -x with
    // its +x face; transpose's element p fills piece p.
    source = dest;
    for (int p = 0; p < 2; p++) {
      ghostBuf[p].clear();
      if (method != PM_REGION_ALLOC) {
        ghostBuf[p].assign(K * B, 0);
        ghost[p] = ghostBuf[p].data();
      }
      src[p].assign(K * B, 0);
      tgt[p].assign(K, CkTarget());
      arrived[p] = 0;
      fired[p] = false;
      if (isRegionMethod(method)) {
        if (method == PM_REGION_ALLOC) {
          reg[p] = CkRegion::alloc(K * B);
          ghost[p] = (char *)reg[p].data();
          memset(ghost[p], 0, K * B);
        } else {
          reg[p] = CkRegion(ghost[p], K * B);
        }
        for (int q = 0; q < K; q++) reg[p].addPiece(q * B, B);
        int ep = p == 0 ? CkIndex_PatBlock::action0(NULL) : CkIndex_PatBlock::action1(NULL);
        ctr[p] = CkCounter(K, CkCallback(ep, thisProxy[thisIndex]));
      }
    }
    targetsGot = 0;
    sent = ended = goal = 0;
    // The path of each of this element's puts (its slots), summed over elements.
    int paths[RP_COUNT] = {0};
    if (isRegionMethod(method))
      for (int slot = 0; slot < K; slot++) paths[regionPathIndex(dest[slot], method == PM_REGION_ALLOC, true)]++;
    contribute(sizeof(paths), paths, CkReduction::sum_int, CkCallback(f));
  }

  // Each piece's target to the partner that fills it (region); a barrier otherwise.
  void exchange(CkFuture f) {
    if (!isRegionMethod(method)) {
      contribute(CkCallback(f));
      return;
    }
    exchangeF = f;
    exchanging = true;
    for (int p = 0; p < 2; p++)
      for (int q = 0; q < K; q++) {
        int origin = source[q];
        int slot = patOriginSlot(pattern, me, q);
        thisProxy[origin].takeTarget(p, slot, reg[p].target(q, ctr[p], thisProxy[origin]));
      }
    if (targetsGot == 2 * K) {
      exchanging = false;
      contribute(CkCallback(exchangeF));
    }
  }

  void takeTarget(int parity, int slot, CkTarget t) {
    if (tgt[parity][slot].valid())
      CkAbort("commbench %s: element %d: second target for slot %d\n", kPatternName[pattern], me, slot);
    tgt[parity][slot] = t;
    if (++targetsGot == 2 * K && exchanging) {
      exchanging = false;
      contribute(CkCallback(exchangeF));
    }
  }

  void run(int rounds, bool validate, CkFuture f) {
    runF = f;
    validating = validate;
    checked = mismatches = 0;
    goal = ended + rounds;
    t0 = CmiWallTimer();
    sendRound(ended + 1);
    progress();  // pieces of this round may already be here
  }

  void recv(int round, int piece, int n, char *d) {
    if (n != (int)B || piece < 0 || piece >= K || round < ended + 1 || round > ended + 2)
      CkAbort("commbench %s marshal: element %d: piece %d of round %d, %d bytes (ended %d)\n",
              kPatternName[pattern], me, piece, round, n, ended);
    memcpy(ghost[round % 2] + piece * B, d, B);
    arrived[round % 2]++;
    progress();
  }

  void action0(CkDataMsg *m) { fire(0, m); }
  void action1(CkDataMsg *m) { fire(1, m); }

  void teardown(CkFuture f) {
    teardownF = f;
    if (!isRegionMethod(method)) {
      contribute(CkCallback(teardownF));
      return;
    }
    destroyRegions();
  }

  void destroyed() {
    if (--destroysPending == 0) {
      reg[0] = CkRegion();
      reg[1] = CkRegion();
      ctr[0] = CkCounter();
      ctr[1] = CkCounter();
      contribute(CkCallback(teardownF));
    }
  }
};

#endif
