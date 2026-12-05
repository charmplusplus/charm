/* region_basic: regions, counters and targets (ckpersistent.h) in their basic
 * patterns, owners and origins on one PE, on several PEs and in several
 * processes. Every mode checks every byte of every round, that each round's
 * action runs exactly once and carries its round as the reference number,
 * and ends with quiescence, then the teardown of every region and counter.
 *
 * Usage: region_basic [mode|all] [-r rounds]. nElems = max(8, 2 * PEs)
 * elements; neighbors are taken modulo nElems.
 *
 *   simple  CkRegion(buf, bytes, cb): each element's region is written by its
 *           right neighbor; the action acks, and the neighbor puts again.
 *   halo    one region of 6 pieces and a counter of 6 per element, written by
 *           the next 6 elements; the action re-arms and contributes to a
 *           reduction, whose broadcast starts the next round (design 4.9,
 *           pattern 1).
 *   parity  two regions and two counters, by round parity, neighbors at
 *           +-1 and +-2; the action re-arms its counter and puts the next
 *           round (pattern 2).
 *   credit  each element puts into its right neighbor, which signals the
 *           producer's counter-only target once it has read the round; that
 *           counter's action puts the next round (pattern 3).
 *   auto    a counter of 2 with CkCounter::AutoRearm, written by both
 *           neighbors into a region from CkRegion::alloc; the action acks
 *           each of them.
 *   get     each element's uncounted region is read by both neighbors with
 *           CkGet, one with .done and one with .local.
 *   local   as auto with an explicit re-arm; the origins' sources are reused
 *           once a CkCounter given with .local fires.
 *   done    the same with .done(cb) on each put.
 *   many    every element owns a region with one piece per element and a
 *           counter of nElems; every element puts into every region each
 *           round (origins on the owner's PE, other PEs, other processes).
 *   group   origins that are not array elements: each element's region has
 *           a piece written by a group branch and one by the main chare,
 *           counted by one counter of 2; the action acks both.
 *   sdag    as simple, with a counter whose action takes a CkDataMsg* and is
 *           matched by SDAG on the round: when act[r](CkDataMsg* m).
 *   chare   a singleton chare, named by its own thisProxy, is the origin of
 *           every element's region.
 *
 * Modes that must abort, run alone with at least 2 PEs. Until milestone 2 of
 * phase 4 a migration aborts for an element that owns a live region or holds
 * an attachment:
 *   migrate_owner   element 0, owning a live region, calls migrateMe.
 *   migrate_origin  element 1 puts through element 0's target, then calls
 *                   migrateMe.
 *   wrong_origin    element 0 makes a target for element 1 and sends it to
 *                   element 2, which puts through it.
 *   wrong_group     the same with a target made for the group branch on PE 0,
 *                   used by the branch on PE 1.
 *   wrong_chare     the same with a target made for the main chare, used by
 *                   another chare.
 *   chare_cknew     element 0 names a chare origin by the proxy ckNew returned.
 *
 * -lbcheck (with +balancer and +LBCommOn): the halo mode checks that the
 * balancer's communication graph holds the puts.
 */
#include "region_basic.decl.h"
#include "LBManager.h"
#include <cstring>
#include <string>
#include <vector>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ int nElems;
/*readonly*/ int nRounds;
/*readonly*/ CProxy_Feeder feeders;
/*readonly*/ int lbCheck;

// "all" runs the first NMODES; the migrate modes abort and are run alone.
enum Mode { SIMPLE, HALO, PARITY, CREDIT, AUTO, GET, LOCAL, DONE, MANY, GROUPM, SDAGM, CHARE, NMODES,
            MIGRATE_OWNER = NMODES, MIGRATE_ORIGIN, WRONG_ORIGIN, WRONG_GROUP, WRONG_CHARE, CHARE_CKNEW, NALL };
static const char* modeNames[NALL] = {"simple", "halo", "parity", "credit", "auto", "get",
                                      "local", "done", "many", "group", "sdag", "chare", "migrate_owner",
                                      "migrate_origin", "wrong_origin", "wrong_group", "wrong_chare",
                                      "chare_cknew"};

// Bytes per piece.
static size_t pieceBytes(int mode) {
  switch (mode) {
    case HALO: return 70001;  // a put larger than one eager message
    case MANY: return 512;
    default: return 3000;
  }
}

// Actions and completion callbacks each element runs in a mode.
static int expectedActions(int mode) {
  switch (mode) {
    case CREDIT: return 2 * nRounds;
    case GET: return 2 * nRounds;
    case LOCAL: return 2 * nRounds;
    case DONE: return 3 * nRounds;
    default: return nRounds;
  }
}

static inline unsigned char pat(int owner, int origin, int round, size_t k) {
  return (unsigned char)(owner * 131 + origin * 17 + round * 7 + k * 3 + 1);
}
static void fill(char* p, size_t n, int owner, int origin, int round) {
  for (size_t k = 0; k < n; k++) p[k] = (char)pat(owner, origin, round, k);
}
static void check(const char* p, size_t n, int owner, int origin, int round, const char* what) {
  for (size_t k = 0; k < n; k++)
    if ((unsigned char)p[k] != pat(owner, origin, round, k))
      CkAbort("region_basic: %s: owner %d, origin %d, round %d: byte %zu is %d, expected %d\n", what, owner,
              origin, round, k, (unsigned char)p[k], pat(owner, origin, round, k));
}
static inline int wrap(int i) { return ((i % nElems) + nElems) % nElems; }
// The origin numbers of the group branch on PE g and of the main chare, in the byte pattern.
static inline int feederId(int g) { return nElems + g; }
static inline int mainId() { return nElems + CkNumPes(); }
static inline int workerId() { return nElems + CkNumPes() + 1; }
static const int parityOffsets[4] = {+1, -1, +2, -2};

class Main : public CBase_Main {
  std::vector<int> modes;
  size_t next = 0;
  int cur = -1;
  CProxy_Block blocks;
  std::vector<CkTarget> tgt;  // group mode: one per element
  std::vector<std::vector<char>> srcs;

public:
  Main(CkArgMsg* m) {
    nRounds = 5;
    lbCheck = 0;
    nElems = CkNumPes() * 2 < 8 ? 8 : CkNumPes() * 2;
    std::string which = "all";
    for (int i = 1; i < m->argc; i++) {
      if (!strcmp(m->argv[i], "-r") && i + 1 < m->argc) nRounds = atoi(m->argv[++i]);
      else if (!strcmp(m->argv[i], "-lbcheck")) lbCheck = 1;
      else which = m->argv[i];
    }
    for (int k = 0; k < NALL; k++)
      if ((which == "all" && k < NMODES) || which == modeNames[k]) modes.push_back(k);
    if (modes.empty()) CkAbort("region_basic: unknown mode %s\n", which.c_str());
    delete m;
    mainProxy = thisProxy;
    feeders = CProxy_Feeder::ckNew();
    CkPrintf("region_basic: %d elements, %d rounds, %d PEs\n", nElems, nRounds, CkNumPes());
    runNext();
  }
  void runNext() {
    if (next == modes.size()) {
      CkPrintf("region_basic: all modes passed\n");
      CkExit();
      return;
    }
    cur = modes[next++];
    if (cur == CHARE) {
      CProxy_Worker::ckNew(cur, 1 % CkNumPes());  // workerReady brings its own proxy
    } else if (cur == CHARE_CKNEW || cur == WRONG_CHARE) {
      blocks = CProxy_Block::ckNew(cur, CProxy_Worker::ckNew(cur, 1 % CkNumPes()), nElems);
    } else {
      blocks = CProxy_Block::ckNew(cur, CProxy_Worker(), nElems);
    }
  }
  void workerReady(CProxy_Worker w) { blocks = CProxy_Block::ckNew(cur, w, nElems); }
  void ready() { blocks.start(); }
  void roundDone(int r) {
    if (r < nRounds) blocks.go(r + 1);
    else CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }
  void allDone() { CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy)); }
  void quiet() { blocks.teardown(); }
  // group mode: the main chare is an origin of every element
  void takeTarget(int elem, CkTarget t) {
    tgt.resize(nElems);
    srcs.resize(nElems, std::vector<char>(pieceBytes(GROUPM)));
    tgt[elem] = t;
    putTo(elem, 1);
  }
  void ackMain(int elem, int round) { putTo(elem, round + 1); }
  void putTo(int elem, int round) {
    fill(srcs[elem].data(), srcs[elem].size(), elem, mainId(), round);
    CkPut(tgt[elem], srcs[elem].data(), srcs[elem].size());
  }
  void tornDown(int actions) {
    if (actions != nElems * expectedActions(cur))
      CkAbort("region_basic: %s: %d actions in all, expected %d\n", modeNames[cur], actions,
              nElems * expectedActions(cur));
    CkPrintf("region_basic: %s passed (%d actions)\n", modeNames[cur], actions);
    runNext();
  }
};

// group mode: the branch on PE g is an origin of the elements i with i % PEs == g
class Feeder : public CBase_Feeder {
  std::vector<CkTarget> tgt;
  std::vector<std::vector<char>> srcs;

public:
  Feeder() {}
  void takeTarget(int elem, CkTarget t) {
    tgt.resize(nElems);
    srcs.resize(nElems, std::vector<char>(pieceBytes(GROUPM)));
    tgt[elem] = t;
    putTo(elem, 1);
  }
  void ack(int elem, int round) { putTo(elem, round + 1); }
  void putTo(int elem, int round) {
    fill(srcs[elem].data(), srcs[elem].size(), elem, feederId(CkMyPe()), round);
    CkPut(tgt[elem], srcs[elem].data(), srcs[elem].size());
  }
};

// chare mode: the origin of every element; wrong_chare: uses a target made for main
class Worker : public CBase_Worker {
  std::vector<CkTarget> tgt;
  std::vector<std::vector<char>> srcs;

public:
  Worker(int mode) {
    if (mode == CHARE) mainProxy.workerReady(thisProxy);
  }
  void takeTarget(int elem, CkTarget t) {
    tgt.resize(nElems);
    srcs.resize(nElems, std::vector<char>(pieceBytes(CHARE)));
    tgt[elem] = t;
    putTo(elem, 1);
  }
  void ack(int elem, int round) { putTo(elem, round + 1); }
  void putTo(int elem, int round) {
    fill(srcs[elem].data(), srcs[elem].size(), elem, workerId(), round);
    CkPut(tgt[elem], srcs[elem].data(), srcs[elem].size());
  }
};

class Block : public CBase_Block {
  Block_SDAG_CODE
  CProxy_Worker worker;
  int sdagR = 0;
  int mode, me;
  size_t B;
  std::vector<char> buf, buf2, dst[2];
  std::vector<std::vector<char>> srcs;  // one source per slot, unchanged until its put has landed
  CkRegion reg, reg2;
  CkCounter ctr, ctr2, credit, srcCtr, getCtr;
  std::vector<CkTarget> tgt;
  int targetsExpected = 0, targetsGot = 0;
  int actions = 0;
  int seq1 = 0, seq2 = 0;  // rounds seen on the first and second counter
  int ackRound[2] = {0, 0}, srcRound[2] = {0, 0}, putRound = 0, fetchRound[2] = {0, 0}, gotRound = 0, gotCount = 0;
  bool ownerDone = false, originDone = false, contributed = false;
  int destroysExpected = 0, destroysGot = 0;

  CkCallback cbOf(int ep) const { return CkCallback(ep, thisProxy[thisIndex]); }

  void sendTarget(int origin, int slot, const CkTarget& t) { thisProxy[origin].takeTarget(slot, t); }

  // The round a counter's action message carries, checked against its sequence.
  int roundOf(CkDataMsg* m, int& seq, const char* what) {
    int ref = (int)CkGetRefNum(m);
    uint32_t data;
    if (m->getLength() != (int)sizeof(data)) CkAbort("region_basic: %s: action message of %d bytes\n", what, m->getLength());
    memcpy(&data, m->getData(), sizeof(data));
    if ((int)data != seq + 1 || ref != (int)(unsigned short)(seq + 1))
      CkAbort("region_basic: element %d, %s: round %u (reference number %d), expected %d\n", me, what, data, ref,
              seq + 1);
    actions++;
    return ++seq;
  }

  void maybeFinish() {
    if (ownerDone && originDone && !contributed) {
      contributed = true;
      contribute(CkCallback(CkReductionTarget(Main, allDone), mainProxy));
    }
  }

public:
  Block(int mode_, CProxy_Worker worker_) : worker(worker_), mode(mode_), me(thisIndex), B(pieceBytes(mode_)) {
    const int i = me;
    switch (mode) {
      case SDAGM:
        buf.assign(B, 0);
        reg = CkRegion(buf.data(), B);
        reg.addPiece(0, B);
        ctr = CkCounter(1, cbOf(CkIndex_Block::act(NULL)));
        sendTarget(wrap(i + 1), 0, reg.target(0, ctr, thisProxy[wrap(i + 1)]));
        tgt.resize(1);
        targetsExpected = 1;
        break;
      case CHARE:
        buf.assign(B, 0);
        reg = CkRegion(buf.data(), B);
        reg.addPiece(0, B);
        ctr = CkCounter(1, cbOf(CkIndex_Block::action(NULL)));
        worker.takeTarget(i, reg.target(0, ctr, worker));
        contribute(CkCallback(CkReductionTarget(Main, ready), mainProxy));
        break;
      case CHARE_CKNEW:
      case WRONG_GROUP:
      case WRONG_CHARE:
        if (i == 0) {
          buf.assign(B, 0);
          reg = CkRegion(buf.data(), B);
          reg.addPiece(0, B);
          if (mode == CHARE_CKNEW) worker.takeTarget(0, reg.target(0, worker));
          else if (mode == WRONG_CHARE) worker.takeTarget(0, reg.target(0, mainProxy));
          else feeders[1 % CkNumPes()].takeTarget(0, reg.target(0, feeders[0]));
        }
        contribute(CkCallback(CkReductionTarget(Main, ready), mainProxy));
        break;
      case SIMPLE:
        buf.assign(B, 0);
        reg = CkRegion(buf.data(), B, cbOf(CkIndex_Block::action(NULL)));
        sendTarget(wrap(i + 1), 0, reg.target(thisProxy[wrap(i + 1)]));
        tgt.resize(1);
        targetsExpected = 1;
        break;
      case AUTO:
      case LOCAL:
      case DONE:
        // piece 0 from the right neighbor (its slot 0), piece 1 from the left (its slot 1)
        if (mode == AUTO) {
          reg = CkRegion::alloc(2 * B);
          if (reg.data() == nullptr || reg.size() != 2 * B) CkAbort("region_basic: CkRegion::alloc\n");
        } else {
          buf.assign(2 * B, 0);
          reg = CkRegion(buf.data(), 2 * B);
        }
        reg.addPiece(0, B);
        reg.addPiece(B, B);
        ctr = CkCounter(2, cbOf(CkIndex_Block::action(NULL)), mode == AUTO ? CkCounter::AutoRearm : 0);
        sendTarget(wrap(i + 1), 0, reg.target(0, ctr, thisProxy[wrap(i + 1)]));
        sendTarget(wrap(i - 1), 1, reg.target(1, ctr, thisProxy[wrap(i - 1)]));
        if (mode == LOCAL) srcCtr = CkCounter(2, cbOf(CkIndex_Block::srcFree(NULL)));
        tgt.resize(2);
        targetsExpected = 2;
        break;
      case HALO:
        buf.assign(6 * B, 0);
        reg = CkRegion(buf.data(), 6 * B);
        for (int f = 0; f < 6; f++) reg.addPiece(f * B, B);
        ctr = CkCounter(6, cbOf(CkIndex_Block::action(NULL)));
        for (int f = 0; f < 6; f++) sendTarget(wrap(i + f + 1), f, reg.target(f, ctr, thisProxy[wrap(i + f + 1)]));
        tgt.resize(6);
        targetsExpected = 6;
        break;
      case PARITY:
        // region and counter p take the rounds r with r % 2 == p; piece f is
        // written by the element at offset parityOffsets[f], whose slot 2f+p it is
        buf.assign(4 * B, 0);
        buf2.assign(4 * B, 0);
        reg = CkRegion(buf.data(), 4 * B);
        reg2 = CkRegion(buf2.data(), 4 * B);
        for (int f = 0; f < 4; f++) {
          reg.addPiece(f * B, B);
          reg2.addPiece(f * B, B);
        }
        ctr = CkCounter(4, cbOf(CkIndex_Block::action(NULL)));
        ctr2 = CkCounter(4, cbOf(CkIndex_Block::action2(NULL)));
        for (int f = 0; f < 4; f++) {
          int o = wrap(i + parityOffsets[f]);
          sendTarget(o, 2 * f + 0, reg.target(f, ctr, thisProxy[o]));
          sendTarget(o, 2 * f + 1, reg2.target(f, ctr2, thisProxy[o]));
        }
        tgt.resize(8);
        targetsExpected = 8;
        break;
      case CREDIT:
        // slot 0: the data target into the right neighbor; slot 1: the left
        // neighbor's credit counter, which this element signals
        buf.assign(B, 0);
        reg = CkRegion(buf.data(), B);
        ctr = CkCounter(1, cbOf(CkIndex_Block::action(NULL)));
        credit = CkCounter(1, cbOf(CkIndex_Block::action2(NULL)));
        sendTarget(wrap(i - 1), 0, reg.target(ctr, thisProxy[wrap(i - 1)]));
        sendTarget(wrap(i + 1), 1, credit.target(thisProxy[wrap(i + 1)]));
        tgt.resize(2);
        targetsExpected = 2;
        break;
      case GET:
        // piece 0 read by the right neighbor (its slot 0), piece 1 by the left (its slot 1)
        buf.assign(2 * B, 0);
        reg = CkRegion(buf.data(), 2 * B);
        reg.addPiece(0, B);
        reg.addPiece(B, B);
        sendTarget(wrap(i + 1), 0, reg.target(0, thisProxy[wrap(i + 1)]));
        sendTarget(wrap(i - 1), 1, reg.target(1, thisProxy[wrap(i - 1)]));
        getCtr = CkCounter(1, cbOf(CkIndex_Block::getDone1(NULL)), CkCounter::AutoRearm);
        dst[0].assign(B, 0);
        dst[1].assign(B, 0);
        tgt.resize(2);
        targetsExpected = 2;
        break;
      case MANY:
        buf.assign(nElems * B, 0);
        reg = CkRegion(buf.data(), nElems * B);
        for (int j = 0; j < nElems; j++) reg.addPiece(j * B, B);
        ctr = CkCounter(nElems, cbOf(CkIndex_Block::action(NULL)));
        for (int j = 0; j < nElems; j++) sendTarget(j, i, reg.target(j, ctr, thisProxy[j]));
        tgt.resize(nElems);
        targetsExpected = nElems;
        break;
      case GROUPM: {
        // piece 0 from the group branch on PE i % PEs, piece 1 from the main chare
        const int g = i % CkNumPes();
        buf.assign(2 * B, 0);
        reg = CkRegion(buf.data(), 2 * B);
        reg.addPiece(0, B);
        reg.addPiece(B, B);
        ctr = CkCounter(2, cbOf(CkIndex_Block::action(NULL)));
        feeders[g].takeTarget(i, reg.target(0, ctr, feeders[g]));
        mainProxy.takeTarget(i, reg.target(1, ctr, mainProxy));
        break;
      }
      case MIGRATE_OWNER:
      case MIGRATE_ORIGIN:
      case WRONG_ORIGIN:
        // only element 0 owns a region; element 1 is its origin
        if (i == 0) {
          buf.assign(B, 0);
          reg = CkRegion(buf.data(), B);
          reg.addPiece(0, B);
          sendTarget(mode == WRONG_ORIGIN ? 2 : 1, 0, reg.target(0, thisProxy[1]));
        }
        tgt.resize(1);
        targetsExpected = i == (mode == WRONG_ORIGIN ? 2 : 1) ? 1 : 0;
        if (targetsExpected == 0) contribute(CkCallback(CkReductionTarget(Main, ready), mainProxy));
        break;
    }
    srcs.assign(tgt.size(), std::vector<char>(B, 0));
  }

  void takeTarget(int slot, CkTarget t) {
    if (!t.valid() || t.capacity() == 0 && t.hasRegion()) CkAbort("region_basic: an invalid target\n");
    tgt[slot] = t;
    if (++targetsGot == targetsExpected) contribute(CkCallback(CkReductionTarget(Main, ready), mainProxy));
  }

  // origin side
  void putTo(int slot, int owner, int round, const CkPutOpts& opts = CkPutOpts()) {
    std::vector<char>& s = srcs[slot];
    fill(s.data(), B, owner, me, round);
    CkPut(tgt[slot], s.data(), B, opts);
  }
  void putRoundLD(int round) {  // local and done: both neighbors
    putRound = round;
    if (mode == LOCAL) {
      putTo(0, wrap(me - 1), round, CkPutOpts().local(&srcCtr));
      putTo(1, wrap(me + 1), round, CkPutOpts().local(&srcCtr));
    } else {
      putTo(0, wrap(me - 1), round, CkPutOpts().done(cbOf(CkIndex_Block::srcDone0())));
      putTo(1, wrap(me + 1), round, CkPutOpts().done(cbOf(CkIndex_Block::srcDone1())));
    }
  }
  // The next round once both sources are free and both owners have read this
  // one (the owners do not ack the last round).
  void tryNextLD() {
    if (srcRound[0] < putRound || srcRound[1] < putRound) return;
    if (putRound == nRounds) {
      originDone = true;
      maybeFinish();
      return;
    }
    if (ackRound[0] < putRound || ackRound[1] < putRound) return;
    if (mode == LOCAL) srcCtr.rearm(2);
    putRoundLD(putRound + 1);
  }

  void start() {
    switch (mode) {
      case SIMPLE: putTo(0, wrap(me - 1), 1); break;
      case SDAGM:
        thisProxy[me].sdagLoop();  // round 1 may arrive before the loop waits
        putTo(0, wrap(me - 1), 1);
        break;
      case AUTO:
        putTo(0, wrap(me - 1), 1);
        putTo(1, wrap(me + 1), 1);
        break;
      case LOCAL:
      case DONE: putRoundLD(1); break;
      case HALO:
      case MANY: go(1); break;
      case PARITY:
        for (int f = 0; f < 4; f++) putTo(2 * f + 1, wrap(me - parityOffsets[f]), 1);
        break;
      case CREDIT: putTo(0, wrap(me + 1), 1); break;
      case MIGRATE_OWNER:
        if (me == 0) migrateMe((CkMyPe() + 1) % CkNumPes());
        break;
      case MIGRATE_ORIGIN:
        if (me == 1) {
          putTo(0, 0, 1);
          migrateMe((CkMyPe() + 1) % CkNumPes());
        }
        break;
      case WRONG_ORIGIN:
        if (me == 2) putTo(0, 0, 1);
        break;
      case GET:
        fill(buf.data(), B, me, wrap(me + 1), 1);
        fill(buf.data() + B, B, me, wrap(me - 1), 1);
        gotRound = 1;
        thisProxy[wrap(me + 1)].fetch(0, 1);
        thisProxy[wrap(me - 1)].fetch(1, 1);
        break;
    }
  }

  // pattern 1: every element puts this round
  void go(int round) {
    if (mode == HALO)
      for (int f = 0; f < 6; f++) putTo(f, wrap(me - f - 1), round);
    else
      for (int j = 0; j < nElems; j++) putTo(j, j, round);
  }

  void ack(int slot, int round) {
    if (round != ackRound[slot] + 1) CkAbort("region_basic: element %d: ack %d after %d\n", me, round, ackRound[slot]);
    ackRound[slot] = round;
    if (mode == SIMPLE || mode == SDAGM) putTo(0, wrap(me - 1), round + 1);
    else if (mode == AUTO) putTo(slot, slot == 0 ? wrap(me - 1) : wrap(me + 1), round + 1);
    else tryNextLD();
  }

  // the owner's counter (the region's own in simple)
  void action(CkDataMsg* m) {
    const int i = me;
    int r;
    switch (mode) {
      case SIMPLE:
        r = roundOf(m, seq1, "simple action");
        check(buf.data(), B, i, wrap(i + 1), r, "simple");
        if (r < nRounds) thisProxy[wrap(i + 1)].ack(0, r);
        else ownerDone = originDone = true;  // the last put into the left neighbor is counted there
        break;
      case AUTO:
      case LOCAL:
      case DONE:
        r = roundOf(m, seq1, "action");
        {
          const char* b = mode == AUTO ? (const char*)reg.data() : buf.data();
          check(b, B, i, wrap(i + 1), r, "piece 0");
          check(b + B, B, i, wrap(i - 1), r, "piece 1");
        }
        if (mode != AUTO && r < nRounds) ctr.rearm(2);
        if (r < nRounds) {
          thisProxy[wrap(i + 1)].ack(0, r);
          thisProxy[wrap(i - 1)].ack(1, r);
        } else {
          ownerDone = true;
          if (mode == AUTO) originDone = true;
        }
        break;
      case HALO:
      case MANY: {
        r = roundOf(m, seq1, "action");
        const int n = mode == HALO ? 6 : nElems;
        for (int f = 0; f < n; f++)
          check(buf.data() + f * B, B, i, mode == HALO ? wrap(i + f + 1) : f, r, "piece");
        if (r < nRounds) ctr.rearm(n);  // before the reduction that starts the next round
        contribute(sizeof(int), &r, CkReduction::max_int, CkCallback(CkReductionTarget(Main, roundDone), mainProxy));
        delete m;
        return;
      }
      case PARITY: parityAction(0, m); delete m; return;
      case CHARE:
        r = roundOf(m, seq1, "chare action");
        check(buf.data(), B, i, workerId(), r, "chare piece");
        if (r < nRounds) {
          ctr.rearm(1);
          worker.ack(i, r);
        } else {
          ownerDone = originDone = true;
        }
        break;
      case GROUPM:
        r = roundOf(m, seq1, "group action");
        check(buf.data(), B, i, feederId(i % CkNumPes()), r, "group branch piece");
        check(buf.data() + B, B, i, mainId(), r, "main chare piece");
        if (r < nRounds) {
          ctr.rearm(2);
          feeders[i % CkNumPes()].ack(i, r);
          mainProxy.ackMain(i, r);
        } else {
          ownerDone = originDone = true;
        }
        break;
      case CREDIT:
        r = roundOf(m, seq1, "data action");
        check(buf.data(), B, i, wrap(i - 1), r, "credit data");
        if (r < nRounds) ctr.rearm(1);
        CkSignal(tgt[1]);  // the left neighbor may put again
        if (r == nRounds) ownerDone = true;
        break;
      default: CkAbort("region_basic: action in mode %d\n", mode);
    }
    delete m;
    maybeFinish();
  }

  void parityAction(int p, CkDataMsg* m) {
    int k = roundOf(m, p == 0 ? seq1 : seq2, p == 0 ? "even action" : "odd action");
    int r = p == 1 ? 2 * k - 1 : 2 * k;
    std::vector<char>& b = p == 0 ? buf : buf2;
    for (int f = 0; f < 4; f++) check(b.data() + f * B, B, me, wrap(me + parityOffsets[f]), r, "parity piece");
    if (r + 2 <= nRounds) (p == 0 ? ctr : ctr2).rearm(4);  // before this element puts round r + 1
    if (r < nRounds) {
      for (int f = 0; f < 4; f++) putTo(2 * f + (r + 1) % 2, wrap(me - parityOffsets[f]), r + 1);
    }
    if (seq1 + seq2 == nRounds) {
      ownerDone = originDone = true;
      maybeFinish();
    }
  }

  void action2(CkDataMsg* m) {
    if (mode == PARITY) {
      parityAction(1, m);
      delete m;
      return;
    }
    // credit: the right neighbor read round k
    int k = roundOf(m, seq2, "credit action");
    if (k < nRounds) {
      credit.rearm(1);
      putTo(0, wrap(me + 1), k + 1);
    } else {
      originDone = true;
    }
    delete m;
    maybeFinish();
  }

  void srcFree(CkDataMsg* m) {
    int k = roundOf(m, seq2, "srcFree");
    srcRound[0] = srcRound[1] = k;
    delete m;
    tryNextLD();
  }
  void srcDone0() { actions++; srcRound[0]++; tryNextLD(); }
  void srcDone1() { actions++; srcRound[1]++; tryNextLD(); }

  // get: the owner's data for a round is ready to read
  void fetch(int slot, int round) {
    if (round != fetchRound[slot] + 1) CkAbort("region_basic: element %d: fetch %d after %d\n", me, round, fetchRound[slot]);
    fetchRound[slot] = round;
    if (slot == 0)
      CkGet(dst[0].data(), B, tgt[0], CkPutOpts().done(cbOf(CkIndex_Block::getDone0())));
    else
      CkGet(dst[1].data(), B, tgt[1], CkPutOpts().local(&getCtr));
  }
  void gotOne(int slot) {
    const int owner = slot == 0 ? wrap(me - 1) : wrap(me + 1);
    check(dst[slot].data(), B, owner, me, fetchRound[slot], "get");
    thisProxy[owner].gotIt(fetchRound[slot]);
    if (actions == 2 * nRounds) {
      originDone = true;
      maybeFinish();
    }
  }
  void getDone0() { actions++; gotOne(0); }
  void getDone1(CkDataMsg* m) {
    roundOf(m, seq2, "get local");
    delete m;
    gotOne(1);
  }
  void gotIt(int round) {
    if (round != gotRound) CkAbort("region_basic: element %d: gotIt %d in round %d\n", me, round, gotRound);
    if (++gotCount < 2) return;
    gotCount = 0;
    if (round == nRounds) {
      ownerDone = true;
      maybeFinish();
      return;
    }
    gotRound = round + 1;
    fill(buf.data(), B, me, wrap(me + 1), gotRound);
    fill(buf.data() + B, B, me, wrap(me - 1), gotRound);
    thisProxy[wrap(me + 1)].fetch(0, gotRound);
    thisProxy[wrap(me - 1)].fetch(1, gotRound);
  }

  // sdag: the round SDAG matched
  void sdagRound(CkDataMsg* m) {
    const int r = roundOf(m, seq1, "sdag action");
    if (r != sdagR) CkAbort("region_basic: element %d: SDAG matched round %d as %d\n", me, r, sdagR);
    delete m;
    check(buf.data(), B, me, wrap(me + 1), r, "sdag");
    if (r < nRounds) {
      ctr.rearm(1);
      thisProxy[wrap(me + 1)].ack(0, r);
    } else {
      ownerDone = originDone = true;
      maybeFinish();
    }
  }

  // The balancer's communication graph on this PE holds an edge with this
  // mode's puts of a whole run (only puts are that large).
  void checkLbEdge() {
#if CMK_LBDB_ON
    LBManager* lb = getLBMgr();
    std::vector<LDCommData> d(lb->GetCommDataSz());
    if (!d.empty()) lb->GetCommData(d.data());
    for (const LDCommData& c : d)
      if ((size_t)c.bytes >= B * nRounds) return;
    CkAbort("region_basic: PE %d: no communication edge of %zu bytes (%zu records)\n", CkMyPe(), B * nRounds,
            d.size());
#endif
  }

  void teardown() {
    if (!contributed && mode != HALO && mode != MANY) CkAbort("region_basic: element %d torn down before finishing\n", me);
    if (lbCheck && mode == HALO) checkLbEdge();
    CkCallback cb = cbOf(CkIndex_Block::destroyed());
    for (CkRegion* r : {&reg, &reg2})
      if (r->valid()) {
        r->destroy(cb);
        destroysExpected++;
      }
    for (CkCounter* c : {&ctr, &ctr2, &credit, &srcCtr, &getCtr})
      if (c->valid()) {
        c->destroy(cb);
        destroysExpected++;
      }
    if (destroysExpected == 0) CkAbort("region_basic: element %d has nothing to destroy\n", me);
  }
  void destroyed() {
    if (++destroysGot < destroysExpected) return;
    if (actions != expectedActions(mode))
      CkAbort("region_basic: element %d, %s: %d actions, expected %d\n", me, modeNames[mode], actions,
              expectedActions(mode));
    contribute(sizeof(int), &actions, CkReduction::sum_int, CkCallback(CkReductionTarget(Main, tornDown), mainProxy));
  }
};

#include "region_basic.def.h"
