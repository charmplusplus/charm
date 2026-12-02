/* region_sdag: counter actions as SDAG, [threaded] and prioritized entry
 * methods, and owners that are groups, nodegroups and the main chare.
 * nElems = max(8, 2 * PEs); the partner of element i is (i + nElems/2) %
 * nElems. Each mode ends with quiescence, then the teardown, then quiescence.
 *
 * Usage: region_sdag [mode|all] [-r rounds]
 *
 *   early      each element's region has one piece per round, written by its
 *              partner one round after the other; the counter's action is an
 *              SDAG entry, when act[k](CkDataMsg* m), whose loop starts only
 *              once every round has fired: all rounds arrive early and are
 *              matched by round from SDAG's buffer.
 *   threaded   the action is a [threaded] entry method that yields before it
 *              reads the round and re-arms.
 *   priority   an element puts into its own region's three pieces after queuing
 *              8 entry methods for itself at priority -100: the counter
 *              without a priority must run before them, the one at priority
 *              -1000 before them, and the one at priority 100 (a CkDataMsg
 *              action) after them.
 *   owners     each group branch, each nodegroup branch (on the PE that runs
 *              its constructor, whose action runs there and re-arms, and whose
 *              destroy runs on any PE of the node) and the main chare own a
 *              region an array element writes, round after round.
 *
 * Must abort (run alone, 2 PEs in one process): ng_wrong_pe, a nodegroup's
 * owner call on another PE of its node than the one that created the region;
 * ng_origin, a target made for a nodegroup.
 */
#include "region_sdag.decl.h"
#include <cstring>
#include <string>
#include <vector>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ int nElems;
/*readonly*/ int nRounds;

enum Mode { EARLY, THREADED, PRIORITY, OWNERS, NMODES, NG_WRONG_PE = NMODES, NG_ORIGIN, NALL };
static const char* modeNames[NALL] = {"early", "threaded", "priority", "owners", "ng_wrong_pe", "ng_origin"};

static const size_t B = 2000;
static const int nFillers = 8;
enum Slot { SLOT_GROUP = 1, SLOT_NG = 2, SLOT_MAIN = 3 };

static inline unsigned char pat(int owner, int origin, int round, size_t k) {
  return (unsigned char)(owner * 131 + origin * 17 + round * 7 + k * 3 + 1);
}
static void fill(char* p, size_t n, int owner, int origin, int round) {
  for (size_t k = 0; k < n; k++) p[k] = (char)pat(owner, origin, round, k);
}
static void check(const char* p, size_t n, int owner, int origin, int round, const char* what) {
  for (size_t k = 0; k < n; k++)
    if ((unsigned char)p[k] != pat(owner, origin, round, k))
      CkAbort("region_sdag: %s: owner %d, origin %d, round %d: byte %zu is %d, expected %d\n", what, owner, origin,
              round, k, (unsigned char)p[k], pat(owner, origin, round, k));
}
// The round a counter's action carries, checked against the reference number.
static int roundOf(CkDataMsg* m, const char* what) {
  uint32_t r;
  if (m->getLength() != (int)sizeof(r)) CkAbort("region_sdag: %s: action message of %d bytes\n", what, m->getLength());
  memcpy(&r, m->getData(), sizeof(r));
  if ((int)CkGetRefNum(m) != (int)(unsigned short)r)
    CkAbort("region_sdag: %s: round %u, reference number %d\n", what, r, (int)CkGetRefNum(m));
  return (int)r;
}
static inline int wrap(int i) { return ((i % nElems) + nElems) % nElems; }
static inline int partner(int i) { return wrap(i + nElems / 2); }
// owner numbers in the byte pattern, and the array element that is each one's origin
static inline int groupOwner(int pe) { return nElems + pe; }
static inline int ngOwner(int node) { return nElems + CkNumPes() + node; }
static inline int mainOwner() { return nElems + CkNumPes() + CkNumNodes(); }
static inline int groupOrigin(int pe) { return pe % nElems; }
static inline int ngOrigin(int node) { return wrap(nElems - 1 - node); }
static inline int mainOrigin() { return CkNumPes() % nElems; }

class Main : public CBase_Main {
  std::vector<int> modes;
  size_t next = 0;
  int cur = -1, phase = 0, events = 0, expected = 0, destroys = 0, round = 0;
  bool tearing = false;
  CProxy_Blk blocks;
  CProxy_G groups;
  CProxy_NG ngs;
  std::vector<char> buf;
  CkRegion reg;
  CkCounter ctr;

public:
  Main(CkArgMsg* m) {
    nRounds = 5;
    nElems = CkNumPes() * 2 < 8 ? 8 : CkNumPes() * 2;
    std::string which = "all";
    for (int i = 1; i < m->argc; i++) {
      if (!strcmp(m->argv[i], "-r") && i + 1 < m->argc) nRounds = atoi(m->argv[++i]);
      else which = m->argv[i];
    }
    for (int k = 0; k < NALL; k++)
      if ((which == "all" && k < NMODES) || which == modeNames[k]) modes.push_back(k);
    if (modes.empty()) CkAbort("region_sdag: unknown mode %s\n", which.c_str());
    delete m;
    mainProxy = thisProxy;
    CkPrintf("region_sdag: %d elements, %d rounds, %d PEs\n", nElems, nRounds, CkNumPes());
    runNext();
  }
  void runNext() {
    if (next == modes.size()) {
      CkPrintf("region_sdag: all modes passed\n");
      CkExit();
      return;
    }
    cur = modes[next++];
    phase = events = 0;
    tearing = false;
    expected = cur == OWNERS ? CkNumPes() + CkNumNodes() + 1 : cur == NG_WRONG_PE ? 1 : nElems;
    blocks = CProxy_Blk::ckNew(cur, nElems);
    if (cur == OWNERS) {
      groups = CProxy_G::ckNew(blocks);
      ngs = CProxy_NG::ckNew(cur, blocks);
      // the main chare owns a region written by mainOrigin()
      buf.assign(B, 0);
      round = 0;
      reg = CkRegion(buf.data(), B);
      reg.addPiece(0, B);
      ctr = CkCounter(1, CkCallback(CkIndex_Main::act(NULL), thishandle));
      blocks[mainOrigin()].takeTarget(SLOT_MAIN, mainOwner(), reg.target(0, ctr, blocks[mainOrigin()]));
    } else if (cur == NG_WRONG_PE) {
      ngs = CProxy_NG::ckNew(cur, blocks);
    } else if (cur == PRIORITY) {
      blocks.start();
    }
  }
  void act(CkDataMsg* m) {
    const int r = roundOf(m, "main action");
    delete m;
    if (r != ++round) CkAbort("region_sdag: main chare: round %d, expected %d\n", r, round);
    check(buf.data(), B, mainOwner(), mainOrigin(), r, "main chare owner");
    if (r < nRounds) {
      ctr.rearm(1);
      blocks[mainOrigin()].ownerAck(SLOT_MAIN, r);
    } else {
      event();
    }
  }
  void destroyed() {
    if (++destroys == 2) event();
  }
  void event() {
    if (++events < expected) return;
    events = 0;
    CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }
  void quiet() {
    if (phase++ == 0) {
      tearing = true;
      expected = nElems + (cur == OWNERS ? CkNumPes() + CkNumNodes() + 1 : 0);
      blocks.teardown();
      if (cur == OWNERS) {
        groups.teardown();
        ngs.teardown();
        destroys = 0;
        CkCallback cb(CkIndex_Main::destroyed(), thishandle);
        reg.destroy(cb);
        ctr.destroy(cb);
      }
      return;
    }
    CkPrintf("region_sdag: %s passed\n", modeNames[cur]);
    runNext();
  }
};

// owners: the branch on PE g owns a region written by groupOrigin(g)
class G : public CBase_G {
  CProxy_Blk blocks;
  std::vector<char> buf;
  CkRegion reg;
  CkCounter ctr;
  int round = 0, destroys = 0;

public:
  G(CProxy_Blk b) : blocks(b), buf(B, 0) {
    const int g = CkMyPe();
    reg = CkRegion(buf.data(), B);
    reg.addPiece(0, B);
    ctr = CkCounter(1, CkCallback(CkIndex_G::act(NULL), thisProxy[g]));
    blocks[groupOrigin(g)].takeTarget(SLOT_GROUP, groupOwner(g), reg.target(0, ctr, blocks[groupOrigin(g)]));
  }
  void act(CkDataMsg* m) {
    const int g = CkMyPe(), r = roundOf(m, "group action");
    delete m;
    if (r != ++round) CkAbort("region_sdag: group branch %d: round %d, expected %d\n", g, r, round);
    check(buf.data(), B, groupOwner(g), groupOrigin(g), r, "group owner");
    if (r < nRounds) {
      ctr.rearm(1);
      blocks[groupOrigin(g)].ownerAck(SLOT_GROUP, r);
    } else {
      mainProxy.event();
    }
  }
  void teardown() {
    CkCallback cb(CkIndex_G::destroyed(), thisProxy[CkMyPe()]);
    reg.destroy(cb);
    ctr.destroy(cb);
  }
  void destroyed() {
    if (++destroys == 2) mainProxy.event();
  }
};

// owners: the branch of node n owns a region, on the PE that ran this
// constructor, written by ngOrigin(n). Its action runs on that PE, where it
// re-arms; its destroy may be called on any PE of the node.
class NG : public CBase_NG {
  int mode, ownerPe;
  CProxy_Blk blocks;
  std::vector<char> buf;
  CkRegion reg;
  CkCounter ctr;
  int round = 0, destroys = 0;

public:
  NG(int mode_, CProxy_Blk b) : mode(mode_), ownerPe(CkMyPe()), blocks(b), buf(B, 0) {
    const int n = CkMyNode();
    reg = CkRegion(buf.data(), B);
    if (mode == NG_WRONG_PE) {
      thisProxy[n].wrongPe();
      return;
    }
    reg.addPiece(0, B);
    ctr = CkCounter(1, CkCallback(CkIndex_NG::act(NULL), thisProxy[n]));
    blocks[ngOrigin(n)].takeTarget(SLOT_NG, ngOwner(n), reg.target(0, ctr, blocks[ngOrigin(n)]));
  }
  void act(CkDataMsg* m) {
    const int n = CkMyNode(), r = roundOf(m, "nodegroup action");
    delete m;
    if (r != ++round) CkAbort("region_sdag: nodegroup branch %d: round %d, expected %d\n", n, r, round);
    check(buf.data(), B, ngOwner(n), ngOrigin(n), r, "nodegroup owner");
    if (CkMyPe() != ownerPe) CkAbort("region_sdag: nodegroup action on PE %d, owner PE %d\n", CkMyPe(), ownerPe);
    if (r < nRounds) {
      ctr.rearm(1);
      blocks[ngOrigin(n)].ownerAck(SLOT_NG, r);
    } else {
      mainProxy.event();
    }
  }
  void teardown() {
    if (CkMyNodeSize() > 1 && CkMyPe() == ownerPe) {  // destroy from another PE of the node
      thisProxy[CkMyNode()].teardown();
      return;
    }
    CkCallback cb(CkIndex_NG::destroyed(), thisProxy[CkMyNode()]);
    reg.destroy(cb);
    ctr.destroy(cb);
  }
  void destroyed() {
    if (++destroys == 2) mainProxy.event();
  }
  // ng_wrong_pe: an owner call on another PE of the node aborts
  void wrongPe() {
    if (CkMyPe() == ownerPe) {
      thisProxy[CkMyNode()].wrongPe();
      return;
    }
    reg.addPiece(0, B);
    CkAbort("region_sdag: ng_wrong_pe: the owner call on PE %d did not abort\n", CkMyPe());
  }
};

class Blk : public CBase_Blk {
  Blk_SDAG_CODE
  int mode, me, k = 0, targets = 0, actions = 0, fillers = 0, destroys = 0, destroysExpected = 0;
  int ranDefault = -1, ranHigh = -1, ranLow = -1;
  std::vector<char> buf;
  std::vector<std::vector<char>> srcs;
  CkRegion reg;
  CkCounter ctr, cLow, cHigh;
  std::vector<CkTarget> tgt;
  std::vector<int> owners;

  CkCallback cbOf(int ep) const { return CkCallback(ep, thisProxy[thisIndex]); }
  void put(int slot, int round, size_t offset = 0) {
    srcs[slot].resize(B);
    fill(srcs[slot].data(), B, owners[slot], me, round);
    CkPut(tgt[slot], srcs[slot].data(), B, CkPutOpts().offset(offset));
  }
  void priorityDone() {
    if (ranDefault < 0 || ranHigh < 0 || ranLow < 0) return;
    if (ranDefault != 0 || ranHigh != 0 || ranLow != nFillers)
      CkAbort("region_sdag: element %d: fillers run before the actions: default %d (expected 0), priority -1000 "
              "%d (expected 0), priority 100 %d (expected %d)\n",
              me, ranDefault, ranHigh, ranLow, nFillers);
    mainProxy.event();
  }

public:
  Blk(int mode_) : mode(mode_), me(thisIndex) {
    const int i = me;
    tgt.resize(nRounds + 4);
    srcs.resize(nRounds + 4);
    owners.assign(nRounds + 4, -1);
    switch (mode) {
      case EARLY:
        // piece r - 1 takes round r
        buf.assign(nRounds * B, 0);
        reg = CkRegion(buf.data(), nRounds * B);
        for (int r = 0; r < nRounds; r++) reg.addPiece(r * B, B);
        ctr = CkCounter(1, cbOf(CkIndex_Blk::act(NULL)));
        for (int r = 0; r < nRounds; r++) thisProxy[partner(i)].takeTarget(r, i, reg.target(r, ctr, thisProxy[partner(i)]));
        break;
      case THREADED:
        buf.assign(B, 0);
        reg = CkRegion(buf.data(), B);
        reg.addPiece(0, B);
        ctr = CkCounter(1, cbOf(CkIndex_Blk::tact(NULL)));
        thisProxy[partner(i)].takeTarget(0, i, reg.target(0, ctr, thisProxy[partner(i)]));
        break;
      case PRIORITY: {
        buf.assign(3 * B, 0);
        reg = CkRegion(buf.data(), 3 * B);
        for (int p = 0; p < 3; p++) reg.addPiece(p * B, B);
        CkEntryOptions low, high;
        low.setPriority(100);
        high.setPriority(-1000);
        ctr = CkCounter(1, cbOf(CkIndex_Blk::actDefault(NULL)));
        cLow = CkCounter(1, cbOf(CkIndex_Blk::actLow(NULL)), 0, &low);
        cHigh = CkCounter(1, cbOf(CkIndex_Blk::actHigh()), 0, &high);
        tgt[0] = reg.target(0, ctr, thisProxy[i]);
        tgt[1] = reg.target(1, cLow, thisProxy[i]);
        tgt[2] = reg.target(2, cHigh, thisProxy[i]);
        owners[0] = owners[1] = owners[2] = i;
        break;
      }
      case NG_ORIGIN:
        if (i == 0) {
          buf.assign(B, 0);
          reg = CkRegion(buf.data(), B);
          reg.addPiece(0, B);
          CProxy_NG ngs;
          reg.target(0, ngs[0]);  // aborts
        }
        break;
    }
  }

  // origin side
  void takeTarget(int slot, int owner, CkTarget t) {
    tgt[slot] = t;
    owners[slot] = owner;
    targets++;
    if (mode == EARLY && targets == nRounds) {
      put(0, 1);
      thisProxy[owner].fired(1);
    } else if (mode == THREADED || mode == OWNERS) {
      put(slot, 1);
    }
  }
  void next(int round) {
    put(round - 1, round);
    thisProxy[owners[round - 1]].fired(round);
  }
  void ack(int round) { put(0, round + 1); }
  void ownerAck(int slot, int round) { put(slot, round + 1); }

  // early: the owner re-arms once round r has fired (a put from another process
  // may signal after the message saying it was issued), and starts the SDAG
  // loop once every round has
  void fired(int round) {
    if ((int)ctr.round() < round) {
      thisProxy[me].fired(round);
      return;
    }
    if (round < nRounds) {
      ctr.rearm(1);
      thisProxy[partner(me)].next(round + 1);
    } else {
      thisProxy[me].consume();
    }
  }
  void consumeRound(CkDataMsg* m) {
    const int r = roundOf(m, "early action");
    delete m;
    if (r != k) CkAbort("region_sdag: element %d: SDAG matched round %d as %d\n", me, r, k);
    check(buf.data() + (r - 1) * B, B, me, partner(me), r, "early");
    actions++;
  }

  // threaded: yields, then reads the round and re-arms
  void tact(CkDataMsg* m) {
    const int r = roundOf(m, "threaded action");
    delete m;
    CthYield();
    if (r != ++actions) CkAbort("region_sdag: element %d: threaded round %d, expected %d\n", me, r, actions);
    check(buf.data(), B, me, partner(me), r, "threaded");
    if (r < nRounds) {
      ctr.rearm(1);
      thisProxy[partner(me)].ack(r);
    } else {
      mainProxy.event();
    }
  }

  // priority
  void start() {
    if (mode != PRIORITY) return;
    CkEntryOptions opts;
    opts.setPriority(-100);
    for (int f = 0; f < nFillers; f++) thisProxy[me].filler(&opts);
    put(0, 1);
    put(1, 1, 0);
    put(2, 1, 0);
  }
  void filler() { fillers++; }
  void actDefault(CkDataMsg* m) {
    roundOf(m, "default action");
    delete m;
    check(buf.data(), B, me, me, 1, "priority piece 0");
    ranDefault = fillers;
    priorityDone();
  }
  void actLow(CkDataMsg* m) {
    roundOf(m, "priority 100 action");
    delete m;
    check(buf.data() + B, B, me, me, 1, "priority piece 1");
    ranLow = fillers;
    priorityDone();
  }
  void actHigh() {
    check(buf.data() + 2 * B, B, me, me, 1, "priority piece 2");
    ranHigh = fillers;
    priorityDone();
  }

  void teardown() {
    CkCallback cb = cbOf(CkIndex_Blk::destroyed());
    destroys = destroysExpected = 0;
    if (reg.valid()) reg.destroy(cb), destroysExpected++;
    for (CkCounter* c : {&ctr, &cLow, &cHigh})
      if (c->valid()) c->destroy(cb), destroysExpected++;
    if (destroysExpected == 0) mainProxy.event();
  }
  void destroyed() {
    if (++destroys == destroysExpected) mainProxy.event();
  }
};

#include "region_sdag.def.h"
