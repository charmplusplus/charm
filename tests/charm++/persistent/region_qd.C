/* region_qd: quiescence detection with regions and counters. nElems =
 * max(8, 2 * PEs); the partner of element i is (i + nElems/2) % nElems, in the
 * other process when there are two. In each mode quiescence is started while
 * something is under way, and when it fires each element checks that it has
 * completed. Each mode ends with the teardown and quiescence again.
 *
 * Usage: region_qd [mode|all]
 *
 *   inflight   each element's counter of 2 is written by both neighbors;
 *              quiescence starts as soon as the round's puts are issued: every
 *              round's action must have run when it fires.
 *   partial    the same, but one neighbor puts at once and the other 0.3 s
 *              later, from a timer that quiescence does not see: the partly
 *              filled round keeps quiescence from completing until it fires.
 *   uncounted  each partner puts 2 MB into an element's region without a
 *              counter; quiescence starts once the puts are issued: every byte
 *              must have landed when it fires.
 *   pending    after a round, the origins are kept busy while the owners
 *              destroy and quiescence starts: it must wait for the detach
 *              replies, so every destroy's callback has run when it fires.
 *   ctrfirst   each element destroys its counter while the region it counts
 *              is live (the destroy waits for the region's) and quiescence
 *              starts; the region is destroyed from a timer 0.3 s later, which
 *              quiescence does not see: only the destroy's own count keeps
 *              quiescence from completing before both callbacks.
 *
 * partial checks that contributions are counted (the hook), ctrfirst the
 * destroy's count. inflight, uncounted and pending check the same counts
 * where transfers and replies take time (a real network); on one machine
 * they land before quiescence could complete anyway. Quiescence after a
 * counter destroyed in a partly filled round is checked by region_teardown
 * midround.
 */
#include "region_qd.decl.h"
#include <cstring>
#include <string>
#include <vector>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ int nElems;

enum Mode { INFLIGHT, PARTIAL, UNCOUNTED, PENDING, CTRFIRST, NMODES };
static const char* modeNames[NMODES] = {"inflight", "partial", "uncounted", "pending", "ctrfirst"};

static const size_t B = 3000;
static const size_t BIG = 2 * 1024 * 1024;

static inline unsigned char pat(int owner, int origin, int round, size_t k) {
  return (unsigned char)(owner * 131 + origin * 17 + round * 7 + k * 3 + 1);
}
static void fill(char* p, size_t n, int owner, int origin, int round) {
  for (size_t k = 0; k < n; k++) p[k] = (char)pat(owner, origin, round, k);
}
static void check(const char* p, size_t n, int owner, int origin, int round, const char* what) {
  for (size_t k = 0; k < n; k++)
    if ((unsigned char)p[k] != pat(owner, origin, round, k))
      CkAbort("region_qd: %s: owner %d, origin %d, round %d: byte %zu is %d, expected %d\n", what, owner, origin,
              round, k, (unsigned char)p[k], pat(owner, origin, round, k));
}
static inline int wrap(int i) { return ((i % nElems) + nElems) % nElems; }
static inline int partner(int i) { return wrap(i + nElems / 2); }

class Main : public CBase_Main {
  std::vector<int> modes;
  size_t next = 0;
  int cur = -1, step = 0, events = 0;
  CProxy_Q qs;

  void startQD() { CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy)); }

public:
  Main(CkArgMsg* m) {
    nElems = CkNumPes() * 2 < 8 ? 8 : CkNumPes() * 2;
    std::string which = m->argc > 1 ? m->argv[1] : "all";
    for (int k = 0; k < NMODES; k++)
      if (which == "all" || which == modeNames[k]) modes.push_back(k);
    if (modes.empty()) CkAbort("region_qd: unknown mode %s\n", which.c_str());
    delete m;
    mainProxy = thisProxy;
    CkPrintf("region_qd: %d elements, %d PEs\n", nElems, CkNumPes());
    runNext();
  }
  void runNext() {
    if (next == modes.size()) {
      CkPrintf("region_qd: all modes passed\n");
      CkExit();
      return;
    }
    cur = modes[next++];
    step = events = 0;
    qs = CProxy_Q::ckNew(cur, nElems);
  }
  // every element reports once per step: its targets held, its round, its check
  void event() {
    if (++events < nElems) return;
    events = 0;
    advance();
  }
  void quiet() { advance(); }
  void advance() {
    switch (step++) {
      case 0:  // setup reported
        if (cur == INFLIGHT || cur == PARTIAL || cur == CTRFIRST) qs.go();  // and quiescence at once
        startQD();
        break;
      case 1:  // quiescence
        if (cur == PENDING) {
          qs.busy();
          qs.destroyNow();
          startQD();
          step = 11;
        } else {
          qs.check();
        }
        break;
      case 11:  // pending: quiescence with the destroys
        qs.check();
        step = 2;
        break;
      case 2:  // checks and teardowns reported
        startQD();
        break;
      default:
        CkPrintf("region_qd: %s passed\n", modeNames[cur]);
        runNext();
    }
  }
};

class Q : public CBase_Q {
  int mode, me, targets = 0, actions = 0, destroys = 0, destroysExpected = 0;
  std::vector<char> buf;
  std::vector<std::vector<char>> srcs;
  CkRegion reg;
  CkCounter ctr;
  std::vector<CkTarget> tgt;
  std::vector<int> owners;

  CkCallback cbOf(int ep) const { return CkCallback(ep, thisProxy[thisIndex]); }
  void put(int slot, size_t bytes) {
    srcs[slot].resize(bytes);
    fill(srcs[slot].data(), bytes, owners[slot], me, 1);
    CkPut(tgt[slot], srcs[slot].data(), bytes);
  }
  void destroyAll() {
    CkCallback cb = cbOf(CkIndex_Q::destroyed());
    destroys = destroysExpected = 0;
    if (reg.valid()) reg.destroy(cb), destroysExpected++;
    if (ctr.valid()) ctr.destroy(cb), destroysExpected++;
  }

public:
  Q(int mode_) : mode(mode_), me(thisIndex), srcs(2), tgt(2), owners(2, -1) {
    const int i = me;
    switch (mode) {
      case INFLIGHT:
      case PARTIAL:
        // piece 0 from the right neighbor (its slot 0), piece 1 from the left (its slot 1)
        buf.assign(2 * B, 0);
        reg = CkRegion(buf.data(), 2 * B);
        reg.addPiece(0, B);
        reg.addPiece(B, B);
        ctr = CkCounter(2, cbOf(CkIndex_Q::action(NULL)));
        thisProxy[wrap(i + 1)].takeTarget(0, i, reg.target(0, ctr, thisProxy[wrap(i + 1)]));
        thisProxy[wrap(i - 1)].takeTarget(1, i, reg.target(1, ctr, thisProxy[wrap(i - 1)]));
        break;
      case UNCOUNTED:
        buf.assign(BIG, 0);
        reg = CkRegion(buf.data(), BIG);
        reg.addPiece(0, BIG);
        thisProxy[partner(i)].takeTarget(0, i, reg.target(0, thisProxy[partner(i)]));
        break;
      case PENDING:
        buf.assign(B, 0);
        reg = CkRegion(buf.data(), B);
        reg.addPiece(0, B);
        ctr = CkCounter(1, cbOf(CkIndex_Q::action(NULL)));
        thisProxy[partner(i)].takeTarget(0, i, reg.target(0, ctr, thisProxy[partner(i)]));
        break;
      case CTRFIRST:
        // a target pairs the counter with the region
        buf.assign(B, 0);
        reg = CkRegion(buf.data(), B);
        reg.addPiece(0, B);
        ctr = CkCounter(1, cbOf(CkIndex_Q::action(NULL)));
        tgt[0] = reg.target(0, ctr, thisProxy[i]);
        mainProxy.event();
        break;
    }
  }

  void takeTarget(int slot, int owner, CkTarget t) {
    tgt[slot] = t;
    owners[slot] = owner;
    targets++;
    switch (mode) {
      case INFLIGHT:
      case PARTIAL:
        if (targets == 2) mainProxy.event();
        break;
      case UNCOUNTED:
        put(0, BIG);
        mainProxy.event();  // issued; quiescence starts once every origin has
        break;
      case PENDING:
        put(0, B);
        break;
    }
  }
  static void timerFn(void* arg, double) {
    auto* p = static_cast<CProxyElement_Q*>(arg);
    p->putLate();
    delete p;
  }
  void go() {
    if (mode == CTRFIRST) {
      destroys = 0;
      destroysExpected = 2;
      ctr.destroy(cbOf(CkIndex_Q::destroyed()));
      CcdCallFnAfter(timerFn, new CProxyElement_Q(thisProxy[thisIndex]), 300.0);
      return;
    }
    put(0, B);
    if (mode == INFLIGHT) put(1, B);
    else CcdCallFnAfter(timerFn, new CProxyElement_Q(thisProxy[thisIndex]), 300.0);
  }
  void putLate() {
    if (mode == CTRFIRST) reg.destroy(cbOf(CkIndex_Q::destroyed()));
    else put(1, B);
  }
  void action(CkDataMsg* m) {
    const int i = me;
    actions++;
    delete m;
    if (mode == PENDING) {
      ::check(buf.data(), B, i, partner(i), 1, "pending");
      mainProxy.event();
    } else {
      ::check(buf.data(), B, i, wrap(i + 1), 1, "piece 0");
      ::check(buf.data() + B, B, i, wrap(i - 1), 1, "piece 1");
    }
  }
  // pending: the origin's PE stays busy while its owner's destroy waits for it
  void busy() {
    const double t0 = CkWallTimer();
    while (CkWallTimer() - t0 < 0.2) {
    }
  }
  void destroyNow() { destroyAll(); }
  void check() {
    switch (mode) {
      case INFLIGHT:
      case PARTIAL:
        if (actions != 1)
          CkAbort("region_qd: element %d, %s: quiescence with %d actions run, expected 1\n", me, modeNames[mode],
                  actions);
        destroyAll();
        break;
      case UNCOUNTED:
        ::check(buf.data(), BIG, me, partner(me), 1, "uncounted at quiescence");
        destroyAll();
        break;
      case PENDING:
      case CTRFIRST:
        if (destroysExpected == 0 || destroys != destroysExpected)
          CkAbort("region_qd: element %d: quiescence with %d of %d destroys complete\n", me, destroys,
                  destroysExpected);
        mainProxy.event();
        break;
    }
  }
  void destroyed() {
    if (++destroys == destroysExpected && mode != PENDING && mode != CTRFIRST) mainProxy.event();
  }
};

#include "region_qd.def.h"
