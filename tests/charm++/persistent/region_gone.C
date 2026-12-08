/* region_gone: origin elements deleted while owners hold regions for them.
 * Owners Own[0] and Own[1] are on PE 0; the origins X = Org[0] and Y = Org[1]
 * on PE (PEs / 2), in the other process when there are two. Each mode ends with
 * quiescence after the last destroy.
 *
 * Usage: region_gone [mode|all] [-regdelay ms]
 *
 *   ctor_param      X and Y get their targets as constructor parameters
 *                   (inserted by the owner); X puts in its constructor, Y never
 *                   uses its target. A group and a chare are constructed with a
 *                   target too. The origins are deleted, then the owner
 *                   destroys.
 *   shared          X and Y write pieces of one region; X is deleted; quiescence
 *                   must complete (the region is still live, and Y attached);
 *                   then the owner destroys.
 *   coupled1        Own[0]'s region R1 is written by X and Y, its region R1b by X
 *                   only; X is deleted; R1b is destroyed, and R1 only after R1b's
 *                   callback.
 *   coupled_t       the same with R1b owned by Own[1], and with no quiescence:
 *                   1 s after X's deletion Own[1] destroys, then Own[0].
 *   split_gone      X puts 64 KB through one target into Own[0]'s region and holds
 *                   a second target into it, unused; it stays busy 0.4 s and is
 *                   deleted; the owner destroys from a 0.2 s timer. With
 *                   -regdelay ms (the value given to +region_test_registration_delay)
 *                   and X in another process, the destroy's callback must come no
 *                   sooner than that delay after the targets were sent.
 *   migrate_discard X receives a target and drops it, migrates, and is deleted;
 *                   then the owner destroys.
 *
 * A run given +region_test_registration_delay in a build that does not parse it
 * is skipped.
 */
#include "region_gone.decl.h"
#include <cstring>
#include <string>
#include <vector>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ int regDelayMs;

enum Mode { CTOR_PARAM, SHARED, COUPLED1, COUPLED_T, SPLIT_GONE, MIGRATE_DISCARD, NMODES };
static const char* modeNames[NMODES] = {"ctor_param", "shared", "coupled1", "coupled_t", "split_gone",
                                        "migrate_discard"};
static const size_t B = 4096;
static const size_t BIG = 64 * 1024;
static inline int originPe() { return (CkNumPes() / 2) % CkNumPes(); }

static inline unsigned char pat(int owner, int origin, size_t k) {
  return (unsigned char)(owner * 131 + origin * 17 + k * 3 + 1);
}
static void fill(char* p, size_t n, int owner, int origin) {
  for (size_t k = 0; k < n; k++) p[k] = (char)pat(owner, origin, k);
}
static void check(const char* p, size_t n, int owner, int origin, const char* what) {
  for (size_t k = 0; k < n; k++)
    if ((unsigned char)p[k] != pat(owner, origin, k))
      CkAbort("region_gone: %s: owner %d, origin %d: byte %zu is %d, expected %d\n", what, owner, origin, k,
              (unsigned char)p[k], pat(owner, origin, k));
}

static void timerFn(void*, double) { mainProxy.timer(); }

class Main : public CBase_Main {
  std::vector<int> modes;
  size_t next = 0;
  int cur = -1, step = 0, events = 0, expected = 0;
  CProxy_Own own;
  CProxy_Org org;

  void qd() { CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy)); }
  void expect(int n) {
    events = 0;
    expected = n;
  }

public:
  Main(CkArgMsg* m) {
    regDelayMs = 0;
    std::string which = "all";
    for (int i = 1; i < m->argc; i++) {
      if (!strcmp(m->argv[i], "+region_test_registration_delay")) {
        CkPrintf("region_gone: +region_test_registration_delay is not in this build; skipping\n");
        CkExit();
        return;
      }
      if (!strcmp(m->argv[i], "-regdelay") && i + 1 < m->argc) regDelayMs = atoi(m->argv[++i]);
      else which = m->argv[i];
    }
    for (int k = 0; k < NMODES; k++)
      if (which == "all" || which == modeNames[k]) modes.push_back(k);
    if (modes.empty()) CkAbort("region_gone: unknown mode %s\n", which.c_str());
    delete m;
    mainProxy = thisProxy;
    CkPrintf("region_gone: %d PEs, origins on PE %d\n", CkNumPes(), originPe());
    runNext();
  }
  void runNext() {
    if (next == modes.size()) {
      CkPrintf("region_gone: all modes passed\n");
      CkExit();
      return;
    }
    cur = modes[next++];
    step = 0;
    expect(cur == COUPLED1 || cur == COUPLED_T ? 2 : 1);
    own = CProxy_Own::ckNew();
    own[0].insert(0);
    own[1].insert(0);
    own.doneInserting();
    org = CProxy_Org::ckNew();
    if (cur != CTOR_PARAM) {  // there the owner inserts them, with their targets
      org[0].insert(originPe());
      org[1].insert(originPe());
      org.doneInserting();
    }
    own[0].setup(cur, org);
    if (cur == COUPLED_T) own[1].setup(cur, org);
  }
  void event() {
    if (++events < expected) return;
    advance();
  }
  void quiet() { advance(); }
  void timer() { advance(); }
  void advance() {
    const int s = step++;
    if (s == 0) {  // setup done
      if (cur == COUPLED_T) {
        org[0].kill();
        CcdCallFnAfter(timerFn, nullptr, 1000.0);  // no quiescence: the destroys follow
      } else {
        qd();
      }
      return;
    }
    switch (cur) {
      case CTOR_PARAM:
      case SHARED:
      case COUPLED1:
        if (s == 1) {
          if (cur == CTOR_PARAM) org.ckDestroy();
          else org[0].kill();
          qd();  // shared: must complete with the region live and Y attached
        } else if (s == 2) {
          expect(1);
          own[0].destroyOne(cur == COUPLED1 ? 2 : 0);
        } else if (s == 3) {
          qd();
        } else {
          finish();
        }
        break;
      case COUPLED_T:
        if (s == 1) {
          expect(1);
          own[1].destroyOne(2);
        } else if (s == 2) {
          qd();
        } else {
          finish();
        }
        break;
      case SPLIT_GONE:
        if (s == 1) qd();
        else finish();
        break;
      case MIGRATE_DISCARD:
        if (s == 1) {
          org[0].migrate();
          qd();
        } else if (s == 2) {
          org[0].kill();
          qd();
        } else if (s == 3) {
          expect(1);
          own[0].destroyOne(0);
        } else if (s == 4) {
          qd();
        } else {
          finish();
        }
        break;
    }
  }
  void finish() {
    CkPrintf("region_gone: %s passed\n", modeNames[cur]);
    runNext();
  }
};

// ctor_param: constructed with a target made for the main chare, which they
// only keep (not their own: neither is registered while unconstructed)
class TGroup : public CBase_TGroup {
  CkTarget t;

public:
  TGroup(CkTarget t_) : t(t_) {}
};
class TChare : public CBase_TChare {
  CkTarget t;

public:
  TChare(CkTarget t_) : t(t_) {}
};

class Org : public CBase_Org {
  CkTarget tgt[2];
  std::vector<char> src[2];

  void put(int slot, int owner, size_t bytes) {
    src[slot].resize(bytes);
    fill(src[slot].data(), bytes, owner, thisIndex);
    CkPut(tgt[slot], src[slot].data(), bytes);
  }

public:
  Org() {}
  // ctor_param: the target arrives with the construction
  Org(int owner, CkTarget t, int use) {
    tgt[0] = t;
    if (use) put(0, owner, B);
  }
  Org(CkMigrateMessage*) {}
  void pup(PUP::er& p) {
    p | tgt[0];
    p | tgt[1];
  }
  void takeTarget(int owner, int slot, CkTarget t) {
    tgt[slot] = t;
    put(slot, owner, B);
  }
  void takeDiscard(CkTarget) { mainProxy.event(); }
  // split_gone: one put, a second target unused, then deleted while the owner destroys
  void takeBoth(int owner, CkTarget t0, CkTarget t1) {
    tgt[0] = t0;
    tgt[1] = t1;
    put(0, owner, BIG);
    const double t = CkWallTimer();
    while (CkWallTimer() - t < 0.4) {
    }
    ckDestroy();
  }
  void migrate() { migrateMe((CkMyPe() + 1) % CkNumPes()); }
  void kill() { ckDestroy(); }
};

static void lateFn(void* arg, double) {
  auto* p = static_cast<CProxyElement_Own*>(arg);
  p->late();
  delete p;
}

class Own : public CBase_Own {
  int mode = 0, destroys[3] = {0, 0, 0}, expectedDestroys[3] = {0, 0, 0};
  std::vector<char> buf, bufB;
  CkRegion reg, regB;
  CkCounter ctr, ctrB;
  double tSent = 0;

  CkCallback cbOf(int ep) const { return CkCallback(ep, thisProxy[thisIndex]); }
  void region(CkRegion& r, std::vector<char>& b, int pieces, size_t bytes) {
    b.assign(pieces * bytes, 0);
    r = CkRegion(b.data(), pieces * bytes);
    for (int k = 0; k < pieces; k++) r.addPiece(k * bytes, bytes);
  }
  // a callback carries no parameters: one entry method per pair
  void destroyPair(CkRegion& r, CkCounter& c, int which) {
    const int ep = which == 0 ? CkIndex_Own::destroyed0() : which == 1 ? CkIndex_Own::destroyed1()
                                                                       : CkIndex_Own::destroyed2();
    CkCallback cb(ep, thisProxy[thisIndex]);
    expectedDestroys[which] = 0;
    if (r.valid()) r.destroy(cb), expectedDestroys[which]++;
    if (c.valid()) c.destroy(cb), expectedDestroys[which]++;
  }

public:
  Own() {}
  void setup(int mode_, CProxy_Org org) {
    mode = mode_;
    const int me = thisIndex;
    switch (mode) {
      case CTOR_PARAM: {
        region(reg, buf, 2, B);
        ctr = CkCounter(1, cbOf(CkIndex_Own::action(NULL)));
        org[0].insert(me, reg.target(0, ctr, org[0]), 1, originPe());
        org[1].insert(me, reg.target(1, ctr, org[1]), 0, originPe());
        org.doneInserting();
        CkTarget forMain = reg.target(1, mainProxy);
        CProxy_TGroup::ckNew(forMain);
        CProxy_TChare::ckNew(forMain, originPe());
        break;
      }
      case SHARED:
        region(reg, buf, 2, B);
        ctr = CkCounter(2, cbOf(CkIndex_Own::action(NULL)));
        org[0].takeTarget(me, 0, reg.target(0, ctr, org[0]));
        org[1].takeTarget(me, 0, reg.target(1, ctr, org[1]));
        break;
      case COUPLED1:
        region(reg, buf, 2, B);
        ctr = CkCounter(2, cbOf(CkIndex_Own::action(NULL)));
        region(regB, bufB, 1, B);
        ctrB = CkCounter(1, cbOf(CkIndex_Own::actionB(NULL)));
        org[0].takeTarget(me, 0, reg.target(0, ctr, org[0]));
        org[1].takeTarget(me, 0, reg.target(1, ctr, org[1]));
        org[0].takeTarget(me, 1, regB.target(0, ctrB, org[0]));
        break;
      case COUPLED_T:
        if (me == 0) {
          region(reg, buf, 2, B);
          ctr = CkCounter(2, cbOf(CkIndex_Own::action(NULL)));
          org[0].takeTarget(me, 0, reg.target(0, ctr, org[0]));
          org[1].takeTarget(me, 0, reg.target(1, ctr, org[1]));
        } else {
          region(reg, buf, 1, B);
          ctr = CkCounter(1, cbOf(CkIndex_Own::action(NULL)));
          org[0].takeTarget(me, 1, reg.target(0, ctr, org[0]));
        }
        break;
      case SPLIT_GONE: {
        region(reg, buf, 2, BIG);
        CkTarget t0 = reg.target(0, org[0]);
        CkTarget t1 = reg.target(1, org[0]);  // made later: a larger issue number
        tSent = CkWallTimer();
        org[0].takeBoth(me, t0, t1);
        CcdCallFnAfter(lateFn, new CProxyElement_Own(thisProxy[thisIndex]), 200.0);
        break;
      }
      case MIGRATE_DISCARD:
        region(reg, buf, 1, B);
        org[0].takeDiscard(reg.target(0, org[0]));
        break;
    }
  }
  void action(CkDataMsg* m) {
    delete m;
    mainProxy.event();
  }
  void actionB(CkDataMsg* m) {
    delete m;
    mainProxy.event();
  }
  void late() { destroyPair(reg, ctr, 0); }
  // 0: everything; 1: reg and ctr; 2: coupled1's R1b, or coupled_t's Own[1]
  void destroyOne(int which) {
    if (which == 2 && mode == COUPLED1) destroyPair(regB, ctrB, 2);
    else destroyPair(reg, ctr, which);
  }
  void destroyed0() { destroyed(0); }
  void destroyed1() { destroyed(1); }
  void destroyed2() { destroyed(2); }
  void destroyed(int which) {
    if (++destroys[which] < expectedDestroys[which]) return;
    switch (mode) {
      case COUPLED1:
        if (which == 2) destroyOne(1);  // R1 only after R1b's callback
        else mainProxy.event();
        break;
      case COUPLED_T:
        if (thisIndex == 1) thisProxy[0].destroyOne(1);
        else mainProxy.event();
        break;
      case SPLIT_GONE: {
        check(buf.data(), BIG, thisIndex, 0, "split_gone");
        const double waited = CkWallTimer() - tSent;
        if (regDelayMs > 0 && CkNodeOf(originPe()) != CkMyNode() && waited < 0.9 * regDelayMs / 1000.0)
          CkAbort("region_gone: split_gone: the destroy completed %.3f s after the targets were sent, before the "
                  "origin process's registration (held %d ms) could be accounted for\n",
                  waited, regDelayMs);
        mainProxy.event();
        break;
      }
      default:
        mainProxy.event();
    }
  }
};

#include "region_gone.def.h"
