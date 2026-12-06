/* region_bound: bound arrays. Own and Part are bound (one location record per
 * index); Own[0] and Part[0] start on PE 0, Org[0] on the last PE. Needs 2 PEs
 * or more (it skips otherwise). Each mode ends with quiescence; a timer aborts
 * a mode not finished after 30 s.
 *
 * Usage: region_bound [mode|all]
 *
 *   bound_kill        Own[0] owns a region and counter written by Org[0]. The
 *                     last PE is kept busy for 1 s, so the detach that Own[0]'s
 *                     deletion sends waits there; Own[0] is deleted with its
 *                     region and counter live, then Part[0], which owns
 *                     nothing, migrates to the last PE and must arrive.
 *   bound_carry       a group branch on PE 0 makes a target for Own[0] and one
 *                     for Part[0]; both drop it (registered when it arrived);
 *                     the pair migrates, both are deleted, quiescence, then the
 *                     group destroys: it must not wait for them.
 *   bound_carry_used  the same, but both keep the target and put once after
 *                     the migration (the group's counter of 2 fires).
 */
#include "region_bound.decl.h"
#include <cstring>
#include <string>
#include <vector>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_Spin spins;

enum Mode { BOUND_KILL, BOUND_CARRY, BOUND_CARRY_USED, NMODES };
static const char* modeNames[NMODES] = {"bound_kill", "bound_carry", "bound_carry_used"};
static const size_t B = 4096;

static void busy(double s) {
  const double t0 = CkWallTimer();
  while (CkWallTimer() - t0 < s) {
  }
}
static int running = -1, generation = 0;  // on PE 0: the mode, for the timer
static void watchdog(void* gen, double) {
  if ((int)(intptr_t)gen == generation)
    CkAbort("region_bound: %s not finished after 30 s (a migration, destroy or quiescence never completed)\n",
            modeNames[running]);
}
static inline unsigned char pat(int who, size_t k) { return (unsigned char)(who * 37 + k * 3 + 1); }
static void fill(std::vector<char>& v, int who) {
  v.resize(B);
  for (size_t k = 0; k < B; k++) v[k] = (char)pat(who, k);
}
static void check(const char* p, int who, const char* what) {
  for (size_t k = 0; k < B; k++)
    if ((unsigned char)p[k] != pat(who, k))
      CkAbort("region_bound: %s: byte %zu is %d, expected %d\n", what, k, (unsigned char)p[k], pat(who, k));
}
static inline int lastPe() { return CkNumPes() - 1; }

class Spin : public CBase_Spin {
public:
  Spin() {}
  void spin(double s) { busy(s); }
};

class Org : public CBase_Org {
  CkTarget tgt;
  std::vector<char> src;

public:
  Org() {}
  Org(CkMigrateMessage*) {}
  void takeTarget(CkTarget t) {
    tgt = t;
    fill(src, 3);
    CkPut(tgt, src.data(), B);
  }
};

class Part : public CBase_Part {
  CkTarget tgt;
  std::vector<char> src;

public:
  Part() {}
  Part(CkMigrateMessage*) {}
  void pup(PUP::er& p) {
    p | tgt;
    p | src;
  }
  void takeTarget(CkTarget t, int keep) {
    if (keep) tgt = t;
    mainProxy.got();
  }
  void put() {
    fill(src, 2);
    CkPut(tgt, src.data(), B);
  }
  void move(int pe) { migrateMe(pe); }
  void ckJustMigrated() {
    ArrayElement::ckJustMigrated();
    mainProxy.arrived(CkMyPe());
  }
  void kill() { ckDestroy(); }
};

class Own : public CBase_Own {
  std::vector<char> buf, src;
  CkRegion reg;
  CkCounter ctr;
  CkTarget tgt;

public:
  Own() {}
  Own(CkMigrateMessage*) {}
  void pup(PUP::er& p) {
    p | buf;
    p | src;
    p | reg;
    p | ctr;
    p | tgt;
  }
  // owner (bound_kill)
  void setup(CProxy_Org org) {
    buf.assign(B, 0);
    reg = CkRegion(buf.data(), B);
    reg.addPiece(0, B);
    ctr = CkCounter(1, CkCallback(CkIndex_Own::action(NULL), thisProxy[thisIndex]));
    org[0].takeTarget(reg.target(0, ctr, org[0]));
  }
  void action(CkDataMsg* m) {
    delete m;
    check(buf.data(), 3, "Own[0]'s region");
    mainProxy.roundDone();
  }
  void kill() { ckDestroy(); }
  // origin (bound_carry)
  void takeTarget(CkTarget t, int keep) {
    if (keep) tgt = t;
    mainProxy.got();
  }
  void put() {
    fill(src, 1);
    CkPut(tgt, src.data(), B);
  }
};

class GO : public CBase_GO {
  std::vector<char> buf;
  CkRegion reg;
  CkCounter ctr;
  int destroys = 0;

public:
  GO() : buf(2 * B, 0) {}
  void setup(CProxy_Own own, CProxy_Part part, int keep) {
    reg = CkRegion(buf.data(), 2 * B);
    reg.addPiece(0, B);
    reg.addPiece(B, B);
    ctr = CkCounter(2, CkCallback(CkIndex_GO::action(NULL), thisProxy[CkMyPe()]));
    own[0].takeTarget(reg.target(0, ctr, own[0]), keep);
    part[0].takeTarget(reg.target(1, ctr, part[0]), keep);
  }
  void action(CkDataMsg* m) {
    delete m;
    check(buf.data(), 1, "the group's piece 0 (Own[0])");
    check(buf.data() + B, 2, "the group's piece 1 (Part[0])");
    mainProxy.roundDone();
  }
  void teardown() {
    CkCallback cb(CkIndex_GO::destroyed(), thisProxy[CkMyPe()]);
    destroys = 0;
    reg.destroy(cb);
    ctr.destroy(cb);
  }
  void destroyed() {
    if (++destroys == 2) mainProxy.allDestroyed();
  }
};

class Main : public CBase_Main {
  std::vector<int> modes;
  size_t next = 0;
  int cur = -1, events = 0, stage = 0;
  CProxy_Own own;
  CProxy_Part part;
  CProxy_Org org;
  CProxy_GO go;

  void qd(int s) {
    stage = s;
    CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }

public:
  Main(CkArgMsg* m) {
    std::string which = m->argc > 1 ? m->argv[1] : "all";
    for (int k = 0; k < NMODES; k++)
      if (which == "all" || which == modeNames[k]) modes.push_back(k);
    if (modes.empty()) CkAbort("region_bound: unknown mode %s\n", which.c_str());
    delete m;
    mainProxy = thisProxy;
    if (CkNumPes() < 2) {
      CkPrintf("region_bound: needs 2 PEs; skipping\n");
      CkExit();
      return;
    }
    spins = CProxy_Spin::ckNew();
    go = CProxy_GO::ckNew();
    CkPrintf("region_bound: %d PEs, %d processes\n", CkNumPes(), CkNumNodes());
    runNext();
  }
  void runNext() {
    if (next == modes.size()) {
      CkPrintf("region_bound: all modes passed\n");
      CkExit();
      return;
    }
    cur = running = modes[next++];
    events = stage = 0;
    CcdCallFnAfter(watchdog, (void*)(intptr_t)++generation, 30000.0);
    CkArrayOptions ao;
    ao.setBounds(1);
    own = CProxy_Own::ckNew(ao);
    CkArrayOptions bo;
    bo.setBounds(1);
    bo.bindTo(own);
    part = CProxy_Part::ckNew(bo);
    own[0].insert(0);
    part[0].insert(0);
    own.doneInserting();
    part.doneInserting();
    if (cur == BOUND_KILL) {
      org = CProxy_Org::ckNew();
      org[0].insert(lastPe());
      org.doneInserting();
      own[0].setup(org);
    } else {
      go[0].setup(own, part, cur == BOUND_CARRY_USED);
    }
  }
  void roundDone() {
    switch (cur) {
      case BOUND_KILL:
        spins[lastPe()].spin(1.0);  // Org[0]'s reply to the detach waits
        busy(0.05);
        own[0].kill();           // with its region and counter live
        part[0].move(lastPe());  // owns nothing
        break;
      case BOUND_CARRY_USED:
        own[0].kill();
        part[0].kill();
        qd(1);
        break;
      default:
        CkAbort("region_bound: roundDone in %s\n", modeNames[cur]);
    }
  }
  void got() {
    if (++events == 2) part[0].move(lastPe());  // the bound pair migrates
  }
  void arrived(int pe) {
    if (pe != lastPe()) CkAbort("region_bound: Part[0] on PE %d, expected %d\n", pe, lastPe());
    switch (cur) {
      case BOUND_KILL:
        qd(2);
        break;
      case BOUND_CARRY:
        own[0].kill();
        part[0].kill();
        qd(1);
        break;
      case BOUND_CARRY_USED:
        own[0].put();
        part[0].put();
        break;
    }
  }
  void allDestroyed() { qd(2); }
  void quiet() {
    if (stage == 1) {
      go[0].teardown();
      return;
    }
    CkPrintf("region_bound: %s passed\n", modeNames[cur]);
    runNext();
  }
};

#include "region_bound.def.h"
