/* region_teardown: destroy(cb) and quiescence in the cases where the destroy
 * has something to wait for. nElems = max(8, 2 * PEs) elements; the partner
 * of element i is (i + nElems/2) % nElems, in the other process when there
 * are two. Every mode ends with quiescence after its teardown, which cannot
 * complete while a destroy or a detach callback is pending, so it checks that
 * quiescence balances.
 *
 * Usage: region_teardown [mode|all]
 *
 *   reuse      element 0 destroys its region and counter, migrates, and sets
 *              up again for the same origin, which keeps its copy of the old
 *              target; the origin's first use of the new target.
 *   uncounted  each origin puts into its partner's region without a counter,
 *              four puts of 2 MB, and sends an ordinary "issued" message;
 *              the owner destroys at once, and its callback finds every byte.
 *   unused     an origin that never uses its targets (a piece and a
 *              counter-only target) is detached.
 *   deleted_owner   even elements own a region written by the next element
 *              and by themselves, and are deleted after the round's action,
 *              with the region and counter live.
 *   deleted_origin  even elements own a region written by the next element,
 *              which is deleted after the round; then the owners destroy.
 *   array_destroyed the origins are a second array, destroyed whole after
 *              the round; then the owners destroy.
 *   midround   a counter of 2 gets one contribution and is destroyed with its
 *              region: the round never fires.
 *   gets       each origin reads its partner's region with CkGet and sends
 *              "issued"; the owner destroys at once and overwrites its buffer
 *              in the destroy's callback; the origin's data must be intact.
 *   shared     six regions share one counter of 6; the action destroys the six
 *              regions and the counter.
 *   qd         quiescence is started right after a round's puts are issued;
 *              when it fires, every round's action must have run.
 *   justmigrated    element 0 migrates and sets up its region in
 *              ckJustMigrated, where the location manager is the running
 *              object; the region is the element's.
 *   resync     every element destroys its region after a round, calls AtSync,
 *              and sets up again in ResumeFromSync (with a balancer, called by
 *              the sync barrier after the migrations).
 *
 * migrate_resumed must abort (run alone, 2 PEs or more): element 0 sets up a
 * region in ckJustMigrated, then migrates again with it live.
 */
#include "region_teardown.decl.h"
#include <cstring>
#include <string>
#include <vector>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ int nElems;

enum Mode { REUSE, UNCOUNTED, NOTUSED, DELETED_OWNER, DELETED_ORIGIN, ARRAY_DESTROYED, MIDROUND, GETS, SHARED,
            QD, JUSTMIGRATED, RESYNC, NMODES, MIGRATE_RESUMED = NMODES, NALL };
static const char* modeNames[NALL] = {"reuse",          "uncounted",       "unused",       "deleted_owner",
                                      "deleted_origin", "array_destroyed", "midround",     "gets",
                                      "shared",         "qd",              "justmigrated", "resync",
                                      "migrate_resumed"};

static const size_t B = 3000;
static const size_t BIG = 8 * 1024 * 1024;

static inline unsigned char pat(int owner, int origin, int round, size_t k) {
  return (unsigned char)(owner * 131 + origin * 17 + round * 7 + k * 3 + 1);
}
static void fill(char* p, size_t n, int owner, int origin, int round) {
  for (size_t k = 0; k < n; k++) p[k] = (char)pat(owner, origin, round, k);
}
static void check(const char* p, size_t n, int owner, int origin, int round, const char* what) {
  for (size_t k = 0; k < n; k++)
    if ((unsigned char)p[k] != pat(owner, origin, round, k))
      CkAbort("region_teardown: %s: owner %d, origin %d, round %d: byte %zu is %d, expected %d\n", what, owner,
              origin, round, k, (unsigned char)p[k], pat(owner, origin, round, k));
}
static inline int wrap(int i) { return ((i % nElems) + nElems) % nElems; }
static inline int partner(int i) { return wrap(i + nElems / 2); }
static inline int originArrayId(int i) { return nElems + i; }  // in the byte pattern

class Main : public CBase_Main {
  std::vector<int> modes;
  size_t next = 0;
  int cur = -1, phase = 0, events = 0, expected = 0;
  enum { NEXT, TEARDOWN, CHECK, SYNC } onQuiet = NEXT;
  CProxy_Block blocks;
  CProxy_Origin origins;

public:
  Main(CkArgMsg* m) {
    nElems = CkNumPes() * 2 < 8 ? 8 : CkNumPes() * 2;
    std::string which = m->argc > 1 ? m->argv[1] : "all";
    for (int k = 0; k < NALL; k++)
      if ((which == "all" && k < NMODES) || which == modeNames[k]) modes.push_back(k);
    if (modes.empty()) CkAbort("region_teardown: unknown mode %s\n", which.c_str());
    delete m;
    mainProxy = thisProxy;
    CkPrintf("region_teardown: %d elements, %d PEs\n", nElems, CkNumPes());
    runNext();
  }
  void runNext() {
    if (next == modes.size()) {
      CkPrintf("region_teardown: all modes passed\n");
      CkExit();
      return;
    }
    cur = modes[next++];
    phase = events = 0;
    switch (cur) {
      case REUSE:
      case JUSTMIGRATED:
      case MIGRATE_RESUMED: expected = 1; break;
      case DELETED_OWNER:
      case DELETED_ORIGIN: expected = nElems / 2; break;
      case GETS: expected = 2 * nElems; break;
      default: expected = nElems;
    }
    origins = CProxy_Origin();
    if (cur == ARRAY_DESTROYED) origins = CProxy_Origin::ckNew(nElems);
    blocks = CProxy_Block::ckNew(cur, origins, nElems);
  }
  void event() {
    if (++events < expected) return;
    events = 0;
    if (phase++ == 0) {
      switch (cur) {
        case DELETED_ORIGIN:
          onQuiet = TEARDOWN;
          break;
        case ARRAY_DESTROYED:
          origins.ckDestroy();
          onQuiet = TEARDOWN;
          break;
        case QD:
          // every origin holds its targets: the round, and quiescence at once
          blocks.go();
          onQuiet = CHECK;
          break;
        case RESYNC:
          onQuiet = SYNC;  // nothing in flight: every element may migrate
          break;
        default:
          onQuiet = NEXT;
      }
    } else {
      onQuiet = NEXT;
    }
    CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }
  void quiet() {
    switch (onQuiet) {
      case TEARDOWN: blocks.teardown(); break;
      case CHECK: blocks.checkQuiet(); break;
      case SYNC: blocks.doSync(); break;
      case NEXT:
        CkPrintf("region_teardown: %s passed\n", modeNames[cur]);
        runNext();
        break;
    }
  }
};

// array_destroyed: element i is the origin of owner i
class Origin : public CBase_Origin {
  CkTarget tgt;
  std::vector<char> src;

public:
  Origin() {}
  Origin(CkMigrateMessage*) {}
  void takeTarget(int owner, CkTarget t) {
    tgt = t;
    src.resize(B);
    fill(src.data(), B, owner, originArrayId(thisIndex), 1);
    CkPut(tgt, src.data(), B);
  }
};

class Block : public CBase_Block {
  int mode = 0, me = 0, phase = 0, destroys = 0, destroysExpected = 0, actions = 0, targets = 0;
  CProxy_Origin origins;
  std::vector<char> buf, dst;
  std::vector<std::vector<char>> srcs;
  CkRegion reg;
  std::vector<CkRegion> regs;
  CkCounter ctr;
  std::vector<CkTarget> tgt;
  std::vector<int> owners;

  CkCallback cbOf(int ep) const { return CkCallback(ep, thisProxy[thisIndex]); }

  void piecesRegion(size_t pieces, size_t bytes) {
    buf.assign(pieces * bytes, 0);
    reg = CkRegion(buf.data(), pieces * bytes);
    for (size_t k = 0; k < pieces; k++) reg.addPiece(k * bytes, bytes);
  }
  void destroyAll() {
    CkCallback cb = cbOf(CkIndex_Block::destroyed());
    destroys = 0;
    destroysExpected = 0;
    if (reg.valid()) reg.destroy(cb), destroysExpected++;
    for (CkRegion& r : regs) r.destroy(cb), destroysExpected++;
    if (ctr.valid()) ctr.destroy(cb), destroysExpected++;
  }
  void putOnce(int slot, size_t bytes, int round) {
    srcs[slot].resize(bytes);
    fill(srcs[slot].data(), bytes, owners[slot], me, round);
    CkPut(tgt[slot], srcs[slot].data(), bytes);
  }
  // a region and counter of 1 for the partner, which puts once into it
  void setupForPartner() {
    piecesRegion(1, B);
    ctr = CkCounter(1, cbOf(CkIndex_Block::action(NULL)));
    thisProxy[partner(me)].takeTarget(phase, me, reg.target(0, ctr, thisProxy[partner(me)]));
  }
  void setupReuse() { setupForPartner(); }

public:
  Block(int mode_, CProxy_Origin origins_) : mode(mode_), me(thisIndex), origins(origins_) {
    const int i = me;
    tgt.resize(6);
    srcs.resize(6);
    owners.assign(6, -1);
    switch (mode) {
      case REUSE:
        phase = 1;
        if (i == 0) setupReuse();
        break;
      case UNCOUNTED:
        piecesRegion(1, BIG);
        thisProxy[partner(i)].takeTarget(0, i, reg.target(0, thisProxy[partner(i)]));
        break;
      case NOTUSED:
        piecesRegion(1, B);
        ctr = CkCounter(1, cbOf(CkIndex_Block::action(NULL)));
        thisProxy[partner(i)].takeTarget(0, i, reg.target(0, ctr, thisProxy[partner(i)]));
        thisProxy[partner(i)].takeTarget(1, i, ctr.target(thisProxy[partner(i)]));
        break;
      case DELETED_OWNER:
        if (i % 2 == 0) {
          piecesRegion(2, B);
          ctr = CkCounter(2, cbOf(CkIndex_Block::action(NULL)));
          thisProxy[i + 1].takeTarget(0, i, reg.target(0, ctr, thisProxy[i + 1]));
          thisProxy[i].takeTarget(1, i, reg.target(1, ctr, thisProxy[i]));
        }
        break;
      case DELETED_ORIGIN:
        if (i % 2 == 0) {
          piecesRegion(1, B);
          ctr = CkCounter(1, cbOf(CkIndex_Block::action(NULL)));
          thisProxy[i + 1].takeTarget(0, i, reg.target(0, ctr, thisProxy[i + 1]));
        }
        break;
      case ARRAY_DESTROYED:
        piecesRegion(1, B);
        ctr = CkCounter(1, cbOf(CkIndex_Block::action(NULL)));
        origins[i].takeTarget(i, reg.target(0, ctr, origins[i]));
        break;
      case MIDROUND:
        piecesRegion(2, B);
        ctr = CkCounter(2, cbOf(CkIndex_Block::action(NULL)));
        thisProxy[partner(i)].takeTarget(0, i, reg.target(0, ctr, thisProxy[partner(i)]));
        break;
      case GETS:
        piecesRegion(1, BIG);
        fill(buf.data(), BIG, i, partner(i), 1);
        thisProxy[partner(i)].takeTarget(0, i, reg.target(0, thisProxy[partner(i)]));
        break;
      case SHARED: {
        // region k is written by element i + k + 1, whose slot k it is
        buf.assign(6 * B, 0);
        ctr = CkCounter(6, cbOf(CkIndex_Block::action(NULL)));
        for (int k = 0; k < 6; k++) {
          regs.emplace_back(buf.data() + k * B, B);
          const int o = wrap(i + k + 1);
          thisProxy[o].takeTarget(k, i, regs[k].target(ctr, thisProxy[o]));
        }
        break;
      }
      case QD:
        piecesRegion(2, B);
        ctr = CkCounter(2, cbOf(CkIndex_Block::action(NULL)));
        thisProxy[wrap(i + 1)].takeTarget(0, i, reg.target(0, ctr, thisProxy[wrap(i + 1)]));
        thisProxy[wrap(i - 1)].takeTarget(1, i, reg.target(1, ctr, thisProxy[wrap(i - 1)]));
        break;
      case JUSTMIGRATED:
      case MIGRATE_RESUMED:
        phase = 1;
        if (i == 0) thisProxy[0].go();
        break;
      case RESYNC:
        usesAtSync = true;
        phase = 1;
        setupForPartner();
        break;
    }
  }
  Block(CkMigrateMessage*) {}

  void pup(PUP::er& p) {
    p | mode;
    p | me;
    p | phase;
    p | destroys;
    p | destroysExpected;
    p | actions;
    p | targets;
    p | origins;
    p | buf;
    p | dst;
    p | srcs;
    p | reg;
    p | ctr;
    p | tgt;
    p | owners;
  }

  void ckJustMigrated() {
    ArrayElement::ckJustMigrated();
    if (mode == REUSE) thisProxy[thisIndex].phase2();
    if (mode == JUSTMIGRATED || mode == MIGRATE_RESUMED) setupForPartner();
  }
  void phase2() {
    if (mode == MIGRATE_RESUMED) migrateMe((CkMyPe() + 1) % CkNumPes());  // with a live region: aborts
    else setupReuse();
  }
  void doSync() { AtSync(); }
  void ResumeFromSync() {
    if (mode != RESYNC) return;
    phase = 2;
    setupForPartner();
  }

  // origin side
  void takeTarget(int slot, int owner, CkTarget t) {
    tgt[slot] = t;
    owners[slot] = owner;
    targets++;
    switch (mode) {
      case REUSE:
      case JUSTMIGRATED:
      case MIGRATE_RESUMED:
      case RESYNC:
        // reuse, resync: the copy of the phase-1 target stays in tgt[1], Destroyed
        putOnce(slot, B, slot);
        break;
      case UNCOUNTED: {
        srcs[0].resize(BIG);
        fill(srcs[0].data(), BIG, owner, me, 1);
        for (int k = 0; k < 4; k++)
          CkPut(tgt[0], srcs[0].data() + k * (BIG / 4), BIG / 4, CkPutOpts().offset(k * (BIG / 4)));
        thisProxy[owner].issued();
        break;
      }
      case NOTUSED:
        if (targets == 2) thisProxy[owner].issued();
        break;
      case DELETED_OWNER:
      case DELETED_ORIGIN:
      case SHARED:
        putOnce(slot, B, 1);
        break;
      case MIDROUND:
        putOnce(0, B, 1);
        thisProxy[owner].issued();
        break;
      case GETS:
        dst.assign(BIG, 0);
        CkGet(dst.data(), BIG, tgt[0], CkPutOpts().done(cbOf(CkIndex_Block::getDone())));
        thisProxy[owner].issued();
        break;
      case QD:
        if (targets == 2) mainProxy.event();
        break;
    }
  }
  void go() {
    if (mode == JUSTMIGRATED || mode == MIGRATE_RESUMED) {
      if (CkNumPes() > 1) migrateMe((CkMyPe() + 1) % CkNumPes());
      else setupForPartner();
      return;
    }
    putOnce(0, B, 1);
    putOnce(1, B, 1);
  }
  void getDone() {
    check(dst.data(), BIG, owners[0], me, 1, "get");
    mainProxy.event();
  }

  // owner side
  void issued() {
    if (mode == UNCOUNTED || mode == GETS || mode == NOTUSED || mode == MIDROUND) destroyAll();
  }
  void action(CkDataMsg* m) {
    const int i = me;
    actions++;
    if (CkGetRefNum(m) != 1) CkAbort("region_teardown: element %d: action of round %d\n", i, (int)CkGetRefNum(m));
    delete m;
    switch (mode) {
      case REUSE:
      case JUSTMIGRATED:
      case RESYNC:
        check(buf.data(), B, i, partner(i), phase, modeNames[mode]);
        destroyAll();
        break;
      case MIGRATE_RESUMED:
        thisProxy[thisIndex].phase2();
        break;
      case DELETED_OWNER:
        check(buf.data(), B, i, i + 1, 1, "deleted owner piece 0");
        check(buf.data() + B, B, i, i, 1, "deleted owner piece 1");
        mainProxy.event();
        thisProxy[thisIndex].ckDestroy();  // with its region and counter live
        break;
      case DELETED_ORIGIN:
        check(buf.data(), B, i, i + 1, 1, "deleted origin");
        thisProxy[i + 1].ckDestroy();  // it holds an attachment
        mainProxy.event();
        break;
      case ARRAY_DESTROYED:
        check(buf.data(), B, i, originArrayId(i), 1, "array destroyed");
        mainProxy.event();
        break;
      case SHARED:
        for (int k = 0; k < 6; k++) check(buf.data() + k * B, B, i, wrap(i + k + 1), 1, "shared");
        destroyAll();  // after the action started, for the last round of every region
        break;
      case QD:
        check(buf.data(), B, i, wrap(i + 1), 1, "qd piece 0");
        check(buf.data() + B, B, i, wrap(i - 1), 1, "qd piece 1");
        break;
      default:
        CkAbort("region_teardown: element %d: an action in mode %s\n", i, modeNames[mode]);
    }
  }
  void checkQuiet() {
    if (actions != 1)
      CkAbort("region_teardown: element %d: quiescence with %d actions run, expected 1\n", me, actions);
    destroyAll();
  }
  void teardown() { destroyAll(); }
  void destroyed() {
    if (++destroys < destroysExpected) return;
    switch (mode) {
      case REUSE:
        if (phase == 1) {
          phase = 2;
          if (CkNumPes() > 1) migrateMe((CkMyPe() + 1) % CkNumPes());
          else thisProxy[thisIndex].phase2();
          return;
        }
        break;
      case UNCOUNTED:
        check(buf.data(), BIG, me, partner(me), 1, "uncounted");
        break;
      case NOTUSED:
      case MIDROUND:
        if (actions != 0) CkAbort("region_teardown: element %d: %d actions, expected none\n", me, actions);
        break;
      case GETS:
        memset(buf.data(), 0xee, BIG);  // the get completed before the destroy
        break;
    }
    mainProxy.event();
  }
};

#include "region_teardown.def.h"
