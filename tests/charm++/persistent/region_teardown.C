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
 *              target; the origin's first use of the new target. The
 *              element's pup calls reg.reopen(buf) on every unpack, as the
 *              manual's example does: on the destroyed (empty) region it
 *              must do nothing (justmigrated and resync migrate with an
 *              empty region too).
 *   uncounted  each origin puts into its partner's region without a counter,
 *              four puts of 2 MB, and sends an ordinary "issued" message;
 *              the owner destroys at once, and its callback finds every byte.
 *   unused     an origin that never uses its targets (a piece and a
 *              counter-only target) is detached.
 *   deleted_owner   even elements own a region written by the next element
 *              and by themselves, and are deleted after the round's action,
 *              with the region and counter live.
 *   destroy_deleted  as deleted_owner, but after the round's action each owner
 *              calls destroy(cb) on its region and counter, cb to the main
 *              chare, and deletes itself at once (ckDestroy from the action):
 *              its detach of its own target must not be a message, which
 *              would find it deleted and abort.
 *   deleted_origin  even elements own a region written by the next element;
 *              after the round each destroys its region and counter, and
 *              once both callbacks have come deletes that element, which no
 *              longer holds a live target (deleting it before would abort).
 *   array_destroyed the origins are a second array, destroyed whole
 *              (CProxy_CkArray) after the round with the owners' regions
 *              live; then the owners destroy, and their callbacks must come:
 *              no reply comes from the destroyed origins.
 *   midround   a counter of 2 gets one contribution and is destroyed with its
 *              region: the round never fires.
 *   gets       each origin reads its partner's region with CkGet and sends
 *              "issued"; the owner destroys at once and overwrites its buffer
 *              in the destroy's callback; the origin's data must be intact.
 *   shared     six regions share one counter of 6; the action destroys the six
 *              regions and the counter.
 *   justmigrated    element 0 migrates and sets up its region in
 *              ckJustMigrated, where the location manager is the running
 *              object; the region is the element's.
 *   resync     every element destroys its region after a round, calls AtSync,
 *              and sets up again in ResumeFromSync (with a balancer, called by
 *              the sync barrier after the migrations).
 *   array_destroyed_live  each element owns a region and counter written by its
 *              partner; after the round the array is destroyed whole with the
 *              regions live. On the last PE each element's destructor takes
 *              50 ms, so its detaches reach PEs where the array is gone.
 *              Quiescence must follow (a 30 s timer aborts otherwise).
 *   dtor_whole, dtor_later  as array_destroyed, but the owners' array goes:
 *              destroyed whole, or each element with ckDestroyLater; each
 *              element's destructor calls destroy(cb) on its region and
 *              counter, with cb to the main chare.
 *
 *   reinsert   element 1 uses element 0's target; element 0 destroys its
 *              region and counter, and from their callbacks has element 1
 *              deleted and inserted again at the same index, on another PE
 *              (with two PEs or more); the new element 1 asks element 0 for a
 *              target of a new region and counter, puts once, and element 0
 *              destroys them: the detach must reach the new element, not
 *              abort as one for the deleted element would.
 *
 * A counter named in .local (the elements below nElems/2 are owners, each of a
 * region of 8 MB and a counter of 1 whose action checks every byte; element
 * partner(i) is owner i's origin, and puts 8 MB into the region with
 * .local(&sent), sent a counter of its own; with two processes the put is in
 * flight when CkPut returns):
 *
 *   local_destroy  sent.destroy(cb) right after CkPut; cb overwrites the put's
 *              source, which must be free by then.
 *   local_assign   sent = CkCounter(1) right after CkPut (a move assignment
 *              over the counter).
 *   local_dtor     sent is a variable of the entry method, destroyed as it
 *              returns.
 *
 *   The destroy of sent must wait for the put's completion, which writes to
 *   it (without the wait a completion after the destroy writes to freed
 *   memory). Each prints how many destroys waited (the runtime's
 *   per-PE count); with -require_held, a run of two processes or more where
 *   none did aborts. Mode "local" runs these three.
 *
 * Must abort (run alone, 2 PEs or more): migrate_resumed, element 0 sets up a
 * region of its own memory in ckJustMigrated, then calls migrateMe with it
 * live, outside a load-balancing step; about_migrate, element 0 makes a region
 * in ckAboutToMigrate of a migrateMe, which cannot migrate with it. Under
 * +region_messages (make test-messages, cell P3) both pass: the region
 * migrates with element 0, which checks its bytes (migrate_resumed: the
 * partner's put) at the new PE and destroys it.
 *
 * With +region_test_completion_delay or +region_test_registration_delay in a
 * build that does not have them (one without error checking), the run is
 * skipped.
 */
#include "region_teardown.decl.h"
#include "ckpersistent-impl.h"  // CkPersistentMigrationCountsHere
#include <cstring>
#include <string>
#include <vector>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ int nElems;

enum Mode { REUSE, UNCOUNTED, NOTUSED, DELETED_OWNER, DELETED_ORIGIN, ARRAY_DESTROYED, MIDROUND, GETS, SHARED,
            JUSTMIGRATED, RESYNC, ARRAY_DESTROYED_LIVE, DTOR_WHOLE, DTOR_LATER, REINSERT,
            LOCAL_DESTROY, LOCAL_ASSIGN, LOCAL_DTOR, DESTROY_DELETED, NMODES,
            MIGRATE_RESUMED = NMODES, ABOUT_MIGRATE, NALL, REINSERTED = NALL };
static const char* modeNames[NALL] = {"reuse",          "uncounted",       "unused",       "deleted_owner",
                                      "deleted_origin", "array_destroyed", "midround",     "gets",
                                      "shared",         "justmigrated",    "resync",
                                      "array_destroyed_live", "dtor_whole", "dtor_later",
                                      "reinsert",       "local_destroy",   "local_assign", "local_dtor",
                                      "destroy_deleted", "migrate_resumed", "about_migrate"};
static inline bool localMode(int m) { return m >= LOCAL_DESTROY && m <= LOCAL_DTOR; }
static inline bool dtorMode(int m) { return m == DTOR_WHOLE || m == DTOR_LATER; }
static inline bool originArrayMode(int m) { return m == ARRAY_DESTROYED || dtorMode(m); }

// array_destroyed_live: a hang after the array's destroy becomes a failure
static bool liveRunning = false;
static void liveWatchdog(void*, double) {
  if (liveRunning)
    CkAbort("region_teardown: array_destroyed_live: no quiescence 30 s after the start (a detach to a destroyed "
            "array?)\n");
}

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
  int held = 0, heldReports = 0;  // the local modes: destroys that waited for .local completions
  bool requireHeld = false;
  enum { NEXT, TEARDOWN, SYNC, DTOR } onQuiet = NEXT;
  CProxy_Block blocks;
  CProxy_Origin origins;

public:
  Main(CkArgMsg* m) {
    nElems = CkNumPes() * 2 < 8 ? 8 : CkNumPes() * 2;
    std::string which = m->argc > 1 ? m->argv[1] : "all";
    for (int i = 1; i < m->argc; i++)
      if (!strcmp(m->argv[i], "-require_held")) requireHeld = true;
    if (which == "-require_held") which = m->argc > 2 ? m->argv[2] : "all";
    for (int i = 1; i < m->argc; i++)
      if (!strcmp(m->argv[i], "+region_test_completion_delay") ||
          !strcmp(m->argv[i], "+region_test_registration_delay")) {
        CkPrintf("region_teardown: %s is not in this build; skipping\n", m->argv[i]);
        CkExit();
        return;
      }
    for (int k = 0; k < NALL; k++)
      if ((which == "all" && k < NMODES) || (which == "local" && localMode(k)) || which == modeNames[k])
        modes.push_back(k);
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
    held = heldReports = 0;
    switch (cur) {
      case REUSE:
      case JUSTMIGRATED:
      case REINSERT:
      case MIGRATE_RESUMED:
      case ABOUT_MIGRATE: expected = 1; break;
      case DELETED_OWNER:
      case DELETED_ORIGIN: expected = nElems / 2; break;
      case GETS: expected = 2 * nElems; break;
      default: expected = nElems;
    }
    origins = CProxy_Origin();
    if (originArrayMode(cur)) origins = CProxy_Origin::ckNew(nElems);
    if (cur == ARRAY_DESTROYED_LIVE) {
      liveRunning = true;
      CcdCallFnAfter(liveWatchdog, nullptr, 30000.0);
    }
    if (cur == REINSERT) {
      // element 1 is deleted and inserted again
      blocks = CProxy_Block::ckNew();
      blocks[0].insert(cur, origins, 0);
      blocks[1].insert(cur, origins, 1 % CkNumPes());
      blocks.doneInserting();
    } else {
      blocks = CProxy_Block::ckNew(cur, origins, nElems);
    }
  }
  void event() {
    if (++events < expected) return;
    events = 0;
    if (phase++ == 0) {
      switch (cur) {
        case ARRAY_DESTROYED:
          // the array manager itself, not a broadcast deleting each element,
          // with the owners' regions and counters live
          CProxy_CkArray(origins.ckGetArrayID()).ckDestroy();
          onQuiet = TEARDOWN;
          break;
        case RESYNC:
          onQuiet = SYNC;  // nothing in flight: every element may migrate
          break;
        case ARRAY_DESTROYED_LIVE:
          // the array manager itself, with every region and counter live
          CProxy_CkArray(blocks.ckGetArrayID()).ckDestroy();
          onQuiet = NEXT;
          break;
        case DTOR_WHOLE:
        case DTOR_LATER:
          onQuiet = DTOR;
          break;
        case LOCAL_DESTROY:
        case LOCAL_ASSIGN:
        case LOCAL_DTOR:
          onQuiet = TEARDOWN;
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
      case SYNC: blocks.doSync(); break;
      case DTOR:
        // the destructors' destroys call event, two per element
        expected = 2 * nElems;
        if (cur == DTOR_WHOLE) CProxy_CkArray(blocks.ckGetArrayID()).ckDestroy();
        else blocks.destroyLater();
        break;
      case NEXT:
        if (cur == ARRAY_DESTROYED_LIVE) liveRunning = false;
        if (localMode(cur)) {
          CkPrintf("region_teardown: %s: %d of %d destroys of a .local counter waited for its completions\n",
                   modeNames[cur], held, heldReports);
          // in one process a put completes in CkPut, so no destroy waits there
          if (requireHeld && held == 0 && CkNumNodes() > 1)
            CkAbort("region_teardown: %s: no destroy of a .local counter waited (-require_held)\n", modeNames[cur]);
        }
        CkPrintf("region_teardown: %s passed\n", modeNames[cur]);
        runNext();
        break;
    }
  }
  void heldReport(int h) {
    held += h;
    heldReports++;
  }
};

// array_destroyed, migrated: element i is the origin of owner i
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
  int localDone = 0;  // the local modes, origin side
  CProxy_Origin origins;
  std::vector<char> buf, dst;
  std::vector<std::vector<char>> srcs;
  CkRegion reg;
  std::vector<CkRegion> regs;
  CkCounter ctr;
  CkCounter sent;  // the local modes: the origin's .local counter
  std::vector<CkTarget> tgt;
  std::vector<int> owners;

  CkCallback cbOf(int ep) const { return CkCallback(ep, thisProxy[thisIndex]); }
  // the local modes: an 8 MB put whose source completes on sent; the counter
  // destroys that waited for .local completions on this PE, since `before`
  uint64_t heldHere() const { return CkPersistentMigrationCountsHere().localHeld; }
  void putLocal(int owner, CkCounter* c) {
    srcs[0].resize(BIG);
    fill(srcs[0].data(), BIG, owner, me, 1);
    CkPut(tgt[0], srcs[0].data(), BIG, CkPutOpts().local(c));
  }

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
    if (sent.valid()) sent.destroy(cb), destroysExpected++;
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
      case DESTROY_DELETED:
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
      case DTOR_WHOLE:
      case DTOR_LATER:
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
      case ARRAY_DESTROYED_LIVE:
        phase = 1;
        setupForPartner();
        break;
      case REINSERT:
        phase = 1;
        if (i == 0) {
          piecesRegion(1, B);
          ctr = CkCounter(1, cbOf(CkIndex_Block::action(NULL)));
          thisProxy[1].takeTarget(1, 0, reg.target(0, ctr, thisProxy[1]));
        }
        break;
      case REINSERTED:  // the new element 1 asks element 0 for a target
        thisProxy[0].wantTarget();
        break;
      case ABOUT_MIGRATE:
        if (i == 0) thisProxy[0].go();
        break;
      case LOCAL_DESTROY:
      case LOCAL_ASSIGN:
      case LOCAL_DTOR:
        if (i < nElems / 2) {
          piecesRegion(1, BIG);
          ctr = CkCounter(1, cbOf(CkIndex_Block::action(NULL)));
          thisProxy[partner(i)].takeTarget(0, i, reg.target(0, ctr, thisProxy[partner(i)]));
        }
        break;
    }
  }
  Block(CkMigrateMessage*) {}
  ~Block() {
    if (mode == ARRAY_DESTROYED_LIVE && CkNumPes() > 1 && CkMyPe() == CkNumPes() - 1) {
      // this PE's part of the array goes 50 ms per element after the others':
      // its elements' detaches reach PEs where the array is gone
      const double t0 = CkWallTimer();
      while (CkWallTimer() - t0 < 0.05) {
      }
    }
    if (!dtorMode(mode)) return;
    // owner calls in the destructor, which the array's ckDestroy or
    // ckDestroyLater's handler runs
    CkCallback cb(CkIndex_Main::event(), mainProxy);
    reg.destroy(cb);
    ctr.destroy(cb);
  }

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
    p | sent;
    p | localDone;
    p | tgt;
    p | owners;
    if (p.isUnpacking()) reg.reopen(buf.data());  // unconditionally: a no-op on an empty region
  }

  void ckAboutToMigrate() {
    ArrayElement::ckAboutToMigrate();
    if (mode == ABOUT_MIGRATE) piecesRegion(1, B);  // the pack then aborts
  }
  void ckJustMigrated() {
    ArrayElement::ckJustMigrated();
    if (mode == REUSE) thisProxy[thisIndex].phase2();
    // +region_messages: the region of migrate_resumed and about_migrate came along
    if ((mode == MIGRATE_RESUMED && phase == 2) || mode == ABOUT_MIGRATE) {
      if (!reg.valid()) CkAbort("region_teardown: %s: the region did not migrate\n", modeNames[mode]);
      if (mode == MIGRATE_RESUMED) check(buf.data(), B, me, partner(me), 1, modeNames[mode]);
      destroyAll();
      return;
    }
    if (mode == JUSTMIGRATED || mode == MIGRATE_RESUMED) setupForPartner();
  }
  void phase2() {
    if (mode == MIGRATE_RESUMED) {
      phase = 2;
      migrateMe((CkMyPe() + 1) % CkNumPes());  // aborts: its region is live (but under +region_messages)
    } else {
      setupReuse();
    }
  }
  void doSync() { AtSync(); }
  void destroyLater() { ckDestroyLater(); }
  // reinsert: element 1, its targets detached, is deleted and inserted again
  // at its index on another PE
  void cycle() {
    CProxy_Block p = thisProxy;
    CProxy_Origin o = origins;
    const int pe = (CkMyPe() + 1) % CkNumPes();
    ckDestroy();
    p[1].insert((int)REINSERTED, o, pe);
  }
  // reinsert: a new region and counter for the new element 1
  void wantTarget() {
    phase = 2;
    piecesRegion(1, B);
    ctr = CkCounter(1, cbOf(CkIndex_Block::action(NULL)));
    thisProxy[1].takeTarget(2, 0, reg.target(0, ctr, thisProxy[1]));
  }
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
      case ARRAY_DESTROYED_LIVE:
      case REINSERT:
      case REINSERTED:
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
      case DESTROY_DELETED:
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
      case LOCAL_DESTROY: {
        sent = CkCounter(1);
        putLocal(owner, &sent);
        const uint64_t before = heldHere();
        sent.destroy(cbOf(CkIndex_Block::localDestroyed()));  // in flight with two processes
        mainProxy.heldReport((int)(heldHere() - before));
        break;
      }
      case LOCAL_ASSIGN: {
        sent = CkCounter(1);
        putLocal(owner, &sent);
        const uint64_t before = heldHere();
        sent = CkCounter(1);  // the first counter's teardown starts here
        mainProxy.heldReport((int)(heldHere() - before));
        mainProxy.event();
        break;
      }
      case LOCAL_DTOR: {
        uint64_t before;
        {
          CkCounter local(1);
          putLocal(owner, &local);
          before = heldHere();
        }  // ~CkCounter
        mainProxy.heldReport((int)(heldHere() - before));
        mainProxy.event();
        break;
      }
    }
  }
  // local_destroy: the destroy of sent completes after the put's completion,
  // so the source is free
  void localDestroyed() {
    memset(srcs[0].data(), 0xee, srcs[0].size());
    localDone++;
    mainProxy.event();
  }
  void go() {
    if (mode == ABOUT_MIGRATE) {
      if (CkNumPes() > 1) migrateMe((CkMyPe() + 1) % CkNumPes());
      else mainProxy.event();  // nothing to migrate to
      return;
    }
    if (CkNumPes() > 1) migrateMe((CkMyPe() + 1) % CkNumPes());
    else setupForPartner();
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
    const int round = 1;  // reinsert: phase 2 has a new counter
    if (CkGetRefNum(m) != round)
      CkAbort("region_teardown: element %d: action of round %d, expected %d\n", i, (int)CkGetRefNum(m), round);
    delete m;
    switch (mode) {
      case REINSERT:
        check(buf.data(), B, 0, 1, phase, "reinsert");
        destroyAll();  // phase 1: then element 1 is deleted (destroyed)
        break;
      case REUSE:
      case JUSTMIGRATED:
      case RESYNC:
        check(buf.data(), B, i, partner(i), phase, modeNames[mode]);
        destroyAll();
        break;
      case ARRAY_DESTROYED_LIVE:
        check(buf.data(), B, i, partner(i), phase, modeNames[mode]);
        mainProxy.event();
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
      case DESTROY_DELETED: {
        check(buf.data(), B, i, i + 1, 1, "destroy_deleted piece 0");
        check(buf.data() + B, B, i, i, 1, "destroy_deleted piece 1");
        CkCallback cb(CkIndex_Main::event(), mainProxy);
        reg.destroy(cb);
        ctr.destroy(cb);
        ckDestroy();  // deletes this element now: nothing of it after this line
        return;
      }
      case DELETED_ORIGIN:
        check(buf.data(), B, i, i + 1, 1, "deleted origin");
        destroyAll();  // then the origin is deleted (destroyed)
        break;
      case ARRAY_DESTROYED:
      case DTOR_WHOLE:
      case DTOR_LATER:
        check(buf.data(), B, i, originArrayId(i), 1, modeNames[mode]);
        mainProxy.event();
        break;
      case SHARED:
        for (int k = 0; k < 6; k++) check(buf.data() + k * B, B, i, wrap(i + k + 1), 1, "shared");
        destroyAll();  // after the action started, for the last round of every region
        break;
      case LOCAL_DESTROY:
      case LOCAL_ASSIGN:
      case LOCAL_DTOR:
        check(buf.data(), BIG, i, partner(i), 1, modeNames[mode]);
        mainProxy.event();
        break;
      default:
        CkAbort("region_teardown: element %d: an action in mode %s\n", i, modeNames[mode]);
    }
  }
  void teardown() {
    if (localMode(mode) && me >= nElems / 2) {
      if (mode == LOCAL_DESTROY && localDone != 1)
        CkAbort("region_teardown: local_destroy: origin %d: the destroy's callback ran %d times\n", me, localDone);
      if (mode == LOCAL_DESTROY || mode == LOCAL_DTOR) {
        mainProxy.event();  // nothing left to destroy
        return;
      }
    }
    destroyAll();
  }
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
      case REINSERT:
        if (phase == 1) {
          thisProxy[1].cycle();  // its target's region and counter are destroyed
          return;
        }
        break;
      case DELETED_ORIGIN:
        thisProxy[me + 1].ckDestroy();  // after both destroy callbacks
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
