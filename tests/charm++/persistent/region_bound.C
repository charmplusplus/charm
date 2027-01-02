/* region_bound: bound arrays. Own and Part are bound (one location record per
 * index); Own[0] and Part[0] start on PE 0, Org[0] on the last PE. Needs 2 PEs
 * or more (it skips otherwise). Each mode ends with quiescence; a timer aborts
 * a mode not finished after 30 s.
 *
 * Usage: region_bound [mode|all] (all: the modes without a step)
 *
 *   bound_kill        Own[0] owns a region and counter written by Org[0]. The
 *                     last PE is kept busy for 1 s, so the detach that Own[0]'s
 *                     deletion sends waits there; Own[0] is deleted with its
 *                     region and counter live, then Part[0], which owns
 *                     nothing, migrates to the last PE and must arrive.
 *   bound_carry       a group branch on PE 0 makes a target for Own[0] and one
 *                     for Part[0]; both drop it (registered when it arrived);
 *                     the pair migrates, the group destroys (its detaches find
 *                     the entries that travelled with each), and once its
 *                     callbacks have come both are deleted.
 *   bound_carry_used  the same, but both keep the target and put once after
 *                     the migration (the group's counter of 2 fires), and the
 *                     group destroys after the round.
 *
 * At a load-balancing step (run with +balancer RotateLB, which moves the pair
 * from PE 0 to PE 1; Org[0] is not migratable): Own[0] owns a region of its
 * own memory and a counter of 1 written by Org[0], whose round has run.
 *   bound_step        Own[0] and Part[0] both call AtSync; the pair migrates
 *                     at the step, Own[0]'s arrival is held for Org[0]'s
 *                     acknowledgement (heldArrivals summed over PEs is 1). At
 *                     the resume Own[0] checks its region's bytes, Org[0]'s
 *                     entry has the owner's epoch 1, and a second round from
 *                     Org[0] lands at the new PE; Own[0] then destroys.
 *   bound_absent      only Own[0] calls AtSync; Part[0] does not join the
 *                     step: the migration aborts naming Part[0] (Kale's
 *                     decision Q38)
 *   bound_async       Part[0] joins with AtSync(0), then Own[0] with AtSync():
 *                     the migration aborts naming Part[0], which keeps running
 *   bound_async_rev   Own[0] joins with AtSync(), then (told by Main once it
 *                     has) Part[0] with AtSync(0), which sets the location
 *                     record's async flag last: the migration aborts naming
 *                     Part[0] too
 *   bound_owner_absent  only Part[0] calls AtSync; Own[0] does not join the
 *                     step: the migration aborts with the message for an
 *                     owner migrating outside a step it joined (not naming
 *                     Own[0] as its own absent partner)
 *   bound_owner_absent_device  (under +region_messages, mock device
 *                     operations) as bound_owner_absent, with Own[0] also
 *                     owning a region of device memory: the migration
 *                     aborts (cell M122), since Own[0] cannot have finished
 *                     its device work for a step it did not join; so it does
 *                     under +LBAsync. Without the option (+LBAsync) the
 *                     abort is M24's, whose remedy says the option would
 *                     refuse this owner too
 *   bound_absent_device  (the same) as bound_absent, with that device region:
 *                     Own[0] joined, so its migration is not refused, and the
 *                     pair's region and a round are checked at the new PE
 *   bound_array_gone  (3 PEs or more) as bound_step; in ckAboutToMigrate
 *                     Own[0] keeps the last PE busy for 1 s, so Org[0]'s
 *                     acknowledgement waits; in ckJustMigrated it destroys
 *                     Own's array, with its region and counter live. The two
 *                     destroys its destructor starts wait for the
 *                     acknowledgement; the arrival, held in the location
 *                     record that Part[0] keeps, is reported then and the
 *                     step resumes Part[0]. Checked over PEs: 1 held arrival,
 *                     2 deferred destroys, 1 arrival reported after the
 *                     deletion
 * Under +region_messages (make test-messages) Org[0]'s target goes by
 * messages: no access update is sent and no arrival is held (0 held
 * arrivals, Org[0]'s entry keeps epoch 0; bound_array_gone: 0, 0, 0), and
 * bound_absent and bound_owner_absent pass as bound_step does, the step
 * resuming the element that joined it. bound_async and bound_async_rev are
 * not run there: once the regions let the pair migrate, TreeLB (RotateLB)
 * refuses the arrival of Part[0], which joined with AtSync(0).
 */
#include "region_bound.decl.h"
#include "ckpersistent-impl.h"  // CkPersistentMigrationCountsHere, CkTargetStateForTest
#include <cstring>
#include <string>
#include <vector>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_Spin spins;
// bound_owner_absent_device: Own[0] owns a device region too (per process)
static bool ownDevice = false;
void useMockDevice() {
  char** argv = CkGetArgv();
  ownDevice = argv[1] != nullptr &&
              (!strcmp(argv[1], "bound_owner_absent_device") || !strcmp(argv[1], "bound_absent_device"));
#if !CMK_GPU
  if (ownDevice) CkPersistentUseMockDeviceForTest();
#endif
}

enum Mode { BOUND_KILL, BOUND_CARRY, BOUND_CARRY_USED, BOUND_STEP, BOUND_ABSENT, BOUND_ASYNC, BOUND_OWNER_ABSENT,
            BOUND_ARRAY_GONE, BOUND_ASYNC_REV, NMODES };
static const char* modeNames[NMODES] = {"bound_kill", "bound_carry", "bound_carry_used", "bound_step",
                                        "bound_absent", "bound_async", "bound_owner_absent", "bound_array_gone",
                                        "bound_async_rev"};
static bool stepMode(int m) { return m >= BOUND_STEP; }
// the modes that must abort at the migration; under +region_messages none
// does (cells M24, M40): Own[0]'s targets go by messages
static bool abortMode(int m) {
  return !CkPersistentMessageMode() &&
         (m == BOUND_ABSENT || m == BOUND_ASYNC || m == BOUND_OWNER_ABSENT || m == BOUND_ASYNC_REV);
}
// Own's constructor argument: joins the step; destroys its array at its arrival
enum { JOINS = 1, GONE = 2 };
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
  void held() {
    int n = (int)CkPersistentMigrationCountsHere().heldArrivals;
    contribute(sizeof(int), &n, CkReduction::sum_int, CkCallback(CkReductionTarget(Main, heldCount), mainProxy));
  }
  // bound_array_gone
  void counts() {
    const CkPersistentMigrationCounts& c = CkPersistentMigrationCountsHere();
    int n[3] = {(int)c.heldArrivals, (int)c.deferredDestroys, (int)c.heldAfterDelete};
    contribute(sizeof(n), n, CkReduction::sum_int, CkCallback(CkReductionTarget(Main, goneCounts), mainProxy));
  }
};

class Org : public CBase_Org {
  CkTarget tgt;
  std::vector<char> src;

public:
  Org() { setMigratable(false); }  // a balancer leaves it where it is
  Org(CkMigrateMessage*) {}
  void takeTarget(CkTarget t) {
    tgt = t;
    fill(src, 3);
    CkPut(tgt, src.data(), B);
  }
  // bound_step: after the resume
  void report() {
    uint32_t epoch = 0;
    const int state = CkTargetStateForTest(tgt, &epoch);
    const uint32_t want = CkPersistentMessageMode() ? 0 : 1;  // message mode: no access update
    if (epoch != want)
      CkAbort("region_bound: Org[0]'s entry has epoch %u (state %d), expected %u\n", epoch, state, want);
    fill(src, 4);
    CkPut(tgt, src.data(), B);  // the second round, to the owner's new PE
  }
};

class Part : public CBase_Part {
  CkTarget tgt;
  std::vector<char> src;

public:
  explicit Part(int joins) { usesAtSync = joins != 0; }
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
  void doSync() { AtSync(); }
  // bound_async: joins without waiting, before Own[0] joins with AtSync()
  void doSyncAsync(CProxy_Own own) {
    AtSync(0);
    own[0].doSync();
  }
  void doSync0() { AtSync(0); }  // bound_async_rev
  void ResumeFromSync() { mainProxy.resumed(CkMyPe()); }
};

class Own : public CBase_Own {
  std::vector<char> buf, src;
  CkRegion reg, dreg;
  CkCounter ctr;
  CkTarget tgt;

  int how = 0;  // JOINS, GONE

public:
  explicit Own(int joins) : how(joins) { usesAtSync = (joins & JOINS) != 0; }
  Own(CkMigrateMessage*) {}
  void pup(PUP::er& p) {
    p | how;
    p | buf;
    p | src;
    p | reg;
    p | dreg;
    p | ctr;
    p | tgt;
    p | rounds;
    if (p.isUnpacking() && reg.valid()) reg.reopen(buf.data());
  }
  int rounds = 0;
  void doSync() { AtSync(); }
  // bound_async_rev: Part[0] joins after this
  void doSyncTell() {
    AtSync();
    mainProxy.ownJoined();
  }
  void ckAboutToMigrate() {
    ArrayElement::ckAboutToMigrate();
    if (how & GONE) spins[lastPe()].spin(1.0);  // Org[0]'s acknowledgement waits
  }
  void ckJustMigrated() {
    ArrayElement::ckJustMigrated();
    if (how & GONE) CProxy_CkArray(thisProxy.ckGetArrayID()).ckDestroy();  // region and counter live
  }
  void ResumeFromSync() {
    check(buf.data(), 3, "Own[0]'s region after the migration");
    mainProxy.resumed(CkMyPe());
  }
  void teardown() {
    CkCallback cb(CkIndex_Own::destroyed(), thisProxy[thisIndex]);
    reg.destroy(cb);
    ctr.destroy(cb);
  }
  int destroys = 0;
  void destroyed() {
    if (++destroys == 2) mainProxy.allDestroyed();
  }
  // owner (bound_kill)
  void setup(CProxy_Org org) {
    buf.assign(B, 0);
    reg = CkRegion(buf.data(), B);
    reg.addPiece(0, B);
    if (ownDevice) dreg = CkRegion::alloc(B, CkMem::Device, 0);
    ctr = CkCounter(1, CkCallback(CkIndex_Own::action(NULL), thisProxy[thisIndex]));
    org[0].takeTarget(reg.target(0, ctr, org[0]));
  }
  void action(CkDataMsg* m) {
    delete m;
    check(buf.data(), ++rounds == 1 ? 3 : 4, "Own[0]'s region");
    ctr.rearm(1);  // bound_step: a second round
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
    if (which == "bound_owner_absent_device" || which == "bound_absent_device") {
#if CMK_GPU
      CkPrintf("region_bound: %s skipped: it runs under the mock device operations\n", which.c_str());
      CkExit();
      return;
#endif
      if (which == "bound_absent_device" && !CkPersistentMessageMode())
        CkAbort("region_bound: %s needs +region_messages\n", which.c_str());
      which = which == "bound_absent_device" ? "bound_absent" : "bound_owner_absent";
    }
    for (int k = 0; k < NMODES; k++)
      if ((which == "all" && !stepMode(k)) || which == modeNames[k]) modes.push_back(k);
    if (modes.empty()) CkAbort("region_bound: unknown mode %s\n", which.c_str());
    if (which == "bound_array_gone" && CkNumPes() < 3) {
      CkPrintf("region_bound: bound_array_gone needs 3 PEs; skipping\n");
      CkExit();
      return;
    }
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
    const int ownHow = cur == BOUND_ARRAY_GONE ? JOINS | GONE : stepMode(cur) && cur != BOUND_OWNER_ABSENT ? JOINS : 0;
    own[0].insert(ownHow, 0);
    part[0].insert((int)(cur != BOUND_ABSENT && stepMode(cur)), 0);
    own.doneInserting();
    part.doneInserting();
    if (cur == BOUND_KILL || stepMode(cur)) {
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
        go[0].teardown();
        break;
      case BOUND_STEP:
      case BOUND_ABSENT:
      case BOUND_ASYNC:
      case BOUND_OWNER_ABSENT:
      case BOUND_ARRAY_GONE:
      case BOUND_ASYNC_REV:
        if (stage++ == 0) {
          if (cur == BOUND_ASYNC) {
            part[0].doSyncAsync(own);
          } else if (cur == BOUND_ASYNC_REV) {
            own[0].doSyncTell();
          } else {
            if (cur != BOUND_OWNER_ABSENT) own[0].doSync();
            if (cur != BOUND_ABSENT) part[0].doSync();
          }
        } else {
          own[0].teardown();  // after its ResumeFromSync
        }
        break;
      default:
        CkAbort("region_bound: roundDone in %s\n", modeNames[cur]);
    }
  }
  void got() {
    if (++events == 2) part[0].move(lastPe());  // the bound pair migrates
  }
  void arrived(int pe) {
    if (stepMode(cur)) return;
    if (pe != lastPe()) CkAbort("region_bound: Part[0] on PE %d, expected %d\n", pe, lastPe());
    switch (cur) {
      case BOUND_KILL:
        qd(2);
        break;
      case BOUND_CARRY:
        go[0].teardown();
        break;
      case BOUND_CARRY_USED:
        own[0].put();
        part[0].put();
        break;
    }
  }
  // bound_step: Own[0] and Part[0] resumed on PE 1
  void resumed(int pe) {
    if (abortMode(cur)) CkAbort("region_bound: %s: the step resumed\n", modeNames[cur]);
    if (pe != 1 % CkNumPes()) CkAbort("region_bound: %s: resumed on PE %d, expected 1\n", modeNames[cur], pe);
    if (cur == BOUND_ARRAY_GONE) {  // Part[0] alone
      qd(3);
      return;
    }
    // message mode: an element that did not join is not resumed
    const int joined = cur == BOUND_ABSENT || cur == BOUND_OWNER_ABSENT ? 1 : 2;
    if (++events == joined) spins.held();
  }
  void goneCounts(int n, int* c) {
    const int k = CkPersistentMessageMode() ? 0 : 1;  // message mode: nothing waits for an update
    if (c[0] != k || c[1] != 2 * k || c[2] != k)
      CkAbort("region_bound: bound_array_gone: %d held arrivals (expected %d), %d deferred destroys (expected %d), "
              "%d arrivals reported after the deletion (expected %d)\n",
              c[0], k, c[1], 2 * k, c[2], k);
    part[0].kill();
    qd(4);
  }
  void ownJoined() { part[0].doSync0(); }  // bound_async_rev
  void heldCount(int n) {
    const int want = CkPersistentMessageMode() ? 0 : 1;
    if (n != want) CkAbort("region_bound: %s: %d held arrivals, expected %d\n", modeNames[cur], n, want);
    org[0].report();  // checks its epoch, then the second round
  }
  // the group's region and counter are destroyed: the pair holds no live target
  void allDestroyed() {
    own[0].kill();
    part[0].kill();
    qd(2);
  }
  void quiet() {
    if (stage == 3) {  // bound_array_gone: the deferred destroys are done
      spins.counts();
      return;
    }
    CkPrintf("region_bound: %s passed\n", modeNames[cur]);
    runNext();
  }
};

#include "region_bound.def.h"
