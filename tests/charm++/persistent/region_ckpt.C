/* region_ckpt: a target, region or counter restored from a disk checkpoint
 * aborts when used (the program tears down before checkpointing and sets up
 * again after a restart).
 *
 *   region_ckpt write     element 0 owns a region and a counter, element 1 puts
 *                         once through its target; then a disk checkpoint into
 *                         region_ckpt.log, with all three still live.
 *   region_ckpt +restart region_ckpt.log <mode>
 *                         mode use_target: element 1 puts again; use_region:
 *                         element 0 adds a piece; use_counter: element 0
 *                         re-arms; send_target: element 1 sends its target to
 *                         itself as an entry method parameter and puts through
 *                         that copy; send_target_new: the same, after element
 *                         0 has made a new region and counter, which take the
 *                         Converse slots the old run's had; migrate_target:
 *                         element 1 migrates to the other PE and puts there.
 *                         Each must abort ("restored from a checkpoint").
 *   region_ckpt write teardown
 *                         as write, but after the put element 0 destroys its
 *                         region and counter (which detaches element 1's
 *                         target) and waits for both callbacks; then the
 *                         checkpoint, into region_ckpt_teardown.log.
 *   region_ckpt +restart <that log> setup_again
 *                         element 0 makes a new region and counter, element 1
 *                         puts through the new target, and the action ends
 *                         the run (exit 0).
 *
 * E::pup calls reg.reopen(buf) on every unpack, as the manual's owner example
 * does: on the empty region that a restart after the teardown (or a
 * migrate_target migration of element 1) unpacks, and on a region restored
 * from the checkpoint, reopen must do nothing.
 */
#include "region_ckpt.decl.h"
#include <cstring>
#include <vector>

/*readonly*/ CProxy_Main mainProxy;

enum { USE_TARGET = 1, USE_REGION, USE_COUNTER, SEND_TARGET, SEND_TARGET_NEW, MIGRATE_TARGET, SETUP_AGAIN };
static const size_t B = 1000;

static int modeOf(char** argv) {
  for (int i = 1; argv[i]; i++) {
    if (!strcmp(argv[i], "use_target")) return USE_TARGET;
    if (!strcmp(argv[i], "use_region")) return USE_REGION;
    if (!strcmp(argv[i], "use_counter")) return USE_COUNTER;
    if (!strcmp(argv[i], "send_target")) return SEND_TARGET;
    if (!strcmp(argv[i], "send_target_new")) return SEND_TARGET_NEW;
    if (!strcmp(argv[i], "migrate_target")) return MIGRATE_TARGET;
    if (!strcmp(argv[i], "setup_again")) return SETUP_AGAIN;
  }
  return 0;
}
static bool teardownOf(char** argv) {
  for (int i = 1; argv[i]; i++)
    if (!strcmp(argv[i], "teardown")) return true;
  return false;
}
/*readonly*/ bool teardownFirst;

class Main : public CBase_Main {
  CProxy_E e;
  int mode = 0;

public:
  Main(CkArgMsg* m) {
    mode = modeOf(m->argv);
    teardownFirst = teardownOf(m->argv);
    delete m;
    mainProxy = thisProxy;
    e = CProxy_E::ckNew(2);
  }
  // the restart hands the migration constructor the restart's arguments
  Main(CkMigrateMessage* m) : CBase_Main(m) { mode = modeOf(CkGetArgv()); }
  void pup(PUP::er& p) { p | e; }
  void ready() {
    if (_restarted) {  // setup_again: the new region's round completed
      CkPrintf("region_ckpt: set up again after the restart\n");
      CkExit();
      return;
    }
    CkStartCheckpoint(teardownFirst ? "region_ckpt_teardown.log" : "region_ckpt.log",
                      CkCallback(CkIndex_Main::resumed(), thisProxy));
  }
  void resumed() {
    if (!_restarted) {
      CkPrintf("region_ckpt: checkpoint written\n");
      CkExit();
      return;
    }
    if (mode == 0) CkAbort("region_ckpt: give a mode after +restart\n");
    const bool byOrigin = mode == USE_TARGET || mode == SEND_TARGET || mode == MIGRATE_TARGET;
    e[byOrigin ? 1 : 0].use(mode);
  }
  void used() { CkAbort("region_ckpt: a handle restored from the checkpoint was used without an abort\n"); }
};

class E : public CBase_E {
  std::vector<char> buf, src;
  CkRegion reg;
  CkCounter ctr;
  CkTarget tgt;
  bool putOnArrival = false;  // migrate_target

public:
  E() : buf(B, 0), src(B, 1) {
    if (thisIndex == 0) {
      reg = CkRegion(buf.data(), B);
      reg.addPiece(0, B);
      ctr = CkCounter(1, CkCallback(CkIndex_E::action(NULL), thisProxy[0]));
      thisProxy[1].takeTarget(reg.target(0, ctr, thisProxy[1]));
    }
  }
  E(CkMigrateMessage*) : buf(B, 0), src(B, 1) {}
  int destroys = 0;  // teardown

  void pup(PUP::er& p) {
    p | buf;
    p | reg;
    p | ctr;
    p | tgt;
    p | putOnArrival;
    if (p.isUnpacking()) reg.reopen(buf.data());  // unconditionally, as in the manual
  }
  void ckJustMigrated() {
    CBase_E::ckJustMigrated();
    if (putOnArrival) thisProxy[thisIndex].use(USE_TARGET);
  }
  void takeTarget(CkTarget t) {
    tgt = t;
    CkPut(tgt, src.data(), B);
  }
  void action(CkDataMsg* m) {
    delete m;
    if (teardownFirst && !_restarted) {
      // the manual's flow: tear down, wait for the callbacks, then checkpoint
      CkCallback cb(CkIndex_E::destroyed(), thisProxy[0]);
      reg.destroy(cb);
      ctr.destroy(cb);
      return;
    }
    mainProxy.ready();
  }
  void destroyed() {
    if (++destroys == 2) mainProxy.ready();
  }

  void use(int mode) {
    switch (mode) {
      case USE_TARGET: CkPut(tgt, src.data(), B); break;
      case USE_REGION: reg.addPiece(0, B); break;
      case USE_COUNTER: ctr.rearm(1); break;
      case SEND_TARGET: thisProxy[thisIndex].putThrough(tgt); return;
      case SEND_TARGET_NEW:
        // element 0: the first region and counter of this run
        reg = CkRegion(buf.data(), B);
        reg.addPiece(0, B);
        ctr = CkCounter(1);
        thisProxy[1].use(SEND_TARGET);
        return;
      case MIGRATE_TARGET:
        putOnArrival = true;
        migrateMe((CkMyPe() + 1) % CkNumPes());
        return;
      case SETUP_AGAIN:  // element 0, after a restart from the teardown's checkpoint
        reg = CkRegion(buf.data(), B);
        reg.addPiece(0, B);
        ctr = CkCounter(1, CkCallback(CkIndex_E::action(NULL), thisProxy[0]));
        thisProxy[1].takeTarget(reg.target(0, ctr, thisProxy[1]));
        return;
    }
    mainProxy.used();
  }
  void putThrough(CkTarget t) {
    CkPut(t, src.data(), B);
    mainProxy.used();
  }
};

#include "region_ckpt.def.h"
