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
 *                         re-arms. Each must abort ("restored from a checkpoint").
 */
#include "region_ckpt.decl.h"
#include <cstring>
#include <vector>

/*readonly*/ CProxy_Main mainProxy;

enum { USE_TARGET = 1, USE_REGION, USE_COUNTER };
static const size_t B = 1000;

static int modeOf(char** argv) {
  for (int i = 1; argv[i]; i++) {
    if (!strcmp(argv[i], "use_target")) return USE_TARGET;
    if (!strcmp(argv[i], "use_region")) return USE_REGION;
    if (!strcmp(argv[i], "use_counter")) return USE_COUNTER;
  }
  return 0;
}

class Main : public CBase_Main {
  CProxy_E e;
  int mode = 0;

public:
  Main(CkArgMsg* m) {
    mode = modeOf(m->argv);
    delete m;
    mainProxy = thisProxy;
    e = CProxy_E::ckNew(2);
  }
  // the restart hands the migration constructor the restart's arguments
  Main(CkMigrateMessage* m) : CBase_Main(m) { mode = modeOf(CkGetArgv()); }
  void pup(PUP::er& p) { p | e; }
  void ready() { CkStartCheckpoint("region_ckpt.log", CkCallback(CkIndex_Main::resumed(), thisProxy)); }
  void resumed() {
    if (!_restarted) {
      CkPrintf("region_ckpt: checkpoint written\n");
      CkExit();
      return;
    }
    if (mode == 0) CkAbort("region_ckpt: give a mode after +restart\n");
    e[mode == USE_TARGET ? 1 : 0].use(mode);
  }
  void used() { CkAbort("region_ckpt: a handle restored from the checkpoint was used without an abort\n"); }
};

class E : public CBase_E {
  std::vector<char> buf, src;
  CkRegion reg;
  CkCounter ctr;
  CkTarget tgt;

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
  void pup(PUP::er& p) {
    p | reg;
    p | ctr;
    p | tgt;
  }
  void takeTarget(CkTarget t) {
    tgt = t;
    CkPut(tgt, src.data(), B);
  }
  void action(CkDataMsg* m) {
    delete m;
    mainProxy.ready();
  }
  void use(int mode) {
    if (mode == USE_TARGET) CkPut(tgt, src.data(), B);
    else if (mode == USE_REGION) reg.addPiece(0, B);
    else ctr.rearm(1);
    mainProxy.used();
  }
};

#include "region_ckpt.def.h"
