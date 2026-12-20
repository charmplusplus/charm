// An element that knows its next load: CkMigratable::predictLBLoad.
//
// Each Block has a number of cells and spends kSecPerCell on each one per
// phase. Before phase p+1 one block in eight is refined (four times the
// cells) and the blocks refined for phase p return to their old size, so the
// load of a phase is not the load of the one before. Each block balances at
// the end of every phase with the load it will have in the next one: its
// measured time per cell times its next phase's cells. Without the override
// (-measured), the balancer places the blocks by the load of the phase that
// just ended, and the refined blocks of the next phase pile up where the
// light ones were put.
//
//   ./predict_load [-measured] [-phases N] +balancer GreedyLB
#include "predict_load.decl.h"

#include <cstring>

CProxy_Main mainProxy;

static const double kSecPerCell = 20e-6;
static const int kCells = 100;
bool measuredOnly;  // -measured

static void spin(double s) {
  const double end = CkWallTimer() + s;
  while (CkWallTimer() < end) {
  }
}

// The cells of block i in phase p.
static int cellsAt(int i, int p) { return (i % 8 == p % 8) ? 4 * kCells : kCells; }

class Main : public CBase_Main {
  CProxy_Block blocks;
  int phase = 0, phases = 8;
  double start = 0.0;

 public:
  Main(CkArgMsg* m) {
    measuredOnly = false;
    for (int i = 1; i < m->argc; i++) {
      if (strcmp(m->argv[i], "-phases") == 0 && i + 1 < m->argc)
        phases = atoi(m->argv[++i]);
      else if (strcmp(m->argv[i], "-measured") == 0)
        measuredOnly = true;
    }
    delete m;
    mainProxy = thisProxy;
    blocks = CProxy_Block::ckNew(8 * CkNumPes());
    start = CkWallTimer();
    blocks.phase(0);
  }
  void phaseDone() {
    const double now = CkWallTimer();
    CkPrintf("predict_load: phase %d took %.3f s\n", phase, now - start);
    start = now;
    if (++phase < phases)
      blocks.phase(phase);
    else
      CkExit();
  }
};

class Block : public CBase_Block {
  int p = 0;

 public:
  Block() { usesAtSync = true; }
  Block(CkMigrateMessage* m) : CBase_Block(m) {}
  void pup(PUP::er& pp) override { pp | p; }

  void phase(int p_) {
    p = p_;
    spin(cellsAt(thisIndex, p) * kSecPerCell);
    AtSync();
  }
  // Called once at each balancing step, with the time measured for this
  // block since the previous step (the phase that just ended).
  double predictLBLoad(double measuredLoad) override {
    if (measuredOnly) return measuredLoad;
    return measuredLoad / cellsAt(thisIndex, p) * cellsAt(thisIndex, p + 1);
  }
  void ResumeFromSync() override {
    contribute(CkCallback(CkReductionTarget(Main, phaseDone), mainProxy));
  }
};

#include "predict_load.def.h"
