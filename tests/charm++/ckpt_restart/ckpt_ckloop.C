// CkLoop after a restart from disk. The restart callback runs loops at once,
// when a PE may not have its helper chare yet, and again at quiescence, when
// every PE must run chunks. The first run writes the checkpoint to ckloop.log.
//
//   ./ckpt_ckloop +p4
//   ./ckpt_ckloop +p4 +restart ckloop.log     (also +p2 and +p6)

#include <atomic>
#include "CkLoopAPI.h"
#include "ckpt_ckloop.decl.h"

/*readonly*/ CProxy_Main mainProxy;

static const int kLoops = 20, kChunks = 16, kLast = 199;
static std::atomic<int> atBarrier;  // PEs that run a chunk of the last loop

static void sum(int first, int last, void *result, int, void *) {
  int s = 0;
  for (int i = first; i <= last; i++) s += i;
  *(int *)result = s;
}

// The chunks of this loop, one per PE, end only when all have begun.
static void meet(int, int, void *, int, void *) {
  atBarrier++;
  while (atBarrier < CkMyNodeSize()) {}
}

class Main : public CBase_Main {
  bool restarted = false;

  static void runLoops() {
    for (int k = 0; k < kLoops; k++) {
      int s = 0;
      CkLoop_Parallelize(sum, 0, nullptr, kChunks, 0, kLast, 1, &s, CKLOOP_INT_SUM);
      if (s != kLast * (kLast + 1) / 2) CkAbort("ckpt_ckloop: loop %d gives %d\n", k, s);
    }
  }

 public:
  Main(CkArgMsg *m) {
    delete m;
    mainProxy = thisProxy;
    CkLoop_Init();
    CkStartQD(CkCallback(CkIndex_Main::loops(), thisProxy));
  }
  Main(CkMigrateMessage *m) : CBase_Main(m), restarted(true) {}
  void pup(PUP::er &) {}

  void loops() {
    runLoops();
    CkLoop_Parallelize(meet, 0, nullptr, CkMyNodeSize(), 0, CkMyNodeSize() - 1);
    if (!restarted) {
      CkStartCheckpoint("ckloop.log", CkCallback(CkIndex_Main::checkpointed(), thisProxy));
      return;
    }
    CkPrintf("ckpt_ckloop: PASS, %d PEs\n", CkNumPes());
    CkExit();
  }
  void checkpointed() {
    if (!restarted) {
      CkPrintf("ckpt_ckloop: PASS, checkpoint written\n");
      CkExit();
      return;
    }
    runLoops();
    CkStartQD(CkCallback(CkIndex_Main::loops(), thisProxy));
  }
};

#include "ckpt_ckloop.def.h"
