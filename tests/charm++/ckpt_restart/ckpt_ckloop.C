// CkLoop after a restart from disk. Loops run while the restart restores
// objects, when no PE has its helper chare yet and the loop must be serial, in
// the restart callback, and at quiescence, when every PE must run chunks. The first run writes the checkpoint to ckloop.log.
//
//   ./ckpt_ckloop +p4
//   ./ckpt_ckloop +p4 +restart ckloop.log     (also +p2 and +p6)

#include <atomic>
#include "CkLoopAPI.h"
#include "ckpt_ckloop.decl.h"

/*readonly*/ CProxy_Main mainProxy;

static const int kLoops = 20, kChunks = 16, kLast = 199;
static std::atomic<int> sumCalls;   // of sum, in this process
static std::atomic<int> atBarrier;  // PEs that run a chunk of the last loop

static void sum(int first, int last, void *result, int, void *) {
  sumCalls++;
  int s = 0;
  for (int i = first; i <= last; i++) s += i;
  *(int *)result = s;
}

// The chunks of this loop, one per PE, end only when all have begun.
static void meet(int, int, void *, int, void *) {
  atBarrier++;
  while (atBarrier < CkMyNodeSize()) {}
}

static void runLoops() {
  for (int k = 0; k < kLoops; k++) {
    int s = 0;
    CkLoop_Parallelize(sum, 0, nullptr, kChunks, 0, kLast, 1, &s, CKLOOP_INT_SUM);
    if (s != kLast * (kLast + 1) / 2) CkAbort("ckpt_ckloop: loop %d gives %d\n", k, s);
  }
}

static bool earlyRan = false;

class Early : public CBase_Early {
  bool restored = false;

 public:
  Early() {}
  Early(CkMigrateMessage *m) : CBase_Early(m), restored(true) {}
  void pup(PUP::er &) {}
  // Called in the restore, on PE 0 after CkLoop's nodegroup is restored, once
  // for each checkpoint file read; also when a checkpoint is written.
  void ckJustMigrated() {
    CBase_Early::ckJustMigrated();
    if (!restored || earlyRan || CkMyPe() != 0) return;
    runLoops();
    if (sumCalls != kLoops)
      CkAbort("ckpt_ckloop: %d calls for %d serial loops\n", sumCalls.load(), kLoops);
    earlyRan = true;
  }
};

class Main : public CBase_Main {
  bool restarted = false;

 public:
  Main(CkArgMsg *m) {
    delete m;
    mainProxy = thisProxy;
    CkLoop_Init();
    CProxy_Early::ckNew();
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
    if (!earlyRan) CkAbort("ckpt_ckloop: no loop ran during the restore\n");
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
