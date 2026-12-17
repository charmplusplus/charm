// Every element contributes and then calls migrateMe, and the reduction starts
// a checkpoint at once, while elements are still migrating. A restart checks
// that all elements came back with their data, which moves with zero-copy
// gets between processes.
// With -direct, every element first moves once by sending itself ckEmigrate,
// as a program may, and the checkpoint starts after quiescence. Such a move
// counts no start, so it must not leave the checkpoint waiting forever.
// With -hold, element 0 raises a migration hold on its location record and
// calls migrateMe, which emigrate defers (#4432: the deferral counts as a
// migration in progress); the checkpoint starts while it waits, and the hold
// is released once the checkpoint has counted that migration as in progress
// (CkCheckpointMigrationWaits, a counter of node 0's process, which Main on
// PE 0 reads every 5 ms: the runtime sends no message for it). The checkpoint
// must pack element 0 on PE 1, after its migration (E::pup checks), and a
// restart must find every element once.
// -hold_delete deletes element 0 while its migration is deferred instead: the
// checkpoint must still be written.
#include "ckpt_inflight.decl.h"

/* readonly */ CProxy_Main mainProxy;
/* readonly */ int holdMode;  // 0: none, 1: -hold, 2: -hold_delete
static const int numElements = 64, dataSize = 1024;

class Main : public CBase_Main {
  CProxy_E arr;
  bool restarted = false;

public:
  Main(CkArgMsg* m) {
    const bool direct = CmiGetArgFlag(m->argv, "-direct");
    holdMode = 0;
    if (CmiGetArgFlag(m->argv, "-hold")) holdMode = 1;
    if (CmiGetArgFlag(m->argv, "-hold_delete")) holdMode = 2;
    delete m;
    mainProxy = thisProxy;
    arr = CProxy_E::ckNew(numElements);
    if (holdMode) {
      if (CkNumPes() < 2) CkAbort("ckpt_inflight: -hold needs 2 PEs\n");
      arr[0].holdAndMigrate();
    } else if (direct) {
      arr.leap();
      CkStartQD(CkCallback(CkIndex_Main::settled(), thisProxy));
    } else {
      arr.hop();
    }
  }
  void settled() { arr.hop(); }
  // -hold, -hold_delete: element 0's migration waits on its hold
  void deferred() {
    CcdCallFnAfter([](void*, double) { CkAbort("ckpt_inflight: the checkpoint was not written within 60 s"); },
                   nullptr, 60000);
    if (holdMode == 2) arr[0].ckDestroy();
    CkStartCheckpoint("log", CkCallback(CkIndex_Main::written(), thisProxy));
    if (holdMode == 1) releaseWhenCounted();
  }
  // -hold: element 0's hold is released once the checkpoint has seen its
  // deferred migration in progress, so the checkpoint must wait for it.
  void releaseWhenCounted() {
    if (CkCheckpointMigrationWaits() == 0) {
      CcdCallFnAfter([](void* self, double) { ((Main*)self)->releaseWhenCounted(); }, this, 5);
      return;
    }
    arr[0].release();
  }
  Main(CkMigrateMessage* m) : CBase_Main(m), restarted(true) {}
  void pup(PUP::er& p) { p | arr; }

  void moved(int n) {
    CkEnforce(n == numElements);
    if (!restarted) {
      // A checkpoint that waits for a migration that never finishes hangs.
      CcdCallFnAfter([](void*, double) {
        CkAbort("ckpt_inflight: the checkpoint was not written within 60 s");
      }, nullptr, 60000);
      CkStartCheckpoint("log", CkCallback(CkIndex_Main::written(), thisProxy));
      return;
    }
    CkPrintf("ckpt_inflight PASS: %d elements after the restart on %d PEs\n", n, CkNumPes());
    CkExit();
  }

  // Called when the checkpoint is written, and after a restart.
  void written() {
    if (restarted) {
      arr.hop();
      return;
    }
    if (holdMode) CkPrintf("ckpt_inflight PASS: %s\n", holdMode == 1 ? "-hold" : "-hold_delete");
    CkExit();
  }
};

class E : public CBase_E {
  int* data = nullptr;

public:
  E() {
    data = (int*)malloc(dataSize * sizeof(int));
    for (int i = 0; i < dataSize; i++) data[i] = thisIndex;
  }
  E(CkMigrateMessage* m) : CBase_E(m) {}
  void pup(PUP::er& p) {
    // -hold: the checkpoint must wait for element 0's deferred migration
    if (holdMode == 1 && thisIndex == 0 && p.isCheckpoint() && p.isPacking() && CkMyPe() != 1)
      CkAbort("ckpt_inflight: -hold: the checkpoint packed element 0 on PE %d, before its deferred migration to PE 1\n",
              CkMyPe());
    p.pup_buffer(data, dataSize);
  }
  void hop() {
    for (int i = 0; i < dataSize; i++) CkEnforce(data[i] == thisIndex);
    int one = 1;
    contribute(sizeof(int), &one, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, moved), mainProxy));
    migrateMe((CkMyPe() + 1) % CkNumPes());
  }
  void leap() { thisProxy[thisIndex].ckEmigrate((CkMyPe() + 1) % CkNumPes()); }
  // -hold: a migration hold, as CkChannel raises one, released by release()
  // (or never, for -hold_delete: the element is deleted while it waits)
  void holdAndMigrate() {
    getCkLocRec()->noteMigrationHold(CkMigrationHoldKind::DeviceChannel);
    migrateMe((CkMyPe() + 1) % CkNumPes());  // deferred
    mainProxy.deferred();
  }
  void release() { getCkLocRec()->noteMigrationRelease(); }
};

#include "ckpt_inflight.def.h"
