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
// (CkCheckpointMigrationWaits on PE 0, which Main checks every 5 ms: the
// runtime sends no message for it). The checkpoint must be written after the
// element's ckJustMigrated, and a restart must find every element once.
// -hold_delete deletes element 0 while its migration is deferred instead: the
// checkpoint must still be written.
#include "ckpt_inflight.decl.h"

/* readonly */ CProxy_Main mainProxy;
static const int numElements = 64, dataSize = 1024;

class Main : public CBase_Main {
  CProxy_E arr;
  bool restarted = false;
  int hold = 0;  // 1: -hold, 2: -hold_delete
  bool migrated = false;

public:
  Main(CkArgMsg* m) {
    const bool direct = CmiGetArgFlag(m->argv, "-direct");
    if (CmiGetArgFlag(m->argv, "-hold")) hold = 1;
    if (CmiGetArgFlag(m->argv, "-hold_delete")) hold = 2;
    delete m;
    mainProxy = thisProxy;
    arr = CProxy_E::ckNew(numElements);
    if (hold) {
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
    if (hold == 2) arr[0].ckDestroy();
    CkStartCheckpoint("log", CkCallback(CkIndex_Main::written(), thisProxy));
    if (hold == 1) releaseWhenCounted();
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
  void justMigrated(int pe) {
    CkPrintf("ckpt_inflight: element 0 arrived on PE %d after its hold\n", pe);
    migrated = true;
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
    if (hold == 1 && !migrated)
      CkAbort("ckpt_inflight: -hold: the checkpoint was written before the deferred migration of element 0\n");
    if (hold) CkPrintf("ckpt_inflight PASS: %s\n", hold == 1 ? "-hold" : "-hold_delete");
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
  void pup(PUP::er& p) { p.pup_buffer(data, dataSize); }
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
  void ckJustMigrated() {
    CBase_E::ckJustMigrated();
    if (thisIndex == 0 && CkMyPe() == 1) mainProxy.justMigrated(CkMyPe());
  }
};

#include "ckpt_inflight.def.h"
