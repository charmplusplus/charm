/* region_quiet: regions and counters at quiet steps (CkStartQuietStep; the
 * manual's "Quiet steps"; doc/internals/persistent-family.md, Quiet steps).
 * No element calls AtSync: the program stops its elements and starts the step.
 *
 * Usage: region_quiet [groupwrite | justmigrated] [-start qd|group|inflight]
 *                     [-steps S] [-nx X] [-ny Y] [-bytes B] [-device]
 *                     [-end both|delete|destroy]
 *
 * Run with +balancer RotateLB: with 2 PEs or more, every element migrates to
 * the next PE at every step (checked).
 *
 * Array Cell, usesAtSync false: a periodic grid of X x Y cells (default 4 x
 * 3). Cell i owns a region H from CkRegion::alloc (of device memory with
 * -device, under reconverse's mock device operations) of 4 pieces of B bytes
 * (default 512), piece s written by its neighbour on side s, and a counter C
 * of 4. In iteration k every cell puts its face of iteration k into its piece
 * of each neighbour's H; S quiet steps (default 5) follow, one after each
 * iteration, and each step's done leads to the next iteration:
 *   -start qd        SpECTRE's way (default): C's action checks H's round k
 *                    and re-arms; Main's quiescence callback calls
 *                    CkStartQuietStep, and done (Main) broadcasts afterStep.
 *   -start group     C's action contributes to a reduction whose target is
 *                    the branch of group Ctl on the last PE, which calls
 *                    CkStartQuietStep with done a broadcast to Cell::afterStep.
 *   -start inflight  Writes in flight at the call: every cell contributes
 *                    right after its puts, so Ctl's call can come before the
 *                    last puts have landed. C's action goes to Main, a chare,
 *                    which may run during the step; Main broadcasts afterStep
 *                    once done and every cell's round k have come. An owner's
 *                    migration waits for what its origins report (count
 *                    requests, step holds). Puts are in flight at the call
 *                    mostly with two processes, +nordma and large B; the
 *                    holds raised are printed.
 * afterStep: the cell is on the next PE, H still holds round k (its contents
 * travelled; with -device through the copies at the pack and the unpack,
 * P30), C's round is complete and nothing of the next has landed, and its
 * entries for its 4 targets carry their owners' access of this step (epoch =
 * steps so far; direct mode, 2 PEs or more). Then it contributes to
 * Main::next.
 *
 * Array W: 2 owners of a region of one piece whose origin is the branch of
 * Ctl on PE 0, which writes it once at setup (so each step asks that branch
 * for its counts and sends it an access update). Right after the last step's
 * done (Main's stepDone, or cell 0's afterStep under -start group), W[0] is
 * deleted by a message (ckDestroy) and W[1] checks and destroys its region:
 * both migrated at the step, and their window after the arrival (Q36, Q41)
 * ended at their PE's resume (CkPersistentQuietStepResumed). -end delete or
 * -end destroy leaves the other one to the teardown. After quiescence every
 * region and counter is destroyed, and the PEs' counts are checked: in
 * direct mode with 2 PEs or more, one count request and one held arrival per
 * owner and step, none under +region_messages, and with -device one copy of
 * device contents out and one in per cell and step.
 *
 * Modes that must abort, with 2 PEs (error-checking builds; other builds
 * abort saying they skipped):
 *   groupwrite    the branch of Ctl on PE 0 writes into W[0]'s region from
 *                 an [inline] entry method called as its PE's first quiet
 *                 step starts: aborts [combo M146].
 *   justmigrated  cell 0's ckJustMigrated at the first step puts into a
 *                 neighbour's piece: aborts [combo M146].
 *
 * Under +region_messages (make test-messages) the cells' and W's targets go
 * by messages: no count request, access update or window; -device prints
 * "skipped" (an array element's device region is refused, M94).
 */
#include "region_quiet.decl.h"
#include "ckpersistent-impl.h"  // CkPersistentUseMockDeviceForTest, CkPersistentMigrationCountsHere
#include "cksyncbarrier.h"
#include <cstdint>
#include <cstring>
#include <vector>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_Cell cellProxy;
/*readonly*/ CProxy_W wProxy;
/*readonly*/ CProxy_Ctl ctlProxy;
/*readonly*/ int nx;
/*readonly*/ int ny;
/*readonly*/ int faceBytes;
/*readonly*/ int numSteps;
/*readonly*/ int startMode;
/*readonly*/ int deviceHalo;
/*readonly*/ int endMode;
/*readonly*/ int refuseMode;

enum { START_QD, START_GROUP, START_INFLIGHT };
enum { END_BOTH, END_DELETE, END_DESTROY };
enum { REFUSE_NONE, REFUSE_GROUPWRITE, REFUSE_JUSTMIGRATED };
enum { C_REQUESTS, C_HELD, C_HOLD_COUNTS, C_HOLD_TRANSFERS, C_OUT, C_IN, C_MSG, C_N };

void useMockDevice() {
#if !CMK_GPU
  CkPersistentUseMockDeviceForTest();
#endif
}
void setMockDevice() {
#if !CMK_GPU
  CmiDeviceOpsMockSetDevice(CkMyRank() % 2);
#endif
}

static bool inQuietStep() { return LBManager::Object()->quietStepInFlight(); }
static int nCells() { return nx * ny; }
static uint8_t pat(int src, int k, size_t b) { return (uint8_t)(src * 29 + k * 101 + b * 7 + 3); }
static void fill(uint8_t* p, size_t n, int src, int k) {
  for (size_t b = 0; b < n; b++) p[b] = pat(src, k, b);
}
static void check(const uint8_t* p, size_t n, int src, int k, const char* where) {
  for (size_t b = 0; b < n; b++)
    if (p[b] != pat(src, k, b))
      CkAbort("region_quiet: %s: byte %zu is %u, expected %u (from %d, iteration %d)\n", where, b, p[b],
              pat(src, k, b), src, k);
}
// The neighbour on side s of cell i: 0 left, 1 right, 2 below, 3 above; periodic.
static int neighbour(int i, int s) {
  const int x = i % nx, y = i / nx;
  switch (s) {
    case 0: return (x + nx - 1) % nx + y * nx;
    case 1: return (x + 1) % nx + y * nx;
    case 2: return x + ((y + ny - 1) % ny) * nx;
    default: return x + ((y + 1) % ny) * nx;
  }
}
static int opposite(int s) { return s ^ 1; }
// Right after the last step's done.
static void endActions() {
  if (endMode != END_DESTROY) wProxy[0].ckDestroy();
  if (endMode != END_DELETE) wProxy[1].destroyNow();
}
static void watchdog(void*, double) {
  fflush(stdout);
  CkAbort("region_quiet: did not finish in 120 s\n");
}

class Main : public CBase_Main {
  int step = 0, readies = 0, done = 0, destroys = 0;
  std::vector<int> landedRounds;  // -start inflight: the cells whose round k came

 public:
  Main(CkArgMsg* m) {
    nx = 4;
    ny = 3;
    faceBytes = 512;
    numSteps = 5;
    startMode = START_QD;
    deviceHalo = 0;
    endMode = END_BOTH;
    refuseMode = REFUSE_NONE;
    for (int k = 1; k < m->argc; k++) {
      const char* a = m->argv[k];
      const char* v = k + 1 < m->argc ? m->argv[k + 1] : "";
      const bool arg = k + 1 < m->argc;
      if (!strcmp(a, "-device")) {
        deviceHalo = 1;
        continue;
      }
      if (!strcmp(a, "groupwrite") || !strcmp(a, "justmigrated")) {
        refuseMode = a[0] == 'g' ? REFUSE_GROUPWRITE : REFUSE_JUSTMIGRATED;
        continue;
      }
      if (!arg) CkAbort("region_quiet: %s needs a value\n", a);
      k++;
      if (!strcmp(a, "-start"))
        startMode = !strcmp(v, "qd") ? START_QD : !strcmp(v, "group") ? START_GROUP
                  : !strcmp(v, "inflight") ? START_INFLIGHT : -1;
      else if (!strcmp(a, "-end"))
        endMode = !strcmp(v, "both") ? END_BOTH : !strcmp(v, "delete") ? END_DELETE
                : !strcmp(v, "destroy") ? END_DESTROY : -1;
      else if (!strcmp(a, "-steps")) numSteps = atoi(v);
      else if (!strcmp(a, "-nx")) nx = atoi(v);
      else if (!strcmp(a, "-ny")) ny = atoi(v);
      else if (!strcmp(a, "-bytes")) faceBytes = atoi(v);
      else CkAbort("region_quiet: unknown argument %s\n", a);
    }
    delete m;
    if (startMode < 0 || endMode < 0 || refuseMode < 0 || numSteps < 1 || nx < 1 || ny < 1 || faceBytes < 1)
      CkAbort("region_quiet: bad arguments\n");
    if (refuseMode != REFUSE_NONE && CkNumPes() < 2) CkAbort("region_quiet: groupwrite and justmigrated need 2 PEs\n");
    if (deviceHalo) {
#if CMK_GPU
      CkPrintf("region_quiet: skipped: a CUDA or HIP build installs the native device operations, not the mock this "
               "test runs under\n");
      CkExit();
      return;
#endif
      if (CkPersistentMessageMode()) {
        CkPrintf("region_quiet: skipped: under +region_messages an array element's device region is refused at its "
                 "creation (M94)\n");
        CkExit();
        return;
      }
    }
    const char* starts[] = {"quiescence (Main)", "a reduction to group Ctl on the last PE",
                            "a reduction to group Ctl on the last PE, writes in flight"};
    CkPrintf("region_quiet: %d processes, %d PEs, %d x %d cells, %d-byte faces%s, %d quiet steps started by %s%s\n",
             CkNumNodes(), CkNumPes(), nx, ny, faceBytes, deviceHalo ? " (device regions)" : "", numSteps,
             starts[startMode], CkPersistentMessageMode() ? ", +region_messages" : "");
    landedRounds.assign(numSteps + 2, 0);
    mainProxy = thisProxy;
    ctlProxy = CProxy_Ctl::ckNew();
    cellProxy = CProxy_Cell::ckNew(nCells());
    wProxy = CProxy_W::ckNew(2);
    CcdCallFnAfter(watchdog, nullptr, 120000.0);
  }

  // every cell has its 4 targets, and Ctl has written W's regions
  void ready() {
    if (++readies == nCells() + 2) CkStartQD(CkCallback(CkIndex_Main::started(), thisProxy));
  }
  void started() { startIteration(); }

  void startIteration() {
    step++;
    cellProxy.iterate(step);
    if (startMode == START_QD) CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }

  void quiet() { CkStartQuietStep(CkCallback(CkIndex_Main::stepDone(), thisProxy)); }

  // done, under -start qd and inflight
  void stepDone() {
    if (++done != step) CkAbort("region_quiet: done %d ran in iteration %d\n", done, step);
    if (done == numSteps) endActions();
    maybeAfter();
  }

  // -start inflight: the action of a cell's counter
  void landed(CkDataMsg* m) {
    uint32_t r;
    memcpy(&r, m->getData(), sizeof(r));
    delete m;
    if ((int)r != step || ++landedRounds[r] > nCells())
      CkAbort("region_quiet: a round %u completed in iteration %d\n", r, step);
    maybeAfter();
  }

  void maybeAfter() {
    if (done == step && (startMode != START_INFLIGHT || landedRounds[step] == nCells())) cellProxy.afterStep();
  }

  // every cell checked its state after the step
  void next() {
    if (startMode == START_GROUP) done++;
    if (step < numSteps) startIteration();
    else CkStartQD(CkCallback(CkIndex_Main::tornDown(), thisProxy));
  }

  // after the end actions: every remaining region and counter is destroyed
  void tornDown() {
    cellProxy.teardown();
    if (endMode == END_DESTROY) wProxy[0].destroyNow();
    if (endMode == END_DELETE) wProxy[1].destroyNow();
  }
  void destroyed() {
    const int expected = 2 * nCells() + (endMode == END_DESTROY ? 2 : 1);
    if (++destroys == expected) CkStartQD(CkCallback(CkIndex_Main::finished(), thisProxy));
  }
  void finished() { ctlProxy.report(); }

  void report(CkReductionMsg* m) {
    const long* c = (const long*)m->getData();
    const bool direct = !CkPersistentMessageMode();
    const long owners = nCells() + 2, migrations = CkNumPes() > 1 ? owners * numSteps : 0;
    CkPrintf("region_quiet: count requests %ld, held arrivals %ld, holds for counts or contributions %ld, holds for "
             "transfers in flight %ld, device contents copied out %ld and in %ld, writes applied by message %ld\n",
             c[C_REQUESTS], c[C_HELD], c[C_HOLD_COUNTS], c[C_HOLD_TRANSFERS], c[C_OUT], c[C_IN], c[C_MSG]);
    if (direct && (c[C_REQUESTS] != migrations || c[C_HELD] != migrations))
      CkAbort("region_quiet: %ld count requests and %ld held arrivals, expected %ld each (%ld owners, %d steps)\n",
              c[C_REQUESTS], c[C_HELD], migrations, owners, numSteps);
    if (!direct && (c[C_REQUESTS] != 0 || c[C_HELD] != 0 || c[C_MSG] == 0))
      CkAbort("region_quiet: under +region_messages %ld count requests, %ld held arrivals and %ld writes applied by "
              "message\n", c[C_REQUESTS], c[C_HELD], c[C_MSG]);
    const long copies = deviceHalo && CkNumPes() > 1 ? (long)nCells() * numSteps : 0;
    if (c[C_OUT] != copies || c[C_IN] != copies)
      CkAbort("region_quiet: device contents copied out %ld and in %ld times, expected %ld\n", c[C_OUT], c[C_IN],
              copies);
    delete m;
    CkPrintf("region_quiet: PASS\n");
    CkExit();
  }
};

class Ctl : public CBase_Ctl {
  CkTarget wt[2];
  std::vector<uint8_t> wsrc[2];
  bool wrote = false;

 public:
  Ctl() {
    // groupwrite: the write comes as PE 0's first quiet step starts
    if (refuseMode == REFUSE_GROUPWRITE && CkMyPe() == 0)
      CkSyncBarrier::object()->addBeginReceiver([this] { thisProxy[CkMyPe()].writeNow(); });
  }

  // -start group and inflight: the last PE's branch, once every cell contributed
  void quiet() {
    if (startMode == START_GROUP)
      CkStartQuietStep(CkCallback(CkIndex_Cell::afterStep(), cellProxy));
    else
      CkStartQuietStep(CkCallback(CkIndex_Main::stepDone(), mainProxy));
  }

  void takeW(int j, CkTarget t) {
    wt[j] = t;
    wsrc[j].resize(faceBytes);
    fill(wsrc[j].data(), faceBytes, 1000 + j, 0);
    CkPut(wt[j], wsrc[j].data(), faceBytes, CkPutOpts().done(CkCallback(CkIndex_Ctl::wPutDone(), thisProxy[CkMyPe()])));
  }
  void wPutDone() { mainProxy.ready(); }

  void writeNow() {
    if (wrote) return;
    wrote = true;
    if (!inQuietStep()) CkAbort("region_quiet: groupwrite: the write ran outside the quiet step\n");
#if CMK_ERROR_CHECKING
    CkPut(wt[0], wsrc[0].data(), faceBytes);
    CkAbort("region_quiet: groupwrite: a group's write during the quiet step did not abort\n");
#else
    CkAbort("region_quiet: groupwrite skipped (no error checking): CkPut: called on PE %d during a quiet step "
            "[combo M146]\n", CkMyPe());
#endif
  }

  void report() {
    const CkPersistentMigrationCounts& m = CkPersistentMigrationCountsHere();
    long c[C_N];
    c[C_REQUESTS] = (long)m.countRequests;
    c[C_HELD] = (long)m.heldArrivals;
    c[C_HOLD_COUNTS] = (long)m.holdCounts;
    c[C_HOLD_TRANSFERS] = (long)m.holdTransfers;
    c[C_OUT] = (long)m.deviceCopiesOut;
    c[C_IN] = (long)m.deviceCopiesIn;
    c[C_MSG] = (long)m.msgApplied;
    contribute(sizeof(c), c, CkReduction::sum_long, CkCallback(CkIndex_Main::report(NULL), mainProxy));
  }
};

class Cell : public CBase_Cell {
  int round = 0, prevPe = -1, got = 0, steps = 0;
  bool jmPut = false;
  CkRegion H;
  CkCounter C;
  CkTarget outs[4];  // outs[s]: the piece of the neighbour on side s that this cell writes
  std::vector<uint8_t> src;

  // mock device memory is host memory: read directly
  const uint8_t* piece(int s) const { return (const uint8_t*)H.data() + (size_t)s * faceBytes; }
  void checkHalo(int k, const char* where) {
    for (int s = 0; s < 4; s++) check(piece(s), faceBytes, neighbour(thisIndex, s), k, where);
  }

 public:
  Cell() {
    usesAtSync = false;
    const size_t n = 4 * (size_t)faceBytes;
    H = deviceHalo ? CkRegion::alloc(n, CkMem::Device, CkMyRank() % 2) : CkRegion::alloc(n);
    memset(H.data(), 0, n);
    for (int s = 0; s < 4; s++) H.addPiece((size_t)s * faceBytes, faceBytes);
    const CkCallback action = startMode == START_INFLIGHT ? CkCallback(CkIndex_Main::landed(NULL), mainProxy)
                                                          : CkCallback(CkIndex_Cell::halo(NULL), thisProxy[thisIndex]);
    C = CkCounter(4, action);
    for (int s = 0; s < 4; s++) {
      const int j = neighbour(thisIndex, s);
      thisProxy[j].take(opposite(s), H.target(s, C, thisProxy[j]));  // cellProxy is not set yet here
    }
  }
  Cell(CkMigrateMessage* m) : CBase_Cell(m) {}

  void pup(PUP::er& p) override {
    p | round;
    p | prevPe;
    p | got;
    p | steps;
    p | jmPut;
    p | H;
    p | C;
    for (int s = 0; s < 4; s++) p | outs[s];
    p | src;
  }

  void ckJustMigrated() override {
    CBase_Cell::ckJustMigrated();
    if (refuseMode != REFUSE_JUSTMIGRATED || thisIndex != 0 || jmPut) return;
    jmPut = true;
    if (!inQuietStep()) CkAbort("region_quiet: justmigrated: the migration came outside the quiet step\n");
#if CMK_ERROR_CHECKING
    CkPut(outs[0], src.data(), faceBytes);
    CkAbort("region_quiet: justmigrated: a put in ckJustMigrated during the quiet step did not abort\n");
#else
    CkAbort("region_quiet: justmigrated skipped (no error checking): CkPut: called on PE %d during a quiet "
            "step [combo M146]\n", CkMyPe());
#endif
  }

  void take(int side, CkTarget t) {
    outs[side] = t;
    if (++got == 4) mainProxy.ready();
  }

  void iterate(int k) {
    if (inQuietStep()) CkAbort("region_quiet: cell %d iterated during a quiet step\n", thisIndex);
    round = k;
    prevPe = CkMyPe();
    src.resize(faceBytes);
    fill(src.data(), faceBytes, thisIndex, k);
    for (int s = 0; s < 4; s++) CkPut(outs[s], src.data(), faceBytes);
    if (startMode == START_INFLIGHT)
      contribute(CkCallback(CkReductionTarget(Ctl, quiet), ctlProxy[CkNumPes() - 1]));
  }

  // C's action (-start qd and group)
  void halo(CkDataMsg* m) {
    uint32_t r;
    memcpy(&r, m->getData(), sizeof(r));
    delete m;
    if ((int)r != round) CkAbort("region_quiet: cell %d: round %u completed in iteration %d\n", thisIndex, r, round);
    checkHalo(round, "the halo at its counter's action");
    C.rearm(4);
    if (startMode == START_GROUP) contribute(CkCallback(CkReductionTarget(Ctl, quiet), ctlProxy[CkNumPes() - 1]));
  }

  // after done of the step that followed iteration `round`
  void afterStep() {
    if (inQuietStep()) CkAbort("region_quiet: cell %d: done ran while its PE's quiet step is in flight\n", thisIndex);
    steps++;
    if (steps != round) CkAbort("region_quiet: cell %d: step %d after iteration %d\n", thisIndex, steps, round);
    if (startMode == START_GROUP && thisIndex == 0 && steps == numSteps) endActions();
    if (CkNumPes() > 1 && CkMyPe() != (prevPe + 1) % CkNumPes())
      CkAbort("region_quiet: cell %d is on PE %d after step %d, expected PE %d (RotateLB)\n", thisIndex, CkMyPe(),
              steps, (prevPe + 1) % CkNumPes());
    checkHalo(round, "the halo after the quiet step");
    if (startMode == START_INFLIGHT) {
      if (C.value() > 0)
        CkAbort("region_quiet: cell %d: %d contributions missing after step %d\n", thisIndex, C.value(), steps);
      C.rearm(4);
    }
    if (C.value() != 4)
      CkAbort("region_quiet: cell %d: counter at %d after step %d, expected 4\n", thisIndex, C.value(), steps);
    if (CkNumPes() > 1 && !CkPersistentMessageMode())
      for (int s = 0; s < 4; s++) {
        uint32_t epoch = 0;
        if (CkTargetStateForTest(outs[s], &epoch) < 0 || (int)epoch != steps)
          CkAbort("region_quiet: cell %d: its target into cell %d has the owner's epoch %u after step %d: the access "
                  "update had not come before done\n",
                  thisIndex, neighbour(thisIndex, s), epoch, steps);
      }
    contribute(CkCallback(CkReductionTarget(Main, next), mainProxy));
  }

  void teardown() {
    const CkCallback cb(CkIndex_Main::destroyed(), mainProxy);
    H.destroy(cb);
    C.destroy(cb);
  }
};

class W : public CBase_W {
  CkRegion R;
  bool destroyed = false;

 public:
  W() {
    usesAtSync = false;
    R = CkRegion::alloc(faceBytes);
    memset(R.data(), 0, faceBytes);
    R.addPiece(0, faceBytes);
    ctlProxy[0].takeW(thisIndex, R.target(0, ctlProxy[0]));
  }
  W(CkMigrateMessage* m) : CBase_W(m) {}
  void pup(PUP::er& p) override {
    p | R;
    p | destroyed;
  }
  void destroyNow() {
    if (destroyed) CkAbort("region_quiet: W[%d] destroyed twice\n", thisIndex);
    destroyed = true;
    check((const uint8_t*)R.data(), faceBytes, 1000 + thisIndex, 0, "W's region");
    R.destroy(CkCallback(CkIndex_Main::destroyed(), mainProxy));
  }
};

#include "region_quiet.def.h"
