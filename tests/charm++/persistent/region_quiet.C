/* region_quiet: regions and counters at quiet steps (CkStartQuietStep; the
 * manual's "Quiet steps"; doc/internals/persistent-family.md, Quiet steps).
 * No element calls AtSync: the program stops its elements and starts the step.
 *
 * Usage: region_quiet [MODE] [-start qd|group|inflight] [-steps S] [-nx X]
 *                     [-ny Y] [-bytes B] [-device] [-end both|delete|destroy]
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
 *                    CkStartQuietStep with done on Main, which broadcasts
 *                    afterStep.
 *   -start inflight  Writes in flight at the call (direct mode): every
 *                    cell contributes right after its puts, so Ctl's call can
 *                    come before the last puts have landed. C's action goes to
 *                    Main, a chare, which may run during the step; Main
 *                    broadcasts afterStep once done and every cell's round k
 *                    have come. An owner's migration waits for what its
 *                    origins report (count requests, step holds). Puts are in
 *                    flight at the call mostly with two processes, +nordma and
 *                    large B; the holds raised are printed. Under
 *                    +region_messages a write by message during the step
 *                    aborts (M146), so Ctl calls only once Main has seen every
 *                    round k (roundsLanded); datahold breaks that on purpose.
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
 * done (Main's stepDone, on PE 0 as done must be), W[0] is deleted by a
 * message (ckDestroy) and W[1] checks and destroys its region:
 * both migrated at the step, and their window after the arrival (Q36, Q41)
 * ended at their PE's resume (CkPersistentQuietStepResumed). -end delete or
 * -end destroy leaves the other one to the teardown. After quiescence every
 * region and counter is destroyed, and the PEs' counts are checked: in
 * direct mode with 2 PEs or more, one count request and one held arrival per
 * owner and step, none under +region_messages, and with -device one copy of
 * device contents out and one in per cell and step.
 *
 * Modes that must abort, with 2 PEs (error-checking builds; other builds
 * abort saying they skipped), each at one call site of the check, whose
 * call the abort names [combo M146]:
 *   groupwrite    the branch of Ctl on PE 0 writes into W[0]'s region from
 *                 an [inline] entry method called as its PE's first quiet
 *                 step starts (CkPut).
 *   justmigrated  cell 0's ckJustMigrated at the first step puts into a
 *                 neighbour's piece (CkPut). The same ckJustMigrated makes
 *                 the call of each of these modes instead:
 *     quiet_get             a get from that piece (CkGet)
 *     quiet_signal          a signal of its counter (CkSignal)
 *     quiet_release_region  H = CkRegion(): the handle of a live region
 *                           released
 *     quiet_release_counter C = CkCounter(): the same for a counter
 *     quiet_destroy_region  H.destroy(cb) (CkRegion::destroy)
 *     quiet_destroy_counter C.destroy(cb) (CkCounter::destroy)
 *     quiet_new_region      CkRegion::alloc (a new region; a new counter
 *                           passes the same check, runningRecord)
 *   quiet_ng_release  2 PEs in one process: nodegroup NG's branch owns a
 *                 region and a counter on PE 0, the node's first PE, which
 *                 ran its constructor; as PE 1's first quiet step starts,
 *                 PE 1 lets the region's handle go. The check is on PE 1,
 *                 where the program called, before the release is forwarded
 *                 to PE 0.
 *   quiet_ng_release_counter  the same with the counter's handle.
 *   datahold      -start inflight, +region_messages: PE 1 holds back the
 *                 first write to a cell that reaches it (an entry
 *                 ckPersistentData), and the first step starts only once it
 *                 is held. As PE 1's step starts, PE 1 hands it on: the
 *                 delivery check aborts, as the write was still in flight at
 *                 the call (CkPersistentQuietEntry).
 *
 * Modes that must pass:
 *   ngrelease     2 PEs in one process, the other side of quiet_ng_release:
 *                 PE 1 holds back its quietStart message of the first step,
 *                 so PE 0 is in the step and PE 1 is not (and no balancer
 *                 decides, so no element migrates). PE 0 asks PE 1 to let
 *                 NG's handles go, the region's and the counter's; PE 1 does
 *                 (not in a step: no abort) and forwards both releases to
 *                 PE 0, which handles them inside its step, unchecked, as a
 *                 forwarded destroy. PE 1 then tells PE 0, which waits, by
 *                 messages to itself, until its live count has dropped by
 *                 the two (checked inside its step), and only then lets PE 1
 *                 take its quietStart.
 *
 * Under +region_messages (make test-messages) the cells' and W's targets go
 * by messages: no count request, access update or window; -device prints
 * "skipped" (an array element's device region is refused, M94).
 *
 * tests/charm++/cuda/persistent builds this file with REGION_QUIET_RDSHIM and
 * its device calls (rdshim.h), so that -device regions are on each PE's
 * current device: a GPU, or the mock with GPU=mock there. Built here, a CUDA
 * or HIP build prints "skipped" for -device.
 */
#include "region_quiet.decl.h"
#include "ckpersistent-impl.h"  // CkPersistentUseMockDeviceForTest, CkPersistentMigrationCountsHere
#include "ck.h"  // _processHandler, _coreState: the held messages of ngrelease and datahold
#include "cksyncbarrier.h"
#ifdef REGION_QUIET_RDSHIM
#include "rdshim.h"
#endif
#include <cstdint>
#include <cstring>
#include <vector>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_Cell cellProxy;
/*readonly*/ CProxy_W wProxy;
/*readonly*/ CProxy_Ctl ctlProxy;
/*readonly*/ CProxy_NG ngProxy;
/*readonly*/ int nx;
/*readonly*/ int ny;
/*readonly*/ int faceBytes;
/*readonly*/ int numSteps;
/*readonly*/ int startMode;
/*readonly*/ int deviceHalo;
/*readonly*/ int endMode;
/*readonly*/ int refuseMode;
/*readonly*/ int probeMode;

enum { START_QD, START_GROUP, START_INFLIGHT };
enum { END_BOTH, END_DELETE, END_DESTROY };
enum {
  REFUSE_NONE, REFUSE_GROUPWRITE, REFUSE_JUSTMIGRATED, REFUSE_GET, REFUSE_SIGNAL, REFUSE_RELEASE_REGION,
  REFUSE_RELEASE_COUNTER, REFUSE_DESTROY_REGION, REFUSE_DESTROY_COUNTER, REFUSE_NEW_REGION, REFUSE_NG_RELEASE,
  REFUSE_NG_RELEASE_COUNTER, REFUSE_N
};
// each mode's name, and the call that its abort names
static const char* refuseNames[REFUSE_N] = {
    "", "groupwrite", "justmigrated", "quiet_get", "quiet_signal", "quiet_release_region", "quiet_release_counter",
    "quiet_destroy_region", "quiet_destroy_counter", "quiet_new_region", "quiet_ng_release",
    "quiet_ng_release_counter"};
static const char* refuseCalls[REFUSE_N] = {
    "", "CkPut", "CkPut", "CkGet", "CkSignal", "CkRegion (its handle released: assigned over or destroyed)",
    "CkCounter (its handle released: assigned over or destroyed)", "CkRegion::destroy", "CkCounter::destroy",
    "CkRegion::alloc", "CkRegion (its handle released: assigned over or destroyed)",
    "CkCounter (its handle released: assigned over or destroyed)"};
enum { PROBE_NONE, PROBE_NGRELEASE, PROBE_DATAHOLD };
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

// -device: the device of a cell's region on the calling PE
static int haloDevice() {
#ifdef REGION_QUIET_RDSHIM
  return rdCurrentDevice();
#else
  return CkMyRank() % 2;  // setMockDevice
#endif
}
// zeroes a cell's new region; the mock's device memory is host memory
static void zeroHalo(void* p, size_t n) {
#ifdef REGION_QUIET_RDSHIM
  if (deviceHalo) {
    rdClear(p, n, rdStream());
    rdSync(rdStream());
    return;
  }
#endif
  memset(p, 0, n);
}

static bool inQuietStep() { return LBManager::Object()->quietStepInFlight(); }
// A mode that must abort, in a build without error checking: abort saying it
// skipped, which the make row counts as skipped.
static void refuseSkipped() {
  CkAbort("region_quiet: %s skipped (no error checking): %s: called on PE %d during a quiet step [combo M146]\n",
          refuseNames[refuseMode], refuseCalls[refuseMode], CkMyPe());
}
static int nCells() { return nx * ny; }
// -start inflight under +region_messages, but for datahold: the step is
// declared once every write has landed.
static bool callsAfterLanding() {
  return startMode == START_INFLIGHT && CkPersistentMessageMode() && probeMode != PROBE_DATAHOLD;
}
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
    probeMode = PROBE_NONE;
    for (int k = 1; k < m->argc; k++) {
      const char* a = m->argv[k];
      const char* v = k + 1 < m->argc ? m->argv[k + 1] : "";
      const bool arg = k + 1 < m->argc;
      if (!strcmp(a, "-device")) {
        deviceHalo = 1;
        continue;
      }
      int r = REFUSE_GROUPWRITE;
      while (r < REFUSE_N && strcmp(a, refuseNames[r])) r++;
      if (r < REFUSE_N) {
        refuseMode = r;
        continue;
      }
      if (!strcmp(a, "ngrelease") || !strcmp(a, "datahold")) {
        probeMode = a[0] == 'n' ? PROBE_NGRELEASE : PROBE_DATAHOLD;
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
    if ((refuseMode != REFUSE_NONE || probeMode != PROBE_NONE) && CkNumPes() < 2)
      CkAbort("region_quiet: the modes need 2 PEs\n");
    const bool ng = refuseMode == REFUSE_NG_RELEASE || refuseMode == REFUSE_NG_RELEASE_COUNTER ||
                    probeMode == PROBE_NGRELEASE;
    if (ng && CkNodeSize(0) < 2)
      CkAbort("region_quiet: quiet_ng_release, quiet_ng_release_counter and ngrelease need 2 PEs in one process\n");
    if (probeMode == PROBE_DATAHOLD && (startMode != START_INFLIGHT || !CkPersistentMessageMode()))
      CkAbort("region_quiet: datahold needs -start inflight and +region_messages\n");
    if (deviceHalo) {
#if CMK_GPU && !defined(REGION_QUIET_RDSHIM)
      CkPrintf("region_quiet: skipped: a CUDA or HIP build installs the native device operations, not the mock this "
               "test runs under (tests/charm++/cuda/persistent runs -device on the GPU)\n");
      CkExit();
      return;
#endif
#ifdef REGION_QUIET_RDSHIM
      if (rdDeviceCount() == 0) {
        CkPrintf("region_quiet: skipped: process 0 sees no device\n");
        CkExit();
        return;
      }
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
    if (ng) ngProxy = CProxy_NG::ckNew();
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

  // done, on PE 0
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
    if (callsAfterLanding() && landedRounds[r] == nCells()) ctlProxy[CkNumPes() - 1].roundsLanded();
    maybeAfter();
  }

  void maybeAfter() {
    if (done == step && (startMode != START_INFLIGHT || landedRounds[step] == nCells())) cellProxy.afterStep();
  }

  // every cell checked its state after the step
  void next() {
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

// quiet_ng_release and ngrelease: the branch of node 0 owns a region on the
// PE that ran this constructor, the node's first (nodegroups made at startup
// are made by rank 0); any PE of the node may let its handle go (drop).
class NG : public CBase_NG {
  CkRegion R;
  CkCounter C;

 public:
  NG() {
    if (CkMyRank() != 0) CkAbort("region_quiet: the nodegroup's constructor ran on rank %d\n", CkMyRank());
    R = CkRegion::alloc(64);
    C = CkCounter(1);
  }
  void drop() {
    R = CkRegion();
    C = CkCounter();
  }
  void dropCounter() { C = CkCounter(); }
};

class Ctl : public CBase_Ctl {
  CkTarget wt[2];
  std::vector<uint8_t> wsrc[2];
  bool wrote = false;
  // ngrelease and datahold, on PE 1: the message held back, and whether the
  // one to hold has yet to come
  envelope* kept = nullptr;
  bool holding = false;
  bool firstStep = true;
  // datahold, on the last PE: the first step waits until the write is held
  bool dataIsHeld = false, quietWaiting = false;
  // callsAfterLanding, on the last PE: the iterations whose cells all
  // contributed, and those whose rounds all landed
  int contributed = 0, roundsDone = 0;
  // ngrelease, on PE 0: its live count before it asked PE 1 to let go
  int liveBefore = 0;

  // PE 1's Charm++ messages in ngrelease and datahold: the first one the mode
  // names is kept back (as in tests/charm++/ckpt_restart/ckpt_singleton.C).
  static bool toHold(envelope* env) {
    const int t = env->getMsgtype();
    if (probeMode == PROBE_NGRELEASE)  // this PE's copy, not a broadcast this PE passes on to its node
      return t == ForBocMsg && env->getEpIdx() == CkIndex_CkSyncBarrier::idx_quietStart(&CkSyncBarrier::quietStart);
    return t == ForArrayEltMsg && env->getEpIdx() == CkIndex_ArrayElement::idx_ckPersistentData_CkMessage() &&
           env->getArrayMgr() == (CkGroupID)cellProxy.ckGetArrayID();
  }
  static void holdHandler(void* msg, void* ck) {
    Ctl* c = ctlProxy.ckLocalBranch();
    envelope* env = (envelope*)msg;
    if (c->holding && toHold(env)) {
      c->holding = false;
      c->kept = env;
      if (probeMode == PROBE_DATAHOLD) ctlProxy[CkNumPes() - 1].dataHeld();
    } else {
      _processHandler(msg, (CkCoreState*)ck);
    }
  }
  // The held message runs now; one not come yet passes when it comes.
  void handOn() {
    envelope* env = kept;
    kept = nullptr;
    holding = false;
    if (env != nullptr) _processHandler(env, CkpvAccess(_coreState));
  }
  void startStep() { CkStartQuietStep(CkCallback(CkIndex_Main::stepDone(), mainProxy)); }

 public:
  Ctl() {
    CkSyncBarrier* b = CkSyncBarrier::object();
    // groupwrite: the write comes as PE 0's first quiet step starts
    if (refuseMode == REFUSE_GROUPWRITE && CkMyPe() == 0)
      b->addBeginReceiver([this] { thisProxy[CkMyPe()].writeNow(); });
    // quiet_ng_release(_counter): PE 1 lets the handle of PE 0's region
    // (counter) go as its first step starts
    if ((refuseMode == REFUSE_NG_RELEASE || refuseMode == REFUSE_NG_RELEASE_COUNTER) && CkMyPe() == 1)
      b->addBeginReceiver([] {
        if (!inQuietStep()) CkAbort("region_quiet: %s: the release ran outside the quiet step\n", refuseNames[refuseMode]);
#if CMK_ERROR_CHECKING
        if (refuseMode == REFUSE_NG_RELEASE) ngProxy.ckLocalBranch()->drop();
        else ngProxy.ckLocalBranch()->dropCounter();
        CkAbort("region_quiet: %s: the release on PE 1 during its quiet step did not abort\n", refuseNames[refuseMode]);
#else
        refuseSkipped();
#endif
      });
    // after startup, which sets the handler again (_processBufferedMsgs)
    if (probeMode != PROBE_NONE && CkMyPe() == 1) thisProxy[CkMyPe()].holdFirst();
    // ngrelease: PE 0, in its first step, asks PE 1, not in its step, to let the handle go
    if (probeMode == PROBE_NGRELEASE && CkMyPe() == 0)
      b->addBeginReceiver([this] {
        if (firstStep) {
          liveBefore = CkPersistentLiveCount();
          thisProxy[1].ngRelease();
        }
        firstStep = false;
      });
    // datahold: PE 1 hands the held write on as its first step starts
    if (probeMode == PROBE_DATAHOLD && CkMyPe() == 1)
      b->addBeginReceiver([this] {
        if (firstStep) handOnData();
        firstStep = false;
      });
  }

  // Before iteration 1: quiescence waits for this message.
  void holdFirst() {
    holding = true;
    CmiNumberHandlerEx(_charmHandlerIdx, holdHandler, CkpvAccess(_coreState));
  }

  // -start group and inflight: the last PE's branch, once every cell contributed
  void quiet() {
    if (probeMode == PROBE_DATAHOLD && !dataIsHeld) {
      quietWaiting = true;
      return;
    }
    if (callsAfterLanding() && ++contributed > roundsDone) return;
    startStep();
  }
  // callsAfterLanding: every cell's round of this iteration has landed (Main)
  void roundsLanded() {
    if (++roundsDone == contributed) startStep();
  }
  // datahold: PE 1 holds the write
  void dataHeld() {
    dataIsHeld = true;
    if (quietWaiting) startStep();
    quietWaiting = false;
  }
  // the delivery aborts (error-checking builds)
  void handOnData() {
    if (kept == nullptr) CkAbort("region_quiet: datahold: no write held back as PE 1's quiet step started\n");
    if (!inQuietStep()) CkAbort("region_quiet: datahold: PE 1 is not in its quiet step\n");
#if CMK_ERROR_CHECKING
    handOn();
    CkAbort("region_quiet: datahold: the write delivered inside PE 1's quiet step did not abort\n");
#else
    CkAbort("region_quiet: datahold skipped (no error checking): ckPersistentData: a put, signal or get request "
            "by message reached array element (held) on PE %d during a quiet step [combo M146]: it was still in "
            "flight at CkStartQuietStep\n", CkMyPe());
#endif
  }

  // ngrelease, on PE 1, whose quietStart is held back
  void ngRelease() {
    if (inQuietStep()) CkAbort("region_quiet: ngrelease: PE 1 is in its quiet step\n");
    ngProxy.ckLocalBranch()->drop();  // forwarded to PE 0
    thisProxy[0].ngReleased();
  }
  // PE 0: PE 1 has let both handles go; waits until their teardowns here are
  // complete, inside the step (nothing else on PE 0 changes its live count:
  // no balancer decides while PE 1 holds its quietStart)
  void ngReleased() {
    if (!inQuietStep()) CkAbort("region_quiet: ngrelease: PE 0 is not in its quiet step\n");
    const int live = CkPersistentLiveCount();
    if (live > liveBefore - 2) {
      thisProxy[0].ngReleased();
      return;
    }
    if (live != liveBefore - 2)
      CkAbort("region_quiet: ngrelease: PE 0's live count went from %d to %d, expected %d\n", liveBefore, live,
              liveBefore - 2);
    CkPrintf("region_quiet: ngrelease: PE 1 let the handles of PE 0's nodegroup region and counter go before its "
             "quiet step, and PE 0 tore both down inside its step\n");
    thisProxy[1].startHeld();
  }
  void startHeld() { handOn(); }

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
    refuseSkipped();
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

  // the mock's device memory is host memory, read directly; a GPU's is copied out first
  void checkHalo(int k, const char* where) {
    const uint8_t* h = (const uint8_t*)H.data();
#ifdef REGION_QUIET_RDSHIM
    std::vector<uint8_t> copy;
    if (deviceHalo) {
      copy.resize(4 * (size_t)faceBytes);
      rdCopyToHost(copy.data(), h, copy.size());
      h = copy.data();
    }
#endif
    for (int s = 0; s < 4; s++) check(h + (size_t)s * faceBytes, faceBytes, neighbour(thisIndex, s), k, where);
  }

 public:
  Cell() {
    usesAtSync = false;
    const size_t n = 4 * (size_t)faceBytes;
    H = deviceHalo ? CkRegion::alloc(n, CkMem::Device, haloDevice()) : CkRegion::alloc(n);
    zeroHalo(H.data(), n);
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

  // justmigrated and the quiet_ modes after it: cell 0's call at the first step
  void ckJustMigrated() override {
    CBase_Cell::ckJustMigrated();
    if (refuseMode < REFUSE_JUSTMIGRATED || refuseMode > REFUSE_NEW_REGION || thisIndex != 0 || jmPut) return;
    jmPut = true;
    if (!inQuietStep())
      CkAbort("region_quiet: %s: the migration came outside the quiet step\n", refuseNames[refuseMode]);
#if CMK_ERROR_CHECKING
    std::vector<uint8_t> got(faceBytes);
    switch (refuseMode) {
      case REFUSE_JUSTMIGRATED: CkPut(outs[0], src.data(), faceBytes); break;
      case REFUSE_GET: CkGet(got.data(), faceBytes, outs[0]); break;
      case REFUSE_SIGNAL: CkSignal(outs[0]); break;
      case REFUSE_RELEASE_REGION: H = CkRegion(); break;
      case REFUSE_RELEASE_COUNTER: C = CkCounter(); break;
      case REFUSE_DESTROY_REGION: H.destroy(CkCallback(CkCallback::ignore)); break;
      case REFUSE_DESTROY_COUNTER: C.destroy(CkCallback(CkCallback::ignore)); break;
      default: {
        CkRegion r = CkRegion::alloc(64);
      }
    }
    CkAbort("region_quiet: %s: the call in ckJustMigrated during the quiet step did not abort\n",
            refuseNames[refuseMode]);
#else
    refuseSkipped();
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
