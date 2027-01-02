/* region_async: owners and origins that migrate at any time, under
 * +region_messages (doc/internals/persistent-family.md, Message mode; matrix
 * cells P3, M24, M40, M42). Needs +region_messages and 2 PEs or more; arguments
 * that start with + are ignored (a repeated +region_messages).
 *
 * A ring of n elements of E (-n, at least 3; default 6). Element i owns a
 * region from CkRegion::alloc of three pieces of W ints: piece 0 written by
 * its left neighbor i-1, piece 1 by its right neighbor i+1, both counted by a
 * counter C of 2, and piece 2, the owner's published value, which the right
 * neighbor reads with CkGet through an uncounted target; and a counter S of 2
 * with counter-only targets, through which both neighbors signal. Round r =
 * 1..R (-r, default 12):
 *   - the owner writes g(i, r) into piece 2 and sends go(r) to both neighbors;
 *   - each neighbor j puts f(j, i, r) into its piece with .local of its own
 *     counter `sent` (of 1, AutoRearm: the source completion fires a round of
 *     it at once, whose action has not run when go returns), signals, and the
 *     right neighbor gets piece 2 with .done; once the get's bytes check, it
 *     sends getDone(r);
 *   - the owner checks both pieces' bytes in C's action, counts S's action,
 *     and waits for getDone(r): then round r+1.
 * Migrations, each to the next PE (without -lbasync; every = -every, default 3):
 *   - an owner calls migrateMe right after sending go(r) when (r + i) % every
 *     is 0: the round's puts, signals and get reach it forwarded, and C and S
 *     travel partly filled;
 *   - a neighbor migrates at once (ckMigrate) right after its put to its
 *     right owner when (r + j) % every is 2 and it has no get waiting: the
 *     round of `sent` has fired with its action not run (the hold for an
 *     action pending, alone; with -prio, then queued);
 *   - a neighbor migrates at once (ckMigrate) right after its get when
 *     (r + j) % every is 1:
 *     the get waits for its reply (the hold for gets: its reply writes into
 *     the element's memory) and the round of `sent` has fired with its action
 *     not run (the hold for an action pending: CmiCounterMove aborts on one);
 *     with -prio `sent` has a priority, and the action is then queued (the
 *     hold for a queued action);
 *   - at the end each element destroys its region and counters and migrates
 *     at once (ckMigrate), with the destroys in progress (the hold for a
 *     destroy).
 * With -lbasync (run with +LBAsync +balancer RotateLB) no element calls
 * migrateMe: each calls AtSyncStart() as its round 2 starts, keeps going, and
 * AtSyncWait() after its last round; the balancer moves every element while
 * rounds are in flight. A handshake keeps each element's round 2 open until
 * the balancer has moved it: its neighbors hold their round-2 puts, signals
 * and get into it until it sends them landed() from ckJustMigrated. The step
 * needs only that every element has called AtSyncStart, which each does as
 * its round 2 starts, so the holds cannot stop it. The run checks that the
 * balancer moved every element (ckJustMigrated) and that each was moved with
 * its own round in flight (started, not all of its puts, signals and get in;
 * counted in ckAboutToMigrate).
 * With -nostop (run with +balancer RotateLB, without +LBAsync; cell M42
 * noStopRegionsPost, elements that call AtSync and keep computing, as
 * quinoa's -n option does): as -lbasync, but each element calls the blocking
 * AtSync() as its round 2 starts and goes on with its rounds without waiting
 * for ResumeFromSync, so the balancer's step, a blocking one, migrates
 * elements that are not stopped. The same handshake and checks as -lbasync
 * (every element migrated by the balancer with its own round in flight), and
 * each element's ResumeFromSync runs exactly once; an element
 * that finishes its rounds before its ResumeFromSync contributes to the end
 * of the rounds from ResumeFromSync. Every migration of an owner with live
 * regions is at the step (the teardown's comes after the destroys), so the
 * run checks that no owner was packed outside a step, where the other modes
 * check that one was.
 * The teardown's migration stays.
 * A 120 s watchdog aborts a run that hangs (an action lost by a migration).
 * The counts of the run (summed over PEs: messages sent, applied and answered,
 * nothing dropped, the holds and the packs outside a step) are checked.
 *
 * With -delete (PEs 0 and 1 in one process; skipped otherwise): after the
 * ring, D[0] on PE 0 owns a region with a counter, whose target O[0] on PE 1
 * holds. Tally's branch keeps PE 0 busy until O[0] has issued K puts through
 * it (a flag in the process), then deletes D[0]: the puts reach a deleted
 * owner and are dropped at its home and counted (K, checked), its region's
 * destroy completes, and the run reaches quiescence.
 * -delete-get: as -delete, with one CkGet instead of the puts: it reaches
 * the deleted owner and aborts ("deleted before the get reached it").
 * -delete-origin-get (PEs 0 to 2 in one process; skipped otherwise): D[0]
 * on PE 2, O[0] on PE 1. Tally's branch on PE 2 spins from before O[0]'s
 * CkGet until O's array is gone on PE 1 (a flag Tally's branch there sets
 * once CkArrayGoneHere); Main destroys O's array right after the get. The
 * reply reaches PE 1 after its origin was deleted and is dropped (msgDropped
 * 1, no reply received, the get's .done never runs).
 * -delete-origin-get-local: as -delete-origin-get, but the get names in
 * .local a counter of O[0] (`mine`, of 1), which O[0]'s destructor destroys
 * as its array is destroyed: the deletion stops that destroy waiting for the
 * reply it drops, so the destroy completes (its callback, checked) and the run
 * reaches quiescence; the counter never fires. The destructor also checks
 * that destroy() did not start a wait for .local (localHeld unchanged).
 * -local-get-msgs (layout of -delete-origin-get, nothing deleted): O[0]
 * makes a counter `mine` (of kSig + 2, so it never fires) and a counter-only
 * target of it for itself, signals itself kSig times through it, and once
 * those are applied (kSig contributions, each counted in mine's expected)
 * gets from D[0] with .local(&mine) while Tally's branch keeps PE 2 busy,
 * then destroys mine. The destroy's detach to O[0] itself is handled at once;
 * once its reply, a Converse message to PE 1, is handled, mine's destroy
 * compares its landed count (kSig) with expected kSig + 1 .local issued and
 * waits (localHeld rises by 1). O[0]'s checkHeld waits for that (sending
 * itself again), then releases PE 2, and the get's reply lands; mine's
 * destroy callback checks that the reply came first. Checked after
 * quiescence: nothing dropped, one reply received. Without the expected
 * count of applied messages the destroy completes before the get's reply
 * and its callback aborts.
 * -destroy-get (PEs 0 and 1 in one process): Tally's branch keeps PE 0 busy
 * (D[0] is neither deleted nor answering, so O[0] hears nothing of its
 * region's destroy) while O[0] on PE 1 gets through the target and destroys
 * D's whole array: the destruction on PE 1 finds the get not completed, its
 * region not destroyed, and aborts there ("whose array was destroyed before
 * the get completed").
 * -gone-get: as -destroy-get, but O[0] destroys D's array first and gets once
 * the destruction has run on PE 1: the get aborts there ("whose array is
 * destroyed where the get is issued").
 * -reinsert: as -delete, but Tally's branch deletes D[0] and inserts a new
 * D[0] on PE 0 (a region and a counter of its own, no target) before O[0]
 * puts, then O[0] puts K times through the old target: each put reaches the
 * new element, whose record is not the one the target names (incarnation),
 * and is dropped (K, checked); the new D[0]'s counter never fires (its
 * action aborts) and its region's bytes stay 0 (checked after quiescence).
 * -reinsert-get: as -reinsert, with one CkGet instead of the puts: it reaches
 * the new element, whose record is not the one the target names, and aborts
 * ("deleted, and a new element made at its index, before the get reached
 * it").
 *
 * -device (a build without CUDA or HIP; the mock device operations): each
 * owner's region is device memory (CkRegion::alloc on device 0). In odd
 * rounds a neighbor puts from device memory with a stream and the right one
 * gets into device memory with a stream; in even rounds both use host memory
 * and no stream. So every put and get is copied into or out of the region at
 * the owner, a device source at the origin before its message, and a get's
 * reply into device memory (Message mode, "Device regions"). The run also
 * checks that copies were made and, without -lbasync or -nostop, that a
 * migration was held for transfers in flight (the neighbor's ckMigrate right
 * after a put). With -nostop (M42 under +region_messages) the round-2 puts
 * into an element's device region, and the get from it, are copied at its
 * new PE.
 *
 * -async-held (mock device operations; 2 PEs; run with +balancer
 * GreedyCentralLB, a CentralLB strategy, since TreeLB refuses the arrival of
 * an element that joined with AtSync(0)): 4 elements on PE 0, each owning a
 * device region and reporting a heavy load, join with AtSync(0) and close
 * their window (ReadyMigrate(false)), so the migrations the balancer orders
 * are buffered past the step's resume; at ResumeFromSync each reopens it and
 * an ordered migration leaves. Each joined the step when its migration was
 * ordered, so M122 must not refuse it (cell M24 under +region_messages): the
 * migrations are counted, at least one is required, and at least one owner
 * must have been packed outside a step (packsAsync). With -late each element makes its
 * device region, its first record, only in ResumeFromSync, after the order:
 * it is still the element that joined (the join is recorded on the element,
 * not on its records).
 *
 * -gate <kind> (mock device operations; 2 PEs): one check each, mostly of a
 * hold, with the test gate (CkPersistentGateCopiesForTest) holding one kind
 * of copy's next step and the hook (CkPersistentCopyParkedHookForTest,
 * installed in every process) saying when it is held; no ring. X[0] on PE 0
 * owns a device region of one piece, with a counter of 1; X[1] on the last PE
 * is its origin. Each mode fails without what it checks:
 *   owner   X[1] puts; the owner's copy is held on PE 0; X[0] then calls
 *           ckMigrate: the migration must be held (Transfers, heldBy's
 *           msgCopies) until the copy completes, the action checks the bytes,
 *           and the bytes are at the new PE (without the hold the migration
 *           leaves inside ckMigrate: the test crashes there, or the
 *           completion finds no owner record)
 *   ownerget  X[1] gets into host memory; the owner's copy out of its region
 *           is held; X[0] calls ckMigrate: held the same way until the reply
 *           has been sent from the copy
 *   origin  X[1] puts from device memory with .local; its copy to the pinned
 *           buffer is held on its PE; the hook checks that .local has not
 *           run yet (it completes at the copy's next step); X[1] then calls
 *           ckMigrate, held until the message is sent. Here .local's counter
 *           alone (Contributions) would hold the element too, so the hold of
 *           msgCopies has its own test, origin-done
 *   origin-done  no gate: X[1] puts from device memory with .done (no counter
 *           of its own) and calls ckMigrate in the same entry; the migration
 *           waits for the copy of the source, which X[1]'s destructor
 *           scribbles: without the hold X[0]'s action finds 0xEE bytes
 *   get     X[1] gets into device memory with .done; the reply's copy into
 *           it is held; X[1] calls ckMigrate: held (Gets) until the copy
 *           completes, and .done finds the bytes in dev, which X[1]'s pup
 *           carries (completed at the reply, the get would let X[1] migrate
 *           before the copy, and the bytes carried would be the old ones)
 *   streamorder  no gate: round 1 puts from device memory that only a copy
 *           queued on the put's stream before the CkPut fills; round 2 puts,
 *           at an offset inside the piece, from host memory that a copy on
 *           the stream fills. The action checks each round (a put that read
 *           its source at the call would carry zeros). Round 3 puts 0 bytes
 *           with the stream after a copy on it that sets a mark, while a get
 *           on another stream keeps device work outstanding: its .local
 *           counter must not have its contribution at the call, and must
 *           find the mark set when it has. Round 4 gets 0 bytes with the
 *           stream after a copy that sets a mark: its .done must find it set
 *           (here no other device work is outstanding, so without the wait
 *           the copy never runs: the check is of an absence)
 *   delete  X[1] puts; the owner's copy is held; X[0] is deleted; the gate
 *           opens once X[1] has answered the region's detach (and PE 0 has
 *           handled the reply), after checking that the region is not yet
 *           destroyed: its destroy waits for the copy (regionLanded's
 *           msgCopies), which completes, and the run reaches quiescence
 *   origin-gone  X[1]'s device put with .done is held as for origin; the
 *           hook destroys X's whole array: X[1]'s deletion aborts (M123: an
 *           origin's array destroyed before its transfers completed)
 *   origin-gone-get  the same with a get into device memory, held as for get
 *   self-gone  X[0] puts from device memory into its own region; that copy
 *           is held, and the hook deletes X[0] alone: aborts (M123)
 *   origin-after  no gate: X[1] puts from device memory with .done, then gets
 *           into device memory with .done, then destroys X's array: both
 *           transfers have completed, so it passes (fails if a copy's step
 *           leaves the origin's count raised)
 *   nostop  (run with +balancer RotateLB; cell M42 noStopRegionsPost with a
 *           device region) X[1] closes its PE's gate for its put's source
 *           copy, calls AtSync() and, in the same entry, puts from device
 *           memory with a stream and .done into X[0]'s region, then keeps
 *           running: it sends itself a message until the balancer's order
 *           for it is deferred (pendingMigrateTo), checks that a hold for
 *           transfers was raised (holdTransfers rose; migrationHolds) and
 *           opens the gate. X[0] joins the step with AtSync() too. Checked:
 *           X[0]'s action finds the bytes, both elements migrate at the step
 *           (no owner packed outside it) and each ResumeFromSync runs once.
 *           Without the hold at a step the migration of X[1] leaves with
 *           the copy in flight, and its pack aborts ("transfers are in
 *           flight")
 *   destroy-step  (run with +balancer RotateLB) X[1] puts; the owner's copy
 *           is held on PE 0; X[0] then destroys its region, whose destroy
 *           waits for the copy, and joins the step with AtSync(), as X[1]
 *           does after its put. X[0]'s migration at the step aborts at its
 *           pack with the text of a destroy in progress [combo M4], not
 *           that of the transfer in flight the destroy waits for
 */
#include "region_async.decl.h"
#include "ckpersistent-impl.h"  // CkPersistentMigrationCountsHere, the gate
#include "conv-region.h"        // CmiDeviceOpsMock
#include "cklocrec.h"           // CkLocRec::lbOrderedTo (-async-held)
#include <atomic>
#include <cstring>
#include <vector>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_E ring;
/*readonly*/ CProxy_Tally tally;
/*readonly*/ int nElems;
/*readonly*/ int nRounds;
/*readonly*/ int every;
/*readonly*/ int lbAsync;
/*readonly*/ int noStop;
/*readonly*/ int prio;
/*readonly*/ int delKind;  // -delete 0, -delete-get 1, -reinsert 2, -delete-origin-get 3, -destroy-get 4,
                          // -gone-get 5, -reinsert-get 6, -delete-origin-get-local 7, -local-get-msgs 8
/*readonly*/ int device;    // -device
/*readonly*/ int gateKind;  // -gate: GateOwner .. GateDelete; else -1
/*readonly*/ CProxy_X xProxy;
/*readonly*/ CProxy_Y yProxy;
/*readonly*/ int heldLate;  // -async-held -late: each Y makes its region after the order
static const int kHeld = 4;  // -async-held: elements
enum { GateOwner, GateOrigin, GateGet, GateDelete, GateOwnerGet, GateOriginDone, GateStreamOrder, GateOriginGone,
       GateOriginGoneGet, GateOriginAfter, GateSelfGone, GateNoStop, GateDestroyStep, kGateKinds };
static const char* kGates[] = {"owner",    "origin",      "get",         "delete",
                               "ownerget", "origin-done", "streamorder", "origin-gone",
                               "origin-gone-get", "origin-after", "self-gone", "nostop", "destroy-step"};

static const int W = 64;  // ints per piece
static const int K = 8;   // -delete: puts into the deleted owner
static const int kSig = 3;  // -local-get-msgs: signals O[0] sends itself through mine's target
static std::atomic<int> putsIssued{0}, ownerHeld{0}, newOwner{0}, originGone{0};

static int f(int j, int i, int r, int k) { return j * 1000003 + i * 1009 + r * 31 + k; }
static char strm;  // a mock stream: any pointer
static void* devAlloc(size_t n) { return CmiDeviceOpsMock()->allocDevice(n, 0); }

// -device and -gate: the mock device operations on every process
static bool argGiven(const char* a) {
  char** argv = CkGetArgv();
  for (int i = 1; argv[i] != nullptr; i++)
    if (!strcmp(argv[i], a) || (!strcmp(a, "-gate") && !strncmp(argv[i], "-gate=", 6))) return true;
  return false;
}
static void parkedHook(const CkObjId& obj, int kind);
static void detachReplied(const CkObjId&, const CkObjId&);
void useMockDevice() {
  setvbuf(stdout, nullptr, _IOLBF, 0);  // what was printed survives an abort
#if !CMK_GPU
  if (argGiven("-device") || argGiven("-gate") || argGiven("-async-held")) CkPersistentUseMockDeviceForTest();
  CkPersistentCopyParkedHookForTest = parkedHook;
  if (argGiven("delete") || argGiven("-gate=delete"))
    CkPersistentDetachReplyHookForTest = detachReplied;  // -gate delete, every process
#endif
}
static int g(int i, int r, int k) { return i * 7919 + r * 104729 + k; }
static int nextPe() { return (CkMyPe() + 1) % CkNumPes(); }
static bool byBalancer() { return lbAsync || noStop; }  // -lbasync, -nostop: the balancer migrates
// -delete-origin-get, -delete-origin-get-local, -local-get-msgs: O[0] on PE 1 gets from D[0] on PE 2
static bool originGet() { return delKind == 3 || delKind == 7 || delKind == 8; }

// The counts Main checks, in this order.
enum {
  kSent, kApplied, kReplies, kDropped, kGets, kPending, kQueued, kDestroys, kPacks, kLbMoves, kLbInFlight, kResumes,
  kTransfers, kCopies, kParked, kToDestroying, kN
};
static thread_local uint64_t lbMovesHere = 0;  // -lbasync, -nostop: elements the balancer moved
static thread_local uint64_t lbInFlightHere = 0;  // of those, moved with their own round in flight
static thread_local uint64_t resumesHere = 0;     // ResumeFromSync calls
static void countsHere(uint64_t* v) {
  const CkPersistentMigrationCounts& c = CkPersistentMigrationCountsHere();
  v[kSent] = c.msgSent;
  v[kApplied] = c.msgApplied;
  v[kReplies] = c.msgReplies;
  v[kDropped] = c.msgDropped;
  v[kGets] = c.holdGets;
  v[kPending] = c.holdPending;
  v[kQueued] = c.holdQueued;
  v[kDestroys] = c.holdDestroys;
  v[kPacks] = c.packsAsync;
  v[kLbMoves] = lbMovesHere;
  v[kLbInFlight] = lbInFlightHere;
  v[kResumes] = resumesHere;
  v[kTransfers] = c.holdTransfers;
  v[kCopies] = c.msgDeviceCopies;
  v[kParked] = c.msgCopiesParked;
  v[kToDestroying] = c.msgToDestroying;
}

// -gate delete: X[1] has answered the region's detach (on PE 1)
static void detachReplied(const CkObjId&, const CkObjId&) { tally[0].afterReply(); }

static void watchdog(void*, double) {
  fflush(stdout);
  CkAbort("region_async: FAIL: not finished after 120 s\n");
}

class Main : public CBase_Main {
  bool deleteMode = false, deletePhase = false, checked = false;
  bool mineGone = false;     // -delete-origin-get-local: the destroy of O[0]'s counter completed
  uint64_t ringReplies = 0;  // get replies of the ring phase
  CProxy_D dProxy;
  CProxy_O oProxy;

 public:
  Main(CkArgMsg* m) {
    nElems = 6;
    nRounds = 12;
    every = 3;
    lbAsync = 0;
    noStop = 0;
    prio = 0;
    delKind = 0;
    device = 0;
    gateKind = -1;
    heldLate = 0;
    for (int a = 1; a < m->argc; a++) {
      if (!strcmp(m->argv[a], "-n") && a + 1 < m->argc) nElems = atoi(m->argv[++a]);
      else if (!strcmp(m->argv[a], "-r") && a + 1 < m->argc) nRounds = atoi(m->argv[++a]);
      else if (!strcmp(m->argv[a], "-every") && a + 1 < m->argc) every = atoi(m->argv[++a]);
      else if (!strcmp(m->argv[a], "-lbasync")) lbAsync = 1;
      else if (!strcmp(m->argv[a], "-nostop")) noStop = 1;
      else if (!strcmp(m->argv[a], "-prio")) prio = 1;
      else if (!strcmp(m->argv[a], "-delete")) deleteMode = true;
      else if (!strcmp(m->argv[a], "-delete-get")) deleteMode = true, delKind = 1;
      else if (!strcmp(m->argv[a], "-delete-origin-get")) deleteMode = true, delKind = 3;
      else if (!strcmp(m->argv[a], "-delete-origin-get-local")) deleteMode = true, delKind = 7;
      else if (!strcmp(m->argv[a], "-local-get-msgs")) deleteMode = true, delKind = 8;
      else if (!strcmp(m->argv[a], "-reinsert")) deleteMode = true, delKind = 2;
      else if (!strcmp(m->argv[a], "-reinsert-get")) deleteMode = true, delKind = 6;
      else if (!strcmp(m->argv[a], "-destroy-get")) deleteMode = true, delKind = 4;
      else if (!strcmp(m->argv[a], "-gone-get")) deleteMode = true, delKind = 5;
      else if (!strcmp(m->argv[a], "-device")) device = 1;
      else if (!strcmp(m->argv[a], "-async-held")) asyncHeld = true;
      else if (!strcmp(m->argv[a], "-late")) heldLate = 1;
      else if ((!strcmp(m->argv[a], "-gate") && a + 1 < m->argc) || !strncmp(m->argv[a], "-gate=", 6)) {
        const char* kind = m->argv[a][5] == '=' ? m->argv[a] + 6 : m->argv[++a];  // -gate k, or -gate=k
        for (int k = 0; k < kGateKinds; k++)
          if (!strcmp(kind, kGates[k])) gateKind = k;
        if (gateKind < 0) CkAbort("region_async: -gate: unknown kind %s\n", kind);
      }
      else if (m->argv[a][0] != '+') CkAbort("region_async: unknown argument %s\n", m->argv[a]);
    }
    delete m;
    if (nElems < 3 || nRounds < 3 || every < 3) CkAbort("region_async: -n, -r and -every are at least 3\n");
    if (lbAsync && noStop) CkAbort("region_async: -lbasync and -nostop exclude each other\n");
    if (CkNumPes() < 2) CkAbort("region_async: needs 2 PEs or more\n");
    if (!CkPersistentMessageMode()) CkAbort("region_async: run it with +region_messages\n");
#if CMK_GPU
    if (device || gateKind >= 0) {
      CkPrintf("region_async: skipped: -device and -gate run under the mock device operations\n");
      CkExit();
      return;
    }
#endif
    if (gateKind >= 0) device = 1;
    mainProxy = thisProxy;
    tally = CProxy_Tally::ckNew();
    if (asyncHeld) {
      CkPrintf("region_async: -async-held: %d elements on PE 0, %d PEs\n", kHeld, CkNumPes());
      yProxy = CProxy_Y::ckNew();
      for (int i = 0; i < kHeld; i++) yProxy[i].insert(0);
      yProxy.doneInserting();
      yProxy.start();
      CcdCallFnAfter(watchdog, nullptr, 120000.0);
      return;
    }
    if (gateKind >= 0) {
      CkPrintf("region_async: -gate %s\n", kGates[gateKind]);
      // the owner's copy is held on its PE, PE 0 (this one)
      if (gateKind == GateOwner || gateKind == GateDelete || gateKind == GateDestroyStep)
        CkPersistentGateCopiesForTest(1u << CkCopyOwnerPut);
      if (gateKind == GateOwnerGet) CkPersistentGateCopiesForTest(1u << CkCopyOwnerGet);
      if (gateKind == GateSelfGone) CkPersistentGateCopiesForTest(1u << CkCopyPutSource);  // X[0]'s own put
      xProxy = CProxy_X::ckNew();
      xProxy[0].insert(0);
      xProxy[1].insert(CkNumPes() - 1);  // in another process with 2 processes
      xProxy.doneInserting();
      CcdCallFnAfter(watchdog, nullptr, 120000.0);
      return;
    }
    ring = CProxy_E::ckNew(nElems);
    CkPrintf("region_async: %d elements, %d rounds, every %d%s%s%s%s\n", nElems, nRounds, every,
             lbAsync ? ", -lbasync" : "", noStop ? ", -nostop" : "", prio ? ", -prio" : "", device ? ", -device" : "");
    ring.start();
    CcdCallFnAfter(watchdog, nullptr, 120000.0);
  }
  void roundsDone() { ring.teardown(); }
  void tornDown() { tally.report(); }
  void counted(CkReductionMsg* msg) {
    const uint64_t* v = (const uint64_t*)msg->getData();
    if (!deletePhase) {
      const uint64_t perRound = (uint64_t)nElems * nRounds;
      CkPrintf("region_async: sent %llu applied %llu replies %llu dropped %llu; holds: gets %llu pending %llu "
               "queued %llu destroys %llu; packs outside a step %llu; moved by the balancer %llu, with a round in "
               "flight %llu; ResumeFromSync %llu\n",
               (unsigned long long)v[kSent], (unsigned long long)v[kApplied], (unsigned long long)v[kReplies],
               (unsigned long long)v[kDropped], (unsigned long long)v[kGets], (unsigned long long)v[kPending],
               (unsigned long long)v[kQueued], (unsigned long long)v[kDestroys], (unsigned long long)v[kPacks],
               (unsigned long long)v[kLbMoves], (unsigned long long)v[kLbInFlight], (unsigned long long)v[kResumes]);
      // per owner and round: 2 puts, 2 signals, 1 get
      if (v[kSent] != 5 * perRound || v[kApplied] != 5 * perRound || v[kReplies] != perRound || v[kDropped] != 0)
        CkAbort("region_async: FAIL: message counts\n");
      if (!noStop && v[kPacks] == 0) CkAbort("region_async: FAIL: no owner migrated outside a step\n");
      if (noStop && v[kPacks] != 0)
        CkAbort("region_async: FAIL: -nostop: %llu owners were packed outside a step\n", (unsigned long long)v[kPacks]);
      if (!byBalancer() && (v[kGets] == 0 || v[kPending] == 0))
        CkAbort("region_async: FAIL: no migration held for a get or a pending action\n");
      if (!byBalancer() && prio && v[kQueued] == 0)
        CkAbort("region_async: FAIL: no migration held for a queued action\n");
      if (v[kDestroys] == 0) CkAbort("region_async: FAIL: no migration held for a destroy\n");
      if (device)
        CkPrintf("region_async: -device: %llu device copies; transfers held %llu\n", (unsigned long long)v[kCopies],
                 (unsigned long long)v[kTransfers]);
      if (device && v[kCopies] == 0) CkAbort("region_async: FAIL: -device: no device copies\n");
      if (device && !byBalancer() && v[kTransfers] == 0)
        CkAbort("region_async: FAIL: -device: no migration held for a device copy in flight\n");
      const char* mode = lbAsync ? "-lbasync" : "-nostop";
      if (byBalancer() && v[kLbMoves] != (uint64_t)nElems)
        CkAbort("region_async: FAIL: %s: %llu of %d elements were moved by the balancer\n", mode,
                (unsigned long long)v[kLbMoves], nElems);
      if (byBalancer() && v[kLbInFlight] != (uint64_t)nElems)
        CkAbort("region_async: FAIL: %s: %llu of %d balancer migrations happened with the element's round in "
                "flight\n", mode, (unsigned long long)v[kLbInFlight], nElems);
      if (noStop && v[kResumes] != (uint64_t)nElems)
        CkAbort("region_async: FAIL: -nostop: %llu ResumeFromSync calls for %d elements\n",
                (unsigned long long)v[kResumes], nElems);
      ringReplies = v[kReplies];
      delete msg;
      if (deleteMode) {
        const int lastPe = originGet() ? 2 : 1;
        if (CkNumPes() <= lastPe || CkNodeOf(lastPe) != CkNodeOf(0)) {
          CkPrintf("region_async: -delete skipped: PEs 0 to %d are not in one process\n", lastPe);
        } else {
          deletePhase = true;
          oProxy = CProxy_O::ckNew();
          oProxy[0].insert(1);
          oProxy.doneInserting();
          dProxy = CProxy_D::ckNew();
          dProxy[0].insert(oProxy.ckGetArrayID(), 0, originGet() ? 2 : 0);
          dProxy.doneInserting();
          return;  // deletedDone, once D[0] (or O's array) is gone
        }
      }
      CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
      return;
    }
    if (delKind == 8) {
      const uint64_t replies = v[kReplies] - ringReplies;
      CkPrintf("region_async: -local-get-msgs: dropped %llu, replies received %llu\n",
               (unsigned long long)v[kDropped], (unsigned long long)replies);
      if (v[kDropped] != 0 || replies != 1)
        CkAbort("region_async: FAIL: -local-get-msgs: dropped %llu, replies %llu (want 0, 1)\n",
                (unsigned long long)v[kDropped], (unsigned long long)replies);
    } else if (originGet()) {
      const uint64_t replies = v[kReplies] - ringReplies;
      CkPrintf("region_async: %s: dropped %llu, replies received %llu%s\n",
               delKind == 7 ? "-delete-origin-get-local" : "-delete-origin-get", (unsigned long long)v[kDropped],
               (unsigned long long)replies, delKind == 7 && mineGone ? "; the origin's counter destroyed" : "");
      if (v[kDropped] != 1 || replies != 0)
        CkAbort("region_async: FAIL: the get's reply to the deleted origin was not dropped\n");
      if (delKind == 7 && !mineGone)
        CkAbort("region_async: FAIL: -delete-origin-get-local: the destroy of the origin's counter did not complete\n");
    } else {
      CkPrintf("region_async: %s: dropped %llu of %d puts into the deleted owner\n",
               delKind == 2 ? "-reinsert" : "-delete", (unsigned long long)v[kDropped], K);
      if (v[kDropped] != (uint64_t)K) CkAbort("region_async: FAIL: dropped messages\n");
    }
    delete msg;
    CkPrintf("region_async: PASS\n");
    CkExit();
  }
  void deletedDone() { CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy)); }
  // -async-held: each element's end (moved: it migrated, arriving on pe)
  bool asyncHeld = false;
  int heldIn = 0, heldMoved = 0;
  void heldReport(int moved, int pe) {
    if (moved && pe == 0) CkAbort("region_async: FAIL: -async-held: a migration to PE 0, where it was\n");
    heldMoved += moved;
    if (++heldIn < kHeld) return;
    CkPrintf("region_async: -async-held%s: %d of %d elements migrated after the step's resume\n",
             heldLate ? " -late" : "", heldMoved, kHeld);
    if (heldMoved == 0) CkAbort("region_async: FAIL: -async-held: the balancer ordered no migration\n");
    tally.gateReport();  // gateCounted: the migrations left outside a step
  }
  // -gate: the mode's events (owner, get: the check and the arrival; origin:
  // also the source's completion), then quiescence and the counts
  int gateEvents = 0;
  void gateEvent() {
    // nostop: the held check, X[0]'s action, X[1]'s .done, two migrations and two ResumeFromSync
    const int want = gateKind == GateNoStop                                     ? 7
                     : gateKind == GateOrigin || gateKind == GateOriginDone ? 3
                     : gateKind == GateOriginAfter                          ? 1
                                                                            : 2;
    if (++gateEvents == want) CkStartQD(CkCallback(CkIndex_Main::gateQuiet(), thisProxy));
  }
  void gateQuiet() { tally.gateReport(); }
  void gateCounted(CkReductionMsg* msg) {
    const uint64_t* v = (const uint64_t*)msg->getData();
    if (asyncHeld) {  // the migrations were packed outside a step (packsAsync), after the step's resume
      CkPrintf("region_async: -async-held: %llu owners packed outside a step\n", (unsigned long long)v[kPacks]);
      if (v[kPacks] == 0) CkAbort("region_async: FAIL: -async-held: no owner was packed outside a step\n");
      delete msg;
      CkPrintf("region_async: PASS\n");
      CkExit();
      return;
    }
    CkPrintf("region_async: -gate %s: copies %llu, held %llu; holds: transfers %llu, gets %llu; to a destroying "
             "counter %llu\n",
             kGates[gateKind], (unsigned long long)v[kCopies], (unsigned long long)v[kParked],
             (unsigned long long)v[kTransfers], (unsigned long long)v[kGets], (unsigned long long)v[kToDestroying]);
    const uint64_t parked = gateKind == GateOriginDone || gateKind == GateStreamOrder || gateKind == GateOriginAfter ? 0 : 1;
    if (v[kParked] != parked)
      CkAbort("region_async: FAIL: -gate: %llu copies held, not %llu\n", (unsigned long long)v[kParked],
              (unsigned long long)parked);
    if (gateKind == GateGet ? v[kGets] == 0
                            : gateKind != GateDelete && gateKind != GateStreamOrder && gateKind != GateOriginAfter &&
                                  v[kTransfers] == 0)
      CkAbort("region_async: FAIL: -gate %s: no migration held\n", kGates[gateKind]);
    if (gateKind == GateNoStop && (v[kPacks] != 0 || v[kResumes] != 2))
      CkAbort("region_async: FAIL: -gate nostop: %llu owners packed outside the step, %llu ResumeFromSync calls "
              "(want 0, 2)\n", (unsigned long long)v[kPacks], (unsigned long long)v[kResumes]);
    delete msg;
    CkPrintf("region_async: PASS\n");
    CkExit();
  }
  // -delete-origin-get-local: the destroy O[0]'s destructor started
  void mineDestroyed() { mineGone = true; }
  // -delete-origin-get: O[0] has issued its get
  void destroyOrigins(CkArrayID oid) {
    CProxy_CkArray(oid).ckDestroy();
    tally[1].watchGone(oid);
  }
  void quiet() {
    if (deletePhase && delKind == 2 && !checked) {  // the new D[0]: nothing landed
      checked = true;
      dProxy[0].check();
      return;
    }
    if (deletePhase) {
      tally.report();
      return;
    }
    CkPrintf("region_async: PASS\n");
    CkExit();
  }
};

class D;
class Tally : public CBase_Tally {
 public:
  Tally() {}
  void report() {
    uint64_t v[kN];
    countsHere(v);
    contribute(sizeof(v), v, CkReduction::sum_ulong_long, CkCallback(CkIndex_Main::counted(NULL), mainProxy));
  }
  // -delete, on PE 0: keeps the PE busy from before O[0]'s first put until
  // D[0], here, is deleted, so that no put is delivered to it.
  void spin(CkArrayID d);
  // -reinsert, on PE 0: D[0] deleted and a new D[0] inserted here
  void reinsert(CkArrayID d, CkArrayID o);
  // -delete-origin-get, on D[0]'s PE: busy from before O[0]'s get until O's
  // array is gone on PE 1, so the get is answered after that (-destroy-get,
  // -gone-get: until D's array is gone on PE 1)
  void spinGet() {
    ownerHeld.store(1, std::memory_order_release);
    const double t0 = CkWallTimer();
    while (originGone.load(std::memory_order_acquire) == 0)
      if (CkWallTimer() - t0 > 30.0) CkAbort("region_async: FAIL: PE %d was not released in 30 s\n", CkMyPe());
  }
  void gateReport() {
    uint64_t v[kN];
    countsHere(v);
    contribute(sizeof(v), v, CkReduction::sum_ulong_long, CkCallback(CkIndex_Main::gateCounted(NULL), mainProxy));
  }
  // -gate delete, on PE 0: X[0] deleted while its copy is held
  void deleteOwner();
  // -gate delete, on PE 0, behind X[1]'s detach reply: one more pass of the
  // scheduler, then the gate opens
  void afterReply() { thisProxy[CkMyPe()].openGate(); }
  void openGate() {
    // X[0] is deleted; its region's destroy must still wait for the held copy
    if (CkPersistentLiveCount() == 0)
      CkAbort("region_async: FAIL: -gate delete: the region's destroy did not wait for its copy\n");
    CkPersistentGateCopiesForTest(0);
    CkStartQD(CkCallback(CkIndex_Main::gateQuiet(), mainProxy));
  }
  // -delete-origin-get, on PE 1
  void watchGone(CkArrayID o) {
    if (!CkArrayGoneHere(o)) {
      thisProxy[CkMyPe()].watchGone(o);
      return;
    }
    originGone.store(1, std::memory_order_release);
    mainProxy.deletedDone();
  }
};

class E : public CBase_E {
  CkRegion reg;
  CkCounter C, S, sent;
  std::vector<CkTarget> putT, sigT, getT;  // [side]: 0 the left owner, 1 the right owner
  int pub[W];                              // the get's destination (the left owner's piece 2)
  // -device: the sources (host, and device memory per side) and the get's
  // device destination; the device memory is this process's (mock), made
  // again after a migration
  int srcH[2][W];
  void* srcD[2] = {nullptr, nullptr};
  void* pubD = nullptr;
  bool pubOnDevice = false;  // the get in flight goes into pubD
  int r = 0;                               // the round this element runs as an owner
  int pubRound = 0;                        // the round of the get in flight
  bool putsOk = false, sigsOk = false, gotOk = false, finished = false, tearing = false;
  bool getWaiting = false;  // a get issued, its .done not run yet
  bool lbMoved = false;                    // -lbasync, -nostop: moved by the balancer
  // -lbasync, -nostop, for the owner on [side]: its landed() came (it has
  // been moved by the balancer); its go(round 2) came first and waits for it
  bool landedIn[2] = {false, false}, goHeld[2] = {false, false};
  bool resumed = false;                    // ResumeFromSync has run
  int targetsIn = 0, started = 0, sentRounds = 0, destroys = 0;

  int left() const { return (thisIndex + nElems - 1) % nElems; }
  int right() const { return (thisIndex + 1) % nElems; }
  int* piece(int k) const { return (int*)reg.data() + k * W; }
  CkCallback cb(int ep) const { return CkCallback(ep, thisProxy[thisIndex]); }

 public:
  void devBuffers() {
    if (!device) return;
    for (int k = 0; k < 2; k++) srcD[k] = devAlloc(W * sizeof(int));
    pubD = devAlloc(W * sizeof(int));
  }
  ~E() {
    for (void* p : {srcD[0], srcD[1], pubD})
      if (p != nullptr) CmiDeviceOpsMock()->freeDevice(p);
  }
  E() : putT(2), sigT(2), getT(2) {
    usesAtSync = byBalancer();
    devBuffers();
    reg = device ? CkRegion::alloc(3 * W * sizeof(int), CkMem::Device, 0) : CkRegion::alloc(3 * W * sizeof(int));
    for (int k = 0; k < 3; k++) reg.addPiece(k * W * sizeof(int), W * sizeof(int));
    C = CkCounter(2, cb(CkIndex_E::putsDone(NULL)), CkCounter::AutoRearm);
    S = CkCounter(2, cb(CkIndex_E::sigsDone(NULL)), CkCounter::AutoRearm);
    CkEntryOptions o;
    o.setPriority(-1);
    sent = CkCounter(1, cb(CkIndex_E::sentDone(NULL)), CkCounter::AutoRearm, prio ? &o : nullptr);
    // the left neighbor writes piece 0 and is the owner's side 1; the right
    // one writes piece 1, reads piece 2, and is its side 0
    CkOrigin lo(thisProxy[left()]), ro(thisProxy[right()]);
    thisProxy[left()].takeTargets(1, reg.target(0, C, lo), S.target(lo), CkTarget());
    thisProxy[right()].takeTargets(0, reg.target(1, C, ro), S.target(ro), reg.target(2, ro));
  }
  E(CkMigrateMessage*) : putT(2), sigT(2), getT(2) { devBuffers(); }

  void pup(PUP::er& p) {
    p | reg;
    p | C;
    p | S;
    p | sent;
    p | putT;
    p | sigT;
    p | getT;
    PUParray(p, pub, W);
    p | pubOnDevice;
    // -device: a get's .done can reach the element after its migration, which
    // its hold let go once the bytes were in pubD (mock memory: host memory)
    if (device) p((char*)pubD, W * sizeof(int));
    p | r;
    p | pubRound;
    p | putsOk;
    p | sigsOk;
    p | gotOk;
    p | getWaiting;
    p | finished;
    p | tearing;
    p | targetsIn;
    p | started;
    p | sentRounds;
    p | destroys;
    p | lbMoved;
    PUParray(p, landedIn, 2);
    PUParray(p, goHeld, 2);
    p | resumed;
  }
  void ckAboutToMigrate() override {
    ArrayElement::ckAboutToMigrate();
    // -lbasync, -nostop: the balancer's migration of an element whose own
    // round has started and not all of its puts, signals and get are in
    if (byBalancer() && !tearing && !lbMoved && r > 0 && !(putsOk && sigsOk && gotOk)) lbInFlightHere++;
  }
  void ckJustMigrated() override {
    ArrayElement::ckJustMigrated();
    if (!byBalancer() || tearing || lbMoved) return;
    lbMoved = true;
    lbMovesHere++;
    // its round 2 may now complete: it is the left neighbor's side 1 and the
    // right neighbor's side 0
    thisProxy[left()].landed(1);
    thisProxy[right()].landed(0);
  }
  // -lbasync, -nostop: the owner on `side` has been moved by the balancer
  void landed(int side) {
    landedIn[side] = true;
    if (!goHeld[side]) return;
    goHeld[side] = false;
    go(side, 2);
  }

  void takeTargets(int side, CkTarget put, CkTarget sig, CkTarget get) {
    putT[side] = put;
    sigT[side] = sig;
    getT[side] = get;
    targetsIn++;
    maybeStart();
  }
  void start() {
    started = 1;
    maybeStart();
  }
  void maybeStart() {
    if (started && targetsIn == 2 && r == 0) startRound(1);
  }

  void startRound(int round) {
    r = round;
    putsOk = sigsOk = gotOk = false;
    for (int k = 0; k < W; k++) piece(2)[k] = g(thisIndex, r, k);
    thisProxy[left()].go(1, r);
    thisProxy[right()].go(0, r);
    if (lbAsync && r == 2) AtSyncStart();
    if (noStop && r == 2) AtSync();  // and goes on without waiting for ResumeFromSync
    if (!byBalancer() && (r + thisIndex) % every == 0) migrateMe(nextPe());  // last: the element may leave here
  }

  // From the owner on `side` (0: the left neighbor, 1: the right one).
  void go(int side, int round) {
    if (!putT[side].valid()) {  // the owner's targets are still on their way (+randomized_msgq)
      thisProxy[thisIndex].go(side, round);
      return;
    }
    if (byBalancer() && round == 2 && !landedIn[side]) {  // until the owner's move (landed)
      goHeld[side] = true;
      return;
    }
    const int owner = side == 0 ? left() : right();
    int buf[W];
    // -device: from device memory with a stream in odd rounds, else from host
    // memory, which is read once the default stream's work is done (srcH)
    const bool odd = device && round % 2 == 1;
    int* src = !device ? buf : odd ? (int*)srcD[side] : srcH[side];
    for (int k = 0; k < W; k++) src[k] = f(thisIndex, owner, round, k);  // (mock device memory is host memory)
    CkPutOpts po = CkPutOpts().local(&sent);
    if (odd) po.stream(&strm);
    CkPut(putT[side], src, sizeof(buf), po);
    CkSignal(sigT[side]);
    if (side == 0) {
      pubRound = round;
      getWaiting = true;
      pubOnDevice = odd;
      CkPutOpts gopt = CkPutOpts().done(cb(CkIndex_E::gotPub()));
      if (odd) gopt.stream(&strm);
      CkGet(odd ? pubD : pub, sizeof(pub), getT[0], gopt);
      // at once (migrateMe would send itself a message, behind the action's)
      if (!byBalancer() && (round + thisIndex) % every == 1) ckMigrate(nextPe());  // last
    } else if (!byBalancer() && (round + thisIndex) % every == 2 && !getWaiting) {
      ckMigrate(nextPe());  // only the action of `sent` holds it; last
    }
  }
  void gotPub() {
    getWaiting = false;
    const int* got = pubOnDevice ? (const int*)pubD : pub;
    for (int k = 0; k < W; k++)
      if (got[k] != g(left(), pubRound, k))
        CkAbort("region_async: FAIL: element %d's get of round %d from element %d: int %d is %d, not %d\n", thisIndex,
                pubRound, left(), k, got[k], g(left(), pubRound, k));
    thisProxy[left()].getDone(pubRound);
  }

  void putsDone(CkDataMsg* m) {
    const uint32_t round = *(const uint32_t*)m->getData();
    delete m;
    if ((int)round != r) CkAbort("region_async: FAIL: element %d: C's round %u in round %d\n", thisIndex, round, r);
    for (int k = 0; k < W; k++) {
      if (piece(0)[k] != f(left(), thisIndex, r, k) || piece(1)[k] != f(right(), thisIndex, r, k))
        CkAbort("region_async: FAIL: element %d, round %d, int %d: %d %d\n", thisIndex, r, k, piece(0)[k],
                piece(1)[k]);
    }
    putsOk = true;
    next();
  }
  void sigsDone(CkDataMsg* m) {
    const uint32_t round = *(const uint32_t*)m->getData();
    delete m;
    if ((int)round != r) CkAbort("region_async: FAIL: element %d: S's round %u in round %d\n", thisIndex, round, r);
    sigsOk = true;
    next();
  }
  void getDone(int round) {
    if (round != r) CkAbort("region_async: FAIL: element %d: getDone(%d) in round %d\n", thisIndex, round, r);
    gotOk = true;
    next();
  }
  void next() {
    if (!putsOk || !sigsOk || !gotOk) return;
    if (r < nRounds) {
      startRound(r + 1);
      return;
    }
    finished = true;
    if (lbAsync) AtSyncWait();
    else if (!noStop || resumed) contribute(CkCallback(CkReductionTarget(Main, roundsDone), mainProxy));
  }
  void ResumeFromSync() {
    resumesHere++;
    if (noStop && resumed) CkAbort("region_async: FAIL: -nostop: element %d's ResumeFromSync ran twice\n", thisIndex);
    resumed = true;
    if (finished) contribute(CkCallback(CkReductionTarget(Main, roundsDone), mainProxy));
  }
  void sentDone(CkDataMsg* m) {
    delete m;
    sentRounds++;
    if (tearing && sentRounds == 2 * nRounds) doTeardown();
  }

  // Once every round of `sent` has run its action: destroys, and a migration
  // while they are in progress.
  void teardown() {
    tearing = true;
    if (sentRounds == 2 * nRounds) doTeardown();
  }
  void doTeardown() {
    if (sentRounds != 2 * nRounds) CkAbort("region_async: FAIL: element %d: %d rounds of sent\n", thisIndex, sentRounds);
    const CkCallback d = cb(CkIndex_E::destroyed());
    reg.destroy(d);
    C.destroy(d);
    S.destroy(d);
    sent.destroy(d);
    ckMigrate(nextPe());  // last: the element may leave here
  }
  void destroyed() {
    if (++destroys == 4) contribute(CkCallback(CkReductionTarget(Main, tornDown), mainProxy));
  }
};

// -delete
class O : public CBase_O {
  CkTarget t;
  int got[W];
  CkCounter mine;  // -delete-origin-get-local, -local-get-msgs: the get's .local
  CkTarget self;   // -local-get-msgs: mine's counter-only target, O[0] its own origin
  uint64_t appliedBase = 0, heldBase = 0, repliesBase = 0;  // -local-get-msgs: this PE's counts before

 public:
  O() {}
  O(CkMigrateMessage*) {}
  // -delete-origin-get-local: its array is destroyed with the get's reply
  // not yet come; the deletion has dropped the get, so the destroy completes.
  // mine has no target, so destroy() compares its landed count with what it
  // waits for before it returns (localHeld counts a wait for .local).
  ~O() {
    if (delKind != 7 || !mine.valid()) return;
    const uint64_t held = CkPersistentMigrationCountsHere().localHeld;
    mine.destroy(CkCallback(CkIndex_Main::mineDestroyed(), mainProxy));
    if (CkPersistentMigrationCountsHere().localHeld != held)
      CkAbort("region_async: FAIL: -delete-origin-get-local: the destroy of the deleted origin's counter waits for "
              "the .local completion of the get its deletion dropped\n");
  }
  // -local-get-msgs: once the kSig signals are applied here, the get, held on
  // D[0]'s PE until checkHeld, and mine's destroy
  void afterSignals() {
    if (CkPersistentMigrationCountsHere().msgApplied - appliedBase < (uint64_t)kSig) {
      thisProxy[thisIndex].afterSignals();
      return;
    }
    tally[2].spinGet();
    while (ownerHeld.load(std::memory_order_acquire) == 0) {
    }
    const CkPersistentMigrationCounts& k = CkPersistentMigrationCountsHere();
    heldBase = k.localHeld;
    repliesBase = k.msgReplies;
    CkGet(got, sizeof(got), t, CkPutOpts().local(&mine));
    mine.destroy(CkCallback(CkIndex_O::mineDone(), thisProxy[thisIndex]));
    thisProxy[thisIndex].checkHeld();
  }
  // once mine's destroy waits for the get (localHeld), releases D[0]'s PE
  void checkHeld() {
    const uint64_t held = CkPersistentMigrationCountsHere().localHeld - heldBase;
    if (held == 0) {  // the destroy's reply not yet handled
      thisProxy[thisIndex].checkHeld();
      return;
    }
    if (held != 1)
      CkAbort("region_async: FAIL: -local-get-msgs: %llu counter destroys waited for .local transfers (want 1)\n",
              (unsigned long long)held);
    originGone.store(1, std::memory_order_release);  // the get is answered
  }
  void mineDone() {
    if (CkPersistentMigrationCountsHere().msgReplies - repliesBase != 1)
      CkAbort("region_async: FAIL: -local-get-msgs: mine's destroy completed before the get's reply\n");
    mainProxy.deletedDone();
  }
  void gotLate() { CkAbort("region_async: FAIL: -delete-origin-get: the get completed at a deleted origin\n"); }
  void gotLateLocal(CkDataMsg* m) {
    delete m;
    CkAbort("region_async: FAIL: -delete-origin-get-local: the get's .local counter fired at a deleted origin\n");
  }
  void gotGone() { CkAbort("region_async: FAIL: the get through a target of a destroyed array completed\n"); }
  // -gone-get: once D's array is destroyed on this PE (-destroy-get: once it
  // is, PE 0 may go on: the run has not aborted)
  void getGone(CkArrayID d) {
    if (!CkArrayGoneHere(d)) {
      thisProxy[thisIndex].getGone(d);
      return;
    }
    if (delKind == 5)
      CkGet(got, sizeof(got), t, CkPutOpts().done(CkCallback(CkIndex_O::gotGone(), thisProxy[thisIndex])));
    originGone.store(1, std::memory_order_release);
  }
  // Waits until PE 0 spins (Tally::spin), or, for -reinsert, until the new
  // D[0] is made (Tally::reinsert), then puts (-delete-get: gets).
  void takeTarget(CkTarget target, CkArrayID d) {
    t = target;
    if (delKind == 8) {  // kSig messages applied to mine, then a .local get
      mine = CkCounter(kSig + 2);
      self = mine.target(CkOrigin(thisProxy[thisIndex]));
      appliedBase = CkPersistentMigrationCountsHere().msgApplied;
      for (int i = 0; i < kSig; i++) CkSignal(self);
      thisProxy[thisIndex].afterSignals();
      return;
    }
    if (originGet()) {  // a get in flight as O's array is destroyed
      if (delKind == 7) mine = CkCounter(1, CkCallback(CkIndex_O::gotLateLocal(NULL), thisProxy[thisIndex]));
      tally[2].spinGet();
      while (ownerHeld.load(std::memory_order_acquire) == 0) {
      }
      if (delKind == 7)
        CkGet(got, sizeof(got), t, CkPutOpts().local(&mine));
      else
        CkGet(got, sizeof(got), t, CkPutOpts().done(CkCallback(CkIndex_O::gotLate(), thisProxy[thisIndex])));
      mainProxy.destroyOrigins(thisProxy.ckGetArrayID());
      return;
    }
    if (delKind == 4 || delKind == 5) {  // D's array destroyed with a get not completed, or before a get
      tally[0].spinGet();
      while (ownerHeld.load(std::memory_order_acquire) == 0) {
      }
      if (delKind == 4)
        CkGet(got, sizeof(got), t, CkPutOpts().done(CkCallback(CkIndex_O::gotGone(), thisProxy[thisIndex])));
      CProxy_CkArray(d).ckDestroy();
      thisProxy[thisIndex].getGone(d);
      return;
    }
    const bool reinsert = delKind == 2 || delKind == 6;
    if (reinsert) tally[0].reinsert(d, thisProxy.ckGetArrayID());
    else tally[0].spin(d);
    std::atomic<int>& go = reinsert ? newOwner : ownerHeld;
    while (go.load(std::memory_order_acquire) == 0) {
    }
    int buf[W];
    if (delKind == 1 || delKind == 6) {
      CkGet(got, sizeof(got), t);  // aborts at the deleted owner's home, or at the new owner
    } else {
      for (int k = 0; k < K; k++) {
        for (int x = 0; x < W; x++) buf[x] = k * W + x;
        CkPut(t, buf, sizeof(buf));
      }
    }
    putsIssued.store(K, std::memory_order_release);
    if (delKind == 2) mainProxy.deletedDone();
  }
};

class D : public CBase_D {
  CkRegion reg;
  CkCounter c;

 public:
  // fresh (-reinsert): the new D[0], with no target
  D(CkArrayID id, int fresh) {
    CProxy_O o(id);
    reg = CkRegion::alloc(W * sizeof(int));
    reg.addPiece(0, W * sizeof(int));
    c = CkCounter(1, CkCallback(CkIndex_D::got(NULL), thisProxy[thisIndex]), CkCounter::AutoRearm);
    if (fresh) {
      memset(reg.data(), 0, W * sizeof(int));
      newOwner.store(1, std::memory_order_release);
      return;
    }
    o[0].takeTarget(reg.target(0, c, CkOrigin(o[0])), thisProxy.ckGetArrayID());
  }
  void check() {
    const int* v = (const int*)reg.data();
    for (int x = 0; x < W; x++)
      if (v[x] != 0) CkAbort("region_async: FAIL: -reinsert: int %d of the new D[0]'s region is %d\n", x, v[x]);
    CkPrintf("region_async: -reinsert: the new D[0]'s region is untouched\n");
    tally.report();
  }
  D(CkMigrateMessage*) {}
  void got(CkDataMsg* m) {
    delete m;
    CkAbort("region_async: FAIL: a put reached the owner -delete deletes, or the new one -reinsert makes\n");
  }
};

// -async-held (see the top of the file)
class Y : public CBase_Y {
  CkRegion reg;
  bool moving = false;

 public:
  Y() {
    usesAtSync = true;
    usesAutoMeasure = false;
    if (!heldLate) reg = CkRegion::alloc(W * sizeof(int), CkMem::Device, 0);
  }
  Y(CkMigrateMessage*) {}
  void pup(PUP::er& p) {
    p | reg;
    p | moving;
  }
  // every element is heavy and on PE 0: the balancer migrates some to PE 1
  void UserSetLBLoad() override { setObjTime(10.0); }
  // joins without waiting, its window closed: an ordered migration is buffered and
  // leaves only after the step's resume, at ReadyMigrate(true) below
  void start() {
    AtSync(0);
    ReadyMigrate(false);
  }
  void ResumeFromSync() override {
    // -late: its first region, so its first record, after the balancer's
    // order and before its buffered migration leaves; it had joined at the order
    if (heldLate && !reg.valid()) reg = CkRegion::alloc(W * sizeof(int), CkMem::Device, 0);
    const int to = getCkLocRec()->lbOrderedTo;
    if (to >= 0 && to != CkMyPe()) {
      moving = true;
      thisProxy[thisIndex].leave();  // an entry method, after which the buffered migration leaves
      return;
    }
    ReadyMigrate(true);
    mainProxy.heldReport(0, CkMyPe());
  }
  void leave() { ReadyMigrate(true); }
  void ckJustMigrated() override {
    ArrayElement::ckJustMigrated();
    if (moving) mainProxy.heldReport(1, CkMyPe());
    moving = false;
  }
};

// -gate (see the top of the file)
static int xv(int k) { return 4000 + k; }
class X : public CBase_X {
  CkRegion reg;
  CkCounter c, local;
  CkTarget t;
  int src[W];
  void* dev = nullptr;  // X[1]: the device source or destination (this process's mock memory),
                        // whose bytes its pup carries
  int round = 0;        // X[0], -gate streamorder: C's rounds
  uint64_t holdsBefore = 0;  // X[1], -gate nostop: holdTransfers on its PE before the step
  bool resumed = false;      // -gate nostop: ResumeFromSync has run

  CkCallback cbOf(int ep) const { return CkCallback(ep, thisProxy[thisIndex]); }
  void check(const int* v, int from, int to, int plus, const char* what) const {
    for (int k = from; k < to; k++)
      if (v[k] != xv(k) + plus)
        CkAbort("region_async: FAIL: -gate %s: %s: int %d is %d\n", kGates[gateKind], what, k, v[k]);
  }

 public:
  bool srcCompleted = false;  // X[1]: its put's .local or .done has run

  X() {
    usesAtSync = gateKind == GateNoStop || gateKind == GateDestroyStep;
    if (thisIndex == 1) {
      dev = devAlloc(sizeof(src));
      return;
    }
    reg = CkRegion::alloc(sizeof(src), CkMem::Device, 0);
    reg.addPiece(0, sizeof(src));
    if (gateKind == GateGet || gateKind == GateOwnerGet)
      for (int k = 0; k < W; k++) ((int*)reg.data())[k] = xv(k);  // the bytes the get reads (mock memory)
    // no action where an element of the array is deleted
    const bool deleted = gateKind == GateDelete || gateKind == GateOriginAfter || gateKind == GateSelfGone;
    c = deleted ? CkCounter(1) : CkCounter(1, cbOf(CkIndex_X::landed(NULL)));
    if (gateKind == GateSelfGone) {  // its own put, from device memory into its own region, is held (PE 0's gate)
      dev = devAlloc(sizeof(src));
      for (int k = 0; k < W; k++) ((int*)dev)[k] = xv(k);
      CkTarget self = reg.target(0, c, CkOrigin(thisProxy[0]));
      CkPut(self, dev, sizeof(src), CkPutOpts().done(cbOf(CkIndex_X::srcDoneCb())).stream(&strm));
      return;  // the hook deletes this element (aborts, M123)
    }
    thisProxy[1].takeTarget(reg.target(0, c, CkOrigin(thisProxy[1])));
    if (gateKind == GateNoStop) thisProxy[0].joinStep();
  }
  X(CkMigrateMessage*) {}
  // a device source left behind is scribbled, so that a copy that reads it
  // after the element left (no hold) reads 0xEE; under origin-done it is not
  // freed either, since the mock hands a freed block of that size out again
  ~X() {
    if (dev == nullptr) return;
    memset(dev, 0xEE, sizeof(src));
    if (gateKind != GateOriginDone) CmiDeviceOpsMock()->freeDevice(dev);
  }
  void pup(PUP::er& p) {
    p | reg;
    p | c;
    p | local;
    p | t;
    PUParray(p, src, W);
    p | round;
    p | holdsBefore;
    p | resumed;
    p | srcCompleted;
    if (thisIndex == 1) {
      if (p.isUnpacking()) dev = devAlloc(sizeof(src));
      p((char*)dev, sizeof(src));
    }
  }
  // X[1]
  void takeTarget(CkTarget target) {
    t = target;
    for (int k = 0; k < W; k++) src[k] = xv(k);
    switch (gateKind) {
      case GateOrigin:  // the copy of the device source to the pinned buffer is held
        CkPersistentGateCopiesForTest(1u << CkCopyPutSource);
        memcpy(dev, src, sizeof(src));
        local = CkCounter(1, cbOf(CkIndex_X::srcDone(NULL)));
        CkPut(t, dev, sizeof(src), CkPutOpts().local(&local).stream(&strm));
        break;
      case GateOriginGone:  // the same, with .done; the hook destroys the array (aborts, M123)
        CkPersistentGateCopiesForTest(1u << CkCopyPutSource);
        memcpy(dev, src, sizeof(src));
        CkPut(t, dev, sizeof(src), CkPutOpts().done(cbOf(CkIndex_X::srcDoneCb())).stream(&strm));
        break;
      case GateOriginGoneGet:  // as get; the hook destroys the array (aborts, M123)
      case GateGet:  // the reply's copy into device memory is held
        CkPersistentGateCopiesForTest(1u << CkCopyGetDst);
        memset(dev, 0, sizeof(src));
        CkGet(dev, sizeof(src), t, CkPutOpts().done(cbOf(CkIndex_X::gotDone())).stream(&strm));
        break;
      case GateOriginAfter:  // no gate: a put and a get, and the array destroyed after both .done (passes)
        memcpy(dev, src, sizeof(src));
        CkPut(t, dev, sizeof(src), CkPutOpts().done(cbOf(CkIndex_X::afterPut())).stream(&strm));
        break;
      case GateOwnerGet:  // the owner's copy out of its region is held (Main closed PE 0's gate)
        memset(src, 0, sizeof(src));
        CkGet(src, sizeof(src), t, CkPutOpts().done(cbOf(CkIndex_X::gotDone())));
        break;
      case GateOriginDone: {
        // no gate, and .done (no counter of the element's to hold it): the
        // migration in this entry must wait for the copy of dev, which reads
        // it on strm; X[0]'s action checks the bytes, and Main the hold
        memcpy(dev, src, sizeof(src));
        CkPut(t, dev, sizeof(src), CkPutOpts().done(cbOf(CkIndex_X::srcDoneCb())).stream(&strm));
        ckMigrate(1 - CkMyPe());  // last: without the hold the element is gone here
        break;
      }
      case GateNoStop:
        // the source's copy is held on this PE; X[1] joins the step and
        // goes on (M42): the put, in this entry, follows its AtSync
        CkPersistentGateCopiesForTest(1u << CkCopyPutSource);
        memcpy(dev, src, sizeof(src));
        holdsBefore = CkPersistentMigrationCountsHere().holdTransfers;
        AtSync();
        CkPut(t, dev, sizeof(src), CkPutOpts().done(cbOf(CkIndex_X::srcDoneCb())).stream(&strm));
        thisProxy[thisIndex].heldAtStep();
        break;
      case GateStreamOrder:
        // dev gets its bytes only through a copy queued on strm before the
        // put, which must read dev after it (the mock runs a PE's copies in
        // their order of issue)
        memset(dev, 0, sizeof(src));
        CmiDeviceOpsMock()->copyAsync(dev, src, sizeof(src), &strm);
        CkPut(t, dev, sizeof(src), CkPutOpts().stream(&strm).done(cbOf(CkIndex_X::srcDoneCb())));
        break;
      case GateDestroyStep:  // the owner's copy is held (Main closed PE 0's gate); X[1] joins the step
        CkPut(t, src, sizeof(src));
        AtSync();
        break;
      default:  // owner, delete: the owner's copy is held (Main closed PE 0's gate)
        CkPut(t, src, sizeof(src));
    }
  }
  // -gate streamorder, round 2: from host memory written through a copy on
  // strm, into the second half of the piece (an offset inside it)
  void again() {
    static int host[W];
    memset(host, 0, sizeof(host));
    for (int k = W / 2; k < W; k++) ((int*)dev)[k] = xv(k) + 1;
    const size_t half = W / 2 * sizeof(int);
    CmiDeviceOpsMock()->copyAsync(host + W / 2, (int*)dev + W / 2, half, &strm);
    CkPut(t, host + W / 2, half, CkPutOpts().stream(&strm).offset(half));
  }
  // -gate streamorder, round 3: 0 bytes with a stream, after a copy on it
  // that sets mark, with .local of a counter with no action, whose value
  // says when the source completed. A get through the target on another
  // stream keeps device work outstanding on this PE, so the mock's queue is
  // polled throughout: the check is of the order. A put that completes at
  // the call (no wait for its stream, C13) lowers the counter before the
  // copy has run.
  int mark = 0;
  CkCounter zl;
  int scratch[W];
  void zeroPut() {
    static const int one = 1;
    static char other;  // another mock stream
    CkGet(scratch, sizeof(scratch), t, CkPutOpts().stream(&other));
    mark = 0;
    CmiDeviceOpsMock()->copyAsync(&mark, &one, sizeof(mark), &strm);
    zl = CkCounter(1);
    CkPut(t, nullptr, 0, CkPutOpts().stream(&strm).local(&zl));
    if (zl.value() == 0)
      CkAbort("region_async: FAIL: -gate streamorder: a 0-byte put completed at the call, before the work queued "
              "on its stream\n");
    thisProxy[thisIndex].zeroDone();
  }
  void zeroDone() {  // a message to itself until .local has come
    if (zl.value() != 0) {
      thisProxy[thisIndex].zeroDone();
      return;
    }
    if (mark != 1)
      CkAbort("region_async: FAIL: -gate streamorder: a 0-byte put's .local came before the work queued on its "
              "stream\n");
    zeroGet();
  }
  // round 4: a 0-byte get with the stream, after a copy on it that sets
  // mark2: its request, so .done, must follow the stream's work. No other
  // device work is outstanding here, so without the wait the mock's queue is
  // not polled and .done finds mark2 at 0 (an absence, not an order)
  int mark2 = 0;
  void zeroGet() {
    static const int one = 1;
    mark2 = 0;
    CmiDeviceOpsMock()->copyAsync(&mark2, &one, sizeof(mark2), &strm);
    CkGet(nullptr, 0, t, CkPutOpts().stream(&strm).done(cbOf(CkIndex_X::zeroGetDone())));
  }
  void zeroGetDone() {
    if (mark2 != 1)
      CkAbort("region_async: FAIL: -gate streamorder: a 0-byte get's request went before the work queued on its "
              "stream\n");
    mainProxy.gateEvent();
  }
  // -gate origin-after: the put's .done, then a get into device memory
  void afterPut() {
    memset(dev, 0, sizeof(src));
    CkGet(dev, sizeof(src), t, CkPutOpts().done(cbOf(CkIndex_X::afterGet())).stream(&strm));
  }
  // its .done: both copies' next steps have run, so the destroy must pass
  void afterGet() {
    check((const int*)dev, 0, W, 0, "the get's destination at .done");
    CProxy_CkArray(thisProxy.ckGetArrayID()).ckDestroy();  // must not abort (M123)
    mainProxy.gateEvent();
  }
  // -gate nostop, X[0]: joins the step with a blocking AtSync
  void joinStep() { AtSync(); }
  // -gate destroy-step, X[0], from the hook: its region's destroy waits for
  // the held copy, and its migration at the step aborts at the pack (M4)
  void destroyAtStep() {
    reg.destroy();
    AtSync();
  }
  // -gate nostop, X[1]: a message to itself until the balancer's order for it
  // is deferred, which only its put's copy in flight can do; then the gate opens
  void heldAtStep() {
    const CkLocRec* rec = getCkLocRec();
    if (rec->pendingMigrateTo == -1) {
      thisProxy[thisIndex].heldAtStep();
      return;
    }
    const uint64_t holds = CkPersistentMigrationCountsHere().holdTransfers;
    if (holds == holdsBefore || rec->migrationHolds <= 0)
      CkAbort("region_async: FAIL: -gate nostop: X[1]'s migration at the step is deferred without a hold for its "
              "transfer (holdTransfers %llu, was %llu; migrationHolds %d)\n",
              (unsigned long long)holds, (unsigned long long)holdsBefore, rec->migrationHolds);
    CkPersistentGateCopiesForTest(0);  // the held step runs from the scheduler
    mainProxy.gateEvent();
  }
  void ResumeFromSync() override {
    resumesHere++;
    if (resumed) CkAbort("region_async: FAIL: -gate nostop: X[%d]'s ResumeFromSync ran twice\n", thisIndex);
    resumed = true;
    mainProxy.gateEvent();
  }
  // from the hook: the held copy is this element's; it migrates to the other
  // PE, which a hold must keep it from until the copy's next step has run
  void migrateNow() {
    // no member is read after ckMigrate: without the hold the element is gone
    const CkPersistentMigrationCounts& n = CkPersistentMigrationCountsHere();
    const uint64_t& holds = gateKind == GateGet ? n.holdGets : n.holdTransfers;
    const uint64_t before = holds;
    const int idx = thisIndex;
    CkPersistentGateCopiesForTest(0);  // the held step runs from the scheduler
    ckMigrate(1 - CkMyPe());           // at once (migrateMe would send itself a message)
    if (holds == before) CkAbort("region_async: FAIL: -gate %s: X[%d]'s migration was not held\n", kGates[gateKind], idx);
  }
  void ckJustMigrated() override {
    ArrayElement::ckJustMigrated();
    // nostop: the put may land after the migration (checked at the action)
    if (thisIndex == 0 && gateKind != GateNoStop) check((const int*)reg.data(), 0, W, 0, "the region at the owner's new PE");
    mainProxy.gateEvent();
  }
  // X[0]: C's action
  void landed(CkDataMsg* m) {
    delete m;
    const int* v = (const int*)reg.data();
    if (gateKind == GateStreamOrder && ++round == 1) {
      check(v, 0, W, 0, "round 1 (a device source written on its stream)");
      c.rearm(1);
      thisProxy[1].again();
      return;
    }
    if (gateKind == GateStreamOrder && round == 2) {
      check(v, 0, W / 2, 0, "round 2, the first half (round 1's)");
      check(v, W / 2, W, 1, "round 2, the second half (a host source written on its stream, at an offset)");
      c.rearm(1);
      thisProxy[1].zeroPut();
      return;
    }
    if (gateKind != GateStreamOrder) {
      check(v, 0, W, 0, "the region at the action");
    }
    mainProxy.gateEvent();
  }
  // X[1]: .local of the device put (its contribution was made before the
  // migration; the action may run on either PE)
  void srcDone(CkDataMsg* m) {
    delete m;
    srcCompleted = true;
    mainProxy.gateEvent();
  }
  // X[1]: .done of a put
  void srcDoneCb() {
    srcCompleted = true;
    if (gateKind == GateOriginDone || gateKind == GateNoStop) mainProxy.gateEvent();
  }
  // X[1]: .done of the get, on either PE: the bytes were copied into dev (or
  // src, from host memory) before the migration, whose pup carried them
  void gotDone() {
    check((const int*)(gateKind == GateOwnerGet ? (void*)src : dev), 0, W, 0, "the get's destination at .done");
    mainProxy.gateEvent();
  }
};

static void parkedHook(const CkObjId&, int kind) {
  switch (gateKind) {
    case GateDelete:
      tally[0].deleteOwner();
      return;
    case GateOriginGone:  // the array's destruction finds the copy in flight (M123)
    case GateOriginGoneGet:
      CProxy_CkArray(xProxy.ckGetArrayID()).ckDestroy();
      return;
    case GateSelfGone:  // X[0] alone (M123)
      tally[0].deleteOwner();
      return;
    case GateNoStop:  // X[1] opens the gate once its migration is held
      return;
    case GateDestroyStep:
      xProxy[0].destroyAtStep();
      return;
    case GateOrigin: {  // the put's .local waits for its source's copy
      X* x = xProxy[1].ckLocal();
      if (x != nullptr && x->srcCompleted)
        CkAbort("region_async: FAIL: -gate origin: .local completed before the source's copy\n");
      break;
    }
    default:
      break;
  }
  if (kind == CkCopyOwnerPut || kind == CkCopyOwnerGet) xProxy[0].migrateNow();
  else xProxy[1].migrateNow();
}

void Tally::deleteOwner() {
  X* owner = xProxy[0].ckLocal();
  if (owner == nullptr) CkAbort("region_async: X[0] is not on PE %d\n", CkMyPe());
  owner->ckDestroy();
}

void Tally::spin(CkArrayID id) {
  CProxy_D d(id);
  ownerHeld.store(1, std::memory_order_release);
  while (putsIssued.load(std::memory_order_acquire) < K) {
  }
  D* owner = d[0].ckLocal();
  if (owner == nullptr) CkAbort("region_async: D[0] is not on PE %d\n", CkMyPe());
  owner->ckDestroy();
  mainProxy.deletedDone();
}

void Tally::reinsert(CkArrayID id, CkArrayID oid) {
  CProxy_D d(id);
  D* owner = d[0].ckLocal();
  if (owner == nullptr) CkAbort("region_async: D[0] is not on PE %d\n", CkMyPe());
  owner->ckDestroy();
  d[0].insert(oid, 1, CkMyPe());
}

#include "region_async.def.h"
