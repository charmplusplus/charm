// Device migration test: the per-buffer manifest, the device bytes after
// every move, and the edges of pup_buffer_device.
//
// Every element holds three device buffers, pupped in this order:
//   d_a  pup_buffer_device, -kb KB (default 64)
//   d_b  PUPMode::DEVICE, half of that: the element allocates it before the
//        unpack, as that mode requires
//   d_z  pup_buffer_device, always empty and last: it must unpack as nullptr,
//        and freeing it must free nothing
// Each step every element fills its buffers with bytes that name the element
// and the step, and after the balancer has run it checks them where it
// landed. With -kb 0 every buffer is empty, so a move carries no device
// payload at all. -n sets the element count (default 8), -rounds the steps
// (default 4), and -expectmoves 1 fails the run if nothing moved. Each round
// prints the wall time at which its last element reported.
//
// Run with a migrating balancer: RotateLB moves every element each step; the
// central ones (GreedyRefineCentralGPULB, MetisLB) go through the memory
// contract's verifier and batches.
//
// -migrateme 1 moves without a balancer: each round every element calls
// migrateMe to the next PE. Main starts quiescence detection right after the
// round's broadcast; at quiescence the Probe group counts the elements present
// on each PE, and the run fails unless all of them are, since an element whose
// arrival is held in the admission check (+gpupool) is on no PE and quiescence
// must wait for it. Only then are the bytes checked. Needs 2 or more PEs.
//
// -oneway 1 (only with -migrateme 1): in round r only the elements on PE
// r % (number of PEs) move to the next PE; the others stay and check their
// bytes where they are. With 2 PEs, round 0 moves PE 0's elements to PE 1 and
// each later round moves all of them to the other PE. It exists for -leave: a
// swap between two nearly full devices can wait on itself (each device's free
// memory is held by payloads staged for the other), which the admission check
// ends only by its timeout. With one-way moves the destination sends nothing,
// so a held arrival waits only for frees on its own device. The elements
// report their PE after construction and after every round, and the run fails
// unless the moves equal the count those positions call for.
//
// -leave MB fills each device, after the elements are built and before round
// 0 (with -dropmove: after the step's moves are buffered), with a raw
// allocation outside the device pool until only MB megabytes are free (up to
// 16 MB more where the driver refuses the exact size, see Ballast), so that
// arrivals have to wait in the admission check for the memory departures free.
// The PEs take it one after another, so a PE that shares a device with an
// earlier one finds it filled and takes nothing. The ballast is kept until exit,
// unless -release MS (with -migrateme 1) frees it MS milliseconds after round 0
// starts. Arrivals held in round 0 are then admitted, so the hold ends in a
// grant, not in the admission check's timeout. With -dropmove it is freed
// after the first step. With -oneway the destination
// frees nothing a held arrival can use (an arrived element keeps its 16 MB
// receive block), so without -release such a hold ends only in the timeout.
//
// -roundlimit S (with -migrateme 1) fails the run if a round has not finished
// S seconds after it started, for example because an arrival the device has
// room for waited for the admission check's 120 s timeout. With -n 2 -kb 65536
// -oneway 1 -leave 290 and the default 256 MB arena, the arrival on PE 1's
// device needs 224 MB (its 128 MB receive block and the element's 64 MB and
// 32 MB blocks) with 160 MB free in the pool and about 290 MB on the device:
// the pool serves the element's blocks and one 256 MB arena the receive block,
// and it must be admitted at once.
//
// -dropmove 1 (with a CentralLB-based balancer; not with -migrateme): under
// +gpupool a balancer's move buffered until the element's safe point is
// dropped there if the device has no room for its staging copy. The elements
// start on PE 0 with equal loads (UserSetLBLoad), close their window with
// ReadyMigrate(false) and join one step with AtSyncStart(0). The step's moves
// are buffered in them, and since wait = 0 the step resumes without waiting
// for those arrivals. Once AtSyncStepInFlight() is false each element reports
// the PE its move was ordered to; the run fails if none was. With -leave MB
// (MB > 0) the ballast then fills the devices and also takes blocks of one
// payload's size (d_a + d_b) from the pool until hapiMalloc refuses one, so no
// staging copy fits. Then every element calls ReadyMigrate(true) and its move
// runs when that entry method returns. At quiescence every element must be
// present with its bytes intact, and with -leave on PE 0: every move dropped
// (the runtime prints "a balancer's move is dropped" once per PE). With -leave
// 0 (the control) every ordered move must be made. Then the ballast is freed
// and every element joins a second step with AtSync(), which must finish within
// 30 s: a dropped move the balancer was not told of (LBManager::
// OrderedMoveDropped) leaves its destination waiting for the arrival, and the
// next step never completes there. After drops (-leave) that step must also
// move some elements, since they all stayed on PE 0. Two steps; needs 2 or
// more PEs and -kb > 0, and with -leave, +gpupool. The pair:
//   ./migmanifest +pe 2 -n 16 -kb 8192 -dropmove 1 -leave 4 +balancer GreedyRefineCentralGPULB +gpupool +gpupoolsize 16
//   ./migmanifest +pe 2 -n 16 -kb 8192 -dropmove 1 -leave 0 +balancer GreedyRefineCentralGPULB +gpupool +gpupoolsize 16
//
// -chan 1 (with -dropmove): every element also receives on a device channel
// (CkChannel) into a 1 MB buffer d_c of its own (PUPMode::DEVICE, reopened on
// unpack), and the ChanSender group's branch on PE 1 puts into all of them:
// once before the step, so each sender holds a resolution and each ordered
// move first waits for its closing ack, and after the first step (and the
// ballast's release) four more rounds, each after the previous one has
// arrived everywhere and after quiescence, so every resolve and closing the
// previous puts caused has been answered. A put made while the sender's copy
// is not attached (CkChannel::isAttached) goes staged because the receiver
// closed it. Each ordered move closes its channel once, so exactly one such
// put per ordered move is expected: the first after the step. More means the
// closing outlived the step -- a dropped move that left its channels marked
// as closing for it, so that every later resolve was closed again at once.
//
// -chan 1 without -dropmove (with a balancer, not with -migrateme, -rebuild or
// -leave): ChanSender's branch on PE 1 puts into every channel before each
// step, so each move the balancer orders (RotateLB: every element, every step)
// first waits for its channel's closing ack. Under +LBNoSyncResume the
// element's PE can resume the step while it waits (under the default no PE
// resumes before the move lands). Such an element must get the step back where
// it lands, never on the PE it is leaving; the check below catches the latter.
//
// -putback 1 (with -dropmove 1 -chan 1, without -leave): each ordered move is
// put back for the element's next safe point (CkLocRec::resumeDeferredMigration
// with the window closed), and made there. Once the step has resumed,
// ChanSender's branch on PE 1 handles nothing until PE 0 tells it to go on,
// through process memory (so PE 0 and PE 1 must share a process). Only then
// is each element's window opened: its move starts and waits for its
// channel's closing ack, which PE 1 holds, and the element closes its window
// again (ReadyMigrate(false)). Every ordered move must still be waiting then.
// Released, PE 1 acks, and each move's kick finds the window closed and puts
// the move back, which clears the channel's closing mark. The four rounds of
// puts then run with every window closed and every element on PE 0, and must
// find exactly one closed put per ordered move: the first after the ack. A
// put-back that left the mark closes every later resolve again, 4 per move.
// Then the windows open, each move is made at that safe point, and every
// element must end on the PE its move was ordered to. Main also starts
// quiescence detection when PE 1 is released: at quiescence no element may
// still have a migration deferred for channel work (pendingMigrateTo), which
// channel work that quiescence detection does not count would leave set. The
// same check reads resumePosted (the kick queued), which in the default
// order never shows there: the kick runs before quiescence can be detected.
//
// An element that migrates from the PE its ResumeFromSync ran on, before it
// joins another step, fails the run (ckAboutToMigrate): a balancer's step is
// handed back where the element lands. Only an element that joined with a
// blocking AtSync() can meet this (the balancer modes, -dropmove's second
// step); -dropmove's first step joins with AtSyncStart(0).
//
// -window 1 (with a balancer, alone): a check inside the window between the
// post of the kick that drives a deferred migration and the kick itself.
// WinRecv's branch on PE 1 owns one channel per element. Each element puts
// once into its channel, which WinRecv keeps unreleased, and from that put's
// source-done puts again: the second put waits for the credit, and holds the
// element in place. The element joins the step with AtSync(), and RotateLB's
// move of it is deferred (CkLocRec::pendingMigrateTo). Once every element's
// move is, WinRecv releases the first puts; each second put is issued, and its
// source-done runs CkLocRec::noteMigrationRelease, which posts the kick, and
// then the put's done callback, a C function called inline on the same PE
// (winCheckFn). There the element's ordered migration must still count as
// waiting (CkLocRec::orderedMoveWaiting), or the PE's resume could hand the
// step back to the element on the PE it is leaving. Every element must reach
// the check, and the run then ends as the balancer modes do. One step.
//
// -rebuild 1 (+gpupool, two processes with one PE and one GPU each, -leave MB
// with MB < 64): elements whose pup carries no device bytes, so each move only
// reserves at the destination the 64 MB block the element held at its source,
// which its ckJustMigrated allocates again. Elements 0-3 stay on PE 0 and
// fill its 256 MB startup arena with one 64 MB block each; elements 4 and 5
// start on PE 1. The ballast leaves PE 0's device too little memory for a new
// arena or a 64 MB block from the vendor's allocator, so an arrival there can
// take only a block a staying element frees. Element 4 calls migrateMe(0), and
// once PE 0 holds its request (CkLocMgr::numHeldArrivals) element 5 does; once
// both are held, element 3 frees its block. Element 4 is admitted with it; its
// ckJustMigrated must get it, with element 5 still held, and the bytes written
// there must read back. Then element 2 frees its block, and element 5 must be
// admitted with that one and pass the same checks. The arrival set must last
// through ckJustMigrated: given back after the unpack, its block goes to
// element 5 and element 4's allocation fails. In one process the movers' frees
// at their source would land in the pool their destination takes from, so
// this is run by hand, as two processes, e.g. under Slurm:
//   srun -n 2 --gpus-per-task=1 ./migmanifest +pe 2 -rebuild 1 -leave 32 +gpupool
//
// Injections, by hand; the run MUST abort with the message given:
//   MIGTEST_INJECT_MISMATCH=1  -> the unpack asks for a wrong size on d_a:
//                                 "Device pup direction mismatch"
//   MIGTEST_INJECT_MISSING=1   -> the unpack skips d_z: the consumed-count
//                                 mismatch ("...consumed only...")

#include "migmanifest.decl.h"
#include "cklocrec.h"
#include "hapi.h"
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_Elem elemsProxy;
/*readonly*/ int nElems;
/*readonly*/ int elemKB;
/*readonly*/ int rounds;
/*readonly*/ int useMigrateMe;
/*readonly*/ int dropMove;
/*readonly*/ int useChan;
/*readonly*/ int putBack;
/*readonly*/ int rebuild;
/*readonly*/ CProxy_ChanSender chanSenderProxy;
/*readonly*/ CProxy_RebuildCtl rebuildProxy;
/*readonly*/ int useWindow;
/*readonly*/ CProxy_WinRecv winRecvProxy;

// -rebuild: each element's block, the elements that stay on PE 0 (0..3), and
// the two that move there from PE 1 (4, then 5).
static const size_t kRebuildBytes = (size_t)64 << 20;
static const int kRebuildStay = 4;
static unsigned char rebuildByte(int index, int where) {
  return (unsigned char)(0x90 + 16 * where + index);
}

// -chan: the channel buffer of each element, and the byte every put of round r
// writes into it.
static const size_t kChanBytes = (size_t)1 << 20;
static unsigned char chanByte(int r) { return (unsigned char)(0x41 + r); }
static const int kChanRounds = 4;   // puts per channel after the first step

// -putback: PE 1 holds the closings' acks until Main sets putBackGo, once every
// element has closed its window again; putBackClosed counts those so far, for
// PE 1's watchdog.
static std::atomic<int> putBackGo{0};
static std::atomic<int> putBackClosed{0};

// Sends the callback a CcdCallFnAfter timer carries.
static void sendLater(void* arg, double) {
  CkCallback* cb = static_cast<CkCallback*>(arg);
  cb->send();
  delete cb;
}

static int deferredHere();   // -putback: defined after Elem
static void winCheckFn(void* param, void* msg);   // -window: defined after Elem

// -window: the size of each element's channel and puts, and, per PE (PEs are
// threads), the source buffer and stream every element there puts from and
// the second puts whose source-done ran the check.
static const size_t kWinBytes = (size_t)64 << 10;
static thread_local unsigned char* winSrc = nullptr;
static thread_local hapiStream_t winStream = nullptr;
static thread_local int winSeen = 0;
static void winSource() {
  if (winSrc != nullptr) return;
  hapiCheck(hapiMalloc((void**)&winSrc, kWinBytes));
  hapiCheck(hapiMemset(winSrc, 0x5a, kWinBytes));
  hapiCheck(hapiStreamCreate(&winStream));
  hapiCheck(hapiDeviceSynchronize());
}

class Main : public CBase_Main {
  CProxy_Ballast ballast;
  CProxy_Probe probe;
  int doneCount = 0, round = 0, bad = 0, moves = 0, expectMoves = 0, leaveMB = 0;
  int oneway = 0;
  int releaseMs = 0;       // -release: free the ballast this long after round 0 starts
  int roundLimit = 0;      // -roundlimit: seconds a -migrateme round may take
  int plannedMoves = 0;    // -migrateme, -dropmove: the moves the rounds started so far call for
  std::vector<int> elemPe; // each element's PE, as it last reported it
  std::vector<int> wantPe;  // -migrateme, -dropmove: where each element must be after this round
  int misplaced = 0;
  int decidedCount = 0;    // -dropmove: elements that reported after the step resumed
  int ordered = 0;         // -dropmove: elements holding a buffered move then
  int dropMade = 0;        // -dropmove: the moves the first step made
  std::vector<int> orderedTo; // -dropmove: each element's ordered destination, or -1
  int closedCount = 0;     // -putback: elements that closed their window again
  int stillWaiting = 0;    // -putback: of those, the ones whose move waited for its ack then
  int putBackCount = 0;    // -putback: elements whose move no longer waits for channel work
  double startTime = 0;

 public:
  Main(CkArgMsg* m) {
    nElems = 8;
    elemKB = 64;
    rounds = 4;
    useMigrateMe = 0;
    dropMove = 0;
    useChan = 0;
    putBack = 0;
    rebuild = 0;
    useWindow = 0;
    int roundsArg = -1;
    for (int i = 1; i + 1 < m->argc; i += 2) {
      if (!strcmp(m->argv[i], "-n")) nElems = atoi(m->argv[i + 1]);
      else if (!strcmp(m->argv[i], "-kb")) elemKB = atoi(m->argv[i + 1]);
      else if (!strcmp(m->argv[i], "-rounds")) rounds = roundsArg = atoi(m->argv[i + 1]);
      else if (!strcmp(m->argv[i], "-expectmoves")) expectMoves = atoi(m->argv[i + 1]);
      else if (!strcmp(m->argv[i], "-leave")) leaveMB = atoi(m->argv[i + 1]);
      else if (!strcmp(m->argv[i], "-migrateme")) useMigrateMe = atoi(m->argv[i + 1]);
      else if (!strcmp(m->argv[i], "-oneway")) oneway = atoi(m->argv[i + 1]);
      else if (!strcmp(m->argv[i], "-release")) releaseMs = atoi(m->argv[i + 1]);
      else if (!strcmp(m->argv[i], "-dropmove")) dropMove = atoi(m->argv[i + 1]);
      else if (!strcmp(m->argv[i], "-roundlimit")) roundLimit = atoi(m->argv[i + 1]);
      else if (!strcmp(m->argv[i], "-chan")) useChan = atoi(m->argv[i + 1]);
      else if (!strcmp(m->argv[i], "-putback")) putBack = atoi(m->argv[i + 1]);
      else if (!strcmp(m->argv[i], "-rebuild")) rebuild = atoi(m->argv[i + 1]);
      else if (!strcmp(m->argv[i], "-window")) useWindow = atoi(m->argv[i + 1]);
    }
    delete m;
    if (rebuild) {
      if (useMigrateMe || dropMove || useChan || oneway || releaseMs > 0 || roundLimit > 0 ||
          expectMoves)
        CkAbort("migmanifest: -rebuild 1 makes its own moves; give it only with -leave");
      if (!hapiDevPoolOn())
        CkAbort("migmanifest: -rebuild needs +gpupool; only the device pool's admission check "
                "reserves an arrival's blocks");
      if (CkNumPes() != 2 || CkNodeOf(0) == CkNodeOf(1))
        CkAbort("migmanifest: -rebuild needs two processes with one PE and one GPU each; in "
                "one process the movers' frees at PE 1 land in the pool PE 0 takes from");
      // The ballast may leave up to 16 MB more than -leave (Ballast::fill).
      if (leaveMB <= 0 || ((size_t)(leaveMB + 16) << 20) >= kRebuildBytes)
        CkAbort("migmanifest: -rebuild needs -leave MB with 0 < MB < %zu: PE 0's device must "
                "have room neither for a new arena nor for a block from the vendor's allocator",
                (kRebuildBytes >> 20) - 16);
      nElems = kRebuildStay + 2;
      elemKB = 0;
      rounds = 0;
    }
    if (useMigrateMe && CkNumPes() < 2)
      CkAbort("migmanifest: -migrateme needs 2 or more PEs; on 1 PE the next PE is the "
              "element's own, so nothing would move");
    if (oneway && !useMigrateMe)
      CkAbort("migmanifest: -oneway 1 needs -migrateme 1; it chooses which elements move "
              "themselves with migrateMe, and without -migrateme the balancer moves them");
    if (dropMove) {
      if (useMigrateMe)
        CkAbort("migmanifest: -dropmove 1 tests a move a balancer orders; -migrateme 1 moves "
                "the elements without one, so give one or the other");
      if (CkNumPes() < 2)
        CkAbort("migmanifest: -dropmove needs 2 or more PEs; the elements start on PE 0 and "
                "the balancer must order some of them to another PE");
      if (elemKB <= 0)
        CkAbort("migmanifest: -dropmove needs -kb > 0; a move with no device payload takes "
                "no staging copy, so it is never dropped");
      if (expectMoves)
        CkAbort("migmanifest: -dropmove checks the moves itself (with -leave all dropped, "
                "without all made); leave out -expectmoves");
      if (roundsArg >= 0 && roundsArg != 2)
        CkAbort("migmanifest: -dropmove runs two balancer steps; leave out -rounds");
      if (leaveMB > 0 && !hapiDevPoolOn())
        CkAbort("migmanifest: -dropmove 1 with -leave needs +gpupool; only the device pool "
                "drops a move whose staging copy does not fit at the element's safe point, "
                "and without it the failed allocation aborts the run");
      rounds = 2;
    }
    if (useChan && (useMigrateMe || (!dropMove && leaveMB > 0)))
      CkAbort("migmanifest: -chan 1 goes with -dropmove 1, or with a balancer's steps and "
              "no -migrateme or -leave; it checks the channels of moves a balancer orders");
    if (useChan && CkNumPes() < 2)
      CkAbort("migmanifest: -chan needs 2 or more PEs; ChanSender puts from PE 1");
    if (putBack && (!dropMove || !useChan || leaveMB > 0))
      CkAbort("migmanifest: -putback 1 needs -dropmove 1 -chan 1 and no -leave; it holds the "
              "closing acks of the channels of the moves the balancer ordered, puts the moves "
              "back, and then makes them");
    if (putBack && CkNodeOf(0) != CkNodeOf(1))
      CkAbort("migmanifest: -putback needs PE 0 and PE 1 in one process; PE 1 waits for "
              "PE 0's signal in process memory");
    if (useWindow) {
      if (useMigrateMe || dropMove || useChan || rebuild || leaveMB > 0 || roundsArg >= 0)
        CkAbort("migmanifest: -window 1 runs alone, with a balancer, for one step");
      if (CkNumPes() < 2)
        CkAbort("migmanifest: -window needs 2 or more PEs; WinRecv owns the channels on PE 1");
      rounds = 1;
    }
    if (roundLimit > 0 && !useMigrateMe)
      CkAbort("migmanifest: -roundlimit needs -migrateme 1; it bounds the rounds of "
              "-migrateme moves");
    if (releaseMs > 0 && (!useMigrateMe || leaveMB <= 0))
      CkAbort("migmanifest: -release needs -migrateme 1 and -leave; it frees the ballast "
              "-leave took, after round 0 of the -migrateme moves has started");
    startTime = CkWallTimer();
    CkPrintf("migmanifest: %d elements, %d KB + %d KB + 0 B of device state each, %d rounds, "
             "%d PEs, device pool %s\n",
             nElems, elemKB, elemKB / 2, rounds, CkNumPes(), hapiDevPoolOn() ? "on" : "off");
    if (useMigrateMe && !oneway)
      CkPrintf("migmanifest: every element moves itself to the next PE each round; all must "
               "be present at quiescence\n");
    if (oneway)
      CkPrintf("migmanifest: moves are one-way: in round r only the elements on PE r %% %d "
               "move themselves to the next PE; all must be present at quiescence\n",
               CkNumPes());
    if (dropMove)
      CkPrintf("migmanifest: -dropmove: the elements start on PE 0 and join one step with "
               "their migration window closed; every ordered move must be %s\n",
               leaveMB > 0 ? "dropped at its safe point" : "made at its safe point (control)");
    if (putBack)
      CkPrintf("migmanifest: -putback: each ordered move is put back for the next safe point "
               "while its channel's closing ack is held, then made there\n");
    if (rebuild)
      CkPrintf("migmanifest: -rebuild: elements 0-%d stay on PE 0, %d and %d move there from "
               "PE 1 and allocate their %zu MB again in ckJustMigrated\n", kRebuildStay - 1,
               kRebuildStay, kRebuildStay + 1, kRebuildBytes >> 20);
    if (leaveMB > 0)
      CkPrintf("migmanifest: ballast leaves %d MB free on each device %s\n", leaveMB,
               dropMove ? "after the step's moves are buffered" : "before round 0");
    mainProxy = thisProxy;
    // Before the array: elements placed on this PE are constructed inside
    // ckNew, and each Elem constructor sends its channel through chanSenderProxy.
    if (useChan) chanSenderProxy = CProxy_ChanSender::ckNew();
    if (rebuild) rebuildProxy = CProxy_RebuildCtl::ckNew();
    if (dropMove) {
      CkArrayOptions opts(nElems);
      opts.setMap(CProxy_FirstPeMap::ckNew());
      elemsProxy = CProxy_Elem::ckNew(opts);
    } else if (rebuild) {
      CkArrayOptions opts(nElems);
      opts.setMap(CProxy_RebuildMap::ckNew());
      elemsProxy = CProxy_Elem::ckNew(opts);
    } else {
      elemsProxy = CProxy_Elem::ckNew(nElems);
    }
    if (leaveMB > 0) ballast = CProxy_Ballast::ckNew();
    if (useMigrateMe || dropMove || useWindow) probe = CProxy_Probe::ckNew();
    if (useWindow) winRecvProxy = CProxy_WinRecv::ckNew();   // sends each element its channel
  }

  // Every element is constructed, its device buffers allocated; pes[i] is
  // element i's PE.
  void built(int n, int* pes) {
    if (n != nElems) CkAbort("migmanifest: built reported %d PEs for %d elements", n, nElems);
    elemPe.assign(pes, pes + n);
    if (useWindow) {   // each element starts when its channel comes (Elem::winTake)
      probe.winPoll();
      return;
    }
    if (dropMove) {
      for (int i = 0; i < n; i++)
        if (pes[i] != 0)
          CkAbort("migmanifest: -dropmove: element %d was built on PE %d, not PE 0", i, pes[i]);
      orderedTo.assign(n, -1);
      // A watchdog: it only names the phase that hung.
      CcdCallFnAfter(
          [](void* self, double) {
            Main* m = (Main*)self;
            if (m->decidedCount < nElems)
              CkAbort("migmanifest: -dropmove: %d of %d elements decided 30 s after they were "
                      "built; the first step did not resume", m->decidedCount, nElems);
          },
          this, 30000);
      if (useChan)
        chanSenderProxy[1].start();   // chanReady joins the step
      else
        elemsProxy.joinStep();
      return;
    }
    if (rebuild)
      for (int i = 0; i < n; i++)
        if (pes[i] != (i < kRebuildStay ? 0 : 1))
          CkAbort("migmanifest: -rebuild: element %d was built on PE %d", i, pes[i]);
    if (leaveMB > 0)
      ballast[0].fill(leaveMB, 0);
    else
      startRound();
  }

  void ballastDone() {
    if (rebuild)
      rebuildProxy[0].begin();
    else if (dropMove)
      openWindows();
    else
      startRound();
  }

  // -dropmove: the ballast is freed; the second step starts.
  void ballastReleased() { afterDropStep(); }

  // -chan: every channel took the put made before the step.
  void chanReady() {
    if (!dropMove) {   // a balancer's steps: this round's puts have arrived
      elemsProxy.iterate();
      return;
    }
    CkPrintf("migmanifest: -chan: %d channels, each written once before the step\n", nElems);
    elemsProxy.joinStep();
  }

  // -dropmove: after the first step (and the ballast's release), the channel
  // rounds if -chan (with -putback they ran before the moves were made), then
  // the second step.
  void afterDropStep() {
    if (useChan && !putBack)
      chanSenderProxy[1].afterDrop();
    else
      secondStep();
  }

  // -chan: closedPuts puts after the first step were made while the sender's
  // copy was closed by its receiver; one per ordered move is expected.
  void chanDone(int closedPuts) {
    CkPrintf("migmanifest: -chan: %d rounds of puts after the step; %d were made while the "
             "receiver had closed the channel (%d ordered moves)\n", kChanRounds, closedPuts,
             ordered);
    if (closedPuts != ordered)
      CkAbort("migmanifest: -chan: %d puts after the step found their channel closed, expected "
              "%d (one per ordered move); a channel stayed closing after its move was %s",
              closedPuts, ordered, putBack ? "put back" : leaveMB > 0 ? "dropped" : "made");
    if (putBack) {
      // The moves put back are made at this safe point; done() checks that
      // every element reaches the PE its move was ordered to.
      openWindows();
      return;
    }
    secondStep();
  }

  // -putback: PE 1 handles nothing now, so the closings the moves send wait
  // there unacknowledged. Each element opens its window, so its buffered move
  // starts and waits for its closing's ack, and closes it again.
  void holding() {
    for (int i = 0; i < nElems; i++) elemsProxy[i].openThenClose();
  }

  // -putback: an element closed its window again; waiting says whether its
  // move was then still waiting for its channel's closing ack. Every ordered
  // move must be, or its kick would find the window open and make it.
  void closed(int waiting) {
    stillWaiting += waiting;
    putBackClosed.store(++closedCount, std::memory_order_relaxed);
    if (closedCount < nElems) return;
    if (stillWaiting != ordered)
      CkAbort("migmanifest: -putback: %d of the %d ordered moves were waiting for their "
              "channel's closing ack when the element closed its window again, so the run "
              "does not reach the put-back", stillWaiting, ordered);
    // A watchdog: it only names the phase that hung.
    CcdCallFnAfter(
        [](void* self, double) {
          Main* m = (Main*)self;
          if (m->putBackCount < nElems)
            CkAbort("migmanifest: -putback: %d of %d elements found their move no longer "
                    "waiting 20 s after PE 1 was released to ack the closings",
                    m->putBackCount, nElems);
        },
        this, 20000);
    CkStartQD(CkCallback(CkIndex_Main::putBackQuiet(), thisProxy));
    putBackGo.store(1, std::memory_order_release);
  }

  // -putback: quiescence after PE 1 was released to ack the closings. No
  // element may still have a migration deferred for channel work, as channel
  // work that quiescence detection does not count would leave it; the kick
  // (resumePosted) runs before quiescence in the default order.
  void putBackQuiet() {
    const int n = deferredHere();
    if (n > 0)
      CkAbort("migmanifest: -putback: quiescence detected while %d element(s) on PE 0 still "
              "had a migration waiting for channel work or for its queued kick", n);
    CkPrintf("migmanifest: -putback: at quiescence after the acks no migration was waiting\n");
  }

  // -putback: element `index`'s move waits for no channel work any more: the
  // ack came, and its kick found the window closed and put the move back.
  void putBackDone(int index, int pe) {
    if (pe != 0)
      CkAbort("migmanifest: -putback: element %d is on PE %d after its closing ack; with its "
              "window closed the move must have been put back on PE 0", index, pe);
    if (++putBackCount < nElems) return;
    CkPrintf("migmanifest: -putback: %d ordered moves put back for the next safe point; %d "
             "rounds of puts with every window closed\n", ordered, kChanRounds);
    chanSenderProxy[1].afterDrop();
  }

  // -dropmove: element `index` reports after its PE resumed the step, which
  // happens after the balancer's moves for that PE's elements were delivered.
  // orderedTo is the destination of the move buffered in it, or -1.
  void decided(int index, int pe, int to) {
    if (pe != elemPe[index])
      CkAbort("migmanifest: element %d moved from PE %d to PE %d with its migration window "
              "closed", index, elemPe[index], pe);
    orderedTo[index] = to;
    ordered += (to >= 0);
    if (++decidedCount < nElems) return;
    CkPrintf("migmanifest: the step resumed with %d of %d elements holding a buffered move\n",
             ordered, nElems);
    if (ordered == 0)
      CkAbort("migmanifest: -dropmove: the balancer ordered no move; it needs one that moves "
              "elements off PE 0, e.g. +balancer GreedyRefineCentralGPULB");
    const bool expectDrop = leaveMB > 0;
    wantPe.resize(nElems);
    for (int i = 0; i < nElems; i++)
      wantPe[i] = (expectDrop || orderedTo[i] < 0) ? elemPe[i] : orderedTo[i];
    plannedMoves = expectDrop ? 0 : ordered;
    if (expectDrop)
      ballast[0].fill(leaveMB, 1);
    else if (putBack)
      chanSenderProxy[1].hold();   // its holding() opens the windows
    else
      openWindows();
  }

  // -dropmove: each buffered move runs when the element's openWindow returns.
  void openWindows() {
    elemsProxy.openWindow();
    CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }

  void startRound() {
    if (useMigrateMe) {
      // -oneway: only the elements on PE onlyFrom move; -1 moves all of them.
      const int onlyFrom = oneway ? round % CkNumPes() : -1;
      wantPe.resize(elemPe.size());
      for (size_t i = 0; i < elemPe.size(); i++) {
        const bool moves = onlyFrom < 0 || elemPe[i] == onlyFrom;
        plannedMoves += moves;
        wantPe[i] = moves ? (elemPe[i] + 1) % CkNumPes() : elemPe[i];
      }
      elemsProxy.hop(onlyFrom);
      if (round == 0 && releaseMs > 0) ballast.release(releaseMs);
      if (roundLimit > 0) {
        struct Limit { Main* m; int round; };
        CcdCallFnAfter(
            [](void* arg, double) {
              Limit* l = (Limit*)arg;
              if (l->m->round == l->round)
                CkAbort("migmanifest: round %d did not finish within -roundlimit %d s",
                        l->round, l->m->roundLimit);
              delete l;
            },
            new Limit{this, round}, 1000.0 * roundLimit);
      }
      CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
    } else if (useChan) {
      chanSenderProxy[1].beforeStep(round);   // chanReady starts the step
    } else {
      elemsProxy.iterate();
    }
  }

  // -dropmove: every element joins a plain AtSync() step after the drops. A
  // drop the balancer was not told of leaves its destination waiting for the
  // first step's arrival, and this step never completes there.
  void secondStep() {
    CcdCallFnAfter(
        [](void* self, double) {
          Main* m = (Main*)self;
          if (m->round < 2)
            CkAbort("migmanifest: -dropmove: the step after the drop did not finish in 30 s; "
                    "a dropped move the balancer was not told of leaves its destination "
                    "waiting for the arrival");
        },
        this, 30000);
    elemsProxy.iterate();
  }

  void quiet() { probe.count(); }

  // -window: every element's move is deferred for its queued second put.
  void winDeferred() { winRecvProxy[1].releaseAll(); }

  // -window: the second puts whose source-done ran the check, on all PEs.
  void winCounted(int n) {
    if (n != nElems)
      CkAbort("migmanifest: -window: %d of %d elements reached the check inside the window", n,
              nElems);
    CkPrintf("TEST PASSED (-window: %d moves; in each element's window between the kick's post "
             "and the kick, its ordered migration counted as waiting)\n", moves);
    CkExit();
  }

  // -rebuild: both movers rebuilt their blocks in ckJustMigrated, in order.
  void rebuildDone() {
    CkPrintf("TEST PASSED (-rebuild: elements %d and %d each allocated their %zu MB again in "
             "ckJustMigrated from the block reserved for them; element %d was held until a "
             "staying element freed a block)\n", kRebuildStay, kRebuildStay + 1,
             kRebuildBytes >> 20, kRebuildStay + 1);
    CkExit();
  }

  // The number of elements on all PEs at quiescence.
  void present(int n) {
    if (n != nElems) {
      CkPrintf("migmanifest: FAIL quiescence detected with %d of %d elements present\n", n,
               nElems);
      CkAbort("migmanifest: quiescence detected while an element was on no PE");
    }
    elemsProxy.verify();
  }

  void done(int index, int pe, int ok, int moved) {
    // -dropmove: the second step's moves are the balancer's to choose.
    if ((useMigrateMe || (dropMove && round == 0)) && pe != wantPe[index]) {
      CkPrintf("migmanifest: element %d is on PE %d after round %d, expected PE %d\n", index,
               pe, round, wantPe[index]);
      misplaced++;
    }
    elemPe[index] = pe;
    bad += !ok;
    moves += moved;
    if (++doneCount < nElems) return;
    doneCount = 0;
    CkPrintf("migmanifest: round %d done at %.3f s\n", round, CkWallTimer() - startTime);
    if (dropMove && round == 0) {
      if (bad > 0)
        CkAbort("migmanifest: %d element(s) found wrong device bytes after the drop step", bad);
      if (misplaced)
        CkAbort("migmanifest: %d element(s) ended the drop step on the wrong PE", misplaced);
      if (moves != plannedMoves)
        CkAbort("migmanifest: -dropmove: %d of the %d ordered moves were made, expected %d",
                moves, ordered, plannedMoves);
      dropMade = moves;
      CkPrintf("migmanifest: -dropmove: %d moves ordered, %d made, %d dropped; next, a step "
               "with every window open\n", ordered, moves, ordered - moves);
      round++;
      if (leaveMB > 0)
        ballast.releaseAll();
      else
        afterDropStep();
      return;
    }
    if (++round < rounds) {
      startRound();
      return;
    }
    if (bad > 0)
      CkAbort("migmanifest: %d element-step(s) found wrong device bytes", bad);
    if (expectMoves && moves == 0)
      CkAbort("migmanifest: no element moved in %d rounds", rounds);
    if (misplaced)
      CkAbort("migmanifest: %d element-step(s) ended on the wrong PE", misplaced);
    if (useMigrateMe && moves != plannedMoves)
      CkAbort("migmanifest: %d moves in %d rounds of -migrateme%s, expected %d", moves, rounds,
              oneway ? " -oneway 1" : "", plannedMoves);
    // After drops every element is on PE 0 with equal loads, so the second
    // step's balancer has moves to make; none means it did not run one.
    if (dropMove && leaveMB > 0 && moves == dropMade)
      CkAbort("migmanifest: -dropmove: the step after the drops moved no element off PE 0");
    if (useWindow) {
      probe.winCount();   // winCounted prints the result
      return;
    }
    if (dropMove)
      CkPrintf("TEST PASSED (-dropmove: %d moves ordered, %d made%s, %d dropped; every element "
               "present, device bytes intact; the next step made %d moves)\n", ordered,
               dropMade, putBack ? " after a put-back" : "", ordered - dropMade,
               moves - dropMade);
    else
      CkPrintf("TEST PASSED (%d rounds, %d moves, device bytes intact)\n", rounds, moves);
    CkExit();
  }
};

// -rebuild: drives the moves from PE 0. Each step waits for what PE 0's
// location manager shows (an arrival held) or what an arrived element reports,
// so the order is the same in every run; the watchdog only names a phase that
// hung.
class RebuildCtl : public CBase_RebuildCtl {
  int phase = 0;
  int arrivals = 0;

  static const char* phaseName(int p) {
    switch (p) {
      case 1: return "element 4's request is not held on PE 0";
      case 2: return "element 5's request is not held on PE 0 behind element 4's";
      case 3: return "element 4 has not arrived since element 3 freed its block";
      case 4: return "element 5 has not arrived since element 2 freed its block";
      default: return "none";
    }
  }

  size_t held() const { return elemsProxy.ckLocMgr()->numHeldArrivals(); }

  void pollLater() {
    CcdCallFnAfter(sendLater, new CkCallback(CkIndex_RebuildCtl::poll(), thisProxy[CkMyPe()]),
                   1);
  }

 public:
  int freesDone = 0;   // staying elements that freed their block, counted as they free it

  RebuildCtl() {}

  // PE 0, with the staying elements built and the ballast in place: no arrival
  // can get 64 MB here but from a block a staying element frees.
  void begin() {
    size_t freeBytes = 0, totalBytes = 0;
    hapiCheck(hapiMemGetInfo(&freeBytes, &totalBytes));
    const size_t reach = hapiDevPoolReachBytes(kRebuildBytes);
    CkPrintf("migmanifest: -rebuild: PE 0 has %zu MB free on its device; its pool can give %zu "
             "MB to a %zu MB block\n", freeBytes >> 20, reach >> 20, kRebuildBytes >> 20);
    if (freeBytes >= kRebuildBytes || reach >= kRebuildBytes)
      CkAbort("migmanifest: -rebuild: PE 0 can still take a %zu MB block (%zu MB free on the "
              "device, %zu MB within the pool's reach); the four staying elements must fill "
              "its one 256 MB startup arena (no +gpupoolsize or +gpupoolarenas)",
              kRebuildBytes >> 20, freeBytes >> 20, reach >> 20);
    if (held() != 0) CkAbort("migmanifest: -rebuild: PE 0 holds an arrival before any move");
    // A watchdog: it only names the phase that hung.
    CcdCallFnAfter(
        [](void* self, double) {
          RebuildCtl* c = (RebuildCtl*)self;
          if (c->phase < 5)
            CkAbort("migmanifest: -rebuild: phase %d did not finish in 60 s: %s (%zu "
                    "arrival(s) held on PE 0, %d block(s) freed)", c->phase,
                    phaseName(c->phase), c->held(), c->freesDone);
        },
        this, 60000);
    phase = 1;
    elemsProxy[kRebuildStay].rebuildLeave();
    pollLater();
  }

  // Element 5 leaves only once element 4's request is held, and element 3
  // frees its block only once both are.
  void poll() {
    if (phase == 1 && held() == 1) {
      phase = 2;
      elemsProxy[kRebuildStay + 1].rebuildLeave();
    } else if (phase == 2 && held() == 2) {
      phase = 3;
      CkPrintf("migmanifest: -rebuild: both arrivals held on PE 0; element %d frees its block\n",
               kRebuildStay - 1);
      elemsProxy[kRebuildStay - 1].rebuildFree();
      return;
    }
    pollLater();
  }

  // An element ran ckJustMigrated on PE pe; held and frees were sampled there.
  void arrived(int index, int pe, int heldThen, int freesThen) {
    arrivals++;
    CkPrintf("migmanifest: -rebuild: element %d rebuilt its %zu MB in ckJustMigrated on PE %d "
             "(%d arrival(s) held then, %d block(s) freed)\n", index, kRebuildBytes >> 20, pe,
             heldThen, freesThen);
    const int want = kRebuildStay + arrivals - 1;
    if (pe != 0 || index != want)
      CkAbort("migmanifest: -rebuild: element %d arrived on PE %d as arrival %d; expected "
              "element %d on PE 0 (requests are admitted in the order they came)", index, pe,
              arrivals, want);
    if (arrivals == 1) {
      if (heldThen != 1 || freesThen != 1)
        CkAbort("migmanifest: -rebuild: in element %d's ckJustMigrated %d arrival(s) were held "
                "and %d block(s) freed, expected 1 and 1: element %d was admitted with the "
                "block reserved for element %d", index, heldThen, freesThen, index + 1, index);
      phase = 4;
      elemsProxy[kRebuildStay - 2].rebuildFree();
      return;
    }
    if (heldThen != 0 || freesThen != 2)
      CkAbort("migmanifest: -rebuild: in element %d's ckJustMigrated %d arrival(s) were held "
              "and %d block(s) freed, expected 0 and 2", index, heldThen, freesThen);
    phase = 5;
    mainProxy.rebuildDone();
  }
};

class Elem : public CBase_Elem {
  unsigned char* d_a = nullptr;
  unsigned char* d_b = nullptr;
  unsigned char* d_z = nullptr;
  unsigned char* d_c = nullptr;   // -chan: written only by the channel's puts
  unsigned char* d_r = nullptr;   // -rebuild: not pupped; allocated again in ckJustMigrated
  size_t na = 0, nb = 0, nc = 0;
  CkChannel my_ch;                // -chan
  CkChannel win_ch;               // -window: the sending copy; not pupped
  int step = 0;
  int lastPe = -1;
  int resumedOn = -1;   // PE of the last ResumeFromSync, until the next join; not pupped

  unsigned char pattern(int which) const {
    return (unsigned char)(thisIndex * 31 + step * 7 + which * 3 + 1);
  }

  void fill() {
    if (na) hapiCheck(hapiMemset(d_a, pattern(0), na));
    if (nb) hapiCheck(hapiMemset(d_b, pattern(1), nb));
    hapiCheck(hapiDeviceSynchronize());
  }

  bool check() const {
    std::vector<unsigned char> h(na > nb ? na : nb);
    const unsigned char* bufs[2] = {d_a, d_b};
    const size_t sizes[2] = {na, nb};
    for (int w = 0; w < 2; w++) {
      if (sizes[w] == 0) continue;
      if (bufs[w] == nullptr) return false;
      hapiCheck(hapiMemcpy(h.data(), bufs[w], sizes[w], hapiMemcpyDeviceToHost));
      for (size_t i = 0; i < sizes[w]; i++)
        if (h[i] != pattern(w)) return false;
    }
    return d_z == nullptr;
  }

  // Checks the bytes where the element landed, then fills them for the next
  // step.
  void checkStep() {
    const bool ok = check();
    if (!ok)
      CkPrintf("migmanifest: element %d on PE %d (from PE %d) has wrong device bytes at "
               "step %d\n", thisIndex, CkMyPe(), lastPe, step);
    const int moved = (CkMyPe() != lastPe);
    lastPe = CkMyPe();
    step++;
    fill();
    mainProxy.done(thisIndex, CkMyPe(), ok, moved);
  }

 public:
  Elem() {
    usesAtSync = !useMigrateMe && !rebuild;
    usesAutoMeasure = !dropMove;  // -dropmove: the loads come from UserSetLBLoad
    na = (size_t)elemKB * 1024;
    nb = na / 2;
    if (na) hapiCheck(hapiMalloc((void**)&d_a, na));
    if (nb) hapiCheck(hapiMalloc((void**)&d_b, nb));
    if (rebuild) {
      hapiCheck(hapiMalloc((void**)&d_r, kRebuildBytes));
      hapiCheck(hapiMemset(d_r, rebuildByte(thisIndex, 0), kRebuildBytes));
    }
    if (useChan) {
      nc = kChanBytes;
      hapiCheck(hapiMalloc((void**)&d_c, nc));
      hapiCheck(hapiMemset(d_c, 0, nc));
      int dev = 0;
      hapiCheck(hapiGetDevice(&dev));
      my_ch = CkChannel(d_c, nc, CkMem::Device, dev,
                        CkCallback(CkIndex_Elem::arrived(NULL), thisProxy[thisIndex]));
      chanSenderProxy[1].take(thisIndex, my_ch);
    }
    lastPe = CkMyPe();
    fill();
    // Main's map of where each element starts: entry i is element i's PE.
    std::vector<int> pes(nElems, 0);
    pes[thisIndex] = CkMyPe();
    contribute(pes, CkReduction::sum_int, CkCallback(CkReductionTarget(Main, built), mainProxy));
  }

  Elem(CkMigrateMessage* m) : CBase_Elem(m) {}

  ~Elem() {
    // Arena-interior after a migration under +gpupool, an ordinary allocation
    // otherwise: hapiFreeMigratable handles both, and nullptr.
    hapiFreeMigratable(d_a);
    hapiFreeMigratable(d_z);
    if (d_b) hapiCheck(hapiFree(d_b));
    if (d_c) hapiCheck(hapiFree(d_c));
    if (d_r) hapiCheck(hapiFree(d_r));
  }

  // A balancer's step is handed back where the element lands, so no element
  // leaves the PE its ResumeFromSync ran on before it joins another step.
  void ckAboutToMigrate() override {
    CBase_Elem::ckAboutToMigrate();
    if (resumedOn == CkMyPe())
      CkAbort("migmanifest: element %d is migrating from PE %d, where its ResumeFromSync "
              "ran, before joining another step: the step was handed back on the PE it "
              "was leaving", thisIndex, CkMyPe());
  }

  // -rebuild: the arrival's 64 MB again, which must come from the block its
  // arrival reserved, and its bytes must read back. held is sampled first: with
  // the reservation intact the other mover is still held, for the first one.
  void ckJustMigrated() override {
    CBase_Elem::ckJustMigrated();
    if (!rebuild) return;
    const int held = (int)thisProxy.ckLocMgr()->numHeldArrivals();
    const hapiError_t err = hapiMalloc((void**)&d_r, kRebuildBytes);
    if (err != hapiSuccess)
      CkAbort("migmanifest: -rebuild: element %d's %zu MB hapiMalloc in ckJustMigrated on PE "
              "%d failed (%s), %d arrival(s) held there: the block reserved for it was given "
              "to another arrival before ckJustMigrated", thisIndex, kRebuildBytes >> 20,
              CkMyPe(), hapiGetErrorString(err), held);
    const unsigned char b = rebuildByte(thisIndex, 1);
    hapiCheck(hapiMemset(d_r, b, kRebuildBytes));
    hapiCheck(hapiDeviceSynchronize());
    std::vector<unsigned char> h(kRebuildBytes);
    hapiCheck(hapiMemcpy(h.data(), d_r, kRebuildBytes, hapiMemcpyDeviceToHost));
    size_t wrong = 0;
    for (size_t i = 0; i < kRebuildBytes; i++) wrong += (h[i] != b);
    if (wrong)
      CkAbort("migmanifest: -rebuild: element %d read back %zu wrong bytes of the %zu MB it "
              "wrote in ckJustMigrated on PE %d", thisIndex, wrong, kRebuildBytes >> 20, CkMyPe());
    RebuildCtl* ctl = rebuildProxy.ckLocalBranch();
    rebuildProxy[CkMyPe()].arrived(thisIndex, CkMyPe(), held, ctl->freesDone);
  }

  // -rebuild: a mover leaves PE 1 for PE 0.
  void rebuildLeave() {
    if (CkMyPe() != 1)
      CkAbort("migmanifest: -rebuild: element %d is to leave PE 1 but is on PE %d", thisIndex,
              CkMyPe());
    migrateMe(0);
  }

  // -rebuild: a staying element frees its block, so an arrival held on PE 0 can
  // take it. Counted at once, before any arrival can be admitted with it.
  void rebuildFree() {
    hapiCheck(hapiFree(d_r));
    d_r = nullptr;
    rebuildProxy.ckLocalBranch()->freesDone++;
  }

  void pup(PUP::er& p) {
    static const bool injectMismatch = (getenv("MIGTEST_INJECT_MISMATCH") != NULL);
    static const bool injectMissing = (getenv("MIGTEST_INJECT_MISSING") != NULL);
    p | na;
    p | nb;
    p | step;
    p | lastPe;
    // The injections lie only on the unpack side, which is exactly the
    // direction mismatch the manifest exists to catch.
    if (p.isUnpacking() && injectMismatch && na > 256)
      p.pup_buffer_device(d_a, na - 256);
    else
      p.pup_buffer_device(d_a, na);
    if (p.isUnpacking() && nb) hapiCheck(hapiMalloc((void**)&d_b, nb));
    p(d_b, nb, PUP::PUPMode::DEVICE);
    if (useChan) {
      p | nc;
      if (p.isUnpacking()) hapiCheck(hapiMalloc((void**)&d_c, nc));
      p(d_c, nc, PUP::PUPMode::DEVICE);
      p | my_ch;
      // The receiver's channel lives on at the new home, on the new buffer.
      if (p.isUnpacking()) my_ch.reopen(d_c);
    }
    if (!(p.isUnpacking() && injectMissing)) p.pup_buffer_device(d_z, (size_t)0);
    if (p.isUnpacking() && d_z != nullptr)
      CkAbort("migmanifest: element %d's empty buffer unpacked as %p, not nullptr",
              thisIndex, (void*)d_z);
  }

  void iterate() {
    // Deliberate load imbalance (element i carries ~(i+1) units of walltime)
    // so the central balancers produce real cross-PE migrations.
    const double until = CkWallTimer() + 0.0005 * (thisIndex + 1);
    while (CkWallTimer() < until) { }
    resumedOn = -1;
    AtSync();
  }

  void ResumeFromSync() {
    resumedOn = CkMyPe();
    checkStep();
  }

  // -migrateme: migrateMe sends this element the request to move; it leaves
  // when that message runs. onlyFrom >= 0 (-oneway) moves only the elements on
  // that PE; the others stay.
  void hop(int onlyFrom) {
    if (onlyFrom < 0 || CkMyPe() == onlyFrom) migrateMe((CkMyPe() + 1) % CkNumPes());
  }

  // -dropmove: equal loads, in the CPU and the GPU term the GPU balancer reads,
  // so that with every element on PE 0 a balancer moves about half of them.
  void UserSetLBLoad() {
    setObjTime(1.0);
    setObjGPUTime(1.0);
  }

  // -dropmove: the window is closed before the join, so the move the step
  // orders for this element is buffered (CkLocRec::recvMigrate), not made.
  // With wait = 0 the destination does not hold the step for the arrival.
  void joinStep() {
    resumedOn = -1;
    ReadyMigrate(false);
    if (AtSyncStart(0) != AtSyncStatus::Started)
      CkAbort("migmanifest: -dropmove: element %d's AtSyncStart(0) joined no step; it needs "
              "a balancer (+balancer GreedyRefineCentralGPULB) and no +MetaLB", thisIndex);
    awaitResume();
  }

  // -dropmove: polls until this PE has resumed the step, then reports the
  // destination of the move buffered in this element, or -1.
  void awaitResume() {
    if (AtSyncStepInFlight()) {
      CcdCallFnAfter(sendLater, new CkCallback(CkIndex_Elem::awaitResume(), thisProxy[thisIndex]),
                     1);
      return;
    }
    mainProxy.decided(thisIndex, CkMyPe(), getCkLocRec()->lbOrderedTo);
  }

  // -dropmove: the buffered move runs when this entry method returns
  // (CkLocRec::checkBufferedMigration), and under +gpupool is dropped there if
  // the device has no room for its staging copy.
  void openWindow() { ReadyMigrate(true); }

  // -putback: the buffered move runs when this returns and, its channel's
  // sender resolved, waits for the closing's ack, which PE 1 holds; closeAgain
  // then closes the window before the ack can come.
  void openThenClose() {
    ReadyMigrate(true);
    thisProxy[thisIndex].closeAgain();
  }

  // -putback: reports whether the move still waits for its closing's ack.
  void closeAgain() {
    ReadyMigrate(false);
    mainProxy.closed(getCkLocRec()->pendingMigrateTo != -1);
    awaitPutBack();
  }

  // -window: the first put, which WinRecv keeps unreleased; its source-done
  // makes the second.
  void winTake(CkChannel ch) {
    win_ch = ch;
    winSource();
    CkPut(win_ch, winSrc, kWinBytes,
          CkPutOpts().stream(winStream).tag(1)
              .done(CkCallback(CkIndex_Elem::winSecond(), thisProxy[thisIndex])));
  }

  // -window: the second put waits for the first one's credit, so the move the
  // step orders is deferred; its done callback runs the check (winCheckFn).
  void winSecond() {
    CkPut(win_ch, winSrc, kWinBytes,
          CkPutOpts().stream(winStream).tag(2)
              .done(CkCallback(winCheckFn, (void*)(intptr_t)thisIndex)));
    resumedOn = -1;
    AtSync();
  }

  // -putback: polls until the move waits for no migration hold and its resume
  // message has run, then reports: the ack has come, and the resume message
  // found the window closed.
  void awaitPutBack() {
    const CkLocRec* rec = getCkLocRec();
    if (rec->pendingMigrateTo != -1 || rec->resumePosted || rec->migrationHolds > 0) {
      CcdCallFnAfter(sendLater,
                     new CkCallback(CkIndex_Elem::awaitPutBack(), thisProxy[thisIndex]), 1);
      return;
    }
    mainProxy.putBackDone(thisIndex, CkMyPe());
  }

  // -chan: a put of ChanSender's arrived; its tag is the round, and every byte
  // must be that round's.
  void arrived(CkDataMsg* m) {
    const CkChannelEvent* e = my_ch.event(m);
    delete m;
    if (e == NULL) return;   // an attach or an announce, handled by the runtime
    const int r = (int)e->tag;
    if (putBack && CkMyPe() != 0)
      CkAbort("migmanifest: -putback: element %d took round %d's put on PE %d; with its window "
              "closed, its move must wait on PE 0", thisIndex, r, CkMyPe());
    std::vector<unsigned char> h(nc);
    hapiCheck(hapiMemcpy(h.data(), d_c, nc, hapiMemcpyDeviceToHost));
    int ok = (e->bytes == nc);
    for (size_t i = 0; ok && i < nc; i++) ok = (h[i] == chanByte(r));
    if (!ok)
      CkAbort("migmanifest: element %d on PE %d: channel put of round %d has wrong bytes",
              thisIndex, CkMyPe(), r);
    my_ch.release();
    chanSenderProxy[1].got(thisIndex, r);
  }

  // -migrateme, -dropmove: after quiescence, with every element present.
  // AtSyncWait hands the finished step back, which calls ResumeFromSync.
  void verify() {
    if (dropMove)
      AtSyncWait();
    else
      checkStep();
  }
};

// -putback: elements on this PE whose migration still waits for channel work
// or for the kick that drives it.
static int deferredHere() {
  int n = 0;
  for (int i = 0; i < nElems; i++) {
    Elem* e = elemsProxy[i].ckLocal();
    if (e == nullptr) continue;
    const CkLocRec* rec = e->getCkLocRec();
    if (rec->pendingMigrateTo != -1 || rec->resumePosted) n++;
  }
  return n;
}

// -window: the second put's source-done, called inline on the element's PE
// right after CkChannel::onSrcDone, whose CkLocRec::noteMigrationRelease has
// just posted the kick that drives the element's deferred migration.
static void winCheckFn(void* param, void*) {
  const int i = (int)(intptr_t)param;
  Elem* e = elemsProxy[i].ckLocal();
  if (e == nullptr)
    CkAbort("migmanifest: -window: element %d is not on PE %d at its second put's source-done; "
            "its migration must wait for that put", i, CkMyPe());
  const CkLocRec* rec = e->getCkLocRec();
  if (rec->lbOrderedTo < 0 || rec->lbOrderedAsync || rec->migrationHolds != 0)
    CkAbort("migmanifest: -window: element %d is not in the window at its second put's "
            "source-done (ordered to PE %d, async %d, channel work %d)", i, rec->lbOrderedTo,
            (int)rec->lbOrderedAsync, rec->migrationHolds);
  if (!rec->orderedMoveWaiting())
    CkAbort("migmanifest: -window: element %d's ordered migration, deferred for its channel "
            "work, does not count as waiting once the kick that drives it is posted: the "
            "resume of PE %d could hand the step back to it there", i, CkMyPe());
  winSeen++;
}

// -window: the receiving side, on PE 1: one channel per element. Each first
// put is kept unreleased until releaseAll, so the second put waits for its
// credit; every later put is released at once. The channel's index is the
// callback's reference number.
class WinRecv : public CBase_WinRecv {
  std::vector<CkChannel> chans;   // sized once: an owner registers its own address
  std::vector<int> held;
  unsigned char* buf = nullptr;
  bool releasing = false;

 public:
  WinRecv() {
    if (CkMyPe() != 1) return;
    chans.resize(nElems);
    held.assign(nElems, 0);
    hapiCheck(hapiMalloc((void**)&buf, kWinBytes * nElems));
    int dev = 0;
    hapiCheck(hapiGetDevice(&dev));
    for (int i = 0; i < nElems; i++) {
      CkCallback cb(CkIndex_WinRecv::arrived(NULL), thisProxy[1]);
      cb.setRefnum(i);
      chans[i] = CkChannel(buf + i * kWinBytes, kWinBytes, CkMem::Device, dev, cb);
      elemsProxy[i].winTake(chans[i]);
    }
  }

  void arrived(CkDataMsg* m) {
    const int i = (int)CkGetRefNum(m);
    const CkChannelEvent* e = chans[i].event(m);
    delete m;
    if (e == NULL) return;   // an attach or an announce, handled by the runtime
    if (releasing)
      chans[i].release();
    else
      held[i] = 1;
  }

  void releaseAll() {
    releasing = true;
    for (int i = 0; i < nElems; i++)
      if (held[i]) {
        held[i] = 0;
        chans[i].release();
      }
  }
};

// -leave: one branch per PE, called in PE order from PE 0. The ballast is the
// vendor's allocation (hapiMallocRaw), outside the device pool. takePool
// (-dropmove) then also takes pool blocks. Freed by release (-release) or
// releaseAll (-dropmove, after the first step), else kept until exit.
class Ballast : public CBase_Ballast {
  void* block = nullptr;
  std::vector<void*> poolBlocks;

 public:
  Ballast() {}

  void fill(int leaveMB, int takePool) {
    size_t freeBytes = 0, totalBytes = 0;
    hapiCheck(hapiMemGetInfo(&freeBytes, &totalBytes));
    const size_t leave = (size_t)leaveMB << 20;
    size_t take = 0;
    if (freeBytes > leave) {
      // The driver can refuse a request this close to the free size, and
      // grant one a few MB smaller: take 2 MB less at a time, up to 16 MB.
      const size_t step = (size_t)2 << 20, maxBack = (size_t)16 << 20;
      hapiError_t err = hapiSuccess;
      for (size_t back = 0; back <= maxBack && freeBytes > leave + back; back += step) {
        take = freeBytes - leave - back;
        err = hapiMallocRaw(&block, take);
        if (err == hapiSuccess) break;
        (void)hapiGetLastError();
      }
      if (err != hapiSuccess)
        CkAbort("migmanifest: PE %d could not allocate %zu MB of ballast (%zu MB free on its "
                "device, -leave %d, also tried up to 16 MB less): %s",
                CkMyPe(), take >> 20, freeBytes >> 20, leaveMB, hapiGetErrorString(err));
      hapiCheck(hapiMemGetInfo(&freeBytes, &totalBytes));
    }
    CkPrintf("migmanifest: PE %d ballast %zu MB, %zu MB left free on its device\n", CkMyPe(),
             take >> 20, freeBytes >> 20);
    if (takePool) {
      // The pool can still hold free blocks, or grow into what -leave left. A
      // move's staging copy is at least one payload (d_a + d_b, and d_c with
      // -chan), so once hapiMalloc refuses a block of that size no staging copy
      // fits.
      const size_t na = (size_t)elemKB * 1024;
      const size_t payload = na + na / 2 + (useChan ? kChanBytes : 0);
      void* p = nullptr;
      while (hapiMalloc(&p, payload) == hapiSuccess) poolBlocks.push_back(p);
      hapiCheck(hapiMemGetInfo(&freeBytes, &totalBytes));
      CkPrintf("migmanifest: PE %d took %zu pool blocks for %zu-byte requests until hapiMalloc "
               "refused one; %zu MB left free on its device\n", CkMyPe(), poolBlocks.size(),
               payload, freeBytes >> 20);
    }
    if (CkMyPe() + 1 < CkNumPes())
      thisProxy[CkMyPe() + 1].fill(leaveMB, takePool);
    else
      mainProxy.ballastDone();
  }

  // -release: the raw ballast block is freed ms milliseconds from now.
  void release(int ms) {
    CcdCallFnAfter(
        [](void* self, double) {
          Ballast* b = (Ballast*)self;
          if (b->block == nullptr) return;
          hapiCheck(hapiFreeRaw(b->block));
          b->block = nullptr;
          CkPrintf("migmanifest: PE %d freed its ballast\n", CkMyPe());
        },
        this, ms);
  }

  // -dropmove: the raw ballast and the pool blocks go, on every PE.
  void releaseAll() {
    if (block != nullptr) hapiCheck(hapiFreeRaw(block));
    block = nullptr;
    for (void* p : poolBlocks) hapiCheck(hapiFree(p));
    poolBlocks.clear();
    contribute(CkCallback(CkReductionTarget(Main, ballastReleased), mainProxy));
  }
};

// -chan: the sending side of every element's channel, on PE 1. Round 0 is
// one put into each channel before the step; rounds 1..kChanRounds follow the
// first step, each once the previous one has arrived everywhere and its
// sources are done, and after quiescence, so every resolve and closing the
// previous puts caused has been answered. Without -dropmove, round r is one
// put into each channel before step r (beforeStep).
class ChanSender : public CBase_ChanSender {
  std::vector<CkChannel> chans;   // sized once: a copy registers its own address
  unsigned char* src = nullptr;
  hapiStream_t stream = nullptr;
  int takes = 0, round = 0, arrivals = 0, dones = 0, closedPuts = 0;
  int roundsOver = 0;   // rounds that have finished; the watchdogs' sequence number
  bool startRequested = false;

  // A watchdog: aborts, naming the round, unless that round finishes within
  // 20 s; one armed for a round that has finished does nothing.
  void armWatchdog() {
    struct Watch { ChanSender* s; int seq; };
    CcdCallFnAfter(
        [](void* arg, double) {
          Watch* w = (Watch*)arg;
          const ChanSender* s = w->s;
          if (s->roundsOver == w->seq)
            CkAbort("migmanifest: -chan round %d did not finish in 20 s: %d/%d takes, %d "
                    "arrivals, %d dones", s->round, s->takes, nElems, s->arrivals, s->dones);
          delete w;
        },
        new Watch{this, roundsOver}, 20000);
  }

  void putRound() {
    if (round > 0) armWatchdog();   // round 0's is armed by start(), before the takes
    hapiCheck(hapiMemset(src, chanByte(round), kChanBytes));
    hapiCheck(hapiDeviceSynchronize());
    arrivals = dones = 0;
    for (int i = 0; i < nElems; i++) {
      if (round > 0 && !chans[i].isAttached()) closedPuts++;
      CkPut(chans[i], src, kChanBytes,
            CkPutOpts().stream(stream).tag(round)
                .done(CkCallback(CkIndex_ChanSender::putDone(), thisProxy[CkMyPe()])));
    }
  }

  void checkRound() {
    if (arrivals < nElems || dones < nElems) return;
    roundsOver++;
    if (round == 0 || !dropMove) {
      mainProxy.chanReady();
      return;
    }
    if (round == kChanRounds) {
      mainProxy.chanDone(closedPuts);
      return;
    }
    round++;
    CkStartQD(CkCallback(CkIndex_ChanSender::nextRound(), thisProxy[CkMyPe()]));
  }

 public:
  ChanSender() {
    if (CkMyPe() != 1) return;
    chans.resize(nElems);
    hapiCheck(hapiMalloc((void**)&src, kChanBytes));
    hapiCheck(hapiStreamCreate(&stream));
  }

  void take(int index, CkChannel ch) {
    chans[index] = ch;
    if (++takes == nElems && startRequested) putRound();
  }

  // Round 0, once every channel has come.
  void start() {
    armWatchdog();
    startRequested = true;
    if (takes == nElems) putRound();
  }

  void afterDrop() {
    round = 1;
    putRound();
  }

  // -chan without -dropmove: round r's put into every channel, before step r.
  void beforeStep(int r) {
    round = r;
    if (r == 0)
      start();
    else
      putRound();
  }

  void nextRound() { putRound(); }

  // -putback: handles nothing, so acknowledges no closing, until Main has seen
  // every element close its window again. holding() goes out first, so every
  // closing the opened windows send arrives behind this entry method.
  void hold() {
    mainProxy.holding();
    const double until = CkWallTimer() + 20.0;
    while (!putBackGo.load(std::memory_order_acquire))
      if (CkWallTimer() > until)
        CkAbort("migmanifest: -putback: PE 1 held the closing acks for 20 s while %d of %d "
                "elements closed their window again (an element whose move did not wait for "
                "its ack left PE 0, and its closeAgain waits on PE 1)",
                putBackClosed.load(std::memory_order_relaxed), nElems);
  }

  void putDone() {
    dones++;
    checkRound();
  }

  void got(int index, int r) {
    if (r != round)
      CkAbort("migmanifest: -chan: element %d reported round %d during round %d", index, r, round);
    arrivals++;
    checkRound();
  }
};

// -migrateme, -dropmove: counts this PE's elements at quiescence. An element
// whose arrival is held is counted on no PE.
class Probe : public CBase_Probe {
 public:
  Probe() {}

  void count() {
    int n = (int)elemsProxy.numLocalElements();
    contribute(sizeof(int), &n, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, present), mainProxy));
  }

  // -window: polls until the move of every element on this PE is deferred.
  void winPoll() {
    int local = 0, deferred = 0;
    for (int i = 0; i < nElems; i++) {
      Elem* e = elemsProxy[i].ckLocal();
      if (e == nullptr) continue;
      local++;
      deferred += (e->getCkLocRec()->pendingMigrateTo != -1);
    }
    if (deferred < local) {
      CcdCallFnAfter(sendLater, new CkCallback(CkIndex_Probe::winPoll(), thisProxy[CkMyPe()]),
                     1);
      return;
    }
    contribute(CkCallback(CkReductionTarget(Main, winDeferred), mainProxy));
  }

  void winCount() {
    int n = winSeen;
    contribute(sizeof(int), &n, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, winCounted), mainProxy));
  }
};

// -rebuild: elements 0..kRebuildStay-1 start on PE 0, the others on PE 1.
class RebuildMap : public CBase_RebuildMap {
 public:
  RebuildMap() {}
  int procNum(int, const CkArrayIndex& idx) override {
    return idx.data()[0] < kRebuildStay ? 0 : 1;
  }
};

// -dropmove: every element starts on PE 0.
class FirstPeMap : public CBase_FirstPeMap {
 public:
  FirstPeMap() {}
  int procNum(int, const CkArrayIndex&) override { return 0; }
};

#include "migmanifest.def.h"
