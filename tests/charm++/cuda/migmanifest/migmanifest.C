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
// allocation outside the device pool until only MB megabytes are free, so that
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
// element must end on the PE its move was ordered to.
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
/*readonly*/ CProxy_ChanSender chanSenderProxy;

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
    }
    delete m;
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
    if (useChan && !dropMove)
      CkAbort("migmanifest: -chan 1 needs -dropmove 1; it checks the channels of moves the "
              "balancer orders and the elements' safe points then drop or make");
    if (putBack && (!useChan || leaveMB > 0))
      CkAbort("migmanifest: -putback 1 needs -dropmove 1 -chan 1 and no -leave; it holds the "
              "closing acks of the channels of the moves the balancer ordered, puts the moves "
              "back, and then makes them");
    if (putBack && CkNodeOf(0) != CkNodeOf(1))
      CkAbort("migmanifest: -putback needs PE 0 and PE 1 in one process; PE 1 waits for "
              "PE 0's signal in process memory");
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
    if (leaveMB > 0)
      CkPrintf("migmanifest: ballast leaves %d MB free on each device %s\n", leaveMB,
               dropMove ? "after the step's moves are buffered" : "before round 0");
    mainProxy = thisProxy;
    // Before the array: elements placed on this PE are constructed inside
    // ckNew, and each Elem constructor sends its channel through chanSenderProxy.
    if (useChan) chanSenderProxy = CProxy_ChanSender::ckNew();
    if (dropMove) {
      CkArrayOptions opts(nElems);
      opts.setMap(CProxy_FirstPeMap::ckNew());
      elemsProxy = CProxy_Elem::ckNew(opts);
    } else {
      elemsProxy = CProxy_Elem::ckNew(nElems);
    }
    if (leaveMB > 0) ballast = CProxy_Ballast::ckNew();
    if (useMigrateMe || dropMove) probe = CProxy_Probe::ckNew();
  }

  // Every element is constructed, its device buffers allocated; pes[i] is
  // element i's PE.
  void built(int n, int* pes) {
    if (n != nElems) CkAbort("migmanifest: built reported %d PEs for %d elements", n, nElems);
    elemPe.assign(pes, pes + n);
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
    if (leaveMB > 0)
      ballast[0].fill(leaveMB, 0);
    else
      startRound();
  }

  void ballastDone() {
    if (dropMove)
      openWindows();
    else
      startRound();
  }

  // -dropmove: the ballast is freed; the second step starts.
  void ballastReleased() { afterDropStep(); }

  // -chan: every channel took the put made before the step.
  void chanReady() {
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
    putBackGo.store(1, std::memory_order_release);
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

class Elem : public CBase_Elem {
  unsigned char* d_a = nullptr;
  unsigned char* d_b = nullptr;
  unsigned char* d_z = nullptr;
  unsigned char* d_c = nullptr;   // -chan: written only by the channel's puts
  size_t na = 0, nb = 0, nc = 0;
  CkChannel my_ch;                // -chan
  int step = 0;
  int lastPe = -1;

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
    usesAtSync = !useMigrateMe;
    usesAutoMeasure = !dropMove;  // -dropmove: the loads come from UserSetLBLoad
    na = (size_t)elemKB * 1024;
    nb = na / 2;
    if (na) hapiCheck(hapiMalloc((void**)&d_a, na));
    if (nb) hapiCheck(hapiMalloc((void**)&d_b, nb));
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
    AtSync();
  }

  void ResumeFromSync() { checkStep(); }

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

  // -putback: polls until the move waits for no channel work, then reports:
  // the ack has come, and its kick found the window closed.
  void awaitPutBack() {
    const CkLocRec* rec = getCkLocRec();
    if (rec->pendingMigrateTo != -1 || rec->outstandingChannelWork > 0) {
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
      take = freeBytes - leave;
      const hapiError_t err = hapiMallocRaw(&block, take);
      if (err != hapiSuccess)
        CkAbort("migmanifest: PE %d could not allocate %zu MB of ballast (%zu MB free on its "
                "device, -leave %d): %s",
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
// previous puts caused has been answered.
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
    if (round == 0) {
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
};

// -dropmove: every element starts on PE 0.
class FirstPeMap : public CBase_FirstPeMap {
 public:
  FirstPeMap() {}
  int procNum(int, const CkArrayIndex&) override { return 0; }
};

#include "migmanifest.def.h"
