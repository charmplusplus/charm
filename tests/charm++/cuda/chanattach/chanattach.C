// chanattach: attach() holds the sending element in place until its resolve
// request is answered (cell M132 migrateMeCkChannel). Run with +pe 6 in three
// processes of two PEs, so that PEs 2 and 3 share a process. f[0] sends and
// f[2] receives; element i starts on PE i.
//
//  1. Put 1 is taken and released. The receiver migrates from PE 2 to PE 4,
//     which closes the sender's copy.
//  2. PE 2 spins on a flag in its process's memory. f[0] attaches: the
//     request goes to the receiver's old PE, PE 2, and waits there. f[0] then
//     calls migrateMe(4), which queues the move as a message to the element,
//     and sends itself a message (where), queued behind the move.
//  3. With the hold the move waits for the answer, so where() runs on PE 0
//     (HELD) and finds the move deferred (pendingMigrateTo 4): the main chare
//     has PE 3 end the spin, PE 2 forwards the request, its answer releases
//     the hold, and f[0] migrates to PE 4 and puts 2. Without the hold f[0] is
//     packed with its attach unanswered, where() runs on PE 4 (MOVED), and the
//     run fails. It goes on to show what the hold prevents: put 2 completes
//     from PE 4 while the first request still waits on PE 2, the spin then
//     ends, and the receiver handles that request last and takes the copy
//     that left for the current sender.
//  4. Puts 3 and 4 must complete (-variant 1: the receiver first migrates
//     once more, to PE 5). Every put's data is checked on arrival.
//
// -variant 2: attach() from ckJustMigrated. In step 2 f[0] first migrates to
// PE 1, with nothing holding it. Its ckJustMigrated there attaches, checks
// that the element's migration holds rose, calls migrateMe(4) and sends
// itself where(), which must run on PE 1 with the move deferred. PE 1 knows
// no location of f[2], so the request goes to f[2]'s home, PE 2, and waits.
// From step 3 on as variant 0.
//
// -variant 3: the answer is the news of a destroy. In step 1 the receiver
// destroys its channel in its ckJustMigrated on PE 4. The sender's copy,
// closed by the migration, has no resolution, so it is not told. Step 2 is as
// in variant 0, and the answer to the attach is a closing that expects no
// acknowledgement (NOACK, CHAN_CLOSING_DESTROYED). It must release the hold:
// f[0] lands on PE 4 with isDestroyed() true. Without the release f[0] never
// migrates, and the quiescence after the spin reports it. No put follows.
//
// -variant 4: a sender's copy replaced with its lookup out. Steps 1 and 2 as
// in variant 0, but in step 2 f[0] makes put 2 instead of attaching: its copy
// was closed by the receiver's migration, so the put is staged, and its
// lookup and announce wait on PE 2. The put's done callback runs once the
// staging copy is complete, with the lookup still out; there f[0] assigns an
// empty CkChannel() over its copy, which the manual allows once every done
// callback has run. That must not abort, and must release the lookup's hold:
// the main chare then ends the spin, the receiver reads put 2 (its data is
// checked) and answers the lookup to a copy that is gone (the answer is
// dropped), and at the next quiescence f[0] must migrate to PE 4.
//
// -variant 5: the same, but the sending element is deleted with its lookup
// out. In the done callback f[0] calls migrateMe(4), which waits for its
// holds (the lookup's and the staged put's), and sends itself a message,
// queued behind the move; that
// message finds the move deferred and deletes f[0]. The deletion must not
// abort, put 2 must be read and verified, and the run must reach quiescence.
//
// What was reached is checked, not inferred from queue order: where() reports
// pendingMigrateTo, and f[0]'s pack records whether its copy held an answer.
// A where() on the old PE with no move deferred, or a where() on a new PE
// after a pack that found the attach answered, means the request did not wait
// on PE 2 (a route that skips it, or another queue order such as
// +randomized_msgq): the run fails with "did not reach the case", not with
// the cell. The receiver gets no message from PE 0 or PE 1 after its first
// migration until the attach, so neither PE learns its new location.
//
// Each step waits for a report or for quiescence, and a put that never
// completes is found at quiescence. No timer decides anything.
#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "chanattach.decl.h"
#include "hapi.h"

/* readonly */ CProxy_Main mainProxy;
/* readonly */ CProxy_F f;
/* readonly */ CProxy_Spin sp;

static std::atomic<int> go{0};   // ends PE 2's spin; set by PE 3, in the same process
static const int N = 1024;       // doubles per put
static const int kTarget = 4;    // where f[0]'s migrateMe after the attach sends it
static const char* const kCellName = "cell M132 migrateMeCkChannel";
static const char* const kCell = "cell M132 migrateMeCkChannel: the sender migrated before attach()'s answer";

// What the elements and PE 2 report to the main chare, ev(kind, a, b, c).
enum {
  SPINNING = 1,  // PE 2 spins
  WHERE,         // f[0]'s message to itself ran: a its PE, b whether its copy holds an answer, c its pendingMigrateTo
  LANDED,        // an element arrived: a its index; f[0]: b whether its copy held an answer at its pack, c isDestroyed()
  SENT,          // a put's source is done: a the count
  TAKEN,         // the receiver took a put and found its data: a the put's tag
  STAGED_DONE,   // variant 4: put 2's done callback ran on PE a; b whether its lookup was answered
  DELETING       // variant 5: f[0] is deleted on PE a; b whether its lookup was answered, c its pendingMigrateTo
};

static double value(int tag, int i) { return 1000.0 * tag + i; }

class Main : public CBase_Main {
  int variant = 0, step = 0, sent = 0, taken = 0, rmoves = 0;
  bool let = false, moved = false, landed = false, chanDestroyed = false;
  int wherePe = -1;                 // a where() that ran on a new PE, until LANDED classifies it
  int landedAnswered = 0, landedDestroyed = 0;
  int stage45 = 0;                  // variants 4 and 5: the steps after the spin

  // The PE f[0] attaches on.
  int oldPe() const { return variant == 2 ? 1 : 0; }
  void qd() { CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy)); }
  void endSpin() {
    let = true;
    sp[3].letGo();
    qd();
  }
  void fail(const char* fmt, ...) {
    char b[400];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(b, sizeof(b), fmt, ap);
    va_end(ap);
    CkAbort("[chanattach] FAIL (variant %d): %s%s%s\n", variant, b, moved ? "; " : "", moved ? kCell : "");
  }
  // The event the run checks did not happen the way the run needs: no verdict on the hold.
  void notReached(const char* fmt, ...) {
    char b[400];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(b, sizeof(b), fmt, ap);
    va_end(ap);
    CkAbort("[chanattach] FAIL (variant %d): %s, so the run did not reach the case\n", variant, b);
  }
  void need(int n) {
    if (sent == n && taken == n) return;
    fail("quiescence with put %d not complete (%d source-dones, %d taken)", n, sent, taken);
  }
  void put3() {
    f[0].put(3);
    qd();
  }
  // A where() off the old PE is the hold's failure only if the pack found the attach unanswered.
  void whereVerdict() {
    if (wherePe < 0 || !landed) return;
    if (landedAnswered)
      notReached("f[0]'s message to itself ran on PE %d, after f[0] migrated, but f[0]'s pack found its attach "
                 "answered: the request did not wait on PE 2", wherePe);
    moved = true;
    CkPrintf("[chanattach] MOVED: f[0]'s message to itself ran on PE %d: f[0] left PE %d with its attach "
             "unanswered (%s); the run goes on to show the effect\n",
             wherePe, oldPe(), kCell);
  }
  void quiet3();   // variant 3 after the spin; defined after F
  void quiet45();  // variants 4 and 5 after the spin; defined after F

 public:
  Main(CkArgMsg* m) {
    for (int i = 1; i < m->argc; i++) {
      if (!strcmp(m->argv[i], "-variant") && i + 1 < m->argc) variant = atoi(m->argv[++i]);
      else CkAbort("usage: chanattach [-variant 0|1|2|3|4|5], with +pe 6 in three processes\n");
    }
    if (variant < 0 || variant > 5) CkAbort("chanattach: -variant takes 0 to 5\n");
    if (CkNumPes() != 6 || CkNumNodes() != 3 || CkNodeOf(2) != CkNodeOf(3) || CkNodeOf(0) == CkNodeOf(2) ||
        CkNodeOf(4) == CkNodeOf(2) || CkNodeOf(1) == CkNodeOf(2))
      CkAbort("chanattach: run with +pe 6 in three processes of two PEs (this run: %d PEs, %d processes)\n",
              CkNumPes(), CkNumNodes());
    delete m;
    static const char* const what[] = {
        "f[0] attaches to f[2]'s channel while its request waits on PE 2, then calls migrateMe; puts 2-4 follow",
        "as variant 0, and the receiver migrates once more before put 3",
        "f[0] migrates to PE 1 and attaches in ckJustMigrated while its request waits on PE 2, then calls "
        "migrateMe; puts 2-4 follow",
        "the receiver destroys its channel after migrating; f[0] attaches while its request waits on PE 2, then "
        "calls migrateMe, and the answer is the news of the destroy",
        "f[0] makes a staged put while its lookup waits on PE 2, and replaces its copy in the put's done callback",
        "f[0] makes a staged put while its lookup waits on PE 2, and is deleted after the put's done callback"};
    CkPrintf("[chanattach] variant %d: %s\n", variant, what[variant]);
    mainProxy = thisProxy;
    sp = CProxy_Spin::ckNew();
    f = CProxy_F::ckNew(6);
    f[2].setup();
    qd();
  }

  void quiet() {
    switch (step++) {
      case 0:  // f[0] has the channel
        f[0].put(1);
        qd();
        return;
      case 1:
        need(1);
        if (variant == 3) f[2].moveDestroy(4);
        else f[2].move(4);
        qd();
        return;
      case 2:
        if (rmoves != 1) fail("quiescence before the receiver landed on PE 4");
        if (variant == 3 && !chanDestroyed) fail("quiescence before the receiver's destroy() completed");
        sp[2].spin();  // then SPINNING, then WHERE (ev)
        return;
      case 3:
        if (variant == 3) {
          quiet3();
          return;
        }
        if (variant >= 4) {
          step--;  // quiet45 counts its own steps
          quiet45();
          return;
        }
        need(2);
        if (!landed) fail("quiescence before f[0] landed on PE 4");
        if (variant == 1) {
          f[2].move(5);
          qd();
          return;
        }
        step++;
        put3();
        return;
      case 4:  // variant 1
        if (rmoves != 2) fail("quiescence before the receiver landed on PE 5");
        put3();
        return;
      case 5:
        need(3);
        f[0].put(4);
        qd();
        return;
      case 6:
        need(4);
        if (moved) fail("puts 1-4 completed and were verified, but f[0] left PE %d before attach()'s answer", oldPe());
        CkPrintf("[chanattach] PASS (variant %d): f[0]'s migration waited for attach()'s answer%s; puts 1-4 verified\n",
                 variant, variant == 2 ? " (attach() called from ckJustMigrated)" : "");
        CkExit();
        return;
    }
  }

  void destroyed() { chanDestroyed = true; }

  void ev(int kind, int a, int b, int c) {
    switch (kind) {
      case SPINNING:
        if (variant == 2) f[0].hopAttach(1);
        else if (variant >= 4) f[0].stagedPut(2, variant);
        else f[0].attachMove(kTarget);
        break;
      case STAGED_DONE:
      case DELETING:
        if (b) notReached("put 2's lookup was answered while PE 2 spun: it did not wait on the receiver's old PE");
        if (kind == DELETING && c != kTarget)
          notReached("f[0]'s message to itself ran with no move deferred (pendingMigrateTo %d)", c);
        sent = 2;  // put 2's done callback has run
        CkPrintf("[chanattach] %s on PE %d with put 2's lookup unanswered%s\n",
                 kind == STAGED_DONE ? "STAGED: f[0] replaced its copy in put 2's done callback"
                                     : "DELETED: f[0] was deleted after put 2's done callback",
                 a, kind == DELETING ? " and its move to PE 4 deferred" : "");
        endSpin();
        break;
      case WHERE:
        if (a == oldPe()) {
          if (b)
            notReached("attach() was answered while PE 2 spun: its request did not wait on the receiver's old PE");
          if (c != kTarget)
            notReached("f[0]'s message to itself ran on PE %d with no move deferred (pendingMigrateTo %d): it ran "
                       "before the move message", a, c);
          CkPrintf("[chanattach] HELD: f[0]'s message to itself ran on PE %d with its move to PE %d deferred; the "
                   "migration waits for attach()'s answer\n", a, c);
          endSpin();
        } else {
          wherePe = a;
          whereVerdict();
        }
        break;
      case LANDED:
        if (a == 2) {
          rmoves++;
          break;
        }
        if (variant >= 4) {
          if (a != 0 || variant != 4 || stage45 != 1 || landed) fail("an element landed that the script did not migrate");
          landed = true;
          break;
        }
        if (a != 0 || step != 3 || landed) fail("an element landed that the script did not migrate");
        landed = true;
        landedAnswered = b;
        landedDestroyed = c;
        if (!b) moved = true;  // packed with its attach unanswered
        whereVerdict();
        if (variant == 3) {
          if (!let) endSpin();  // no put follows; without the hold the spin must still end
        } else {
          f[0].put(2);
        }
        break;
      case SENT:
        sent = a;
        break;
      case TAKEN:
        taken = a;
        break;
    }
    // Without the hold, the spin ends once put 2 is complete.
    if (step == 3 && !let && sent == 2 && taken == 2) endSpin();
  }

  void wrong(int tag, int index, double expected, double got) {
    fail("wrong data in put %d at index %d: expected %.0f, found %.0f; no error was reported", tag, index, expected,
         got);
  }
};

class Spin : public CBase_Spin {
 public:
  Spin() {}
  // PE 2: report, then take no message until PE 3 sets the flag.
  void spin() {
    mainProxy.ev(SPINNING, 0, 0, 0);
    while (!go.load(std::memory_order_acquire)) {
    }
  }
  void letGo() { go.store(1, std::memory_order_release); }
};

class F : public CBase_F {
  double* h = nullptr;  // pinned host buffer: what a put writes, what the receiver reads back
  double* d = nullptr;  // device buffer: f[2]'s channel buffer, f[0]'s source
  hapiStream_t st = 0;
  // Frees the buffers after the channels below are destroyed: a copy deleted
  // with its element (variant 5) may still hold d as a registered source.
  struct Buffers {
    F* f;
    ~Buffers() {
      if (f->h) {
        hapiFreeHost(f->h);
        hapiFree(f->d);
        hapiStreamDestroy(f->st);
      }
    }
  } buffers{this};
  CkChannel mine;  // f[2]: its channel
  CkChannel peer;  // f[0]: its copy of f[2]'s channel
  int nDone = 0;   // f[0]: puts whose source is done
  int doneAction = 0;             // f[0], variants 4 and 5: what put 2's done callback does
  bool answeredAtPack = false;    // f[0]: whether its copy held an answer (a resolution or a destroy) when packed
  bool attachOnArrival = false;   // f[0], variant 2: attach in the next ckJustMigrated
  bool destroyOnArrival = false;  // f[2], variant 3: destroy the channel in the next ckJustMigrated

  void init() {
    hapiCheck(hapiMallocHost((void**)&h, N * sizeof(double)));
    hapiCheck(hapiMalloc((void**)&d, N * sizeof(double)));
    hapiCheck(hapiStreamCreate(&st));
  }

 public:
  F() {
    if (CkMyPe() != thisIndex) CkAbort("chanattach: f[%d] starts on PE %d, not PE %d\n", thisIndex, CkMyPe(), thisIndex);
    init();
  }
  F(CkMigrateMessage*) {}
  void pup(PUP::er& p) {
    if (p.isUnpacking()) init();
    if (p.isPacking()) answeredAtPack = peer.isAttached() || peer.isDestroyed();
    p | nDone;
    p | answeredAtPack;
    p | attachOnArrival;
    p | destroyOnArrival;
    p | mine;
    p | peer;
    if (p.isUnpacking() && thisIndex == 2) mine.reopen(d);
  }
  void ckJustMigrated() {
    ArrayElement::ckJustMigrated();
    if (destroyOnArrival) {
      destroyOnArrival = false;
      mine.destroy(CkCallback(CkIndex_Main::destroyed(), mainProxy));
    }
    if (attachOnArrival) {
      // Variant 2, on PE 1: the location manager calls this, not an entry method.
      attachOnArrival = false;
      CkLocRec* rec = getCkLocRec();
      const int h0 = rec->migrationHolds;
      peer.attach();
      if (rec->migrationHolds <= h0)
        CkAbort("[chanattach] FAIL (variant 2): attach() called from ckJustMigrated took no migration hold (the "
                "element's holds stayed %d), so a migration asked before its answer does not wait (%s)\n",
                rec->migrationHolds, kCellName);
      migrateMe(kTarget);
      thisProxy[thisIndex].where();
      return;  // the hop to PE 1 is not reported
    }
    mainProxy.ev(LANDED, thisIndex, answeredAtPack ? 1 : 0, peer.isDestroyed() ? 1 : 0);
  }

  void setup() {
    int dev = 0;
    hapiCheck(hapiGetDevice(&dev));
    mine = CkChannel(d, N * sizeof(double), CkMem::Device, dev, CkCallback(CkIndex_F::arrived(NULL), thisProxy[2]));
    thisProxy[0].take(mine);
  }
  void take(CkChannel ch) { peer = ch; }
  void put(int tag) {
    for (int i = 0; i < N; i++) h[i] = value(tag, i);
    hapiCheck(hapiMemcpyAsync(d, h, N * sizeof(double), hapiMemcpyHostToDevice, st));
    CkPut(peer, d, N * sizeof(double),
          CkPutOpts().stream(st).done(CkCallback(CkIndex_F::sent(), thisProxy[0])).tag(tag));
  }
  void sent() { mainProxy.ev(SENT, ++nDone, 0, 0); }
  void move(int pe) { migrateMe(pe); }
  // Variant 3, f[2]: destroy the channel once it lands (sent while f[2] is
  // still on PE 2, so PE 0 learns nothing of the new location).
  void moveDestroy(int pe) {
    destroyOnArrival = true;
    migrateMe(pe);
  }
  // Variant 2, f[0]: nothing is out, so the hop is not held.
  void hopAttach(int pe) {
    attachOnArrival = true;
    migrateMe(pe);
  }
  // migrateMe sends the element the move (ckEmigrateCounted); the message to
  // itself, queued behind it, runs here only if the move waited, and is
  // forwarded to the new PE if the element left.
  void attachMove(int pe) {
    peer.attach();
    migrateMe(pe);
    thisProxy[thisIndex].where();
  }
  void where() {
    mainProxy.ev(WHERE, CkMyPe(), (peer.isAttached() || peer.isDestroyed()) ? 1 : 0, getCkLocRec()->pendingMigrateTo);
  }
  // Variants 4 and 5, f[0]: the copy was closed by the receiver's migration, so
  // put 2 is staged; its lookup and its announce wait on PE 2.
  void stagedPut(int tag, int variant) {
    doneAction = variant;
    for (int i = 0; i < N; i++) h[i] = value(tag, i);
    hapiCheck(hapiMemcpyAsync(d, h, N * sizeof(double), hapiMemcpyHostToDevice, st));
    CkPut(peer, d, N * sizeof(double),
          CkPutOpts().stream(st).done(CkCallback(CkIndex_F::stagedDone(), thisProxy[0])).tag(tag));
    if (peer.isAttached() || peer.putQueued())
      CkAbort("[chanattach] FAIL (variant %d): put 2 was not staged (attached %d, queued %d), so the run did not "
              "reach the case\n", variant, (int)peer.isAttached(), (int)peer.putQueued());
  }
  // Put 2's done callback: its staging copy is complete.
  void stagedDone() {
    const int answered = (peer.isAttached() || peer.isDestroyed()) ? 1 : 0;
    if (doneAction == 4) {
      mainProxy.ev(STAGED_DONE, CkMyPe(), answered, 0);
      peer = CkChannel();  // the copy replaced with its lookup out
      return;
    }
    migrateMe(kTarget);  // waits for the lookup's hold
    thisProxy[thisIndex].deleteSelf();
  }
  // Variant 5: queued behind the move, which waits.
  void deleteSelf() {
    mainProxy.ev(DELETING, CkMyPe(), (peer.isAttached() || peer.isDestroyed()) ? 1 : 0,
                 getCkLocRec()->pendingMigrateTo);
    ckDestroy();  // with the lookup out: the copy's destructor ends its hold
  }
  void arrived(CkDataMsg* m) {
    const CkChannelEvent* e = mine.event(m);
    delete m;
    if (!e) return;  // an event the runtime consumed
    const int tag = (int)e->tag;
    hapiCheck(hapiMemcpyAsync(h, d, N * sizeof(double), hapiMemcpyDeviceToHost, st));
    hapiCheck(hapiStreamSynchronize(st));
    for (int i = 0; i < N; i++)
      if (h[i] != value(tag, i)) {
        mainProxy.wrong(tag, i, value(tag, i), h[i]);
        return;
      }
    mine.release();
    mainProxy.ev(TAKEN, tag, 0, 0);
  }
  // Variant 3, f[0] at the last quiescence: where it is and what holds it.
  int holds() const { return getCkLocRec()->migrationHolds; }
  int pendingTo() const { return getCkLocRec()->pendingMigrateTo; }
};

// Variant 3, at the quiescence after the spin ended: f[0] must have landed on
// PE 4 with its copy told of the destroy.
void Main::quiet3() {
  if (!landed) {
    F* e = f[0].ckLocal();   // still on PE 0, with the main chare
    if (e)
      fail("quiescence with f[0] still on PE %d, with %d migration hold(s) and its move to PE %d waiting: the answer "
           "to its attach, the news of the destroy (a NOACK closing), did not release attach()'s hold (%s)",
           CkMyPe(), e->holds(), e->pendingTo(), kCellName);
    fail("quiescence before f[0] landed on PE %d, and f[0] is not on PE %d", kTarget, CkMyPe());
  }
  if (moved) fail("f[0] landed, but its pack found its attach unanswered");
  if (!landedDestroyed) fail("f[0] landed, but its copy does not know that the channel was destroyed");
  CkPrintf("[chanattach] PASS (variant 3): the news of the destroy answered attach() and released its hold; f[0] "
           "migrated after it, and its copy knows the channel is destroyed\n");
  CkExit();
}

// Variants 4 and 5, at each quiescence after the spin ended.
void Main::quiet45() {
  switch (stage45++) {
    case 0:
      need(2);
      if (variant == 5) {
        if (f[0].ckLocal() != NULL) fail("quiescence with f[0] still on PE %d after its deletion", CkMyPe());
        CkPrintf("[chanattach] PASS (variant 5): f[0] was deleted with its staged put's lookup out and its move "
                 "deferred; put 2 was read and verified, and the late answer found no copy\n");
        CkExit();
        return;
      }
      f[0].move(kTarget);
      qd();
      return;
    case 1:
      if (!landed) {
        F* e = f[0].ckLocal();  // still on PE 0, with the main chare
        if (e)
          fail("quiescence with f[0] still on PE %d, with %d migration hold(s) and its move to PE %d waiting: "
               "replacing its copy did not release the hold of the lookup it had out (%s)",
               CkMyPe(), e->holds(), e->pendingTo(), kCellName);
        fail("quiescence before f[0] landed on PE %d, and f[0] is not on PE %d", kTarget, CkMyPe());
      }
      CkPrintf("[chanattach] PASS (variant 4): f[0] replaced its copy in a staged put's done callback with the "
               "put's lookup out; put 2 was read and verified, the late answer found no copy, and f[0] migrated "
               "after it\n");
      CkExit();
      return;
  }
}

#include "chanattach.def.h"
