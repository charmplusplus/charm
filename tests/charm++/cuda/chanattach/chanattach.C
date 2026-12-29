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
//     (HELD): the main chare has PE 3 end the spin, PE 2 forwards the
//     request, its answer releases the hold, and f[0] migrates to PE 4 and
//     puts 2. Without the hold f[0] is packed with its attach unanswered,
//     where() runs on PE 4 (MOVED), and the run fails. It goes on to show what the hold prevents: put 2
//     completes from PE 4 while the first request still waits on PE 2, the
//     spin then ends, and the receiver handles that request last and takes
//     the copy that left for the current sender.
//  4. Puts 3 and 4 must complete (-variant 1: the receiver first migrates
//     once more, to PE 5). Every put's data is checked on arrival.
//
// Each step waits for a report or for quiescence, and a put that never
// completes is found at quiescence. No timer decides anything.
#include <atomic>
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
static const char* const kCell = "cell M132 migrateMeCkChannel: the sender migrated before attach()'s answer";

// What the elements and PE 2 report to the main chare, ev(kind, a, b).
enum {
  SPINNING = 1,  // PE 2 spins
  WHERE,         // f[0]'s message to itself ran: a its PE, b whether its attach was answered
  LANDED,        // an element arrived: a its index, b (f[0]) whether its attach was answered at its pack
  SENT,          // a put's source is done: a the count
  TAKEN          // the receiver took a put and found its data: a the put's tag
};

static double value(int tag, int i) { return 1000.0 * tag + i; }

class Main : public CBase_Main {
  int variant = 0, step = 0, sent = 0, taken = 0, rmoves = 0;
  bool let = false, moved = false, landed = false;

  void qd() { CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy)); }
  void endSpin() {
    let = true;
    sp[3].letGo();
    qd();
  }
  void fail(const char* what) {
    CkAbort("[chanattach] FAIL (variant %d): %s%s%s\n", variant, what, moved ? "; " : "", moved ? kCell : "");
  }
  void need(int n) {
    if (sent == n && taken == n) return;
    char b[160];
    snprintf(b, sizeof(b), "quiescence with put %d not complete (%d source-dones, %d taken)", n, sent, taken);
    fail(b);
  }
  void put3() {
    f[0].put(3);
    qd();
  }

 public:
  Main(CkArgMsg* m) {
    for (int i = 1; i < m->argc; i++) {
      if (!strcmp(m->argv[i], "-variant") && i + 1 < m->argc) variant = atoi(m->argv[++i]);
      else CkAbort("usage: chanattach [-variant 0|1], with +pe 6 in three processes\n");
    }
    if (variant != 0 && variant != 1) CkAbort("chanattach: -variant takes 0 or 1\n");
    if (CkNumPes() != 6 || CkNumNodes() != 3 || CkNodeOf(2) != CkNodeOf(3) || CkNodeOf(0) == CkNodeOf(2) ||
        CkNodeOf(4) == CkNodeOf(2))
      CkAbort("chanattach: run with +pe 6 in three processes of two PEs (this run: %d PEs, %d processes)\n",
              CkNumPes(), CkNumNodes());
    delete m;
    CkPrintf("[chanattach] variant %d: f[0] attaches to f[2]'s channel while its request waits on PE 2, then "
             "calls migrateMe; puts 2-4 follow%s\n",
             variant, variant == 1 ? ", and the receiver migrates once more before put 3" : "");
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
        f[2].move(4);
        qd();
        return;
      case 2:
        if (rmoves != 1) fail("quiescence before the receiver landed on PE 4");
        sp[2].spin();  // then SPINNING, then WHERE (ev)
        return;
      case 3:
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
        if (moved) fail("puts 1-4 completed and were verified, but f[0] left PE 0 before attach()'s answer");
        CkPrintf("[chanattach] PASS (variant %d): f[0]'s migration waited for attach()'s answer; puts 1-4 verified\n",
                 variant);
        CkExit();
        return;
    }
  }

  void ev(int kind, int a, int b) {
    switch (kind) {
      case SPINNING:
        f[0].attachMove(4);
        break;
      case WHERE:
        if (a == 0) {
          if (b)
            fail("attach() was answered while PE 2 spun: its request did not wait on the receiver's old PE, so the run "
                 "did not reach the case");
          CkPrintf("[chanattach] HELD: f[0]'s message to itself ran on PE 0; its migration waits for attach()'s "
                   "answer\n");
          endSpin();
        } else {
          moved = true;
          CkPrintf("[chanattach] MOVED: f[0]'s message to itself ran on PE %d: f[0] left PE 0 with its attach "
                   "unanswered (%s); the run goes on to show the effect\n",
                   a, kCell);
        }
        break;
      case LANDED:
        if (a == 2) {
          rmoves++;
          break;
        }
        if (a != 0 || step != 3 || landed) fail("an element landed that the script did not migrate");
        landed = true;
        if (!b) moved = true;  // packed with its attach unanswered
        f[0].put(2);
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
    char b[200];
    snprintf(b, sizeof(b), "wrong data in put %d at index %d: expected %.0f, found %.0f; no error was reported", tag,
             index, expected, got);
    fail(b);
  }
};

class Spin : public CBase_Spin {
 public:
  Spin() {}
  // PE 2: report, then take no message until PE 3 sets the flag.
  void spin() {
    mainProxy.ev(SPINNING, 0, 0);
    while (!go.load(std::memory_order_acquire)) {
    }
  }
  void letGo() { go.store(1, std::memory_order_release); }
};

class F : public CBase_F {
  double* h = nullptr;  // pinned host buffer: what a put writes, what the receiver reads back
  double* d = nullptr;  // device buffer: f[2]'s channel buffer, f[0]'s source
  hapiStream_t st = 0;
  CkChannel mine;  // f[2]: its channel
  CkChannel peer;  // f[0]: its copy of f[2]'s channel
  int nDone = 0;   // f[0]: puts whose source is done
  bool answeredAtPack = false;  // f[0]: whether its attach had been answered when it was packed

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
  ~F() {
    if (h) {
      hapiFreeHost(h);
      hapiFree(d);
      hapiStreamDestroy(st);
    }
  }
  void pup(PUP::er& p) {
    if (p.isUnpacking()) init();
    if (p.isPacking()) answeredAtPack = peer.isAttached();
    p | nDone;
    p | answeredAtPack;
    p | mine;
    p | peer;
    if (p.isUnpacking() && thisIndex == 2) mine.reopen(d);
  }
  void ckJustMigrated() {
    ArrayElement::ckJustMigrated();
    mainProxy.ev(LANDED, thisIndex, answeredAtPack ? 1 : 0);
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
  void sent() { mainProxy.ev(SENT, ++nDone, 0); }
  void move(int pe) { migrateMe(pe); }
  // migrateMe sends the element the move (ckEmigrateCounted); the message to
  // itself, queued behind it, runs here only if the move waited, and is
  // forwarded to the new PE if the element left.
  void attachMove(int pe) {
    peer.attach();
    migrateMe(pe);
    thisProxy[thisIndex].where();
  }
  void where() { mainProxy.ev(WHERE, CkMyPe(), peer.isAttached() ? 1 : 0); }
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
    mainProxy.ev(TAKEN, tag, 0);
  }
};

#include "chanattach.def.h"
