// chanrestart: a device channel set up again after a restart from a disk
// checkpoint, as the manual prescribes ("GPU Channels", Ownership: construct
// and exchange it again). Two PEs; f[1] receives and f[0] sends, element i on
// PE i.
//
// Run 1 (chanrestart +p2): f[1] constructs a channel and sends it to f[0],
// which keeps it (peer = ch) and makes puts 1 and 2; each put's data is
// checked on arrival. Both elements carry their channels in their pup. The
// main chare then writes a disk checkpoint to chanrestart.log and exits.
//
// Run 2 (chanrestart +p2 +restart chanrestart.log): the checkpoint's callback
// has f[1] construct its channel again and send it to f[0], which assigns it
// over its restored copy and makes puts 3 and 4, checked the same way.
// Channel ids come from a per-PE counter that starts at 0 in every run, so
// f[1]'s new channel, the first one made on PE 1 in either run, has the id of
// the restored copy: the assignment is over a copy of the same channel that
// made 2 puts. Unless the restored copy starts counting its puts at 0, the
// assignment aborts as if the channel had been sent to its sender twice
// ("was assigned again over a sender's copy that has made 2 put(s)").
//
// f[0] prints both ids before the assignment, and the main chare checks that
// they and run 1's id are equal: a run whose ids differ fails with "did not
// reach the case", since its assignment is not over the same channel. Every
// step waits for quiescence; no timer decides anything.
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "chanrestart.decl.h"
#include "hapi.h"

/* readonly */ CProxy_Main mainProxy;
/* readonly */ CProxy_F f;

static const int N = 1024;  // doubles per put
static const char* const kLog = "chanrestart.log";

// What the elements report to the main chare, ev(kind, a).
enum {
  SENT = 1,  // a put's source is done: a the count
  TAKEN      // the receiver took a put and found its data: a the put's tag
};

static double value(int tag, int i) { return 1000.0 * tag + i; }

class Main : public CBase_Main {
  bool restarted = false;  // not pupped: true only in the restarted run
  int step = 0, sent = 0, taken = 0;
  CmiUInt8 firstId = 0;    // run 1's channel
  bool idsSeen = false;    // not pupped: f[0] reported the ids of this run's exchange
  CmiUInt8 restoredId = 0, freshId = 0;

  void qd() { CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy)); }
  void fail(const char* fmt, ...) {
    char b[400];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(b, sizeof(b), fmt, ap);
    va_end(ap);
    CkAbort("[chanrestart] FAIL (%s): %s\n", restarted ? "restart" : "run 1", b);
  }
  void need(int n) {
    if (sent == n && taken == n) return;
    fail("quiescence with put %d not complete (%d source-dones, %d taken)", n, sent, taken);
  }

 public:
  Main(CkArgMsg* m) {
    if (m->argc > 1) CkAbort("usage: chanrestart +p2, then chanrestart +p2 +restart %s\n", kLog);
    if (CkNumPes() != 2) CkAbort("chanrestart: run with +p2 (this run: %d PEs)\n", CkNumPes());
    delete m;
    mainProxy = thisProxy;
    f = CProxy_F::ckNew(2);
    f[1].setup();
    qd();
  }
  Main(CkMigrateMessage* m) : CBase_Main(m), restarted(true) {}
  void pup(PUP::er& p) {
    p | step;
    p | sent;
    p | taken;
    p | firstId;
  }

  void quiet() {
    switch (step++) {
      case 0:  // run 1: f[0] holds the channel
        if (!idsSeen) fail("quiescence before f[0] took the channel");
        if (restoredId != 0) fail("f[0]'s copy held channel %llx before the exchange", (unsigned long long)restoredId);
        firstId = freshId;
        f[0].put(1);
        qd();
        return;
      case 1:
        need(1);
        f[0].put(2);
        qd();
        return;
      case 2:
        need(2);
        CkPrintf("[chanrestart] run 1: channel %llx of f[1] exchanged, puts 1 and 2 verified; writing a checkpoint to "
                 "%s\n", (unsigned long long)firstId, kLog);
        CkStartCheckpoint(kLog, CkCallback(CkIndex_Main::checkpointed(), thisProxy));
        return;
      case 3:  // the restart: f[0] assigned f[1]'s new channel over its restored copy
        if (!idsSeen) fail("quiescence before f[0] took the channel constructed again");
        if (restoredId != firstId)
          CkAbort("[chanrestart] FAIL (restart): f[0]'s restored copy holds channel %llx, not run 1's %llx, so the "
                  "run did not reach the case\n", (unsigned long long)restoredId, (unsigned long long)firstId);
        if (freshId != firstId)
          CkAbort("[chanrestart] FAIL (restart): f[1]'s channel constructed again is %llx, not run 1's %llx: the "
                  "assignment was not over a copy of the same channel, so the run did not reach the case\n",
                  (unsigned long long)freshId, (unsigned long long)firstId);
        CkPrintf("[chanrestart] restart: f[1] constructed channel %llx again, run 1's id, and f[0] assigned it over "
                 "its restored copy, which had made 2 puts\n", (unsigned long long)freshId);
        f[0].put(3);
        qd();
        return;
      case 4:
        need(3);
        f[0].put(4);
        qd();
        return;
      case 5:
        need(4);
        CkPrintf("[chanrestart] PASS: after the restart the channel constructed again under run 1's id %llx was "
                 "assigned over the restored copy, and puts 3 and 4 were verified\n", (unsigned long long)firstId);
        CkExit();
        return;
    }
  }

  void checkpointed() {
    if (!restarted) {
      CkPrintf("[chanrestart] checkpoint written; next: chanrestart +p2 +restart %s\n", kLog);
      CkExit();
      return;
    }
    if (CkNumPes() != 2) CkAbort("chanrestart: restart with +p2, as run 1 (this run: %d PEs)\n", CkNumPes());
    CkPrintf("[chanrestart] restarted from %s; run 1's channel was %llx\n", kLog, (unsigned long long)firstId);
    f[1].setup();
    qd();
  }

  void ids(CmiUInt8 restored, CmiUInt8 fresh) {
    idsSeen = true;
    restoredId = restored;
    freshId = fresh;
  }

  void ev(int kind, int a) {
    if (kind == SENT) sent = a;
    else if (kind == TAKEN) taken = a;
  }

  void wrong(int tag, int index, double expected, double got) {
    fail("wrong data in put %d at index %d: expected %.0f, found %.0f; no error was reported", tag, index, expected,
         got);
  }
};

class F : public CBase_F {
  double* h = nullptr;  // pinned host buffer: what a put writes, what the receiver reads back
  double* d = nullptr;  // device buffer: f[1]'s channel buffer, f[0]'s source
  hapiStream_t st = 0;
  CkChannel mine;  // f[1]: its channel
  CkChannel peer;  // f[0]: its copy of f[1]'s channel
  int nDone = 0;   // f[0]: puts whose source is done

  // The buffers are made at first use, also after the restart (not in the restore).
  void ensure() {
    if (h) return;
    hapiCheck(hapiMallocHost((void**)&h, N * sizeof(double)));
    hapiCheck(hapiMalloc((void**)&d, N * sizeof(double)));
    hapiCheck(hapiStreamCreate(&st));
  }
  void onPe() const {
    if (CkMyPe() != thisIndex)
      CkAbort("[chanrestart] FAIL: f[%d] is on PE %d, not PE %d, so the run did not reach the case\n", thisIndex,
              CkMyPe(), thisIndex);
  }

 public:
  F() { onPe(); }
  F(CkMigrateMessage*) {}
  ~F() {
    if (h) {
      hapiFreeHost(h);
      hapiFree(d);
      hapiStreamDestroy(st);
    }
  }
  // The channels go in the pup, as in a program whose elements migrate. No
  // element migrates here, so nothing reopens; after the restart the channel
  // is constructed and exchanged again.
  void pup(PUP::er& p) {
    p | nDone;
    p | mine;
    p | peer;
  }

  void setup() {
    onPe();
    ensure();
    int dev = 0;
    hapiCheck(hapiGetDevice(&dev));
    mine = CkChannel(d, N * sizeof(double), CkMem::Device, dev, CkCallback(CkIndex_F::arrived(NULL), thisProxy[1]));
    thisProxy[0].take(mine);
  }
  void take(CkChannel ch) {
    onPe();
    CkPrintf("[chanrestart] f[0] on PE %d: its copy holds channel %llx; f[1] sent channel %llx\n", CkMyPe(),
             (unsigned long long)peer.id(), (unsigned long long)ch.id());
    fflush(stdout);
    mainProxy.ids(peer.id(), ch.id());
    peer = ch;  // after the restart: over the restored copy of a channel that made 2 puts
  }
  void put(int tag) {
    ensure();
    for (int i = 0; i < N; i++) h[i] = value(tag, i);
    hapiCheck(hapiMemcpyAsync(d, h, N * sizeof(double), hapiMemcpyHostToDevice, st));
    CkPut(peer, d, N * sizeof(double),
          CkPutOpts().stream(st).done(CkCallback(CkIndex_F::sent(), thisProxy[0])).tag(tag));
  }
  void sent() { mainProxy.ev(SENT, ++nDone); }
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
    mainProxy.ev(TAKEN, tag);
  }
};

#include "chanrestart.def.h"
