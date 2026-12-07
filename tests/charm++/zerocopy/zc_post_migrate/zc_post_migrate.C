// An array element that is asked to migrate while zerocopy Post API transfers
// into it are under way (charm issue #4382). Its regular entry method must
// receive the buffer the element posted, and the element must still move.
//
// One element E moves between PE 0 and PE 1. Phases:
//
//  A. The post entry method posts E's buffer and starts the move itself with
//     ckMigrate, which moves at once, as a balancer's order does (migrateMe
//     only sends E a message). The move must wait for the regular entry
//     method, which must get that buffer's address. This order does not depend
//     on the message queue.
//  B. The main chare, on PE 0, sends E a Post API message and then a message
//     whose entry method calls migrateMe. Between two processes E receives
//     them in that order; within one process the queue may also run the
//     regular entry method first.
//  C. As B, but the post entry method only matches the buffer (CkMatchBuffer)
//     and E posts it (CkPostBuffer) from a message it sends itself, which
//     reaches E after the migrateMe message: E must run it while its move
//     waits.
//  D. A burst of Post API messages, the migrateMe message, and more Post API
//     messages for as long as E has not arrived, at most `burst` outstanding:
//     E must still move, within a bound, and every regular entry method must
//     get E's buffer.
//  E. (argument "lb", run with +balancer RotateLB) The post entry method
//     matches the buffer and joins a load balancing step (AtSync). E posts
//     the buffer once the balancer's ordered move is being held: until then
//     it sends itself the posting message again. The ordered move must wait
//     for the regular entry method, the step must complete, and E must be
//     resumed once, on the PE it moved to.
//
// E posts round r into slot r % burst of its buffers, so the transfers in
// flight at one time land in different slots. Every regular entry method
// checks the address it received against that slot and then the bytes.
//
// A phase that does not finish within watchdogSeconds aborts the run.
// Broadcasts and several elements per PE are in ../zc_post_migrate_bcast.
#include "zc_post_migrate.decl.h"
#include <cstdint>
#include <cstring>
#include <map>
#include <set>
#include <vector>

CProxy_Main mainProxy;
CProxy_Elem elems;

static const int bufSize = 4 * 1024;
// Each copy of E places its slots at a different offset in its allocation:
// the copy made by a migration can be given the block the old copy just
// freed, and a stale address would then look like its own.
static const int padStep = 64, padSteps = 8;
static const int burst = 16;
static const int maxStream = 20000;     // Post API messages sent while E is held
static const double watchdogSeconds = 120.0;  // a phase that takes longer aborts

enum Kind { kSelfMove, kPost, kAsync, kLB };
enum { PH_A, PH_B, PH_C, PH_D, PH_E };

static char pattern(int round, int i) { return (char)(round * 131 + i * 7); }

class Main : public CBase_Main {
  int iters, iter = 0;
  int phase = -1;         // -1: waiting for E's creation; then PH_A..
  int numPhases = PH_E;   // PH_E only with "lb"
  int resumed = 0;
  int elemPe = -1;        // E's PE as last reported
  int dest = -1;          // where this phase moves E
  bool arrivedThisPhase = false;
  int round = 0, sent = 0, received = 0, streamed = 0;
  std::map<int, std::vector<char>> sources;
  std::set<int> done;     // rounds of this phase whose regular entry method ran
  int phaseSerial = 0;    // counts phases started: the watchdog's mark
  static Main *self;

  static void watchdog(void *arg, double) {
    if (self->phaseSerial != (int)(intptr_t)arg) return;
    CkAbort("zc_post_migrate: iteration %d phase %c made no progress for %g s: %d of %d "
            "regular entry methods ran, E %s\n", self->iter, 'A' + self->phase,
            watchdogSeconds, self->received, self->sent,
            self->arrivedThisPhase ? "arrived" : "has not arrived");
  }

  void sendPost(Kind kind) {
    std::vector<char> &src = sources[round];
    src.resize(bufSize);
    for (int i = 0; i < bufSize; i++) src[i] = pattern(round, i);
    elems[0].recv(CkSendBuffer(src.data()), bufSize, round, (int)kind, dest);
    round++;
    sent++;
  }

  void startPhase() {
    dest = 1 - elemPe;
    arrivedThisPhase = false;
    CcdCallFnAfter(watchdog, (void *)(intptr_t)++phaseSerial, watchdogSeconds * 1000);
    sent = received = streamed = resumed = 0;
    done.clear();
    switch (phase) {
      case PH_A: sendPost(kSelfMove); return;
      case PH_B: sendPost(kPost); break;
      case PH_C: sendPost(kAsync); break;
      case PH_D: for (int i = 0; i < burst; i++) sendPost(kPost); break;
      case PH_E: dest = (elemPe + 1) % CkNumPes();  // RotateLB's choice
                 sendPost(kLB);
                 return;
    }
    elems[0].moveTo(dest);
  }

  void maybeEndPhase() {
    if (!arrivedThisPhase || received < sent) return;
    if (phase == PH_E && resumed != 1) return;
    sources.clear();
    CkPrintf("zc_post_migrate: iteration %d phase %c: %d Post API messages, E moved to PE %d\n",
             iter, 'A' + phase, sent, elemPe);
    if (++phase == numPhases) {
      phase = 0;
      if (++iter == iters) {
        phaseSerial++;
        CkPrintf("zc_post_migrate: PASS (%d iterations)\n", iters);
        CkExit();
        return;
      }
    }
    startPhase();
  }

public:
  Main(CkArgMsg *m) {
    iters = m->argc > 1 ? atoi(m->argv[1]) : 2;
    if (m->argc > 2 && strcmp(m->argv[2], "lb") == 0) numPhases = PH_E + 1;
    delete m;
    if (CkNumPes() < 2) {
      CkPrintf("zc_post_migrate: needs at least 2 PEs; skipped\n");
      CkExit();
      return;
    }
    mainProxy = thisProxy;
    self = this;
    elems = CProxy_Elem::ckNew();
    elems[0].insert(1);
    elems.doneInserting();
  }

  // result: 0 correct, 1 the address is not E's posted buffer, 2 wrong data
  void got(int r, int pe, int result) {
    if (result == 1)
      CkAbort("zc_post_migrate: phase %c round %d: the regular entry method on PE %d "
              "received an address other than the element's posted buffer\n", 'A' + phase, r, pe);
    if (result != 0)
      CkAbort("zc_post_migrate: phase %c round %d: the regular entry method on PE %d "
              "found wrong data in the posted buffer\n", 'A' + phase, r, pe);
    received++;
    done.insert(r);
    // Phase D keeps sending while E has not arrived, round R once round
    // R - burst, which used the same slot, is done.
    while (phase == PH_D && !arrivedThisPhase && done.count(round - burst)) {
      if (++streamed > maxStream)
        CkAbort("zc_post_migrate: E did not move after %d Post API messages\n", maxStream);
      sendPost(kPost);
    }
    maybeEndPhase();
  }

  void resumedOn(int pe) {
    if (phase != PH_E || pe != dest || ++resumed > 1)
      CkAbort("zc_post_migrate: E resumed from the load balancing step on PE %d "
              "(phase %c, expected PE %d, resume %d)\n", pe, 'A' + phase, dest, resumed);
    maybeEndPhase();
  }

  void arrived(int pe) {
    elemPe = pe;
    if (phase == -1) {  // created on PE 1
      phase = 0;
      startPhase();
      return;
    }
    if (pe != dest)
      CkAbort("zc_post_migrate: phase %c: E arrived on PE %d, expected %d\n", 'A' + phase, pe, dest);
    arrivedThisPhase = true;
    maybeEndPhase();
  }
};

Main *Main::self = NULL;

class Elem : public CBase_Elem {
  std::vector<char> bufs;  // burst slots of bufSize, after a pad
  int tag = -1, asyncRound = -1;
  int copy = 0;            // migrations so far: selects the pad

  char *slot(int round) {
    return bufs.data() + (copy % padSteps) * padStep + (size_t)(round % burst) * bufSize;
  }

public:
  Elem() : bufs((size_t)burst * bufSize + padSteps * padStep, 0) {
    usesAtSync = true;
    mainProxy.arrived(CkMyPe());
  }
  Elem(CkMigrateMessage *m) {}

  void pup(PUP::er &p) {
    p | bufs;
    p | tag;
    p | asyncRound;
    p | copy;
    if (p.isUnpacking()) copy++;
  }

  void ckJustMigrated() {
    CBase_Elem::ckJustMigrated();
    mainProxy.arrived(CkMyPe());
  }

  // Post entry method
  void recv(char *&data, int n, int round, int kind, int dest, CkNcpyBufferPost *ncpyPost) {
    if (kind == kSelfMove || kind == kPost) {
      data = slot(round);
      if (kind == kSelfMove) ckMigrate(dest);
      return;
    }
    tag = CkNewPostTag();
    asyncRound = round;
    CkMatchBuffer(ncpyPost, 0, tag);
    if (kind == kAsync) {
      thisProxy[thisIndex].postNow();
    } else {
      AtSync();
      thisProxy[thisIndex].postWhenHeld();
    }
  }

  void postNow() { CkPostBuffer(slot(asyncRound), (size_t)bufSize, tag); }

  // Phase E: posts once the balancer's move order has arrived and is held.
  void postWhenHeld() {
    if (ckLocRec()->postMoveHeld()) postNow();
    else thisProxy[thisIndex].postWhenHeld();
  }

  // Regular entry method
  void recv(char *data, int n, int round, int kind, int dest) {
    int result = 0;
    if (data != slot(round) || n != bufSize)
      result = 1;
    else  // read only E's own buffer: a stale address may point at freed memory
      for (int i = 0; i < bufSize; i++)
        if (data[i] != pattern(round, i)) { result = 2; break; }
    mainProxy.got(round, CkMyPe(), result);
  }

  void ResumeFromSync() { mainProxy.resumedOn(CkMyPe()); }

  void moveTo(int pe) { migrateMe(pe); }
};

#include "zc_post_migrate.def.h"
