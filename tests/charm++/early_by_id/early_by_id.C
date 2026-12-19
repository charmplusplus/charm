// A message addressed by id reaches the destination of a migration before the
// element, in an array without bounds: the destination has no idx2id entry for the
// id. Base read idx2id.end() in CkArray::recvMsg (SIGSEGV; CkAssert with checking).
// Element i: index home H = i % P, which also inserts it (so H is the id's home);
// phase 1 moves it H -> A = (i+1) % P, phase 2 moves it A -> B = (i+2) % P. In
// phase 2 the Mover on A sends, after ckMigrate(B): ping kind 0 from A (A->B, behind
// the element) and `fire` to H, which runs after updateLocation (same channel) and
// sends kinds 1 and 2 ([createhere]) straight to B, racing the large element over
// two small hops. H also tells the Mover on B to send kind 3 ([createhere]) by index:
// B does not know the id, asks H, and H's answer tells B that the element is on B
// before it has arrived; the ping must wait for it and must not create a second
// element (Elem() aborts). A direct ping delivered with hop count >= 1 was held at B: a
// message for an element that is present is delivered by _processArrayEltMsg
// without CkArray::recvMsg, so its count stays 0; a held one was counted once.
// Needs 3+ processes on a network layer to see early pings; in one process the
// element is always queued at B first. Usage: ./early_by_id [MB per element, 16]
#include <vector>
#include "pup_stl.h"
#include "early_by_id.decl.h"

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_Elem elemProxy;
/*readonly*/ CProxy_Mover moverProxy;
/*readonly*/ int payloadBytes;

static int H(int i) { return i % CkNumPes(); }
static int A(int i) { return (i + 1) % CkNumPes(); }
static int B(int i) { return (i + 2) % CkNumPes(); }

static int phase = 0;  // PE 0, for the watchdog
static void watchdog(void*, double)
{
  CkAbort("early_by_id: phase %d did not finish within 120 s\n", phase);
}

class PingMsg : public CMessage_PingMsg {
public:
  int idx, kind;
  bool direct;  // the sender's table named B when it sent
  PingMsg(int i, int k, bool d) : idx(i), kind(k), direct(d) {}
};

class Main : public CBase_Main {
  int n = 0, arrivals = 0, pings = 0, notDirect = 0;
  int early[4] = {0, 0, 0, 0};
  std::vector<int> seen;

public:
  Main(CkArgMsg* m) {
    int mb = m->argc > 1 ? atoi(m->argv[1]) : 16;
    delete m;
    mainProxy = thisProxy;
    payloadBytes = mb << 20;
    if (CkNumPes() < 3) {
      CkPrintf("early_by_id: needs 3 PEs (home, source, destination); skipped on %d\n", CkNumPes());
      CkExit();
      return;
    }
    n = 2 * CkNumPes();
    seen.assign(4 * n, 0);
    CcdCallFnAfter(watchdog, nullptr, 120000);
    elemProxy = CProxy_Elem::ckNew();  // no bounds: ids through idx2id
    moverProxy = CProxy_Mover::ckNew();
    for (int i = 0; i < n; i++) elemProxy[i].insert(i, -1);  // on procNum(i) = H(i)
    elemProxy.doneInserting();
  }

  void arrived(int idx, int pe) {
    int want = phase == 0 ? H(idx) : phase == 1 ? A(idx) : B(idx);
    if (pe != want)
      CkAbort("early_by_id: phase %d: element %d on PE %d, expected %d\n", phase, idx, pe, want);
    if (++arrivals < n) return;
    if (phase == 2) { maybeDone(); return; }
    arrivals = 0;
    phase++;
    for (int i = 0; i < n; i++) {
      if (phase == 1) moverProxy[H(i)].move(i, A(i), -1);
      else            moverProxy[A(i)].move(i, B(i), H(i));
    }
  }

  void pinged(int idx, int kind, int pe, int hops, bool direct) {
    if (pe != B(idx))
      CkAbort("early_by_id: ping %d for element %d delivered on PE %d, expected %d\n", kind, idx, pe, B(idx));
    if (seen[4 * idx + kind]++)
      CkAbort("early_by_id: ping %d for element %d delivered twice\n", kind, idx);
    if (!direct) notDirect++;
    else if (hops >= 1) early[kind]++;
    pings++;
    maybeDone();
  }

  void maybeDone() {
    if (phase != 2 || arrivals < n || pings < 4 * n) return;
    CkPrintf("early_by_id: PASS on %d PEs, %d MB elements, %d elements; held at the "
             "destination: from source %d, from home %d, from home [createhere] %d, "
             "by index from the destination %d; sent before the home knew: %d\n",
             CkNumPes(), payloadBytes >> 20, n, early[0], early[1], early[2], early[3],
             notDirect);
    if (early[1] + early[2] + early[3] == 0)
      CkPrintf("early_by_id: NOTE: no message arrived before its element, so the code "
               "that holds such messages did not run (expected in one process, and on "
               "layers that deliver in the order sent)\n");
    CkExit();
  }
};

class Mover : public CBase_Mover {
public:
  Mover() {}
  void move(int idx, int toPe, int homePe);  // after Elem, which it needs complete
  void fire(int idx, int expectPe) {
    bool direct = elemProxy.ckLocalBranch()->lastKnown(CkArrayIndex1D(idx)) == expectPe;
    elemProxy[idx].ping(new PingMsg(idx, 1, direct));
    elemProxy[idx].pingCreate(new PingMsg(idx, 2, direct));
    thisProxy[expectPe].poke(idx);
  }
  void poke(int idx) { elemProxy[idx].pingCreate(new PingMsg(idx, 3, true)); }
};

class Elem : public CBase_Elem {
  std::vector<char> payload;

public:
  Elem() { CkAbort("early_by_id: element %d demand-created on PE %d, but it existed\n", thisIndex, CkMyPe()); }
  Elem(int) : payload(payloadBytes, (char)thisIndex) { mainProxy.arrived(thisIndex, CkMyPe()); }
  Elem(CkMigrateMessage*) {}
  void pup(PUP::er& p) { p | payload; }
  void ckJustMigrated() {
    CBase_Elem::ckJustMigrated();
    if ((int)payload.size() != payloadBytes || payload.back() != (char)thisIndex)
      CkAbort("early_by_id: element %d arrived with a wrong payload\n", thisIndex);
    mainProxy.arrived(thisIndex, CkMyPe());
  }
  void ping(PingMsg* m) { report(m); }
  void pingCreate(PingMsg* m) { report(m); }
  void report(PingMsg* m) {
    if (m->idx != thisIndex)
      CkAbort("early_by_id: ping for %d delivered to element %d\n", m->idx, thisIndex);
    mainProxy.pinged(thisIndex, m->kind, CkMyPe(), UsrToEnv(m)->getsetArrayHops(), m->direct);
    delete m;
  }
};

void Mover::move(int idx, int toPe, int homePe) {
  Elem* e = elemProxy[idx].ckLocal();
  if (!e) CkAbort("early_by_id: element %d is not on PE %d\n", idx, CkMyPe());
  e->ckMigrate(toPe);  // sends the element, then updateLocation to the index home
  if (homePe < 0) return;
  elemProxy[idx].ping(new PingMsg(idx, 0, true));  // A -> B, behind the element
  thisProxy[homePe].fire(idx, toPe);              // A -> H, behind updateLocation
}

#include "early_by_id.def.h"
