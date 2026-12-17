// An element that is created by a [createhere] message and destroys itself in that
// entry method must be created again by the next such message. The last PE sends three
// messages to one index whose home is PE 0, one after each quiescence.
// (The last PE, so that with ++ppn 2 it is in another process than the home.)
// The home's answer to the sender's location request ("the element is on you") can
// arrive after the element was destroyed. If the sender accepts it, the next message
// finds a location (this PE) without an element: classic 8.1.1 crashed in CkArray::sendToPe,
// and a message held there for an arriving element would never be released.
// From a program by Abhinaba Chakraborty (review of charm PR 4530).
// Usage: ./recreate [b]   (any argument: an array with bounds)
#include "recreate.decl.h"

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_Elem elems;

static const int rounds = 3;

class Main : public CBase_Main {
  CProxy_Sender sender;
  int step = 0, got = 0;
  bool bounds = false;

public:
  Main(CkArgMsg* m) {
    CkArrayOptions opts;
    if (m->argc > 1) { opts.setBounds(64); bounds = true; }
    delete m;
    mainProxy = thisProxy;
    if (CkNumPes() < 2) {
      CkPrintf("recreate: needs 2 PEs (home and sender); skipped on %d\n", CkNumPes());
      CkExit();
      return;
    }
    elems = CProxy_Elem::ckNew(opts);
    sender = CProxy_Sender::ckNew();
    CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }
  void received(int n) {
    if (n != step)
      CkAbort("recreate: message %d received during step %d\n", n, step);
    got++;
  }
  void quiet() {
    if (got != step)
      CkAbort("recreate: quiescence after message %d, but %d of %d received\n", step, got, step);
    if (step == rounds) {
      CkPrintf("recreate: PASS on %d PEs, array %s bounds, %d messages each created the element\n",
               CkNumPes(), bounds ? "with" : "without", rounds);
      CkExit();
      return;
    }
    step++;
    sender[CkNumPes() - 1].send(step);
    CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }
};

class Sender : public CBase_Sender {
public:
  Sender() {}
  void send(int n) { elems[CkNumPes()].use(n); }  // home is PE 0
};

class Elem : public CBase_Elem {
public:
  Elem() {}
  Elem(CkMigrateMessage*) {}
  void use(int n) {
    mainProxy.received(n);
    ckDestroy();
  }
};

#include "recreate.def.h"
