// Quiescence detection across shrink/expand.
//
// Every phase is ended by QD and by nothing else: Main broadcasts startPhase,
// immediately calls CkStartQD, and the elements pass tokens among themselves
// until each token has made its hops. So a QD request is pending for the whole
// of every phase, and a rescale requested at an arbitrary moment lands with
// one in progress. When QD fires, Main collects per-phase counts; a count
// short of the expected total means QD fired while tokens were still in
// flight (or a token was lost at the cut), and the run aborts.
//
// Usage: qdtest <elems> <tokens/elem> <hops/token> <work us/hop> <seconds>

#include "pup_stl.h"
#include "qdtest.decl.h"
#include <map>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ int numElems;
/*readonly*/ int tokensPerElem;
/*readonly*/ int hopsPerToken;
/*readonly*/ double hopWorkSec;

class Main : public CBase_Main {
  CProxy_Worker arr;
  int phase = 0;
  double runSec = 60.0;
  double t0 = 0.0;
  double phaseStart = 0.0;

public:
  Main(CkArgMsg *m) {
    if (m->argc < 6)
      CkAbort("usage: qdtest <elems> <tokens/elem> <hops/token> <work us/hop> <seconds>");
    numElems = atoi(m->argv[1]);
    tokensPerElem = atoi(m->argv[2]);
    hopsPerToken = atoi(m->argv[3]);
    hopWorkSec = atof(m->argv[4]) * 1e-6;
    runSec = atof(m->argv[5]);
    delete m;
    mainProxy = thisProxy;
    CkPrintf("QDTEST elems=%d tokens/elem=%d hops/token=%d work=%.0fus pes=%d\n",
             numElems, tokensPerElem, hopsPerToken, hopWorkSec * 1e6, CkNumPes());
    arr = CProxy_Worker::ckNew(numElems);
    t0 = CkWallTimer();
    startPhase();
  }

  void startPhase() {
    phase++;
    phaseStart = CkWallTimer();
    arr.startPhase(phase);
    CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }

  void quiet() { arr.report(phase); }

  void checked(CkReductionMsg *m) {
    const long *v = (const long *)m->getData();
    const long hops = v[0], finished = v[1];
    delete m;
    const long wantHops = (long)numElems * tokensPerElem * hopsPerToken;
    const long wantFinished = (long)numElems * tokensPerElem;
    if (hops != wantHops || finished != wantFinished) {
      CkPrintf("QDTEST FAIL phase %d: hops %ld/%ld finished %ld/%ld -- QD fired "
               "with work outstanding, or work was lost or duplicated\n",
               phase, hops, wantHops, finished, wantFinished);
      CkAbort("QDTEST FAIL");
    }
    const double now = CkWallTimer();
    CkPrintf("QDTEST phase %d ok pes=%d phase_ms=%.1f t=%.3f\n", phase,
             CkNumPes(), (now - phaseStart) * 1e3, now - t0);
    if (now - t0 >= runSec) {
      CkPrintf("QDTEST PASS phases=%d\n", phase);
      CkExit();
      return;
    }
    startPhase();
  }
};

class Worker : public CBase_Worker {
  // Keyed by phase: a token of the next phase can arrive before this
  // element's own startPhase does.
  std::map<int, long> hops, finished;

  int pick(int ph, int remaining, int salt) const {
    unsigned x = (unsigned)ph * 2654435761u ^ (unsigned)remaining * 40503u ^
                 (unsigned)salt * 2246822519u ^ (unsigned)thisIndex * 3266489917u;
    x ^= x >> 15;
    x *= 2246822519u;
    x ^= x >> 13;
    return (int)(x % (unsigned)numElems);
  }

public:
  Worker() {}
  Worker(CkMigrateMessage *) {}

  void pup(PUP::er &p) {
    p | hops;
    p | finished;
  }

  void startPhase(int ph) {
    for (int t = 0; t < tokensPerElem; t++)
      thisProxy[pick(ph, hopsPerToken, t)].token(ph, hopsPerToken - 1);
  }

  void token(int ph, int remaining) {
    const double until = CkWallTimer() + hopWorkSec;
    while (CkWallTimer() < until) {}
    hops[ph]++;
    if (remaining > 0)
      thisProxy[pick(ph, remaining, thisIndex)].token(ph, remaining - 1);
    else
      finished[ph]++;
  }

  void report(int ph) {
    long v[2] = {hops[ph], finished[ph]};
    hops.erase(ph);
    finished.erase(ph);
    contribute(sizeof(v), v, CkReduction::sum_long,
               CkCallback(CkIndex_Main::checked(NULL), mainProxy));
  }
};

#include "qdtest.def.h"
