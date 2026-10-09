// Broadcasts in flight across shrink.
//
// Every PE streams group broadcasts, one per step of a self-message chain,
// so broadcast trees rooted at every node are mid-relay at an arbitrary cut
// -- including during a departing PE's exit pump, which keeps its chain
// going. Each phase ends by QD; then every PE reports which broadcasts of
// the phase it received, and Main checks the count against the number sent
// (acknowledged by each sender) and that nothing arrived twice.
//
// Shrink only: every PE that reports was present for the whole phase, so it
// must have received every broadcast of the phase exactly once. The relay
// tree needs depth > 1 to relay at all (width 4), so run on >= 6 PEs with a
// SPANTREE=ON Reconverse.
//
// Usage: bcasttest <broadcasts per PE per phase> <work us per hit> <seconds>

#include "pup_stl.h"
#include "bcasttest.decl.h"
#include <map>
#include <set>
#include <unistd.h>

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ CProxy_Caster casters;
/*readonly*/ int perPhase;
/*readonly*/ double hitWorkSec;

class Main : public CBase_Main {
  int phase = 0;
  double runSec = 60, t0 = 0, phaseStart = 0;
  long long sentTotal = 0;
  int tallies = 0;
  bool bad = false;

public:
  Main(CkArgMsg *m) {
    int argc = 1;
    while (argc < m->argc && m->argv[argc][0] != '+') argc++;
    if (argc < 4)
      CkAbort("usage: bcasttest <broadcasts per PE per phase> <work us per hit> <seconds>");
    perPhase = atoi(m->argv[1]);
    hitWorkSec = atof(m->argv[2]) * 1e-6;
    runSec = atof(m->argv[3]);
    delete m;
    mainProxy = thisProxy;
    casters = CProxy_Caster::ckNew();
    CProxy_Ballast::ckNew(4 * CkNumPes());
    CkPrintf("BCAST start pes=%d per-phase=%d\n", CkNumPes(), perPhase);
    t0 = CkWallTimer();
    next();
  }

  void next() {
    phase++;
    sentTotal = 0;
    phaseStart = CkWallTimer();
    casters.go(phase);
    CkStartQD(CkCallback(CkIndex_Main::quiet(), thisProxy));
  }

  void sent(int ph, int n) {
    if (ph == phase) sentTotal += n;
  }

  // Every broadcast of the phase has been delivered (or lost): collect. The
  // replies are point-to-point and the collection is itself ended by QD, so
  // it needs no reduction and no fixed number of replies.
  void quiet() {
    tallies = 0;
    bad = false;
    casters.collect(phase);
    CkStartQD(CkCallback(CkIndex_Main::collected(), thisProxy));
  }

  void tally(int ph, int gotGo, long long received, long long dups) {
    tallies++;
    if (ph != phase || !gotGo || received != sentTotal || dups != 0) {
      CkPrintf("BCAST FAIL phase %d: a PE reports go=%d received %lld of %lld "
               "sent, %lld duplicate(s)\n", phase, gotGo, received, sentTotal,
               dups);
      bad = true;
    }
  }

  void collected() {
    // Shrink only, so every current PE was here for the whole phase; a
    // missing reply means a PE never received the collect broadcast.
    if (tallies < CkNumPes()) {
      CkPrintf("BCAST FAIL phase %d: %d of %d PEs replied\n", phase, tallies,
               CkNumPes());
      bad = true;
    }
    if (bad) CkAbort("BCAST FAIL");
    const double now = CkWallTimer();
    CkPrintf("BCAST phase %d ok pes=%d tallies=%d sent=%lld ms=%.1f t=%.3f\n",
             phase, CkNumPes(), tallies, sentTotal, (now - phaseStart) * 1e3,
             now - t0);
    if (now - t0 >= runSec) {
      CkPrintf("BCAST PASS phases=%d\n", phase);
      CkExit();
      return;
    }
    next();
  }
};

class Caster : public CBase_Caster {
  // Survivors keep this object across a rescale; the id names the sender
  // independently of PE numbering, which a shrink changes.
  unsigned long long id;
  std::map<int, std::set<std::pair<unsigned long long, int>>> got;
  std::map<int, long long> dups;
  std::set<int> gotGo;

public:
  Caster() {
    id = ((unsigned long long)getpid() << 20) ^ (unsigned long long)CkMyPe();
  }

  // A survivor keeps this object across a rescale; these exist because the
  // runtime requires them of every group (a newcomer's copy would be built
  // from them). Nothing is carried: counts are per process.
  Caster(CkMigrateMessage *m) : CBase_Caster(m) {
    id = ((unsigned long long)getpid() << 20) ^ (unsigned long long)CkMyPe();
  }
  void pup(PUP::er &p) { CBase_Caster::pup(p); }

  void go(int ph) {
    gotGo.insert(ph);
    step(ph, perPhase);
  }

  // One broadcast per step, the rest re-queued behind whatever else is
  // waiting, so the stream spans the phase rather than leaving in a burst.
  void step(int ph, int left) {
    if (left <= 0) {
      mainProxy.sent(ph, perPhase);
      return;
    }
    thisProxy.hit(ph, id, perPhase - left);
    thisProxy[CkMyPe()].step(ph, left - 1);
  }

  void hit(int ph, unsigned long long src, int seq) {
    const double until = CkWallTimer() + hitWorkSec;
    while (CkWallTimer() < until) {}
    if (!got[ph].insert(std::make_pair(src, seq)).second) dups[ph]++;
  }

  void collect(int ph) {
    mainProxy.tally(ph, gotGo.count(ph) ? 1 : 0, (long long)got[ph].size(),
                    dups[ph]);
    got.erase(ph);
    dups.erase(ph);
    gotGo.erase(ph);
  }
};

// Migratable ballast so the rescale's balancing round has objects to move.
class Ballast : public CBase_Ballast {
public:
  Ballast() {}
  Ballast(CkMigrateMessage *) {}
  void pup(PUP::er &) {}
};

#include "bcasttest.def.h"
