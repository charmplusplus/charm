/*
 * The time of one AtSync load balancing step with E array elements per PE
 * (-e E, default 16), for comparing runtime versions. Each step, Main
 * broadcasts go(); every element calls AtSync() at once, and ResumeFromSync
 * contributes to a reduction to Main. A step's time runs from the broadcast
 * to the reduction's result. After -warmup steps (default 5), Main prints the
 * median, minimum and maximum of -steps steps (default 50), and the number of
 * element migrations. The elements hold no data, do no work and report the
 * same load (UserSetLBLoad), so a refining balancer finds the PEs balanced
 * and moves nothing: the time is the runtime's (the sync barrier, the
 * balancer's statistics and decision, and the resume). Run with a balancer,
 * for example +balancer GreedyRefineCentralLB.
 */
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "atsync_step.decl.h"

/* readonly */ CProxy_Main mainProxy;

class Main : public CBase_Main {
  CProxy_Elem elems;
  int perPe = 16, steps = 50, warmup = 5;
  int done = 0;
  double t0 = 0;
  std::vector<double> times;

public:
  Main(CkArgMsg *m) {
    for (int i = 1; i < m->argc; i++) {
      if (!strcmp(m->argv[i], "-e") && i + 1 < m->argc) perPe = atoi(m->argv[++i]);
      else if (!strcmp(m->argv[i], "-steps") && i + 1 < m->argc) steps = atoi(m->argv[++i]);
      else if (!strcmp(m->argv[i], "-warmup") && i + 1 < m->argc) warmup = atoi(m->argv[++i]);
      else CkAbort("atsync_step: unknown option %s (use -e E -steps N -warmup W)\n", m->argv[i]);
    }
    delete m;
    if (perPe < 1 || steps < 1 || warmup < 0) CkAbort("atsync_step: -e and -steps must be positive\n");
    mainProxy = thisProxy;
    elems = CProxy_Elem::ckNew(perPe * CkNumPes());
  }

  void ready() { next(); }

  void next() {
    t0 = CkWallTimer();
    elems.go();
  }

  void stepDone(int unpacks) {
    const double t = CkWallTimer() - t0;
    if (++done > warmup) times.push_back(t);
    if (done < warmup + steps) {
      next();
      return;
    }
    std::sort(times.begin(), times.end());
    const size_t n = times.size();
    const double median = n % 2 ? times[n / 2] : 0.5 * (times[n / 2 - 1] + times[n / 2]);
    CkPrintf("atsync_step: %d elements per PE, %d PEs: median step %.1f us over %zu steps (min %.1f, max "
             "%.1f), %d element migrations\n",
             perPe, CkNumPes(), median * 1e6, n, times.front() * 1e6, times.back() * 1e6, unpacks);
    CkExit(0);
  }
};

class Elem : public CBase_Elem {
  int unpacks = 0;  // times this element was unpacked by a migration

public:
  Elem() {
    usesAtSync = true;
    usesAutoMeasure = false;
    contribute(CkCallback(CkReductionTarget(Main, ready), mainProxy));
  }
  Elem(CkMigrateMessage *m) : CBase_Elem(m) {}

  void pup(PUP::er &p) {
    p | unpacks;
    if (p.isUnpacking()) unpacks++;
  }

  void go() { AtSync(); }

  void UserSetLBLoad() { setObjTime(1.0); }

  void ResumeFromSync() {
    contribute(sizeof(int), &unpacks, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, stepDone), mainProxy));
  }
};

#include "atsync_step.def.h"
