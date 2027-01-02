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
 * for example +balancer GreedyRefineCentralLB; +balancer RotateLB moves every
 * element at every step.
 *
 * Iterations between steps (-iters K, default 0; -bytes B, default 1024):
 * the elements form a ring, and before each step Main broadcasts iterate():
 * K times, each element sends B bytes to its right neighbour, and it sends
 * the next only once its left neighbour's data of the current iteration has
 * arrived. Once an element has sent K and received K it contributes to a
 * reduction; Main then broadcasts go(). The iterations' time (broadcast to
 * reduction) divided by K is the time per iteration; the step's time is
 * measured from go() alone, as without -iters.
 *
 * Regions (-regions): each element owns a region of B bytes
 * (CkRegion::alloc) with a counter of 1 that re-arms itself, whose action is
 * the entry method landed(), and its left neighbour holds a target of it. An
 * iteration's data goes by CkPut through that target instead of an entry
 * method with a marshalled array. The regions live for the whole run, so
 * every step migrates owners of live regions: in direct mode each owner asks
 * its origin for its counts (CHARM_PERSISTENT_STATS prints that wait as
 * "count requests to the hold's release"); under +region_messages the puts go
 * as messages and the step has no exchange, and the elements may also
 * migrate outside a blocking step (+LBAsync). The data is not checked.
 *
 * A last line ATSYNC_STEP key=value ... is for scripts.
 */
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "atsync_step.decl.h"
#include "ckpersistent-impl.h"  // CkPersistentMessageMode

/* readonly */ CProxy_Main mainProxy;
/* readonly */ int iters = 0;
/* readonly */ int bytes = 1024;
/* readonly */ int useRegions = 0;

static void summary(std::vector<double> v, double *med, double *lo, double *hi) {
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  *med = n == 0 ? 0 : n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
  *lo = n ? v.front() : 0;
  *hi = n ? v.back() : 0;
}

class Main : public CBase_Main {
  CProxy_Elem elems;
  int perPe = 16, steps = 50, warmup = 5;
  int done = 0;
  double t0 = 0;
  std::vector<double> times, iterTimes;

public:
  Main(CkArgMsg *m) {
    for (int i = 1; i < m->argc; i++) {
      if (!strcmp(m->argv[i], "-e") && i + 1 < m->argc) perPe = atoi(m->argv[++i]);
      else if (!strcmp(m->argv[i], "-steps") && i + 1 < m->argc) steps = atoi(m->argv[++i]);
      else if (!strcmp(m->argv[i], "-warmup") && i + 1 < m->argc) warmup = atoi(m->argv[++i]);
      else if (!strcmp(m->argv[i], "-iters") && i + 1 < m->argc) iters = atoi(m->argv[++i]);
      else if (!strcmp(m->argv[i], "-bytes") && i + 1 < m->argc) bytes = atoi(m->argv[++i]);
      else if (!strcmp(m->argv[i], "-regions")) useRegions = 1;
      else
        CkAbort("atsync_step: unknown option %s (use -e E -steps N -warmup W [-iters K] [-bytes B] [-regions])\n",
                m->argv[i]);
    }
    delete m;
    if (perPe < 1 || steps < 1 || warmup < 0 || iters < 0 || bytes < 1)
      CkAbort("atsync_step: -e, -steps and -bytes must be positive, -warmup and -iters not negative\n");
    mainProxy = thisProxy;
    elems = CProxy_Elem::ckNew(perPe * CkNumPes());
  }

  void ready() { next(); }

  void next() {
    t0 = CkWallTimer();
    if (iters > 0) elems.iterate();
    else elems.go();
  }

  void itersDone() {
    const double t = CkWallTimer() - t0;
    if (done >= warmup) iterTimes.push_back(t / iters);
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
    double med, lo, hi, imed = 0, ilo = 0, ihi = 0;
    summary(times, &med, &lo, &hi);
    CkPrintf("atsync_step: %d elements per PE, %d PEs: median step %.1f us over %zu steps (min %.1f, max "
             "%.1f), %d element migrations\n",
             perPe, CkNumPes(), med * 1e6, times.size(), lo * 1e6, hi * 1e6, unpacks);
    const char *way = !useRegions ? "marshal" : CkPersistentMessageMode() ? "region_message" : "region_direct";
    if (iters > 0) {
      summary(iterTimes, &imed, &ilo, &ihi);
      CkPrintf("atsync_step: %d iterations per step, %d bytes to the right neighbour by %s: median iteration "
               "%.1f us (min %.1f, max %.1f)\n",
               iters, bytes, way, imed * 1e6, ilo * 1e6, ihi * 1e6);
    }
    CkPrintf("ATSYNC_STEP pes=%d procs=%d e=%d way=%s regions=%d message_mode=%d iters=%d bytes=%d steps=%zu "
             "step_us=%.1f step_min_us=%.1f step_max_us=%.1f iter_us=%.2f iter_min_us=%.2f iter_max_us=%.2f "
             "migrations=%d\n",
             CkNumPes(), CkNumNodes(), perPe, iters > 0 || useRegions ? way : "none", useRegions,
             CkPersistentMessageMode() ? 1 : 0, iters, bytes, times.size(), med * 1e6, lo * 1e6, hi * 1e6,
             imed * 1e6, ilo * 1e6, ihi * 1e6, unpacks);
    CkExit(0);
  }
};

class Elem : public CBase_Elem {
  int unpacks = 0;  // times this element was unpacked by a migration
  // the iterations: sent and received in the current step, and received
  // early (the left neighbour's sends can run ahead of this element's iterate)
  int sent = 0, got = 0;
  bool inStep = false;
  std::vector<char> src;
  CkRegion reg;
  CkCounter ctr;
  CkTarget right;  // -regions: the right neighbour's region, counted by its counter

  int left() const { return (thisIndex + ckGetArraySize() - 1) % ckGetArraySize(); }
  int rightIdx() const { return (thisIndex + 1) % ckGetArraySize(); }

  void sendOne() {
    sent++;
    if (useRegions) CkPut(right, src.data(), (size_t)bytes);
    else thisProxy[rightIdx()].recv(bytes, src.data());
  }

  // Send the iterations whose predecessor has arrived; contribute once K are
  // sent and K received.
  void advance() {
    if (!inStep) return;
    while (sent < iters && got >= sent) sendOne();
    if (sent == iters && got >= iters) {
      inStep = false;
      sent = 0;
      got -= iters;
      contribute(CkCallback(CkReductionTarget(Main, itersDone), mainProxy));
    }
  }

  void arrived() {
    got++;
    advance();
  }

public:
  Elem() {
    usesAtSync = true;
    usesAutoMeasure = false;
    if (iters > 0) src.assign((size_t)bytes, (char)thisIndex);
    if (!useRegions) {
      contribute(CkCallback(CkReductionTarget(Main, ready), mainProxy));
      return;
    }
    reg = CkRegion::alloc((size_t)bytes);
    ctr = CkCounter(1, CkCallback(CkIndex_Elem::landed(NULL), thisProxy[thisIndex]), CkCounter::AutoRearm);
    thisProxy[left()].take(reg.target(ctr, CkOrigin(thisProxy[left()])));
  }
  Elem(CkMigrateMessage *m) : CBase_Elem(m) {}

  void pup(PUP::er &p) {
    p | unpacks;
    p | sent;
    p | got;
    p | inStep;
    p | src;
    p | reg;
    p | ctr;
    p | right;
    if (p.isUnpacking()) unpacks++;
  }

  void take(CkTarget t) {
    right = t;
    contribute(CkCallback(CkReductionTarget(Main, ready), mainProxy));
  }

  void iterate() {
    inStep = true;
    advance();
  }
  void landed(CkDataMsg *m) {
    delete m;
    arrived();
  }
  void recv(int, char *) { arrived(); }

  void go() { AtSync(); }

  void UserSetLBLoad() { setObjTime(1.0); }

  void ResumeFromSync() {
    contribute(sizeof(int), &unpacks, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, stepDone), mainProxy));
  }
};

#include "atsync_step.def.h"
