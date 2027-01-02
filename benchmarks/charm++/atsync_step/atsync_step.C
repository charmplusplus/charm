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
 * reduction; Main then broadcasts go(). The step's time is measured from
 * go() alone, as without -iters. Each element reads the clock at its first
 * send and at its first and K-th arrivals, and the reduction sums, over the
 * elements, first arrival - first send and K-th arrival - first arrival.
 * Per block of K iterations (the first two are means over the elements):
 *   iter_us        (K-th arrival - first arrival) / (K - 1): an iteration
 *                  without the broadcast, the reduction or the first
 *                  iteration after a step; nan when K = 1;
 *   iter_first_us  first arrival - first send: the first iteration after a
 *                  step (negative for an element whose left neighbour's
 *                  data came before its iterate(); the mean over the ring
 *                  is the hop's time);
 *   iter_block_us  the block's time, from the broadcast of iterate() to the
 *                  reduction, divided by K.
 * Each is printed as the median over the steps; iter_min_us and iter_max_us
 * are iter_us's minimum and maximum.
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
 * migrate outside a blocking step (+LBAsync). A migration carries B bytes of
 * data in either way: the marshal source buffer, or the region's contents
 * (the source buffer is made again on arrival). The data is not checked.
 *
 * A last line ATSYNC_STEP key=value ... is for scripts.
 */
#include <algorithm>
#include <cmath>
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
  // per measured block: the mean steady and first iteration, the block / K
  std::vector<double> times, iterTimes, firstTimes, blockTimes;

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

  // sums over the elements: first arrival - first send, K-th - first arrival
  void itersDone(int n, double *sums) {
    const double t = CkWallTimer() - t0;
    const double elements = (double)perPe * CkNumPes();
    if (n != 2) CkAbort("atsync_step: itersDone: %d sums, 2 expected\n", n);
    if (done >= warmup) {
      blockTimes.push_back(t / iters);
      firstTimes.push_back(sums[0] / elements);
      if (iters > 1) iterTimes.push_back(sums[1] / elements / (iters - 1));
    }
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
    double med, lo, hi, imed = 0, ilo = 0, ihi = 0, fmed = 0, bmed = 0, x;
    summary(times, &med, &lo, &hi);
    CkPrintf("atsync_step: %d elements per PE, %d PEs: median step %.1f us over %zu steps (min %.1f, max "
             "%.1f), %d element migrations\n",
             perPe, CkNumPes(), med * 1e6, times.size(), lo * 1e6, hi * 1e6, unpacks);
    const char *way = !useRegions ? "marshal" : CkPersistentMessageMode() ? "region_message" : "region_direct";
    if (iters > 0) {
      if (iters > 1) summary(iterTimes, &imed, &ilo, &ihi);
      else imed = ilo = ihi = NAN;  // one iteration: no steady one
      summary(firstTimes, &fmed, &x, &x);
      summary(blockTimes, &bmed, &x, &x);
      CkPrintf("atsync_step: %d iterations per step, %d bytes to the right neighbour by %s: median iteration "
               "%.2f us (min %.2f, max %.2f), first iteration after a step %.2f us, block / K %.2f us\n",
               iters, bytes, way, imed * 1e6, ilo * 1e6, ihi * 1e6, fmed * 1e6, bmed * 1e6);
    }
    CkPrintf("ATSYNC_STEP pes=%d procs=%d e=%d way=%s regions=%d message_mode=%d iters=%d bytes=%d steps=%zu "
             "step_us=%.1f step_min_us=%.1f step_max_us=%.1f iter_us=%.2f iter_min_us=%.2f iter_max_us=%.2f "
             "iter_first_us=%.2f iter_block_us=%.2f migrations=%d\n",
             CkNumPes(), CkNumNodes(), perPe, iters > 0 || useRegions ? way : "none", useRegions,
             CkPersistentMessageMode() ? 1 : 0, iters, bytes, times.size(), med * 1e6, lo * 1e6, hi * 1e6,
             imed * 1e6, ilo * 1e6, ihi * 1e6, fmed * 1e6, bmed * 1e6, unpacks);
    CkExit(0);
  }
};

class Elem : public CBase_Elem {
  int unpacks = 0;  // times this element was unpacked by a migration
  // the iterations: sent and received in the current step, and received
  // early (the left neighbour's sends can run ahead of this element's iterate)
  int sent = 0, got = 0;
  bool inStep = false;
  double firstSent = 0, firstGot = 0, lastGot = 0;  // this block's clock readings
  std::vector<char> src;
  CkRegion reg;
  CkCounter ctr;
  CkTarget right;  // -regions: the right neighbour's region, counted by its counter

  int left() const { return (thisIndex + ckGetArraySize() - 1) % ckGetArraySize(); }
  int rightIdx() const { return (thisIndex + 1) % ckGetArraySize(); }

  void sendOne() {
    if (sent++ == 0) firstSent = CkWallTimer();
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
      const double d[2] = {firstGot - firstSent, lastGot - firstGot};
      contribute(sizeof(d), d, CkReduction::sum_double, CkCallback(CkReductionTarget(Main, itersDone), mainProxy));
    }
  }

  void arrived() {
    got++;
    if (got == 1) firstGot = CkWallTimer();
    if (got == iters) lastGot = got == 1 ? firstGot : CkWallTimer();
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
    p | firstSent;
    p | firstGot;
    p | lastGot;
    // -regions: the region's contents travel, and src is made again
    if (!useRegions) p | src;
    else if (p.isUnpacking() && iters > 0) src.assign((size_t)bytes, (char)thisIndex);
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
