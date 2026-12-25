// Seed-balancer benchmark: fib(n) with one singleton chare, created on
// CK_PE_ANY, per call down to the threshold, below which a leaf computes
// fib sequentially. The threshold sets the grain size.
//
//   ./seedFib +pe <PEs> [n] [threshold]
//
// Prints the time and how many chares ran on each PE (least, mean, most). For
// a speedup compare with a run on one PE. The tree starts once every PE has
// finished start-up.
// Reconverse's +cldSeedStats adds the balancer's own counts.
#include "seedFib.decl.h"
#include <cstdlib>

/* readonly */ CProxy_Main mainProxy;
/* readonly */ CProxy_Stats statsProxy;
/* readonly */ int threshold;

// Per-PE seed count lives as member data of this group's branch (one branch
// per PE); Fib constructors bump it through ckLocalBranch().
class Stats : public CBase_Stats {
  long seedsExecutedHere_;

public:
  Stats() : seedsExecutedHere_(0) {
    contribute(CkCallback(CkReductionTarget(Main, start), mainProxy));
  }
  void increment() { ++seedsExecutedHere_; }
  void report() {
    long v[1] = {seedsExecutedHere_};
    CkCallback sum(CkReductionTarget(Main, seedSum), mainProxy);
    CkCallback least(CkReductionTarget(Main, seedMin), mainProxy);
    CkCallback most(CkReductionTarget(Main, seedMax), mainProxy);
    contribute(sizeof(v), v, CkReduction::sum_long, sum);
    contribute(sizeof(v), v, CkReduction::min_long, least);
    contribute(sizeof(v), v, CkReduction::max_long, most);
  }
};

// Sequential leaf computation. Deliberately the naive exponential recursion:
// its cost is ~ fib(n) additions, giving a tunable grain via `threshold`.
static long long seqFib(int n) {
  return (n < 2) ? n : seqFib(n - 1) + seqFib(n - 2);
}

class Main : public CBase_Main {
  int n_;
  double startTime_;
  long sum_, min_, max_;
  int pending_;

public:
  Main(CkArgMsg* m) : n_(35), pending_(3) {
    threshold = 20;
    if (m->argc > 1) n_ = std::atoi(m->argv[1]);
    if (m->argc > 2) threshold = std::atoi(m->argv[2]);
    delete m;
    if (n_ < 2 || threshold < 2) CkAbort("seedFib: n and threshold must be at least 2");

    mainProxy = thisProxy;
    statsProxy = CProxy_Stats::ckNew();
  }

  // Every branch of Stats exists, so a Fib chare can run on any PE.
  void start() {
    startTime_ = CkWallTimer();
    CProxy_Fib::ckNew(n_, true, CProxy_Fib());   // root seed
  }

  void done(long long value) {
    double elapsed = CkWallTimer() - startTime_;
    long long a = 0, b = 1;
    for (int i = 0; i < n_; i++) { long long c = a + b; a = b; b = c; }
    if (value != a) CkAbort("seedFib: fib(%d) = %lld, expected %lld", n_, value, a);
    CkPrintf("seedFib: %s n %d threshold %d PEs %d time %.6f s\n",
             CldGetStrategy(), n_, threshold, CkNumPes(), elapsed);
    statsProxy.report();
  }

  void seedSum(long v) { sum_ = v; finish(); }
  void seedMin(long v) { min_ = v; finish(); }
  void seedMax(long v) { max_ = v; finish(); }

private:
  void finish() {
    if (--pending_) return;
    CkPrintf("seedFib: chares %ld, per PE least %ld mean %.1f most %ld\n",
             sum_, min_, (double)sum_ / CkNumPes(), max_);
    CkExit();
  }
};

class Fib : public CBase_Fib {
  CProxy_Fib parent_;
  bool isRoot_;
  long long sum_;
  int pending_;

public:
  Fib(int n, bool isRoot, CProxy_Fib parent)
      : parent_(parent), isRoot_(isRoot), sum_(0), pending_(2) {
    statsProxy.ckLocalBranch()->increment();
    if (n < threshold) {
      respond(seqFib(n));
    } else {
      // Two child seeds; runtime picks the PE (CK_PE_ANY under the hood).
      CProxy_Fib::ckNew(n - 1, false, thisProxy);
      CProxy_Fib::ckNew(n - 2, false, thisProxy);
    }
  }

  void response(long long value) {
    sum_ += value;
    if (--pending_ == 0) respond(sum_);
  }

private:
  void respond(long long value) {
    if (isRoot_) mainProxy.done(value);
    else         parent_.response(value);
    delete this;   // plain chare: safe to self-destruct after final send
  }
};

#include "seedFib.def.h"
