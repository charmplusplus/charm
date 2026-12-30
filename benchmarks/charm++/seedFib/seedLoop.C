// Seed-balancer benchmark: one entry method creates all the chares, on
// CK_PE_ANY. It shows how fast a balancer spreads seeds from one PE, and, with
// steps > 0, how it places chares whose work comes after their constructor.
//
//   ./seedLoop +pe <PEs> [chares per PE] [grain in us] [steps]
//
// With steps 0 a chare computes for one grain in its constructor. Otherwise
// the constructor does nothing, and the chare then computes for one grain in
// each of `steps` messages it sends to itself.
// Prints the time, the efficiency (work / (time * PEs)) and how many chares
// ran on each PE (least, mean, most).
#include "seedLoop.decl.h"
#include <cstdlib>

/* readonly */ CProxy_Main mainProxy;
/* readonly */ CProxy_Count countProxy;
/* readonly */ double grain;  // in seconds
/* readonly */ int steps;

static void compute() {
  double end = CkWallTimer() + grain;
  while (CkWallTimer() < end) {}
}

class Count : public CBase_Count {
public:
  long chares = 0;

  Count() { contribute(CkCallback(CkReductionTarget(Main, start), mainProxy)); }
  void report() {
    contribute(sizeof(chares), &chares, CkReduction::sum_long,
               CkCallback(CkReductionTarget(Main, sum), mainProxy));
    contribute(sizeof(chares), &chares, CkReduction::min_long,
               CkCallback(CkReductionTarget(Main, least), mainProxy));
    contribute(sizeof(chares), &chares, CkReduction::max_long,
               CkCallback(CkReductionTarget(Main, most), mainProxy));
  }
};

class Main : public CBase_Main {
  long perPe_ = 20, total_, left_;
  long sum_, least_, most_;
  int pending_ = 3;
  double startTime_;

public:
  Main(CkArgMsg* m) {
    double us = 1000;
    steps = 0;
    if (m->argc > 1) perPe_ = std::atol(m->argv[1]);
    if (m->argc > 2) us = std::atof(m->argv[2]);
    if (m->argc > 3) steps = std::atoi(m->argv[3]);
    delete m;
    if (perPe_ < 1 || us < 0 || steps < 0) CkAbort("seedLoop: bad arguments");
    grain = us * 1e-6;
    left_ = total_ = perPe_ * CkNumPes();
    mainProxy = thisProxy;
    countProxy = CProxy_Count::ckNew();
  }

  // Every branch of Count exists, so a Worker can run on any PE.
  void start() {
    startTime_ = CkWallTimer();
    for (long i = 0; i < total_; ++i) CProxy_Worker::ckNew();
  }

  void done() {
    if (--left_) return;
    double time = CkWallTimer() - startTime_;
    double work = total_ * grain * (steps ? steps : 1);
    CkPrintf("seedLoop: %s PEs %d chares %ld grain %g us steps %d time %.6f s "
             "efficiency %.3f\n", CldGetStrategy(), CkNumPes(), total_,
             grain * 1e6, steps, time, work / (time * CkNumPes()));
    countProxy.report();
  }

  void sum(long v) { sum_ = v; finish(); }
  void least(long v) { least_ = v; finish(); }
  void most(long v) { most_ = v; finish(); }

private:
  void finish() {
    if (--pending_) return;
    if (sum_ != total_) CkAbort("seedLoop: %ld of %ld chares ran", sum_, total_);
    CkPrintf("seedLoop: chares per PE least %ld mean %ld most %ld\n",
             least_, perPe_, most_);
    CkExit();
  }
};

class Worker : public CBase_Worker {
  int left_ = steps;

public:
  Worker() {
    ++countProxy.ckLocalBranch()->chares;
    if (left_ > 0) {
      thisProxy.step();
    } else {
      compute();
      finish();
    }
  }
  void step() {
    compute();
    if (--left_ > 0) thisProxy.step();
    else finish();
  }

private:
  void finish() {
    mainProxy.done();
    delete this;
  }
};

#include "seedLoop.def.h"
