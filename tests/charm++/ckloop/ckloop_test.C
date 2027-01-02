// CkLoop test: every index of a loop runs exactly once and reductions are
// correct, with one or all PEs of a process calling CkLoop at the same time,
// with and without sync, and with each notification schedule.  The loops are
// very short on purpose, so that helpers often arrive after all chunks have
// been taken or after the loop has finished.
//
// CkLoop_ParallelizeHybrid runs too, from rank 0.  In a build with
// --enable-task-queue it puts chunks in the PEs' task queues, where idle PEs
// steal them; in other builds it is an ordinary CkLoop.  With -taskqueue the
// test aborts unless Charm++ and reconverse were both built with the option.
//
// CkLoop uses the PEs of a process as helpers only in SMP and multicore
// builds; other builds skip the test.
//
// The race the lock in CurLoopInfo::stealWork guards against (a helper of a
// finished loop meeting the setup of the next) is rare; the test does not
// reliably fail without that lock.

#include <atomic>
#include <climits>
#include <cstring>
#include <thread>
#include <vector>

#include "CkLoopAPI.h"
#include "cklocrec.h"

struct LoopCase
{
  int chunks;
  int range; // number of indices
  int lower; // first index (hybrid only)
  int reduction;
  int sync;
  int allCallers;
  int hybrid;
  float staticFraction; // for hybrid
};
PUPbytes(LoopCase)

#include "ckloop_test.decl.h"

/*readonly*/ CProxy_Main mainProxy;

#define INDICES_PER_CHUNK 4
#define ITERATIONS 200

struct LoopData
{
  std::vector<std::atomic<int>> visits;
  std::atomic<int> done;
  int lower;
  LoopData(int n, int lower_) : visits(n), done(0), lower(lower_) {}
};

static int value(int i) { return i % 7 + 1; }

static void body(int first, int last, void* result, int paramNum, void* param)
{
  LoopData* data = (LoopData*)param;
  const int reduction = paramNum;
  int sum = 0, max = 0;
  for (int i = first; i <= last; i++)
  {
    sum += value(i);
    if (value(i) > max) max = value(i);
    data->visits[i].fetch_add(1, std::memory_order_relaxed);
  }
  switch (reduction)
  {
    case CKLOOP_INT_SUM: *(int*)result = sum; break;
    case CKLOOP_FLOAT_SUM: *(float*)result = sum; break;
    case CKLOOP_DOUBLE_SUM: *(double*)result = sum; break;
    case CKLOOP_DOUBLE_MAX: *(double*)result = max; break;
    default: break;
  }
  data->done.fetch_add(last - first + 1, std::memory_order_release);
}

static std::atomic<bool> busy(false);

// With the task queue, CkLoop_ParallelizeHybrid differs from CkLoop_Parallelize
// in two ways: its upper bound and the chunks' are exclusive, and a chunk's
// result is a double whatever the reduction type.
#if CMK_TASKQUEUE
#define HYBRID_EXCLUSIVE 1
#else
#define HYBRID_EXCLUSIVE 0
#endif

static void hybridBody(int first, int last, void* result, int paramNum, void* param)
{
#if CMK_TASKQUEUE
  if (paramNum != CKLOOP_NONE) paramNum = CKLOOP_DOUBLE_SUM;
#endif
  const LoopData* data = (LoopData*)param;
  first -= data->lower;
  last -= data->lower + HYBRID_EXCLUSIVE;
  if (first < 0 || last >= (int)data->visits.size())
    CkAbort("ckloop: a part [%d, %d] of a loop of %d indices\n", first, last,
            (int)data->visits.size());
  body(first, last, result, paramNum, param);
}

// A hybrid loop with so many indices that PE times range exceeds an int. The
// body only adds up the lengths of the parts.
static const int wideRange = INT_MAX - 1;

static void wideBody(int first, int last, void* result, int, void*)
{
  if (first < 0 || last < first || last > wideRange)
    CkAbort("ckloop: a part [%d, %d) of a loop of %d indices\n", first, last, wideRange);
  *(double*)result = (double)last - first;
}

static bool wideLoop(float staticFraction)
{
  double sum = -1;
  CkLoop_ParallelizeHybrid(staticFraction, wideBody, 0, NULL, 8, 0, wideRange, 1, &sum,
                           CKLOOP_DOUBLE_SUM);
  return sum == wideRange;
}

class Caller : public CBase_Caller
{
public:
  Caller(int needTaskQueue)
  {
    if (!needTaskQueue) return;
#if CMK_TASKQUEUE
    if (!CpvInitialized(CsdTaskQueue) || CpvAccess(CsdTaskQueue) == NULL)
      CkAbort("ckloop: PE %d has no task queue: reconverse was built without it\n", CkMyPe());
#else
    CkAbort("ckloop: -taskqueue needs a build with --enable-task-queue\n");
#endif
  }

  void setPolicy(int sched)
  {
    if (CkMyRank() == 0) CkLoop_SetSchedPolicy((CkLoop_sched)sched);
    contribute(CkCallback(CkReductionTarget(Main, next), mainProxy));
  }

  // Rank 1 is busy until the helper of rank 0 is gone, so the notice of rank 0's
  // last loop is still in its queue then.
  void destroyHelpers()
  {
    if (CkMyRank() == 1)
    {
      busy = true;
      while (busy) std::this_thread::yield();
    }
    if (CkMyRank() != 0) return;
    while (CkMyNodeSize() > 1 && !busy) std::this_thread::yield();
    CkLoop_SetSchedPolicy(CKLOOP_LIST);  // a notice to every rank
    LoopData data(CkMyNodeSize() * INDICES_PER_CHUNK, 0);
    CkLoop_Parallelize(body, CKLOOP_NONE, &data, CkMyNodeSize(), 0,
                       (int)data.visits.size() - 1, 1);
    CkLoop_DestroyHelpers();
    thisProxy[CkMyPe()].helperGone();
  }
  void helperGone() { busy = false; }
  void checkDestroyed()
  {
    if (CkLocalSingletons() != 0) CkAbort("ckloop: a helper was not destroyed\n");
    contribute(CkCallback(CkReductionTarget(Main, withoutHelpers), mainProxy));
  }

  void run(LoopCase c)
  {
    int errors = 0;
#if CMK_TASKQUEUE // without it the last index is inclusive
    if (CkMyPe() == 0 && c.hybrid && !wideLoop(c.staticFraction))
    {
      CkPrintf("ckloop: wrong sum for a loop of %d indices, static fraction %g\n", wideRange,
               c.staticFraction);
      errors++;
    }
#endif
    // Callers are PEs of process 0.
    if (CkMyNode() == 0 && (c.allCallers || CkMyRank() == 0))
    {
      const int range = c.range;
      int sum = 0, max = 0;
      for (int i = 0; i < range; i++)
      {
        sum += value(i);
        if (value(i) > max) max = value(i);
      }
      for (int iter = 0; iter < ITERATIONS; iter++)
      {
        LoopData data(range, c.lower);
        for (auto& v : data.visits) v.store(0, std::memory_order_relaxed);
        union { int i; float f; double d; } result;
        result.d = -1;
        void* redResult = c.reduction == CKLOOP_NONE ? NULL : (void*)&result;
        if (c.hybrid)
          CkLoop_ParallelizeHybrid(c.staticFraction, hybridBody, c.reduction, &data, c.chunks,
                                   c.lower, c.lower + range - 1 + HYBRID_EXCLUSIVE, c.sync,
                                   redResult, (REDUCTION_TYPE)c.reduction);
        else
          CkLoop_Parallelize(body, c.reduction, &data, c.chunks, 0, range - 1, c.sync,
                             redResult, (REDUCTION_TYPE)c.reduction);
        // Without sync, the chunks may still be running.
        while (data.done.load(std::memory_order_acquire) != range)
          std::this_thread::yield();
        bool ok = true;
        switch (c.reduction)
        {
          case CKLOOP_INT_SUM: ok = result.i == sum; break;
          case CKLOOP_FLOAT_SUM: ok = result.f == (float)sum; break;
          case CKLOOP_DOUBLE_SUM: ok = result.d == sum; break;
          case CKLOOP_DOUBLE_MAX: ok = result.d == max; break;
          default: break;
        }
        for (auto& v : data.visits)
          if (v.load(std::memory_order_relaxed) != 1) ok = false;
        if (!ok && errors++ == 0)
          CkPrintf("ckloop: wrong result on PE %d: chunks %d indices %d from %d reduction %d sync %d hybrid %d static fraction %g iteration %d\n",
                   CkMyPe(), c.chunks, c.range, c.lower, c.reduction, c.sync, c.hybrid, c.staticFraction, iter);
      }
    }
    contribute(sizeof(int), &errors, CkReduction::sum_int,
               CkCallback(CkReductionTarget(Main, finished), mainProxy));
  }
};

class Main : public CBase_Main
{
  CProxy_Caller callers;
  std::vector<LoopCase> cases;
  int current;
  int policy;
  bool helpers = true;

public:
  Main(CkArgMsg* m) : current(0), policy(0)
  {
    const int needTaskQueue = m->argc > 1 && strcmp(m->argv[1], "-taskqueue") == 0;
    delete m;
#if !CMK_SMP
    CkPrintf("ckloop: skipped, needs an SMP or multicore build\n");
    CkExit();
#else
    mainProxy = thisProxy;
    const int ppn = CkMyNodeSize();
    for (int chunks : {1, 2, ppn, 2 * ppn, 64})
      for (int reduction : {CKLOOP_NONE, CKLOOP_INT_SUM, CKLOOP_FLOAT_SUM, CKLOOP_DOUBLE_SUM,
                            CKLOOP_DOUBLE_MAX})
        for (int allCallers : {0, 1})
          cases.push_back({chunks, chunks * INDICES_PER_CHUNK, 0, reduction, 1, allCallers, 0, 0});
    for (int chunks : {2, ppn, 64})
      for (int allCallers : {0, 1})
        cases.push_back({chunks, chunks * INDICES_PER_CHUNK, 0, CKLOOP_NONE, 0, allCallers, 0, 0});
    for (int chunks : {1, 2, ppn, 64})
      for (int reduction : {CKLOOP_NONE, CKLOOP_INT_SUM, CKLOOP_FLOAT_SUM, CKLOOP_DOUBLE_SUM})
        cases.push_back({chunks, chunks * INDICES_PER_CHUNK, 0, reduction, 1, 0, 1, 0.5});
    // Hybrid loops with few indices: fewer than PEs, down to none (with the task
    // queue: an ordinary CkLoop is not meant for an empty range). The second
    // first index, 2^24 + 1, is not a float.
    for (int range : {1 - HYBRID_EXCLUSIVE, 1, ppn / 2 + 1, ppn})
      for (int lower : {0, 16777217})
        for (float staticFraction : {0.0f, 0.5f, 1.0f})
          cases.push_back({1, range, lower, CKLOOP_INT_SUM, 1, 0, 1, staticFraction});
    CkLoop_Init();
    callers = CProxy_Caller::ckNew(needTaskQueue);
    CkStartQD(CkCallback(CkIndex_Main::start(), thisProxy));
#endif
  }

  // All cases run once with each schedule.
  void start()
  {
    static const CkLoop_sched schedules[] = {CKLOOP_LIST, CKLOOP_TREE, CKLOOP_NODE_QUEUE};
    current = 0;
    callers.setPolicy(schedules[policy]);
  }

  void next() { callers.run(cases[current]); }

  void finished(int errors)
  {
    if (errors) CkAbort("ckloop: test failed\n");
    if (!helpers)
    {
      CkPrintf("ckloop: all tests passed\n");
      CkExit();
      return;
    }
    if (++current < (int)cases.size())
    {
      next();
    }
    else if (++policy < 3)
    {
      CkStartQD(CkCallback(CkIndex_Main::start(), thisProxy));
    }
    else
    {
      callers.destroyHelpers();
      CkStartQD(CkCallback(CkIndex_Main::destroyed(), thisProxy));
    }
  }
  void destroyed() { callers.checkDestroyed(); }
  // The callers run the chunks themselves.
  void withoutHelpers()
  {
    helpers = false;
    callers.run(cases.back());
  }
};

#include "ckloop_test.def.h"
