// Load balancing steps through AtSync and through the split barrier
// (AtSyncStart / AtSyncWait), with and without +LBAsync, over several steps.
//
//   ./async_arrival <steps> <split> <wait> [sample] [measure] [shuffle] [kill] [+LBAsync] [+balancer ...]
//
// sample = 1: AtSyncSample() before every AtSyncStart, MetaBalancer's sampling
//            hook. With +MetaLB +MetaLBGpuTrigger and no GPU the trigger never
//            fires, so this runs the GPU trigger's sample stream and its
//            per-iteration count, and no step is ever joined.
// sample = 2: as 1, but the first element of PE 1 skips its first two
//            samples, so it joins its PE's stream after the others have
//            contributed to the index it joins at.
// measure = 1: the load is measured rather than set: each iteration an element
//            spins for its load (1 ms hot, 10 us cold) before joining, so the
//            database's own timing -- and under +LBAsync its scaling of a load
//            to the span the element was active -- is what the balancer sees.
//            Under +LBAsync a hot element checks at its join, inside the entry
//            method that spun, that its load as the balancer will read it
//            already holds the spin.
// measure = 0: the load is set (UserSetLBLoad: 100 hot, 1 cold). Under
//            +LBAsync an element checks at every join that its load as the
//            balancer will read it is exactly the one it set.
// shuffle = 1: elements move themselves (migrateMe) between samples: after
//            step 5 every element that started on PE 1 moves to PE 0, and
//            after step 10 two of them move back to the now empty PE 1. With
//            sample = 1 and the GPU trigger that runs a PE's sample stream
//            through arrivals onto an empty PE, past the 50-entry ring of
//            sample slots (so at least 60 steps).
// shuffle = 2: only the first move: PE 1 stays empty to the end, and PE 0's
//            sample stream has to keep deciding indices without objects there.
// Under the GPU trigger, with shuffle, PE 0 checks at the end that its sample
// stream decided indices up to within a few of the last step.
// shuffle = 3 (MetaBalancer's wall-time path, sample = 0): after every step
//            that balanced, Main picks an element that is not alone on its PE
//            and whose next PE has elements (from the step's reduction). It
//            moves itself to the next PE in its second iteration after the
//            step -- when every other element has told Main that it is taking
//            that iteration's sample (index 1; index 0 is never contributed),
//            and before it has. Its PE, which must still have index 1 open
//            then, closes it without it. Its sample count must arrive
//            unchanged (0), and it finishes the iteration on the new PE with
//            its sample of index 1, which that PE has closed without it (its
//            elements have all sampled it). With a wrong count it would block
//            for a step in a different iteration from its peers, which wait
//            for it in this test's per-step reduction. At least one such move
//            must have been made by the end.
// Under MetaBalancer's wall-time path, an element that arrives on a PE which
// has resumed a step since the element was last resumed must start that
// PE's epoch with sample count -1; every such arrival is checked. With a
// balancer and wait != 1 (asynchronous arrivals, which nothing holds for the
// destination's resume) whether one happens depends on message order, so the
// run goes on past its last step until one has, for at most
// OLDER_EXTRA_STEPS more iterations. In those the elements of one PE are hot,
// the next PE with two or more elements after each balancing step, so that
// MetaBalancer keeps calling steps that move elements. If no such arrival has
// happened by the bound the run says so and passes.
// kill = k (split = 1, wait = 1): from step k on, elements close their
//            migration window (ReadyMigrate(false)) after joining. The first
//            element on each PE that is then ordered to move destroys itself
//            instead, with the move still to be made, and the others reopen
//            the window so that their moves leave. The destination must stop
//            waiting for the dropped arrival, and at least one element must
//            have died this way by the end.
// kill = -k: as k, but the element moves itself (migrateMe) to a PE that is
//            neither its own nor the ordered destination, between the decision
//            and the ordered move. The destination must stop waiting for the
//            move that is not made, and the element must still be handed the
//            step back where it lands.
// kill with split = 0 (wait = 1): for a balancer whose PEs resume each on
//            their own (DistributedLB or DiffusionLB with +LBNoSyncResume),
//            where a source hands the step back once its moves are issued,
//            before they are made. The window is closed right after AtSync
//            (which opens it at the join), so an ordered move stays buffered
//            through the source's resume. In ResumeFromSync the first element
//            on each PE with such a move destroys itself (kill > 0) without
//            contributing to the step; the others reopen the window in the next
//            entry method (reopen), where under kill < 0 the first one moves
//            itself elsewhere instead, after being handed the step back on its
//            source. Under a balancer that resumes only after every arrival
//            (CentralLB, or default synchronized resume) this hangs.
//
// split = 0: each step is AtSync(wait).
// split = 1: each step is AtSyncStart(wait); the element keeps receiving
//            messages, polls AtSyncStepInFlight(), and calls AtSyncWait()
//            once the step is over.
// wait  = 2: odd elements join with wait = 0 and even ones with wait = 1, so
//            one step has arrivals of both kinds (with +LBForceBatches, barrier
//            arrivals in every batch and asynchronous ones in the last).
// wait  = 0: the balancer does not hold its migration barrier for the arrival
//            (an asynchronous arrival). CentralLB counts these arrivals
//            separately and withholds the end of the step -- and so the next
//            step -- until every one of them is in, so this needs at least two
//            steps to fail.
//
// Every element must be resumed exactly once per step: the step can finish
// inside the AtSyncStart call that completes a PE's barrier (with no balancer,
// for one), and AtSyncWait must not resume the element a second time. Each
// element counts the steps it entered and aborts on a second resume in one.
// The run prints the most joins of one element on a PE that had not yet
// resumed the step the element was last handed back on another PE; such a
// join must wait for the PE's next resume after that one (see
// load_balancing/resume_once for a deterministic test).
//
// The balancer has to move objects for the arrival paths to run, so half the
// elements are hot and the hot half rotates by one element every step: the
// previous mapping is never balanced for the new loads. With a balancer, the
// run fails unless some element migrated.

#include <algorithm>
#include <cstdlib>
#include <vector>

#include "async_arrival.decl.h"
#include "cklocrec.h"
#include "LBManager.h"
#include "MetaBalancer.h"
#include "LBDatabase.h"

/*readonly*/ CProxy_Main mainProxy;
/*readonly*/ int num_elements;
/*readonly*/ int shuffle;
/*readonly*/ int killStep;

// Under kill: whether an element on this PE has destroyed itself already.
static thread_local bool killedHere = false;

#define OBJS_PER_PE 4
// Iterations run past the last step while waiting for an arrival on a PE past
// its last resume (wall-time MetaLB with a balancer and wait != 1).
#define OLDER_EXTRA_STEPS 240

static void retryWait(void* arg, double)
{
  auto* cb = static_cast<CkCallback*>(arg);
  cb->send();
  delete cb;
}

class Main : public CBase_Main
{
  int step = 0, num_steps;
  int wait;
  int deaths = 0;
  int departures = 0;
  int sampled = 0;  // shuffle = 3: elements that have reported the sample asked for
  int stepEpoch = 0;  // shuffle = 3: balancing steps seen in the step reduction
  int mover = -1;     // shuffle = 3: the element that moves after the last step
  int moverStage = 0; // shuffle = 3: 1 the mover samples as usual next, 2 it departs next
  int hotPe = -1;     // past the last step: the PE whose elements are hot
  int hotEpoch = 0;   // the balancing steps seen when hotPe was chosen
  CProxy_Blk blocks;

  static void watchdog(void* arg, double)
  {
    Main* m = (Main*)arg;
    CkAbort("async_arrival: hung in load balancing step %d of %d", m->step + 1,
            m->num_steps);
  }

public:
  Main(CkArgMsg* msg)
  {
    num_steps = (msg->argc > 1) ? atoi(msg->argv[1]) : 4;
    const int split = (msg->argc > 2) ? atoi(msg->argv[2]) : 0;
    wait = (msg->argc > 3) ? atoi(msg->argv[3]) : 0;
    const int sample = (msg->argc > 4) ? atoi(msg->argv[4]) : 0;
    const int measure = (msg->argc > 5) ? atoi(msg->argv[5]) : 0;
    shuffle = (msg->argc > 6) ? atoi(msg->argv[6]) : 0;
    killStep = (msg->argc > 7) ? atoi(msg->argv[7]) : 0;
    delete msg;
    if (shuffle && CkNumPes() < 2) CkAbort("async_arrival: shuffle needs at least 2 PEs");
    if (shuffle == 3 && CkNumPes() < 3) CkAbort("async_arrival: shuffle = 3 needs at least 3 PEs");
    if (killStep && wait != 1) CkAbort("async_arrival: kill needs wait = 1");
    if (killStep && !split && _lb_args.syncResume())
      CkAbort("async_arrival: kill with split = 0 needs PEs that resume each on their own "
              "(pass +LBNoSyncResume, without +LBAsync)");
    if (killStep < 0 && CkNumPes() < 3) CkAbort("async_arrival: kill < 0 needs at least 3 PEs");

    mainProxy = thisProxy;
    num_elements = CkNumPes() * OBJS_PER_PE;
    blocks = CProxy_Blk::ckNew(split, wait, sample, measure, num_elements);
    CkPrintf("[TEST] %d elements, %d steps, split=%d wait=%d sample=%d measure=%d\n",
             num_elements, num_steps, split, wait, sample, measure);
    CcdCallFnAfter(watchdog, this, 60000);
    blocks.run(-1, -1);
  }

  void died() { deaths++; }
  void departed() { departures++; }

  // shuffle = 3: the mover leaves once every other element has sampled in
  // iteration `run`.
  void departWhenSampled(int run)
  {
    sampled = 0;
    blocks.reportSample(run);
  }
  void sampledRun()
  {
    if (++sampled == num_elements - 1) blocks[mover].depart();
  }

  // Driven from a reduction, so that a step boundary means "every element has
  // resumed", not "this one has".
  // r: the three counts, the most balancing steps an element's PE has
  // resumed, the most arrivals and joins of one element on a PE past or
  // behind its last resume, and for each PE the highest index of an element
  // there that is not alone (0 if the PE has only one element, -1 if it has
  // none).
  void stepDone(int n, int r[])
  {
    const int maxResumes = r[0], negMinResumes = r[1], maxMigrations = r[2], epoch = r[3];
    const int olderArrivals = r[4], behindJoins = r[5];
    const int* onPe = r + 6;
    step++;
    if (maxResumes != step || -negMinResumes != step)
      CkAbort("async_arrival: after step %d elements were resumed between %d and %d times",
              step, -negMinResumes, maxResumes);
    CkPrintf("[TEST] step %d of %d complete, most migrations of one element %d\n", step,
             num_steps, maxMigrations);
    // A balancer that never moved anything ran none of the arrival paths. The
    // GPU trigger without a GPU never calls a step, so it is exempt.
    const bool balancer = LBManager::Object()->getNLoadBalancers() > 0 &&
                          !(_lb_args.metaLbOn() && _lb_args.metaLbGpuTrigger());
    const bool olderWanted = balancer && _lb_args.metaLbOn() && wait != 1;
    // The extra steps only under +LBNoSyncResume: under synchronized resume
    // such an arrival is rare.
    if (step >= num_steps && olderWanted && olderArrivals == 0 && !_lb_args.syncResume() &&
        step < num_steps + OLDER_EXTRA_STEPS)
    {
      // The next PE with two or more elements after each balancing step.
      if (hotPe < 0 || epoch > hotEpoch)
      {
        hotEpoch = epoch;
        for (int i = 1; i <= CkNumPes(); i++)
        {
          const int pe = (std::max(hotPe, 0) + i) % CkNumPes();
          if (onPe[pe] > 0)
          {
            hotPe = pe;
            break;
          }
        }
      }
      blocks.run(-1, hotPe);
      return;
    }
    if (step >= num_steps)
    {
      if (balancer && maxMigrations == 0)
        CkAbort("async_arrival: the balancer moved no element in %d steps", step);
      // Informational: whether an element joined a step on a PE that had not
      // resumed the step it was handed back last (resumed there once only).
      CkPrintf("[TEST] most joins of one element on a PE behind its last resume: %d\n",
               behindJoins);
      if (olderWanted)
      {
        CkPrintf("[TEST] most arrivals of one element on a PE past its last resume: %d "
                 "(%d steps, %d balancing steps)\n",
                 olderArrivals, step, epoch);
        if (olderArrivals == 0)
          CkPrintf("[TEST] no element arrived on a PE that had resumed a later step in %d "
                   "steps; the arrival check did not run\n",
                   step);
      }
      if (killStep)
      {
        CkPrintf("[TEST] %d elements %s with an ordered move still to be made\n", deaths,
                 killStep > 0 ? "destroyed" : "moved elsewhere");
        if (deaths == 0)
          CkAbort("async_arrival: no element was ordered to move from step %d on",
                  std::abs(killStep));
      }
      if (shuffle == 3)
      {
        CkPrintf("[TEST] %d moves to the next PE before the second sample after a step\n",
                 departures);
        if (departures == 0)
          CkAbort("async_arrival: no element left its PE after a balancing step");
      }
      if ((shuffle == 1 || shuffle == 2) && _lb_args.metaLbOn() && _lb_args.metaLbGpuTrigger())
      {
        // Element samples start at index 1; the last steps' reports may still
        // be on their way.
        const int decided = ((MetaBalancer*)CkLocalBranch(_metalb))->gpuSamplesDecided();
        CkPrintf("[TEST] sample stream decided up to index %d\n", decided);
        if (decided < num_steps - 6)
          CkAbort("async_arrival: the GPU trigger's sample stream stopped at index %d of %d",
                  decided, num_steps - 1);
      }
      CkPrintf("[TEST] PASS\n");
      CkExit();
    }
    else if (shuffle == 3)
    {
      if (epoch > stepEpoch)
      {
        stepEpoch = epoch;
        mover = -1;
        for (int pe = 0; pe < CkNumPes(); pe++)
          if (onPe[pe] > 0 && onPe[(pe + 1) % CkNumPes()] >= 0) mover = onPe[pe];
        moverStage = mover >= 0 ? 1 : 0;
      }
      const int stage = moverStage;
      if (moverStage) moverStage = (moverStage + 1) % 3;
      blocks.run(stage == 2 ? mover : -1, -1);
    }
    else
    {
      blocks.run(-1, -1);
    }
  }
};

class Blk : public CBase_Blk
{
  int split, wait, sample, measure;
  int stamp;  // must survive migration unchanged
  int resumes;
  int runs = 0;        // steps entered
  int migrations = 0;  // arrivals on a new PE
  bool selfMove = false;  // the move in progress is one this element asked for
  bool joined = false;  // this step's AtSyncStart joined a step
  int skipped = 0;      // samples skipped (sample = 2)
  bool killWatch = false;  // window closed this step, watching for an ordered move
  bool departing = false;  // shuffle = 3: moving, the iteration to finish on arrival
  int reportRun = 0;       // shuffle = 3: iteration whose sample Main asked to hear of
  bool sampledThisRun = false;  // proceed() has run in this iteration
  int countBefore = -1;    // shuffle = 3: MetaBalancer's sample count when it left
  int epochSeen = 0;       // the PE's resume epoch at this element's last resume
  int olderArrivals = 0;   // arrivals on a PE that had resumed a later step
  int behindJoins = 0;     // joins on a PE that had not resumed epochSeen yet
  int hotPe = -1;          // past the last step: the PE whose elements are hot

  // Hot or cold this step. The hot half rotates by one element per step; past
  // the last step (waiting for an older arrival) the elements on hotPe are hot.
  bool hot() const
  {
    if (hotPe >= 0) return CkMyPe() == hotPe;
    return (thisIndex + resumes) % num_elements < num_elements / 2;
  }

  // The element's measurement window, as the load database sees it: closed
  // from its join until the step is handed back to it.
  bool windowClosed()
  {
    CkLocRec* rec = getCkLocRec();
    return rec->getLBMgr()->getLBDB()->LbObj(rec->getLdHandle())->hasJoinedStep();
  }

public:
  Blk(int split_, int wait_, int sample_, int measure_)
      : split(split_), wait(wait_), sample(sample_), measure(measure_),
        stamp(thisIndex * 7 + 3), resumes(0)
  {
    usesAtSync = true;
    usesAutoMeasure = (measure != 0);
  }
  Blk(CkMigrateMessage* m) : CBase_Blk(m) {}

  // mover: the element that moves to the next PE in this iteration (shuffle = 3).
  void run(int mover, int hotPe_)
  {
    runs++;
    hotPe = hotPe_;
    sampledThisRun = false;
    killWatch = false;
    if (measure)
    {
      const double until = CkWallTimer() + (hot() ? 1e-3 : 1e-5);
      while (CkWallTimer() < until) {}
    }
    if (thisIndex == mover)
    {
      departing = true;
      mainProxy.departWhenSampled(runs);
      return;
    }
    proceed();
  }

  // shuffle = 3: tell Main when this element samples in iteration `run`. The
  // mover does not sample in it.
  void reportSample(int run)
  {
    if (departing) return;
    if (runs > run || (runs == run && sampledThisRun))
      mainProxy.sampledRun();
    else
      reportRun = run;
  }

  // shuffle = 3: leave this PE with this iteration not yet counted here.
  void depart()
  {
    countBefore = metaLBSampleCount();
    const int finished = MetaBalancer::Object()->get_finished_iteration();
    if (finished != -1)
      CkAbort("async_arrival: PE %d has closed sample index %d before element %d, which "
              "has not sampled since the step, left it",
              CkMyPe(), finished, thisIndex);
    selfMove = true;
    mainProxy.departed();
    migrateMe((CkMyPe() + 1) % CkNumPes());
  }

  // shuffle = 3: the iteration in which this element moved, finished on arrival.
  void finishArrived() { proceed(); }

  // kill with split = 0: after the source's resume. A move still buffered
  // leaves when this entry method returns, unless (kill < 0) this is the
  // first element on its PE with one: it moves elsewhere instead.
  void reopen()
  {
    const int ordered = getCkLocRec()->lbOrderedTo;
    if (killStep < 0 && !killedHere && ordered >= 0)
    {
      killedHere = true;
      mainProxy.died();
      int to = 0;
      while (to == CkMyPe() || to == ordered) to++;
      selfMove = true;
      migrateMe(to);
      return;
    }
    ReadyMigrate(true);
  }

  // The rest of an iteration, after the spin.
  void proceed()
  {
    // The AtSync below takes the sample in this same entry method, so the
    // report cannot be acted on before it.
    sampledThisRun = true;
    if (reportRun == runs)
    {
      reportRun = 0;
      mainProxy.sampledRun();
    }
    if (sample == 2 && thisIndex == OBJS_PER_PE && skipped < 2)
      skipped++;
    else if (sample)
      AtSyncSample();
    const int w = (wait == 2) ? (thisIndex % 2 == 0) : wait;
    if (getCkLocRec()->getLBMgr()->resumeEpoch() < epochSeen) behindJoins++;
    if (!split)
    {
      AtSync(w);
      // AtSync(1) opened the window at the join; under kill a move ordered
      // from here on stays buffered until reopen.
      if (killStep && runs >= std::abs(killStep) && !killedHere)
      {
        ReadyMigrate(false);
        killWatch = true;
      }
      return;
    }
    const AtSyncStatus s = AtSyncStart(w);
    if (s == AtSyncStatus::Blocked) return;
    joined = (s == AtSyncStatus::Started);
    if (joined && measure && _lb_args.lbAsync()) checkMeasuredLoad();
    if (joined && !measure && _lb_args.lbAsync()) checkSetLoad();
    if (joined && killStep && runs >= std::abs(killStep) && !killedHere)
    {
      ReadyMigrate(false);
      killWatch = true;
    }
    thisProxy[thisIndex].waitForStep();
  }

  // Under +LBAsync the window closed at this element's join, inside the entry
  // method that spun for its load: that spin is this round's load, and the
  // balancer must see it.
  void checkMeasuredLoad()
  {
    if (!hot()) return;
    CkLocRec* rec = getCkLocRec();
    LBObj* obj = rec->getLBMgr()->getLBDB()->LbObj(rec->getLdHandle());
    LBRealType w, c;
    obj->getTime(&w, &c);
    const double seen = w * obj->sampleScale();  // as LBDatabase::GetObjData reports it
    if (seen < 0.9e-3)
      CkAbort("async_arrival: element %d spun 1 ms before joining step %d, but its load "
              "reads %.3f ms",
              thisIndex, runs, seen * 1e3);
  }

  // UserSetLBLoad set this element's load at its join. getObjTime returns the
  // member UserSetLBLoad just wrote, so this only checks that the set value
  // survives the join; that the statistics read it unscaled under +LBAsync is
  // checked by load_balancing/model_load (-nu 4 -probe +LBAsync).
  void checkSetLoad()
  {
    const double seen = getObjTime();  // the value the PE's statistics will read
    const double set = hot() ? 100.0 : 1.0;
    if (seen != set)
      CkAbort("async_arrival: element %d set its load to %g at its join in step %d, but it "
              "reads %.9f",
              thisIndex, set, runs, seen);
  }

  void waitForStep()
  {
    if (killWatch && getCkLocRec()->lbOrderedTo >= 0)
    {
      killWatch = false;
      if (!killedHere)
      {
        killedHere = true;
        mainProxy.died();
        if (killStep > 0)
        {
          thisProxy[thisIndex].ckDestroy();
          return;
        }
        // Elsewhere than ordered, with the window still closed: the ordered move
        // stays buffered, and the element leaves when migrateMe's request runs.
        // (Reopening the window first would release the ordered move as this
        // entry returns, and the request would then move the element again.)
        // The polling below follows the element.
        const int ordered = getCkLocRec()->lbOrderedTo;
        int to = 0;
        while (to == CkMyPe() || to == ordered) to++;
        selfMove = true;
        migrateMe(to);
        thisProxy[thisIndex].waitForStep();
        return;
      }
      ReadyMigrate(true);  // the move leaves when this entry method returns
    }
    if (AtSyncStepInFlight())
    {
      // Through the proxy: the element may migrate before this fires.
      CcdCallFnAfter(retryWait,
                     new CkCallback(CkIndex_Blk::waitForStep(), thisProxy[thisIndex]), 1);
      return;
    }
    // Under +LBAsync, the step is over but not yet handed back: the window stays
    // closed until AtSyncWait. (Under the barrier it is never closed.)
    if (joined && _lb_args.lbAsync() && !windowClosed())
      CkAbort("async_arrival: a finished step reopened the measurement window before AtSyncWait");
    AtSyncWait();
  }

  void ckJustMigrated() override
  {
    CBase_Blk::ckJustMigrated();
    migrations++;
    const bool balancerMove = !selfMove;
    selfMove = false;
    if (_lb_args.metaLbOn() && !_lb_args.metaLbGpuTrigger() &&
        LBManager::Object()->resumeEpoch() > epochSeen)
    {
      if (metaLBSampleCount() != -1)
        CkAbort("async_arrival: element %d arrived on PE %d, which has resumed step %d, after "
                "its resume in step %d, with sample count %d",
                thisIndex, CkMyPe(), LBManager::Object()->resumeEpoch(), epochSeen,
                metaLBSampleCount());
      olderArrivals++;
    }
    // Under +LBAsync the element joined (and closed its window) before the
    // balancer moved it.
    // The destination's database starts every element with its window open,
    // so the closed state must have come across with it.
    if (balancerMove && _lb_args.lbAsync() && !windowClosed())
      CkAbort("async_arrival: migration reopened the measurement window");
    if (departing)
    {
      departing = false;
      if (metaLBSampleCount() != countBefore)
        CkAbort("async_arrival: element %d left with sample count %d and arrived on PE %d "
                "with %d",
                thisIndex, countBefore, CkMyPe(), metaLBSampleCount());
      thisProxy[thisIndex].finishArrived();
    }
  }

  void UserSetLBLoad() override { setObjTime(hot() ? 100.0 : 1.0); }

  void ResumeFromSync() override
  {
    if (stamp != thisIndex * 7 + 3)
      CkAbort("async_arrival: element %d state corrupted across migration", thisIndex);
    if (windowClosed())
      CkAbort("async_arrival: the resume left the measurement window closed");
    if (resumes >= runs)
      CkAbort("async_arrival: element %d resumed twice in step %d", thisIndex, runs);
    if (killWatch && !split)
    {
      killWatch = false;
      if (killStep > 0 && !killedHere && getCkLocRec()->lbOrderedTo >= 0)
      {
        // Resumed on its source with the ordered move still buffered.
        killedHere = true;
        mainProxy.died();
        thisProxy[thisIndex].ckDestroy();
        return;
      }
      thisProxy[thisIndex].reopen();
    }
    resumes++;
    LBManager* lbm = getCkLocRec()->getLBMgr();
    epochSeen = lbm->resumeEpoch();
    std::vector<int> r(6 + CkNumPes(), -1);
    r[0] = resumes;
    r[1] = -resumes;
    r[2] = migrations;
    r[3] = lbm->resumeEpoch();
    r[4] = olderArrivals;
    r[5] = behindJoins;
    r[6 + CkMyPe()] = lbm->GetObjDataSz() >= 2 ? thisIndex : 0;
    contribute(r.size() * sizeof(int), r.data(), CkReduction::max_int,
               CkCallback(CkReductionTarget(Main, stepDone), mainProxy));
    if (shuffle == 1 || shuffle == 2)
    {
      const bool fromPe1 = thisIndex >= OBJS_PER_PE && thisIndex < 2 * OBJS_PER_PE;
      int to = -1;
      if (resumes == 5 && fromPe1) to = 0;
      if (shuffle == 1 && resumes == 10 && (thisIndex == OBJS_PER_PE || thisIndex == OBJS_PER_PE + 1))
        to = 1;
      if (to >= 0 && to != CkMyPe())
      {
        selfMove = true;
        migrateMe(to);
      }
    }
  }

  void pup(PUP::er& p) override
  {
    CBase_Blk::pup(p);
    p | split;
    p | wait;
    p | sample;
    p | measure;
    p | stamp;
    p | resumes;
    p | runs;
    p | migrations;
    p | selfMove;
    p | joined;
    p | skipped;
    p | killWatch;
    p | departing;
    p | reportRun;
    p | sampledThisRun;
    p | countBefore;
    p | epochSeen;
    p | olderArrivals;
    p | behindJoins;
    p | hotPe;
  }
};

#include "async_arrival.def.h"
