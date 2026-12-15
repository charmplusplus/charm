/**
 * \addtogroup CkLdb
*/
/*@{*/

/**
 * Author: jjgalvez@illinois.edu (Juan Galvez)
 * Greedy algorithm to minimize cpu max_load and object migrations.
 * Can find solution equal or close to regular Greedy with less (sometimes much less) migrations.
 * +LBGreedyRefineTolerance (default 1.1) sets the target, a factor over
 * greedy's max load, for the one candidate computed. With 0 or less every PE
 * computes a candidate for its own parameters, and +LBPercentMovesAllowed
 * (a percentage of the migratable objects) selects among them: of those that
 * move at most that many, the one with fewest moves within LOAD_MIG_BAL of
 * their lowest max load, or, if none does, the one that moves fewest.
 * Outside the search +LBPercentMovesAllowed has no effect.
 *
 * With +LBEvacuateOnly, a step in which a migratable object is on an
 * unavailable PE only moves the migratable objects off the unavailable PEs,
 * heaviest first, each to the least loaded available PE (where device time
 * binds, the lightest GPU group's PE with the least host time); the other
 * objects stay. A non-migratable object on an unavailable PE stays there, with
 * a warning, instead of aborting the run. Other steps balance the available
 * PEs. The flag is per process (_lb_args.evacuateOnly()) and must be set in
 * every process. Availability is the vector set with set_avail_vector on PE 0;
 * it takes effect in every process from the next step
 * (doc/internals/async-lb.md). A step that carries a rescale request under
 * +rescale_test_evacuate places by the same rule (doc/internals/rescale.md).
 *
 * The load balanced is the dimension that binds the step (LBLoadDim.h): host
 * time per PE, or, on a GPU build where device time binds, device time per
 * GPU group (the PEs that share a gpu_device_id).
 *
 * supports processor avail bitvector
 * supports nonmigratable attrib
 *
*/

#ifndef _GREEDY_REFINE_LB_H_
#define _GREEDY_REFINE_LB_H_

#include "CentralLB.h"
#include "GreedyRefineCentralLB.decl.h"

#define __DEBUG_GREEDY_REFINE_ 0

class GreedyRefineCentralLB : public CBase_GreedyRefineCentralLB {
public:
  GreedyRefineCentralLB(const CkLBOptions &);
  GreedyRefineCentralLB(CkMigrateMessage *m);
  void work(LDStats* stats);
  void receiveSolutions(CkReductionMsg *msg);
  void receiveTotalTime(double time);
  void setMigrationTolerance(float tol) { migrationTolerance = tol; }

private:
  bool QueryBalanceNow(int step) { return true; }

  class GProc {
  public:
    GProc() : available(true), load(0), bgload(0), hostLoad(0) {}
    int id;
    bool available;
    int pos;    // position in min heap
    double load;
    double bgload; // background load, in the balanced dimension
    double hostLoad; // host time, which picks the PE inside a GPU group
    float speed;
  };

  class GObj {
  public:
    int id;
    double load;
    double hostLoad; // host time, scaled by the speed of its PE as load is
    int oldPE;
  };

  class ObjLoadGreater {
  public:
    inline bool operator() (const GObj *o1, const GObj *o2) const {
      return (o1->load > o2->load);
    }
  };

  class PHeap;
  class Solution;

  double fillData(LDStats *stats,
                  std::vector<GObj> &objs,
                  std::vector<GObj*> &pobjs,
                  std::vector<GProc> &procs,
                  PHeap &procHeap);

  double greedyLB(const std::vector<GObj*> &pobjs, PHeap &procHeap, const BaseLB::LDStats *stats) const;
  void sendSolution(double maxLoad, int migrations);

  double strategyStartTime;
  double totalObjLoad;
  int availablePes;
  float migrationTolerance;
  int totalObjs;
  // This step is evacuate-only (+LBEvacuateOnly); work() sets it, and
  // receiveSolutions reads it on the same PE.
  bool evacuateStep = false;
  // This step balances device time across GPU groups rather than host time
  // across PEs (LBLoadDim.h; never on a build without a GPU).
  bool deviceDim;

#if __DEBUG_GREEDY_REFINE_
  void dumpObjLoads(std::vector<GObj> &objs);
  void dumpProcLoads(std::vector<GProc> &procs);
#endif
};

#endif

/*@}*/
