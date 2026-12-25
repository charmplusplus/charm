/**
 * \addtogroup CkLdb
*/
/*@{*/

/*
 status:
  * support processor avail bitvector
  * support nonmigratable attrib
      nonmigratable object load is added to its processor's background load
      and the nonmigratable object is not taken in the objData array
  * balances the dimension that binds the step (LBLoadDim.h): host time per
    PE, or, on a GPU build where device time binds, device time per GPU group
*/

#include <algorithm>
#include <unordered_map>

#include "charm++.h"

#include "ckgraph.h"
#include "cklists.h"
#include "GreedyCentralLB.h"
#include "LBLoadDim.h"

using namespace std;

extern int quietModeRequested;

static void lbinit()
{
  LBRegisterBalancer<GreedyCentralLB>("GreedyCentralLB", "always assign the heaviest obj onto lightest loaded processor.");
}

GreedyCentralLB::GreedyCentralLB(const CkLBOptions &opt): CBase_GreedyCentralLB(opt)
{
  lbname = "GreedyCentralLB";
  if (CkMyPe()==0 && !quietModeRequested)
    CkPrintf("CharmLB> GreedyCentralLB created.\n");
}

bool GreedyCentralLB::QueryBalanceNow(int _step)
{
  return true;
}

class GreedyCentralLB::ProcLoadGreater {
  public:
    bool operator()(const ProcInfo &p1, const ProcInfo &p2) {
      return (p1.getTotalLoad() > p2.getTotalLoad());
    }
};

class GreedyCentralLB::ObjLoadGreater {
  public:
    bool operator()(const CkVertex &v1, const CkVertex &v2) {
      return (v1.getCompLoad() > v2.getCompLoad());
    }
};

// A group of PEs that share the same GPU device. When device time binds, the
// GPU is the bottleneck, so objects are distributed across GPUs, not across
// individual PEs.
namespace {
struct GPUGroup {
  uint64_t gpu_id;                 // gpu_device_id of its PEs
  double totalLoad;                // aggregate load across all PEs in this group
  std::vector<int> pe_indices;     // indices into the procs vector
};
}

void GreedyCentralLB::work(LDStats* stats)
{
  int  obj, pe;
  int n_pes = stats->nprocs();
  int *map = new int[n_pes];
  const bool deviceDim = lbResolveDeviceDim(lbCriticalityOf(stats));
  // An object's load in the balanced dimension; the device has no background.
  auto objLoad = [&](const LDObjData &o) {
    return deviceDim ? lbObjDeviceLoad(o) : o.wallTime;
  };

  // When no migratable object has any measured load (before the first
  // measured interval), every object counts as 1, so that the objects are
  // spread by count instead of all landing on the least loaded PE. The
  // background is then counted in the same unit: 1 for each non-migratable
  // object, and none for the PE itself.
  double migratableLoadSum = 0.0;
  int migratableCount = 0;
  for (obj = 0; obj < stats->objData.size(); obj++) {
    if (stats->objData[obj].migratable) {
      migratableLoadSum += objLoad(stats->objData[obj]);
      migratableCount++;
    }
  }
  const bool useUnitWeights = (migratableCount > 0 && migratableLoadSum < 1e-9);
  if (useUnitWeights && _lb_args.debug() > 0)
    CkPrintf("[%d] GreedyCentralLB: object loads are all 0; "
             "using unit weights so objects balance by count\n", CkMyPe());

  // On the device path, the host time of each PE in procs, which picks the PE
  // inside a GPU group: background wall time plus its objects' wall time, or
  // a count of its objects when no migratable object has any wall time.
  bool hostUnitWeights = false;
  if (deviceDim) {
    double hostSum = 0.0;
    for (obj = 0; obj < stats->objData.size(); obj++)
      if (stats->objData[obj].migratable) hostSum += stats->objData[obj].wallTime;
    hostUnitWeights = (migratableCount > 0 && hostSum < 1e-9);
  }
  auto hostObjLoad = [&](const LDObjData &o) { return hostUnitWeights ? 1.0 : o.wallTime; };
  std::vector<double> hostLoad;

  std::vector<ProcInfo>  procs;
  for(pe = 0; pe < n_pes; pe++) {
    map[pe] = -1;
    if (stats->procs[pe].available) {
      map[pe] = procs.size();
      const double bg = stats->procs[pe].bg_walltime;
      procs.push_back(ProcInfo(pe, (deviceDim || useUnitWeights) ? 0.0 : bg,
                               0.0, stats->procs[pe].pe_speed, true));
      hostLoad.push_back(hostUnitWeights ? 0.0 : bg);
    }
  }
  if (procs.empty()) CmiAbort("GreedyCentralLB: no available processors\n");

  // take non migratable object load as background load
  for (obj = 0; obj < stats->objData.size(); obj++)
  {
      LDObjData &oData = stats->objData[obj];
      if (!oData.migratable)  {
        int pe = stats->from_proc[obj];
        pe = map[pe];
        if (pe==-1) {
          // A rescale request's step (rescaleEvacuateStep): it stays there, out of every load.
          if (rescaleEvacuateStep()) continue;
          CmiAbort("GreedyCentralLB: nonmigratable object on an unavail processor!\n");
        }
        procs[pe].setOverhead(procs[pe].getOverhead() +
                              (useUnitWeights ? 1.0 : objLoad(oData)));
        hostLoad[pe] += hostObjLoad(oData);
      }
  }
  delete [] map;

  // Add the overhead to the total load
  for (pe = 0; pe<procs.size(); pe++) {
    procs[pe].setTotalLoad(procs[pe].getTotalLoad() + procs[pe].getOverhead());
  }

  // build object array
  std::vector<CkVertex> objs;

  for(int obj = 0; obj < stats->objData.size(); obj++) {
    LDObjData &oData = stats->objData[obj];
    int pe = stats->from_proc[obj];
    if (!oData.migratable) continue;
    double load = (useUnitWeights ? 1.0 : objLoad(oData)) * stats->procs[pe].pe_speed;
    objs.push_back(CkVertex(obj, load, stats->objData[obj].migratable, stats->from_proc[obj]));
  }

  // max heap of objects (heaviest first)
  sort(objs.begin(), objs.end(), GreedyCentralLB::ObjLoadGreater());

  if (_lb_args.debug()>1)
    CkPrintf("[%d] In GreedyCentralLB strategy (%s time)\n", CkMyPe(), lbLoadDimName(deviceDim));

  int nmoves = 0;

  if (deviceDim) {
    // ---- Device time binds: balance across GPU groups, not individual PEs ----

    // With typical counts (2-8 GPUs), linear scan beats a heap and avoids
    // heap-invariant headaches when we update a non-front group in place.
    std::vector<GPUGroup> gpuGroups;
    std::unordered_map<uint64_t, int> gpuIdToIdx;  // gpu_device_id -> index in gpuGroups
    for (int i = 0; i < (int)procs.size(); i++) {
      int real_pe = procs[i].getProcId();
      uint64_t gpu_id = stats->procs[real_pe].gpu_device_id;

      auto it = gpuIdToIdx.find(gpu_id);
      if (it == gpuIdToIdx.end()) {
        gpuIdToIdx[gpu_id] = gpuGroups.size();
        GPUGroup g;
        g.gpu_id = gpu_id;
        g.totalLoad = procs[i].getTotalLoad();
        g.pe_indices.push_back(i);
        gpuGroups.push_back(std::move(g));
      } else {
        gpuGroups[it->second].totalLoad += procs[i].getTotalLoad();
        gpuGroups[it->second].pe_indices.push_back(i);
      }
    }

    if (_lb_args.debug() > 1) {
      CkPrintf("[%d] GreedyCentralLB: %d GPU group(s), %d available PEs, %d migratable objs\n",
               CkMyPe(), (int)gpuGroups.size(), (int)procs.size(), (int)objs.size());
      for (auto &g : gpuGroups)
        CkPrintf("[%d]   GPU %llu: %d PEs, aggregate load=%.6f\n", CkMyPe(),
                 (unsigned long long)g.gpu_id, (int)g.pe_indices.size(), g.totalLoad);
    }

    // Each object (heaviest first) goes to the lightest GPU group, and within
    // it to the PE with the least host time (its PEs share the device),
    // wherever the object is now.
    for (obj = 0; obj < (int)objs.size(); obj++) {
      const int from_pe = objs[obj].getCurrentPe();
      const int id = objs[obj].getVertexId();
      double obj_load = objs[obj].getCompLoad();

      // Find lightest GPU group (linear scan — few groups)
      int lightest_gi = 0;
      for (int gi = 1; gi < (int)gpuGroups.size(); gi++) {
        if (gpuGroups[gi].totalLoad < gpuGroups[lightest_gi].totalLoad)
          lightest_gi = gi;
      }
      GPUGroup &g = gpuGroups[lightest_gi];

      int best_idx = g.pe_indices[0];
      for (int k = 1; k < (int)g.pe_indices.size(); k++) {
        if (hostLoad[g.pe_indices[k]] < hostLoad[best_idx])
          best_idx = g.pe_indices[k];
      }

      ProcInfo &p = procs[best_idx];
      double scaled_load = obj_load / p.getPeSpeed();
      p.setTotalLoad(p.getTotalLoad() + scaled_load);
      g.totalLoad += scaled_load;
      hostLoad[best_idx] += hostObjLoad(stats->objData[id]) *
                            stats->procs[from_pe].pe_speed / p.getPeSpeed();

      // Record migration only if PE actually changed
      const int dest = p.getProcId();
      if (dest != from_pe) {
        stats->to_proc[id] = dest;
        nmoves++;
        if (_lb_args.debug() > 2)
          CkPrintf("[%d] Obj %d migrating from %d to %d\n", CkMyPe(), id, from_pe, dest);
      }
    }

    if (_lb_args.debug() > 1)
      for (int gi = 0; gi < (int)gpuGroups.size(); gi++)
        CkPrintf("[%d] GreedyCentralLB: GPU group %d load after: %f\n", CkMyPe(), gi,
                 gpuGroups[gi].totalLoad);
  } else {
    // ---- Host time binds: PE-level greedy ----

    // min heap of processors (lightest first)
    make_heap(procs.begin(), procs.end(), GreedyCentralLB::ProcLoadGreater());

    // greedy algorithm: assign heaviest object to lightest processor
    // Use getCompLoad() to avoid the 0.1 floor in getVertexLoad() which
    // destroys load differentiation for fine-grained GPU workloads
    for (obj=0; obj < objs.size(); obj++) {
      ProcInfo p = procs.front();
      pop_heap(procs.begin(), procs.end(), GreedyCentralLB::ProcLoadGreater());
      procs.pop_back();

      double obj_load = objs[obj].getCompLoad();
      p.setTotalLoad(p.getTotalLoad() + obj_load / p.getPeSpeed());

      //Insert object into migration queue if necessary
      const int dest = p.getProcId();
      const int from_pe = objs[obj].getCurrentPe();
      const int id   = objs[obj].getVertexId();
      if (dest != from_pe) {
        stats->to_proc[id] = dest;
        nmoves ++;
        if (_lb_args.debug()>2)
          CkPrintf("[%d] Obj %d migrating from %d to %d\n", CkMyPe(),id,from_pe,dest);
      }

      //Insert the least loaded processor with load updated back into the heap
      procs.push_back(p);
      push_heap(procs.begin(), procs.end(), GreedyCentralLB::ProcLoadGreater());
    }
  }

  if (_lb_args.debug() > 0)
    CkPrintf("[%d] GreedyCentralLB: %d objects migrating.\n", CkMyPe(), nmoves);

  if (_lb_args.debug()>1 && !objs.empty())  {
    CkPrintf("CharmLB> Min obj: %f  Max obj: %f\n", objs[objs.size()-1].getCompLoad(), objs[0].getCompLoad());
    CkPrintf("CharmLB> PE speed:\n");
    for (pe = 0; pe<procs.size(); pe++)
      CkPrintf("%f ", procs[pe].getPeSpeed());
    CkPrintf("\n");
    CkPrintf("CharmLB> PE Load:\n");
    for (pe = 0; pe<procs.size(); pe++)
      CkPrintf("%f (%f)  ", procs[pe].getTotalLoad(), procs[pe].getOverhead());
    CkPrintf("\n");
  }

  if (_lb_args.metaLbOn()) {
    double max_load = 0;
    double avg_load = 0;
    for (pe = 0; pe<procs.size(); pe++) {
      if (procs[pe].getTotalLoad() > max_load) {
        max_load = procs[pe].getTotalLoad();
      }
      avg_load += procs[pe].getTotalLoad();
    }

    if (_lb_args.debug() > 0)
      CkPrintf("GreedyCentralLB> After lb max load: %lf avg load: %lf\n", max_load, avg_load/procs.size());
  }
}

#include "GreedyCentralLB.def.h"

/*@}*/
