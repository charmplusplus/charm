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

  std::vector<ProcInfo>  procs;
  for(pe = 0; pe < n_pes; pe++) {
    map[pe] = -1;
    if (stats->procs[pe].available) {
      map[pe] = procs.size();
      procs.push_back(ProcInfo(pe, deviceDim ? 0.0 : stats->procs[pe].bg_walltime, 0.0,
                               stats->procs[pe].pe_speed, true));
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
        if (pe==-1)
          CmiAbort("GreedyCentralLB: nonmigratable object on an unavail processor!\n");
        procs[pe].setOverhead(procs[pe].getOverhead() + objLoad(oData));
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
    double load = objLoad(oData) * stats->procs[pe].pe_speed;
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

    // Reverse map: real PE -> index in gpuGroups
    std::unordered_map<int, int> peToGroupIdx;
    for (int gi = 0; gi < (int)gpuGroups.size(); gi++) {
      for (int pidx : gpuGroups[gi].pe_indices) {
        peToGroupIdx[procs[pidx].getProcId()] = gi;
      }
    }

    if (_lb_args.debug() > 1) {
      CkPrintf("[%d] GreedyCentralLB: %d GPU group(s), %d available PEs, %d migratable objs\n",
               CkMyPe(), (int)gpuGroups.size(), (int)procs.size(), (int)objs.size());
      for (auto &g : gpuGroups)
        CkPrintf("[%d]   GPU %llu: %d PEs, aggregate load=%.6f\n", CkMyPe(),
                 (unsigned long long)g.gpu_id, (int)g.pe_indices.size(), g.totalLoad);
    }

    // Greedy with locality preference:
    // For each object (heaviest first), find the lightest GPU group.
    // If the object's current GPU group has comparable load, keep it there.
    // Within the chosen group, prefer the object's current PE if it belongs
    // to that group; otherwise pick the lightest PE.
    for (obj = 0; obj < (int)objs.size(); obj++) {
      const int from_pe = objs[obj].getCurrentPe();
      const int id = objs[obj].getVertexId();
      double obj_load = objs[obj].getCompLoad();
      if (obj_load <= 0.0) obj_load = 1e-6;

      // Find lightest GPU group (linear scan — few groups)
      int lightest_gi = 0;
      for (int gi = 1; gi < (int)gpuGroups.size(); gi++) {
        if (gpuGroups[gi].totalLoad < gpuGroups[lightest_gi].totalLoad)
          lightest_gi = gi;
      }

      // Check if object's current group is close enough to the lightest
      int chosen_gi = lightest_gi;
      auto curIt = peToGroupIdx.find(from_pe);
      if (curIt != peToGroupIdx.end()) {
        int cur_gi = curIt->second;
        if (gpuGroups[cur_gi].totalLoad <= gpuGroups[lightest_gi].totalLoad + 0.01) {
          chosen_gi = cur_gi;  // stay on current GPU
        }
      }
      GPUGroup &g = gpuGroups[chosen_gi];

      // Within the chosen group, prefer the current PE if it belongs here
      int best_idx = -1;
      if (chosen_gi == (curIt != peToGroupIdx.end() ? curIt->second : -1)) {
        for (int k = 0; k < (int)g.pe_indices.size(); k++) {
          if (procs[g.pe_indices[k]].getProcId() == from_pe) {
            best_idx = g.pe_indices[k];
            break;
          }
        }
      }
      if (best_idx < 0) {
        // Pick the lightest PE in the group
        best_idx = g.pe_indices[0];
        double best_load = procs[best_idx].getTotalLoad();
        for (int k = 1; k < (int)g.pe_indices.size(); k++) {
          double pl = procs[g.pe_indices[k]].getTotalLoad();
          if (pl < best_load) {
            best_load = pl;
            best_idx = g.pe_indices[k];
          }
        }
      }

      ProcInfo &p = procs[best_idx];
      double scaled_load = obj_load / p.getPeSpeed();
      p.setTotalLoad(p.getTotalLoad() + scaled_load);
      g.totalLoad += scaled_load;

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
      if (obj_load <= 0.0) obj_load = 1e-6;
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

    stats->after_lb_max = max_load;
    stats->after_lb_avg = avg_load/procs.size();
    stats->is_prev_lb_refine = 0;
    if (_lb_args.debug() > 0)
      CkPrintf("GreedyCentralLB> After lb max load: %lf avg load: %lf\n", max_load, avg_load/procs.size());
  }
}

#include "GreedyCentralLB.def.h"

/*@}*/
