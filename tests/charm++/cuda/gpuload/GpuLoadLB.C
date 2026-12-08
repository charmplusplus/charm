#include "GpuLoadLB.h"

static void lbinit() {
  LBRegisterBalancer<GpuLoadLB>("GpuLoadLB", "test: records gpuTime, moves nothing");
}

GpuLoadObserved& gpuLoadObserved() {
  static GpuLoadObserved observed;
  return observed;
}

GpuLoadLB::GpuLoadLB(const CkLBOptions& opt) : CBase_GpuLoadLB(opt) { lbname = "GpuLoadLB"; }

void GpuLoadLB::work(LDStats* stats) {
#if CMK_GPU
  GpuLoadObserved& o = gpuLoadObserved();
  o.gpuTime.clear();
  for (const LDObjData& d : stats->objData) o.gpuTime[d.objID()] = d.gpuTime;
  o.steps++;
#else
  CkAbort("GpuLoadLB needs a GPU build");
#endif
}

#include "GpuLoadLB.def.h"
