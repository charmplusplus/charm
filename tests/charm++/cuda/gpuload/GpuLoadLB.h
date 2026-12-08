#ifndef GPULOADLB_H
#define GPULOADLB_H

#include "CentralLB.h"
#include "GpuLoadLB.decl.h"

#include <unordered_map>

// A test balancer that moves nothing: at each step it copies every object's
// gpuTime out of the LB statistics, for the test to compare after the step.
class GpuLoadLB : public CBase_GpuLoadLB {
public:
  GpuLoadLB(const CkLBOptions&);
  GpuLoadLB(CkMigrateMessage* m) : CBase_GpuLoadLB(m) { lbname = "GpuLoadLB"; }

private:
  bool QueryBalanceNow(int) override { return true; }
  void work(LDStats* stats) override;
};

// What the last step's statistics held, on the central PE (0): gpuTime by LB
// object id, and how many steps have run.
struct GpuLoadObserved {
  int steps = 0;
  std::unordered_map<CmiUInt8, double> gpuTime;
};
GpuLoadObserved& gpuLoadObserved();

#endif
