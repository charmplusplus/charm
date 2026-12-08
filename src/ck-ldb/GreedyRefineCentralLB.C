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
 * supports processor avail bitvector
 * supports nonmigratable attrib
 *
*/

#include "charm++.h"
#include "ckgraph.h"
#include "GreedyRefineCentralLB.h"
#include "LBLoadDim.h"

#include <float.h>
#include <limits.h>
#include <algorithm>
#include <functional>
#include <math.h>
#include <queue>
#include <unordered_map>

extern int quietModeRequested;

// a solution is feasible if num migrations <= user-specified limit
// LOAD_MIG_BAL is used to control tradeoff between maxload and migrations
// when selecting solutions from the feasible set
#define LOAD_MIG_BAL 1.003

using namespace std;

class GreedyRefineCentralLB::Solution {
public:
  Solution() {}
  Solution(int pe, double maxLoad, int nmoves) : pe(pe), max_load(maxLoad), migrations(nmoves) {}
  int pe; // pe who produced this solution
  float max_load;
  int migrations;

  void pup(PUP::er &p) {
    p|pe;
    p|max_load;
    p|migrations;
  }
};

// custom heap to allow removal of processors from any position
class GreedyRefineCentralLB::PHeap {
public:
  PHeap(int numpes) {
    Q.reserve(numpes+1);
    Q.push_back(NULL);  // first element of the array is NULL
  }

  void addProcessors(std::vector<GreedyRefineCentralLB::GProc> &procs, bool insert=true) {
    for (int i=0; i < procs.size(); i++) {
      GreedyRefineCentralLB::GProc &p = procs[i];
      if (p.available) {
        p.load = p.bgload;
        if (insert) {
          Q.push_back(&p);
          p.pos = Q.size()-1;
        }
      }
    }
    buildMinHeap();
  }

  inline GreedyRefineCentralLB::GProc *top() const {
    CkAssert(Q.size() > 1);
    return Q[1];
  }

  inline void push(GreedyRefineCentralLB::GProc *p) {
    Q.push_back(p);
    p->pos = Q.size()-1;
    siftUp(p->pos);
  }

  inline GreedyRefineCentralLB::GProc *pop() {
    if (Q.size() == 1) return NULL;
    GreedyRefineCentralLB::GProc *retval;
    if (Q.size() == 2) {
      retval = Q[1];
      Q.pop_back();
      return retval;
    }
    retval = Q[1];
    Q[1] = Q.back();
    Q.pop_back();
    Q[1]->pos = 1;
    siftDown(1);
    return retval;
  }

  // remove processor from any position in the heap
  void remove(GreedyRefineCentralLB::GProc *p) {
    int pos = p->pos;
    if ((Q.size() == 2) || (pos == Q.size()-1)) return Q.pop_back();
    if (pos == 1) { pop(); return; }
    Q[pos] = Q.back();
    Q.pop_back();
    Q[pos]->pos = pos;
    if (Q[pos/2]->load > Q[pos]->load) siftUp(pos);
    else siftDown(pos);
  }

  inline void clear() {
    Q.clear();
    Q.push_back(NULL);
  }

private:

  void min_heapify(int i) {
    const int left = 2*i;
    const int right = 2*i + 1;
    int smallest = i;
    if ((left < Q.size()) && (Q[left]->load < Q[smallest]->load)) smallest = left;
    if ((right < Q.size()) && (Q[right]->load < Q[smallest]->load)) smallest = right;
    if (smallest != i) {
      swap(i,smallest);
      Q[i]->pos = i;
      Q[smallest]->pos = smallest;
      min_heapify(smallest);
    }
  }

  void inline buildMinHeap() {
    for (int i=Q.size()/2; i > 0; i--) min_heapify(i);
  }

  inline void swap(int pos1, int pos2) {
    GreedyRefineCentralLB::GProc *t = Q[pos1];
    Q[pos1] = Q[pos2];
    Q[pos2] = t;
  }

  void siftUp(int pos) {
    if (pos == 1) return;   // reached root
    int ppos = pos/2;
    if (Q[ppos]->load > Q[pos]->load) {
      swap(ppos,pos);
      Q[ppos]->pos = ppos;
      Q[pos]->pos = pos;
      siftUp(ppos);
    }
  }

  inline int minChild(int pos) const {
    int c1 = pos*2;
    int c2 = pos*2 + 1;
    if (c1 >= Q.size()) return -1;
    if (c2 >= Q.size()) return c1;
    if (Q[c1]->load < Q[c2]->load) return c1;
    else return c2;
  }

  void siftDown(int pos) {
    int cpos = minChild(pos);
    if (cpos == -1) return;
    if (Q[pos]->load > Q[cpos]->load) {
      swap(pos,cpos);
      Q[cpos]->pos = cpos;
      Q[pos]->pos = pos;
      siftDown(cpos);
    }
  }

  std::vector<GreedyRefineCentralLB::GProc*> Q;
};

static void lbinit()
{
  LBRegisterBalancer<GreedyRefineCentralLB>("GreedyRefineCentralLB", "Greedy refinement-based algorithm");
}

GreedyRefineCentralLB::GreedyRefineCentralLB(const CkLBOptions &opt)
    : CBase_GreedyRefineCentralLB(opt), migrationTolerance(1.0),
      evacuateOnly(_lb_args.evacuateOnly()), evacuated(false)
{
  lbname = "GreedyRefineCentralLB";
  if ((CkMyPe() == 0) && !quietModeRequested)
    CkPrintf("CharmLB> GreedyRefineCentralLB created.\n");
  if (_lb_args.percentMovesAllowed() < 100) {
    migrationTolerance = float(_lb_args.percentMovesAllowed())/100.0;
  }
  // As GreedyRefineCentralGPULB: a tolerance (+LBGreedyRefineTolerance,
  // default 1.1) builds one candidate; 0 or less asks for the search over
  // (A,B) pairs, one per PE, at the cost of a reduction per step.
  concurrent = (_lb_args.greedyRefineTolerance() <= 0.0);
}

GreedyRefineCentralLB::GreedyRefineCentralLB(CkMigrateMessage *m)
    : CBase_GreedyRefineCentralLB(m), migrationTolerance(1.0),
      evacuateOnly(_lb_args.evacuateOnly()), evacuated(false) {
  lbname = "GreedyRefineCentralLB";
  if (_lb_args.percentMovesAllowed() < 100)
    migrationTolerance = float(_lb_args.percentMovesAllowed())/100.0;
  concurrent = (_lb_args.greedyRefineTolerance() <= 0.0);
}

// ------------------------------------------------

// regular greedy lb algorithm
double GreedyRefineCentralLB::greedyLB(const std::vector<GreedyRefineCentralLB::GObj*> &pobjs,
              GreedyRefineCentralLB::PHeap &procHeap,
              const BaseLB::LDStats *stats) const
{
  double max_load = 0;
  int nmoves = 0;
  for (int i=0; i < pobjs.size(); i++) {
    const GreedyRefineCentralLB::GObj *obj = pobjs[i];
    GreedyRefineCentralLB::GProc *p = procHeap.pop();  // least loaded processor
    // update processor load
    p->load += (obj->load / p->speed);
    procHeap.push(p);

    if (p->id != obj->oldPE) nmoves++;
    if (p->load > max_load) max_load = p->load;
  }

  if ((_lb_args.debug() > 1) && (!concurrent || (CkMyPe() == cur_ld_balancer))) {
    CkPrintf("[%d] %f : Greedy strategy nmoves=%d, max_load=%f\n", CkMyPe(),
             CkWallTimer() - strategyStartTime, nmoves, max_load);
  }
  return max_load;
}

// -----------------------------------------------
#if __DEBUG_GREEDY_REFINE_
#include <fstream>
void GreedyRefineCentralLB::dumpObjLoads(std::vector<GreedyRefineCentralLB::GObj> &objs) {
  std::ofstream outfile("objloads.txt");
  outfile << objs.size() << std::endl;
  for (int i=0; i < objs.size(); i++) {
    GreedyRefineCentralLB::GObj &obj = objs[i];
    if ((i > 0) && (i % 100 == 0)) outfile << obj.load << std::endl;
    else outfile << obj.load << " ";
  }
  outfile.close();
}
void GreedyRefineCentralLB::dumpProcLoads(std::vector<GreedyRefineCentralLB::GProc> &procs) {
  std::ofstream outfile("proc_bg_loads.txt");
  outfile << procs.size() << std::endl;
  for (int i=0; i < procs.size(); i++) {
    GreedyRefineCentralLB::GProc &p = procs[i];
    if ((i > 0) && (i % 100 == 0)) outfile << p.load << std::endl;
    else outfile << p.load << " ";
  }
  outfile.close();
}
#endif

double GreedyRefineCentralLB::fillData(LDStats *stats,
                            std::vector<GreedyRefineCentralLB::GObj> &objs,
                            std::vector<GreedyRefineCentralLB::GObj*> &pobjs,
                            std::vector<GreedyRefineCentralLB::GProc> &procs,
                            PHeap &procHeap)
{
  const int n_pes = stats->nprocs();
  // Every object, not n_migrateobjs: migratable and non-migratable objects
  // interleave in objData.
  const int n_objs = stats->objData.size();
  // most of these variables are just for printing stats when _lb_args.debug()
  int unmigratableObjs = 0;
  availablePes = 0; totalObjLoad = 0;
  double minBGLoad = DBL_MAX; double avgBGLoad = 0; double maxBGLoad = 0;
  double minSpeed  = DBL_MAX; double maxSpeed  = 0; double avgSpeed  = 0;
  double minOload  = DBL_MAX; double maxOload  = 0;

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
  int    migratableCount   = 0;
  for (int i = 0; i < n_objs; i++) {
    if (stats->objData[i].migratable) {
      migratableLoadSum += objLoad(stats->objData[i]);
      migratableCount++;
    }
  }
  const bool useUnitWeights = (migratableCount > 0 && migratableLoadSum < 1e-9);
  if (useUnitWeights && _lb_args.debug() > 0 && CkMyPe() == cur_ld_balancer) {
    CkPrintf("[%d] GreedyRefineCentralLB: object loads are all 0; "
             "using unit weights so objects balance by count\n", CkMyPe());
  }

  // On the device path, host time picks the PE inside a GPU group. Each
  // object counts 1 there too when no migratable object has any wall time.
  bool hostUnitWeights = false;
  if (deviceDim) {
    double hostSum = 0.0;
    for (int i = 0; i < n_objs; i++)
      if (stats->objData[i].migratable) hostSum += stats->objData[i].wallTime;
    hostUnitWeights = (migratableCount > 0 && hostSum < 1e-9);
  }
  auto hostObjLoad = [&](const LDObjData &o) { return hostUnitWeights ? 1.0 : o.wallTime; };

  for (int pe=0; pe < n_pes; pe++) {
    GreedyRefineCentralLB::GProc &p = procs[pe];
    p.id = pe;
    p.available = stats->procs[pe].available;
    p.speed = stats->procs[pe].pe_speed;
    if (p.available) {
      availablePes++;
      p.bgload = (deviceDim || useUnitWeights) ? 0.0 : stats->procs[pe].bg_walltime;
      p.hostLoad = hostUnitWeights ? 0.0 : stats->procs[pe].bg_walltime;
      if (p.bgload > maxBGLoad) maxBGLoad = p.bgload;
      if (_lb_args.debug() > 1) {
        double &speed = stats->procs[pe].pe_speed;
        if (speed < minSpeed) minSpeed = speed;
        if (speed > maxSpeed) maxSpeed = speed;
        avgSpeed += speed;
      }
    }
  }
  if (!availablePes) CkAbort("GreedyRefineCentralLB: No available processors\n");

  for (int i=0; i < n_objs; i++) {
    LDObjData &oData = stats->objData[i];
    GreedyRefineCentralLB::GObj &obj = objs[i];
    int pe = stats->from_proc[i];
    obj.id = i;
    obj.oldPE = pe;
    CkAssert(pe >= 0 && pe <= n_pes);
    if (pe == n_pes) obj.oldPE = -1; // this can happen in HybridLB if object comes from outside group. mark oldPE as -1 in this situation
    if (!oData.migratable) {
      CkAssert(pe < n_pes);
      unmigratableObjs++;
      GreedyRefineCentralLB::GProc &p = procs[pe];
      if (!p.available)
        CkAbort("GreedyRefineCentralLB: nonmigratable object on unavailable processor\n");
      // take non-migratable object load as background load
      p.bgload += useUnitWeights ? 1.0 : objLoad(oData);
      p.hostLoad += hostObjLoad(oData);
      if (p.bgload > maxBGLoad) maxBGLoad = p.bgload;
    } else {
      const double speed = (pe < n_pes) ? stats->procs[pe].pe_speed : 1.0;
      obj.load = (useUnitWeights ? 1.0 : objLoad(oData)) * speed;
      obj.hostLoad = hostObjLoad(oData) * speed;
      pobjs.push_back(&obj);
      totalObjLoad += obj.load;
      if (_lb_args.debug() > 1) {
        if (obj.load < minOload) minOload = obj.load;
        if (obj.load > maxOload) maxOload = obj.load;
      }
    }
  }

  procHeap.addProcessors(procs, true);

  // ---- print some stats ----
  if ((_lb_args.debug() > 1) && (!concurrent || (CkMyPe() == cur_ld_balancer))) {
    for (int pe=0; pe < n_pes; pe++) {
      GreedyRefineCentralLB::GProc &p = procs[pe];
      if (!p.available) continue;
      if (p.bgload < minBGLoad) minBGLoad = p.bgload;
      avgBGLoad += p.bgload;
    }
    CkPrintf("[%d] GreedyRefineCentralLB: num pes=%d, num objs=%d\n", CkMyPe(), n_pes, n_objs);
    CkPrintf("[%d] Unavailable processors=%d, Unmigratable objs=%d\n", CkMyPe(), n_pes - availablePes, unmigratableObjs);
    CkPrintf("[%d] min_bgload=%f mean_bgload=%f max_bgload=%f\n", CkMyPe(), minBGLoad, (avgBGLoad / availablePes), maxBGLoad);
    CkPrintf("[%d] min_oload=%f mean_oload=%f max_oload=%f\n", CkMyPe(), minOload, (totalObjLoad / (n_objs - unmigratableObjs)), maxOload);
    CkPrintf("[%d] min_speed=%f mean_speed=%f max_speed=%f\n", CkMyPe(), minSpeed, (avgSpeed / availablePes), maxSpeed);

    double maxLoad = 0;
    double minLoad = FLT_MAX;
    std::vector<double> ploads(n_pes, -1);
    for (int i=0; i < n_objs; i++) {
      GreedyRefineCentralLB::GObj &o = objs[i];
      int pe = o.oldPE;
      if (pe < 0) continue;
      if (ploads[pe] < 0) ploads[pe] = procs[pe].bgload;
      if (stats->objData[i].migratable)  // load for this object is already counted if !migratable
        ploads[pe] += o.load;
      if (ploads[pe] > maxLoad) maxLoad = ploads[pe];
      if (ploads[pe] < minLoad) minLoad = ploads[pe];
    }
    CkPrintf("[%d] maxload with current map=%f\n", CkMyPe(), maxLoad);
    CkPrintf("[%d] minload with current map=%f\n", CkMyPe(), minLoad);

  }

  return maxBGLoad;
}

static const float Avals[] = {1.0, 1.005, 1.01, 1.015, 1.02, 1.03, 1.04, 1.05, 1.06, 1.07, 1.08, 1.16, 1.20, 1.30};
static const float Bvals[] = {1.0, 1.05, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.1, 2.2, 2.3, FLT_MAX};
#define Avals_len 14
#define Bvals_len 16
#define NUM_SOLUTIONS Avals_len*Bvals_len+1
static void getGreedyRefineParams(int rank, float &A, float &B) {
  // PE 0 takes the fewest-migrations extreme (the loosest target, and an
  // object stays wherever the target allows), so that a tight
  // +LBPercentMovesAllowed always has a conservative candidate.
  if (rank == 0) {
    A = Avals[Avals_len - 1];
    B = Bvals[Bvals_len - 1];
    return;
  }
  rank--;
  // The other PEs take distinct (A,B) pairs of an nA x nB subgrid, spaced
  // evenly in each dimension, with nA = min(Avals_len, PEs) and nB =
  // min(Bvals_len, PEs). Candidate k takes A column k % nA and B row
  // (k + k / lcm(nA,nB)) % nB, so that the first max(nA,nB) candidates
  // already cover every chosen A and every chosen B. A runs from the loosest
  // down, so that up to 15 PEs no candidate repeats PE 0's pair.
  const int sweepPEs = std::max(1, CkNumPes() - 1);
  const int nA = std::min(Avals_len, sweepPEs);
  const int nB = std::min(Bvals_len, sweepPEs);
  if (rank >= nA * nB) {
    A = B = -1;
    return;
  }
  int g = nA, h = nB;  // g = gcd(nA, nB)
  while (h) { const int t = g % h; g = h; h = t; }
  const int a = rank % nA;
  const int b = (rank + rank / (nA / g * nB)) % nB;
  A = Avals[(nA == 1) ? 0 : (Avals_len - 1) - a * (Avals_len - 1) / (nA - 1)];
  B = Bvals[(nB == 1) ? 0 : b * (Bvals_len - 1) / (nB - 1)];
}

void GreedyRefineCentralLB::sendSolution(double maxLoad, int migrations)
{
  // gather results in central PE, who will decide which solution is the best
  // only the objective values of the solutions are sent, not the whole solutions

  GreedyRefineCentralLB::Solution sol(CkMyPe(), maxLoad, migrations);
  size_t buf_size = sizeof(GreedyRefineCentralLB::Solution);
  void *buffer = malloc(buf_size);
  PUP::toMem pd(buffer);
  pd|sol;

  CkCallback cb(CkIndex_GreedyRefineCentralLB::receiveSolutions((CkReductionMsg*)NULL), thisProxy[cur_ld_balancer]);
  contribute(buf_size, buffer, CkReduction::set, cb);

  if ((_lb_args.debug() > 1) && (CkMyPe() == cur_ld_balancer)) {
    CkPrintf("[%d] %f : Called gather/reduction\n", CkMyPe(), CkWallTimer() - strategyStartTime);
  }

  free(buffer);
}

// +LBEvacuateOnly: the objects on unavailable PEs (and any from outside, oldPE
// -1) go heaviest first to the least loaded available PE, by PE in the load
// dimension that binds the step; every other object stays. A non-migratable
// object on an unavailable PE leaves the placement unchanged for this step.
void GreedyRefineCentralLB::evacuate(LDStats *stats)
{
  const int n_pes = stats->nprocs();
  for (int i = 0; i < (int)stats->objData.size(); i++) {
    const int pe = stats->from_proc[i];
    if (!stats->objData[i].migratable && pe < n_pes && !stats->procs[pe].available) {
      CkPrintf("CharmLB> %s: +LBEvacuateOnly: a non-migratable object is on PE %d, "
               "which is not available; no object moves this step\n", lbname, pe);
      if (concurrent) sendSolution(0, 0);
      return;
    }
  }

  deviceDim = lbResolveDeviceDim(lbCriticalityOf(stats));
  std::vector<GreedyRefineCentralLB::GObj> objs(stats->objData.size());
  std::vector<GreedyRefineCentralLB::GObj*> pobjs;
  std::vector<GreedyRefineCentralLB::GProc> procs(n_pes);
  PHeap procHeap(n_pes);
  fillData(stats, objs, pobjs, procs, procHeap);

  // The objects that stay count as background load on their PEs.
  std::vector<GreedyRefineCentralLB::GObj*> movers;
  for (GreedyRefineCentralLB::GObj *obj : pobjs) {
    if (obj->oldPE >= 0 && procs[obj->oldPE].available)
      procs[obj->oldPE].bgload += obj->load / procs[obj->oldPE].speed;
    else
      movers.push_back(obj);
  }
  procHeap.clear();
  procHeap.addProcessors(procs, false, true);

  std::sort(movers.begin(), movers.end(), GreedyRefineCentralLB::ObjLoadGreater());
  for (const GreedyRefineCentralLB::GObj *obj : movers) {
    GreedyRefineCentralLB::GProc *p = procHeap.pop();
    p->load += obj->load / p->speed;
    procHeap.push(p);
    stats->to_proc[obj->id] = p->id;
  }

  double maxLoad = 0;
  for (const GreedyRefineCentralLB::GProc &p : procs)
    if (p.available && p.load > maxLoad) maxLoad = p.load;
  if (_lb_args.debug() > 0)
    CkPrintf("CharmLB> %s: evacuate only (%s time): moved %d object(s) off %d unavailable "
             "PE(s), max load=%.4f\n", lbname, lbLoadDimName(deviceDim), (int)movers.size(),
             n_pes - availablePes, maxLoad);
  if (concurrent) sendSolution(maxLoad, (int)movers.size());
}

void GreedyRefineCentralLB::work(LDStats *stats)
{
  strategyStartTime = CkWallTimer();
  // A is the tolerance: the refine target is plain greedy's max load times A,
  // and an object stays where it is while its PE is under that. B is the
  // stay-put band against the lightest PE: an object also needs its PE within
  // B x (lightest load + 1% of the mean load).
  float A = 1.001, B = FLT_MAX; // Use A=0, B=-1 to imitate regular Greedy (ignore migrations)
  if (_lb_args.greedyRefineTolerance() > 0.0)
    A = (float)_lb_args.greedyRefineTolerance();
  totalObjs = stats->n_migrateobjs;  // receiveSolutions reads it on this PE
  evacuated = false;
  if (evacuateOnly) {
    bool someUnavailable = false;
    for (int pe = 0; pe < stats->nprocs(); pe++)
      if (!stats->procs[pe].available) someUnavailable = true;
    if (someUnavailable) {
      // Only the decision PE computes it; in the search the others send no
      // candidate.
      if (concurrent && CkMyPe() != cur_ld_balancer) {
        sendSolution(-1, -1);
        return;
      }
      evacuated = true;
      evacuate(stats);
      return;
    }
  }
  if (concurrent) {
    getGreedyRefineParams(CkMyPe(), A, B);
    if (A < 0) {
      sendSolution(-1,-1);  // send empty response to PE0
      return;
    }
  }

  const int n_pes = stats->nprocs();
  deviceDim = lbResolveDeviceDim(lbCriticalityOf(stats));

  // Indexed by objData index (fillData); pobjs holds the migratable ones.
  std::vector<GreedyRefineCentralLB::GObj> objs(stats->objData.size());
  // will sort pobjs instead of objs (faster swapping). will only contain pointers
  // to migratable objects
  std::vector<GreedyRefineCentralLB::GObj*> pobjs;
  pobjs.reserve(totalObjs);

  std::vector<GreedyRefineCentralLB::GProc> procs(n_pes);
  PHeap procHeap(n_pes);

  // fill data structures used by algorithm
  double maxLoad = fillData(stats, objs, pobjs, procs, procHeap);

  // ------------ apply greedy refine algorithm --------------

  std::sort(pobjs.begin(), pobjs.end(), GreedyRefineCentralLB::ObjLoadGreater());

  int nmoves = 0;
  double greedyMaxLoad = 0;

  if (deviceDim) {
    // ---- Device time binds: balance at GPU-group level ----
    //
    // A GPU group is the available PEs that share a gpu_device_id. M tracks the
    // max group load: greedy over the groups sets it, then each object goes to
    // the lightest group unless its own group is within the target, and to the
    // group's PE with the least host time, as the PEs of a group share the
    // device. An object kept in its group stays on its own PE while that PE's
    // host time, with the object, is under Mcpu and within B of the group's
    // lightest PE, as in GreedyRefineCentralGPULB. Device memory is not
    // checked here: on a GPU build CentralLB refuses moves that would overfill
    // a device (LBMemoryContract.h).

    struct GPUGrp {
      uint64_t gpu_id;
      double load;                        // aggregate load across PEs in this group
      std::vector<int> peIds;             // indices into procs[]
    };

    std::vector<GPUGrp> gpuGroups;
    std::unordered_map<uint64_t, int> gpuIdToIdx;

    for (int pe = 0; pe < n_pes; pe++) {
      GreedyRefineCentralLB::GProc &p = procs[pe];
      if (!p.available) continue;
      uint64_t devId = stats->procs[pe].gpu_device_id;

      auto it = gpuIdToIdx.find(devId);
      if (it == gpuIdToIdx.end()) {
        gpuIdToIdx[devId] = gpuGroups.size();
        GPUGrp g;
        g.gpu_id = devId;
        g.load = p.bgload;
        g.peIds.push_back(pe);
        gpuGroups.push_back(std::move(g));
      } else {
        gpuGroups[it->second].load += p.bgload;
        gpuGroups[it->second].peIds.push_back(pe);
      }
    }
    int nGroups = gpuGroups.size();

    // --- Greedy over the groups, to set the target M ---
    double M = 0;
    {
      std::vector<double> grpLoad(nGroups);
      for (int gi = 0; gi < nGroups; gi++) grpLoad[gi] = gpuGroups[gi].load;

      for (int i = 0; i < (int)pobjs.size(); i++) {
        int lightest = 0;
        for (int gi = 1; gi < nGroups; gi++) {
          if (grpLoad[gi] < grpLoad[lightest]) lightest = gi;
        }
        grpLoad[lightest] += pobjs[i]->load;
        if (grpLoad[lightest] > M) M = grpLoad[lightest];
      }
      greedyMaxLoad = M;
    }
    M *= A;

    // Reset GPU group loads back to bg-only for the real assignment pass
    for (int gi = 0; gi < nGroups; gi++) {
      gpuGroups[gi].load = 0;
      for (int pe : gpuGroups[gi].peIds)
        gpuGroups[gi].load += procs[pe].bgload;
    }
    // The band of B is relative to the mean group load, background included,
    // so that it scales with the loads and is not empty when the lightest
    // group has load 0.
    double meanLoad = totalObjLoad;
    for (int gi = 0; gi < nGroups; gi++) meanLoad += gpuGroups[gi].load;
    meanLoad /= nGroups;

    // The objective is the largest group load, including a group that
    // receives no object: start from the largest group background.
    maxLoad = 0;
    for (int gi = 0; gi < nGroups; gi++)
      if (gpuGroups[gi].load > maxLoad) maxLoad = gpuGroups[gi].load;

    // PE -> group index, for available PEs only.
    std::unordered_map<int, int> peToGrpIdx;
    for (int gi = 0; gi < nGroups; gi++)
      for (int pe : gpuGroups[gi].peIds)
        peToGrpIdx[pe] = gi;

    // The host target Mcpu: greedy's maximum host time over the available PEs,
    // times A, raised to the busiest PE's host time as it grows. meanHost
    // scales the band of B, as meanLoad does for the groups.
    double Mcpu = 0, meanHost = 0, maxHostLoad = 0;
    {
      std::priority_queue<std::pair<double, int>, std::vector<std::pair<double, int>>,
                          std::greater<std::pair<double, int>>> peByHost;
      for (int pe = 0; pe < n_pes; pe++) {
        if (!procs[pe].available) continue;
        peByHost.emplace(procs[pe].hostLoad, pe);
        meanHost += procs[pe].hostLoad;
        if (procs[pe].hostLoad > maxHostLoad) maxHostLoad = procs[pe].hostLoad;
      }
      Mcpu = maxHostLoad;
      for (const GreedyRefineCentralLB::GObj *obj : pobjs) {
        std::pair<double, int> top = peByHost.top();
        peByHost.pop();
        top.first += obj->hostLoad / procs[top.second].speed;
        if (top.first > Mcpu) Mcpu = top.first;
        peByHost.push(top);
        meanHost += obj->hostLoad;
      }
      meanHost /= availablePes;
    }
    Mcpu *= A;
    // A PE whose host time stays under greedy's device maximum cannot set
    // the step, so the host target is never below it. (Not M, which
    // includes A: host time between the two does set the step.)
    if (Mcpu < greedyMaxLoad) Mcpu = greedyMaxLoad;

    for (int i = 0; i < (int)pobjs.size(); i++) {
      const GreedyRefineCentralLB::GObj *obj = pobjs[i];
      double obj_load = obj->load;

      int lightest_gi = 0;
      for (int gi = 1; gi < nGroups; gi++) {
        if (gpuGroups[gi].load < gpuGroups[lightest_gi].load)
          lightest_gi = gi;
      }

      // -1 for an object on an unavailable PE: it has no group to stay in.
      int src_gi = -1;
      if (obj->oldPE >= 0) {
        auto srcIt = peToGrpIdx.find(obj->oldPE);
        if (srcIt != peToGrpIdx.end()) src_gi = srcIt->second;
      }

      // Refinement: if object's current GPU group is close enough, keep it there
      int chosen_gi = lightest_gi;
      if (src_gi >= 0) {
        GPUGrp &curGrp = gpuGroups[src_gi];
        if ((curGrp.load <= (gpuGroups[lightest_gi].load + 0.01 * meanLoad) * B) &&
            (curGrp.load + obj_load <= M))
          chosen_gi = src_gi;
      }

      GPUGrp &g = gpuGroups[chosen_gi];

      int bestPe = g.peIds[0];
      for (int pe : g.peIds) {
        if (procs[pe].hostLoad < procs[bestPe].hostLoad)
          bestPe = pe;
      }

      if (src_gi >= 0 && src_gi == chosen_gi) {
        const GreedyRefineCentralLB::GProc &old = procs[obj->oldPE];
        if ((old.hostLoad <= (procs[bestPe].hostLoad + 0.01 * meanHost) * B) &&
            (old.hostLoad + obj->hostLoad / old.speed <= Mcpu))
          bestPe = obj->oldPE;
      }

      GreedyRefineCentralLB::GProc *p = &procs[bestPe];
      double scaled = obj->load / p->speed;
      p->hostLoad += obj->hostLoad / p->speed;
      g.load += scaled;
      if (p->hostLoad > maxHostLoad) {
        maxHostLoad = p->hostLoad;
        if (maxHostLoad > Mcpu) Mcpu = maxHostLoad;
      }

      // Track max GPU-group load; expand M if exceeded
      if (g.load > maxLoad) {
        maxLoad = g.load;
        if (maxLoad > M) M = maxLoad;
      }

      // Record migration if PE changed
      if (bestPe != obj->oldPE) {
        nmoves++;
        stats->to_proc[obj->id] = bestPe;
        if ((_lb_args.debug() > 2) && (!concurrent || (CkMyPe() == cur_ld_balancer)))
          CkPrintf("[%d] Migrating obj %d: PE %d -> PE %d (group %d, objLoad=%.6f, groupLoad=%.6f)\n",
                   CkMyPe(), obj->id, obj->oldPE, bestPe, chosen_gi, obj_load, g.load);
      }
    }

    if ((_lb_args.debug() > 1) && (!concurrent || (CkMyPe() == cur_ld_balancer))) {
      CkPrintf("[%d] --- Per-GPU-group loads after LB ---\n", CkMyPe());
      for (int gi = 0; gi < nGroups; gi++)
        CkPrintf("[%d]   GPU %llu: aggregate load=%.6f\n",
                 CkMyPe(), (unsigned long long)gpuGroups[gi].gpu_id, gpuGroups[gi].load);
    }

  } else {
    // ---- Host time binds: PE-level greedy refine ----

    double M = 0;
    if (B > 0) {
      M = greedyLB(pobjs, procHeap, stats);
      greedyMaxLoad = M;
      procHeap.addProcessors(procs, false);
    }

    M *= A;
    // The band of B is relative to the mean PE load, background included, so
    // that it scales with the loads and is not empty when the lightest PE has
    // load 0.
    double meanLoad = totalObjLoad;
    for (const GreedyRefineCentralLB::GProc &q : procs)
      if (q.available) meanLoad += q.bgload;
    meanLoad /= availablePes;
    for (int i=0; i < pobjs.size(); i++) {
      const GreedyRefineCentralLB::GObj *obj = pobjs[i];
      GreedyRefineCentralLB::GProc *llp = procHeap.top();
      GreedyRefineCentralLB::GProc *prevPe = NULL;
      if (obj->oldPE >= 0) prevPe = &(procs[obj->oldPE]);

      GreedyRefineCentralLB::GProc *p = llp;
      if (prevPe && (prevPe->load <= (llp->load + 0.01 * meanLoad) * B) &&
          (prevPe->load + obj->load <= M) && (prevPe->available))
        p = prevPe;

      procHeap.remove(p);
      p->load += (obj->load / p->speed);
      procHeap.push(p);

      if (p->id != obj->oldPE) {
        nmoves++;
        stats->to_proc[obj->id] = p->id;
        if ((_lb_args.debug() > 2) && (!concurrent || (CkMyPe() == cur_ld_balancer))) {
          CkPrintf("[%d] Migrating obj %d: PE %d -> PE %d (objLoad=%.6f, destPELoad=%.6f)\n",
                   CkMyPe(), obj->id, obj->oldPE, p->id, obj->load, p->load);
        }
      }
      if (p->load > maxLoad) {
        maxLoad = p->load;
        if (maxLoad > M) M = maxLoad;
      }
    }
  }
  // ----------------------------------------------

  if (concurrent) {

    sendSolution(maxLoad, nmoves);

#if __DEBUG_GREEDY_REFINE_
    CkCallback cb(CkReductionTarget(GreedyRefineCentralLB, receiveTotalTime), thisProxy[cur_ld_balancer]);
    contribute(sizeof(double), &strategyStartTime, CkReduction::sum_double, cb);
#endif
  } else if (_lb_args.debug() > 0) {
    double greedyRatio = 1.0;
    if (greedyMaxLoad > 0) greedyRatio = maxLoad / greedyMaxLoad;
    CkPrintf("CharmLB> %s: after lb (%s time), migrations=%d(%.2f%%), tolerance=%.3f, "
             "max load=%.4f (%.2fx greedy)\n",
             lbname, lbLoadDimName(deviceDim), nmoves,
             pobjs.empty() ? 0.0 : 100.0 * nmoves / double(pobjs.size()), A, maxLoad,
             greedyRatio);
  }
}

void GreedyRefineCentralLB::receiveTotalTime(double time)
{
  CkPrintf("Avg start time of GreedyRefineCentralLB strategy is %f\n", time / CkNumPes());
}

// decide which solution among all PEs is best and apply it
void GreedyRefineCentralLB::receiveSolutions(CkReductionMsg *msg)
{
  std::vector<GreedyRefineCentralLB::Solution> results(NUM_SOLUTIONS);

  int migrationsAllowed = totalObjs * migrationTolerance;
  if (_lb_args.debug() > 1)
    CkPrintf("GreedyRefineCentralLB: %d migrations allowed out of %d migratable objects\n",
             migrationsAllowed, totalObjs);
  // feasible solutions are those satistying user's migration constraint
  bool feasibleSolutions = false;
  float lowest_max_load = FLT_MAX;    // lowest max load of all solutions
  float lowest_max_load_f = FLT_MAX;  // lowest max load of feasible solution set
  float highest_max_load = 0;         // highest max load of all solutions
  int lowestMigrations = INT_MAX;     // lowest num migrations of all solutions
  const GreedyRefineCentralLB::Solution *bestSol = NULL; // best solution

  // This PE evacuated: its solution is applied whatever the others sent (a PE
  // that did not see evacuate-only set ran the search).
  if (evacuated) {
    delete msg;
    thisProxy[CkMyPe()].ApplyDecision();
    return;
  }

  // first pass. Will record solution with lowest migrations as the best, in case
  // there is no feasible solution
  CkReduction::setElement *current = (CkReduction::setElement*)msg->getData();  // Get the first element in the set
  int numSolutions = 0;
  for ( ; current && (numSolutions < NUM_SOLUTIONS); current = current->next()) {
    PUP::fromMem pd(&current->data);
    pd|results[numSolutions]; // store result
    if (results[numSolutions].migrations >= 0) {  // valid result
      const GreedyRefineCentralLB::Solution &r = results[numSolutions++];
      if ((r.migrations <= migrationsAllowed) && (r.max_load < lowest_max_load_f)) {
        lowest_max_load_f = r.max_load;
        feasibleSolutions = true;
      }

      if ((r.migrations < lowestMigrations) ||
        ((r.migrations == lowestMigrations) && (r.max_load < bestSol->max_load))) {
        lowestMigrations = r.migrations;
        bestSol = &r;
      }

      if (r.max_load < lowest_max_load) lowest_max_load = r.max_load;
      if (r.max_load > highest_max_load) highest_max_load = r.max_load;
    }
  }
  delete msg;  // the solutions are copied into results
  results.resize(numSolutions); // for cases where CkNumPes() < NUM_SOLUTIONS
  CkAssert(numSolutions > 0);

  if (_lb_args.debug() > 1) {
    // Every candidate, ordered by PE: the set reduction delivers them in any
    // order.
    std::vector<GreedyRefineCentralLB::Solution> byPe(results);
    std::sort(byPe.begin(), byPe.end(),
              [](const GreedyRefineCentralLB::Solution &a,
                 const GreedyRefineCentralLB::Solution &b) { return a.pe < b.pe; });
    for (const GreedyRefineCentralLB::Solution &r : byPe) {
      float A, B;
      getGreedyRefineParams(r.pe, A, B);
      CkPrintf("GreedyRefineCentralLB: candidate of PE %d (A=%g B=%g): %d migrations, max_load %f\n",
               r.pe, A, B, r.migrations, r.max_load);
    }
  }

  if (feasibleSolutions) {
    // second pass, get solution with low max load and migrations from feasible set
    int bestMigrations = INT_MAX;  // num migrations of best solution
    for (int i=0; i < results.size(); i++) {
      const GreedyRefineCentralLB::Solution &r = results[i];
      // Select if we find (fewer migrations and load within tolerance) or
      // (same as lowest migration and better load).  Since we know a feasible
      // solution exists and we only minimize here, we guarantee that we'll end
      // with a feasible solution.
      if ((r.migrations < bestMigrations && r.max_load <= lowest_max_load_f*LOAD_MIG_BAL) ||
          (r.migrations == bestMigrations && r.max_load < bestSol->max_load)) {
        bestMigrations = r.migrations;
        bestSol = &r;
      }
    }
  }
  // else: can't satisfy user migration constraint (for this lb step),
  // so just use solution with lowest num migrations

  if (_lb_args.debug() > 1) {
    CkPrintf("GreedyRefineCentralLB: Lowest max_load is %f, worst max_load is %f, lowest migrations=%d\n",
             lowest_max_load, highest_max_load, lowestMigrations);

    CkPrintf("GreedyRefineCentralLB: Got %d solutions at %f\nBest one is from PE %d with max_load=%f, migrations=%d\n",
             numSolutions, CkWallTimer(), bestSol->pe, bestSol->max_load, bestSol->migrations);
    float A, B;
    getGreedyRefineParams(bestSol->pe, A, B);
    CkPrintf("Best PE used params A=%f B=%f\n", A, B);
  }

  // notify PE that produced the best solution
  thisProxy[bestSol->pe].ApplyDecision();
}

#include "GreedyRefineCentralLB.def.h"

/*@}*/