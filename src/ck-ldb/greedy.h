#ifndef GREEDY_H
#define GREEDY_H

#include "TreeStrategyBase.h"
#include "pheap.h"

#include <algorithm>
#include <queue>
#include <vector>

namespace TreeStrategy
{
template <typename O, typename P, typename S>
class Greedy : public Strategy<O, P, S>
{
 public:
  void solve(std::vector<O>& objs, std::vector<P>& procs, S& solution, bool objsSorted)
  {
    if (!objsSorted) std::sort(objs.begin(), objs.end(), CmpLoadGreater<O>());
    std::priority_queue<P, std::vector<P>, CmpLoadGreater<P>> procHeap(
        CmpLoadGreater<P>(), procs);
    for (const auto& o : objs)
    {
      P p = procHeap.top();
      procHeap.pop();
      solution.assign(o, p);  // update solution (assumes solution updates processor load)
      procHeap.push(p);
    }
  }
};

template <typename O, typename P>
struct GreedySolution
{
  inline void assign(const O& o, P& p)
  {
    ptr(p)->assign(o);
    maxload = std::max(maxload, ptr(p)->getLoad());
  }
  float maxload = 0;
};

// NOTE: this will modify order of objects in 'objs' if objsSorted is false
template <typename O, typename P>
float calcGreedyMaxload(std::vector<O>& objs, std::vector<P>& procs, bool objsSorted)
{
  GreedySolution<O, P> greedy_sol;
  Greedy<O, P, GreedySolution<O, P>> greedy;
  greedy.solve(objs, procs, greedy_sol, objsSorted);
  // greedy will modify my copy of processors only if they are passed as pointers
  if (std::is_pointer<P>::value)
    for (auto& p : procs) ptr(p)->resetLoad();
  return greedy_sol.maxload;
}

template <typename O, typename P, typename S>
class GreedyRefine : public Strategy<O, P, S>
{
 public:
  GreedyRefine(json& config)
  {
    const auto& option = config.find("tolerance");
    if (option != config.end())
    {
      tolerance = *option;
    }
  }

  void solve(std::vector<O>& objs, std::vector<P>& procs, S& solution, bool objsSorted)
  {
    float M = calcGreedyMaxload(objs, procs, objsSorted);
    if (CkMyPe() == 0 && _lb_args.debug() > 0)
      CkPrintf("[%d] GreedyRefine: greedy maxload is %f, tolerance set to %f\n", CkMyPe(),
               M, tolerance);

    M *= tolerance;

    // need custom heap that allows removal of elements from any position
    ProcHeap<P> procHeap(procs);

    // Objects of equal load are placed in order of their old PE's load,
    // least loaded first, then by old PE and index: they stay where they
    // fit before a move can take the room. The order does not depend on the
    // order in which the PEs' statistics arrived.
    std::vector<float> oldPeLoad(CkNumPes(), 0.0f);
    for (const auto& q : procs) oldPeLoad[ptr(q)->id] = ptr(q)->getLoad();
    // An old PE outside procs is the heap's slot 0, a default processor (id -1,
    // speed[0] 1; TreeLB's loads have one dimension).
    for (const auto& o : objs)
      if (ptr(o)->oldPe >= 0 && ptr(o)->oldPe < CkNumPes())
        oldPeLoad[ptr(o)->oldPe] += procHeap.getProc(ptr(o)->oldPe).objLoad(ptr(o));
    auto peLoadOf = [&](int pe) {
      return (pe >= 0 && pe < CkNumPes()) ? oldPeLoad[pe] : 0.0f;
    };
    std::sort(objs.begin(), objs.end(), [&](const O& a, const O& b) {
      const float la = ptr(a)->getLoad(), lb = ptr(b)->getLoad();
      if (la != lb) return la > lb;
      const float pa = peLoadOf(ptr(a)->oldPe), pb = peLoadOf(ptr(b)->oldPe);
      if (pa != pb) return pa < pb;
      if (ptr(a)->oldPe != ptr(b)->oldPe) return ptr(a)->oldPe < ptr(b)->oldPe;
      return ptr(a)->id < ptr(b)->id;
    });

    P p;
    for (const auto& o : objs)
    {
      // TODO improve the case where the proc is not in my list of processors (because
      // it belongs to a foreing domain). procHeap API should return an error?
      P& oldPe = procHeap.getProc(ptr(o)->oldPe);
      if ((oldPe.id >= 0) && (oldPe.getLoad() + oldPe.objLoad(ptr(o)) <= M))
        p = oldPe;
      else
        p = procHeap.top();
      procHeap.remove(p);
      solution.assign(o, p);
      procHeap.push(p);
      M = std::max(M, ptr(p)->getLoad());
    }
  }

 private:
  float tolerance = 1;  // tolerance above greedy maxload (not average load!)
};

}  // namespace TreeStrategy

#endif /* GREEDY_H */
