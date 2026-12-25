#ifndef DIFFUSION_PASSES_H
#define DIFFUSION_PASSES_H

// DiffusionLB's passes (+LBDiffusionPasses N): after each pass of rounds and
// selection on the plan, whether the step stops and whether the pass is
// undone. Standard library only, so that a simulator can link it
// (doc/internals/diffusion-lb.md, "Passes").

// A pass after the first is worse than the one before it unless it lowers the
// largest process load by at least this fraction of it.
inline double diffusionPassMinGain() { return 0.001; }

// A pass after the first that raises the cut must lower the largest process
// load by at least this fraction of it.
inline double diffusionPassCutGain() { return 0.005; }

// The plan after a pass, over every process; for pass 0, the start of the step.
struct DiffusionPassStats
{
  double maxLoad = 0.0;  // the largest process load
  double cut = 0.0;      // bytes between objects on different processes
  double moved = 0.0;    // objects handed to another process in the pass
};

struct DiffusionPassVerdict
{
  bool stop = false;
  bool undo = false;      // the pass is undone: the step keeps the pass before it
  int keep = 0;           // the pass the step keeps, once it stops
  const char* rule = "";  // the rule that stopped it
};

// Whether a step with the largest process load maxLoad, the mean process load
// mean and the floor minImbalance runs any pass: the rounds' own test for a
// process that sends (diffusionRoundFlows).
inline bool diffusionPassesNeeded(double maxLoad, double mean, double minImbalance)
{
  return mean > 0.0 && maxLoad > mean * (1.0 + minImbalance);
}

// The verdict after pass `pass` (>= 1), from the plan before it (prev) and
// after it (cur), with at most cap passes and the target load (the mean times
// one plus the floor). The rules, in order:
//   nomove  the pass moved nothing;
//   worse   (pass >= 2) the largest load fell by less than
//           diffusionPassMinGain() of it;
//   target  the largest load is at or below the target;
//   cut     (pass >= 2) the cut rose and the largest load fell by less than
//           diffusionPassCutGain() of it;
//   limit   pass reached cap.
// A pass that reaches the target is kept, whatever it did to the cut.
// A worse pass, or one that raises the cut for too little, is undone and the
// step keeps the pass before it. Pass 1 is never undone, so the passes kept
// after it lower the largest load each time, and the step never ends above
// pass 1.
inline DiffusionPassVerdict diffusionPassVerdict(const DiffusionPassStats& prev,
                                                 const DiffusionPassStats& cur, int pass, int cap,
                                                 double target)
{
  DiffusionPassVerdict v;
  if (pass < 1) return v;
  if (cur.moved <= 0.0)
  {
    v.stop = true;
    v.rule = "nomove";
  }
  else if (pass >= 2 && cur.maxLoad >= prev.maxLoad * (1.0 - diffusionPassMinGain()))
  {
    v.stop = true;
    v.undo = true;
    v.rule = "worse";
  }
  else if (cur.maxLoad <= target)
  {
    v.stop = true;
    v.rule = "target";
  }
  else if (pass >= 2 && cur.cut > prev.cut &&
           prev.maxLoad - cur.maxLoad < diffusionPassCutGain() * prev.maxLoad)
  {
    v.stop = true;
    v.undo = true;
    v.rule = "cut";
  }
  else if (pass >= cap)
  {
    v.stop = true;
    v.rule = "limit";
  }
  if (v.stop) v.keep = v.undo ? pass - 1 : pass;
  return v;
}

#endif
