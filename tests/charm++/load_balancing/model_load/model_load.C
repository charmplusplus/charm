// Background load of elements whose load the program sets (usesAutoMeasure =
// false, UserSetLBLoad).
//
// All elements start on PE 0 (Pe0Map). The first nm measure themselves and
// spin 10 ms per step; the next nu set their load to 10 ms in UserSetLBLoad
// and spin 60 ms per step. Each step every element spins in the entry method
// that calls AtSync, and Main (on PE 0, not an array element) spins 40 ms
// before it starts the next step. Under ModelLoadProbeLB, a CentralLB defined
// here that records what it receives and moves nothing, the test checks, for
// every step after the first:
//   - PE 0's background (bg_walltime) is below 40 ms plus half of the nu x
//     60 ms the model-loaded elements spun (plus 30 ms when nu is 0): their
//     time is object time, not background;
//   - PE 0's background is at least half of Main's 40 ms: it is still computed
//     from the measured times;
//   - each model-loaded element's load is the 10 ms it set, also under
//     +LBAsync, where measured loads are scaled;
//   - each measured element's load is at least 0.3 x its spin, and their sum
//     is at least 0.9 x the sum of their spins.
// The first step is not checked: the PE's idle time in the first interval can
// include time before the statistics were switched on.
//
// Options: -nm <measured elements> (default 4), -nu <model-loaded elements>
// (default 4), -steps <steps> (default 3).
#include "CentralLB.h"
#include "model_load.decl.h"

#include <cmath>
#include <cstring>
#include <map>
#include <vector>

CProxy_Main mainProxy;

static const double kMeasuredSpin = 0.010;
static const double kModelSpin = 0.060;
static const double kModelLoad = 0.010;
static const double kMainSpin = 0.040;

// What ModelLoadProbeLB received at each step, on PE 0.
struct ProbeStep {
  double bg0;                          // PE 0's background
  std::map<CmiUInt8, double> load;     // by LB object id
};
static std::vector<ProbeStep> g_probe;

class ModelLoadProbeLB : public CBase_ModelLoadProbeLB {
 public:
  ModelLoadProbeLB(const CkLBOptions& opt) : CBase_ModelLoadProbeLB(opt) {
    lbname = "ModelLoadProbeLB";
  }
  ModelLoadProbeLB(CkMigrateMessage* m) : CBase_ModelLoadProbeLB(m) {}
  void work(LDStats* stats) override {
    ProbeStep p;
    p.bg0 = stats->procs[0].bg_walltime;
    for (const LDObjData& o : stats->objData) p.load[o.objID()] = o.wallTime;
    g_probe.push_back(p);
  }
};

static void registerProbeLB() {
  LBRegisterBalancer<ModelLoadProbeLB>("ModelLoadProbeLB",
                                       "test balancer of model_load: records, moves nothing");
}

class Pe0Map : public CkArrayMap {
 public:
  Pe0Map() {}
  Pe0Map(CkMigrateMessage* m) : CkArrayMap(m) {}
  int procNum(int, const CkArrayIndex&) override { return 0; }
};

static void spin(double s) {
  const double end = CkWallTimer() + s;
  while (CkWallTimer() < end) {
  }
}

class Main : public CBase_Main {
  CProxy_Elem arr;
  int nm = 4, nu = 4, steps = 3, s = 0;

 public:
  Main(CkArgMsg* m) {
    for (int i = 1; i < m->argc; i++) {
      if (strcmp(m->argv[i], "-nm") == 0 && i + 1 < m->argc)
        nm = atoi(m->argv[++i]);
      else if (strcmp(m->argv[i], "-nu") == 0 && i + 1 < m->argc)
        nu = atoi(m->argv[++i]);
      else if (strcmp(m->argv[i], "-steps") == 0 && i + 1 < m->argc)
        steps = atoi(m->argv[++i]);
      else
        CkAbort("model_load: unknown argument %s", m->argv[i]);
    }
    delete m;
    if (CkNumPes() < 2) CkAbort("model_load: needs 2 PEs or more (CentralLB skips 1 PE)");
    if (nm < 1 || nu < 0 || steps < 2) CkAbort("model_load: needs -nm 1+, -nu 0+, -steps 2+");
    mainProxy = thisProxy;
    CkArrayOptions opts(nm + nu);
    opts.setMap(CProxy_Pe0Map::ckNew());
    arr = CProxy_Elem::ckNew(nm, opts);
    arr.step(0);
  }

  // r: per element, its index, its spin in the step and its LB object id in
  // two 32-bit halves.
  void stepDone(int n, double* r) {
    if (n != 4 * (nm + nu)) CkAbort("model_load: %d values from %d elements", n, nm + nu);
    if ((int)g_probe.size() != s + 1)
      CkAbort("model_load: step %d: the balancer ran %d times", s, (int)g_probe.size());
    const ProbeStep& p = g_probe[s];
    std::vector<double> spun(nm + nu, -1.0), load(nm + nu, -1.0);
    for (int k = 0; k < nm + nu; k++) {
      const double* e = r + 4 * k;
      const int i = (int)e[0];
      spun[i] = e[1];
      const CmiUInt8 id = ((CmiUInt8)e[2] << 32) | (CmiUInt8)e[3];
      auto it = p.load.find(id);
      if (it != p.load.end()) load[i] = it->second;
    }
    CkPrintf("model_load: step %d: PE 0 background %.4f s\n", s, p.bg0);
    if (s > 0) {
      if (p.bg0 >= kMainSpin + 0.5 * (nu > 0 ? nu : 1) * kModelSpin)
        CkAbort("model_load: step %d: PE 0's background %.4f s includes the %d model-loaded "
                "elements' %.3f s",
                s, p.bg0, nu, nu * kModelSpin);
      if (p.bg0 < 0.5 * kMainSpin)
        CkAbort("model_load: step %d: PE 0's background %.4f s lacks Main's %.3f s spin", s,
                p.bg0, kMainSpin);
      double measuredSum = 0, spunSum = 0;
      for (int i = 0; i < nm + nu; i++) {
        const double l = load[i];
        if (i >= nm && fabs(l - kModelLoad) > 1e-6)
          CkAbort("model_load: step %d: element %d's load is %.4f s, not the %.4f s it set", s,
                  i, l, kModelLoad);
        if (i < nm && !(l >= 0.3 * spun[i]))
          CkAbort("model_load: step %d: element %d's load %.4f s is below 0.3 x its spin %.4f s",
                  s, i, l, spun[i]);
        if (i < nm) measuredSum += l, spunSum += spun[i];
      }
      // A sum, so that one entry timed short cannot fail it: CkWallTimer
      // follows CLOCK_REALTIME, which the system can set back.
      if (measuredSum < 0.9 * spunSum)
        CkAbort("model_load: step %d: the measured loads sum to %.4f s, below 0.9 x the %.4f s "
                "the elements spun",
                s, measuredSum, spunSum);
    }
    if (++s < steps) {
      spin(kMainSpin);  // background on PE 0 in the next step's interval
      arr.step(s);
    }
    else {
      CkPrintf("model_load: %d steps passed\n", steps);
      CkExit();
    }
  }
};

class Elem : public CBase_Elem {
  bool model = false;
  double spun = 0.0;

 public:
  Elem(int nm) {
    usesAtSync = true;
    model = thisIndex >= nm;
    if (model) usesAutoMeasure = false;
  }
  Elem(CkMigrateMessage* m) : CBase_Elem(m) {}
  void pup(PUP::er& p) override {
    p | model;
    p | spun;
  }
  void UserSetLBLoad() override { setObjTime(kModelLoad); }
  void step(int s) {
    spun = model ? kModelSpin : kMeasuredSpin;
    spin(spun);
    AtSync();
  }
  void ResumeFromSync() override {
    const CmiUInt8 id = thisProxy.ckLocMgr()->lbObjID(CkMigratable::ckGetID());
    double r[4] = {(double)thisIndex, spun, (double)(id >> 32), (double)(id & 0xffffffffu)};
    contribute(sizeof(r), r, CkReduction::concat,
               CkCallback(CkReductionTarget(Main, stepDone), mainProxy));
  }
};

#include "model_load.def.h"
