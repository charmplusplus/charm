// Loads that the program sets or predicts: elements whose load the program
// sets (usesAutoMeasure = false, UserSetLBLoad), and the per-step hook
// CkMigratable::predictLBLoad.
//
// All elements start on PE 0 (Pe0Map). The first nm measure themselves and
// spin, in the entry method that calls AtSync, 10 ms per step (even indices)
// or 50 ms (odd indices); the next nu set their load to 10 ms in UserSetLBLoad
// and spin 60 ms per step. Main (on PE 0, not an array element) spins 40 ms
// before it starts each step after the first. Every element overrides
// predictLBLoad: it counts the calls and keeps the load it was given (for a
// model-loaded element, the value it set) and the time the runtime timed for
// the element (CkLocRec::getObjTime). With -predict, element 0 returns 100 s
// and the other measured elements 15 s; with -flat every measured element
// returns 15 s; otherwise, and for model-loaded elements, each returns the
// load it was given. With 4 elements per PE a greedy balancer then places
// element 0 alone under -predict, and so does GreedyRefineCentralLB, since
// 100 + 15 is above its target, 1.1 x 100; under -flat it shares its PE. The
// returned loads exceed by far any background a PE can measure in a step of
// this test, so these placements do not depend on measured time.
//
// No check passes or fails on how long something took. The checks that read
// measured times compare two intervals of the wall clock on one PE, one of
// which contains the other, so they hold at any machine load: preemption
// lengthens the timed interval as much as the spin inside it. After every
// step the test checks:
//   - each element's hook ran exactly once in the step, and a model-loaded
//     element's was given the 10 ms it set;
//   - the measured load each measured element was given is at least the time
//     it spun in the step: the spin runs inside the entry method that called
//     AtSync (with -charge, also inside the ObjectStart/ObjectStop span), and
//     the runtime times that whole entry method, so the hook must be called
//     after the entry method ended and was billed. A smaller value means that
//     the runtime lost part of the element's time;
//   - the time the runtime timed for each model-loaded element is at least
//     its 60 ms spin, so its entry methods are timed as object time;
//   - -expect alone: element 0 is the only measured element on its PE;
//     -expect stay0: element 0 is still on PE 0 (DistributedLB moves the
//     smallest objects off an overloaded PE, and element 0 is the largest);
//     -expect shared: element 0 shares its PE (the control for -flat: only
//     element 0's returned load differs from the -predict lines);
//   - with -probe, under ModelLoadProbeLB, a CentralLB defined here that
//     records what it receives and moves nothing: each model-loaded
//     element's load is the 10 ms it set, each measured element's load is
//     its hook's return value, and, from the second step on, PE 0's
//     background plus the times the runtime timed for the elements read on
//     PE 0 is at most PE 0's busy time (total minus idle), so the elements'
//     time is not also in the background, and the background is at least
//     half of Main's 40 ms spin, which is neither object nor idle time, so it
//     is still computed. The first step's background is not checked: the
//     PE's idle time in the first interval can include time before the
//     statistics were switched on.
// With -meta the program runs -steps iterations under +MetaLB, which picks the
// steps: in each iteration every element's hook ran once (a step) or never,
// the checks above apply to the iterations with a step, and there must be one.
// MetaBalancer decides from measured loads, but until the first step every
// element is on PE 0 and the other PEs have no object load, so the imbalance it
// sees comes from the placement, not from how long the spins took.
// With -negative element 0's hook returns -1, which must abort. With -charge
// each 50 ms element, after its spin, has a group entry method on its PE
// (Charger) spin 30 ms more and charge it to the element with
// LBManager::ObjectStart/ObjectStop, and calls AtSync from a later entry
// method; its spin then counts the charge too. With -send every hook
// sends a message to the next element (under +LBCommOn a new record in the
// PE's communication table while the statistics are built). With -misuse
// destroy element 1's hook destroys element 1, which must abort.
//
// Options: -nm <measured elements> (default 4 per PE), -nu <model-loaded
// elements> (default 0), -steps <steps> (default 2), -predict, -flat,
// -negative, -meta, -probe, -charge, -send, -misuse destroy, -expect
// alone|stay0|shared|none (default none).
#include "CentralLB.h"
#include "model_load.decl.h"
#include "cklocrec.h"

#include <cmath>
#include <cstring>
#include <map>
#include <string>
#include <vector>

CProxy_Main mainProxy;
CProxy_Charger chargerProxy;

static const double kLightSpin = 0.010;
static const double kHeavySpin = 0.050;
static const double kModelSpin = 0.060;
static const double kChargeSpin = 0.030;
static const double kMainSpin = 0.040;
static const double kModelLoad = 0.010;
static const double kPredict0 = 100.0;
static const double kPredictOther = 15.0;
// Rounding in sums and differences of CkWallTimer values, in seconds.
static const double kClockEps = 1e-6;

// What ModelLoadProbeLB received at each step, on PE 0.
struct ProbeStep {
  double bg0;                          // PE 0's background
  double busy0;                        // PE 0's total time minus its idle time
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
    p.busy0 = stats->procs[0].total_walltime - stats->procs[0].idletime;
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

// What an element reports after each step (iteration, under -meta).
enum { kIdx, kPe, kSpin, kCalls, kMeasured, kTimed, kReadPe, kIdHi, kIdLo, kFields };

class Main : public CBase_Main {
  CProxy_Elem arr;
  int nm = -1, nu = 0, steps = 2, s = 0, lbSteps = 0;
  bool predict = false, flat = false, negative = false, meta = false, probe = false;
  bool charge = false;
  bool send = false, destroy = false;
  std::string expect = "none";

 public:
  Main(CkArgMsg* m) {
    for (int i = 1; i < m->argc; i++) {
      if (strcmp(m->argv[i], "-nm") == 0 && i + 1 < m->argc)
        nm = atoi(m->argv[++i]);
      else if (strcmp(m->argv[i], "-nu") == 0 && i + 1 < m->argc)
        nu = atoi(m->argv[++i]);
      else if (strcmp(m->argv[i], "-steps") == 0 && i + 1 < m->argc)
        steps = atoi(m->argv[++i]);
      else if (strcmp(m->argv[i], "-expect") == 0 && i + 1 < m->argc)
        expect = m->argv[++i];
      else if (strcmp(m->argv[i], "-predict") == 0)
        predict = true;
      else if (strcmp(m->argv[i], "-flat") == 0)
        predict = flat = true;
      else if (strcmp(m->argv[i], "-negative") == 0)
        predict = negative = true;
      else if (strcmp(m->argv[i], "-meta") == 0)
        meta = true;
      else if (strcmp(m->argv[i], "-probe") == 0)
        probe = true;
      else if (strcmp(m->argv[i], "-charge") == 0)
        charge = true;
      else if (strcmp(m->argv[i], "-send") == 0)
        send = true;
      else if (strcmp(m->argv[i], "-misuse") == 0 && i + 1 < m->argc &&
               strcmp(m->argv[i + 1], "destroy") == 0)
        destroy = true, i++;
      else
        CkAbort("model_load: unknown argument %s", m->argv[i]);
    }
    delete m;
    if (nm < 0) nm = 4 * CkNumPes();
    if (CkNumPes() < 2) CkAbort("model_load: needs 2 PEs or more (CentralLB skips 1 PE)");
    if (nm < 2 || nu < 0 || steps < 2) CkAbort("model_load: needs -nm 2+, -nu 0+, -steps 2+");
    if (expect != "none" && expect != "alone" && expect != "stay0" && expect != "shared")
      CkAbort("model_load: unknown -expect %s", expect.c_str());
    mainProxy = thisProxy;
    CkArrayOptions opts(nm + nu);
    opts.setMap(CProxy_Pe0Map::ckNew());
    arr = CProxy_Elem::ckNew(nm, nm + nu, predict, flat, negative, charge, send, destroy, opts);
    chargerProxy = CProxy_Charger::ckNew(arr);
    arr.step(0);
  }

  void stepDone(int n, double* r) {
    const int ne = nm + nu;
    if (n != kFields * ne) CkAbort("model_load: %d values from %d elements", n, ne);
    std::vector<const double*> e(ne, nullptr);
    for (int k = 0; k < ne; k++) e[(int)r[kFields * k + kIdx]] = r + kFields * k;

    // Under MetaBalancer an iteration has a step for every element or none.
    const int calls = (int)e[0][kCalls];
    for (int i = 0; i < ne; i++)
      if ((int)e[i][kCalls] != (meta ? calls : 1) || calls > 1)
        CkAbort("model_load: iteration %d: element %d's hook ran %d times (element 0's: %d)", s,
                i, (int)e[i][kCalls], calls);
    if (calls == 1)
      for (int i = nm; i < ne; i++)
        if (fabs(e[i][kMeasured] - kModelLoad) > 1e-9)
          CkAbort("model_load: iteration %d: model-loaded element %d's hook was given %.6f s, "
                  "not the %.6f s it set",
                  s, i, e[i][kMeasured], kModelLoad);
    if (calls == 1) checkStep(e);

    if (++s < steps) {
      spin(kMainSpin);  // background on PE 0 in the next step's interval
      arr.step(s);
      return;
    }
    if (meta && lbSteps == 0) CkAbort("model_load: MetaBalancer started no step in %d iterations", steps);
    CkPrintf("model_load: %d iterations, %d steps passed\n", steps, lbSteps);
    CkExit();
  }

  void checkStep(const std::vector<const double*>& e) {
    const int ne = nm + nu;
    // The spin is a CkWallTimer interval inside the interval the runtime
    // timed for the element on the same PE, so the measured load is at least
    // the spin at any machine load (see the header).
    for (int i = 0; i < nm; i++)
      if (!(e[i][kMeasured] >= e[i][kSpin] - kClockEps))
        CkAbort("model_load: step %d: element %d's measured load %.6f s is below the %.6f s "
                "it spun in the entry methods timed for it: the runtime lost part of its time",
                lbSteps, i, e[i][kMeasured], e[i][kSpin]);
    for (int i = nm; i < ne; i++)
      if (!(e[i][kTimed] >= e[i][kSpin] - kClockEps))
        CkAbort("model_load: step %d: the runtime timed %.6f s for model-loaded element %d, "
                "below the %.6f s it spun: its entry methods are not timed as object time",
                lbSteps, e[i][kTimed], i, e[i][kSpin]);

    // Measured elements only: GreedyRefineCentralLB may keep a model-loaded
    // element (10 ms) where element 0 stays, within its tolerance.
    const int pe0 = (int)e[0][kPe];
    int sharing = 0;
    for (int i = 1; i < nm; i++)
      if ((int)e[i][kPe] == pe0) sharing++;
    if (expect == "alone" && sharing > 0)
      CkAbort("model_load: step %d: element 0 shares PE %d with %d measured elements", lbSteps, pe0,
              sharing);
    if (expect == "stay0" && pe0 != 0)
      CkAbort("model_load: step %d: element 0 moved to PE %d", lbSteps, pe0);
    if (expect == "shared" && sharing == 0)
      CkAbort("model_load: step %d: element 0 is alone on PE %d", lbSteps, pe0);

    if (probe) checkProbe(e);
    CkPrintf("model_load: step %d: element 0 on PE %d with %d measured others\n", lbSteps, pe0,
             sharing);
    lbSteps++;
  }

  void checkProbe(const std::vector<const double*>& e) {
    if ((int)g_probe.size() != lbSteps + 1)
      CkAbort("model_load: step %d: the balancer ran %d times", lbSteps, (int)g_probe.size());
    const ProbeStep& p = g_probe[lbSteps];
    // The times the runtime timed for the elements read on PE 0 are part of
    // PE 0's object time, which GetTime subtracts from its busy time to give
    // the background.
    double timed0 = 0;
    for (int i = 0; i < (int)e.size(); i++)
      if ((int)e[i][kReadPe] == 0) timed0 += e[i][kTimed];
    CkPrintf("model_load: step %d: PE 0 background %.4f s\n", lbSteps, p.bg0);
    if (lbSteps > 0 && p.bg0 + timed0 > p.busy0 + kClockEps)
      CkAbort("model_load: step %d: PE 0's background %.6f s plus its elements' timed %.6f s "
              "exceed its busy time %.6f s: the background includes object time",
              lbSteps, p.bg0, timed0, p.busy0);
    if (lbSteps > 0 && p.bg0 < 0.5 * kMainSpin)
      CkAbort("model_load: step %d: PE 0's background %.4f s lacks Main's %.3f s spin", lbSteps,
              p.bg0, kMainSpin);
    for (int i = 0; i < (int)e.size(); i++) {
      const CmiUInt8 id = ((CmiUInt8)e[i][kIdHi] << 32) | (CmiUInt8)e[i][kIdLo];
      auto it = p.load.find(id);
      const double l = it == p.load.end() ? -1.0 : it->second;
      const double want = i >= nm ? kModelLoad
                          : !predict ? e[i][kMeasured]
                          : i == 0   ? kPredict0
                                     : kPredictOther;
      if (fabs(l - want) > 1e-6 * (1 + want))
        CkAbort("model_load: step %d: the balancer received %.6f s for element %d, not %.6f s",
                lbSteps, l, i, want);
    }
  }
};

class Elem : public CBase_Elem {
  bool model = false, predict = false, flat = false, negative = false, charge = false;
  bool send = false, destroy = false;
  int n = 0;
  double spun = 0.0, measured = -1.0, timed = -1.0;
  int calls = 0, readPe = -1;

 public:
  Elem(int nm, int n_, bool predict_, bool flat_, bool negative_, bool charge_, bool send_,
       bool destroy_)
      : predict(predict_), flat(flat_), negative(negative_), charge(charge_), send(send_),
        destroy(destroy_), n(n_) {
    usesAtSync = true;
    model = thisIndex >= nm;
    if (model) usesAutoMeasure = false;
  }
  Elem(CkMigrateMessage* m) : CBase_Elem(m) {}
  void pup(PUP::er& p) override {
    p | model;
    p | predict;
    p | flat;
    p | negative;
    p | charge;
    p | send;
    p | destroy;
    p | n;
    p | spun;
    p | measured;
    p | timed;
    p | calls;
    p | readPe;
  }
  void UserSetLBLoad() override { setObjTime(kModelLoad); }
  double predictLBLoad(double measuredLoad) override {
    calls++;
    measured = measuredLoad;
    timed = getCkLocRec()->getObjTime();  // the runtime's timing, also for a model-loaded one
    readPe = CkMyPe();
    if (send) thisProxy[(thisIndex + 1) % n].note();
    if (destroy && thisIndex == 1) ckDestroy();
    if (!predict || model) return measuredLoad;
    if (thisIndex == 0) return negative ? -1.0 : flat ? kPredictOther : kPredict0;
    return kPredictOther;
  }
  void step(int s) {
    spun = model ? kModelSpin : thisIndex % 2 ? kHeavySpin : kLightSpin;
    spin(spun);
    if (charge && !model && thisIndex % 2) {
      spun += kChargeSpin;
      chargerProxy[CkMyPe()].charge(thisIndex, kChargeSpin);
    } else
      AtSync();
  }
  void atSync() { AtSync(); }
  void note() {}
  void ResumeFromSync() override {
    const CmiUInt8 id = thisProxy.ckLocMgr()->lbObjID(CkMigratable::ckGetID());
    double r[kFields];
    r[kIdx] = thisIndex;
    r[kPe] = CkMyPe();
    r[kSpin] = spun;
    r[kCalls] = calls;
    r[kMeasured] = measured;
    r[kTimed] = timed;
    r[kReadPe] = readPe;
    r[kIdHi] = (double)(id >> 32);
    r[kIdLo] = (double)(id & 0xffffffffu);
    calls = 0;
    contribute(sizeof(r), r, CkReduction::concat,
               CkCallback(CkReductionTarget(Main, stepDone), mainProxy));
  }
};

class Charger : public CBase_Charger {
  CProxy_Elem arr;

 public:
  Charger(CProxy_Elem arr_) : arr(arr_) {}
  void charge(int idx, double secs) {
    Elem* e = arr[idx].ckLocal();
    if (e == nullptr) CkAbort("model_load: element %d is not on PE %d", idx, CkMyPe());
    const LDObjHandle& h = e->getCkLocRec()->getLdHandle();
    LBManagerObj()->ObjectStart(h);
    spin(secs);
    LBManagerObj()->ObjectStop(h);
    arr[idx].atSync();
  }
};

#include "model_load.def.h"
