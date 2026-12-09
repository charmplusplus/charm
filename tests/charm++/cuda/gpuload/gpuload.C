// tests/charm++/cuda/gpuload: the per-object device time the load balancers
// read (LDObjData::gpuTime), measured by hapi with CUPTI (CUDA) or
// rocprofiler-sdk (HIP).
//
// Element i of a 1D array runs -steps kernels per round, each spinning for
// (i+1) * -unit milliseconds on its own stream, and waits for each one. Each
// launch and wait holds a process-wide lock, so the kernels of one process
// never overlap on a GPU, and each kernel is timed with events around it. Run
// with +balancer GpuLoadLB and at least two PEs (CentralLB skips the step on
// one): at each load-balancing step that balancer copies
// every object's gpuTime out of the LB statistics; after the step every
// element reports its event time to the main chare, which checks, per round:
//   - every measured gpuTime is > 0 and gpuTime increases with the index;
//   - per GPU, the gpuTime sum is within -tol of the event-time sum, which is
//     the GPU's busy time since its kernels do not overlap (a GPU used by two
//     processes is refused: their kernels could overlap);
//   - element -declare calls setObjGPUTime(DECLARED) each round and keeps
//     exactly that value, although its kernels are measured too.
// -unmeasured expects every measured gpuTime to be 0 instead: the result with
// the measurement off (CHARM_LB_GPU_MEASURE=0) or not built, where the checks
// above fail.
//
// -rate N runs N empty entry methods per element (each sends the next to
// itself) instead and prints the rate, to compare tracing on with tracing off
// (CHARM_LB_GPU_MEASURE=0); -ratekernel 1 launches one short kernel in each.

#include "gpuload.decl.h"
#include "GpuLoadLB.h"
#include "hapi.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <vector>

float gpuloadSpin(hapiStream_t stream, hapiEvent_t start, hapiEvent_t stop, double ns);
void gpuloadLaunch(hapiStream_t stream, double ns);
void gpuloadSync(hapiStream_t stream);

/* readonly */ CProxy_Main mainProxy;
/* readonly */ int numElements;
/* readonly */ int numSteps;
/* readonly */ int numRounds;
/* readonly */ double unitMs;
/* readonly */ int declareIndex;
/* readonly */ double tolerance;
/* readonly */ int expectUnmeasured;
/* readonly */ int rateIters;
/* readonly */ int rateKernel;

// The load element -declare declares, in seconds: unrelated to its kernels.
static const double DECLARED = 0.0123;

// Serializes the kernels of this process (see the top of the file).
static std::mutex launchLock;

struct Report {
  int index;
  CmiUInt8 objId;
  double deviceSeconds;
  int pe, process, host;
  std::string busId;
};

class Main : public CBase_Main {
  CProxy_Worker workers;
  int round = 0;
  std::vector<Report> reports;
  double rateStart = 0.0;

public:
  Main(CkArgMsg* m) {
    mainProxy = thisProxy;
    numElements = 8;
    numSteps = 3;
    numRounds = 2;
    unitMs = 1.0;
    declareIndex = 1;
    tolerance = 0.10;
    expectUnmeasured = 0;
    rateIters = 0;
    rateKernel = 0;
    for (int i = 1; i < m->argc; i++) {
      const char* a = m->argv[i];
      const bool more = i + 1 < m->argc;
      if (!strcmp(a, "-n") && more) numElements = atoi(m->argv[++i]);
      else if (!strcmp(a, "-steps") && more) numSteps = atoi(m->argv[++i]);
      else if (!strcmp(a, "-rounds") && more) numRounds = atoi(m->argv[++i]);
      else if (!strcmp(a, "-unit") && more) unitMs = atof(m->argv[++i]);
      else if (!strcmp(a, "-declare") && more) declareIndex = atoi(m->argv[++i]);
      else if (!strcmp(a, "-tol") && more) tolerance = atof(m->argv[++i]);
      else if (!strcmp(a, "-unmeasured")) expectUnmeasured = 1;
      else if (!strcmp(a, "-rate") && more) rateIters = atoi(m->argv[++i]);
      else if (!strcmp(a, "-ratekernel") && more) rateKernel = atoi(m->argv[++i]);
      else CkAbort("gpuload: unknown argument %s", a);
    }
    delete m;
    if (numElements < 2 || numSteps < 1 || numRounds < 1 || unitMs <= 0.0)
      CkAbort("gpuload: needs -n >= 2, -steps >= 1, -rounds >= 1, -unit > 0");
    if (declareIndex >= numElements) declareIndex = -1;
    if (rateIters == 0 && CkNumPes() < 2)
      CkAbort("gpuload: run with +pe 2 or more: a central balancer skips its step on one PE");

    const char* why = nullptr;
    const bool measured = hapiCuptiAvailable(&why);
    CkPrintf("gpuload: %d elements on %d PEs, %d rounds of %d kernels of (index+1) x %.3f ms; "
             "declared element %d; device time measured: %s%s%s\n",
             numElements, CkNumPes(), numRounds, numSteps, unitMs, declareIndex,
             measured ? "yes" : "no", measured ? "" : " -- ", measured ? "" : why);
    workers = CProxy_Worker::ckNew(numElements);
  }

  // Every element is constructed.
  void ready() {
    if (rateIters > 0) {
      rateStart = CkWallTimer();
      workers.rateBegin();
    } else {
      workers.run();
    }
  }

  void rateDone() {
    const double dt = CkWallTimer() - rateStart;
    const char* why = nullptr;
    const bool tracing = hapiCuptiAvailable(&why);
    CkPrintf("gpuload rate: %d entry methods per element%s, %.3f s, %.0f entry methods per "
             "second per PE (device-time tracing %s)\n",
             rateIters, rateKernel ? " with a kernel launch in each" : "", dt,
             (double)numElements * rateIters / dt / CkNumPes(), tracing ? "on" : "off");
    CkExit();
  }

  void report(int r, int index, CmiUInt8 objId, double deviceSeconds, int pe, int process,
              int host, int n, char* busId) {
    if (r != round) CkAbort("gpuload: report for round %d during round %d", r, round);
    reports.push_back({index, objId, deviceSeconds, pe, process, host, std::string(busId)});
    if ((int)reports.size() < numElements) return;
    check();
    reports.clear();
    if (++round < numRounds)
      workers.run();
    else {
      CkPrintf("gpuload: PASS (%d rounds)\n", numRounds);
      CkExit();
    }
  }

private:
  void check() {
    const GpuLoadObserved& obs = gpuLoadObserved();
    if (obs.steps != round + 1)
      CkAbort("gpuload: FAIL round %d: the test balancer ran %d steps", round, obs.steps);
    if ((int)obs.gpuTime.size() != numElements)
      CkAbort("gpuload: FAIL round %d: the LB statistics hold %zu objects, expected %d", round,
              obs.gpuTime.size(), numElements);

    std::vector<const Report*> byIndex(numElements, nullptr);
    for (const Report& rep : reports) byIndex[rep.index] = &rep;

    // GPU (host and PCI bus id) -> the processes using it, and its sums over
    // the measured elements.
    std::map<std::pair<int, std::string>, std::set<int>> gpuProcesses;
    std::map<std::pair<int, std::string>, std::pair<double, double>> gpuSums;
    int failures = 0;
    double prev = -1.0;
    CkPrintf("gpuload: round %d\n  index  pe  gpu           device time (s)  gpuTime (s)  ratio\n",
             round);
    for (int i = 0; i < numElements; i++) {
      const Report* rep = byIndex[i];
      auto found = obs.gpuTime.find(rep->objId);
      if (found == obs.gpuTime.end())
        CkAbort("gpuload: FAIL round %d: element %d (LB id %llu) is not in the LB statistics",
                round, i, (unsigned long long)rep->objId);
      const double g = found->second;
      const double d = rep->deviceSeconds;
      CkPrintf("  %5d %3d  %-12s  %15.6f  %11.6f  %5.3f%s\n", i, rep->pe, rep->busId.c_str(), d,
               g, d > 0.0 ? g / d : 0.0, i == declareIndex ? "  (declared)" : "");
      const auto gpu = std::make_pair(rep->host, rep->busId);
      gpuProcesses[gpu].insert(rep->process);

      if (i == declareIndex) {
        if (std::fabs(g - DECLARED) > 1e-9 * DECLARED) {
          CkPrintf("gpuload: FAIL: element %d declared %.6f s and reads %.9f s\n", i, DECLARED, g);
          failures++;
        }
        continue;
      }
      if (expectUnmeasured) {
        if (g != 0.0) {
          CkPrintf("gpuload: FAIL: element %d reads %.6f s with the measurement off\n", i, g);
          failures++;
        }
        continue;
      }
      if (!(g > 0.0)) {
        CkPrintf("gpuload: FAIL: element %d reads gpuTime %.6f s\n", i, g);
        failures++;
      }
      if (!(g > prev)) {
        CkPrintf("gpuload: FAIL: element %d reads %.6f s, not more than the previous element's "
                 "%.6f s\n", i, g, prev);
        failures++;
      }
      prev = g;
      gpuSums[gpu].first += d;
      gpuSums[gpu].second += g;
    }
    for (const auto& kv : gpuProcesses) {
      if (kv.second.size() > 1)
        CkAbort("gpuload: GPU %s on host %d is used by %zu processes, whose kernels can "
                "overlap: run one process per GPU", kv.first.second.c_str(), kv.first.first,
                kv.second.size());
    }
    for (const auto& kv : gpuSums) {
      const double busy = kv.second.first, attributed = kv.second.second;
      CkPrintf("  gpu %s on host %d: busy %.6f s, attributed %.6f s\n", kv.first.second.c_str(),
               kv.first.first, busy, attributed);
      if (std::fabs(attributed - busy) > tolerance * busy) {
        CkPrintf("gpuload: FAIL: GPU %s: attributed %.6f s differs from its busy time %.6f s by "
                 "more than %.0f%%\n", kv.first.second.c_str(), attributed, busy, 100 * tolerance);
        failures++;
      }
    }
    if (failures > 0) CkAbort("gpuload: FAIL round %d: %d checks failed", round, failures);
    CkPrintf("gpuload: round %d passed\n", round);
  }
};

class Worker : public CBase_Worker {
  hapiStream_t stream;
  hapiEvent_t start, stop;
  double deviceSeconds = 0.0;
  int round = 0;
  int left = 0;

public:
  Worker() {
    usesAtSync = true;
    hapiCheck(hapiStreamCreate(&stream));
    hapiCheck(hapiEventCreateWithFlags(&start, hapiEventDefault));
    hapiCheck(hapiEventCreateWithFlags(&stop, hapiEventDefault));
    contribute(CkCallback(CkReductionTarget(Main, ready), mainProxy));
  }
  // GpuLoadLB moves nothing; the stream and events stay on this PE.
  Worker(CkMigrateMessage*) { CkAbort("gpuload: elements do not migrate"); }

  void run() {
    const double ns = (thisIndex + 1) * unitMs * 1.0e6;
    for (int s = 0; s < numSteps; s++) {
      std::lock_guard<std::mutex> lk(launchLock);
      deviceSeconds += gpuloadSpin(stream, start, stop, ns) / 1.0e3;
    }
    if (thisIndex == declareIndex) setObjGPUTime(DECLARED);
    AtSync();
  }

  void ResumeFromSync() override {
    int dev = 0;
    char busId[32];
    hapiCheck(hapiGetDevice(&dev));
    hapiCheck(hapiDeviceGetPCIBusId(busId, (int)sizeof(busId), dev));
    mainProxy.report(round, thisIndex, getCkLocRec()->getLdHandle().objID(), deviceSeconds,
                     CkMyPe(), CkMyNode(), CmiPhysicalNodeID(CkMyPe()), (int)strlen(busId) + 1,
                     busId);
    deviceSeconds = 0.0;
    round++;
  }

  void rateBegin() {
    left = rateIters;
    tick();
  }

  void tick() {
    if (rateKernel) gpuloadLaunch(stream, 1000.0);
    if (--left > 0) {
      thisProxy[thisIndex].tick();
    } else {
      if (rateKernel) gpuloadSync(stream);
      contribute(CkCallback(CkReductionTarget(Main, rateDone), mainProxy));
    }
  }
};

#include "gpuload.def.h"
