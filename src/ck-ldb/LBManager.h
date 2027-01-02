/**
 * \addtogroup CkLdb
 */
/*@{*/

#ifndef LBMANAGER_H
#define LBMANAGER_H

#include <algorithm>
#include <cassert>
#include <functional>
#include <map>
#include <utility>
#include <vector>

#include "LBDatabase.h"
#include "conv-ccs.h"   // CcsDelayedReply
#include <deque>
#include "json_fwd.hpp"
using json = nlohmann::json;

// 4 adds, on a GPU build, the device memory and IPC slot budget the memory
//   contract reads to ProcStats, and a flag after the version number that
//   says whether the dump was written by a GPU build.
#define LB_FORMAT_VERSION 4

#define LB_MANAGER_VERSION 1

class MetaBalancer;
extern int _lb_version;

// command line options
class CkLBArgs
{
 private:
  double _autoLbPeriod;  // in seconds
  double _lb_alpha;      // per message send overhead
  double _lb_beta;       // per byte send overhead
  int _lb_debug;         // 1 or greater
  bool _lb_printsummary;  // print summary
  bool _lb_loop;          // use multiple load balancers in loop
  bool _lb_ignoreBgLoad;
  bool _lb_migObjOnly;  // only consider migratable objs
  bool _lb_syncResume;
  bool _lb_samePeSpeed;     // ignore cpu speed
  bool _lb_testPeSpeed;     // test cpu speed
  int _lb_testPeSpeedValue;  // for tests: the speed every PE reports (0: measured)
  bool _lb_useCpuTime;      // use cpu instead of wallclock time
  bool _lb_statson;         // stats collection
  bool _lb_traceComm;       // stats collection for comm
  // Path to a transfer-cost table (DiffusionCostConfig::loadDefault), which
  // MetisLB prices its cross-group edges with and DiffusionLB its moves
  // between processes. Empty: MetisLB's built-in table; DiffusionLB prices
  // nothing.
  const char* _lb_costConfig;
  // Which load dimension the one-dimensional balancers (MetisLB's cross level,
  // every ckgraph consumer) balance. Neither
  // flag: the dimension that binds, measured per step (LBLoadDim.h).
  bool _lb_diffgpudim;      // force device occupancy
  bool _lb_diffhostdim;     // force host time
  // The alpha (LBLoadDim.h) at or above which BOTH load dimensions count:
  // MetisLB then carries the second dimension as a partition constraint. Above 1 never; 0 always.
  double _lb_loadVectorAbove;
  // DiffusionLB: neighbours per process (chosen by communication; see diffusion-lb.md), the
  // second-order momentum of the rounds (1.0: first order), the imbalance
  // between processes it leaves alone (a fraction of the mean), the share of
  // a process's migratable load that may leave it in one step, and how far
  // above its process's mean a PE may stay (the placement within a process).
  int _lb_diffNumNbors;
  double _lb_diffBeta;
  double _lb_diffMinImbalance;
  double _lb_diffMaxMoveFrac;
  double _lb_diffWithinTolerance;
  int _lb_central_pe;      // processor number for centralized strategy
  int _lb_forceBatches;    // CentralLB runs every decision in this many batches (tests)
  int _lb_testDevices;     // a build without GPUs groups its PEs into this many devices (tests)
  int _lb_maxDistPhases;   // Specifies the max number of LB phases in DistributedLB
  double _lb_targetRatio;  // Specifies the target load ratio for LBs that aim for a
                           // particular load ratio
  bool _lb_async;          // AtSyncStart returns without waiting for the step
  bool _lb_asyncFromFlag;  // +LBAsync was on the command line, so CkLBSetAsync changes nothing
  bool _lb_peerDecision;   // scatter a centralized decision instead of broadcasting it
  int _lb_scatterThreshold;  // spans of at most this many PEs get a broadcast, not a scatter
  bool _lb_metaLbOn;
  bool _lb_metaLbGpuTrigger;  // MetaLB: trigger on per-device GPU imbalance
  double _lb_metaLbGpuTol;    // MetaLB: max/avg device load that triggers
  char* _lb_metaLbModelDir;
  char* _lb_treeLBFile = (char*)"treelb.json";
  int _lb_percentMovesAllowed;  // for the greedy-refine balancers, as a
                                // percentage of chares that may be moved
  // For the greedy-refine balancers: how far above the max load plain greedy
  // achieves this balancer may go, in exchange for migrating less. 1.1 allows
  // a 10% higher max load. It is the "tolerance" the manual documents.
  //
  // Defaults to 1.1: allow a max load 10% above what plain greedy achieves, and
  // spend that slack on not migrating. Measured on jacobi2d-imbalance, 256
  // chares on 32 PEs, that is 26 moves against 366 for the parameter search it
  // replaces as the default, and less than half the time.
  //
  // 0 or below asks for that search instead: every PE builds a candidate from a
  // different (A,B) pair and the best is chosen. It costs a reduction per
  // balancing step and is bounded by the PE count, which is why it is no longer
  // the default -- but it stays reachable with +LBGreedyRefineTolerance 0.
  double _lb_greedyRefineTolerance;
  // GreedyRefineCentralLB: while a migratable object is on an unavailable PE,
  // only move the objects off the unavailable PEs (+LBEvacuateOnly).
  bool _lb_evacuateOnly;
  // Steps at which a rescale request may be postponed before it is refused
  // (+rescale_max_postponements).
  int _lb_rescaleMaxPostponements;
  // Seconds before a stall report (+LBStallReportDelay); negative: 120, 10
  // with +LBDebug.
  double _lb_stallReportDelay;
  // A rescale request may drop PEs: its step empties them, and the PE count
  // stays (+rescale_test_evacuate; doc/internals/rescale.md).
  bool _lb_rescaleTestEvacuate;

 public:
  CkLBArgs()
  {
    _autoLbPeriod = -1.0;  // off by default
    _lb_debug = 0;
    _lb_ignoreBgLoad = _lb_useCpuTime = false;
    _lb_syncResume = true;
    _lb_testPeSpeedValue = 0;
    _lb_printsummary = _lb_migObjOnly = false;
    _lb_statson = true;
    _lb_traceComm = false;
    _lb_costConfig = NULL;
    _lb_diffgpudim = false;
    _lb_diffhostdim = false;
    _lb_loadVectorAbove = 0.5;
    _lb_diffNumNbors = 6;
    _lb_diffBeta = 1.0;
    _lb_diffMinImbalance = 0.10;
    _lb_diffMaxMoveFrac = 1.0;
    _lb_diffWithinTolerance = 0.03;
    _lb_loop = false;
    _lb_central_pe = 0;
    _lb_forceBatches = 0;
    _lb_testDevices = 0;
    _lb_maxDistPhases = 10;
    _lb_targetRatio = 1.05;
    _lb_async = false;
    _lb_asyncFromFlag = false;
    _lb_peerDecision = false;
    _lb_scatterThreshold = 32;
    _lb_metaLbOn = false;
    _lb_metaLbGpuTrigger = false;
    _lb_metaLbGpuTol = 1.1;
    _lb_metaLbModelDir = nullptr;
    _lb_percentMovesAllowed = 100;
    _lb_greedyRefineTolerance = 1.1;  // 10% over greedy; <=0 searches instead
    _lb_evacuateOnly = false;
    _lb_rescaleMaxPostponements = 10;
    _lb_stallReportDelay = -1.0;
    _lb_rescaleTestEvacuate = false;
  }
  inline double& stallReportDelay() { return _lb_stallReportDelay; }
  inline int& rescaleMaxPostponements() { return _lb_rescaleMaxPostponements; }
  inline bool& rescaleTestEvacuate() { return _lb_rescaleTestEvacuate; }
  inline char*& treeLBFile() { return _lb_treeLBFile; }
  inline double& lbperiod() { return _autoLbPeriod; }
  inline int& debug() { return _lb_debug; }
  inline bool& printSummary() { return _lb_printsummary; }
  inline int& lbversion() { return _lb_version; }
  inline bool& loop() { return _lb_loop; }
  inline bool& ignoreBgLoad() { return _lb_ignoreBgLoad; }
  inline bool& migObjOnly() { return _lb_migObjOnly; }
  inline bool& syncResume() { return _lb_syncResume; }
  inline bool& samePeSpeed() { return _lb_samePeSpeed; }
  inline bool& testPeSpeed() { return _lb_testPeSpeed; }
  inline int& testPeSpeedValue() { return _lb_testPeSpeedValue; }
  inline bool& useCpuTime() { return _lb_useCpuTime; }
  inline bool& statsOn() { return _lb_statson; }
  inline bool& traceComm() { return _lb_traceComm; }
  inline const char*& costConfig() { return _lb_costConfig; }
  inline bool& diffusionGpuDim() { return _lb_diffgpudim; }
  inline bool& diffusionHostDim() { return _lb_diffhostdim; }
  inline double& loadVectorAbove() { return _lb_loadVectorAbove; }
  inline int& diffusionNumNbors() { return _lb_diffNumNbors; }
  inline double& diffusionBeta() { return _lb_diffBeta; }
  inline double& diffusionMinImbalance() { return _lb_diffMinImbalance; }
  inline double& diffusionMaxMoveFrac() { return _lb_diffMaxMoveFrac; }
  inline double& diffusionWithinTolerance() { return _lb_diffWithinTolerance; }
  inline int& central_pe() { return _lb_central_pe; }
  inline int& forceBatches() { return _lb_forceBatches; }
  inline int& testDevices() { return _lb_testDevices; }
  inline double& alpha() { return _lb_alpha; }
  inline double& beta() { return _lb_beta; }
  inline int& maxDistPhases() { return _lb_maxDistPhases; }
  inline double& targetRatio() { return _lb_targetRatio; }
  inline bool& lbAsync() { return _lb_async; }
  inline bool& asyncFromFlag() { return _lb_asyncFromFlag; }
  inline bool& lbPeerDecision() { return _lb_peerDecision; }
  inline int& scatterThreshold() { return _lb_scatterThreshold; }
  inline bool& metaLbOn() { return _lb_metaLbOn; }
  inline bool& metaLbGpuTrigger() { return _lb_metaLbGpuTrigger; }
  inline double& metaLbGpuTolerance() { return _lb_metaLbGpuTol; }
  inline char*& metaLbModelDir() { return _lb_metaLbModelDir; }
  inline int& percentMovesAllowed() { return _lb_percentMovesAllowed; }
  inline double& greedyRefineTolerance() { return _lb_greedyRefineTolerance; }
  inline bool& evacuateOnly() { return _lb_evacuateOnly; }
};

extern CkLBArgs _lb_args;

extern bool _lb_predict;
extern int _lb_predict_delay;
extern int _lb_predict_window;
extern bool _lb_psizer_on;
#ifndef PREDICT_DEBUG
#define PREDICT_DEBUG 0  // 0 = No debug, 1 = Debug info on
#endif
#define PredictorPrintf \
  if (PREDICT_DEBUG) CmiPrintf

// used in constructor of all load balancers
class CkLBOptions
{
 private:
  int seqno;  // for centralized lb, the seqno
  std::string legacyName;
 public:
  CkLBOptions() : seqno(-1), legacyName() {}
  CkLBOptions(int s) : seqno(s), legacyName() {}
  CkLBOptions(int s, const char* legacyName) : seqno(s), legacyName(legacyName ? legacyName : "") {}
  int getSeqNo() const { return seqno; }
  bool hasLegacyName() const { return !legacyName.empty(); }
  const char* getLegacyName() const {
    assert(hasLegacyName());
    return legacyName.c_str();
  }

  void pup(PUP::er& p)
  {
    p | seqno;
    p | legacyName;
  }
};

#include "LBManager.decl.h"

    extern CkGroupID _lbmgr;

// Turns asynchronous balancing (+LBAsync) on or off from the application, for
// an application written to the split barrier (AtSyncStart / AtSyncWait), so
// it need not be passed on the command line. Call it from a main chare before
// the first balancing step; it reaches every PE. With +LBAsync on the command
// line it changes nothing.
void CkLBSetAsync(bool on);

CkpvExtern(bool, lbmanagerInited);

// Sequence number of the most recent balancing step MetaBalancer's GPU trigger
// has requested on this PE, or 0. Monotonic: an element joins a step when this
// rises above the sequence it last joined, so the check in AtSyncStart is one
// read of a PE-private int and can run on every application iteration.
CkpvExtern(int, _lbStepRequested);

// The value of CkMigratable::lbIterNo at which the requested step is joined,
// agreed across all PEs before it is broadcast (0 while still being agreed),
// so every element enters the step at the same application iteration.
CkpvExtern(int, _lbStepPeriod);

// The floor broadcast when the vote opens, before the count is agreed. No
// element runs past it, which is what makes the agreed count authoritative
// rather than a race its broadcast has to win: the furthest any element can be
// when the count is settled is one call past what it reported, and the agreed
// count is one past the furthest report.
CkpvExtern(int, _lbStepTentative);

// LB options, mostly controled by user parameter
extern char* _lbtopo;

typedef void (*LBCreateFn)(const CkLBOptions&);
typedef BaseLB* (*LBAllocFn)();
void LBDefaultCreate(LBCreateFn f);

void LBRegisterBalancer(std::string, LBCreateFn, LBAllocFn, std::string, bool shown = true);

template <typename T>
void LBRegisterBalancer(std::string name, std::string description, bool shown = true)
{
  LBRegisterBalancer(
      name, [](const CkLBOptions& opts) { T::proxy_t::ckNew(opts); },
      []() -> BaseLB* { return new T(static_cast<CkMigrateMessage*>(nullptr)); },
      description, shown);
}

void _LBMgrInit();

// main chare
class LBMgrInit : public Chare
{
 public:
  LBMgrInit(CkArgMsg*);
  LBMgrInit(CkMigrateMessage* m) : Chare(m) {}
};

// class which implement a virtual function for the FuturePredictor
class LBPredictorFunction
{
 public:
  virtual ~LBPredictorFunction() {}
  int num_params;

  virtual void initialize_params(double* x)
  {
    double normall = 1.0 / pow((double)2, (double)31);
    for (int i = 0; i < num_params; ++i) x[i] = rand() * normall;
  }

  virtual double predict(double x, double* params) = 0;
  virtual void print(double* params) { PredictorPrintf("LB: unknown model\n"); };
  virtual void function(double x, double* param, double& y, double* dyda) = 0;
};

// a default implementation for a FuturePredictor function
class DefaultFunction : public LBPredictorFunction
{
 public:
  // constructor
  DefaultFunction() { num_params = 6; };

  // compute the prediction function for the variable x with parameters param
  double predict(double x, double* param)
  {
    return (param[0] + param[1] * x + param[2] * x * x +
            param[3] * sin(param[4] * (x + param[5])));
  }

  void print(double* param)
  {
    PredictorPrintf("LB: %f + %fx + %fx^2 + %fsin%f(x+%f)\n", param[0], param[1],
                    param[2], param[3], param[4], param[5]);
  }

  // compute the prediction function and its derivatives respect to the parameters
  void function(double x, double* param, double& y, double* dyda)
  {
    double tmp;

    y = predict(x, param);

    dyda[0] = 1;
    dyda[1] = x;
    dyda[2] = x * x;
    tmp = param[4] * (x + param[5]);
    dyda[3] = sin(tmp);
    dyda[4] = param[3] * (x + param[5]) * cos(tmp);
    dyda[5] = param[3] * param[4] * cos(tmp);
  }
};

class LBManager : public CBase_LBManager
{
 private:
  struct StartLBCB
  {
    std::function<void()> fn;
    bool on;
  };

  struct MigrationDoneCB
  {
    std::function<void()> fn;
  };

  struct PredictCB
  {
    std::function<void(LBPredictorFunction* model)> on;
    std::function<void(LBPredictorFunction* model, int win)> onWin;
    std::function<void()> off;
    std::function<void(LBPredictorFunction* model)> change;
  };

  LBDatabase* lbdb_obj;

  // CCS handler "LBObjLoads": pending reply tokens and whether a collection
  // round is in flight (one round serves every request that arrived meanwhile)
  std::deque<CcsDelayedReply> objLoadsReplies;
  bool objLoadsCollecting;

  bool useBarrier;            // use barrier or not

  PredictCB* predictCBFn;

  int startLBFn_count;

  int resume_epoch = 0;
  int sync_resume_steps = 0;

  // Rescale requests. Every PE: the newest request announced
  // (RescaleAnnounced) and not finished since, the newest finished one, the
  // current step's.
  int rescale_armed = 0;
  std::vector<int> rescale_leaving;  // the PEs that the armed request removes
  int rescale_finished = 0;
  int step_rescale = 0;
  bool step_rescale_drops = false;
  bool step_rescale_adds = false;
  bool rescale_follow_up = false;  // the current step follows one that took PEs in
  // PE 0: the request waiting for a step (pending) and the one whose rescale
  // point is ordered (inPoint).
  struct RescaleRequest {
    int seq = 0;  // 0: none
    CkCallback reply;
    int targetNumPes = 0;
    std::vector<char> keep;  // empty: every PE stays
    int postponements = 0;
    bool givesUp = false;  // the request has a give-up time
    bool expired = false;  // ... which passed in its rescale point
    bool drops() const { return std::count(keep.begin(), keep.end(), 0) > 0; }
  };
  RescaleRequest rescale_pending, rescale_in_point;
  int rescale_next_seq = 1;
  // PE 0: the newest refused request with a give-up time, until a request is accepted; 0: none.
  int rescale_unmet = 0;
  void rescaleRefused(const RescaleRequest& r) { if (r.givesUp) rescale_unmet = r.seq; }
  const char* rescaleRefusal(const RescaleRequest& r, const int* counts, const char* when,
                             char* buf, size_t n);
  int rescalePostpone(int step, const char* cause, const char* remedy);

 public:
  int chare_count;

  // Number of load balancing steps whose clients this PE has resumed. Under
  // synchronized resume (the default; +LBAsync requires it) the resume is
  // driven by a global reduction, so this advances in lockstep everywhere and
  // is comparable across PEs. An element stopped in AtSyncWait() records the value
  // it is waiting past, which is how one that gets migrated by the very step it
  // is waiting on can tell, on arrival, that its destination already resumed.
  int resumeEpoch() const { return resume_epoch; }

  // A step is resumed on every PE together (the balancer's synchronized
  // resume) unless +LBNoSyncResume is given. A rescale step resumes together
  // in either case, through CentralLB::RescaleStepDone.
  bool syncResumeStep() const { return _lb_args.syncResume(); }
  // This PE is inside a quiet step (CkStartQuietStep): from its start here until
  // this PE's resume (CkSyncBarrier keeps it). doc/internals/async-lb.md, "Quiet steps".
  bool quietStepInFlight() const;
  // Where the balancer resumes the step: whether to resume it together.
  // Counts the balancing steps resumed together, except rescale steps under
  // +LBNoSyncResume, which resume together but are not counted.
  bool takeSyncResume(bool balancing = true)
  {
    const bool sync = balancing && syncResumeStep();
    if (sync) sync_resume_steps++;
    return sync;
  }
  int syncResumeSteps() const { return sync_resume_steps; }

  // No-restart rescale requests (CkRescaleRequest; doc/internals/rescale.md,
  // "The request and the load balancing step"). PE 0 keeps the request; every
  // PE keeps the number of the newest request announced to it.
  int rescaleRequest(int targetNumPes, const char* keep, const CkCallback& reply,
                     double giveUpAfter);
  void rescaleGiveUp(int seq);  // PE 0: the request's give-up time has come
  void RescaleAnnounced(int seq, std::vector<char> keep);  // entry, every PE
  void RescaleExpired(int seq, bool announced);            // entry, every PE
  // Entry, PE 0, after a rescale: every PE's elements are known at their homes.
  void RescaleHomesInformed(CkReductionMsg* m);
  void RescaleSectionStage();                    // entry, every PE
  void rescaleFinished(int seq);
  int rescaleArmed() const { return rescale_armed; }
  const std::vector<int>& rescaleLeaving() const { return rescale_leaving; }
  // PE 0: the request a step whose statistics are built now carries, or 0.
  int rescaleSeqForStep() const { return rescale_follow_up ? 0 : rescale_pending.seq; }
  // PE 0: ... and what that request does to the PEs, of kRescaleDrops and kRescaleAdds.
  enum { kRescaleDrops = 1, kRescaleAdds = 2 };
  int rescaleKindForStep() const;
  bool stepFollowsRescale() const { return rescale_follow_up; }
  // Every PE, after the rescale point of a request that added PEs: another step
  // starts before the elements resume. It carries no request.
  void rescaleFollowUp()
  {
    step_rescale = 0;
    step_rescale_drops = step_rescale_adds = false;
    rescale_follow_up = true;
  }
  // PE 0: the PEs that stay after the rescale point ordered for a request;
  // empty when all do.
  std::vector<char> rescalePointKeep() const;
  // PE 0: the number of processes that join at it.
  int rescalePointJoining() const;
  // On every PE that stayed, after the PEs have changed and before anything else
  // runs.
  void rescaleReset();
  // On a PE that has just joined, whose branch was unpacked from PE 0's in the
  // middle of the step that carried the request; resumeEpoch and lbIndex (the
  // current balancer) are PE 0's.
  void rescaleJoined(int resumeEpoch, int lbIndex);
  // The request the current step carries (from its decision), until this PE's
  // ResumeClients. The step is resumed on every PE together.
  void setStepRescale(int seq, int kind)
  {
    step_rescale = seq;
    step_rescale_drops = kind & kRescaleDrops;
    step_rescale_adds = kind & kRescaleAdds;
  }
  int stepRescale() const { return step_rescale; }
  bool stepRescaleAdds() const { return step_rescale != 0 && step_rescale_adds; }
  // The values every PE contributes at the end of a step that carries a
  // request (CentralLB::RescaleStepDone), summed over the PEs.
  enum RescaleStepValue
  {
    kRescaleRegions,     // _ckRescaleRefusedState: postponed
    kRescaleChannels,
    kRescaleHandles,
    kRescaleTrees,       // CkMulticastMgr sections that the removal of PEs would break: refused
    kRescaleAsync,       // +LBAsync or CkLBSetAsync on the PE: refused
    kRescalePeriod,      // +LBPeriod or SetLBPeriod on the PE: refused
    kRescaleLeft,        // elements on a PE that a request removes: refused
    kRescaleRounds,      // open reduction rounds, the balancer's own left out: postponed
    kRescaleSections,    // open section contributions: postponed
    kRescaleHolds,       // held migration records: postponed
    kRescaleArrivals,    // moves of elements that joined with AtSync(0) not arrived: postponed
    kRescaleBuffered,    // ordered moves off an unavailable PE not yet left: postponed
    kRescaleCheckpoint,  // a disk checkpoint in progress on the process: aborts
    kRescaleValues
  };
  // A PE's share of the step's values; CentralLB's reducer sums the values
  // and keeps the element named by the lowest PE (left, leftPe).
  struct RescaleStepData
  {
    int values[kRescaleValues];
    int leftPe;  // this PE if kRescaleLeft is nonzero, else INT_MAX
    int singletonPe;  // the highest PE with a singleton chare, or the id of one; -1: none
    char left[160];
  };
  // At the end of a step that carries a request: CkSectionsSend, if it removes PEs.
  int rescaleSendSections(const CkCallback& arrived) const;
  void rescaleStepValues(RescaleStepData* d, const IrrGroup* balancer, int pendingArrivals) const;
  // PE 0, at the end of a step that carries seq, with the values summed over
  // the PEs: true to order the rescale point; otherwise *finished is the
  // request to disarm on every PE (0 for none).
  bool rescaleAtStep(int seq, const RescaleStepData& d, int step, int* finished);
  // PE 0: the rescale point ordered by rescaleAtStep was carried out or
  // postponed. Returns the request to disarm on every PE (0 for none).
  int rescalePointDone(int outcome, int step);

  // In-memory checkpoint recovery flushes every group on every PE, and a
  // restarted PE's LBManager starts at epoch 0. The survivors start there too:
  // an element moved from one of them to the restarted PE would otherwise be
  // taken there for one that joined a later step, and never resumed.
  void flushStates()
  {
    CBase_LBManager::flushStates();
    resume_epoch = 0;
  }

  LBManager(void) { init(); }
  LBManager(CkMigrateMessage* m) : CBase_LBManager(m) { init(); }
  ~LBManager() { delete lbdb_obj; }

 private:
  void init();
  void InvokeLB();

  // Move-ledger state (see the ledger* methods below). Transient within one
  // balancer step; not pupped. Keyed by (location manager group, element id):
  // element ids are unique only within one location manager.
  std::map<std::pair<int, CmiUInt8>, int> ledgerEntries;  // -> destination PE
  bool ledgerRecording = false;  // inside the decision loop
  bool ledgerActive = false;     // open, or closed and draining
  bool ledgerClosed = false;     // every move issued; fire when empty
  int ledgerStep = -1;
  double ledgerOpenTime = 0.0;
  double ledgerLastWarn = 0.0;
  std::function<void()> ledgerDoneFn;
  void maybeFireLedger();
  static void ledgerWatch(void* arg);
  // Arrival-wait stall report (arrivalWaitBegin): when this PE learned its
  // moves, or -1 when no step is waiting here; whether it was reported.
  double arrivalWaitSince = -1.0;
  int arrivalWaitStep = -1;
  bool arrivalWaitReported = false;
  void arrivalWatch();

 public:
  LBDatabase* getLBDB() { return lbdb_obj; }
  inline static LBManager* Object()
  {
    return CkpvAccess(lbmanagerInited) ? (LBManager*)CkLocalBranch(_lbmgr) : NULL;
  }

  static void initnodeFn(void);

  void pup(PUP::er& p);

  void configureTreeLB(const char* json_str);
  void configureTreeLB(json& config);

  /*
   * Calls from object managers to load database
   */
  //  LDOMHandle RegisterOM(LDOMid userID, void *userptr, LDCallbacks cb);

  static void periodicLB(void*);
  void setTimer();

  LDOMHandle RegisterOM(LDOMid userID, void* userptr, LDCallbacks cb)
  {
    return lbdb_obj->RegisterOM(userID, userptr, cb);
  }
  int Migrate(LDObjHandle h, int dest) { return lbdb_obj->Migrate(h, dest); }

  // ---- Move ledger -------------------------------------------------------
  // One entry per move this PE must make in the current balancer step, keyed
  // by the element's identity, which source and destination both know. Opened
  // around a strategy's decision loop (DistBaseLB::ProcessMigrationDecision);
  // recorded from CkLocRec::recvMigrate, the one point every move a balancer
  // orders passes through however it is deferred later; retired by the
  // destination once the element has registered there. The PE's share of the
  // step's resume is held until the ledger drains, so the step waits on every
  // move by identity -- deferred ones included -- instead of on arrival
  // counts, and a duplicate or unknown ack is caught where it happens.
  void ledgerOpen(int step);
  // The step to tag the element's record with, or -1 when no ledger is
  // recording (a balancer that does not use one, or a move the application
  // made itself).
  int ledgerRecord(int locMgr, CmiUInt8 id, int toPe);
  // Every move is issued; run `done` once each one has been retired (at once
  // when the ledger is already empty, or was never opened).
  void ledgerClose(std::function<void()> done);
  // Entry method: the destination's ack that the element registered there.
  void ledgerRetire(int locMgr, CmiUInt8 id, int step);
  // A recorded move that will never be made (the element was destroyed before
  // it left). Without this the step would wait for it forever.
  void ledgerRetireLocal(int locMgr, CmiUInt8 id, const char* why);

  // A balancer that ends its step on arrival counts (CentralLB, TreeLB) calls
  // this when the PE learns its moves; ResumeClients clears it. A step still
  // not resumed after the ledger's delay prints, once, this PE's outstanding
  // arrivals and the moves it ordered that have not left (ledgerWatch).
  // A stall report was printed for the current or last step (tests).
  bool arrivalWaitReportedForTest() const { return arrivalWaitReported; }
  void arrivalWaitBegin()
  {
    arrivalWaitSince = CkWallTimer();
    arrivalWaitStep = mystep;
    arrivalWaitReported = false;
  }

  void UnregisterOM(LDOMHandle omh) { lbdb_obj->UnregisterOM(omh); }
  void RegisteringObjects(LDOMHandle omh) { lbdb_obj->RegisteringObjects(omh); }
  void DoneRegisteringObjects(LDOMHandle omh)
  {
    lbdb_obj->DoneRegisteringObjects(omh);
  }
  void ObjectStart(const LDObjHandle& h) { lbdb_obj->ObjectStart(h); }
  void ObjectStop(const LDObjHandle& h) { lbdb_obj->ObjectStop(h); }
  void NonMigratable(LDObjHandle h) { lbdb_obj->NonMigratable(h); }
  void Migratable(LDObjHandle h) { lbdb_obj->Migratable(h); }
  bool ObjMigratable(const LDObjHandle& h) const
  {
    return lbdb_obj->LbObj(h)->ObjData().migratable;
  }
  void setPupSize(LDObjHandle h, size_t pup_size) { lbdb_obj->setPupSize(h, pup_size); }
  void setGPUPupSize(LDObjHandle h, size_t gpu_pup_size)
  {
    lbdb_obj->setGPUPupSize(h, gpu_pup_size);
  }
  void UseAsyncMigrate(LDObjHandle h, bool flag) { lbdb_obj->UseAsyncMigrate(h, flag); };
  // Live per-object load snapshot over CCS (handler "LBObjLoads" on PE 0):
  // every PE appends one record, the reply is int32 numPes followed by the
  // concatenated records; see collectObjLoads for the layout.
  void objLoadsRequest(const CcsDelayedReply& token);
  void collectObjLoads();
  void objLoadsCollected(CkReductionMsg* m);

  int GetObjDataSz(void) { return lbdb_obj->GetObjDataSz(); }
  int GetCommDataSz(void) { return lbdb_obj->GetCommDataSz(); }
  void GetObjData(LDObjData* data) { lbdb_obj->GetObjData(data); }
  void GetCommData(LDCommData* data) { lbdb_obj->GetCommData(data); }
  void GetCommInfo(int& bytes, int& msgs, int& withinbytes, int& outsidebytes,
                   int& num_nghbors, int& hops, int& hopbytes)
  {
    lbdb_obj->GetCommInfo(bytes, msgs, withinbytes, outsidebytes, num_nghbors, hops,
                          hopbytes);
  }
  void CollectStatsOn(void) { lbdb_obj->CollectStatsOn(); }
  void CollectStatsOff(void) { lbdb_obj->CollectStatsOff(); }
  bool StatsOn(void) { return lbdb_obj->StatsOn(); }
  void ObjTime(LDObjHandle h, double walltime, double cputime)
  {
    lbdb_obj->ObjTime(h, walltime, cputime);
  }
  void GetObjLoad(LDObjHandle& h, LBRealType& walltime, LBRealType& cputime)
  {
    lbdb_obj->GetObjLoad(h, walltime, cputime);
  };
  void GetObjGPULoad(LDObjHandle& h, LBRealType& gputime)
  {
    lbdb_obj->GetObjGPULoad(h, gputime);
  };
  LBRealType GetTotalObjGPULoad(void) { return lbdb_obj->GetTotalObjGPULoad(); }
  LBRealType GetMaxObjGPULoad(void) { return lbdb_obj->GetMaxObjGPULoad(); }
  // Copy a round's normalized per-object GPU loads (built by
  // hapiPrepareCuptiLoads) into this PE's LB objects, just before its stats
  // are sent.
  void SetObjGPULoad(
      const std::unordered_map<LDObjKey, double, LDObjKeyHash>& id_loadMap)
  {
    lbdb_obj->SetObjGPULoad(id_loadMap);
  }
  void* GetObjUserData(LDObjHandle& h) { return lbdb_obj->GetObjUserData(h); }
  void MetaLBCallLBOnChares() { lbdb_obj->MetaLBCallLBOnChares(); }
  void MetaLBResumeWaitingChares(int lb_period)
  {
    lbdb_obj->MetaLBResumeWaitingChares(lb_period);
  }
  void ClearLoads(void) { lbdb_obj->ClearLoads(); }
  const LDObjHandle& GetObjHandle(int idx) { return lbdb_obj->GetObjHandle(idx); }
  void IdleTime(LBRealType* walltime) { lbdb_obj->IdleTime(walltime); }
  void TotalTime(LBRealType* walltime, LBRealType* cputime)
  {
    lbdb_obj->TotalTime(walltime, cputime);
  }

  void GetTime(LBRealType* total_walltime, LBRealType* total_cputime,
               LBRealType* idletime, LBRealType* bg_walltime, LBRealType* bg_cputime)
  {
    lbdb_obj->GetTime(total_walltime, total_cputime, idletime, bg_walltime, bg_cputime);
  }
  LDObjHandle RegisterObj(LDOMHandle omh, CmiUInt8 id, void* userPtr, int migratable)
  {
    return lbdb_obj->RegisterObj(omh, id, userPtr, migratable);
  }
  void UnregisterObj(LDObjHandle h) { lbdb_obj->UnregisterObj(h); }
  void EstObjLoad(const LDObjHandle& h, double cpuload)
  {
    lbdb_obj->EstObjLoad(h, cpuload);
  }
  void EstObjGPULoad(const LDObjHandle& h, double gpuload)
  {
    lbdb_obj->EstObjGPULoad(h, gpuload);
  }
  // The object joined (true) or left (false) the current balancing step.
  void SetObjJoinedStep(const LDObjHandle& h, bool joined)
  {
    lbdb_obj->SetObjJoinedStep(h, joined);
  }
  void BackgroundLoad(LBRealType* walltime, LBRealType* cputime)
  {
    lbdb_obj->BackgroundLoad(walltime, cputime);
  }
  void Send(const LDOMHandle& destOM, const CmiUInt8& destID, unsigned int bytes,
            int destObjProc, int force = 0)
  {
    lbdb_obj->Send(destOM, destID, bytes, destObjProc, force);
  }
  void MulticastSend(const LDOMHandle& _om, CmiUInt8* _ids, int _n, unsigned int _b,
                     int _nMsgs = 1)
  {
    lbdb_obj->MulticastSend(_om, _ids, _n, _b, _nMsgs);
  }
  int useMem()
  {
    int size = sizeof(LBManager);
    size += startLBFnList.size() * sizeof(StartLBCB);
    size += migrationDoneCBList.size() * sizeof(MigrationDoneCB);
    size += lbdb_obj->useMem();
    return size;
  }

#if CMK_LB_USER_DATA
  inline void* GetDBObjUserData(LDObjHandle& h, int idx)
  {
    return lbdb_obj->LbObj(h)->getDBUserData(idx);
  }
#endif

  void ResetAdaptive();

  void DumpDatabase(void);

  void reset();

  /*
   * Calls from load balancer to load database
   */
  template <typename T>
  inline int AddStartLBFn(T* obj, void (T::*method)(void))
  {
    return AddStartLBFn(std::bind(method, obj));
  }
  int AddStartLBFn(std::function<void()> fn);
  void TurnOnStartLBFn(int handle) { startLBFnList[handle]->on = 1; }
  void TurnOffStartLBFn(int handle) { startLBFnList[handle]->on = 0; }
  void RemoveStartLBFn(int handle);

  void StartLB();

  template <typename T>
  inline int AddMigrationDoneFn(T* obj, void (T::*method)(void))
  {
    return AddMigrationDoneFn(std::bind(method, obj));
  }
  int AddMigrationDoneFn(std::function<void()> fn);
  void RemoveMigrationDoneFn(int handle);
  void MigrationDone();

 public:
  inline void TurnManualLBOn() { useBarrier = false; }
  inline void TurnManualLBOff() { useBarrier = true; }

  inline void PredictorOn(LBPredictorFunction* model)
  {
    if (predictCBFn != NULL)
      predictCBFn->on(model);
    else
      CmiPrintf("Predictor not supported in this load balancer\n");
  }
  inline void PredictorOn(LBPredictorFunction* model, int wind)
  {
    if (predictCBFn != NULL)
      predictCBFn->onWin(model, wind);
    else
      CmiPrintf("Predictor not supported in this load balancer\n");
  }
  inline void PredictorOff()
  {
    if (predictCBFn != NULL)
      predictCBFn->off();
    else
      CmiPrintf("Predictor not supported in this load balancer\n");
  }
  inline void ChangePredictor(LBPredictorFunction* model)
  {
    if (predictCBFn != NULL)
      predictCBFn->change(model);
    else
      CmiPrintf("Predictor not supported in this load balancer");
  }

  template <typename T>
  void SetupPredictor(T* data,
                      void (T::*on)(LBPredictorFunction*),
                      void (T::*onWin)(LBPredictorFunction*, int),
                      void (T::*off)(void),
                      void (T::*change)(LBPredictorFunction*))
  {
    if (predictCBFn == nullptr) predictCBFn = new PredictCB;
    predictCBFn->on = [=](LBPredictorFunction* fn) { (data->*on)(fn); };
    predictCBFn->onWin = [=](LBPredictorFunction* fn, int win) { (data->*onWin)(fn, win); };
    predictCBFn->off = [=]() { (data->*off)(); };
    predictCBFn->change = [=](LBPredictorFunction* fn) { (data->*change)(fn); };
  }

  inline int CollectingCommStats(void)
  {
    return lbdb_obj->CollectingStats() && _lb_args.traceComm();
  };

  void Migrated(LDObjHandle h, int waitBarrier = 1);
  // A move balancer lbIndex ordered will not be made: the element was
  // destroyed or moved elsewhere first (CkLocRec's destructor, CkLocMgr::
  // emigrate, TreeLB's PELevel). Tells the balancer, so that the destination
  // stops waiting for the arrival.
  void OrderedMoveDropped(int toPe, int waitBarrier, int lbIndex);
  // The balancer whose decisions are being executed: recorded with each move
  // it orders (CkLocRec::recvMigrate), since a PE can switch balancers before
  // a buffered move is made.
  int currentLB() const { return currentLBIndex; }

  LDBarrierClient AddLocalBarrierClient(Chare* obj, std::function<void()> fn);
  template <typename T>
  inline LDBarrierClient AddLocalBarrierClient(T* obj, void (T::*method)(void))
  {
    return AddLocalBarrierClient((Chare*)obj, std::bind(method, obj));
  }

  void RemoveLocalBarrierClient(LDBarrierClient h);

  LDBarrierReceiver AddLocalBarrierReceiver(std::function<void()> fn);
  template <typename T>
  inline LDBarrierReceiver AddLocalBarrierReceiver(T* obj, void (T::*method)(void))
  {
    return AddLocalBarrierReceiver(std::bind(method, obj));
  }
  void RemoveLocalBarrierReceiver(LDBarrierReceiver h);
  void AtLocalBarrier(LDBarrierClient _n_c);
  void TurnOnBarrierReceiver(LDBarrierReceiver h);
  void TurnOffBarrierReceiver(LDBarrierReceiver h);

  void LocalBarrierOn(void);
  void LocalBarrierOff(void);
  void setAsyncMode(bool on);  // entry: see CkLBSetAsync
  void ResumeClients();
  static int ProcessorSpeed();
  static void SetLBPeriod(double period)
  {
    _lb_args.lbperiod() = period;
    // If the manager has been initialized, then start the timer
    if (auto* const obj = LBManager::Object()) obj->setTimer();
  }
  static double GetLBPeriod() { return _lb_args.lbperiod(); }

  void SetMigrationCost(double cost);
  void SetStrategyCost(double cost);
  void UpdateDataAfterLB(double mLoad, double mCpuLoad, double avgLoad);

 private:
  int mystep;
  // The availability vector (1: the PE is available) of this process: in PE
  // 0's process the one set_avail_vector writes, elsewhere the last decision's.
  static std::vector<char> avail_vector;
  std::vector<char> decided_avail;  // the last decision's vector, on this PE
  MetaBalancer* metabalancer;
  int currentLBIndex;
  bool isPeriodicQueued = false;

 public:
  std::vector<BaseLB*> loadbalancers;

  std::vector<StartLBCB*> startLBFnList;
  std::vector<MigrationDoneCB*> migrationDoneCBList;

 public:
  BaseLB** getLoadBalancers() { return loadbalancers.data(); }
  int getNLoadBalancers() { return loadbalancers.size(); }

 public:
  static bool manualOn;

 public:
  void get_avail_vector(char * bitmap) const;
  void get_avail_vector(std::vector<char> & bitmap) const;
  // On PE 0 only; the steps that start after the call plan from the vector
  // (doc/internals/async-lb.md).
  void set_avail_vector(const char * bitmap);
  void set_avail_vector(const std::vector<char> & bitmap);
  // PE 0: the vector a step plans from, set_avail_vector's without the PEs
  // that the pending rescale request drops (+rescale_test_evacuate). Aborts
  // when no PE is left available [combo P55].
  void stepAvailVector(std::vector<char> & bitmap) const;
  // The last decision's vector, and its replacement by a decision's (CentralLB).
  const std::vector<char>& decidedAvail() const { return decided_avail; }
  void setDecidedAvail(const char * bitmap);

  struct LastLBInfo
  {
    // Empty until a centralized decision writes it; then one entry per PE,
    // at the current CkNumPes() (CentralLB::ProcessReceiveMigration).
    std::vector<LBRealType> expectedLoad;
  };
  LastLBInfo lastLBInfo;
  // 0 for a PE the last decision did not cover.
  inline LBRealType myExpectedLoad() const {
    return CkMyPe() < (int)lastLBInfo.expectedLoad.size()
               ? lastLBInfo.expectedLoad[CkMyPe()] : 0.0;
  }
  inline const std::vector<LBRealType>& expectedLoad() const { return lastLBInfo.expectedLoad; }

  int getLoadbalancerTicket();
  void addLoadbalancer(BaseLB* lb, int seq);
  void nextLoadbalancer(int seq);
  void switchLoadbalancer(int switchFrom, int switchTo);
  const char* loadbalancer(int seq);

  inline int step() { return mystep; }
  inline void incStep() { mystep++; }
};

void TurnManualLBOn();
void TurnManualLBOff();

void LBTurnPredictorOn(LBPredictorFunction* model);
void LBTurnPredictorOn(LBPredictorFunction* model, int wind);
void LBTurnPredictorOff();
void LBChangePredictor(LBPredictorFunction* model);

// This alias remains for backwards compatibility
CMK_DEPRECATED_MSG("Use LBManager::SetLBPeriod instead of LBSetPeriod")
void LBSetPeriod(double period);

#if CMK_LB_USER_DATA
int LBRegisterObjUserData(int size);
#endif

CLINKAGE void LBTurnInstrumentOn();
CLINKAGE void LBTurnInstrumentOff();
void LBTurnCommOn();
void LBTurnCommOff();
void LBClearLoads();

inline LBManager* LBManagerObj() { return LBManager::Object(); }

#if CMK_LBDB_ON
inline void CkStartLB() { LBManager::Object()->StartLB(); }

// Starts a load balancing step on every PE (the manual's "Quiet steps"). Call it
// once the program is quiet: every message to a migratable array element
// delivered, every region write and channel put landed and its done callback
// run. Until done runs no migratable array element runs an entry method
// (error-checking builds abort a delivery). done must run on PE 0: the call
// aborts unless the callback names PE 0 (node 0 for a nodegroup's), e.g. the
// main chare, a group element on PE 0, or a C function callback made on PE 0.
// It runs once every PE has left the step. One call per step, from any object
// on any PE.
void CkStartQuietStep(const CkCallback& done);

inline void get_avail_vector(std::vector<char> & bitmap) { LBManagerObj()->get_avail_vector(bitmap); }

inline void set_avail_vector(const std::vector<char> & bitmap) { LBManagerObj()->set_avail_vector(bitmap); }
#else
// No LBManager group exists: AtSync resumes at once, and every PE is available.
inline void CkStartLB() {}

inline void CkStartQuietStep(const CkCallback&)
{
  CkAbort("CkStartQuietStep: this Charm++ build has no load balancing (CMK_LBDB_ON is 0)\n");
}

inline void get_avail_vector(std::vector<char> & bitmap) { bitmap.assign(CkNumPes(), 1); }

inline void set_avail_vector(const std::vector<char> &) {}
#endif

#endif /* LDATABASE_H */

/*@}*/
