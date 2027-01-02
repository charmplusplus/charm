/**
 * \addtogroup CkLdb
 */
/*@{*/

#include "converse.h"
#include <charm++.h>
#include "cksyncbarrier.h"

#include "DistributedLB.h"
#include "LBManager.h"
#include "ckcallback-ccs.h"

void LBObjLoadsCcsHandler(char* msg);
#include "LBSimulation.h"
#include "TreeLB.h"
#include "topology.h"

#include "json.hpp"
#include <atomic>

#if CMK_CUDA && CMK_LBDB_ON
#include "hapi.h"
#endif

#include "CentralLB.h"
#include <cstdarg>
#include <climits>

extern int _ckRecordReplay;  // ck.C

CkGroupID _lbmgr;
// CkLBSetAsync called before the LBManager group exists (see LBMgrInit):
// remembered here and broadcast once it does. Whether it exists is whether the
// readonly _lbmgr is set, which a restart restores before any user code runs.
static int pendingAsyncRequest = -1;

CkpvDeclare(LBUserDataLayout, lbobjdatalayout);
CkpvDeclare(int, _lb_obj_index);

CkpvDeclare(bool, lbmanagerInited); /**< true if lbdatabase is inited */
CkpvDeclare(int, _lbStepRequested);
CkpvDeclare(int, _lbStepPeriod);
CkpvDeclare(int, _lbStepTentative);
// CkRescaleOnRequest's and CkRescaleOnExpired's callbacks on this PE.
CkpvDeclare(std::vector<CkCallback>*, _rescaleOnRequest);
CkpvDeclare(std::vector<CkCallback>*, _rescaleOnExpired);

extern int quietModeRequested;

// command line options
CkLBArgs _lb_args;
bool _lb_predict = false;
int _lb_predict_delay = 10;
int _lb_predict_window = 20;
bool _lb_psizer_on = false;

// registry class stores all load balancers linked and created at runtime
class LBDBRegistry
{
  friend class LBMgrInit;
  friend class LBManager;

 private:
  // table for all available LBs linked in
  struct LBDBEntry
  {
    std::string name;
    LBCreateFn cfn;
    LBAllocFn afn;
    std::string help;
    bool shown;  // if false, do not show in help page
    LBDBEntry() : name(""), cfn(0), afn(0), help(""), shown(true) {}
    LBDBEntry(int) {}
    LBDBEntry(std::string n, LBCreateFn cf, LBAllocFn af, std::string h, bool show = true)
        : name(n), cfn(cf), afn(af), help(h), shown(show){};
  };
  std::vector<LBDBEntry> lbtables;       // a list of available LBs linked
  std::vector<const char*> compile_lbs;  // load balancers at compile time
  std::vector<const char*> runtime_lbs;  // load balancers at run time
  // map of {index in runtime_lbs, name of legacy LB to instantiate TreeLB with}
  // for use with the legacy LBs (e.g. GreedyLB -> the predefined Greedy version of TreeLB)
  std::unordered_map<int, const char*> legacy_runtime_treelbs;
 public:
  LBDBRegistry() {}
  void displayLBs()
  {
    CmiPrintf("\nAvailable load balancers:\n");
    for (const auto& entry : lbtables)
    {
      if (entry.shown) CmiPrintf("* %s:\t%s\n", entry.name.c_str(), entry.help.c_str());
    }
    CmiPrintf("\n");
  }
  void addEntry(std::string name, LBCreateFn fn, LBAllocFn afn, std::string help,
                bool shown)
  {
    lbtables.emplace_back(name, fn, afn, help, shown);
  }
  void addCompiletimeBalancer(const char* name) { compile_lbs.push_back(name); }
  void addRuntimeBalancer(const char* name, const char* legacyLBName = nullptr)
  {
    if (legacyLBName != nullptr)
    {
      legacy_runtime_treelbs.emplace((int)runtime_lbs.size(), legacyLBName);
    }

    runtime_lbs.push_back(name);
  }
  LBCreateFn search(std::string name)
  {
    const auto index = name.find_first_of(":,");
    for (int i = 0; i < lbtables.size(); i++)
      if (0 == lbtables[i].name.compare(0, index, name))
        return lbtables[i].cfn;
    return nullptr;
  }
  LBAllocFn getLBAllocFn(std::string name)
  {
    const auto index = name.find_first_of(":,");
    for (int i = 0; i < lbtables.size(); i++)
      if (0 == lbtables[i].name.compare(0, index, name))
        return lbtables[i].afn;
    return nullptr;
  }
};

static LBDBRegistry lbRegistry;
static std::vector<std::string> lbNames;

void LBDefaultCreate(const char* lbname) { lbRegistry.addCompiletimeBalancer(lbname); }

// default is to show the helper
void LBRegisterBalancer(std::string name, LBCreateFn fn, LBAllocFn afn, std::string help,
                        bool shown)
{
  lbRegistry.addEntry(name, fn, afn, help, shown);
}

LBAllocFn getLBAllocFn(const char* lbname) { return lbRegistry.getLBAllocFn(lbname); }

// create a load balancer group using the strategy name
static void createLoadBalancer(const std::string& lbname, const char* legacybalancer = nullptr)
{
  LBCreateFn fn = lbRegistry.search(lbname);
  if (!fn)
  {  // invalid lb name
    CmiPrintf("Abort: Unknown load balancer: '%s'!\n", lbname.c_str());
    lbRegistry.displayLBs();  // display help page
    if(lbname == "help")
      CkExit(0);
    else
      CkExit(1);
  }
  // invoke function to create load balancer
  int seqno = LBManagerObj()->getLoadbalancerTicket();
  fn(CkLBOptions(seqno, legacybalancer));
}

// mainchare
LBMgrInit::LBMgrInit(CkArgMsg* m)
{
#if CMK_LBDB_ON
  _lbmgr = CProxy_LBManager::ckNew();
  // An application main chare that ran before this one asked for asynchronous
  // balancing: tell every PE now that the group exists.
  if (pendingAsyncRequest >= 0)
    CProxy_LBManager(_lbmgr).setAsyncMode(pendingAsyncRequest != 0);

  // runtime specified load balancer
  if (!lbRegistry.runtime_lbs.empty())
  {
    for (int i = 0; i < lbRegistry.runtime_lbs.size(); i++)
    {
      // If this is a legacy TreeLB, pass in the legacy LB name
      const char* legacybalancer = lbRegistry.legacy_runtime_treelbs.count(i) > 0
                                       ? lbRegistry.legacy_runtime_treelbs[i]
                                       : nullptr;
      createLoadBalancer(lbRegistry.runtime_lbs[i], legacybalancer);
    }
  }
  else if (!lbRegistry.compile_lbs.empty())
  {
    for (const auto& balancer : lbRegistry.compile_lbs)
    {
      createLoadBalancer(balancer);
    }
  }

  // After the balancers: the ones that use the communication graph turn it on.
  if (_lb_args.traceComm() == 0 && !quietModeRequested)
    CkPrintf("CharmLB> Load balancing instrumentation for communication is off.\n");

  // +LBEvacuateOnly: only GreedyRefineCentralLB reads it.
  if (_lb_args.evacuateOnly())
  {
    const std::vector<const char*>& lbs =
        lbRegistry.runtime_lbs.empty() ? lbRegistry.compile_lbs : lbRegistry.runtime_lbs;
    for (int i = 0; i < (int)lbs.size(); i++)
      if (strcmp(lbs[i], "GreedyRefineCentralLB") != 0)
      {
        const bool legacy = !lbRegistry.runtime_lbs.empty() &&
                            lbRegistry.legacy_runtime_treelbs.count(i) > 0;
        CkPrintf("CharmLB> Warning: +LBEvacuateOnly has no effect on %s%s%s%s; only "
                 "GreedyRefineCentralLB uses it.\n",
                 lbs[i], legacy ? " (" : "",
                 legacy ? lbRegistry.legacy_runtime_treelbs[i] : "", legacy ? ")" : "");
      }
  }

  // simulation mode
  if (LBSimulation::doSimulation)
  {
    CmiPrintf("Charm++> Entering Load Balancer Simulation Mode ... \n");
    CProxy_LBManager(_lbmgr).ckLocalBranch()->StartLB();
  }
#endif
  delete m;
}

// called from init.C
void _loadbalancerInit()
{
  CkpvInitialize(bool, lbmanagerInited);
  CkpvAccess(lbmanagerInited) = false;

  CkpvInitialize(int, _lbStepRequested);
  CkpvAccess(_lbStepRequested) = 0;
  CkpvInitialize(int, _lbStepPeriod);
  CkpvAccess(_lbStepPeriod) = 0;
  CkpvInitialize(int, _lbStepTentative);
  CkpvAccess(_lbStepTentative) = 0;
  CkpvInitialize(std::vector<CkCallback>*, _rescaleOnRequest);
  CkpvAccess(_rescaleOnRequest) = new std::vector<CkCallback>();
  CkpvInitialize(std::vector<CkCallback>*, _rescaleOnExpired);
  CkpvAccess(_rescaleOnExpired) = new std::vector<CkCallback>();

  CkpvInitialize(LBUserDataLayout, lbobjdatalayout);
  CkpvInitialize(int, _lb_obj_index);
  CkpvAccess(_lb_obj_index) = -1;

  char** argv = CkGetArgv();
  char* balancer = NULL;
  CmiArgGroup("Charm++", "Load Balancer");

  CmiGetArgStringDesc(argv, "+TreeLBFile", &_lb_args.treeLBFile(), "TreeLB config file");

  // turn on MetaBalancer if set
  _lb_args.metaLbOn() = CmiGetArgFlagDesc(argv, "+MetaLB", "Turn on MetaBalancer");
  CmiGetArgStringDesc(argv, "+MetaLBModelDir", &_lb_args.metaLbModelDir(),
                      "Use this directory to read model for MetaLB");
  _lb_args.metaLbGpuTrigger() = CmiGetArgFlagDesc(
      argv, "+MetaLBGpuTrigger", "MetaBalancer triggers on per-device GPU load imbalance");
  CmiGetArgDoubleDesc(argv, "+MetaLBGpuTolerance", &_lb_args.metaLbGpuTolerance(),
                      "max/avg GPU device load above which MetaLB balances");
  if (_lb_args.metaLbGpuTolerance() <= 1.0) _lb_args.metaLbGpuTolerance() = 1.1;

  if (_lb_args.metaLbOn() && _lb_args.metaLbModelDir() != nullptr)
  {
#if CMK_USE_ZLIB
    if (CkMyRank() == 0)
    {
      lbRegistry.addRuntimeBalancer("TreeLB");
      lbNames.push_back("Greedy");
      lbNames.push_back("GreedyRefine");
      lbNames.push_back("DistributedLB");
      lbNames.push_back("RefineA");
      lbNames.push_back("Hybrid");
      lbNames.push_back("MetisLB");
      // As for MetisLB, switchLoadbalancer does nothing for these two.
      lbNames.push_back("GreedyCentralLB");
      lbNames.push_back("GreedyRefineCentralLB");
      if (CkMyPe() == 0)
      {
        if (CmiGetArgStringDesc(argv, "+balancer", &balancer, "Use this load balancer"))
          CkPrintf(
              "Warning: Ignoring the +balancer option, since Meta-Balancer's model-based "
              "load balancer selection is enabled.\n");
        CkPrintf(
            "Warning: Automatic strategy selection in MetaLB is activated. This is an "
            "experimental feature.\n");
      }
      while (CmiGetArgStringDesc(argv, "+balancer", &balancer, "Use this load balancer"))
        ;
    }
#else
    if (CkMyPe() == 0)
      CkAbort(
          "MetaLB random forest model not supported because Charm++ was built without "
          "zlib support.\n");
#endif
  }
  else
  {
    if (CkMyPe() == 0 && _lb_args.metaLbOn())
      CkPrintf(
          "Warning: MetaLB is activated. For Automatic strategy selection in MetaLB, "
          "pass directory of model files using +MetaLBModelDir.\n");
    if (CkMyRank() == 0)
    {
      while (CmiGetArgStringDesc(argv, "+balancer", &balancer, "Use this load balancer"))
      {
        bool isLegacyTreeLB = true;
        const char* legacyBalancer;
        if (strcmp(balancer, "GreedyLB") == 0)
          legacyBalancer = "Greedy";
        else if (strcmp(balancer, "GreedyRefineLB") == 0)
          legacyBalancer = "GreedyRefine";
        else if (strcmp(balancer, "RefineLB") == 0)
          legacyBalancer = "RefineA";
        else if (strcmp(balancer, "RandCentLB") == 0)
          legacyBalancer = "Random";
        else if (strcmp(balancer, "DummyLB") == 0)
          legacyBalancer = "Dummy";
        else if (strcmp(balancer, "RotateLB") == 0)
          legacyBalancer = "Rotate";
        else
        {
          lbRegistry.addRuntimeBalancer(balancer); /* lbRegistry is a static */
          isLegacyTreeLB = false;
        }

        if (isLegacyTreeLB)
        {
          lbRegistry.addRuntimeBalancer("TreeLB", legacyBalancer);
        }
      }
    }
    else
    {
      // For other ranks, consume the +balancer arguments to avoid spuriously
      // passing them to the application
      while (CmiGetArgStringDesc(argv, "+balancer", &balancer, "Use this load balancer"))
        ;
    }
  }

  CmiGetArgDoubleDesc(
      argv, "+DistLBTargetRatio", &_lb_args.targetRatio(),
      "The max/avg load ratio that DistributedLB will attempt to achieve");
  CmiGetArgIntDesc(argv, "+DistLBMaxPhases", &_lb_args.maxDistPhases(),
                   "The maximum number of phases that DistributedLB will attempt");

  // set up init value for LBPeriod time in seconds
  // it can also be set by calling LBSetPeriod/LBManager::SetLBPeriod
  CmiGetArgDoubleDesc(argv, "+LBPeriod", &_lb_args.lbperiod(),
                      "the minimum time period in seconds allowed for two consecutive "
                      "automatic load balancing");
  _lb_args.loop() = CmiGetArgFlagDesc(argv, "+LBLoop",
                                      "Use multiple load balancing strategies in loop");

  // now called in cldb.C: CldModuleGeneralInit()
  // registerLBTopos();
  CmiGetArgStringDesc(argv, "+LBTopo", &_lbtopo, "define load balancing topology");

  /**************** FUTURE PREDICTOR ****************/
  _lb_predict = CmiGetArgFlagDesc(argv, "+LBPredictor", "Turn on LB future predictor");
  CmiGetArgIntDesc(argv, "+LBPredictorDelay", &_lb_predict_delay,
                   "Number of balance steps before learning a model");
  CmiGetArgIntDesc(argv, "+LBPredictorWindow", &_lb_predict_window,
                   "Number of steps to use to learn a model");
  if (_lb_predict_window < _lb_predict_delay)
  {
    CmiPrintf(
        "LB> [%d] Argument LBPredictorWindow (%d) less than LBPredictorDelay (%d) , "
        "fixing\n",
        CkMyPe(), _lb_predict_window, _lb_predict_delay);
    _lb_predict_delay = _lb_predict_window;
  }

  /******************* SIMULATION *******************/
  // get the step number at which to dump the LB database
  CmiGetArgIntDesc(argv, "+LBVersion", &_lb_args.lbversion(),
                   "LB database file version number");
  CmiGetArgIntDesc(argv, "+LBCentPE", &_lb_args.central_pe(), "CentralLB processor");
  // The option is the job's, which sends the PE with its state (ckrescale.C).
  if (CmiRescaleJoining()) _lb_args.central_pe() = 0;
  if (_lb_args.central_pe() < 0 || _lb_args.central_pe() >= CkNumPes())
    CmiAbort("+LBCentPE %d is not a PE of this run (0 to %d)\n", _lb_args.central_pe(),
             CkNumPes() - 1);
  CmiGetArgIntDesc(argv, "+LBForceBatches", &_lb_args.forceBatches(),
                   "CentralLB runs every decision's moves in this many batches (for tests)");
  CmiGetArgIntDesc(argv, "+LBTestDevices", &_lb_args.testDevices(),
                   "Without GPUs, the central strategies see the PEs in this many "
                   "device groups (for tests)");
#if CMK_GPU
  if (_lb_args.testDevices() > 0 && CkMyPe() == 0)
    CmiPrintf("CharmLB> +LBTestDevices is for builds without GPUs; this build groups the "
              "PEs by their GPUs and ignores it\n");
#endif
  CmiGetArgIntDesc(argv, "+LBPercentMovesAllowed", &_lb_args.percentMovesAllowed(),
                   "For the greedy-refine balancers, the percentage of chares that can be moved");
  CmiGetArgDoubleDesc(argv, "+LBGreedyRefineTolerance", &_lb_args.greedyRefineTolerance(),
                      "For the greedy-refine balancers, how far above plain greedy's max load to "
                      "allow in exchange for fewer migrations (1.1 = 10% higher, the default). 0 or below runs the parameter search instead");
  _lb_args.evacuateOnly() =
      CmiGetArgFlagDesc(argv, "+LBEvacuateOnly",
                        "For GreedyRefineCentralLB, while a migratable object is on an "
                        "unavailable PE, move only the objects on unavailable PEs");
  bool _lb_dump_activated = false;
  if (CmiGetArgIntDesc(argv, "+LBDump", &LBSimulation::dumpStep,
                       "Dump the LB state from this step"))
    _lb_dump_activated = true;
  if (_lb_dump_activated && LBSimulation::dumpStep < 0)
  {
    CmiPrintf("LB> Argument LBDump (%d) negative, setting to 0\n",
              LBSimulation::dumpStep);
    LBSimulation::dumpStep = 0;
  }
  CmiGetArgIntDesc(argv, "+LBDumpSteps", &LBSimulation::dumpStepSize,
                   "Dump the LB state for this amount of steps");
  if (LBSimulation::dumpStepSize <= 0)
  {
    CmiPrintf("LB> Argument LBDumpSteps (%d) too small, setting to 1\n",
              LBSimulation::dumpStepSize);
    LBSimulation::dumpStepSize = 1;
  }
  CmiGetArgStringDesc(argv, "+LBDumpFile", &LBSimulation::dumpFile,
                      "Set the LB state file name");
  // get the simulation flag and number. Now the flag can also be avoided by the presence
  // of the number
  LBSimulation::doSimulation =
      CmiGetArgIntDesc(argv, "+LBSim", &LBSimulation::simStep,
                       "Read LB state from LBDumpFile since this step");
  // check for stupid LBSim parameter
  if (LBSimulation::doSimulation && LBSimulation::simStep < 0)
  {
    CkAbort("LB> Argument LBSim (%d) invalid, should be >= 0\n", LBSimulation::simStep);
    return;
  }
  CmiGetArgIntDesc(argv, "+LBSimSteps", &LBSimulation::simStepSize,
                   "Read LB state for this number of steps");
  if (LBSimulation::simStepSize <= 0)
  {
    CmiPrintf("LB> Argument LBSimSteps (%d) too small, setting to 1\n",
              LBSimulation::simStepSize);
    LBSimulation::simStepSize = 1;
  }

  LBSimulation::simProcs = 0;
  CmiGetArgIntDesc(argv, "+LBSimProcs", &LBSimulation::simProcs,
                   "Number of target processors.");

  LBSimulation::showDecisionsOnly =
      CmiGetArgFlagDesc(argv, "+LBShowDecisions",
                        "Write to File: Load Balancing Object to Processor Map decisions "
                        "during LB Simulation");

  // Asynchronous load balancing: AtSyncStart() returns without waiting for the
  // step it joins, and AtSyncWait() is the separate rendezvous for its
  // completion.
  _lb_args.lbAsync() = CmiGetArgFlagDesc(
      argv, "+LBAsync",
      "AtSyncStart returns immediately; AtSyncWait waits for the step's migrations");
  _lb_args.asyncFromFlag() = _lb_args.lbAsync();
  _lb_args.lbPeerDecision() = CmiGetArgFlagDesc(
      argv, "+LBPeerDecision",
      "Send each PE only the moves of a centralized decision it is the source of, "
      "instead of broadcasting the whole decision");
  // Forced under +LBAsync: a location-update broadcast can race a migration
  // made while the application runs, and a device zerocopy sender reading the
  // stale entry picks its transfer mode for the process the element just left
  // -- a MEMCPY chosen that way hands the receiver a pointer into an address
  // space it cannot read. The price is that a bystander keeps a stale entry
  // and pays the forwarding hop until the location repair reaches it, so an
  // application that sends nothing device-to-device can opt out with
  // CHARM_LB_ASYNC_NO_PEER_DECISION=1.
  if (_lb_args.lbAsync() && getenv("CHARM_LB_ASYNC_NO_PEER_DECISION") == NULL)
    _lb_args.lbPeerDecision() = true;
  CmiGetArgIntDesc(argv, "+LBScatterThreshold", &_lb_args.scatterThreshold(),
                   "With +LBPeerDecision, a span of at most this many PEs gets the "
                   "decision by broadcast rather than by scatter (default 32)");
  if (_lb_args.scatterThreshold() < 1) _lb_args.scatterThreshold() = 1;

  // Synchronized resume is the default; +LBSyncResume is accepted as a no-op
  // and +LBNoSyncResume opts out to per-PE resume.
  const bool optSyncResume = CmiGetArgFlagDesc(
      argv, "+LBSyncResume",
      "LB performs a barrier after migration is finished (default)");
  const bool optNoSyncResume = CmiGetArgFlagDesc(
      argv, "+LBNoSyncResume",
      "Let each PE resume after its own migrations without a global barrier");
  if (optSyncResume && optNoSyncResume)
    CmiAbort("Charm++: +LBSyncResume and +LBNoSyncResume cannot both be specified\n");
  _lb_args.syncResume() = !optNoSyncResume;
  // AtSyncWait() requires every PE to resume together; +LBAsync therefore
  // cannot be combined with +LBNoSyncResume.
  if (_lb_args.lbAsync() && optNoSyncResume)
    CmiAbort("Charm++: +LBAsync cannot be combined with +LBNoSyncResume [combo M93]\n");

  CmiGetArgIntDesc(argv, "+rescale_max_postponements", &_lb_args.rescaleMaxPostponements(),
                   "Load balancing steps at which a rescale request may be postponed before "
                   "it is refused (default 10)");
  if (_lb_args.rescaleMaxPostponements() < 1) _lb_args.rescaleMaxPostponements() = 1;
  // A test option, not in the manual (doc/internals/rescale.md).
  _lb_args.rescaleTestEvacuate() =
      CmiGetArgFlagDesc(argv, "+rescale_test_evacuate",
                        "A rescale request may drop PEs; its step empties them and the PE count "
                        "stays (test option)");

  CmiGetArgDoubleDesc(argv, "+LBStallReportDelay", &_lb_args.stallReportDelay(),
                      "Seconds a load balancing step may wait for its migrations before the "
                      "stall reports print (default 120, 10 with +LBDebug)");

  // both +LBDebug and +LBDebug level should work
  if (!CmiGetArgIntDesc(argv, "+LBDebug", &_lb_args.debug(),
                        "Turn on LB debugging printouts"))
    _lb_args.debug() =
        CmiGetArgFlagDesc(argv, "+LBDebug", "Turn on LB debugging printouts");

  // ask to print summary/quality of load balancer
  _lb_args.printSummary() =
      CmiGetArgFlagDesc(argv, "+LBPrintSummary", "Print load balancing result summary");

  // to ignore baclground load
  _lb_args.ignoreBgLoad() = CmiGetArgFlagDesc(
      argv, "+LBNoBackground", "Load balancer ignores the background load.");
  _lb_args.migObjOnly() = CmiGetArgFlagDesc(
      argv, "+LBObjOnly", "Only load balancing migratable objects, ignoring all others.");
  if (_lb_args.migObjOnly()) _lb_args.ignoreBgLoad() = true;

  // assume all CPUs are identical
  _lb_args.testPeSpeed() =
      CmiGetArgFlagDesc(argv, "+LBTestPESpeed", "Load balancer test all CPUs speed.");
  _lb_args.samePeSpeed() = CmiGetArgFlagDesc(
      argv, "+LBSameCpus", "Load balancer assumes all CPUs are of same speed.");
  // For tests: every PE reports this speed instead of a measured one, so that a
  // decision under +LBTestPESpeed does not depend on how fast the machine ran.
  if (CmiGetArgIntDesc(argv, "+LBTestPESpeedValue", &_lb_args.testPeSpeedValue(),
                       "For tests: as +LBTestPESpeed, with this speed on every PE "
                       "instead of a measured one"))
  {
    if (_lb_args.testPeSpeedValue() < 1) CmiAbort("+LBTestPESpeedValue must be at least 1\n");
    _lb_args.testPeSpeed() = true;
    _lb_args.samePeSpeed() = false;
  }
  if (!_lb_args.testPeSpeed()) _lb_args.samePeSpeed() = true;

  _lb_args.useCpuTime() = CmiGetArgFlagDesc(
      argv, "+LBUseCpuTime", "Load balancer uses CPU time instead of wallclock time.");

  // turn instrumentation off at startup
  _lb_args.statsOn() =
      !CmiGetArgFlagDesc(argv, "+LBOff", "Turn load balancer instrumentation off");

  // turn instrumentation of communication on at startup
  _lb_args.traceComm() = CmiGetArgFlagDesc(
    argv, "+LBCommOn", "Turn load balancer instrumentation of communication on");
  // Three users of the communication data besides the balancers: MetaBalancer's
  // model takes features from it, +LBDump writes it for any balancer to read, and
  // +LBPrintSummary counts the messages between PEs.
  if ((_lb_args.metaLbOn() && _lb_args.metaLbModelDir() != nullptr) || _lb_dump_activated ||
      _lb_args.printSummary())
    _lb_args.traceComm() = true;

  // +LBCommOff is deprecated as instrumentation of communication is off by default
  bool lbcommOff = CmiGetArgFlagDesc(
      argv, "+LBCommOff", "(No-op) Turn load balancer instrumentation of communication off");
  if(CkMyPe()==0 && lbcommOff)
    CmiPrintf("Warning: Ignoring the deprecated +LBCommOff option as communication is off by default.\n");

  _lb_args.diffusionGpuDim() = CmiGetArgFlagDesc(
      argv, "+LBDiffusionGpuDim",
      "Balance device occupancy across nodes/GPU groups (default: whichever dimension binds)");
  _lb_args.diffusionHostDim() = CmiGetArgFlagDesc(
      argv, "+LBDiffusionHostDim",
      "Balance host time across nodes/GPU groups (default: whichever dimension binds)");
  CmiGetArgDoubleDesc(argv, "+LBLoadVectorAbove", &_lb_args.loadVectorAbove(),
                      "Balance both load dimensions (host time and device occupancy) when neither "
                      "has slack below this fraction of the binding one (default 0.5; >1 never)");
  // Transfer-cost table for MetisLB's cross-group edges and DiffusionLB's
  // moves between processes; without it, MetisLB uses the built-in table and
  // DiffusionLB prices nothing.
  CmiGetArgStringDesc(argv, "+LBCostConfig", (char**)&_lb_args.costConfig(),
                      "Path to the transfer-cost table MetisLB and DiffusionLB price transfers with");
  CmiGetArgIntDesc(argv, "+LBDiffusionNumNbors", &_lb_args.diffusionNumNbors(),
                   "DiffusionLB neighbours per process, chosen by the bytes its objects send (default 6); processes that send nothing get neighbours around them, and a few edges may be added to connect the graph");
  CmiGetArgDoubleDesc(argv, "+LBDiffusionBeta", &_lb_args.diffusionBeta(),
                      "DiffusionLB second-order momentum of the rounds, in [1,2) (default 1.0: first order)");
  CmiGetArgDoubleDesc(argv, "+LBDiffusionMinImbalance", &_lb_args.diffusionMinImbalance(),
                      "DiffusionLB leaves an imbalance between processes below this fraction of the mean alone (default 0.10)");
  CmiGetArgDoubleDesc(argv, "+LBDiffusionMaxMoveFrac", &_lb_args.diffusionMaxMoveFrac(),
                      "DiffusionLB moves at most this fraction of a process's migratable load to other processes per step (default 1.0)");
  CmiGetArgDoubleDesc(argv, "+LBDiffusionWithinTolerance", &_lb_args.diffusionWithinTolerance(),
                      "DiffusionLB keeps an object on its PE while the PE stays within this fraction above its process's mean (default 0.03)");

  // set alpha and beta
  _lb_args.alpha() = PER_MESSAGE_SEND_OVERHEAD_DEFAULT;
  _lb_args.beta() = PER_BYTE_SEND_OVERHEAD_DEFAULT;
  CmiGetArgDoubleDesc(argv, "+LBAlpha", &_lb_args.alpha(), "per message send overhead");
  CmiGetArgDoubleDesc(argv, "+LBBeta", &_lb_args.beta(), "per byte send overhead");

  if (CkMyPe() == 0)
  {
    if (_lb_args.debug())
    {
      CmiPrintf("CharmLB> Verbose level %d, load balancing period: %g seconds\n",
                _lb_args.debug(), _lb_args.lbperiod());
    }
    if (_lb_args.debug() > 1)
    {
      CmiPrintf("CharmLB> Topology %s alpha: %es beta: %es.\n", _lbtopo, _lb_args.alpha(),
                _lb_args.beta());
    }
    if (_lb_args.printSummary())
      CmiPrintf("CharmLB> Load balancer print summary of load balancing result.\n");
    if (_lb_args.ignoreBgLoad())
      CmiPrintf("CharmLB> Load balancer ignores processor background load.\n");
    if (_lb_args.samePeSpeed())
      CmiPrintf("CharmLB> Load balancer assumes all CPUs are same.\n");
    if (_lb_args.useCpuTime())
      CmiPrintf("CharmLB> Load balancer uses CPU time instead of wallclock time.\n");
    if (LBSimulation::doSimulation)
      CmiPrintf(
          "CharmLB> Load balancer running in simulation mode on file '%s' version %d.\n",
          LBSimulation::dumpFile, _lb_args.lbversion());
    if (_lb_args.statsOn() == 0)
      CkPrintf("CharmLB> Load balancing instrumentation is off.\n");
    if (_lb_args.migObjOnly())
      CkPrintf("LB> Load balancing strategy ignores non-migratable objects.\n");
  }
}

bool LBManager::manualOn = false;
std::vector<char> LBManager::avail_vector;
CmiNodeLock avail_vector_lock;

void LBManager::initnodeFn()
{
  int num_proc = CkNumPes();
  avail_vector.assign(num_proc, 1);
  avail_vector_lock = CmiCreateLock();

  _registerCommandLineOpt("+balancer");
  _registerCommandLineOpt("+LBPeriod");
  _registerCommandLineOpt("+TreeLBFile");
  _registerCommandLineOpt("+LBLoop");
  _registerCommandLineOpt("+LBTopo");
  _registerCommandLineOpt("+LBPredictor");
  _registerCommandLineOpt("+LBPredictorDelay");
  _registerCommandLineOpt("+LBPredictorWindow");
  _registerCommandLineOpt("+LBVersion");
  _registerCommandLineOpt("+LBCentPE");
  _registerCommandLineOpt("+LBForceBatches");
  _registerCommandLineOpt("+LBTestDevices");
  _registerCommandLineOpt("+LBPercentMovesAllowed");
  _registerCommandLineOpt("+LBEvacuateOnly");
  _registerCommandLineOpt("+LBDump");
  _registerCommandLineOpt("+LBDumpSteps");
  _registerCommandLineOpt("+LBDumpFile");
  _registerCommandLineOpt("+LBSim");
  _registerCommandLineOpt("+LBSimSteps");
  _registerCommandLineOpt("+LBSimProcs");
  _registerCommandLineOpt("+LBShowDecisions");
  _registerCommandLineOpt("+LBSyncResume");
  _registerCommandLineOpt("+LBNoSyncResume");
  _registerCommandLineOpt("+LBAsync");
  _registerCommandLineOpt("+LBPeerDecision");
  _registerCommandLineOpt("+LBScatterThreshold");
  _registerCommandLineOpt("+LBDebug");
  _registerCommandLineOpt("+LBStallReportDelay");
  _registerCommandLineOpt("+rescale_max_postponements");
  _registerCommandLineOpt("+rescale_test_evacuate");
  _registerCommandLineOpt("+LBPrintSummary");
  _registerCommandLineOpt("+LBNoBackground");
  _registerCommandLineOpt("+LBObjOnly");
  _registerCommandLineOpt("+LBTestPESpeed");
  _registerCommandLineOpt("+LBTestPESpeedValue");
  _registerCommandLineOpt("+LBSameCpus");
  _registerCommandLineOpt("+LBUseCpuTime");
  _registerCommandLineOpt("+LBOff");
  _registerCommandLineOpt("+LBCommOn");
  _registerCommandLineOpt("+LBCommOff");
  _registerCommandLineOpt("+LBDiffusionGpuDim");
  _registerCommandLineOpt("+LBDiffusionHostDim");
  _registerCommandLineOpt("+LBLoadVectorAbove");
  _registerCommandLineOpt("+LBCostConfig");
  _registerCommandLineOpt("+LBDiffusionNumNbors");
  _registerCommandLineOpt("+LBDiffusionBeta");
  _registerCommandLineOpt("+LBDiffusionMinImbalance");
  _registerCommandLineOpt("+LBDiffusionMaxMoveFrac");
  _registerCommandLineOpt("+LBDiffusionWithinTolerance");
  _registerCommandLineOpt("+MetaLB");
  _registerCommandLineOpt("+MetaLBGpuTrigger");
  _registerCommandLineOpt("+MetaLBGpuTolerance");
  _registerCommandLineOpt("+LBAlpha");
  _registerCommandLineOpt("+LBBeta");
}

void LBManager::InvokeLB()
{
  if (loadbalancers.size() > 0)
  {
    loadbalancers[currentLBIndex]->InvokeLB();
  }
  else
  {
    ResumeClients();
  }
}

// Called at end of each load balancing cycle
void LBManager::periodicLB(void* in)
{
  auto* const manager = static_cast<LBManager*>(in);
  manager->isPeriodicQueued = false;
  manager->InvokeLB();
}

void LBManager::setTimer()
{
  if (!isPeriodicQueued)
  {
    isPeriodicQueued = true;
    CcdCallFnAfterOnPE((CcdVoidFn)periodicLB, (void*)this, 1000 * _lb_args.lbperiod(),
                       CkMyPe());
  }
}

static void rescaleCcsInit();

// called my constructor
void LBManager::init(void)
{
  mystep = 0;
  decided_avail.assign(CkNumPes(), 1);
  chare_count = 0;
  metabalancer = nullptr;
  lbdb_obj = new LBDatabase();
  currentLBIndex = 0;
#if CMK_LB_CPUTIMER
  obj_cputime = 0;
#endif
  useBarrier = true;
  predictCBFn = nullptr;
  startLBFn_count = 0;

  CkpvAccess(lbmanagerInited) = true;
#if CMK_LBDB_ON
  if (manualOn) TurnManualLBOn();
  // Move-ledger and arrival stall reports; a few loads per second while no
  // step is waiting.
  CcdCallOnConditionKeep(CcdPERIODIC_1second, (CcdCondFn)ledgerWatch, this);
#if CMK_CUDA
  hapiCuptiSetAsyncLB(_lb_args.lbAsync());
#endif
#endif
  objLoadsCollecting = false;
  // Registered through the C-level table, which exists since ConverseInit:
  // the CkCallback form broadcasts to the callback group, which is not
  // created yet when this group is constructed.
  if (CkMyPe() == 0)
  {
    CcsRegisterHandler("LBObjLoads", (CmiHandler)LBObjLoadsCcsHandler);
    rescaleCcsInit();
  }

  if (_lb_args.lbperiod() > 0.0)
  {
    setTimer();
  }
  else
  {
    CkSyncBarrier::object()->addReceiver([this](void) { this->InvokeLB(); });
  }
}

/* CCS handler "LBObjLoads": a snapshot of the load database on every PE.

   Reply, in the job's native byte order: int32 numPes, then one record per
   PE in reduction order (the pe field says which):
     int32 pe, double wallNow, double totalWall, double idleWall, int32 nObjs,
     nObjs x { uint64 objId, int32 omGroupIdx, double objWall, uint8 migratable }
   The times are the database's cumulative values since the last ClearLoads
   (a load-balancing step); a client takes differences between snapshots. */
/* Converse-level CCS handler on PE 0: take the reply token and hand the
   request to the local LBManager branch. */
void LBObjLoadsCcsHandler(char* msg)
{
  CcsDelayedReply token = CcsDelayReply();
  CmiFree(msg);
  LBManager::Object()->objLoadsRequest(token);
}

void LBManager::objLoadsRequest(const CcsDelayedReply& token)
{
  objLoadsReplies.push_back(token);
  if (!objLoadsCollecting)
  {
    objLoadsCollecting = true;
    thisProxy.collectObjLoads();
  }
}

void LBManager::collectObjLoads()
{
  // Reports what the database holds and never switches the
  // instrumentation on or off: that is the program's decision
  // (LBTurnInstrumentOn/Off, +LBOff). A program linked -tracemode
  // utilization also answers "CkPerfObjLoads", the same layout from the
  // trace events, which does not depend on this switch.
  std::vector<char> buf;
  auto put = [&buf](const void* p, size_t n) {
    buf.insert(buf.end(), (const char*)p, (const char*)p + n);
  };
  int pe = CkMyPe();
  double now = CkWallTimer();
  LBRealType totalWall = 0, totalCpu = 0, idle = 0, bgWall = 0, bgCpu = 0;
  lbdb_obj->GetTime(&totalWall, &totalCpu, &idle, &bgWall, &bgCpu);
  double tw = totalWall, id = idle;
  const auto& objs = lbdb_obj->getObjs();
  int n = 0;
  for (const auto& e : objs)
    if (e.obj) n++;
  put(&pe, sizeof(int));
  put(&now, sizeof(double));
  put(&tw, sizeof(double));
  put(&id, sizeof(double));
  put(&n, sizeof(int));
  for (const auto& e : objs)
  {
    if (!e.obj) continue;
    const LDObjData& d = e.obj->ObjData();
    CmiUInt8 objId = d.objID();
    int om = d.omID().id.idx;
    double w = d.wallTime;
    unsigned char mig = d.migratable ? 1 : 0;
    put(&objId, sizeof(CmiUInt8));
    put(&om, sizeof(int));
    put(&w, sizeof(double));
    put(&mig, 1);
  }
  contribute(buf.size(), buf.data(), CkReduction::concat,
             CkCallback(CkIndex_LBManager::objLoadsCollected(NULL), thisProxy[0]));
}

void LBManager::objLoadsCollected(CkReductionMsg* m)
{
  int npes = CkNumPes();
  std::vector<char> out(sizeof(int) + m->getSize());
  memcpy(out.data(), &npes, sizeof(int));
  memcpy(out.data() + sizeof(int), m->getData(), m->getSize());
  for (const CcsDelayedReply& r : objLoadsReplies)
    CcsSendDelayedReply(r, (int)out.size(), out.data());
  objLoadsReplies.clear();
  objLoadsCollecting = false;
  delete m;
}

int LBManager::AddStartLBFn(std::function<void()> fn)
{
  // Save startLB function
  StartLBCB* callbk = new StartLBCB;

  callbk->fn = fn;
  callbk->on = true;
  startLBFnList.push_back(callbk);
  startLBFn_count++;
  return startLBFnList.size() - 1;
}

void LBManager::RemoveStartLBFn(int handle)
{
  StartLBCB* callbk = startLBFnList[handle];
  if (callbk)
  {
    delete callbk;
    startLBFnList[handle] = nullptr;
    startLBFn_count--;
  }
}

void LBManager::StartLB()
{
  if (startLBFn_count == 0)
  {
    CmiAbort("StartLB is not supported in this LB");
  }
  for (int i = 0; i < startLBFnList.size(); i++)
  {
    StartLBCB* startLBFn = startLBFnList[i];
    if (startLBFn && startLBFn->on) startLBFn->fn();
  }
}

int LBManager::AddMigrationDoneFn(std::function<void()> fn)
{
  // Save migrationDone callback function
  MigrationDoneCB* callbk = new MigrationDoneCB;

  callbk->fn = fn;
  migrationDoneCBList.push_back(callbk);
  return migrationDoneCBList.size() - 1;
}

void LBManager::RemoveMigrationDoneFn(int handle)
{
  MigrationDoneCB* callbk = migrationDoneCBList[handle];
  if (callbk)
  {
    delete callbk;
    migrationDoneCBList[handle] = nullptr;
  }
}

void LBManager::MigrationDone()
{
  for (int i = 0; i < migrationDoneCBList.size(); i++)
  {
    MigrationDoneCB* callbk = migrationDoneCBList[i];
    if (callbk) callbk->fn();
  }
}

void LBManager::DumpDatabase()
{
#ifdef DEBUG
  CmiPrintf("Database contains %d object managers\n", omCount);
  CmiPrintf("Database contains %d objects\n", objs.size());
#endif
}

void LBManager::Migrated(LDObjHandle h, int waitBarrier)
{
  // Object migrated, inform load balancers
  if (loadbalancers.size() > 0) loadbalancers[currentLBIndex]->Migrated(waitBarrier);
}

void LBManager::OrderedMoveDropped(int toPe, int waitBarrier, int lbIndex)
{
  // To the balancer that ordered the move, not the current one.
  if (lbIndex >= 0 && lbIndex < (int)loadbalancers.size() && loadbalancers[lbIndex])
    loadbalancers[lbIndex]->MoveDropped(toPe, waitBarrier);
}

// ---- Move ledger (see LBManager.h for the contract) --------------------------

void LBManager::ledgerOpen(int step)
{
  if (ledgerActive)
    CkAbort("[%d] LBManager: move ledger for step %d opened while step %d is "
            "still draining (%zu moves outstanding): overlapping balancer steps\n",
            CkMyPe(), step, ledgerStep, ledgerEntries.size());
  ledgerEntries.clear();
  ledgerRecording = true;
  ledgerActive = true;
  ledgerClosed = false;
  ledgerStep = step;
  ledgerOpenTime = ledgerLastWarn = CkWallTimer();
  ledgerDoneFn = nullptr;
  stampStepOrders(ledgerOpenTime);
}

// The first call of a step keeps its time, so a batched step keeps its first
// batch's. The name is taken here: TreeLB switches to the next +balancer entry
// before its resume.
void LBManager::stampStepOrders(double t)
{
  if (stepOrdersAt >= 0 || CkMyPe() != 0 || !_lb_args.debug()) return;
  stepOrdersAt = t;
  stepOrdersLb = loadbalancers[currentLBIndex]->lbName();
}

int LBManager::ledgerRecord(int locMgr, CmiUInt8 id, int toPe)
{
  if (!ledgerRecording) return -1;
  // A second decision for the same element in one step is still one move:
  // keep one entry.
  ledgerEntries[std::make_pair(locMgr, id)] = toPe;
  return ledgerStep;
}

void LBManager::ledgerClose(std::function<void()> done)
{
  if (!ledgerActive)
  {
    // Never opened: nothing to wait for.
    done();
    return;
  }
  ledgerRecording = false;
  ledgerClosed = true;
  ledgerDoneFn = std::move(done);
  maybeFireLedger();
}

void LBManager::ledgerRetire(int locMgr, CmiUInt8 id, int step)
{
  auto it = ledgerEntries.find(std::make_pair(locMgr, id));
  if (!ledgerActive || it == ledgerEntries.end() || step != ledgerStep)
    CkAbort("[%d] LBManager: move-ledger ack for element %llu (location manager %d) "
            "of step %d matches nothing here (ledger %s, step %d, %zu outstanding): "
            "a duplicate registration ack or a straggler from another step\n",
            CkMyPe(), (unsigned long long)id, locMgr, step,
            ledgerActive ? "active" : "inactive", ledgerStep, ledgerEntries.size());
  ledgerEntries.erase(it);
  maybeFireLedger();
}

void LBManager::ledgerRetireLocal(int locMgr, CmiUInt8 id, const char* why)
{
  auto it = ledgerEntries.find(std::make_pair(locMgr, id));
  if (it == ledgerEntries.end()) return;
  if (_lb_args.debug())
    CkPrintf("[%d] LBManager: retiring the move of element %llu here (%s); no "
             "destination will ack it\n",
             CkMyPe(), (unsigned long long)id, why);
  ledgerEntries.erase(it);
  maybeFireLedger();
}

void LBManager::maybeFireLedger()
{
  if (!ledgerActive || !ledgerClosed || !ledgerEntries.empty()) return;
  ledgerActive = false;
  ledgerClosed = false;
  std::function<void()> fn;
  fn.swap(ledgerDoneFn);
  if (fn) fn();
}

// The wait before a stall report: +LBStallReportDelay, else 120 s (10 s with
// +LBDebug).
static double stallReportDelay()
{
  const double d = _lb_args.stallReportDelay();
  return d >= 0 ? d : (_lb_args.debug() ? 10.0 : 120.0);
}

// Once a second: a ledger that stays non-empty is a step that cannot resume,
// and it can name the moves holding it. Reported every ten seconds.
void LBManager::ledgerWatch(void* arg)
{
  LBManager* mgr = (LBManager*)arg;
  mgr->arrivalWatch();
  if (!mgr->ledgerActive || mgr->ledgerEntries.empty() || quietModeRequested) return;
  // A slow step is not a stuck one: the report waits stallReportDelay(), then
  // repeats every minute (10 s with +LBDebug) while the ledger does not drain.
  const double now = CkWallTimer();
  const double first = stallReportDelay();
  const double every = _lb_args.debug() ? 10.0 : 60.0;
  if (now - mgr->ledgerOpenTime < first) return;
  if (mgr->ledgerLastWarn > mgr->ledgerOpenTime && now - mgr->ledgerLastWarn < every) return;
  mgr->ledgerLastWarn = now;
  CkPrintf("[%d] LBManager: step %d has %zu move(s) outstanding after %.0f s%s:\n",
           CkMyPe(), mgr->ledgerStep, mgr->ledgerEntries.size(),
           now - mgr->ledgerOpenTime,
           mgr->ledgerClosed ? "" : " (decision loop still open)");
  int shown = 0;
  for (const auto& kv : mgr->ledgerEntries)
  {
    if (++shown > 8)
    {
      CkPrintf("[%d]   ... and %zu more\n", CkMyPe(), mgr->ledgerEntries.size() - 8);
      break;
    }
    CkPrintf("[%d]   element %llu (location manager %d) -> PE %d\n", CkMyPe(),
             (unsigned long long)kv.first.second, kv.first.first, kv.second);
  }
  fflush(stdout);
}

// Once per step, after stallReportDelay(): the arrivals this PE waits for and
// the moves it ordered that have not left (CkReportHeldLBMoves). Only prints;
// a PE with neither looks again at the next second.
void LBManager::arrivalWatch()
{
  if (arrivalWaitSince < 0 || arrivalWaitReported || quietModeRequested) return;
  const double waited = CkWallTimer() - arrivalWaitSince;
  if (waited < stallReportDelay()) return;
  const BaseLB* lb =
      currentLBIndex < (int)loadbalancers.size() ? loadbalancers[currentLBIndex] : nullptr;
  const int arrivals = lb ? lb->outstandingArrivals() : 0;
  int waitedFor = 0;  // held moves the step waits for (not from AtSync(0))
  const int held = CkReportHeldLBMoves(0, &waitedFor);
  if (arrivals <= 0 && held == 0) return;
  arrivalWaitReported = true;
  char async[96] = "";
  if (held > waitedFor)
    snprintf(async, sizeof(async), " (%d joined with AtSync(0); the step does not wait for them)",
             held - waitedFor);
  CkPrintf("[%d] LBManager: step %d has not resumed after %.0f s; this PE waits for %d "
           "arrival(s) and holds %d move(s) the step ordered that have not left%s%s\n",
           CkMyPe(), arrivalWaitStep, waited, arrivals > 0 ? arrivals : 0, held, async,
           held ? ":" : "");
  CkReportHeldLBMoves(8);
  // A step that carries a rescale request resumes together under
  // +LBNoSyncResume too (CentralLB::RescaleStepDone).
  const bool rescale = step_rescale != 0;
  if ((_lb_args.syncResume() || rescale) && (arrivals > 0 || waitedFor > 0))
    CkPrintf("[%d]   no PE resumes until every move of the step has landed, so a move "
             "that leaves only after some ResumeFromSync never does; %s\n",
             CkMyPe(),
             rescale ? "this step carries a rescale request, which resumes every PE together "
                       "even under +LBNoSyncResume"
                     : "+LBNoSyncResume gives per-PE resume");
  fflush(stdout);
}

void LBManager::get_avail_vector(char* bitmap) const
{
  CmiAssert(bitmap);
  CmiLock(avail_vector_lock);
  std::copy(avail_vector.begin(), avail_vector.begin() + CkNumPes(), bitmap);
  CmiUnlock(avail_vector_lock);
}

void LBManager::get_avail_vector(std::vector<char>& bitmap) const
{
  CmiLock(avail_vector_lock);
  bitmap = avail_vector;
  CmiUnlock(avail_vector_lock);
}

void LBManager::set_avail_vector(const char* bitmap)
{
  CmiAssert(bitmap);
  const int num_proc = CkNumPes();
  if (CkMyPe() != 0) CkAbort("set_avail_vector must be called on PE 0, not on PE %d\n", CkMyPe());
  if (std::count(bitmap, bitmap + num_proc, 0) == num_proc)
    CkAbort("set_avail_vector: at least one PE must be available\n");
  CmiLock(avail_vector_lock);
  std::copy(bitmap, bitmap + num_proc, avail_vector.begin());
  CmiUnlock(avail_vector_lock);
}

void LBManager::set_avail_vector(const std::vector<char>& bitmap)
{
  const int num_proc = CkNumPes();
  if ((int)bitmap.size() < num_proc)
    CkAbort("set_avail_vector: the vector has %d entries, fewer than the %d PEs\n",
            (int)bitmap.size(), num_proc);
  set_avail_vector(bitmap.data());
}

void LBManager::stepAvailVector(std::vector<char>& bitmap) const
{
  get_avail_vector(bitmap);
  // Empty when none is pending. A step that follows a rescale carries no request.
  const std::vector<char>& keep = rescale_pending.keep;
  if (rescale_follow_up || keep.empty()) return;
  int available = 0;
  for (int pe = 0; pe < (int)bitmap.size(); pe++)
  {
    if (pe < (int)keep.size() && !keep[pe]) bitmap[pe] = 0;
    available += bitmap[pe] != 0;
  }
  if (available == 0)
    CkAbort("CkRescaleRequest: request %d drops every PE that "
            "set_avail_vector leaves available, so no PE is available at its load balancing "
            "step [combo P55]: keep one of those PEs in the request, or make another PE "
            "available with set_avail_vector\n",
            rescale_pending.seq);
}

// Outside PE 0's process the process's vector follows the decisions.
void LBManager::setDecidedAvail(const char* bitmap)
{
  const int num_proc = CkNumPes();
  if (std::equal(bitmap, bitmap + num_proc, decided_avail.begin())) return;
  std::copy(bitmap, bitmap + num_proc, decided_avail.begin());
  if (CkMyNode() != CkNodeOf(0))
  {
    CmiLock(avail_vector_lock);
    std::copy(bitmap, bitmap + num_proc, avail_vector.begin());
    CmiUnlock(avail_vector_lock);
  }
}

// called in CreateFooLB() when multiple load balancers are created
// on PE0, BaseLB of each load balancer applies a ticket number
// and broadcast the ticket number to all processors
int LBManager::getLoadbalancerTicket()
{
  loadbalancers.push_back(nullptr);
  return loadbalancers.size() - 1;
}

void LBManager::addLoadbalancer(BaseLB* lb, int seq)
{
  //  CmiPrintf("[%d] addLoadbalancer for seq %d\n", CkMyPe(), seq);
  if (seq == -1) return;
  if (CkMyPe() == 0)
  {
    CmiAssert(seq < loadbalancers.size());
    if (loadbalancers[seq])
    {
      CmiPrintf("Duplicate load balancer created at %d\n", seq);
      CmiAbort("LBManager");
    }
  }
  if (loadbalancers.size() < seq + 1)
    loadbalancers.resize(seq + 1);
  loadbalancers[seq] = lb;
}

// Asynchronous balancing requested by the application (CkLBSetAsync). What
// +LBAsync implies at startup is derived here the same way. _lb_args is shared
// by every PE of the process, so one branch per process would do, but every
// branch runs it so the order of arrival does not matter.
static void lbApplyAsync(bool on)
{
  if (_lb_args.asyncFromFlag()) return;  // the command line already decided
  _lb_args.lbAsync() = on;
  if (on)
  {
    if (!_lb_args.syncResume())
      CmiAbort("Charm++: CkLBSetAsync(true) cannot be combined with +LBNoSyncResume [combo M93]\n");
    if (getenv("CHARM_LB_ASYNC_NO_PEER_DECISION") == NULL) _lb_args.lbPeerDecision() = true;
  }
#if CMK_CUDA && CMK_LBDB_ON
  hapiCuptiSetAsyncLB(on);
#endif
}

void LBManager::setAsyncMode(bool on) { lbApplyAsync(on); }

void CkLBSetAsync(bool on)
{
  // This process at once (its PEs share _lb_args), every other PE by broadcast
  // once the group exists.
  lbApplyAsync(on);
  if (CkMyPe() == 0)
    CmiPrintf("CharmLB> asynchronous balancing %s by the application%s\n", on ? "on" : "off",
              _lb_args.asyncFromFlag() ? " (ignored: +LBAsync was given)" : "");
#if CMK_LBDB_ON
  if (!_lbmgr.isZero())
    CProxy_LBManager(_lbmgr).setAsyncMode(on);
  else
    pendingAsyncRequest = on ? 1 : 0;
#endif
}

// switch strategy in order
void LBManager::nextLoadbalancer(int seq)
{
  if (seq == -1) return;  // -1 means this is the only LB
  currentLBIndex = seq + 1;
  if (_lb_args.loop())
  {
    if (currentLBIndex == loadbalancers.size()) currentLBIndex = 0;
  }
  else
  {
    if (currentLBIndex == loadbalancers.size()) currentLBIndex--;  // keep using the last one
  }
  if (seq != currentLBIndex)
  {
    loadbalancers[seq]->turnOff();
    CmiAssert(loadbalancers[currentLBIndex]);
    loadbalancers[currentLBIndex]->turnOn();
  }
}

// switch strategy
void LBManager::switchLoadbalancer(int switchFrom, int switchTo)
{
  // The CentralLB strategies are not TreeLB strategies.
  if (lbNames[switchTo] != "DistributedLB" && lbNames[switchTo] != "MetisLB" &&
      lbNames[switchTo] != "GreedyCentralLB" && lbNames[switchTo] != "GreedyRefineCentralLB")
  {
    json config;
    if (lbNames[switchTo] == "Hybrid")
    {
      config["tree"] = "PE_Process_Root";
      config["root"]["pe"] = 0;
      config["root"]["step_freq"] = 3;
      config["root"]["strategies"] = {"GreedyRefine"};
      config["process"]["strategies"] = {"GreedyRefine"};
    }
    else
    {
      config["tree"] = "PE_Root";
      config["root"]["pe"] = 0;
      config["root"]["strategies"] = {lbNames[switchTo]};
    }
    configureTreeLB(config);
  }
  else
  {
    // TODO: Implement turn off / on for Distributed
  }
}

// return the seq-th load balancer string name of
// it can be specified in either compile time or runtime
// runtime has higher priority
const char* LBManager::loadbalancer(int seq)
{
  if (!lbRegistry.runtime_lbs.empty())
  {
    CmiAssert(seq < lbRegistry.runtime_lbs.size());
    return lbRegistry.runtime_lbs[seq];
  }
  else
  {
    CmiAssert(seq < lbRegistry.compile_lbs.size());
    return lbRegistry.compile_lbs[seq];
  }
}

void LBManager::pup(PUP::er& p)
{
  IrrGroup::pup(p);
  // PE 0's vector is packed on PE 0 only and restored in PE 0's process; the
  // other processes take the last decision's. A restart on more PEs makes the
  // new ones available.
  std::vector<char> avail;
  if (!p.isUnpacking() && CkMyPe() == 0) get_avail_vector(avail);
  p | avail;
  p | decided_avail;
  if (p.isUnpacking())
  {
    avail.resize(std::max<size_t>(avail.size(), CkNumPes()), 1);
    decided_avail.resize(std::max<size_t>(decided_avail.size(), CkNumPes()), 1);
    if (CkMyPe() == 0 || CkMyNode() != CkNodeOf(0))
    {
      CmiLock(avail_vector_lock);
      avail_vector = CkMyPe() == 0 ? avail : decided_avail;
      CmiUnlock(avail_vector_lock);
    }
  }
  p | mystep;
  p | useBarrier;  // init() sets it from the initproc-time manualOn; restore the run's value
  // Asynchronous balancing as the run had it, whether from +LBAsync or from
  // CkLBSetAsync: a restart runs no main chare, so an application that chose
  // the mode there would otherwise come back without it, and every process
  // applies what its own branches unpack, so they all agree. +LBAsync given to
  // the restarted run still wins (lbApplyAsync).
  bool asyncMode = _lb_args.lbAsync();
  p | asyncMode;
  if (p.isUnpacking() && asyncMode && !_lb_args.syncResume())
    CmiAbort("Charm++: a checkpoint taken in asynchronous balancing mode (+LBAsync or "
             "CkLBSetAsync(true)) cannot be restarted with +LBNoSyncResume [combo M93]\n");
  if (p.isUnpacking()) lbApplyAsync(asyncMode);
  if (p.isUnpacking())
  {
    if (_lb_args.metaLbOn())
    {
      // if unpacking set metabalancer using the id
      metabalancer = (MetaBalancer*)CkLocalBranch(_metalb);
    }
  }
}

void configureTreeLB(const char* json_str)
{
#if CMK_LBDB_ON
  ((LBManager*)CkLocalBranch(_lbmgr))->configureTreeLB(json_str);
#endif
}

void LBManager::configureTreeLB(const char* json_str)
{
  json config = json::parse(json_str);
  configureTreeLB(config);
}

void LBManager::configureTreeLB(json& config)
{
  bool found = false;
  for (int i = 0; i < loadbalancers.size(); i++)
  {
    if (strcmp(loadbalancers[i]->lbName(), "TreeLB") == 0)
    {
      ((TreeLB*)loadbalancers[i])->configure(config);
      found = true;
      // break; // not sure if there could be more than one TreeLB
    }
  }
  if (!found) CkAbort("LBManager: TreeLB is not in my list of load balancers");
}

void LBManager::ResetAdaptive()
{
#if CMK_LBDB_ON
  if (_lb_args.metaLbOn())
  {
    if (metabalancer == NULL)
    {
      metabalancer = CProxy_MetaBalancer(_metalb).ckLocalBranch();
    }
    if (metabalancer != NULL)
    {
      metabalancer->ResetAdaptive();
    }
  }
#endif
}

void LBManager::ResumeClients()
{
#if CMK_LBDB_ON
  // Every balancer calls this when its resume reduction arrives, which every
  // PE joins once its share of the step has landed.
  if (stepOrdersAt >= 0)
  {
    if (syncResumeStep() && step_rescale == 0 && !rescale_follow_up)
      CkPrintf("CharmLB> %s step %d: orders to landing %.3f ms\n", stepOrdersLb, step() - 1,
               (CkWallTimer() - stepOrdersAt) * 1e3);
    stepOrdersAt = -1.0;
  }
  // Every move this step ordered from this PE leaves before the step is handed
  // back here. Under +LBAsync a move is posted to this PE's queue
  // (CkLocRec::recvMigrate), and the message that drives this resume -- the
  // end of a global reduction -- can be scheduled ahead of it: the element
  // would then be resumed, could reopen its measurement window or join the
  // next step, and only then move. A move taken here reaches a destination
  // that may have resumed already; lbCheckWaitRelease hands it back there.
  CkTakePostedLBMoves();
  // Every balancer increments the step before it resumes its clients.
  CkReportDroppedLBMoves(step() - 1);
  arrivalWaitSince = -1.0;
  resume_epoch++;
  step_rescale = 0;
  step_rescale_drops = step_rescale_adds = rescale_follow_up = false;
  if (_lb_args.metaLbOn())
  {
    if (metabalancer == NULL)
    {
      metabalancer = CProxy_MetaBalancer(_metalb).ckLocalBranch();
    }
    if (metabalancer != NULL)
    {
      metabalancer->ResumeClients();
    }
  }

  // If periodic is enabled, reset the timer and don't resume clients
  if (_lb_args.lbperiod() != -1.0)
  {
    setTimer();
  }
  else
  {
    CkSyncBarrier::object()->resumeClients();
  }
#endif
}

void LBManager::SetMigrationCost(double cost)
{
#if CMK_LBDB_ON
  if (_lb_args.metaLbOn())
  {
    if (metabalancer == NULL)
    {
      metabalancer = (MetaBalancer*)CkLocalBranch(_metalb);
    }
    if (metabalancer != NULL)
    {
      metabalancer->SetMigrationCost(cost);
    }
  }
#endif
}

void LBManager::SetStrategyCost(double cost)
{
#if CMK_LBDB_ON
  if (_lb_args.metaLbOn())
  {
    if (metabalancer == NULL)
    {
      metabalancer = (MetaBalancer*)CkLocalBranch(_metalb);
    }
    if (metabalancer != NULL)
    {
      metabalancer->SetStrategyCost(cost);
    }
  }
#endif
}

void LBManager::UpdateDataAfterLB(double mLoad, double mCpuLoad, double avgLoad)
{
#if CMK_LBDB_ON
  if (_lb_args.metaLbOn())
  {
    if (metabalancer == NULL)
    {
      metabalancer = (MetaBalancer*)CkLocalBranch(_metalb);
    }
    if (metabalancer != NULL)
    {
      metabalancer->UpdateAfterLBData(mLoad, mCpuLoad, avgLoad);
    }
  }
#endif
}

LDBarrierClient LBManager::AddLocalBarrierClient(Chare* obj, std::function<void()> fn)
{
  return CkSyncBarrier::object()->addClient(obj, fn);
}

void LBManager::RemoveLocalBarrierClient(LDBarrierClient h)
{
  CkSyncBarrier::object()->removeClient(h);
}

LDBarrierReceiver LBManager::AddLocalBarrierReceiver(std::function<void()> fn)
{
  return CkSyncBarrier::object()->addReceiver(fn);
}

void LBManager::RemoveLocalBarrierReceiver(LDBarrierReceiver h)
{
  CkSyncBarrier::object()->removeReceiver(h);
}

void LBManager::AtLocalBarrier(LDBarrierClient _n_c)
{
  if (useBarrier)
  {
    CkSyncBarrier::object()->atBarrier(_n_c);
    return;
  }
  // Manual mode: the element waits for CkStartLB. Said once per process.
  static std::atomic<bool> warned{false};
  if (!quietModeRequested && !warned.exchange(true))
    CmiPrintf("Charm++> Warning: AtSync() called while manual load balancing is on"
              " (TurnManualLBOn); elements resume only after CkStartLB().\n");
}

void LBManager::TurnOnBarrierReceiver(LDBarrierReceiver h)
{
  CkSyncBarrier::object()->turnOnReceiver(h);
}

void LBManager::TurnOffBarrierReceiver(LDBarrierReceiver h)
{
  CkSyncBarrier::object()->turnOffReceiver(h);
}

void LBManager::LocalBarrierOn(void) { CkSyncBarrier::object()->turnOn(); }
void LBManager::LocalBarrierOff(void) { CkSyncBarrier::object()->turnOff(); }

#if CMK_LBDB_ON
static void work(int iter_block, volatile int* result)
{
  int i;
  *result = 1;
  for (i = 0; i < iter_block; i++)
  {
    double b = 0.1 + 0.1 * *result;
    *result = (int)(sqrt(1 + cos(b * 1.57)));
  }
}

int LDProcessorSpeed()
{
  if (_lb_args.testPeSpeedValue() > 0) return _lb_args.testPeSpeedValue();
  if (_lb_args.samePeSpeed() ||
      CkNumPes() == 1)  // I think it is safe to assume that we can
    return 1;           // skip this if we are only using 1 PE

  volatile int result = 0;

  int wps = 0;
  const double elapse = 0.2;
  // First, count how many iterations happen in "elapse" seconds.
  // Since we are doing lots of function calls, this will be rough
  const double end_time = CmiCpuTimer() + elapse;
  while (CmiCpuTimer() < end_time)
  {
    work(1000, &result);
    wps += 1000;
  }

  // Now we have a rough idea of how many iterations happen in
  // "elapse" seconds, so just perform a few cycles of correction
  // by running for what should take that long. Then correct the
  // number of iterations if needed.

  for (int i = 0; i < 2; i++)
  {
    const double start_time = CmiCpuTimer();
    work(wps, &result);
    const double end_time = CmiCpuTimer();
    const double correction = elapse / (end_time - start_time);
    wps = (int)((double)wps * correction + 0.5);
  }

  return wps;
}

#else
int LDProcessorSpeed() { return 1; }
#endif  // CMK_LBDB_ON

int LBManager::ProcessorSpeed()
{
  static int peSpeed = LDProcessorSpeed();
  return peSpeed;
}

/*
  callable from user's code
*/
void TurnManualLBOn()
{
#if CMK_LBDB_ON
  LBManager* myLbdb = LBManager::Object();
  if (myLbdb)
  {
    myLbdb->TurnManualLBOn();
  }
  else
  {
    LBManager::manualOn = true;
  }
#endif
}

void TurnManualLBOff()
{
#if CMK_LBDB_ON
  LBManager* myLbdb = LBManager::Object();
  if (myLbdb)
  {
    myLbdb->TurnManualLBOff();
  }
  else
  {
    LBManager::manualOn = false;
  }
#endif
}

void LBTurnInstrumentOn()
{
#if CMK_LBDB_ON
  if (CkpvAccess(lbmanagerInited))
    LBManager::Object()->CollectStatsOn();
  else
    _lb_args.statsOn() = 1;
#endif
}

void LBTurnInstrumentOff()
{
#if CMK_LBDB_ON
  if (CkpvAccess(lbmanagerInited))
    LBManager::Object()->CollectStatsOff();
  else
    _lb_args.statsOn() = 0;
#endif
}

void LBTurnCommOn()
{
#if CMK_LBDB_ON
  _lb_args.traceComm() = 1;
#endif
}

void LBTurnCommOff()
{
#if CMK_LBDB_ON
  _lb_args.traceComm() = 0;
#endif
}

void LBClearLoads()
{
#if CMK_LBDB_ON
  LBManager::Object()->ClearLoads();
#endif
}

void LBTurnPredictorOn(LBPredictorFunction* model)
{
#if CMK_LBDB_ON
  LBManager::Object()->PredictorOn(model);
#endif
}

void LBTurnPredictorOn(LBPredictorFunction* model, int wind)
{
#if CMK_LBDB_ON
  LBManager::Object()->PredictorOn(model, wind);
#endif
}

void LBTurnPredictorOff()
{
#if CMK_LBDB_ON
  LBManager::Object()->PredictorOff();
#endif
}

void LBChangePredictor(LBPredictorFunction* model)
{
#if CMK_LBDB_ON
  LBManager::Object()->ChangePredictor(model);
#endif
}

void LBSetPeriod(double period)
{
#if CMK_LBDB_ON
  LBManager::SetLBPeriod(period);
#endif
}

int LBRegisterObjUserData(int size) { return CkpvAccess(lbobjdatalayout).claim(size); }

/* No-restart rescale requests (doc/internals/rescale.md, "The request and the
   load balancing step"). */

const char* CkGroupWithoutMigCtor();  // ckcheckpoint.C
const char* CkGroupRescaleRefusal(const char** name);  // ckcheckpoint.C

// init.C
bool _ckInitDone();
bool _ckExitStarted();
extern bool _ckRescalable;

namespace {

// The remedies named when the K-th postponement refuses a request.
const char* const kRemedyQuiet =
    "a program is rescaled only at a step it enters with its reductions paused: when "
    "the request arrives (CkRescaleOnRequest) or CkRescaleArmed() is nonzero, start no "
    "new reduction and enter the AtSync step with none open";
const char* const kRemedyHolds =
    "release the held zero-copy post transfers before the step";
const char* const kRemedyAsync =
    "join the steps with AtSync() instead of AtSync(0) or AtSyncStart(0) while a request "
    "is pending [combo M57]";
const char* const kRemedyReady =
    "call ReadyMigrate(true) before the step in the elements on the PEs a request drops";
const char* const kRemedyRegions =
    "when the request arrives (CkRescaleOnRequest), destroy them and enter the AtSync step "
    "after their destroy callbacks";
const char* const kRemedyChannels =
    "when the request arrives (CkRescaleOnRequest), destroy the channels, and delete or reset "
    "the CkChannel objects that held them, before the AtSync step";
const char* const kRemedyHandles =
    "when the request arrives (CkRescaleOnRequest), destroy them (CmiDestroyAllPersistent on "
    "each PE) before the AtSync step, or run without +rescalable";
const char* const kRemedyProgramPoint =
    "do not order rescale points with CkRescaleOrderPoint while a request is pending";
// Reconverse's vote returns only that it postponed; its warning names the entry.
const char* const kRemedyVote =
    "close what that warning names before the step: pause reductions (CkRescaleOnRequest), "
    "release held zero-copy post transfers, let migrations and post messages finish, "
    "destroy regions and channels, create elements that held messages wait for";

// Sends a reply. The caller has updated its state: the callback may run
// inline and request again.
void rescaleReply(CkCallback cb, int outcome, int seq, int step, int postponements,
                  const char* fmt, ...)
{
  CkRescaleReply r;
  memset(&r, 0, sizeof(r));
  r.outcome = outcome;
  r.seq = seq;
  r.step = step;
  r.postponements = postponements;
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(r.text, sizeof(r.text), fmt, ap);
  va_end(ap);
  if (outcome == CK_RESCALE_REFUSED)
    CkPrintf("Charm++> Rescale request %d refused: %s\n", seq, r.text);
  else if (outcome == CK_RESCALE_EXPIRED)
    CkPrintf("Charm++> Rescale request %d expired: %s\n", seq, r.text);
  else if (_lb_args.debug())
    CkPrintf("CharmLB> rescale request %d: %s\n", seq, r.text);
  cb.send(CkDataMsg::buildNew(sizeof(r), &r));
}

// The causes of a postponement that the step's values show, joined, and the
// remedy for the first; false when there is none.
bool rescaleStepCause(const int* v, char* buf, size_t n, const char** remedy)
{
  buf[0] = 0;
  *remedy = nullptr;
  size_t len = 0;
  auto add = [&](int count, const char* fmt, const char* why) {
    if (count <= 0 || len >= n) return;
    len += snprintf(buf + len, n - len, fmt, len > 0 ? "; " : "", count);
    if (*remedy == nullptr) *remedy = why;
  };
  add(v[LBManager::kRescaleRounds], "%sreduction rounds: %d open", kRemedyQuiet);
  add(v[LBManager::kRescaleSections], "%ssection contributions: %d open", kRemedyQuiet);
  add(v[LBManager::kRescaleHolds], "%smigration holds: %d open", kRemedyHolds);
  add(v[LBManager::kRescaleArrivals],
      "%s%d elements that joined with AtSync(0) or AtSyncStart(0) were still migrating",
      kRemedyAsync);
  add(v[LBManager::kRescaleBuffered],
      "%s%d moves off an unavailable PE had not left (ReadyMigrate(false), or a released "
      "migration hold's resume)", kRemedyReady);
  add(v[LBManager::kRescaleRegions],
      "%s%d regions, counters, targets or destroys of the persistent family are live [combo M30]",
      kRemedyRegions);
  add(v[LBManager::kRescaleChannels], "%s%d device channel ends (CkChannel) exist [combo M32]",
      kRemedyChannels);
  add(v[LBManager::kRescaleHandles],
      "%s%d Converse persistent channel ends (CmiCreatePersistent) exist [combo M33]",
      kRemedyHandles);
  return *remedy != nullptr;
}

}  // namespace

int LBManager::rescaleSendSections(const CkCallback& arrived) const
{
  return step_rescale_drops ? CkSectionsSend(decided_avail, arrived) : 0;
}

void LBManager::rescaleStepValues(RescaleStepData* d, const IrrGroup* balancer,
                                   int pendingArrivals) const
{
  int* v = d->values;
  _ckRescaleRefusedState(v + kRescaleRegions);
  v[kRescaleAsync] = _lb_args.lbAsync() ? 1 : 0;
  v[kRescalePeriod] = _lb_args.lbperiod() != -1.0 ? 1 : 0;
  v[kRescaleRounds] = (int)CkReductionOpenRounds(balancer);
  const CkReductionCounts& r = CkpvAccess(_ckReductionCounts);
  v[kRescaleTrees] = step_rescale_drops ? CkSectionsRefusingRemoval(decided_avail) : 0;
  v[kRescaleSections] = (int)(r.sectionContributed - r.sectionReduced);
  v[kRescaleHolds] = (int)CkMigrationHeldRecords();
  v[kRescaleArrivals] = pendingArrivals;
  d->left[0] = 0;
  long buffered = 0;
  v[kRescaleLeft] = (step_rescale_drops || _lb_args.rescaleTestEvacuate()) &&
                            !decided_avail[CkMyPe()]
                        ? (int)CkLocalElements(d->left, sizeof(d->left), &buffered)
                        : 0;
  v[kRescaleBuffered] = (int)buffered;
  v[kRescaleCheckpoint] = CkDiskCheckpointInProgress();
  d->leftPe = v[kRescaleLeft] > 0 ? CkMyPe() : INT_MAX;
  d->singletonPe = CkLocalSingletons() > 0 ? CkMyPe() : -1;
}

// The reason a request is refused, or nullptr: from what PE 0 knows by itself,
// and with values (the step's, summed over the PEs) also from every PE.
const char* LBManager::rescaleRefusal(const RescaleRequest& req, const int* v, const char* when,
                                      char* buf, size_t n)
{
  const char* why = CmiRescaleRefusal();
  if (why != nullptr)
  {
    snprintf(buf, n, "this run cannot rescale: %s%s", why,
             !CMK_SHRINK_EXPAND ? " (Charm++: build it with --enable-shrinkexpand and start the "
                                  "program with +rescalable)"
             : !_ckRescalable   ? ": start the program with +rescalable"
                                : "");
    return buf;
  }
  if (_ckExitStarted())
  {
    snprintf(buf, n, "%s, the exit has started on PE 0 [combo P22]: request a rescale before "
             "CkExit", when);
    return buf;
  }
  if (!req.keep.empty() && req.keep[0] == 0)
    return "the request names PE 0 as leaving [combo P25]: PE 0 stays in every rescale; keep it";
  int kept = 0;
  for (int pe = 0; pe < CkNumPes(); pe++) kept += req.keep.empty() || req.keep[pe] != 0;
  const int joining = req.targetNumPes - kept;
  if (joining < 0)
  {
    snprintf(buf, n, "the request asks for %d PEs and keeps %d of the %d: the target must be at "
             "least the number of PEs kept [combo P26]", req.targetNumPes, kept, CkNumPes());
    return buf;
  }
  const int waiting = joining > 0 ? CkRescaleWaiting() : 0;
  if (waiting < joining)
  {
    snprintf(buf, n, "the request asks for %d PEs and keeps %d, and %d processes wait to join "
             "[combo P26]: start the job with +coordinator <host>:<port> and the new processes with "
             "+newcomer too, and request again when CkRescaleWaiting() counts them",
             req.targetNumPes, kept, waiting);
    return buf;
  }
  if (joining > 0 && (why = CkGroupWithoutMigCtor()) != nullptr)
  {
    snprintf(buf, n, "the request adds PEs, and the group or nodegroup %s cannot be created there "
             "[combo P26]: give it a migration constructor and a pup routine", why);
    return buf;
  }
  // A new process registers its classes and reducers at start-up only.
  if (joining > 0 && _registeredLate() > 0)
    return "the request adds PEs, and the program registered classes (CkDyn late registration) or "
           "reducers after start-up, which a new process does not have [combo P84]: register "
           "every class at start-up and every reducer in an initnode routine";
  // +rescale_test_evacuate only empties the PEs.
  if ((kept < CkNumPes() || joining > 0) && !_lb_args.rescaleTestEvacuate())
  {
    why = joining > 0 ? CmiRescaleJoinRefusal() : CmiRescaleMembershipRefusal();
    if (why != nullptr)
    {
      snprintf(buf, n, "the request keeps %d of the %d PEs, and this run cannot change its PEs: %s "
               "[combo P26]", kept, CkNumPes(), why);
      return buf;
    }
#if CMK_GPU
    return "the request changes the PEs, and this is a GPU build of Charm++, in which that has "
           "not been tested [combo M36]: use a build without cuda or hip, or keep every PE";
#endif
    const char* name = nullptr;
    if ((why = CkGroupRescaleRefusal(&name)) != nullptr)
    {
      snprintf(buf, n, "the request changes the PEs, and the group or nodegroup %s does not "
               "support that: %s%s", name, why, strstr(why, "[combo ") ? "" : " [combo P26]");
      return buf;
    }
#if CMK_TRACE_ENABLED  // _traces is null in a build without tracing
    if (CkpvAccess(_traces)->length() > 0)
      return "the request changes the PEs, and the program is linked with tracing (-tracemode), "
             "whose logs are per PE and would not be usable [combo P69]: trace a run that does "
             "not rescale, or link without -tracemode";
#endif
    if (!req.keep.empty() && !req.keep[_lb_args.central_pe()])
    {
      snprintf(buf, n, "the request removes PE %d, where the central balancer runs (+LBCentPE) "
               "[combo P26]: keep it, or run without +LBCentPE", _lb_args.central_pe());
      return buf;
    }
  }
  if (_ckRecordReplay)
    return "a rescale request (+rescalable) in a run that records or replays its messages (+record, "
           "+replay) is not supported [combo P85]: run without these options to rescale";
#if CMK_MEM_CHECKPOINT
  return "a rescale request (+rescalable) in a build with the in-memory checkpoint "
         "(--enable-syncft) is not supported [combo M35]: build Charm++ without it";
#endif
  if (_lb_args.metaLbOn())
    return "a rescale request (+rescalable) with the meta-balancer (+MetaLB), which chooses "
           "the load balancing steps itself, is not supported [combo M15]: run without "
           "+MetaLB and call AtSync at a period the program chooses";
  if (_lb_args.lbAsync() || (v != nullptr && v[kRescaleAsync] > 0))
  {
    snprintf(buf, n, "%s, a rescale request (+rescalable) with asynchronous load balancing "
             "(+LBAsync or CkLBSetAsync), whose steps do not hold the elements, is not supported "
             "[combo M23]: run without +LBAsync and balance at a blocking AtSync step", when);
    return buf;
  }
  if (_lb_args.lbperiod() != -1.0 || (v != nullptr && v[kRescalePeriod] > 0))
  {
    char period[32] = "";
    if (_lb_args.lbperiod() != -1.0) snprintf(period, sizeof(period), " %g", _lb_args.lbperiod());
    snprintf(buf, n, "%s, a rescale request (+rescalable) with timer-driven load balancing "
             "(+LBPeriod%s or LBManager::SetLBPeriod), whose steps do not hold the elements, is "
             "not supported [combo M37]: run without +LBPeriod and balance at a blocking AtSync "
             "step", when, period);
    return buf;
  }
  int balancers = 0;
  for (BaseLB* lb : loadbalancers)
  {
    if (lb == nullptr) continue;
    balancers++;
    if (dynamic_cast<CentralLB*>(lb) == nullptr)
    {
      snprintf(buf, n, "a rescale request (+rescalable) with the load balancer %s is not "
               "supported: a rescale is carried out at a step of a centralized balancer (a "
               "CentralLB) only [combo M55]; use one, for example +balancer "
               "GreedyRefineCentralLB (GreedyRefineLB, GreedyLB, RefineLB and the other "
               "legacy names run as TreeLB)", lb->lbName());
      return buf;
    }
  }
  if (balancers == 0)
    return "a rescale request (+rescalable) needs a load balancer, at whose step it is carried "
           "out, and this run has none [combo M55]: link one and choose it, for example "
           "-module CommonLBs and +balancer GreedyRefineCentralLB";
  if (v == nullptr) return nullptr;
  if (v[kRescaleTrees] > 0)
    snprintf(buf, n, "%s, %d sections delegated to CkMulticastMgr cannot be kept when these PEs leave "
             "[combo P49]: they are group or CkDyn sections, or their "
             "reduction client is on a PE that is unavailable at the step: a C function there, or "
             "an entry method of one group branch or chare there", when, v[kRescaleTrees]);
  else
    return nullptr;
  return buf;
}

static void rescaleGiveUpFn(void* seq, double)
{
  if (!_ckExitStarted()) LBManager::Object()->rescaleGiveUp((int)(intptr_t)seq);
}

int LBManager::rescaleRequest(int targetNumPes, const char* keep, const CkCallback& reply,
                              double giveUpAfter)
{
  RescaleRequest req;
  req.seq = rescale_next_seq++;
  req.reply = reply;
  req.targetNumPes = targetNumPes;
  if (keep != nullptr) req.keep.assign(keep, keep + CkNumPes());
  const int seq = req.seq;
  req.givesUp = giveUpAfter > 0;
  if (req.givesUp) CcdCallFnAfter(rescaleGiveUpFn, (void*)(intptr_t)seq, giveUpAfter * 1000);
  char buf[sizeof(CkRescaleReply::text)];
  const char* why = rescaleRefusal(req, nullptr, "at the request", buf, sizeof(buf));
  if (why != nullptr)
  {
    rescaleRefused(req);
    rescaleReply(reply, CK_RESCALE_REFUSED, seq, -1, 0, "%s", why);
    return seq;
  }
  RescaleRequest old = std::move(rescale_pending);
  rescale_pending = std::move(req);
  rescale_unmet = 0;
  thisProxy.RescaleAnnounced(seq, rescale_pending.keep);
  if (old.seq != 0)
    rescaleReply(old.reply, CK_RESCALE_SUPERSEDED, old.seq, -1, old.postponements,
                 "superseded by request %d", seq);
  return seq;
}

void LBManager::RescaleAnnounced(int seq, std::vector<char> keep)
{
  // An older request's announcement, or one already answered here: nothing
  // to run.
  if (seq <= rescale_armed || seq <= rescale_finished) return;
  rescale_armed = seq;
  rescale_leaving.clear();
  for (int pe = 0; pe < (int)keep.size(); pe++)
    if (!keep[pe]) rescale_leaving.push_back(pe);
  const std::vector<CkCallback> callbacks = *CkpvAccess(_rescaleOnRequest);
  for (const CkCallback& cb : callbacks) cb.send(CkDataMsg::buildNew(sizeof(int), &seq));
}

void LBManager::rescaleGiveUp(int seq)
{
  if (rescale_in_point.seq == seq)
    rescale_in_point.expired = true;  // rescalePointDone looks
  else if (rescale_pending.seq == seq)
  {
    RescaleRequest r = std::move(rescale_pending);
    rescale_pending = RescaleRequest();
    thisProxy.RescaleExpired(seq, true);
    rescaleReply(r.reply, CK_RESCALE_EXPIRED, seq, -1, r.postponements,
                 "not carried out by its give-up time, after %d postponements", r.postponements);
  }
  else if (rescale_unmet == seq)
  {
    rescale_unmet = 0;
    thisProxy.RescaleExpired(seq, false);
  }
}

void LBManager::RescaleExpired(int seq, bool announced)
{
  if (announced) rescaleFinished(seq);
  const std::vector<CkCallback> callbacks = *CkpvAccess(_rescaleOnExpired);
  for (const CkCallback& cb : callbacks) cb.send(CkDataMsg::buildNew(sizeof(int), &seq));
}

void LBManager::RescaleHomesInformed(CkReductionMsg* m)
{
  delete m;
  _ckRescaleStageDone();
}

void LBManager::RescaleSectionStage() { _ckRescaleSectionStage(); }

void LBManager::rescaleFinished(int seq)
{
  if (seq > rescale_finished) rescale_finished = seq;
  if (rescale_armed <= rescale_finished)
  {
    rescale_armed = 0;
    rescale_leaving.clear();
  }
}

int LBManager::rescalePostpone(int step, const char* cause, const char* remedy)
{
  const int k = ++rescale_pending.postponements;
  const int maxK = _lb_args.rescaleMaxPostponements();
  if (rescale_pending.givesUp || k < maxK)
  {
    char bound[32];
    if (rescale_pending.givesUp) snprintf(bound, sizeof(bound), "%d, until its give-up time", k);
    else snprintf(bound, sizeof(bound), "%d of %d", k, maxK);
    CkPrintf("Charm++> Warning: rescale request %d postponed at LB step %d (%s): %s\n",
             rescale_pending.seq, step, bound, cause);
    return 0;
  }
  RescaleRequest r = std::move(rescale_pending);
  rescale_pending = RescaleRequest();
  rescaleReply(r.reply, CK_RESCALE_REFUSED, r.seq, step, k,
               "postponed at %d load balancing steps (+rescale_max_postponements %d); at step "
               "%d: %s; %s",
               k, maxK, step, cause, remedy);
  return r.seq;
}

bool LBManager::rescaleAtStep(int seq, const RescaleStepData& d, int step, int* finished)
{
  const int* v = d.values;
  *finished = 0;
  if (rescale_pending.seq != seq)
  {
    if (_lb_args.debug())
      CkPrintf("CharmLB> rescale request %d: superseded during step %d; request %d waits for "
               "the next step (0: the request expired)\n", seq, step, rescale_pending.seq);
    return false;
  }
  // Not for a request that has expired: its callback may have started the checkpoint.
  if (v[kRescaleCheckpoint] > 0) _ckRescaleCheckpointAbort("step");
  char buf[sizeof(CkRescaleReply::text)];
  char when[64];
  snprintf(when, sizeof(when), "at step %d", step);
  const char* why = rescaleRefusal(rescale_pending, v, when, buf, sizeof(buf));
  if (why != nullptr)
  {
    RescaleRequest r = std::move(rescale_pending);
    rescale_pending = RescaleRequest();
    *finished = r.seq;
    rescaleRefused(r);
    rescaleReply(r.reply, CK_RESCALE_REFUSED, r.seq, step, r.postponements, "%s", why);
    return false;
  }
  const char* remedy;
  if (rescaleStepCause(v, buf, sizeof(buf), &remedy))
  {
    *finished = rescalePostpone(step, buf, remedy);
    return false;
  }
  if (_ckRescalePointOrdered())
  {
    *finished = rescalePostpone(step, "a rescale point that the program ordered with "
                                "CkRescaleOrderPoint was in progress", kRemedyProgramPoint);
    return false;
  }
  // Checked after the postponements: an element whose move off an
  // unavailable PE waits for its holds is still there.
  if (v[kRescaleLeft] > 0)
  {
    RescaleRequest r = std::move(rescale_pending);
    rescale_pending = RescaleRequest();
    *finished = r.seq;
    rescaleRefused(r);
    rescaleReply(r.reply, CK_RESCALE_REFUSED, r.seq, step, r.postponements,
                 "%s, an element is on a PE that is unavailable at the step "
                 "(%d in all): %s "
                 "[combo P54]: the PEs that a request drops must be "
                 "empty after the step; make those elements migratable (setMigratable) and "
                 "balance with +balancer GreedyRefineCentralLB, or keep their PEs",
                 when, v[kRescaleLeft], d.left);
    return false;
  }
  const auto& keep = rescale_pending.keep;
  const int firstLeaving = std::find(keep.begin(), keep.end(), 0) - keep.begin();
  if (rescale_pending.drops() && d.singletonPe >= firstLeaving)
  {
    RescaleRequest r = std::move(rescale_pending);
    rescale_pending = RescaleRequest();
    *finished = r.seq;
    rescaleRefused(r);
    rescaleReply(r.reply, CK_RESCALE_REFUSED, r.seq, step, r.postponements,
                 "%s, PE %d has a singleton chare, or the id of one, and the request removes that "
                 "PE or changes its number (PE %d is the first that it removes) [combo P73]: create "
                 "singleton chares on PE 0 or below the PEs that are removed, or use an array",
                 when, d.singletonPe, firstLeaving);
    return false;
  }
  rescale_in_point = std::move(rescale_pending);
  rescale_pending = RescaleRequest();
  return true;
}

int LBManager::rescaleKindForStep() const
{
  const RescaleRequest& r = rescale_pending;
  if (rescaleSeqForStep() == 0) return 0;
  const int left = std::count(r.keep.begin(), r.keep.end(), 0);
  return (left > 0 ? kRescaleDrops : 0) |
         (r.targetNumPes > CkNumPes() - left ? kRescaleAdds : 0);
}

std::vector<char> LBManager::rescalePointKeep() const
{
  if (_lb_args.rescaleTestEvacuate() || !rescale_in_point.drops()) return {};
  return rescale_in_point.keep;
}

void LBManager::rescaleReset()
{
  const int n = CkNumPes();
  // One PE per process: the entry of each PE that stayed moves to its new number.
  auto renumber = [n](const std::vector<char>& old) {
    std::vector<char> v(n, 1);
    for (int pe = 0; pe < (int)old.size(); pe++)
    {
      const int now = CmiRescaleNewNode(pe);
      if (now >= 0) v[now] = old[pe];
    }
    return v;
  };
  decided_avail = renumber(decided_avail);
  CmiLock(avail_vector_lock);
  avail_vector = renumber(avail_vector);
  CmiUnlock(avail_vector_lock);
  _lb_args.central_pe() = CmiRescaleNewNode(_lb_args.central_pe());
  for (BaseLB* lb : loadbalancers)
    if (lb != nullptr) lb->rescaleReset();

  rescale_pending.reply.rescaleRenumber();
  rescale_in_point.reply.rescaleRenumber();
  for (auto* list : {CkpvAccess(_rescaleOnRequest), CkpvAccess(_rescaleOnExpired)})
  {
    for (CkCallback& cb : *list) cb.rescaleRenumber();
    list->erase(std::remove_if(list->begin(), list->end(),
                               [](const CkCallback& cb) { return cb.type == CkCallback::invalid; }),
                list->end());
  }
}

int LBManager::rescalePointJoining() const
{
  if (_lb_args.rescaleTestEvacuate()) return 0;
  const auto& keep = rescale_in_point.keep;
  const int kept = keep.empty() ? CkNumPes()
                                : keep.size() - std::count(keep.begin(), keep.end(), 0);
  return rescale_in_point.targetNumPes - kept;
}

void LBManager::rescaleJoined(int resumeEpoch, int lbIndex)
{
  resume_epoch = resumeEpoch;
  if (lbIndex != currentLBIndex)
  {
    loadbalancers.at(currentLBIndex)->turnOff();
    currentLBIndex = lbIndex;
    loadbalancers.at(currentLBIndex)->turnOn();
  }
  for (BaseLB* lb : loadbalancers)
    if (lb != nullptr) lb->rescaleJoined();
}

int LBManager::rescalePointDone(int outcome, int step)
{
  RescaleRequest r = std::move(rescale_in_point);
  rescale_in_point = RescaleRequest();
  if (outcome == CK_RESCALE_CARRIED_OUT)
  {
    const int seq = r.seq;
    // A request made meanwhile names the PEs by their old numbers. One made by the
    // reply callback, which can run inside rescaleReply, does not.
    RescaleRequest p;
    if (CmiRescaleMembershipChanged()) std::swap(p, rescale_pending);
    rescaleReply(r.reply, CK_RESCALE_CARRIED_OUT, seq, step, r.postponements,
                 "carried out at step %d, after %d postponements", step, r.postponements);
    if (p.seq != 0)
    {
      rescaleRefused(p);
      rescaleReply(p.reply, CK_RESCALE_REFUSED, p.seq, step, p.postponements,
                   "request %d changed the number of PEs to %d first: request again", seq,
                   CkNumPes());
      return p.seq;
    }
    return seq;
  }
  if (rescale_pending.seq != 0)
  {
    rescaleReply(r.reply, CK_RESCALE_SUPERSEDED, r.seq, step, r.postponements + 1,
                 "postponed at step %d and superseded by request %d", step, rescale_pending.seq);
    return 0;
  }
  const bool expired = r.expired;
  const int seq = r.seq;
  rescale_pending = std::move(r);
  if (expired)
  {
    rescale_pending.postponements++;
    rescaleGiveUp(seq);
    return 0;
  }
  return rescalePostpone(step, "the check at the rescale point (the \"Reconverse> Warning\" "
                         "line printed before this one names the open entry)", kRemedyVote);
}

int CkRescaleRequest(int targetNumPes, const char* keep, const CkCallback& reply,
                     double giveUpAfter)
{
  if (CkMyPe() != 0)
    CkAbort("CkRescaleRequest: called on PE %d [combo P23]: a rescale is requested on PE 0 "
            "only; call it from an entry method that runs on PE 0\n", CkMyPe());
  if (!_ckInitDone() || LBManager::Object() == nullptr)
    CkAbort("CkRescaleRequest: called before Charm++ startup finished (for example in a "
            "mainchare constructor) [combo P23]: request the rescale from an entry method "
            "after startup\n");
  return LBManager::Object()->rescaleRequest(targetNumPes, keep, reply, giveUpAfter);
}

std::vector<int> CkRescaleLeavingPes()
{
  LBManager* m = LBManager::Object();
  return m != nullptr ? m->rescaleLeaving() : std::vector<int>();
}

int CkRescaleArmed()
{
  LBManager* m = LBManager::Object();
  return m != nullptr ? m->rescaleArmed() : 0;
}

// Not saved in a checkpoint: a restarted run registers again.
void CkRescaleOnRequest(const CkCallback& cb)
{
  CkpvAccess(_rescaleOnRequest)->push_back(cb);
}

void CkRescaleOnExpired(const CkCallback& cb)
{
  CkpvAccess(_rescaleOnExpired)->push_back(cb);
}

/* CCS handler "CkRescaleRequest": a rescale request from a client outside the
   job. Payload, integers in network byte order: int targetNumPes, int n (must
   be CkNumPes()), then n chars, nonzero for each PE that stays, and optionally
   an int, the seconds after which to give up (0: never). The reply is
   one NUL-terminated line, "<OUTCOME> seq=<S> step=<T> postponements=<K>: <text>",
   sent once with the request's final outcome (manual, "No-restart rescale"). */
namespace {

// CkRescaleRequest's reply callback for a CCS request; param is the delayed reply.
void rescaleCcsReplyFn(void* param, void* msg)
{
  CkDataMsg* m = (CkDataMsg*)msg;
  CkRescaleReply r;
  memcpy(&r, m->getData(), sizeof(r));
  delete m;
  const char* word = r.outcome == CK_RESCALE_CARRIED_OUT ? "CARRIED_OUT"
                     : r.outcome == CK_RESCALE_SUPERSEDED ? "SUPERSEDED"
                     : r.outcome == CK_RESCALE_EXPIRED    ? "EXPIRED"
                                                          : "REFUSED";
  char line[sizeof(r.text) + 96];
  snprintf(line, sizeof(line), "%s seq=%d step=%d postponements=%d: %s", word, r.seq, r.step,
           r.postponements, r.text);
  CcsDelayedReply* d = (CcsDelayedReply*)param;
  CcsSendDelayedReply(*d, (int)strlen(line) + 1, line);
  delete d;
}

// Registered on PE 0 only; a request sent to another PE gets reconverse's
// "Unknown CCS handler" reply, which closes the connection.
void rescaleCcsHandler(void*, int len, const void* data)
{
  const CkCallback reply(rescaleCcsReplyFn, new CcsDelayedReply(CcsDelayReply()));
  int head[2] = {0, 0};
  if (len >= (int)sizeof(head))
  {
    memcpy(head, data, sizeof(head));
    head[0] = (int)ntohl((uint32_t)head[0]);
    head[1] = (int)ntohl((uint32_t)head[1]);
  }
  // CkRescaleRequest reads CkNumPes() chars of the bitmap.
  const int listEnd = (int)sizeof(head) + CkNumPes();
  uint32_t giveUp = 0;
  if ((len != listEnd && len != listEnd + (int)sizeof(giveUp)) || head[1] != CkNumPes())
  {
    rescaleReply(reply, CK_RESCALE_REFUSED, 0, -1, 0,
                 "the payload has %d bytes and an entry count of %d: expected two ints in "
                 "network byte order, the target number of PEs and the entry count (%d), then "
                 "one char per PE, %d bytes in all, or 4 more with a give-up time",
                 len, head[1], CkNumPes(), listEnd);
    return;
  }
  if (len > listEnd) memcpy(&giveUp, (const char*)data + listEnd, sizeof(giveUp));
  CkRescaleRequest(head[0], (const char*)data + sizeof(head), reply, ntohl(giveUp));
}

}  // namespace

// From LBManager::init on PE 0, in every run, so that a run that cannot
// rescale replies with the reason (doc/internals/rescale.md).
static void rescaleCcsInit()
{
  CcsRegisterHandlerFn("CkRescaleRequest", rescaleCcsHandler, nullptr);
}

#include "LBManager.def.h"

/*@}*/
