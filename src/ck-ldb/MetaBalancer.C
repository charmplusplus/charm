/**
 * Author: Harshitha Menon
 * Date created: 2012
*/
/*@{*/

/* First: reconverse's converse.h does not pull in conv-mach-opt.h, and the
   CMK_GPU / CMK_CUDA tests below must see the build options. */
#include "conv-mach-opt.h"
#include "converse.h"

/*
 */

#include "MetaBalancer.h"
#include "LBLoadDim.h"
#include "cksyncbarrier.h"
#include "topology.h"

#include "limits.h"
#include <limits>
#include <cmath>
#include <algorithm>
#include <map>
#include <vector>

#if CMK_GPU
#include "gpumanager.h"
#include "hapi.h"
CsvExtern(GPUManager, gpu_manager);
#endif

#define VEC_SIZE 50
#define IMB_TOLERANCE 1.1
#define OUTOFWAY_TOLERANCE 2
#define UTILIZATION_THRESHOLD 0.7
#define NEGLECT_IDLE 2 // Should never be == 1
#define MIN_STATS 6
#define STATS_COUNT METALB_STATS_COUNT // The number of scalar stats collected during reduction

// A contribution carries the scalars, then a device count, then that many
// {device id, gpu load} pairs. Only the scalars have fixed positions.
// How many GPU sample indices PE 0 will hold open at once. A PE whose objects
// are parked in AtSyncWait falls a few samples behind, which is normal; beyond
// this the oldest are dropped so a PE that stops reporting entirely cannot grow
// the table without bound.
#define METALB_MAX_OPEN_SAMPLES 64

#define METALB_NDEV_SLOT STATS_COUNT
#define METALB_DEV_BASE (STATS_COUNT + 1)
static inline int metalbPayloadDoubles(int n_dev) { return METALB_DEV_BASE + 2 * n_dev; }
static inline int metalbDeviceCount(int n_doubles) {
  return (n_doubles <= METALB_DEV_BASE) ? 0 : (n_doubles - METALB_DEV_BASE) / 2;
}

// Device ids are uint64 (hapiMyDeviceKey() packs a physical node number and a
// hash of the device's UUID) and travel in double slots. Move the bit pattern
// rather than the value: the numeric conversion is lossy above 2^53 and two
// devices that round to the same double would merge into one.
static inline double metalbDevIdToSlot(CmiUInt8 id) {
  double d;
  memcpy(&d, &id, sizeof(d));
  return d;
}
static inline CmiUInt8 metalbSlotToDevId(double d) {
  CmiUInt8 id;
  memcpy(&id, &d, sizeof(id));
  return id;
}

#if CMK_GPU
// The device this PE's work runs on.
static CmiUInt8 metalbMyDeviceId() {
  return (CmiUInt8)hapiMyDeviceKey();
}
#endif

#define MAXDOUBLE  std::numeric_limits<double>::max()

#define DEBAD(x) /*CkPrintf x*/
#define DEBADDETAIL(x) /*CkPrintf x*/
#define EXTRA_FEATURE 0

using std::min;
using std::max;

CkReductionMsg* lbDataCollection(int nMsg, CkReductionMsg** msgs) {
  // Scalars merge in place into msgs[0]; the device tail cannot, because the
  // union of two PEs' devices may be larger than either contribution.
  std::map<CmiUInt8, double> devices;
  auto absorbDevices = [&devices](const double* m, int n_doubles) {
    const int n_dev = metalbDeviceCount(n_doubles);
    for (int d = 0; d < n_dev; d++) {
      const double* pair = m + METALB_DEV_BASE + 2 * d;
      devices[metalbSlotToDevId(pair[0])] += pair[1];
    }
  };

  double *lb_data;
  lb_data = (double*)msgs[0]->getData();
  absorbDevices(lb_data, msgs[0]->getSize() / sizeof(double));
  for (int i = 1; i < nMsg; i++) {
    const int n_doubles = msgs[i]->getSize() / sizeof(double);
    if (n_doubles < METALB_DEV_BASE ||
        n_doubles != metalbPayloadDoubles(metalbDeviceCount(n_doubles))) {
      CkPrintf("Error!!! Reduction not correct. Msg size is %d\n",
          msgs[i]->getSize());
      CkAbort("Incorrect Reduction size in MetaBalancer\n");
    }
    double* m = (double *)msgs[i]->getData();
    absorbDevices(m, n_doubles);
    lb_data[NUM_PROCS] += m[NUM_PROCS];
    lb_data[TOTAL_LOAD] += m[TOTAL_LOAD];
    lb_data[MAX_LOAD] = max(m[MAX_LOAD], lb_data[MAX_LOAD]);
    lb_data[MIN_LOAD] = min(m[MIN_LOAD], lb_data[MIN_LOAD]);
    lb_data[IDLE_TIME] += m[IDLE_TIME];
    lb_data[UTILIZATION] = min(m[UTILIZATION], lb_data[UTILIZATION]);
    lb_data[MAX_UTIL] = max(m[MAX_UTIL], lb_data[MAX_UTIL]);
    lb_data[TOTAL_LOAD_W_BG] += m[TOTAL_LOAD_W_BG];
    lb_data[MIN_BG] = min(m[MIN_BG], lb_data[MIN_BG]);
    lb_data[MAX_LOAD_W_BG] = max(m[MAX_LOAD_W_BG], lb_data[MAX_LOAD_W_BG]);
    lb_data[TOTAL_KBYTES] += m[TOTAL_KBYTES];
    lb_data[TOTAL_KMSGS] += m[TOTAL_KMSGS];
    lb_data[WITHIN_PE_KBYTES] += m[WITHIN_PE_KBYTES];
    lb_data[OUTSIDE_PE_KBYTES] += m[OUTSIDE_PE_KBYTES];
    lb_data[SUM_COMM_NEIGHBORS] += m[SUM_COMM_NEIGHBORS];
    lb_data[MAX_COMM_NEIGHBORS] = max(m[MAX_COMM_NEIGHBORS], lb_data[MAX_COMM_NEIGHBORS]);
    lb_data[SUM_OBJ_COUNT] += m[SUM_OBJ_COUNT];
    lb_data[MAX_OBJ_COUNT] = max(m[MAX_OBJ_COUNT], lb_data[MAX_OBJ_COUNT]);
    lb_data[MIN_OBJ_LOAD] = min(m[MIN_OBJ_LOAD], lb_data[MIN_OBJ_LOAD]);
    lb_data[SUM_OBJ_LOAD] += m[SUM_OBJ_LOAD];
    lb_data[MAX_OBJ_LOAD] = max(m[MAX_OBJ_LOAD], lb_data[MAX_OBJ_LOAD]);
    lb_data[SUM_HOPS] += m[SUM_HOPS];
    lb_data[SUM_HOP_KBYTES] += m[SUM_HOP_KBYTES];
    lb_data[MAX_ITER_TIME] = max(m[MAX_ITER_TIME], lb_data[MAX_ITER_TIME]);
    lb_data[LOAD_STDEV2] += m[LOAD_STDEV2];
    lb_data[LOAD_SKEWNESS] += m[LOAD_SKEWNESS];
    lb_data[LOAD_KURTOSIS] += m[LOAD_KURTOSIS];
    lb_data[TOTAL_OVERLOADED_PES] += m[TOTAL_OVERLOADED_PES];
    lb_data[STEP_IN_FLIGHT] += m[STEP_IN_FLIGHT];
    lb_data[MAX_OBJ_GPU_LOAD] = max(m[MAX_OBJ_GPU_LOAD], lb_data[MAX_OBJ_GPU_LOAD]);

    if (m[ITER_NO] != lb_data[ITER_NO]) {
      CkPrintf("Error!!! Reduction is intermingled between iteration %lf \
        and %lf\n", lb_data[ITER_NO], m[ITER_NO]);
      CkAbort("Intermingling iterations in MetaBalancer\n");
    }
  }

  std::vector<double> out(metalbPayloadDoubles(devices.size()));
  memcpy(out.data(), lb_data, STATS_COUNT * sizeof(double));
  out[METALB_NDEV_SLOT] = (double)devices.size();
  int d = 0;
  for (const auto& kv : devices) {  // std::map: deterministic order by device id
    out[METALB_DEV_BASE + 2 * d] = metalbDevIdToSlot(kv.first);
    out[METALB_DEV_BASE + 2 * d + 1] = kv.second;
    d++;
  }
  return CkReductionMsg::buildNew(out.size() * sizeof(double), out.data(),
                                  msgs[0]->getReducer());
}

/*global*/ CkReduction::reducerType lbDataCollectionType;
/*initnode*/ void registerLBDataCollection(void) {
  lbDataCollectionType = CkReduction::addReducer(lbDataCollection, true, "lbDataCollection");
}

CkGroupID _metalb;
CkGroupID _metalbred;

CkpvDeclare(int, metalbInited);  /**< true if metabalancer is inited */

// mainchare
MetaLBInit::MetaLBInit(CkArgMsg *m) {
#if CMK_LBDB_ON
  if (_lb_args.metaLbOn()) {
    _metalbred = CProxy_MetaBalancerRedn::ckNew();
    _metalb = CProxy_MetaBalancer::ckNew();
  }
#endif
  delete m;
}

// called from init.C
void _metabalancerInit() {
  _registerCommandLineOpt("+MetaLBNoObjTimer");
  CkpvInitialize(int, metalbInited);
  CkpvAccess(metalbInited) = 0;
  char **argv = CkGetArgv();
  double ignored;
  if (CmiGetArgDoubleDesc(argv, "+MetaLBNoObjTimer", &ignored,
        "Accepted and ignored: PE 0 asks the PEs without objects to report") &&
      CkMyPe() == 0) {
    CkPrintf("Warning: +MetaLBNoObjTimer has no effect and can be removed.\n");
  }
}

void MetaBalancer::initnodeFn() {
}

// called by my constructor
void MetaBalancer::init(void) {
  lbmanager = (LBManager *)CkLocalBranch(_lbmgr);
  CkpvAccess(metalbInited) = 1;
  total_load_vec.resize(VEC_SIZE, 0.0);
  total_count_vec.resize(VEC_SIZE, 0);
  max_objs_vec.resize(VEC_SIZE, 0);
  max_load_vec.resize(VEC_SIZE, 0.0);
  min_load_vec.resize(VEC_SIZE, MAXDOUBLE);
  prev_idle = 0.0;
  prev_bytes = prev_msgs = 0;
  prev_outsidepemsgs = prev_outsidepebytes = 0;
  prev_hops = prev_hopbytes = 0;
  prev_avg_load = 0;
  alpha_beta_cost_to_load = 1.0; // Some random value. TODO: Find the actual
  chare_pup_size = 0;

  metaRdnGroup = (MetaBalancerRedn*)CkLocalBranch(_metalbred);

  adaptive_lbdb.lb_iter_no = -1;

  // If metabalancer enabled, initialize the variables
  adaptive_struct.tentative_period =  INT_MAX;
  adaptive_struct.final_lb_period =  INT_MAX;
  adaptive_struct.lb_calculated_period = INT_MAX;
  adaptive_struct.lb_iteration_no = -1;
  adaptive_struct.finished_iteration_no = -1;
  adaptive_struct.global_max_iter_no = 0;
  adaptive_struct.tentative_max_iter_no = -1;
  adaptive_struct.in_progress = false;
  adaptive_struct.lb_strategy_cost = 0.0;
  adaptive_struct.lb_migration_cost = 0.0;
  adaptive_struct.lb_msg_send_no = 0;
  adaptive_struct.lb_msg_recv_no = 0;
  adaptive_struct.total_syncs_called = 0;
  adaptive_struct.last_lb_type = -1;

  lb_step_in_flight_ = false;
  lb_step_seq_ = 0;
  gpu_steps_resumed_ = 0;
  gpu_start_no_ = 0;
  gpu_vote_seq_ = -1;
  gpu_vote_count_ = 0;
  gpu_vote_max_ = -1;


  // This is indicating if the load balancing strategy and migration started.
  // This is mainly used to register callbacks for noobj pes. They would
  // register as soon as resumefromsync is called. On receiving the handles at
  // the central pe, it clears the previous handlers and sets lb_in_progress
  // to false so that it doesn't clear the handles.
  lb_in_progress = false;

  is_prev_lb_refine = -1;
  switch_acks = 0;
  node_switch_acks = 0;
  model_features_iter = -1;
  stats_without_step = -1;
  no_obj_trigger_held = false;
  no_obj_triggered_iter = -1;
  stream_open_noted_ = false;
  no_obj_requested_ = false;
  withheld_iter_ = withheld_epoch_ = -1;
  noticed_iter_ = noticed_epoch_ = -1;
  reported_empty_ = false;
  if (_lb_args.metaLbModelDir() != NULL) {
    current_balancer = -1;
    if (CkMyPe() == 0) {
      srand(time(NULL));
      rFmodel = new ForestModel;
      rFmodel->readModel(_lb_args.metaLbModelDir());
    }
  }
}

void MetaBalancer::pup(PUP::er& p) {
  if (p.isUnpacking()) {
    lbmanager = (LBManager *)CkLocalBranch(_lbmgr);
    metaRdnGroup = (MetaBalancerRedn*)CkLocalBranch(_metalbred);
  }
  p|prev_idle;
  p|alpha_beta_cost_to_load;
  p|is_prev_lb_refine;
  p|lb_in_progress;
  p|prev_bytes;
  p|prev_msgs;
  p|prev_outsidepemsgs;
  p|prev_outsidepebytes;
  p|prev_hops;
  p|prev_hopbytes;
  p|prev_avg_load;
  p|chare_pup_size;
}


void MetaBalancer::ResumeClients() {
  lb_step_in_flight_ = false;

  // The GPU trigger runs a free-running sample stream: every PE completes every
  // sample index in order, forever, which is what keeps their contributions to
  // this reduction lined up with each other. Resetting the counters here -- safe
  // in the wall-time path only because its period agreement guarantees every PE
  // has contributed the same number of times by now -- would desynchronize them.
  if (gpuTriggerOn()) {
    // This PE can be asked for the next step (the vote, GpuCollectIter) before
    // it resumes this one: the resume and the vote are not ordered, and under
    // +LBNoSyncResume PEs resume apart. Its samples belong to that step from
    // then on.
    gpu_steps_resumed_++;
    lb_step_in_flight_ = CkpvAccess(_lbStepRequested) > gpu_steps_resumed_;
    if (lb_in_progress) {
      lbdb_no_obj_callback.clear();
      lb_in_progress = false;
    }
    ReportNoObj();
    return;
  }

  ResetSampleStream();
  if (lb_in_progress) {
    lbdb_no_obj_callback.clear();
    lb_in_progress = false;
  }
  ReportNoObj();
}

// The wall-time sample stream starts again: index 1 is the next one every PE
// contributes.
void MetaBalancer::ResetSampleStream() {
  adaptive_lbdb.history_data.clear();

  adaptive_struct.tentative_period =  INT_MAX;
  adaptive_struct.final_lb_period =  INT_MAX;
  adaptive_struct.lb_calculated_period = INT_MAX;
  adaptive_struct.lb_iteration_no = -1;
  adaptive_struct.finished_iteration_no = -1;
  adaptive_struct.global_max_iter_no = 0;
  adaptive_struct.tentative_max_iter_no = -1;
  adaptive_struct.in_progress = false;
  // TODO: Comment out setting of lb_strategy_cost and lb_migration_cost to 0 because by the time migration cost is set,
  // ResumeClients might already be called thereby resetting strat_cost.
  adaptive_struct.lb_strategy_cost = 0.0;
  adaptive_struct.lb_migration_cost = 0.0;
  adaptive_struct.lb_msg_send_no = 0;
  adaptive_struct.lb_msg_recv_no = 0;
  adaptive_struct.total_syncs_called = 0;
  model_features_iter = -1;
  stats_without_step = -1;
  no_obj_trigger_held = false;
  reported_empty_ = false;

  prev_idle = 0.0;
  prev_bytes = prev_msgs = 0;
  prev_outsidepemsgs = prev_outsidepebytes = 0;
  prev_hops = prev_hopbytes = 0;
}

// In-memory restart sets LBManager's resume epoch back to 0 on every PE, so
// the startup request runs again, and flushes this group's reductions. It runs
// after the PEs' elements are removed and before they are restored: on the
// wall-time path every PE starts the sample stream again, which the restored
// elements join at index -1 (metaLBJoin), whatever index each PE had
// reached or contributed empty before the flush. While the rollback runs, the
// removal neither closes indices (~CkMigratable) nor reports a PE empty
// (NoteDeparture), and triggers are ignored (TriggerAdaptiveReduction); the
// restored elements do not sample before the rollback is over.
void MetaBalancer::flushStates() {
  CBase_MetaBalancer::flushStates();
  stream_open_noted_ = false;
  no_obj_requested_ = false;
  if (gpuTriggerOn()) return;
  ResetSampleStream();
  std::fill(total_load_vec.begin(), total_load_vec.end(), 0.0);
  std::fill(total_count_vec.begin(), total_count_vec.end(), 0);
  std::fill(max_objs_vec.begin(), max_objs_vec.end(), 0);
  std::fill(max_load_vec.begin(), max_load_vec.end(), 0.0);
  std::fill(min_load_vec.begin(), min_load_vec.end(), MAXDOUBLE);
  no_obj_triggered_iter = -1;
  withheld_iter_ = withheld_epoch_ = -1;
  noticed_iter_ = noticed_epoch_ = -1;
}

int MetaBalancer::get_iteration() {
  return adaptive_struct.lb_iteration_no;
}

int MetaBalancer::get_finished_iteration() {
  return adaptive_struct.finished_iteration_no;
}

// The first sample index still open on this PE. No element contributes index
// 0 (sampleMetaLBLoad increments before contributing), so the count loops
// start at 1 even while nothing has finished: a credit to index 0 would stop
// the closing loop there, and would sit in ring slot 0 until index VEC_SIZE.
static inline int firstOpenIndex(int finished) { return finished + 1 > 1 ? finished + 1 : 1; }

int MetaBalancer::contributors() const { return CkSyncBarrier::object()->numClients(); }

void MetaBalancer::AdjustCountForNewContributor(int it_n) {
#if CMK_LBDB_ON
  int index;
  const int first = firstOpenIndex(get_finished_iteration());

  // it_n is the first iteration this chare will contribute to.
  // If the finished_iteration_no is < it_n, then we need to update the counts
  // of all the other iterations from finished_iteration_no + 1 to it_n to
  // discount the newly added chares.
  for (int i = first; i <= it_n; i++) {
    index = i % VEC_SIZE;
    total_count_vec[index]++;
  }
  // A migrant can carry a count past every sample taken here; the indices it
  // is credited for are then this PE's highest (AdjustCountForDeadContributor
  // closes up to it).
  if (it_n > adaptive_struct.lb_iteration_no) adaptive_struct.lb_iteration_no = it_n;

  // The credit can be the last contribution an index was waiting for: under
  // the GPU trigger an element joins a stream at its first sample there, after
  // the other elements of its PE have contributed. Close such indices now, in
  // order, stopping at the first one still short -- ContributeStats moves
  // finished_iteration_no forward, so an index left open here would be skipped
  // for good, and its ring slot would hold a stale count when it came round
  // again.
  for (int i = first; i <= it_n; i++) {
    index = i % VEC_SIZE;
    if (total_count_vec[index] != contributors()) break;
    ContributeStats(i);
  }
#endif
}

void MetaBalancer::AdjustCountForDeadContributor(int it_n) {
#if CMK_LBDB_ON
  int index;
  // it_n is the last iteration this chare contributed to.
  // If the finished_iteration_no is < it_n, then we need to update the counts
  // of all the other iterations from finished_iteration_no + 1 to it_n.
  for (int i = firstOpenIndex(get_finished_iteration()); i <= it_n; i++) {
    index = i % VEC_SIZE;
    total_count_vec[index]--;
  }

  // Check whether any of the future iterations now become valid. Strictly in
  // order, stopping at the first one that is still short: ContributeStats moves
  // finished_iteration_no forward, so closing a later index before an earlier
  // one would skip the earlier one for good. It starts at the first index
  // still open: an element that has not sampled since the last resume has
  // it_n -1, and index 0 is never contributed.
  const int closeFrom = std::max(it_n + 1, firstOpenIndex(get_finished_iteration()));
  // The element has already left the barrier (~CkMigratable), so the count of
  // contributors no longer includes it.
  for (int i = closeFrom; i <= adaptive_struct.lb_iteration_no; i++) {
    index = i % VEC_SIZE;
    if (total_count_vec[index] != contributors()) break;
    ContributeStats(i);
  }
#endif
}

// An element that uses AtSync is leaving this PE (migrateMe, a step's
// migration, deletion), whether or not it ever joined the sample stream; it has
// already left the barrier (~CkMigratable). If it was the last one, the PE
// reports as an empty PE from now on (ReportEmpty), or PE
// 0 waits for its samples until an object arrives. Under the GPU trigger this
// also asks it for the index PE 0 is waiting on now, which covers a report
// dropped earlier while an element that never sampled was here
// (GpuEmptyReport). On the wall-time path a PE emptied during a step reports at
// its resume instead (ResumeClients), and one emptied by an in-memory rollback
// does not report (no contribution may cross the flush; see flushStates).
void MetaBalancer::NoteDeparture() {
#if CMK_LBDB_ON
  if (!gpuTriggerOn() && (CkSyncBarrier::object()->stepInFlight() || CkInRestarting())) return;
  if (contributors() > 0) return;
  ReportEmpty();
#endif
}

void MetaBalancer::SetCharePupSize(size_t psize) {
  //pup method of the application should not have issues like 
  //deleting datastructures without if(isPacking)
  chare_pup_size = psize;
}

bool MetaBalancer::AddLoad(int it_n, double load) {
#if CMK_LBDB_ON
  int index = it_n % VEC_SIZE;
  total_count_vec[index]++;
  {
    const int now = contributors();
    if (now > max_objs_vec[index]) max_objs_vec[index] = now;
  }
  adaptive_struct.total_syncs_called++;
  DEBAD(("At PE %d Total contribution for iteration %d is %d \
      contributors %d\n", CkMyPe(), it_n, total_count_vec[index],
      contributors()));

  // sampleMetaLBLoad drops the samples of a migrant for indices this PE closed
  // without it, so this is a second contribution.
  if (it_n <= adaptive_struct.finished_iteration_no) {
    CkAbort("Error!! Received load for iteration that has contributed\n");
  }
  if (it_n > adaptive_struct.lb_iteration_no) {
    adaptive_struct.lb_iteration_no = it_n;
  }
  total_load_vec[index] += load;
  if (load > max_load_vec[index]) {
    max_load_vec[index] = load;
  }
  if (load < min_load_vec[index]) {
    min_load_vec[index] = load;
  }
  if (total_count_vec[index] > max_objs_vec[index]) {
    CkPrintf("iteration %d received %d contributions and expected %d\n", it_n,
        total_count_vec[index], max_objs_vec[index]);
    CkAbort("Abort!!! Received more contribution");
  }
  if (total_count_vec[index] == contributors()){
    ContributeStats(it_n);
  }
#endif
  return true;
}

void MetaBalancer::ContributeStats(int it_n) {
#if CMK_LBDB_ON
  int index = it_n % VEC_SIZE;

  double idle_time, bg_walltime, cpu_bgtime;
  lbmanager->IdleTime(&idle_time);
  lbmanager->BackgroundLoad(&bg_walltime, &cpu_bgtime);

  int bytes, msgs, outsidepemsgs, outsidepebytes, num_nghbors, hops, hopbytes;
  bytes = msgs = outsidepemsgs = outsidepebytes = num_nghbors = hops = hopbytes = 0;
  if(_lb_args.traceComm())
    lbmanager->GetCommInfo(bytes, msgs, outsidepemsgs,
      outsidepebytes, num_nghbors, hops, hopbytes);


  // One sample per contributor and index. An index that the departure of the
  // PE's last contributor closes has none.
  const int n_contrib = contributors();
  int sync_for_bg = adaptive_struct.total_syncs_called + n_contrib;
  if (sync_for_bg != 0) bg_walltime = bg_walltime * n_contrib / sync_for_bg;

  if (it_n < NEGLECT_IDLE) {
    prev_idle = idle_time;
  }
  idle_time -= prev_idle;

  // The chares do not contribute their 0th iteration load. So the total syncs
  // in reality is total_syncs_called + obj_counts
  int total_countable_syncs = adaptive_struct.total_syncs_called +
    (1 - NEGLECT_IDLE) * n_contrib; // TODO: Fix me!
  if (total_countable_syncs != 0) {
    idle_time = idle_time * n_contrib / total_countable_syncs;
  }

  // One device entry when this PE is reporting GPU load, none otherwise. Sized
  // up front so lb_data stays valid for the whole function.
#if CMK_GPU
  const bool report_device = gpuTriggerOn();
#else
  const bool report_device = false;
#endif
  std::vector<double> payload(metalbPayloadDoubles(report_device ? 1 : 0), 0.0);
  double* lb_data = payload.data();
  lb_data[0] = it_n;
  lb_data[NUM_PROCS] = 1;
  lb_data[TOTAL_LOAD] = total_load_vec[index]; // For average load
  lb_data[MAX_LOAD] = total_load_vec[index]; // For max load
  lb_data[MIN_LOAD] = total_load_vec[index]; // For min load;
  // Set utilization
  if (total_load_vec[index] == 0.0) {
    lb_data[IDLE_TIME] = 0.0;
    lb_data[UTILIZATION] = 0.0;
    lb_data[MAX_UTIL] = 0.0;
  } else {
    lb_data[IDLE_TIME] = total_load_vec[index]/(idle_time + total_load_vec[index]);
    lb_data[UTILIZATION] = total_load_vec[index]/(idle_time + total_load_vec[index]);
    lb_data[MAX_UTIL] = total_load_vec[index]/(idle_time + total_load_vec[index]);
  }
  lb_data[TOTAL_LOAD_W_BG] = lb_data[TOTAL_LOAD] + bg_walltime;
  lb_data[MIN_BG] = lb_data[TOTAL_LOAD_W_BG];
  lb_data[MAX_LOAD_W_BG] = lb_data[TOTAL_LOAD_W_BG];
  lb_data[TOTAL_KBYTES] = ((double) bytes/1024.0);
  lb_data[TOTAL_KMSGS] = ((double) msgs/1024.0);
  lb_data[WITHIN_PE_KBYTES] = ((double) outsidepemsgs/1024.0);
  lb_data[OUTSIDE_PE_KBYTES] = ((double) outsidepebytes/1024.0);
  lb_data[SUM_COMM_NEIGHBORS] = num_nghbors;
  lb_data[MAX_COMM_NEIGHBORS] = 0; // TODO
  lb_data[SUM_OBJ_COUNT] = n_contrib;
  lb_data[MAX_OBJ_COUNT] = lb_data[SUM_OBJ_COUNT];
  lb_data[SUM_OBJ_LOAD] = total_load_vec[index];
  lb_data[MAX_OBJ_LOAD] = max_load_vec[index];
  lb_data[MIN_OBJ_LOAD] = min_load_vec[index];
  lb_data[LOAD_STDEV2] = (total_load_vec[index] - prev_avg_load)*
      (total_load_vec[index] - prev_avg_load);
  lb_data[LOAD_SKEWNESS] = (total_load_vec[index] - prev_avg_load)*
      (total_load_vec[index] - prev_avg_load) *
      (total_load_vec[index] - prev_avg_load);
  lb_data[LOAD_KURTOSIS] = lb_data[LOAD_STDEV2]*lb_data[LOAD_STDEV2];
  lb_data[TOTAL_OVERLOADED_PES] = (total_load_vec[index] > prev_avg_load) ? 1 : 0;
  lb_data[SUM_HOPS] = 0;
  lb_data[SUM_HOP_KBYTES] = 0;
  if (msgs > 0) {
    lb_data[SUM_HOPS] = (double) hops;
    lb_data[SUM_HOP_KBYTES] = ((double) hopbytes/1024.0);
  }
  lb_data[MAX_ITER_TIME] = total_load_vec[index] + idle_time;
  // A sample taken while a step is in flight straddles ClearLoads and a round
  // of migrations. It is contributed anyway -- skipping it would leave this PE
  // one reduction behind everyone else -- but flagged so PE 0 ignores it.
  lb_data[STEP_IN_FLIGHT] = lb_step_in_flight_ ? 1.0 : 0.0;
  lb_data[METALB_NDEV_SLOT] = report_device ? 1.0 : 0.0;

#if CMK_GPU
  if (report_device) {
#if CMK_CUDA
    // Built once per sample per process (the epoch), from the records since the
    // process's previous build -- its previous sample or LB round -- so what is
    // read here is this PE's share of its device's load over that window.
    hapiPrepareCuptiLoads((uint64_t)it_n);
    {
      // Another PE of this process, or the LB helper thread, can be rebuilding
      // the map for a later epoch: read it under the lock that build holds.
      GPUManager& gm = CsvAccess(gpu_manager);
      std::lock_guard<std::mutex> lk(gm.cupti_prepare_lock_);
      lbmanager->SetObjGPULoad(gm.cupti_obj_norm_load_);
    }
#endif
    // Without CUPTI (HIP) only declared GPU loads are nonzero; a sample whose
    // device loads sum to zero does not trigger (EvaluateGpuSample).
    lb_data[METALB_DEV_BASE] = metalbDevIdToSlot(metalbMyDeviceId());
    lb_data[METALB_DEV_BASE + 1] = lbmanager->GetTotalObjGPULoad();
    lb_data[MAX_OBJ_GPU_LOAD] = lbmanager->GetMaxObjGPULoad();
  }
#endif

  total_load_vec[index] = 0.0;
  total_count_vec[index] = 0;
  max_objs_vec[index] = 0;
  max_load_vec[index] = 0.0;
  min_load_vec[index] = MAXDOUBLE;

  adaptive_struct.finished_iteration_no = it_n;
  if (lbmanager->resumeEpoch() == 0) SampleStreamOpen();

  DEBADDETAIL(("[%d] sends total load %lf idle time %lf utilization %lf at iter %d\n",
        CkMyPe(), total_load_vec[index], idle_time,
        lb_data[5], adaptive_struct.finished_iteration_no));

  if (gpuTriggerOn()) {
    // Point to point, keyed by sample index -- see MetaBalancer::gpu_samples_
    // for why this stream cannot ride the reduction.
    thisProxy[0].ReceiveGpuSample(payload.size(), payload.data());
  } else {
    CkCallback cb(CkReductionTarget(MetaBalancer, ReceiveMinStats),
          thisProxy[0]);
    contribute(payload.size()*sizeof(double), payload.data(), lbDataCollectionType, cb);
  }

#endif
}

// PE 0: fold one PE's sample into the accumulator for its index, and evaluate
// the index once every PE has reported it.
void MetaBalancer::ReceiveGpuSample(int n, double* data) {
  const int sample_no = (int)data[ITER_NO];
  if (sample_no <= gpu_sample_evaluated_) return;  // stale, already decided

  GpuSampleAcc& acc = gpu_samples_[sample_no];
  acc.pes_reported += (int)data[NUM_PROCS];
  if (data[STEP_IN_FLIGHT] > 0.0) acc.step_in_flight = true;
  acc.host_sum += data[TOTAL_LOAD];
  acc.host_obj_max = std::max(acc.host_obj_max, data[MAX_OBJ_LOAD]);
  acc.dev_obj_max = std::max(acc.dev_obj_max, data[MAX_OBJ_GPU_LOAD]);
  const int n_dev = metalbDeviceCount(n);
  for (int d = 0; d < n_dev; d++) {
    const double* pair = data + METALB_DEV_BASE + 2 * d;
    acc.device_load[metalbSlotToDevId(pair[0])] += pair[1];
  }

  if (acc.pes_reported < CkNumPes()) {
    // A PE whose objects are all parked can be several samples behind, so a few
    // indices are legitimately open at once. Cap it so a PE that stops
    // reporting for good cannot grow this without bound. An index dropped here
    // is given up for good: a late report of it is stale, and the PEs without
    // objects, which report only when asked, are asked for the next one.
    if (gpu_samples_.size() > METALB_MAX_OPEN_SAMPLES) {
      while (gpu_samples_.size() > METALB_MAX_OPEN_SAMPLES) {
        gpu_sample_evaluated_ = gpu_samples_.begin()->first;
        gpu_samples_.erase(gpu_samples_.begin());
      }
      RequestEmptyReports(gpu_sample_evaluated_ + 1);
    }
    return;
  }

  EvaluateGpuSample(sample_no, acc);
  gpu_sample_evaluated_ = sample_no;
  // Anything at or below the index just decided can no longer say anything new.
  gpu_samples_.erase(gpu_samples_.begin(), gpu_samples_.upper_bound(sample_no));
}

// PE 0: decide from the merged per-device GPU loads whether to ask everyone to
// balance. Only while the device dimension binds, decided by the arithmetic
// the strategies use (LBLoadDim.h): when the host binds the step, evening out
// the devices does not shorten it, so a step would pay for its migrations and
// gain nothing, and the devices' imbalance would ask for one at every sample.
// That holds whatever the strategy balances: MetisLB balances host time then,
// and GreedyRefineCentralGPULB, which balances device time whichever binds,
// is not asked for a step. Unlike the wall-time path below, this predicts no
// period. The step is requested now and every chare joins it at its next
// AtSyncStart, one application iteration later, however many iterations apart
// the samples are.
void MetaBalancer::EvaluateGpuSample(int sample_no, const GpuSampleAcc& acc) {
  // Keep PEs that hold no objects reporting, or their samples never arrive and
  // no index ever completes.
  RequestEmptyReports(sample_no + 1);

  // Some PE took this sample across a ClearLoads and a round of migrations, or
  // the step we asked for last time has not finished. Either way the loads here
  // describe nothing we can act on.
  if (acc.step_in_flight || lb_step_in_flight_) return;

  const int n_dev = (int)acc.device_load.size();
  double max_dev = 0.0, sum_dev = 0.0;
  for (const auto& kv : acc.device_load) {
    sum_dev += kv.second;
    if (kv.second > max_dev) max_dev = kv.second;
  }
  if (n_dev < 2 || sum_dev <= 0.0) return;  // nothing to be imbalanced against

  LBCriticality c;
  c.pes = CkNumPes();
  c.gpus = n_dev;
  c.sumHost = acc.host_sum;
  c.maxHost = acc.host_obj_max;
  c.sumDev = sum_dev;
  c.maxDev = acc.dev_obj_max;
  const bool deviceBinds = lbResolveDeviceDim(c);

  const double avg_dev = sum_dev / n_dev;
  const double ratio = max_dev / avg_dev;
  const double tolerance = _lb_args.metaLbGpuTolerance();
  const bool trigger = deviceBinds && (ratio > tolerance);
  if (_lb_args.debug()) {
    CkPrintf("[MetaLB] sample=%d gpu-dev n=%d max=%g avg=%g ratio=%g tol=%g%s\n",
             sample_no, n_dev, max_dev, avg_dev, ratio, tolerance,
             trigger ? " -> LB" : deviceBinds ? "" : " (host binds)");
  }
  if (!trigger) return;

  // Claim the step here rather than waiting for our own broadcast to come back,
  // so samples already in flight cannot trigger a second one.
  lb_step_in_flight_ = true;
  // Agree on which iteration to balance at before asking anyone to balance.
  // Telling chares to join at their next AtSyncStart instead lets each one enter
  // at whatever iteration the broadcast happened to reach it, and a chare that
  // stops there starves the neighbours it owes data to, so they never reach
  // their own join and the barrier never fills.
  // The floor goes out with the vote so that no chare can run past the count
  // that is about to be agreed. PE 0's own next count will do: chares already
  // beyond it simply stop at their next AtSyncStart instead.
  thisProxy.GpuCollectIter(++lb_step_seq_, gpu_start_no_ + 1);
}

// Every PE reports how far its chares have got, point to point. A reduction
// would pair this with whatever else is in flight on the same group; there is
// exactly one of these per step, so counting the replies is simpler and cannot
// be knocked out of step by a chare that migrates mid-vote.
void MetaBalancer::GpuCollectIter(int seq, int tentative) {
  if (seq > CkpvAccess(_lbStepRequested)) {
    CkpvAccess(_lbStepRequested) = seq;
    CkpvAccess(_lbStepTentative) = tentative;
    CkpvAccess(_lbStepPeriod) = 0;  // not agreed yet
    if (seq > gpu_steps_resumed_) lb_step_in_flight_ = true;
  }
  thisProxy[0].GpuReportIter(seq, gpu_start_no_);
}

void MetaBalancer::GpuReportIter(int seq, int iter) {
  CmiAssert(CkMyPe() == 0);
  if (seq != gpu_vote_seq_) {
    gpu_vote_seq_ = seq;
    gpu_vote_count_ = 0;
    gpu_vote_max_ = -1;
  }
  if (iter > gpu_vote_max_) gpu_vote_max_ = iter;
  if (++gpu_vote_count_ < CkNumPes()) return;

  // One past the furthest any chare reported. Nothing can have gone beyond it:
  // a chare advances at most one call past the count it reported before it
  // reaches the tentative floor and stops.
  const int period = gpu_vote_max_ + 1;
  if (_lb_args.debug())
    CkPrintf("[MetaLB] step %d agreed at lbIterNo %d\n", seq, period);
  thisProxy.RequestLBStep(seq, period);
}

// Every PE: a step has been agreed, and the count to join it at. Chares pick it
// up at the AtSyncStart where their own lbIterNo reaches that count -- the same
// application iteration on every chare. Nothing parks waiting for it.
void MetaBalancer::RequestLBStep(int seq, int period) {
  if (seq < CkpvAccess(_lbStepRequested)) return;
  // The step is over here already: this PE has no elements, so its part did not
  // wait for this message. Flagging the samples now would flag every later one.
  // No element here needs the count either: any that arrives or is created
  // from now on has seen this step (lbStepSeen).
  if (seq <= gpu_steps_resumed_) return;
  lb_step_in_flight_ = true;
  CkpvAccess(_lbStepRequested) = seq;
  CkpvAccess(_lbStepPeriod) = period;
  if (_lb_args.debug() > 1)
    CkPrintf("[%d] MetaLB: step %d agreed at lbIterNo %d\n", CkMyPe(), seq, period);
  // Let go of whatever stopped at the tentative floor: each of those chares
  // either joins now or keeps iterating up to the agreed count.
  lbmanager->MetaLBResumeWaitingChares(period);
}

void MetaBalancer::ReceiveMinStats(double *load, int n) {
    // verify number of elements sent for reduction
  CmiAssert(n == METALB_DEV_BASE);
  double pe_count = load[NUM_PROCS];
  double avg_load = load[TOTAL_LOAD]/load[NUM_PROCS];
  double max_load = load[MAX_LOAD];
  double min_load = load[MIN_LOAD];
  double avg_utilization = load[IDLE_TIME]/load[NUM_PROCS];
  double min_utilization = load[UTILIZATION];
  int iteration_n = (int) load[ITER_NO];
  double avg_load_bg = load[TOTAL_LOAD_W_BG]/load[NUM_PROCS];
  double min_load_bg = load[MIN_BG];
  double max_load_bg = load[MAX_LOAD_W_BG];
  int total_objs = (int) load[SUM_OBJ_COUNT];
  double total_Kbytes = load[TOTAL_KBYTES];
  double total_Kmsgs = load[TOTAL_KMSGS];
  double total_outsidepeKmsgs = load[WITHIN_PE_KBYTES];
  double total_outsidepeKbytes = load[OUTSIDE_PE_KBYTES];
  double avg_bg = avg_load_bg - avg_load;
  double avg_comm_neighbors = load[SUM_COMM_NEIGHBORS]/total_objs;
  double max_comm_neighbors = load[MAX_COMM_NEIGHBORS];
  double avg_obj_load = load[SUM_OBJ_LOAD]/total_objs;
  double min_obj_load = load[MIN_OBJ_LOAD];
  double max_obj_load = load[MAX_OBJ_LOAD];
  double avg_hops = load[SUM_HOPS]/(total_Kmsgs*1024.0); // The messages are in K
  double avg_hop_Kbytes = load[SUM_HOP_KBYTES]/(total_Kmsgs*1024.0);
  double standard_dev = sqrt(load[LOAD_STDEV2]/load[NUM_PROCS]);
  double skewness = load[LOAD_SKEWNESS]/(load[NUM_PROCS] * standard_dev * standard_dev *
      standard_dev);
  double kurtosis = load[LOAD_KURTOSIS]/(load[NUM_PROCS] * standard_dev * standard_dev *
      standard_dev * standard_dev) - 3;
  int ovld_pes = (int) load[TOTAL_OVERLOADED_PES];
  double max_utilization = load[MAX_UTIL];
  double app_iteration_time = load[MAX_ITER_TIME];

  // Features to be output
  double pe_imbalance = max_load/avg_load;
  double pe_load_std_frac = standard_dev/avg_load;
  double pe_with_bg_imb = max_load_bg/avg_load_bg;
  double bg_load_frac = avg_bg/avg_load;
  double pe_gain = max_load - avg_load;
  double internal_bytes_frac = (total_Kbytes-total_outsidepeKbytes)/total_Kbytes;
  double comm_comp_ratio = (_lb_args.alpha()*total_Kmsgs+_lb_args.beta()*total_Kbytes)/(avg_load*pe_count);

	// Set the max and avg to be the load with background
  double max, avg, min;
	max = max_load_bg;
	avg = avg_load_bg;
  min = min_load_bg;
  thisProxy.PreviousAvgLoad(avg_load);

  DEBAD(("** [%d] Iteration Avg load: %lf Max load: %lf Avg Util : %lf \
      Min Util : %lf for %lf procs\n",iteration_n, avg, max, avg_utilization,
      min_utilization, load[1]));

   if(!adaptive_lbdb.history_data.empty()){ // probably a better check exists than this
    double mslope, aslope, mc, ac;
    double new_load_percent = max/avg;
    getLineEq(new_load_percent, aslope, ac, mslope, mc);


//    fprintf(fp,"\n%d %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf %f %lf \
//        %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf %0.7lf %lf ",
//        iteration_n, avg_load, min_load, max_load, standard_dev,
//        avg_load_bg, min_load_bg, max_load_bg,
//        avg_bg, avg_utilization, min_utilization, max_utilization,
//        avg_obj_load, min_obj_load, max_obj_load, total_objs/pe_count, pe_count,
//        total_bytes, total_msgs,
//        total_outsidepebytes, total_outsidepemsgs,
//        total_bytes-total_outsidepebytes, total_msgs-total_outsidepemsgs,
//        avg_comm_neighbors, mslope, aslope,
//        avg_hops, avg_hop_bytes, _lb_args.alpha(), _lb_args.beta(),
//        app_iteration_time);

    DEBAD(
        ("Features:%lf %lf %lf %lf %lf %lf %lf %lf \
       %lf %lf %lf %lf %lf %lf %lf %lf %lf \
       %lf %lf %lf %lf %lf %lf %lf %d %lf\n",
         pe_imbalance, pe_load_std_frac, pe_with_bg_imb, bg_load_frac, pe_gain,
         avg_utilization, min_utilization, max_utilization, avg_obj_load, min_obj_load,
         max_obj_load, total_objs / pe_count, pe_count, total_Kbytes, total_Kmsgs,
         total_outsidepeKbytes / total_Kbytes, total_outsidepeKmsgs / total_Kmsgs,
         internal_bytes_frac, avg_comm_neighbors, mslope, aslope, avg_hops,
         avg_hop_Kbytes, comm_comp_ratio, chare_pup_size, app_iteration_time));

    // The model's input for the highest iteration seen; StartLBStep evaluates
    // the model if that is the iteration that balances.
    if (_lb_args.metaLbModelDir() != NULL && iteration_n > model_features_iter) {
      model_features_iter = iteration_n;
      model_features = {pe_imbalance,
                        pe_load_std_frac,
                        pe_with_bg_imb,
                        0,
                        bg_load_frac,
                        pe_gain,
                        avg_utilization,
                        min_utilization,
                        max_utilization,
                        avg_obj_load,
                        min_obj_load,
                        max_obj_load,
                        total_objs / pe_count,
                        pe_count,
                        total_Kbytes,
                        total_Kmsgs,
                        total_outsidepeKbytes / total_Kbytes,
                        total_outsidepeKmsgs / total_Kmsgs,
                        internal_bytes_frac,
                        (total_Kbytes - total_outsidepeKbytes) / total_Kmsgs,
                        avg_comm_neighbors,
                        mslope,
                        aslope,
                        avg_hops,
                        avg_hop_Kbytes,
                        comm_comp_ratio};
    }
    DEBAD(("mslope %lf aslope %lf\n", mslope, aslope));

    pe_ld_skewness = skewness;
    pe_ld_kurtosis = kurtosis;
    total_ovld_pes = ovld_pes;
  }

  // This iteration balances if it is the final period and no period decision
  // is pending. A pending decision can still move the period, so then
  // LoadBalanceDecisionFinal starts the step or sends the trigger.
  const bool step_now =
      adaptive_struct.final_lb_period == iteration_n && !adaptive_struct.in_progress;

  // PEs with no objects contribute to the next iteration's reduction, unless
  // this iteration balances or no PE had an object: empty samples would then
  // only feed each other. Such an index is withheld until a PE that reported
  // empty gains an object (ObjectNotice), which may have come first.
  const int epoch_now = lbmanager->resumeEpoch();
  const bool objects = total_objs > 0 ||
      (noticed_epoch_ == epoch_now && noticed_iter_ >= iteration_n);
  if (!step_now && objects) {
    if (adaptive_struct.in_progress) {
      no_obj_trigger_held = true;
    } else {
      TriggerNoObjPes(iteration_n);
    }
  } else if (!step_now) {
    withheld_iter_ = iteration_n;
    withheld_epoch_ = epoch_now;
  }

  // Store the data for this iteration. An index no PE contributed with an
  // object carries no load (max = avg = 0): it neither enters the history the
  // period is fitted to nor decides anything.
  adaptive_lbdb.lb_iter_no = iteration_n;
  AdaptiveData data;
  data.iteration = adaptive_lbdb.lb_iter_no;
  data.max_load = max;
  data.avg_load = avg;
  data.min_utilization = min_utilization;
  data.avg_utilization = avg_utilization;
  if (total_objs > 0) {
    adaptive_lbdb.history_data.push_back(data);
    if (iteration_n == 1 && avg > 0.0) {
      adaptive_struct.info_first_iter.max_avg_ratio = max/avg;
    }
  }


  if (step_now) {
    StartLBStep(iteration_n);
  } else {
    stats_without_step = std::max(stats_without_step, iteration_n);
  }
  if (total_objs == 0) return;

  // If lb period inform is in progress, dont inform again.
  // If this is the lb data corresponding to the final lb period informed, then
  // don't recalculate as some of the processors might have already gone into
  // LB_STAGE.
  if (adaptive_struct.in_progress || 
      (adaptive_struct.final_lb_period == iteration_n)) {
    return;
  }

	// If the utilization is beyond 90%, then do nothing
	if (data.avg_utilization >= 0.90) {
		return;
	}

  double utilization_threshold = UTILIZATION_THRESHOLD;

#if EXTRA_FEATURE
  DEBAD(("alpha_beta_to_load %lf\n", alpha_beta_cost_to_load));
  if (alpha_beta_cost_to_load < 0.1) {
    // Ignore the effect of idle time and there by lesser utilization. So we
    // assign utilization threshold to be 0.0
    DEBAD(("Changing the idle load tolerance coz this isn't \
        communication intensive benchmark\n"));
    utilization_threshold = 0.0;
  }
#endif

  // First generate the lb period based on the cost of lb. Find out what is the
  // expected imbalance at the calculated lb period.
  int period;
  // This is based on the new max load after load balancing. So technically, it
  // is calculated based on the shifter up avg curve.
  double ratio_at_t = 1.0;
  int tmp_lb_type;
  double tmp_max_avg_ratio, tmp_comm_ratio;
  GetPrevLBData(tmp_lb_type, tmp_max_avg_ratio, tmp_comm_ratio);

  double tolerate_imb = IMB_TOLERANCE * tmp_max_avg_ratio;

  if (generatePlan(period, ratio_at_t)) {
    DEBAD(("Generated period and calculated %d and period %d max iter %d\n",
      adaptive_struct.lb_calculated_period, period,
      adaptive_struct.tentative_max_iter_no));
    // set the imbalance tolerance to be ratio_at_calculated_lb_period
    if (ratio_at_t != 1.0) {
      DEBAD(("Changed tolerance to %lf after line eq whereas max/avg is %lf\n",
        ratio_at_t, max/avg));
      // Since ratio_at_t is shifter up, max/(tmp_max_avg_ratio * avg) should be
      // compared with the tolerance
      tolerate_imb = ratio_at_t * tmp_max_avg_ratio * OUTOFWAY_TOLERANCE;
    }

    DEBAD(("Prev LB Data Type %d, max/avg %lf, local/remote %lf\n",
      tmp_lb_type, tmp_max_avg_ratio, tmp_comm_ratio));

#if EXTRA_FEATURE
    if ((avg_utilization < utilization_threshold || max/avg >= tolerate_imb) &&
          adaptive_lbdb.history_data.size() > MIN_STATS) {
      DEBAD(("Trigger soon even though we calculated lbperiod max/avg(%lf) and \
					utilization ratio (%lf)\n", max/avg, avg_utilization));
      TriggerSoon(iteration_n, max/avg, tolerate_imb);
      return;
    }
#endif

    // If the new lb period from linear extrapolation is greater than maximum
    // iteration known from previously collected data, then inform all the
    // processors about the new calculated period.
    if (period > adaptive_struct.tentative_max_iter_no && period !=
          adaptive_struct.final_lb_period) {
      adaptive_struct.doCommStrategy = false;
      adaptive_struct.lb_calculated_period = period;
      adaptive_struct.in_progress = true;
      DEBAD(("Sticking to the calculated period %d\n",
          adaptive_struct.lb_calculated_period));
      thisProxy.LoadBalanceDecision(adaptive_struct.lb_msg_send_no++,
        adaptive_struct.lb_calculated_period);
      return;
    }
    return;
  }

  DEBAD(("Prev LB Data Type %d, max/avg %lf, local/remote %lf\n", tmp_lb_type,
      tmp_max_avg_ratio, tmp_comm_ratio));

#if EXTRA_FEATURE
  // This would be called when linear extrapolation did not provide suitable
  // period provided there is enough  historical data 
  if ((avg_utilization < utilization_threshold || max/avg >= tolerate_imb) &&
			adaptive_lbdb.history_data.size() > 4) {
    DEBAD(("Carry out load balancing step at iter max/avg(%lf) and utilization \
      ratio (%lf)\n", max/avg, avg_utilization));
    TriggerSoon(iteration_n, max/avg, tolerate_imb);
    return;
  }
#endif

}

void MetaBalancer::TriggerSoon(int iteration_n, double imbalance_ratio,
    double tolerate_imb) {

  // If the previously calculated_period (not the final decision) is greater
  // than the iter +1 and if it is greater than the maximum iteration we have
  // seen so far, then we can inform this
  if ((iteration_n + 1 > adaptive_struct.tentative_max_iter_no) &&
      (iteration_n+1 < adaptive_struct.lb_calculated_period) &&
      (iteration_n + 1 != adaptive_struct.final_lb_period)) {
    if (imbalance_ratio < tolerate_imb) {
      adaptive_struct.doCommStrategy = true;
      DEBAD(("No load imbalance but idle time\n"));
    } else {
      adaptive_struct.doCommStrategy = false;
      DEBAD(("load imbalance \n"));
    }
    adaptive_struct.lb_calculated_period = iteration_n + 1;
    adaptive_struct.in_progress = true;
    DEBAD(("Informing everyone the lb period is %d\n",
        adaptive_struct.lb_calculated_period));
    thisProxy.LoadBalanceDecision(adaptive_struct.lb_msg_send_no++,
        adaptive_struct.lb_calculated_period);
  }
}

// A period computed in floating point, as an int truncated toward zero: false
// unless that int is in [0, INT_MAX], that is for a NaN, an infinity, a value
// of -1 or less, or one past INT_MAX. Converting a NaN, an infinity or a value
// out of int's range is undefined, and differs between platforms (x86-64 gives
// INT_MIN, arm64 0 for a NaN and a saturated value otherwise).
static bool periodFromDouble(double t, int& period) {
  if (!std::isfinite(t) || t <= -1.0 || t >= 2147483648.0) return false;
  period = (int)t;
  return true;
}

bool MetaBalancer::generatePlan(int& period, double& ratio_at_t) {
  if (adaptive_lbdb.history_data.size() <= 4) {
    return false;
  }

  // Some heuristics for lbperiod
  // If constant load or almost constant,
  // then max * new_lb_period > avg * new_lb_period + lb_cost
  double max = 0.0;
  double avg = 0.0;
  for (AdaptiveData& data : adaptive_lbdb.history_data) {
    max += data.max_load;
    avg += data.avg_load;
    DEBAD(("max (%d, %lf) avg (%d, %lf)\n", i, data.max_load, i, data.avg_load));
  }
//  max /= (adaptive_struct.lb_iteration_no - adaptive_lbdb.history_data[0].iteration);
//  avg /= (adaptive_struct.lb_iteration_no - adaptive_lbdb.history_data[0].iteration);

  // If linearly varying load, then find lb_period
  // area between the max and avg curve
  // If we can attain perfect balance, then the new load is close to the
  // average. Hence we pass 1, else pass in some other value which would be the
  // new max_load after load balancing.
  int tmp_lb_type;
  double tmp_max_avg_ratio, tmp_comm_ratio;
  double tolerate_imb;

#if EXTRA_FEATURE
  // First get the data for refine.
  GetLBDataForLB(1, tmp_max_avg_ratio, tmp_comm_ratio);
  tolerate_imb = tmp_max_avg_ratio;

  // If RefineLB does a good job, then find the period considering RefineLB
  if (tmp_max_avg_ratio <= 1.01) {
    if (max/avg < tolerate_imb) {
      DEBAD(("Resorting to imb = 1.0 coz max/avg (%lf) < imb(%lf)\n", max/avg,
          tolerate_imb));
      tolerate_imb = 1.0;
    }
    DEBAD(("Will generate plan for refine %lf imb and %lf overhead\n",
        tolerate_imb, 0.2));
    return getPeriodForStrategy(tolerate_imb, 0.2, period, ratio_at_t);
  }

  GetLBDataForLB(0, tmp_max_avg_ratio, tmp_comm_ratio);
#endif

  GetPrevLBData(tmp_lb_type, tmp_max_avg_ratio, tmp_comm_ratio);
  tolerate_imb = tmp_max_avg_ratio;
//  if (max/avg < tolerate_imb) {
//    CkPrintf("Resorting to imb = 1.0 coz max/avg (%lf) < imb(%lf)\n", max/avg, tolerate_imb);
//    tolerate_imb = 1.0;
//  }
  if (max/avg > tolerate_imb) {
    if (getPeriodForStrategy(tolerate_imb, 1, period, ratio_at_t)) {
      return true;
    }
  }

  max = 0.0;
  avg = 0.0;
  for (AdaptiveData& data : adaptive_lbdb.history_data) {
    max += data.max_load;
    avg += data.avg_load*tolerate_imb;
  }
  max /= adaptive_lbdb.history_data.size();
  avg /= adaptive_lbdb.history_data.size();
  double cost = adaptive_struct.lb_strategy_cost + adaptive_struct.lb_migration_cost;
  // Balancing pays after cost / (max - avg) iterations. Without a cost (a
  // balancer that reports none, such as TreeLB) that is 0 for any gain, and so
  // also at an exact tie, where the quotient would be 0 / 0 (one element on its
  // PE, or PEs without elements under a constant load). With a cost and no
  // gain it never pays: keep the previous period.
  const double gain = max - avg;
  if (cost <= 0.0) {
    period = 0;
  } else if (!(gain > 0.0) || !periodFromDouble(cost / gain, period)) {
    period = adaptive_struct.final_lb_period;
    DEBAD(("No period from constant prediction so keeping the previous %d\n", period));
  }
  DEBAD(("Obtained period %d from constant prediction tolerated \
			imbalance(%f)\n", period, tolerate_imb));
  ratio_at_t = max / avg;
  return true;
}

bool MetaBalancer::getPeriodForStrategy(double new_load_percent,
    double overhead_percent, int& period, double& ratio_at_t) {
  double mslope, aslope, mc, ac;
  getLineEq(new_load_percent, aslope, ac, mslope, mc);
  DEBAD(("new load percent %lf\n", new_load_percent));
  DEBAD(("\n max: %fx + %f; avg: %fx + %f\n", mslope, mc, aslope, ac));
  double a = (mslope - aslope)/2;
  double b = (mc - ac);
  double c = -(adaptive_struct.lb_strategy_cost +
      adaptive_struct.lb_migration_cost) * overhead_percent;
  DEBAD(("cost %f\n",
      (adaptive_struct.lb_strategy_cost+adaptive_struct.lb_migration_cost)));
  bool got_period = getPeriodForLinear(a, b, c, period);
  if (!got_period) {
    return false;
  }

  if (mslope < 0) {
    if (period > (-mc/mslope)) {
      DEBAD(("Max < 0 Period set when max load is -ve\n"));
      return false;
    }
  }

  if (aslope < 0) {
    if (period > (-ac/aslope)) {
      DEBAD(("Avg < 0 Period set when avg load is -ve\n"));
      return false;
    }
  }

  // Where the max and avg lines meet (none if they are parallel).
  int intersection_t = -1;
  if (aslope != mslope && !periodFromDouble((mc - ac) / (aslope - mslope), intersection_t))
    intersection_t = -1;
  if (intersection_t > 0 && period > intersection_t) {
    DEBAD(("Avg | Max Period set when curves intersect\n"));
    return false;
  }
  ratio_at_t = ((mslope*period + mc)/(aslope*period + ac));
  DEBAD(("Ratio at t (%lf*%d + %lf) / (%lf*%d+%lf) = %lf\n", mslope, period, mc, aslope, period, ac, ratio_at_t));
  return true;
}

bool MetaBalancer::getPeriodForLinear(double a, double b, double c, int& period) {
  DEBAD(("Quadratic Equation %lf X^2 + %lf X + %lf\n", a, b, c));
  if (a == 0.0) {
    if (b == 0.0 || !periodFromDouble(-c / b, period)) {
      DEBAD(("no period for -c/b\n"));
      return false;
    }
    DEBAD(("Ideal period for linear load %d\n", period));
    return true;
  }
  int x;
  double t = (b * b) - (4*a*c);
  if (t < 0) {
    DEBAD(("(b * b) - (4*a*c) is -ve sqrt : %lf\n", sqrt(t)));
    return false;
  }
  t = (-b + sqrt(t)) / (2*a);
  if (!periodFromDouble(t, x)) {
    DEBAD(("Oops!!! no period from x = %lf\n", t));
    return false;
  }
  period = x;
  DEBAD(("Ideal period for linear load %d\n", period));
  return true;
}

bool MetaBalancer::getLineEq(double new_load_percent, double& aslope, double& ac, double& mslope, double& mc) {
  int total = adaptive_lbdb.history_data.size();
  int iterations = (int) (1 + adaptive_lbdb.history_data[total - 1].iteration -
      adaptive_lbdb.history_data[0].iteration);
  double a1 = 0;
  double m1 = 0;
  double a2 = 0;
  double m2 = 0;
  AdaptiveData data;
  int i = 0;
  for (i = 0; i < total/2; i++) {
    data = adaptive_lbdb.history_data[i];
    m1 += data.max_load;
    a1 += data.avg_load;
    DEBAD(("max (%d, %lf) avg (%d, %lf) adjusted_avg (%d, %lf)\n", i, data.max_load, i, data.avg_load, i, new_load_percent*data.avg_load));
  }
  m1 /= i;
  a1 = (a1 * new_load_percent) / i;

  for (i = total/2; i < total; i++) {
    data = adaptive_lbdb.history_data[i];
    m2 += data.max_load;
    a2 += data.avg_load;
    DEBAD(("max (%d, %lf) avg (%d, %lf) adjusted_avg (%d, %lf)\n", i, data.max_load, i, data.avg_load, i, new_load_percent*data.avg_load));
  }
  m2 /= (i - total/2);
  a2 = (a2 * new_load_percent) / (i - total/2);

  aslope = 2 * (a2 - a1) / iterations;
  mslope = 2 * (m2 - m1) / iterations;
  ac = adaptive_lbdb.history_data[0].avg_load * new_load_percent;
  mc = adaptive_lbdb.history_data[0].max_load;

  ac = a1 - ((aslope * total)/4);
  mc = m1 - ((mslope * total)/4);

  //ac = (adaptive_lbdb.history_data[1].avg_load * new_load_percent - aslope);
  //mc = (adaptive_lbdb.history_data[1].max_load - mslope);

  return true;
}

void MetaBalancer::LoadBalanceDecision(int req_no, int period) {
  if (req_no < adaptive_struct.lb_msg_recv_no) {
    DEBAD(("Error!!! Received a request which was already sent or old\n"));
    return;
  }
  DEBADDETAIL(("[%d] Load balance decision made cur iteration: %d period:%d\n",
			CkMyPe(), adaptive_struct.lb_iteration_no, period));
  adaptive_struct.tentative_period = period;
  adaptive_struct.lb_msg_recv_no = req_no;
  if (metaRdnGroup == NULL) {
    metaRdnGroup = (MetaBalancerRedn*)CkLocalBranch(_metalbred);
  }
  if (metaRdnGroup != NULL) {
    metaRdnGroup->getMaxIter(adaptive_struct.lb_iteration_no);
  }
}

void MetaBalancer::LoadBalanceDecisionFinal(int req_no, int period) {
  if (req_no < adaptive_struct.lb_msg_recv_no) {
    return;
  }
  DEBADDETAIL(("[%d] Final Load balance decision made cur iteration: %d \
			period:%d \n",CkMyPe(), adaptive_struct.lb_iteration_no, period));
  adaptive_struct.tentative_period = period;
  adaptive_struct.final_lb_period = period;
  lbmanager->MetaLBResumeWaitingChares(period);
  if (CkMyPe() == 0) {
    adaptive_struct.in_progress = false;
    if (stats_without_step == period) {
      // The statistics of the period reached PE 0 before this decision did.
      StartLBStep(period);
    } else if (no_obj_trigger_held) {
      TriggerNoObjPes(stats_without_step);
    }
    no_obj_trigger_held = false;
  }
}

void MetaBalancer::TriggerNoObjPes(int iter) {
  no_obj_triggered_iter = iter;
  // An index at or after the withheld one is triggered: a late notice must not
  // trigger the withheld one and set no_obj_triggered_iter back.
  if (withheld_iter_ <= iter) withheld_iter_ = -1;
  for (int i = 0; i < lbdb_no_obj_callback.size(); i++) {
    thisProxy[lbdb_no_obj_callback[i]].TriggerAdaptiveReduction(lbmanager->resumeEpoch(), iter + 1);
  }
}

// On PE 0: start the balancing step of iteration it_n. With a model, every PE
// first switches to the strategy predicted from that iteration's statistics
// and reports it (MetaLBSwitchDone, counted per process); PE 0 then broadcasts
// MetaLBCallLBOnChares, so no PE starts the step before all have switched.
// Without model input for it_n (no load history yet) the strategy is kept.
void MetaBalancer::StartLBStep(int it_n) {
  no_obj_triggered_iter = -1;
  withheld_iter_ = -1;
  stats_without_step = -1;
  if (_lb_args.metaLbModelDir() != NULL && model_features_iter == it_n) {
    // The model's classes start at 1.
    int predicted_lb = rFmodel->forestTest(model_features, 1, model_features.size()) - 1;
    DEBAD(("***********Final classification = %d *****************\n", predicted_lb));
    thisProxy.MetaLBSetLBOnChares(current_balancer, predicted_lb);
    current_balancer = predicted_lb;
  } else {
    thisProxy.MetaLBCallLBOnChares(lbmanager->resumeEpoch());
  }
}

// A PE without objects may have started this step from a barrier kick, or
// finished it, before this arrives (resumed: steps PE 0 had resumed).
void MetaBalancer::MetaLBCallLBOnChares(int resumed) {
  if (lbmanager->resumeEpoch() > resumed || CkSyncBarrier::object()->stepInFlight()) return;
  lbmanager->MetaLBCallLBOnChares();
}

void MetaBalancer::MetaLBSetLBOnChares(int switchFrom, int switchTo) {
  lbmanager->switchLoadbalancer(switchFrom, switchTo);
  thisProxy[CkNodeFirst(CkMyNode())].MetaLBSwitchDone();
}

// On the first PE of a process: report to PE 0 once every PE of the process
// has switched.
void MetaBalancer::MetaLBSwitchDone() {
  if (++switch_acks == CkNodeSize(CkMyNode())) {
    switch_acks = 0;
    thisProxy[0].MetaLBNodeSwitchDone();
  }
}

// On PE 0: start the step once every process has switched.
void MetaBalancer::MetaLBNodeSwitchDone() {
  if (++node_switch_acks == CkNumNodes()) {
    node_switch_acks = 0;
    thisProxy.MetaLBCallLBOnChares(lbmanager->resumeEpoch());
  }
}

void MetaBalancer::ReceiveIterationNo(int local_iter_no) {
  CmiAssert(CkMyPe() == 0);

  if (local_iter_no > adaptive_struct.global_max_iter_no) {
    adaptive_struct.global_max_iter_no = local_iter_no;
  }

  int period;

    if (adaptive_struct.global_max_iter_no > adaptive_struct.tentative_max_iter_no) {
      adaptive_struct.tentative_max_iter_no = adaptive_struct.global_max_iter_no;
    }
    period = (adaptive_struct.tentative_period > adaptive_struct.global_max_iter_no) ?
				adaptive_struct.tentative_period : adaptive_struct.global_max_iter_no + 1;
    // If no one has gone into load balancing stage, then we can safely change
    // the period otherwise keep the old period.
    if (adaptive_struct.global_max_iter_no < adaptive_struct.final_lb_period) {
      adaptive_struct.tentative_period = period;
      DEBAD(("Final lb_period CHANGED!%d\n", adaptive_struct.tentative_period));
    } else {
      adaptive_struct.tentative_period = adaptive_struct.final_lb_period;
      DEBAD(("Final lb_period NOT CHANGED!%d\n", adaptive_struct.tentative_period));
    }
    // in_progress ends when this broadcast is delivered on PE 0.
    thisProxy.LoadBalanceDecisionFinal(adaptive_struct.lb_msg_recv_no, adaptive_struct.tentative_period);
}

int MetaBalancer::getPredictedLBPeriod(bool& is_tentative) {
  // If tentative and final_lb_period are the same, then the decision has been
  // made but if not, they are in the middle of consensus, hence return the
  // lease of the two
  if (adaptive_struct.tentative_period != adaptive_struct.final_lb_period) {
    is_tentative = true;
  } else {
    is_tentative = false;
  }
  if (adaptive_struct.tentative_period < adaptive_struct.final_lb_period) {
    return adaptive_struct.tentative_period;
   } else {
     return adaptive_struct.final_lb_period;
   }
}

// Called by CentralLB to indicate that the LB strategy and migration is in
// progress.
void MetaBalancer::ResetAdaptive() {
  adaptive_lbdb.lb_iter_no = -1;
  lb_in_progress = true;
}

// Before the first balancing step: a PE has contributed its first sample.
// The notice goes up the PE tree, at most once from each PE and not from a PE
// the request has reached; PE 0 then asks every PE for its report if it has
// no objects.
void MetaBalancer::SampleStreamOpen() {
  if (lbmanager->resumeEpoch() != 0 || stream_open_noted_) return;
  stream_open_noted_ = true;
  if (no_obj_requested_) return;
  if (CkMyPe() == 0) {
    thisProxy.RequestNoObjReport();
  } else {
    thisProxy[CmiSpanTreeParent(CkMyPe())].SampleStreamOpen();
  }
}

// From PE 0: some PE has contributed a sample. A PE that has resumed a step
// reported at its resume.
void MetaBalancer::RequestNoObjReport() {
  no_obj_requested_ = true;
  if (lbmanager->resumeEpoch() == 0) ReportNoObj();
}

// On a PE without objects: register with PE 0 and, on the wall-time path,
// contribute sample 1. Called when a step is resumed, and before the first
// step when PE 0's request arrives: until then no PE without objects moves
// its sample index, so the elements of the first iteration all start at -1.
void MetaBalancer::ReportNoObj() {
#if CMK_LBDB_ON
  if (contributors() != 0) return;
  ReportEmpty();
#endif
}

// This PE has, or is about to have, no objects. Under the GPU trigger it
// reports the samples PE 0 asks it for, by index (GpuEmptyReport), starting
// with the one PE 0 is waiting on when this registration reaches it; a count
// of its own would follow nothing, since the sample stream is keyed by index.
// On the wall-time path it registers with the last index it contributed,
// after contributing index 1 empty if it has none in this epoch (before the
// first step, only once PE 0's request has reached it). A PE that registers
// again (its elements came and left) is triggered again at most for an index
// it has passed, which TriggerAdaptiveReduction ignores.
void MetaBalancer::ReportEmpty() {
#if CMK_LBDB_ON
  if (gpuTriggerOn()) {
    thisProxy[0].RegisterNoObjCallback(CkMyPe(), -1);
    return;
  }
  if (adaptive_struct.finished_iteration_no < 1) {
    if (lbmanager->resumeEpoch() == 0 && !no_obj_requested_) return;
    adaptive_struct.finished_iteration_no = 1;
    adaptive_struct.lb_iteration_no = 1;
    SendEmptySample(1);
  }
  reported_empty_ = true;
  thisProxy[0].RegisterNoObjCallback(CkMyPe(), adaptive_struct.finished_iteration_no);
#endif
}

// An element was placed on this PE (a new element, an arrival, a restored
// element). If this PE has reported empty in this epoch, PE 0 may have
// stopped triggering the PEs without objects after an index nobody
// contributed with an object; tell it, once, so that the stream goes on.
void MetaBalancer::NoteObjectArrived() {
#if CMK_LBDB_ON
  if (!reported_empty_ || gpuTriggerOn()) return;
  reported_empty_ = false;
  thisProxy[0].ObjectNotice(lbmanager->resumeEpoch(), adaptive_struct.finished_iteration_no);
#endif
}

// On PE 0: a PE that reported empty in resume epoch `epoch` has an object
// again, after contributing up to `index`. Triggers the index withheld in that
// epoch, or lets the statistics of an index up to `index` trigger when they
// arrive. A step resets the withheld index (StartLBStep), so this cannot
// trigger inside one; a repeated trigger is ignored (TriggerAdaptiveReduction).
void MetaBalancer::ObjectNotice(int epoch, int index) {
  if (epoch > noticed_epoch_) {
    noticed_epoch_ = epoch;
    noticed_iter_ = index;
  } else if (epoch == noticed_epoch_ && index > noticed_iter_) {
    noticed_iter_ = index;
  }
  if (withheld_iter_ < 0 || withheld_epoch_ != epoch || epoch != lbmanager->resumeEpoch())
    return;
  const int withheld = withheld_iter_;
  withheld_iter_ = -1;
  if (adaptive_struct.in_progress) {
    no_obj_trigger_held = true;
  } else {
    TriggerNoObjPes(withheld);
  }
}

int MetaBalancer::SampleRingSize() { return VEC_SIZE; }

void MetaBalancer::RegisterNoObjCallback(int index, int iter) {
  // If the load balancing process (migration) is going on and in the meantime
  // one of the processor finishes everything and finds that there are no objs
  // in it, then it registers a callback. So clear the old data in case it
  // hasn't been done.
  if (lb_in_progress) {
    lbdb_no_obj_callback.clear();
    lb_in_progress = false;
  }
  // A PE registers at PE 0's startup request and after every step
  // (ReportNoObj) and on each departure that empties it (NoteDeparture); PE 0
  // keeps one entry per PE, so TriggerNoObjPes sends each one trigger per
  // iteration. Under the GPU trigger a PE asked twice for one index would also
  // report ahead of the sample stream.
  const bool added =
      std::find(lbdb_no_obj_callback.begin(), lbdb_no_obj_callback.end(), index) ==
      lbdb_no_obj_callback.end();
  if (added) lbdb_no_obj_callback.push_back(index);
  DEBAD(("Registered %d to have no objs.\n", index));
  if (gpuTriggerOn()) {
    // The index this PE 0 is waiting on now, whatever the empty PE reported
    // before: anything older is decided or given up. Elements never contribute
    // index 0 (sampleMetaLBLoad), so the stream starts at 1.
    thisProxy[index].GpuEmptyReport(std::max(1, gpu_sample_evaluated_ + 1));
    return;
  }

  // The statistics of iter, which this PE contributed, may already have
  // triggered the others; then trigger it too, also when it is listed: it may
  // have had an object when that trigger reached it. A PE accepts one trigger
  // per index (TriggerAdaptiveReduction).
  if (iter == no_obj_triggered_iter)
    thisProxy[index].TriggerAdaptiveReduction(lbmanager->resumeEpoch(), iter + 1);
}

// On PE 0: ask every registered PE without objects for its sample of `index`.
void MetaBalancer::RequestEmptyReports(int index) {
  for (int i = 0; i < lbdb_no_obj_callback.size(); i++)
    thisProxy[lbdb_no_obj_callback[i]].GpuEmptyReport(index);
}

// On a PE without objects, under the GPU trigger: report sample `index` unless
// this PE has reported it already, and follow the stream there, so that an
// element arriving here joins it where the other PEs are.
void MetaBalancer::GpuEmptyReport(int index) {
#if CMK_LBDB_ON
  if (contributors() != 0) return;  // has objects again; they report
  if (index <= adaptive_struct.finished_iteration_no) return;
  adaptive_struct.finished_iteration_no = index;
  adaptive_struct.lb_iteration_no = index;
  SendEmptySample(index);
#endif
}

// From PE 0, which has the statistics of index - 1 for resume epoch `epoch`:
// contribute `index` if this PE has no objects. A trigger for another epoch,
// or for an index other than this PE's next, is out of date.
void MetaBalancer::TriggerAdaptiveReduction(int epoch, int index) {
#if CMK_LBDB_ON
  if (epoch != lbmanager->resumeEpoch() || index != adaptive_struct.finished_iteration_no + 1)
    return;
  // An in-memory rollback flushes this group's reductions: a contribution made
  // while its elements are removed could reach a PE after that PE's flush.
  if (CkInRestarting()) return;
  if (contributors() == 0) {
    adaptive_struct.finished_iteration_no++;
    adaptive_struct.lb_iteration_no++;
    reported_empty_ = true;
    SendEmptySample(adaptive_struct.finished_iteration_no);
  }
#endif
}

void MetaBalancer::SendEmptySample(int index) {
#if CMK_LBDB_ON
  {
    // A PE with load 0 and no objects: every entry is 0 except the count of
    // PEs, the identity of the minimum over objects, the deviation of load 0
    // from the previous average load, and the GPU trigger's slots. Zeroed
    // first: the reducer reads every scalar slot.
#if CMK_GPU
    const bool report_device = gpuTriggerOn();
#else
    const bool report_device = false;
#endif
    std::vector<double> payload(metalbPayloadDoubles(report_device ? 1 : 0), 0.0);
    double* lb_data = payload.data();
    lb_data[ITER_NO] = index;
    lb_data[NUM_PROCS] = 1;
    lb_data[MIN_LOAD] = 0.0;
    lb_data[MIN_BG] = 0.0;
    lb_data[MIN_OBJ_LOAD] = MAXDOUBLE;
    lb_data[LOAD_STDEV2] = prev_avg_load * prev_avg_load;
    lb_data[LOAD_SKEWNESS] = -prev_avg_load * prev_avg_load * prev_avg_load;
    lb_data[LOAD_KURTOSIS] = lb_data[LOAD_STDEV2] * lb_data[LOAD_STDEV2];
    lb_data[STEP_IN_FLIGHT] = lb_step_in_flight_ ? 1.0 : 0.0;
    lb_data[METALB_NDEV_SLOT] = report_device ? 1.0 : 0.0;
#if CMK_GPU
    // An empty PE still sits on a device, and contributes zero to its load.
    // Reporting it keeps the device set complete even when every PE bound to a
    // device has been emptied out.
    if (report_device) lb_data[METALB_DEV_BASE] = metalbDevIdToSlot(metalbMyDeviceId());
#endif

    DEBAD(("[%d] Triggered adaptive reduction for noobj %d\n", CkMyPe(),
          adaptive_struct.finished_iteration_no));

    if (gpuTriggerOn()) {
      thisProxy[0].ReceiveGpuSample(payload.size(), payload.data());
    } else {
      CkCallback cb(CkReductionTarget(MetaBalancer, ReceiveMinStats),
          thisProxy[0]);
      contribute(payload.size()*sizeof(double), payload.data(), lbDataCollectionType, cb);
    }
  }
#endif
}


bool MetaBalancer::isStrategyComm() {
  return adaptive_struct.doCommStrategy;
}

void MetaBalancer::SetMigrationCost(double lb_migration_cost) {
  adaptive_struct.lb_migration_cost = lb_migration_cost;
}

void MetaBalancer::SetStrategyCost(double lb_strategy_cost) {
  adaptive_struct.lb_strategy_cost = lb_strategy_cost;
}

void MetaBalancer::UpdateAfterLBData(int lb, double lb_max, double lb_avg, double
    local_comm, double remote_comm) {
  adaptive_struct.last_lb_type = lb;
  if (lb == 0) {
    adaptive_struct.greedy_info.max_avg_ratio = lb_max/lb_avg;
  } else if (lb == 1) {
    adaptive_struct.refine_info.max_avg_ratio = lb_max/lb_avg;
  } else if (lb == 2) {
    adaptive_struct.comm_info.remote_local_ratio = remote_comm/local_comm;
  } else if (lb == 3) {
    adaptive_struct.comm_refine_info.remote_local_ratio =
    remote_comm/local_comm;
  }
}

void MetaBalancer::UpdateAfterLBData(double max_load, double max_cpu,
    double avg_load) {
  if (adaptive_struct.last_lb_type == -1) {
    adaptive_struct.last_lb_type = 0;
  }
  int lb = adaptive_struct.last_lb_type;
  if (lb == 0) {
    adaptive_struct.greedy_info.max_avg_ratio = max_load/avg_load;
  } else if (lb == 1) {
    adaptive_struct.refine_info.max_avg_ratio = max_load/avg_load;
  } else if (lb == 2) {
    adaptive_struct.comm_info.max_avg_ratio = max_load/avg_load;
  } else if (lb == 3) {
    adaptive_struct.comm_refine_info.max_avg_ratio = max_load/avg_load;
  }
}

void MetaBalancer::UpdateAfterLBComm(double alpha_beta_to_load) {
  DEBAD(("Setting alpha beta %lf\n", alpha_beta_to_load));
  alpha_beta_cost_to_load = alpha_beta_to_load;
}


void MetaBalancer::GetPrevLBData(int& lb_type, double& lb_max_avg_ratio,
    double& remote_local_comm_ratio) {
  lb_type = adaptive_struct.last_lb_type;
  lb_max_avg_ratio = 1;
  remote_local_comm_ratio = 1;
  GetLBDataForLB(lb_type, lb_max_avg_ratio, remote_local_comm_ratio);

  // Based on the first iteration
  lb_max_avg_ratio = adaptive_struct.info_first_iter.max_avg_ratio;
}

void MetaBalancer::GetLBDataForLB(int lb_type, double& lb_max_avg_ratio,
    double& remote_local_comm_ratio) {
  if (lb_type == 0) {
    lb_max_avg_ratio = adaptive_struct.greedy_info.max_avg_ratio;
  } else if (lb_type == 1) {
    lb_max_avg_ratio = adaptive_struct.refine_info.max_avg_ratio;
  } else if (lb_type == 2) {
    remote_local_comm_ratio = adaptive_struct.comm_info.remote_local_ratio;
  } else if (lb_type == 3) {
    remote_local_comm_ratio =
       adaptive_struct.comm_refine_info.remote_local_ratio;
  }
}

void MetaBalancerRedn::init() {
//  metabalancer = (MetaBalancer *)CkLocalBranch(_metalb);
  metabalancer = NULL;
}

void MetaBalancerRedn::pup(PUP::er& p) {
}

void MetaBalancerRedn::ReceiveIterNo(int max_iter) {
  CkAssert(CkMyPe() == 0);
  if (metabalancer == NULL) {
    metabalancer = (MetaBalancer*)CkLocalBranch(_metalb);
  }
  if (metabalancer != NULL) {
    metabalancer->ReceiveIterationNo(max_iter);
  }
}

void MetaBalancerRedn::getMaxIter(int max_iter) {
  CkCallback cb(CkReductionTarget(MetaBalancerRedn, ReceiveIterNo), thisProxy[0]);
  contribute(sizeof(int), &max_iter, CkReduction::max_int, cb);
}

void MetaBalancer::PreviousAvgLoad(double avg) {
  prev_avg_load = avg;
}

#include "MetaBalancer.def.h"

/*@}*/
