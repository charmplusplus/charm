/**
* Author: Harshitha Menon
* Date: 2012
*
* Meta-Balancer is for automating the load balancing decisions based on the
* application characteristics. The decision of when to call the load balancer is
* handled by the MetaBalancer if +MetaLB flag is set when launching the
* application. AtSync should be called very often (every couple of iterations).
*
* Meta-Balancer is not aware of the application iteration so it depends on
* AtSync calls to count the iterations. At every AtSync call, if +MetaLB is
* set, the chare sends its object load to the MetaBalancer on its local
* processor and resumes its work. Once all the chares residing on the processor
* has contributed their load information, this information is collected at the
* central processor(root) using reduction. The root calculates the ideal period
* based on linear extrapolation and informs a tentative lb period to all the
* processors via broadcast. The Meta-Balancer residing on each processor then
* informs the root about the maximum iteration of any chare on their processor.
* The root then informs the final lb period, which is the max of calculated and
* max. Meanwhile, chares can be in various states. Chare goes to LOAD_BALANCE
* state when it enters load balancing phase. It goes to PAUSE state when the
* chare has reached the tentative period and is waiting for the final period to
* be announced.
*
* To handle the case of no objects on a particular processor, a timer call is
* set which checks for the number of objects and if found to be == 0,
* contributes to the reduction which collects minimum statistics.
*/

#ifndef METABALANCER_H
#define METABALANCER_H

#include "LBManager.h"
#include "RandomForestModel.h"
#include <map>
#include <vector>

#include "MetaBalancer.decl.h"

using namespace rfmodel;

extern CkGroupID _metalb;
extern CkGroupID _metalbred;

CkpvExtern(int, metalbInited);

void _MetaLBInit();

// main chare
class MetaLBInit : public Chare {
  public:
    MetaLBInit(CkArgMsg*);
    MetaLBInit(CkMigrateMessage *m):Chare(m) {}
};

enum metalb_stats_types{
  ITER_NO,
  NUM_PROCS,
  TOTAL_LOAD,
  MAX_LOAD,
  IDLE_TIME,
  UTILIZATION,
  TOTAL_LOAD_W_BG,
  MAX_LOAD_W_BG,
  TOTAL_KBYTES,
  TOTAL_KMSGS,
  WITHIN_PE_KBYTES,
  OUTSIDE_PE_KBYTES,
  SUM_COMM_NEIGHBORS,
  MAX_COMM_NEIGHBORS,
  SUM_OBJ_COUNT,
  MAX_OBJ_COUNT,
  SUM_OBJ_LOAD,
  MAX_OBJ_LOAD,
  SUM_HOPS,
  SUM_HOP_KBYTES,
  LOAD_STDEV2,
  MAX_UTIL,
  MIN_LOAD,
  MIN_BG,
  MIN_OBJ_LOAD,
  MAX_ITER_TIME,
  LOAD_SKEWNESS,
  LOAD_KURTOSIS,
  TOTAL_OVERLOADED_PES,
  // Non-zero if any contributing PE had a load balancing step in flight while
  // it took this sample. Such a sample straddles ClearLoads and a round of
  // migrations, so its loads mean nothing; PE 0 skips the imbalance check for
  // it. The sample is still contributed, because skipping one would desynchronize
  // this PE's reduction sequence from everyone else's.
  STEP_IN_FLIGHT,
  // The largest object's device load: the GPU trigger decides which dimension
  // binds the step as the strategies do (LBLoadDim.h), and one object can
  // bound a device however the rest spread.
  MAX_OBJ_GPU_LOAD,
};

// The fixed part of a MetaBalancer stats reduction. A contribution is
//   [STATS_COUNT scalars][n_devices][{device id, gpu load} * n_devices]
// where the device ids carry the bit pattern of a uint64 hapiMyDeviceKey() rather
// than its numeric value, so no identity is lost above 2^53.
#define METALB_STATS_COUNT (MAX_OBJ_GPU_LOAD + 1)

class MetaBalancer : public CBase_MetaBalancer {
public:
 MetaBalancer(void) : rFmodel(NULL) { init(); }
 MetaBalancer(CkMigrateMessage* m) : CBase_MetaBalancer(m) { init(); }
 ~MetaBalancer() {
   if (CkMyPe() == 0) delete rFmodel;
 }

private:
  void init();
  MetaBalancerRedn* metaRdnGroup;

public:
  inline static MetaBalancer * Object() {
    return CkpvAccess(metalbInited)?(MetaBalancer *)CkLocalBranch(_metalb):NULL;
  }

  static void initnodeFn(void);

  void pup(PUP::er& p);

  void ResumeClients();

  void ResetAdaptive();
  int get_iteration();
  int get_finished_iteration();
  void ContributeStats(int iteration);
  void AdjustCountForDeadContributor(int iteration);
  void AdjustCountForNewContributor(int iteration);
  bool AddLoad(int iteration, double load);
  void SetCharePupSize(size_t psize);
  void ReceiveMinStats(double *load, int n);
  void TriggerSoon(int iteration_no, double imbalance_ratio, double tolerate_imb);
  void ReceiveGpuSample(int n, double* data);
  void RequestLBStep(int seq, int period);
  void GpuCollectIter(int seq, int tentative);
  void GpuReportIter(int seq, int iter);
  void GpuEmptyReport(int index);
  void LoadBalanceDecision(int, int);
  void LoadBalanceDecisionFinal(int, int);
  void StartLBStep(int iteration);
  void MetaLBCallLBOnChares(int resumed);
  void MetaLBSetLBOnChares(int switchFrom, int switchTo);
  void MetaLBSwitchDone();
  void MetaLBNodeSwitchDone();
  void ReceiveIterationNo(int); // Receives the current iter no
  void SampleStreamOpen();
  void RequestNoObjReport();
  void ReportNoObj();
  void ReportEmpty();
  void ResetSampleStream();
  void flushStates();
  void NoteDeparture();
  void NoteObjectArrived();
  void ObjectNotice(int epoch, int index);
  static int SampleRingSize();
  void RegisterNoObjCallback(int index, int iter);
  void TriggerAdaptiveReduction(int epoch, int index);
  void TriggerNoObjPes(int iter);
  void PreviousAvgLoad(double avg);

  bool generatePlan(int& period, double& ratio_at_t);
  bool getLineEq(double new_load_percent, double& aslope, double& ac,
      double& mslope, double& mc);
  bool getPeriodForLinear(double a, double b, double c, int& period);
  bool getPeriodForStrategy(double new_load, double overhead_percent,
      int& period, double& ratio_at_t);
  int getPredictedLBPeriod(bool& is_tentative);

  bool isStrategyComm();

  void UpdateAfterLBData(int is_lb_refine, double lb_max, double lb_avg, double
      local_comm, double remote_comm);

  void UpdateAfterLBData(double max_load, double max_cpu, double avg_load);
  void UpdateAfterLBComm(double alpha_beta_cost);
  void GetPrevLBData(int& lb_type, double& lb_max_avg_ratio, double&
      local_remote_comm_ratio);
  void GetLBDataForLB(int lb_type, double& lb_max_avg_ratio, double&
      local_remote_comm_ratio);

  void SetMigrationCost(double lb_migration_cost);
  void SetStrategyCost(double lb_strategy_cost);

private:
  LBManager* lbmanager;
  std::vector<double> total_load_vec;
  // Keeps track of how many local chares contributed
  std::vector<int> total_count_vec;
  std::vector<double> max_load_vec;
  std::vector<double> min_load_vec;
  std::vector<int> lbdb_no_obj_callback;

  double prev_idle;
  double alpha_beta_cost_to_load;
  int is_prev_lb_refine;
  int prev_bytes, prev_msgs;
  int prev_outsidepemsgs, prev_outsidepebytes;
  int prev_hops, prev_hopbytes;
  bool print_iteration_time;
  double prev_iteration_time;
  double prev_avg_load;
  int chare_pup_size;
  double pe_ld_kurtosis;
  double pe_ld_skewness;
  int total_ovld_pes;
  int current_balancer;
  int switch_acks; // first PE of a process: its PEs that have switched for the coming step
  int node_switch_acks; // PE 0: processes whose PEs have all switched
  std::vector<double> model_features; // PE 0: model input from the statistics of model_features_iter
  int model_features_iter; // PE 0: highest iteration whose statistics arrived with history, -1 if none
  int stats_without_step; // PE 0: highest iteration whose statistics started no step, -1 if none
  bool no_obj_trigger_held; // PE 0: a trigger for PEs with no objects waits for the final decision
  int no_obj_triggered_iter; // PE 0: iteration whose statistics last triggered them, -1 after a step
  bool stream_open_noted_; // the startup first-sample notice has passed here
  bool no_obj_requested_; // PE 0's startup request for no-object reports has arrived
  // PE 0: an index no PE contributed with an object, after which no PE was
  // triggered (withheld_iter_, in resume epoch withheld_epoch_, or -1); and
  // the highest index after which a PE that had reported empty gained an
  // object (noticed_iter_, in noticed_epoch_). See ObjectNotice.
  int withheld_iter_, withheld_epoch_;
  int noticed_iter_, noticed_epoch_;
  bool reported_empty_; // this PE has reported as a PE without objects in this epoch
  ForestModel* rFmodel;

  struct AdaptiveData {
    double iteration;
    double max_load;
    double avg_load;
    double min_utilization;
    double avg_utilization;
    double total_bytes;
    double total_msgs;
  };

  struct AdaptiveMetaBalancer {
    std::vector<AdaptiveData> history_data;
    int lb_iter_no;
  } adaptive_lbdb;

  struct AdaptiveLBInfo {
    AdaptiveLBInfo() {
      max_avg_ratio = 1;
      remote_local_ratio = 1;
    }
    double max_avg_ratio;
    double remote_local_ratio;
  };

  // TODO: Separate out the datastructure required by just the central and on all
  // processors
  struct AdaptiveLBStructure {
    int tentative_period;
    int final_lb_period;
    // This is based on the linear extrapolation
    int lb_calculated_period;
    // Current maximum iteration no of any chare on this processor
    int lb_iteration_no;
    // This corresponds to the last iteration that was contributed
    int finished_iteration_no;
    // This is set when all the processor sends the maximum iteration no
    int global_max_iter_no;
    // This keeps track of what was the max iteration no we had previously
    // received. TODO: Mostly global_max_iter_no should be sufficied.
    int tentative_max_iter_no;
    // true indicates it is in Inform->ReceiveMaxIter->FinalLBPeriod stage.
    bool in_progress;
    double lb_strategy_cost;
    double lb_migration_cost;
    bool doCommStrategy;
    int lb_msg_send_no;
    int lb_msg_recv_no;
    // Total AtSync calls from all the chares residing on the processor
    int total_syncs_called;
    int last_lb_type;
    AdaptiveLBInfo greedy_info;
    AdaptiveLBInfo refine_info;
    AdaptiveLBInfo comm_info;
    AdaptiveLBInfo comm_refine_info;
    AdaptiveLBInfo info_first_iter;
  } adaptive_struct;

  // GPU-imbalance triggering (+MetaLBGpuTrigger). The sample stream runs free
  // and is never reset, so these are the only pieces of per-step state.
  //
  // On every PE: a step was requested and has not resumed clients yet, so this
  // PE's samples straddle ClearLoads and a round of migrations.
  bool lb_step_in_flight_;
  // On PE 0 only: sequence number of the last step requested. Chares compare it
  // against the one they last joined, so it only has to increase.
  int lb_step_seq_;
  // On every PE: steps resumed here. Under the GPU trigger every step is one
  // the trigger requested, in order, so the step with sequence number k is the
  // k-th resumed: a request for a sequence number at or below this one is for
  // a step this PE has already finished (a late RequestLBStep on a PE without
  // elements, whose part in the step does not wait for it).
  int gpu_steps_resumed_;

  // Iteration agreement for the GPU trigger. The step is scheduled as a value
  // of CkMigratable::lbIterNo rather than "join at your next AtSyncStart", so
  // that every chare enters it at the same application iteration. One unit of
  // that counter is a whole AtSyncStart cadence, which is what gives the final
  // broadcast time to arrive before any chare can reach the agreed count.
  //
  // On every PE: the largest lbIterNo any local chare has reached.
  // Largest count of contributors seen while a sample index was open. The bound
  // on contributions to an index is not the count now, but the most this PE
  // ever held while that index was accepting them: an element that contributes
  // and then migrates away leaves its contribution counted while contributors()
  // drops beneath it.
  std::vector<int> max_objs_vec;

  int gpu_start_no_;
  // On PE 0 only: the vote in progress.
  int gpu_vote_seq_;
  int gpu_vote_count_;
  int gpu_vote_max_;

 public:
  // Called from AtSyncStart. Cheap: a compare and a possible store.
  void reportStartNo(int n) { if (n > gpu_start_no_) gpu_start_no_ = n; }

 private:

  // On PE 0 only: GPU samples arriving from each PE, keyed by sample index.
  //
  // These come as point-to-point messages rather than through the stats
  // reduction, because the reduction matches contributions by arrival order,
  // not by what they describe: it pairs each PE's Nth contribution with every
  // other PE's Nth. The sample stream cannot honour that. A PE closes a sample
  // only once every one of its objects has reported, so an object that stops
  // sampling -- one parked in AtSyncWait, say -- stalls its PE while the others
  // run ahead, and AdjustCountForDeadContributor can close a later index before
  // an earlier one when an object leaves. Either way one PE's Nth contribution
  // stops describing the same sample as another's, which the reduction can only
  // report as intermingled iterations. Keyed accumulation here does not care.
  struct GpuSampleAcc {
    int pes_reported = 0;
    bool step_in_flight = false;
    std::map<CmiUInt8, double> device_load;
    // Host object load: the sum over PEs and the largest object; and the
    // largest object's device load.
    double host_sum = 0.0, host_obj_max = 0.0, dev_obj_max = 0.0;
  };
  std::map<int, GpuSampleAcc> gpu_samples_;
  // Highest sample index already evaluated; anything at or below it is stale.
  int gpu_sample_evaluated_ = -1;

  void EvaluateGpuSample(int sample_no, const GpuSampleAcc& acc);
  // On PE 0: the PEs without objects that registered (RegisterNoObjCallback)
  // report the sample index given here; see GpuEmptyReport.
  void RequestEmptyReports(int index);
  // A PE without objects reports a sample with nothing on it but its device.
  void SendEmptySample(int index);

public:
  bool lb_in_progress;

  inline bool gpuTriggerOn() const { return _lb_args.metaLbGpuTrigger(); }
  // The elements on this PE that use AtSync, the clients of its AtSync barrier:
  // a sample index closes here once they have all sampled it or are credited
  // for it (doc/internals/async-lb.md, "MetaBalancer: which elements count").
  int contributors() const;
  // On PE 0, under the GPU trigger: the highest sample index decided so far
  // (evaluated, or given up), -1 before the first.
  int gpuSamplesDecided() const { return gpu_sample_evaluated_; }
};

class MetaBalancerRedn : public CBase_MetaBalancerRedn {
  public:
    MetaBalancerRedn(void) {init();}
    MetaBalancerRedn(CkMigrateMessage *m) : CBase_MetaBalancerRedn(m)  {init();}
    ~MetaBalancerRedn()  {}
    void pup(PUP::er& p);
    void ReceiveIterNo(int max_iter);
    void getMaxIter(int);

  private:
    MetaBalancer* metabalancer;
    void init();
};

inline MetaBalancer* MetaBalancerObj() { return MetaBalancer::Object(); }

#endif /* LDATABASE_H */

/*@}*/
