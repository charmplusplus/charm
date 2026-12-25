/**
 * \addtogroup CkLdb
*/
/*@{*/

#ifndef CENTRALLB_H
#define CENTRALLB_H

#include "BaseLB.h"
#include "CentralLB.decl.h"

#include <vector>
#include "pup_stl.h"
extern CkGroupID loadbalancer;

void CreateCentralLB();

class CLBStatsMsg;
class LBSimulation;

/// for backward compatibility
typedef LBMigrateMsg  CLBMigrateMsg;

class LBInfo
{
public:
  LBRealType *peLoads; 	// total load: object + background
  LBRealType *objLoads; 	// total obj load
  LBRealType *comLoads; 	// total comm load
  LBRealType *bgLoads; 	// background load
  int    numPes;
  int    msgCount;	// total non-local communication
  CmiUInt8  msgBytes;	// total non-local communication
  LBRealType minObjLoad, maxObjLoad;
  LBInfo(): peLoads(NULL), objLoads(NULL), comLoads(NULL), 
            bgLoads(NULL), numPes(0), msgCount(0),
            msgBytes(0), minObjLoad(0.0), maxObjLoad(0.0) {}
  LBInfo(LBRealType *pl, int count): peLoads(pl), objLoads(NULL), 
            comLoads(NULL), bgLoads(NULL), numPes(count), msgCount(0),
            msgBytes(0), minObjLoad(0.0), maxObjLoad(0.0) {}
  LBInfo(int count);
  ~LBInfo();
  void getInfo(BaseLB::LDStats* stats, int count, int considerComm);
  void clear();
  void print();
  void getSummary(LBRealType &maxLoad, LBRealType &maxCpuLoad, LBRealType &totalLoad);
};

/** added by Abhinav
 * class for computing the parent and children of a processor 
 */
class SpanningTree
{
	public:
		int arity;
		int parent;
		int numChildren;
		SpanningTree();
		void calcParent(int n);
		void calcNumChildren(int n);
};

class CentralLB : public CBase_CentralLB
{
private:
  CLBStatsMsg *statsMsg;
  int count_msgs;
  void initLB(const CkLBOptions &);
public:
  CkMarshalledCLBStatsMessage bufMsg;
  SpanningTree st;
  CentralLB(const CkLBOptions & opt) : CBase_CentralLB(opt), concurrent(false) { initLB(opt); }
  CentralLB(CkMigrateMessage *m) : CBase_CentralLB(m), concurrent(false) {}
#if defined(TEMP_LDB) 
	float getTemp(int);
	  FILE* logFD;
	int physicalCoresPerNode;
	int logicalCoresPerNode,numSockets;
	int logicalCoresPerChip;
#endif

  virtual ~CentralLB();

  void pup(PUP::er &p);

  void SetPESpeed(int);
  int GetPESpeed();
  inline void setConcurrent(bool c) { concurrent = c; }

  void InvokeLB(); // Everything is at the PE barrier
  // Second half of InvokeLB on a CUDA build: runs once the process's
  // per-object GPU loads for this round exist.
  void gpuLoadsReady();
  void ProcessAtSync(void); // Receive a message from AtSync to avoid
                            // making projections output look funny
  void SendStats();
  void ReceiveCounts(int *counts, int n);
  void ReceiveStats(CkMarshalledCLBStatsMessage &&msg);	// Receive stats on PE 0
  void ReceiveStatsViaTree(CkMarshalledCLBStatsMessage &&msg); // Receive stats using a tree structure  
  void ReceiveStatsFromRoot(CkMarshalledCLBStatsMessage &&msg);
  
  void depositData(CLBStatsMsg *m);
  void LoadBalance(void); 
  void t_LoadBalance(void); 
  void ApplyDecision(void);
  void ResumeClients(int);                      // Resuming clients needs

  void ResumeClients(); // to be resumed via message
  void InitiateScatter(LBMigrateMsg *msg);
  void ScatterMigrationResults(LBScatterMsg *);
  void ReceiveMigration(LBScatterMsg *);
  void ReceiveMigration(LBMigrateMsg *); 	// Receive migration data
  void ProcessMigrationDecision();
  void ProcessReceiveMigration();
  void ReleaseNextBatch();

  void MigrationDoneImpl (int );
  // A step that carries a rescale request: PE 0 orders the rescale point once
  // every PE has finished the step's migrations, and resumes the clients after
  // its outcome (doc/internals/rescale.md).
  void RescaleStepDone(CkReductionMsg *m);
  void RescalePointDone(CkDataMsg *m);
  void ResumeAfterRescale(int balancing, int finishedSeq, bool addedPes);
  void rescaleReset() override;
  // The step has no arrivals here (ResumeClients).
  void rescaleJoined() override { future_migrates_expected = 0; }

  // manual start load balancing
  inline void StartLB() { thisProxy.ProcessAtSync(); }

  // Migrated-element callback
  void Migrated(int waitBarrier=1);

  void MigrationDone(int balancing);  // Call when migration is complete
  void CheckMigrationComplete();      // Call when all migration is complete

  // IMPLEMENTATION FOR FUTURE PREDICTOR
  void FuturePredictor(LDStats* stats);

  struct FutureModel {
    int cur_stats;   // number of statistics currently present
    int start_stats; // next stat to be written
    std::vector<LDStats> collection;
    LBPredictorFunction *predictor;
    std::vector<std::vector<double>> parameters;
    std::vector<bool> model_valid;

    FutureModel() : FutureModel(0, new DefaultFunction()) {}

    FutureModel(int n) : FutureModel(n, new DefaultFunction()) {}

    FutureModel(int n, LBPredictorFunction* myfunc)
        : cur_stats(0), start_stats(0), collection(n), predictor(myfunc)
    {
    }

    ~FutureModel() {
      delete predictor;
    }

    void changePredictor(LBPredictorFunction* new_predictor)
    {
      // gain control of the provided predictor
      delete predictor;
      predictor = new_predictor;

      for (auto& param_list : parameters)
      {
        param_list.resize(new_predictor->num_params);
      }
      model_valid.assign(model_valid.size(), false);
    }
  };

  // create new predictor, if one already existing, delete it first
  // if "pred" == 0 then the default function is used
  void predictorOn(LBPredictorFunction *pred) {
    predictorOn(pred, _lb_predict_window);
  }
  void predictorOn(LBPredictorFunction *pred, int window_size) {
    if (predicted_model) {
      PredictorPrintf("Predictor already allocated\n");
    } else {
      _lb_predict_window = window_size;
      if (pred) predicted_model = new FutureModel(window_size, pred);
      else predicted_model = new FutureModel(window_size);
      _lb_predict = true;
    }
    PredictorPrintf("Predictor turned on, window size %d\n",window_size);
  }

  // deallocate the predictor
  void predictorOff() {
    if (predicted_model) delete predicted_model;
    predicted_model = 0;
    _lb_predict = false;
    PredictorPrintf("Predictor turned off\n");
  }

  // change the function of the predictor, at runtime
  // it will do nothing if it does not exist
  void changePredictor(LBPredictorFunction *new_predictor) {
    if (predicted_model) {
      predicted_model->changePredictor(new_predictor);
      PredictorPrintf("Predictor model changed\n");
    }
  }
  // END IMPLEMENTATION FOR FUTURE PREDICTOR

  LBMigrateMsg* callStrategy(LDStats* stats,int count){
    return Strategy(stats);
  };

  int cur_ld_balancer;
  void setDecidingPe();

  void readStatsMsgs(const char* filename);
  void writeStatsMsgs(const char* filename);

  void removeCommDataOfDeletedObjs(LDStats* stats);
  void preprocess(LDStats* stats);
  virtual LBMigrateMsg* Strategy(LDStats* stats);
  virtual void work(LDStats* stats);
  // The two halves of the base Strategy: the compute (work) and the decision
  // message. With a helper thread configured (LBOffThread.h) and
  // strategyOffThreadOk set, the compute runs on the helper while this PE keeps
  // scheduling, and strategyFinishOffThread continues on the PE.
  void strategyCompute(LDStats* stats);
  LBMigrateMsg* strategyFinish(LDStats* stats);
  void strategyFinishOffThread(LDStats* stats);
	virtual void changeFreq(int n);
  virtual LBMigrateMsg * createMigrateMsg(LDStats* stats);

  // Not to be used -- maintained for legacy applications
  virtual LBMigrateMsg* Strategy(LDStats* stats, int nprocs) {
    return Strategy(stats);
  }

protected:
  virtual bool QueryBalanceNow(int) { return true; };  
  virtual bool QueryDumpData() { return false; };  
  virtual void LoadbalanceDone(int balancing) {}

  void simulationRead();
  void simulationWrite();
  void findSimResults(LDStats* stats, int count, 
                      LBMigrateMsg* msg, LBSimulation* simResults);
  void removeNonMigratable(LDStats* statsDataList, int count);
  void loadbalance_with_thread() { use_thread = true; }
  // The step carries a rescale request that removes or adds PEs, or any under
  // +rescale_test_evacuate.
  bool rescaleEvacuateStep() const
  {
    return statsRescaleSeq != 0 && (statsRescaleKind || _lb_args.rescaleTestEvacuate());
  }
  // The step places with +LBEvacuateOnly's rule: under that option, or at a
  // rescaleEvacuateStep.
  bool evacuateOnlyStep() const { return _lb_args.evacuateOnly() || rescaleEvacuateStep(); }

  bool concurrent;
  // The balancer's work() reads nothing but its stats and process-wide state
  // (no Ckpv, no PE-bound calls), so it may run on the LB helper thread; and it
  // does not override Strategy, which the helper path bypasses. Off by default.
  bool strategyOffThreadOk = false;
private:  
  int myspeed;
  int stats_msg_count;
  bool statsSyncResume = false;  // the OR of this step's CLBStatsMsg::sync_resume
  int statsRescaleSeq = 0;  // PE 0's CLBStatsMsg::rescale_seq of this step
  int statsRescaleKind = 0;  // PE 0's CLBStatsMsg::rescale_kind of this step
  // This PE's times when the last step that is no follow-up began. A follow-up
  // (LBManager::rescaleFollowUp) uses them: its own would count the rescale as
  // background load. Zero on a PE that joined.
  struct StepTimes { LBRealType wall = 0, cpu = 0, idle = 0, bgWall = 0, bgCpu = 0; };
  StepTimes stepTimes;
  void takeStepTimes();
  // The deciding PE: the loads of the elements that a step moves off leaving
  // PEs, for the follow-up. Their new PEs have measured none.
  std::vector<LDObjData> evacuatedLoads;
  void keepEvacuatedLoads();
  int rescaleBalancing = 0;  // PE 0: MigrationDoneImpl's balancing at a rescale step
  // The availability vector in PE 0's statistics of this step, which the step
  // plans from and its decision carries.
  std::vector<char> statsAvailVector;
  CLBStatsMsg **statsMsgsList;
  LDStats *statsData;
  int migrates_completed;
  int migrates_expected;
  int future_migrates_completed;
  int future_migrates_expected;
  int lbdone;
  double start_lb_time;
  double strat_start_time;
  LBMigrateMsg   *storedMigrateMsg;
  LBScatterMsg   *storedScatterMsg;
  bool  reduction_started;
  bool  use_thread;

  // Batched migration execution (batchDecision). The decision PE stashes one
  // message per batch and releases them sequentially; every PE tracks which
  // batch it is executing, and which PE holds the rest, so MigrationDone can
  // tell a batch boundary (reset counters, contribute to ReleaseNextBatch on
  // lbBatchPe) from the end of the step (resume clients).
  std::vector<LBMigrateMsg*> lbBatchMsgs;
  int lbNextBatch = 0;
  int lbCurBatch = 0;
  int lbCurNBatches = 1;
  int lbBatchPe = 0;
  void sendDecision(LBMigrateMsg* msg);
  LBMigrateMsg* batchDecision(LBMigrateMsg* migrateMsg);
  static void batchLanded(void* lb);

  FutureModel *predicted_model;

  void BuildStatsMsg();
  void buildStats();
  void printStrategyStats(LBMigrateMsg *msg);

public:
  int useMem();
};


// CLBStatsMsg is not directly sent in the entry function
// CkMarshalledCLBStatsMessage is used instead to use the pup defined here.
//class CLBStatsMsg: public CMessage_CLBStatsMsg {
class CLBStatsMsg {
public:
#if defined(TEMP_LDB)
	float pe_temp;
#endif

  int from_pe;
  int pe_speed;
#if CMK_GPU
  // GPU this PE is mapped to and that device's SM count; see
  // BaseLB::ProcStats, into which these are copied on arrival.
  uint64_t gpu_device_id;
  int gpu_total_sms;
  // Device memory for the memory contract (hapiLBDeviceMemory); see
  // BaseLB::ProcStats.
  size_t gpu_mem_remaining;
  size_t gpu_comm_free;
  int gpu_ipc_slots;
  std::vector<int> gpu_ipc_dests;
#endif
  LBRealType total_walltime;
  LBRealType idletime;
  LBRealType bg_walltime;
#if CMK_LB_CPUTIMER
  LBRealType total_cputime;
  LBRealType bg_cputime;
#endif
  std::vector<LDObjData> objData;
  std::vector<LDCommData> commData;

  std::vector<char> avail_vector;  // PE 0's set_avail_vector vector, from PE 0 only
  bool sync_resume = false;  // LBManager::stepSyncBit
  int rescale_seq = 0;  // PE 0 only: the rescale request the step carries (LBManager::rescaleSeqForStep)
  int rescale_kind = 0;  // PE 0 only: LBManager::rescaleKindForStep

public:
  CLBStatsMsg(int osz, int csz);
  CLBStatsMsg(): from_pe(0), pe_speed(0),
#if CMK_GPU
		 gpu_device_id((uint64_t)-1), gpu_total_sms(0),
		 gpu_mem_remaining(0), gpu_comm_free(0), gpu_ipc_slots(0),
#endif
		 total_walltime(0.0), idletime(0.0),
		 bg_walltime(0.0),
#if defined(TEMP_LDB)
		pe_temp(1.0),
#endif

#if CMK_LB_CPUTIMER
		 total_cputime(0.0), bg_cputime(0.0),
#endif
		 sync_resume(false) {}
  ~CLBStatsMsg();
  void pup(PUP::er &p);
}; 


// compute load distribution info
void getLoadInfo(BaseLB::LDStats* stats, int count, LBInfo &info, int considerComm);

#endif /* CENTRALLB_H */

/*@}*/


