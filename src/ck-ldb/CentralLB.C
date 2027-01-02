
/**
 * \addtogroup CkLdb
*/
/*@{*/

#include <unordered_map>
#include <algorithm>
#include <string>
#include <charm++.h>
#include "ck.h"
#include "envelope.h"
#include "CentralLB.h"
#include "LBSimulation.h"
#include "LBOffThread.h"
#include "LBMemoryContract.h"

#if CMK_GPU
#include "hapi.h"
#include "gpumanager.h"
CsvExtern(GPUManager, gpu_manager);
#endif

#if CMK_LBDB_ON && LB_HELPER_AVAILABLE
// Work handed to the LB helper thread (LBOffThread.h), polled for from the
// scheduler loop.
namespace {
// The strategy's compute half. Only one at a time per process.
struct StrategyJob {
  CentralLB* lb;
  BaseLB::LDStats* stats;
  std::atomic<bool> done;
  StrategyJob(CentralLB* l, BaseLB::LDStats* s) : lb(l), stats(s), done(false) {}
};
std::atomic<bool> g_strategyInFlight{false};

void strategyPoll(void* arg) {
  StrategyJob* j = (StrategyJob*)arg;
  if (!j->done.load(std::memory_order_acquire)) {
    CcdCallOnCondition(CcdSCHEDLOOP, strategyPoll, arg);
    return;
  }
  CentralLB* lb = j->lb;
  BaseLB::LDStats* stats = j->stats;
  delete j;
  g_strategyInFlight.store(false);
  lb->strategyFinishOffThread(stats);
}

#if CMK_CUDA
// The round's CUPTI load build, then the fan-out to the process's PEs.
struct CuptiBuildJob {
  CkGroupID gid;
  int first, count;
  std::atomic<bool> done;
  CuptiBuildJob(CkGroupID g, int f, int c) : gid(g), first(f), count(c), done(false) {}
};

void cuptiBuildPoll(void* arg) {
  CuptiBuildJob* b = (CuptiBuildJob*)arg;
  if (!b->done.load(std::memory_order_acquire)) {
    CcdCallOnCondition(CcdSCHEDLOOP, cuptiBuildPoll, arg);
    return;
  }
  CProxy_CentralLB proxy(b->gid);
  for (int r = 0; r < b->count; r++) proxy[b->first + r].gpuLoadsReady();
  delete b;
}
#endif
}  // namespace
#endif

#define  DEBUGF(x)       // CmiPrintf x;
#define  DEBUG(x)        // x;

#if CMK_MEM_CHECKPOINT
   /* can not handle reduction in inmem FT */
#define USE_REDUCTION         0
#define USE_LDB_SPANNING_TREE 0
#else
#define USE_REDUCTION         1
#define USE_LDB_SPANNING_TREE 1
#endif


#if CMK_GRID_QUEUE_AVAILABLE
CpvExtern(void *, CkGridObject);
#endif

#if CMK_GLOBAL_LOCATION_UPDATE      
extern void UpdateLocation(MigrateInfo& migData); 
#endif

CkGroupID loadbalancer;
int * lb_ptr;

// RescaleStepDone's reducer: the values summed, and the element named by the
// lowest PE that names one.
static CkReductionMsg* rescaleStepReduce(int n, CkReductionMsg** msgs)
{
  LBManager::RescaleStepData r = *(LBManager::RescaleStepData*)msgs[0]->getData();
  for (int i = 1; i < n; i++)
  {
    const auto& d = *(const LBManager::RescaleStepData*)msgs[i]->getData();
    for (int k = 0; k < LBManager::kRescaleValues; k++) r.values[k] += d.values[k];
    r.singletonPe = std::max(r.singletonPe, d.singletonPe);
    if (d.leftPe < r.leftPe)
    {
      r.leftPe = d.leftPe;
      memcpy(r.left, d.left, sizeof(r.left));
    }
  }
  return CkReductionMsg::buildNew(sizeof(r), &r, msgs[0]->getReducer());
}
static CkReduction::reducerType rescaleStepReducer;

static void lbinit()
{
  LBRegisterBalancer<CentralLB>("CentralLB", "CentralLB base class", false);
  rescaleStepReducer = CkReduction::addReducer(rescaleStepReduce, false, "CentralLB::rescaleStep");
}

// A span of at most this many PEs gets the decision by broadcast rather than by
// scatter (+LBScatterThreshold, default 32).
static inline int broadcastThreshold() { return _lb_args.scatterThreshold(); }

// The PE that decides a step, from the previous decision's vector: +LBCentPE
// while it is available, else the lowest available PE.
static int nextDecidingPe(const std::vector<char>& avail)
{
  const int central = _lb_args.central_pe();
  if (avail[central]) return central;
  for (int pe = 0; pe < CkNumPes(); pe++)
    if (avail[pe]) return pe;
  return central;
}


static void getPredictedLoadWithMsg(BaseLB::LDStats* stats, int count, 
		             LBMigrateMsg *, LBInfo &info, int considerComm);

#if !CMK_GPU
// +LBTestDevices k on a build without GPUs: PE pe's device as the strategies
// see it, k groups of consecutive PEs; no device (-1) without the option.
static inline uint64_t testDeviceOf(int pe)
{
  const int k = _lb_args.testDevices();
  return k > 0 ? (uint64_t)((long long)pe * k / CkNumPes()) : (uint64_t)-1;
}
#endif

void CentralLB::initLB(const CkLBOptions &opt)
{
#if CMK_LBDB_ON
  lbname = "CentralLB";
  thisProxy = CProxy_CentralLB(thisgroup);
  //  CkPrintf("Construct in %d\n",CkMyPe());
  loadbalancer = thisgroup;
  // create and turn on by default
  startLbFnHdl = lbmgr->
    AddStartLBFn(this, &CentralLB::StartLB);

  // CkPrintf("[%d] CentralLB initLB \n",CkMyPe());
  if (opt.getSeqNo() > 0 || (_lb_args.metaLbOn() && _lb_args.metaLbModelDir() != nullptr))
    turnOff();

  stats_msg_count = 0;
  statsMsgsList = NULL;
  statsData = NULL;

  storedMigrateMsg = NULL;
  reduction_started = false;

  // for future predictor
  if (_lb_predict) predicted_model = new FutureModel(_lb_predict_window);
  else predicted_model=0;
  // register user interface callbacks
  lbmgr->SetupPredictor(this, &CentralLB::predictorOn, &CentralLB::predictorOn, &CentralLB::predictorOff, &CentralLB::changePredictor);

  myspeed = lbmgr->ProcessorSpeed();

  migrates_completed = 0;
  future_migrates_completed = 0;
  migrates_expected = -1;
  future_migrates_expected = -1;
  cur_ld_balancer = _lb_args.central_pe();      // 0 default
  lbdone = 0;
  count_msgs=0;
  statsMsg = NULL;
  use_thread = false;

  if (_lb_args.statsOn()) lbmgr->CollectStatsOn();
#endif
#ifdef TEMP_LDB
	logicalCoresPerNode=physicalCoresPerNode=4;
	logicalCoresPerChip=4;
	numSockets=1;
#endif

}

CentralLB::~CentralLB()
{
#if CMK_LBDB_ON
  delete [] statsMsgsList;
  delete statsData;
  lbmgr = CProxy_LBManager(_lbmgr).ckLocalBranch();
  if (lbmgr) {
    lbmgr->RemoveStartLBFn(startLbFnHdl);
  }
#endif
}

void CentralLB::SetPESpeed(int speed) 
{
  myspeed = speed;
}

int CentralLB::GetPESpeed() 
{
  return myspeed;
}

void CentralLB::InvokeLB()
{
#if CMK_LBDB_ON
#if CMK_MEM_CHECKPOINT	
  CkSetInLdb();
#endif

  // if num of processor is only 1, nothing should happen
  if (!QueryBalanceNow(step()) || CkNumPes() == 1) {
    // With one PE there is no decision to carry a rescale request: the step
    // takes PE 0's own.
    if (CkNumPes() == 1 && QueryBalanceNow(step()) && lbmgr->rescaleSeqForStep() != 0)
      lbmgr->setStepRescale(lbmgr->rescaleSeqForStep(), lbmgr->rescaleKindForStep());
    MigrationDone(0);
    return;
  }

#if CMK_CUDA
  // Reduce the kernel timeline to one scalar load per object, while the records
  // are still local -- only those scalars are sent to the central LB.
  //
  // Built by the LAST PE of the process to get here, not the first: InvokeLB
  // runs when this PE's own objects are at AtSync, but the records are shared
  // by the whole process, and a drain by the first arrival would drop every
  // kernel the other PEs' objects were still finishing. The earlier arrivals
  // continue from gpuLoadsReady.
  if (!hapiCuptiArrive((uint64_t)step(), CkNodeSize(CkMyNode()))) return;
#if LB_HELPER_AVAILABLE
  {
    // Parsing the round's CUPTI records can take tens of milliseconds; on the
    // helper thread this PE keeps scheduling meanwhile, which matters under
    // +LBAsync, where its elements are still running.
    static const char* spec = lbHelperSpec("CHARM_LB_CUPTI_OFFTHREAD");
    cpu_set_t cpus;
    if (lbOffThreadCpus(spec, &cpus)) {
      CuptiBuildJob* b =
          new CuptiBuildJob(thisgroup, CkNodeFirst(CkMyNode()), CkNodeSize(CkMyNode()));
      lbHelperSubmit(cpus, [b]() {
        hapiPrepareCuptiLoads();
        b->done.store(true, std::memory_order_release);
      });
      CcdCallOnCondition(CcdSCHEDLOOP, cuptiBuildPoll, (void*)b);
      return;
    }
  }
#endif
  hapiPrepareCuptiLoads();
  const int first = CkNodeFirst(CkMyNode());
  for (int r = 0; r < CkNodeSize(CkMyNode()); r++)
    thisProxy[first + r].gpuLoadsReady();
#else
  thisProxy [CkMyPe()].ProcessAtSync();
#endif
#endif
}

// The round's GPU loads exist: copy this PE's share out, then carry on into
// the stats path exactly as the non-CUDA build does.
void CentralLB::gpuLoadsReady()
{
#if CMK_LBDB_ON
#if CMK_CUDA
  {
    // Under the lock the build holds, as every reader of the map does
    // (MetaBalancer::ContributeStats).
    GPUManager& gm = CsvAccess(gpu_manager);
    std::lock_guard<std::mutex> lk(gm.cupti_prepare_lock_);
    lbmgr->SetObjGPULoad(gm.cupti_obj_norm_load_);
  }
#endif
  thisProxy [CkMyPe()].ProcessAtSync();
#endif
}

// Sets cur_ld_balancer from the last decision's vector. Called wherever a
// step's statistics are handled: another PE's can arrive before this PE's
// ProcessAtSync of the step (doc/internals/async-lb.md).
void CentralLB::setDecidingPe()
{
  cur_ld_balancer = nextDecidingPe(lbmgr->decidedAvail());
}

void CentralLB::ProcessAtSync()
{
#if CMK_LBDB_ON
  setDecidingPe();
  decisionTime = -1.0;
  if (reduction_started) return;              // reducton in progress

  if (CkMyPe() == cur_ld_balancer) {
    start_lb_time = CkWallTimer();
  }


  // build message
  BuildStatsMsg();

#if USE_REDUCTION
    // reduction to get total number of objects and comm
    // so that processor 0 can pre-allocate load balancing database
  int counts[2];
  counts[0] = lbmgr->GetObjDataSz();
  counts[1] = lbmgr->GetCommDataSz();

  CkCallback cb;
  if (concurrent)
    cb = CkCallback(CkReductionTarget(CentralLB, ReceiveCounts), thisProxy); // every PE receives counts
  else  // the PE the statistics go to (SendStats), which is not PE 0 under +LBCentPE
    cb = CkCallback(CkReductionTarget(CentralLB, ReceiveCounts), thisProxy[cur_ld_balancer]);
  contribute(2*sizeof(int), counts, CkReduction::sum_int, cb);
  reduction_started = true;
#else
  SendStats();
#endif
#endif
}

#if defined(TEMP_LDB)
static int  cpufreq_sysfs_write (
                     const char *setting,int proc
                     )
{
char path[100];
snprintf(path,sizeof(path),"/sys/devices/system/cpu/cpu%d/cpufreq/scaling_setspeed",proc);
                FILE *fd = fopen (path, "w");

                if (!fd) {
                        printf("PROC#%d ooooooo666 FILE OPEN ERROR file=%s\n",CkMyPe(),path);
                        return -1;
                }
//                else CkPrintf("PROC#%d opened freq file=%s\n",proc,path);

        fseek ( fd , 0 , SEEK_SET );
        int numw=fprintf (fd, setting);
        if (numw <= 0) {

                fclose (fd);
                printf("FILE WRITING ERROR\n");
                return 0;
        }
//        else CkPrintf("Freq for Proc#%d set to %s numw=%d\n",proc,setting,numw);
        fclose(fd);
        return 1;
}


static int cpufreq_sysfs_read (int proc)
{
        FILE *fd;
        char path[100];
        int i=proc;
        snprintf(path,sizeof(path),"/sys/devices/system/cpu/cpu%d/cpufreq/scaling_setspeed",i);

        fd = fopen (path, "r");

        if (!fd) {
                printf("33 FILE OPEN ERROR file=%s\n",path);
                return 0;
        }
        char val[10];
        fgets(val,10,fd);
        int ff=atoi(val);
        fclose (fd);

        return ff;
}

float CentralLB::getTemp(int cpu)
{
        char val[10];
        FILE *f;
                char path[100];
                snprintf(path,sizeof(path),"/sys/devices/platform/coretemp.%d/temp1_input",cpu);
                f=fopen(path,"r");
                if (!f) {
                        printf("777 FILE OPEN ERROR file=%s\n",path);
                        exit(0);
                }

        if(f==NULL) {printf("ddddddddddddddddddddddddddd\n");exit(0);}
        fgets(val,10,f);
        fclose(f);
        return atof(val)/1000;
}
#endif


// called only on the central PE (or every PE if concurrent=true)
void CentralLB::ReceiveCounts(int *counts, int n)
{
  if (!concurrent) CmiAssert(CkMyPe() == cur_ld_balancer);
  if (statsData == NULL) statsData = new LDStats;

    // check that only 2 counts are sent
  CmiAssert(n == 2);
  int n_objs = counts[0];
  int n_comm = counts[1];

    // resize database
  statsData->objData.reserve(n_objs);
  statsData->from_proc.reserve(n_objs);
  statsData->to_proc.reserve(n_objs);
  statsData->commData.reserve(n_comm);

  DEBUGF(("[%d] ReceiveCounts: n_objs:%d n_comm:%d\n",CkMyPe(), n_objs, n_comm));
	
  if (concurrent) {
    CkCallback cb = CkCallback(CkReductionTarget(CentralLB, SendStats), thisProxy);
    contribute(cb);
  }
  else thisProxy.SendStats(); // broadcast call to let everybody start to send stats
}

void CentralLB::useStepLoads()
{
  // The PEs that joined have measured no background load, and that of the others
  // includes the rescale: this step balances the elements alone.
  if (lbmgr->stepFollowsRescale())
    for (int pe = 0; pe < CkNumPes(); pe++)
    {
      statsData->procs[pe].bg_walltime = 0;
#if CMK_LB_CPUTIMER
      statsData->procs[pe].bg_cputime = 0;
#endif
    }
  // With concurrent, every PE decides, and one that joined has no loads to use.
  if (concurrent) return;
  if (lbmgr->stepFollowsRescale() && !keptLoads.empty())
  {
    std::unordered_map<LDObjKey, const LDObjData*, LDObjKeyHash> kept;
    auto key = [](const LDObjData& o) {
      LDObjKey k;
      k.omID() = o.omID();
      k.objID() = o.objID();
      return k;
    };
    for (const LDObjData& o : keptLoads) kept[key(o)] = &o;
    for (LDObjData& o : statsData->objData)
    {
      const auto it = kept.find(key(o));
      if (it == kept.end()) continue;
      o.wallTime = it->second->wallTime;
#if CMK_GPU
      o.gpuTime = it->second->gpuTime;
#endif
#if CMK_LB_CPUTIMER
      o.cpuTime = it->second->cpuTime;
#endif
#if !COMPRESS_LDB
      o.minWall = it->second->minWall;
      o.maxWall = it->second->maxWall;
#endif
    }
  }
  keptLoads.clear();
  if (statsRescaleSeq != 0 && (statsRescaleKind & LBManager::kRescaleAdds))
    keptLoads = statsData->objData;
}

void CentralLB::BuildStatsMsg()
{
#if CMK_LBDB_ON
  // build and send stats
  const int osz = lbmgr->GetObjDataSz();

  CLBStatsMsg* msg = new CLBStatsMsg(osz, 0);
  _MEMCHECK(msg);
  msg->from_pe = CkMyPe();
  //msg->serial = CrnRand();

#if CMK_LB_CPUTIMER
  lbmgr->GetTime(&msg->total_walltime,&msg->total_cputime,
		   &msg->idletime, &msg->bg_walltime,&msg->bg_cputime);
#else
  lbmgr->GetTime(&msg->total_walltime,&msg->total_walltime,
		   &msg->idletime, &msg->bg_walltime,&msg->bg_walltime);
#endif
#if defined(TEMP_LDB)
	float mytemp=getTemp(CkMyPe()%physicalCoresPerNode);
	int freq=cpufreq_sysfs_read (CkMyPe()%logicalCoresPerNode);
	msg->pe_temp=mytemp;
	msg->pe_speed=freq;
#else
  msg->pe_speed = myspeed;
#endif
#if CMK_GPU
  msg->gpu_device_id = hapiMyDeviceKey();
  msg->gpu_total_sms = hapiMyDeviceTotalSMs();
  // Device memory for the memory contract, combined per device by
  // LBMemoryModel: the device is shared by the processes on it.
  hapiLBDeviceMemory(&msg->gpu_mem_remaining, &msg->gpu_comm_free,
                     &msg->gpu_ipc_slots, &msg->gpu_ipc_dests);
#endif

  DEBUGF(("Processor %d Total time (wall,cpu) = %f %f Idle = %f Bg = %f %f\n", CkMyPe(),msg->total_walltime,msg->total_cputime,msg->idletime,msg->bg_walltime,msg->bg_cputime));

  msg->objData.resize(osz);
  lbmgr->GetObjData(msg->objData.data());
  // After GetObjData: an element's predictLBLoad may send, adding a record.
  msg->commData.resize(lbmgr->GetCommDataSz());
  lbmgr->GetCommData(msg->commData.data());
//  lbmgr->ClearLoads();
  DEBUGF(("PE %d BuildStatsMsg %d objs, %d comm\n",CkMyPe(),msg->n_objs,msg->n_comm));

  if (CkMyPe() == 0) lbmgr->stepAvailVector(msg->avail_vector);

  if (CkMyPe() == 0) {
    msg->rescale_seq = lbmgr->rescaleSeqForStep();
    msg->rescale_kind = lbmgr->rescaleKindForStep();
  }

  CmiAssert(statsMsg == NULL);
  statsMsg = msg;
#endif
}


// called on every processor
void CentralLB::SendStats()
{
#if CMK_LBDB_ON
  CmiAssert(statsMsg != NULL);
  reduction_started = false;

#if USE_LDB_SPANNING_TREE
  if(CkNumPes()>1024)
  {
    if (CkMyPe() == cur_ld_balancer)
      thisProxy[CkMyPe()].ReceiveStats(statsMsg);
    else
      thisProxy[CkMyPe()].ReceiveStatsViaTree(statsMsg);
  }
  else
#endif
  {
    DEBUGF(("[%d] calling ReceiveStats on step %d \n",CmiMyPe(),step()));
    thisProxy[cur_ld_balancer].ReceiveStats(statsMsg);
  }

  statsMsg = NULL;


  {
  // enfore the barrier to wait until centralLB says no
  LDOMHandle h;
  h.id.id.idx = 0;
  lbmgr->RegisteringObjects(h);
  }
#endif
}


void CentralLB::Migrated(int waitBarrier)
{

#if CMK_LBDB_ON
  if (waitBarrier) {
	    migrates_completed++;
      DEBUGF(("[%d] An object migrated! %d %d\n",CkMyPe(),migrates_completed,migrates_expected));
    if (migrates_completed == migrates_expected) {
      MigrationDone(1);
    }
  }
  else {
    future_migrates_completed ++;
    DEBUGF(("[%d] An object migrated with no barrier! %d expected: %d\n",CkMyPe(),future_migrates_completed,future_migrates_expected));
    // Under batched execution such arrivals are made only in the last batch
    // (batchDecision); one that lands before this PE has that batch's message
    // is counted here and checked by ResumeClients.
    if (lbCurBatch == lbCurNBatches - 1 &&
        future_migrates_completed == future_migrates_expected)  {
	CheckMigrationComplete();
    }
  }
#endif
}

// build a complete data from bufferred messages
// not used when USE_REDUCTION = 1
void CentralLB::buildStats()
{
    // copy all data in individual messages to this big structure
    // Space has already been reserved in ReceiveStats
    for (int pe=0; pe<CkNumPes(); pe++) {
       CLBStatsMsg *msg = statsMsgsList[pe];
       if(msg == NULL) continue;
       statsData->objData.insert(statsData->objData.end(), msg->objData.begin(), msg->objData.end());
       statsData->from_proc.insert(statsData->from_proc.end(), msg->objData.size(), pe);
       statsData->to_proc.insert(statsData->to_proc.end(), msg->objData.size(), pe);
       statsData->commData.insert(statsData->commData.end(), msg->commData.begin(), msg->commData.end());
       // free the memory
       delete msg;
       statsMsgsList[pe]=0;
    }
    statsData->n_migrateobjs =
        std::count_if(statsData->objData.begin(), statsData->objData.end(),
                      [](const LDObjData& data) { return data.migratable; });
}

// deposit one processor data at a time, note database is pre-allocated
// to have enough space
// used when USE_REDUCTION = 1
void CentralLB::depositData(CLBStatsMsg *m)
{
  if (m == NULL) return;

  const int n_objs = m->objData.size();
  const int n_comm = m->commData.size();

  const int pe = m->from_pe;
  struct ProcStats &procStat = statsData->procs[pe];
#if defined(TEMP_LDB)
	procStat.pe_temp=m->pe_temp;
	procStat.pe_speed=m->pe_speed;
#endif

  procStat.pe = pe;
  procStat.total_walltime = m->total_walltime;
  procStat.idletime = m->idletime;
  procStat.bg_walltime = m->bg_walltime;
#if CMK_LB_CPUTIMER
  procStat.total_cputime = m->total_cputime;
  procStat.bg_cputime = m->bg_cputime;
#endif
  procStat.pe_speed = m->pe_speed;
#if CMK_GPU
  procStat.gpu_device_id = m->gpu_device_id;
  procStat.gpu_total_sms = m->gpu_total_sms;
  procStat.gpu_mem_remaining = m->gpu_mem_remaining;
  procStat.gpu_comm_free = m->gpu_comm_free;
  procStat.gpu_ipc_slots = m->gpu_ipc_slots;
  procStat.gpu_ipc_dests = m->gpu_ipc_dests;
#else
  procStat.gpu_device_id = testDeviceOf(pe);
#endif

  //procStat.utilization = 1.0;
  procStat.available = true;
  procStat.n_objs = n_objs;

  CmiAssert(statsData->objData.size() + n_objs <= statsData->objData.capacity());
  statsData->objData.insert(statsData->objData.end(), m->objData.begin(), m->objData.end());
  statsData->from_proc.insert(statsData->from_proc.end(), n_objs, pe);
  statsData->to_proc.insert(statsData->to_proc.end(), n_objs, pe);

  CmiAssert(statsData->commData.size() + n_comm <= statsData->commData.capacity());
  statsData->commData.insert(statsData->commData.end(), m->commData.begin(), m->commData.end());

  statsData->n_migrateobjs +=
      std::count_if(m->objData.begin(), m->objData.end(),
                    [](const LDObjData& data) { return data.migratable; });
  delete m;
}

void CentralLB::ReceiveStatsFromRoot(CkMarshalledCLBStatsMessage &&msg) {
#if CMK_LBDB_ON
  setDecidingPe();
  if (CkMyPe() == cur_ld_balancer) return;
  else ReceiveStats(std::move(msg));
#endif
}

void CentralLB::ReceiveStats(CkMarshalledCLBStatsMessage &&msg)
{
#if CMK_LBDB_ON
  setDecidingPe();
  if (concurrent && (CkMyPe() == cur_ld_balancer)) {
    thisProxy.ReceiveStatsFromRoot(msg);  // broadcast stats to all other PEs
  }

  if (statsMsgsList == NULL) {
    statsMsgsList = new CLBStatsMsg*[CkNumPes()];
    CmiAssert(statsMsgsList != NULL);
    for(int i=0; i < CkNumPes(); i++)
      statsMsgsList[i] = 0;
  }
  if (statsData == NULL) statsData = new LDStats;

    //  loop through all CLBStatsMsg in the incoming msg
  int count = msg.getCount();
  int n_objs = 0, n_comm = 0;
  for (int num = 0; num < count; num++) 
  {
    CLBStatsMsg *m = msg.getMessage(num);
    CmiAssert(m!=NULL);
    const int pe = m->from_pe;
    const int msg_n_objs = m->objData.size();
    DEBUGF(("Stats msg received, %d %d %d %p step %d\n", pe,stats_msg_count,msg_n_objs,m,step()));
	
    if (pe == 0) {
      statsAvailVector = m->avail_vector;
      statsRescaleSeq = m->rescale_seq;
      statsRescaleKind = m->rescale_kind;
    }

    if (statsMsgsList[pe] != 0) {
      CkPrintf("*** Unexpected CLBStatsMsg in ReceiveStats from PE %d ***\n",
	     pe);
    } else {
      statsMsgsList[pe] = m;
#if USE_REDUCTION
      depositData(m);
#else
      // store per processor data right away
      struct ProcStats &procStat = statsData->procs[pe];
      procStat.pe = pe;
      procStat.total_walltime = m->total_walltime;
      procStat.idletime = m->idletime;
      procStat.bg_walltime = m->bg_walltime;
#if CMK_LB_CPUTIMER
      procStat.total_cputime = m->total_cputime;
      procStat.bg_cputime = m->bg_cputime;
#endif
      procStat.pe_speed = m->pe_speed;
#if CMK_GPU
      procStat.gpu_device_id = m->gpu_device_id;
      procStat.gpu_total_sms = m->gpu_total_sms;
      procStat.gpu_mem_remaining = m->gpu_mem_remaining;
      procStat.gpu_comm_free = m->gpu_comm_free;
      procStat.gpu_ipc_slots = m->gpu_ipc_slots;
      procStat.gpu_ipc_dests = m->gpu_ipc_dests;
#else
      procStat.gpu_device_id = testDeviceOf(pe);
#endif
      //procStat.utilization = 1.0;
      procStat.available = true;
      procStat.n_objs = msg_n_objs;

      n_objs += msg_n_objs;
      n_comm += m->commData.size();
#if defined(TEMP_LDB)
			procStat.pe_temp=m->pe_temp;
			procStat.pe_speed=m->pe_speed;
#endif
#endif

      stats_msg_count++;
    }
  }    // end of for

#if ! USE_REDUCTION
  statsData->objData.reserve(n_objs);
  statsData->from_proc.reserve(n_objs);
  statsData->to_proc.reserve(n_objs);
  statsData->commData.reserve(n_comm);
#endif

  const int clients = CkNumPes();

  DEBUGF(("THIS POINT count = %d, clients = %d\n",stats_msg_count,clients));
 
  if (stats_msg_count == clients) {
	DEBUGF(("[%d] All stats messages received \n",CmiMyPe()));
    statsData->procs.resize(stats_msg_count);
    if (use_thread)
        thisProxy[CkMyPe()].t_LoadBalance();
    else
        thisProxy[CkMyPe()].LoadBalance();
  }
#endif
}

/** added by Abhinav for receiving msgs via spanning tree */
void CentralLB::ReceiveStatsViaTree(CkMarshalledCLBStatsMessage &&msg)
{
#if CMK_LBDB_ON
	CmiAssert(CkMyPe() != 0);
	bufMsg.add(std::move(msg));         // buffer messages
	count_msgs++;
	//CkPrintf("here %d\n", CkMyPe());
	if (count_msgs == st.numChildren+1) {
		if(st.parent == 0)
		{
			thisProxy[0].ReceiveStats(bufMsg);
			//CkPrintf("from %d\n", CkMyPe());
		}
		else
			thisProxy[st.parent].ReceiveStatsViaTree(bufMsg);
		count_msgs = 0;
                bufMsg.free();
	} 
#endif
}

#if CMK_REPLAYSYSTEM
static LDHandle *loadBalancer_pointers;
#endif

void CentralLB::LoadBalance()
{
#if CMK_LBDB_ON
  int proc;
  const int clients = CkNumPes();

#if ! USE_REDUCTION
  // build data
  buildStats();
#else
  for (proc = 0; proc < clients; proc++) statsMsgsList[proc] = NULL;
#endif

  lbmgr->ResetAdaptive();
  if (!_lb_args.samePeSpeed()) statsData->normalize_speed();

  if (_lb_args.debug() && (CkMyPe() == cur_ld_balancer))
      CmiPrintf("\nCharmLB> %s: PE [%d] step %d starting at %f Memory: %f MB\n",
		  lbname, cur_ld_balancer, step(), start_lb_time,
		  CmiMemoryUsage()/(1024.0*1024.0));

  // if we are in simulation mode read data
  if (LBSimulation::doSimulation) simulationRead();

  // The step plans from the vector in PE 0's statistics (doc/internals/async-lb.md).
  if ((int)statsAvailVector.size() < clients)
    CkAbort("CentralLB: no availability vector in PE 0's statistics of step %d\n", step());
  for(proc = 0; proc < clients; proc++)
      statsData->procs[proc].available = (bool)statsAvailVector[proc];
  useStepLoads();

  removeCommDataOfDeletedObjs(statsData);
  preprocess(statsData);

//    CkPrintf("Before Calling Strategy\n");

  if (_lb_args.printSummary()) {
      LBInfo info(clients);
        // not take comm data
      info.getInfo(statsData, clients, 0);
      LBRealType mLoad, mCpuLoad, totalLoad;
      info.getSummary(mLoad, mCpuLoad, totalLoad);
      int nmsgs, nbytes;
      statsData->computeNonlocalComm(nmsgs, nbytes);
      CkPrintf("[%d] Load Summary (before LB): max (with bg load): %f max (obj only): %f average: %f at step %d nonlocal: %d msgs %.2fKB.\n", CkMyPe(), mLoad, mCpuLoad, totalLoad/clients, step(), nmsgs, 1.0*nbytes/1024);
//      if (_lb_args.debug() > 1) {
//        for (int i=0; i<statsData->n_objs; i++)
//          CmiPrintf("[%d] %.10f %.10f\n", i, statsData->objData[i].minWall, statsData->objData[i].maxWall);
//      }
  }
  
#if LB_HELPER_AVAILABLE
  {
    // The strategy's compute on the helper thread: this PE goes on delivering
    // messages to its own elements meanwhile, which under +LBAsync keeps their
    // neighbours from waiting on them for the length of the strategy.
    static const char* spec = lbHelperSpec("CHARM_LB_STRATEGY_THREAD");
    cpu_set_t cpus;
    if (strategyOffThreadOk && !concurrent && !use_thread && !g_strategyInFlight.load() &&
        lbOffThreadCpus(spec, &cpus)) {
      g_strategyInFlight.store(true);
      strat_start_time = CkWallTimer();
      StrategyJob* j = new StrategyJob(this, statsData);
      lbHelperSubmit(cpus, [j]() {
        j->lb->strategyCompute(j->stats);
        j->done.store(true, std::memory_order_release);
      });
      CcdCallOnCondition(CcdSCHEDLOOP, strategyPoll, (void*)j);
      return;  // strategyFinishOffThread applies the decision
    }
  }
#endif
  storedMigrateMsg = Strategy(statsData);

  if (!concurrent) ApplyDecision(); // immediately apply the migration decision
#endif
}

// The strategy's compute finished on the helper thread: the decision message
// reads PE-local state, so it is built here, on the PE.
void CentralLB::strategyFinishOffThread(LDStats* stats)
{
#if CMK_LBDB_ON
  if (_lb_args.debug() && (CkMyPe() == cur_ld_balancer))
    CkPrintf("CharmLB> %s: strategy ran %.1f ms on the helper thread\n", lbname,
             (CkWallTimer() - strat_start_time) * 1e3);
  storedMigrateMsg = strategyFinish(stats);
  if (!concurrent) ApplyDecision();
#endif
}

void CentralLB::ApplyDecision() {
#if CMK_LBDB_ON
  const int clients = CkNumPes();
  if (_lb_args.debug()) decisionTime = CkWallTimer();

  LBMigrateMsg *migrateMsg;
  if (concurrent) {
    migrateMsg = createMigrateMsg(statsData);
    if (_lb_args.debug()) printStrategyStats(migrateMsg);
  } else {
    migrateMsg = storedMigrateMsg;
    storedMigrateMsg = NULL;
  }


#if CMK_REPLAYSYSTEM
  CpdHandleLBMessage(&migrateMsg);
#endif
  
  migrateMsg = batchDecision(migrateMsg);
  std::copy(statsAvailVector.begin(), statsAvailVector.begin() + clients,
            migrateMsg->avail_vector);
  if (_lb_args.debug()) {
    decisionMigrations = 0;
    for (LBMigrateMsg* m : migrateMsg->lb_nbatches > 1 ? lbBatchMsgs
                                                       : std::vector<LBMigrateMsg*>{migrateMsg})
      for (int i = 0; i < m->n_moves; i++) decisionMigrations += !m->moves[i].async_arrival;
  }

  // if this is the step at which we need to dump the database
  simulationWrite();

//  calculate predicted load
//  very time consuming though, so only happen when debugging is on
  if (_lb_args.printSummary()) {
      // A batched step's message carries only batch 0's moves: the summary is
      // of the whole decision, and every batch carries the expected loads, the
      // last one included, which ends the step.
      const bool batched = migrateMsg->lb_nbatches > 1;
      LBMigrateMsg* whole = batched ? createMigrateMsg(statsData) : migrateMsg;
      LBInfo info(clients);
        // not take comm data
      getPredictedLoadWithMsg(statsData, clients, whole, info, 0);
      LBRealType mLoad, mCpuLoad, totalLoad;
      info.getSummary(mLoad, mCpuLoad, totalLoad);
      int nmsgs, nbytes;
      statsData->computeNonlocalComm(nmsgs, nbytes);
      CkPrintf("[%d] Load Summary (after LB): max (with bg load): %f max (obj only): %f average: %f at step %d nonlocal: %d msgs %.2fKB useMem: %.2fKB.\n", CkMyPe(), mLoad, mCpuLoad, totalLoad/clients, step(), nmsgs, 1.0*nbytes/1024, (1.0*useMem())/1024);
      if (batched) delete whole;
      for (LBMigrateMsg* m : batched ? lbBatchMsgs : std::vector<LBMigrateMsg*>{migrateMsg})
        for (int i=0; i<clients; i++)
          m->expectedLoad[i] = info.peLoads[i];
  }

  DEBUGF(("[%d]calling recv migration\n",CkMyPe()));

  sendDecision(migrateMsg);
  // Zero out data structures for next cycle
  // CkPrintf("zeroing out data\n");
  statsData->clear();
  statsAvailVector.clear();
  stats_msg_count=0;
#endif
}

// Batched execution: the step's moves run in batches, one after another. The
// memory contract splits a step whose moves the devices cannot stage at once
// (LBBatchPlanner); +LBForceBatches k splits any step into k, for tests. An
// arrival the barrier does not hold for (AtSync(0), AtSyncStart(0)) is made
// only in the last batch: its move can wait for the step to resume -- a TCharm
// thread departs only where it calls allow_migrate -- so no batch boundary
// waits for one. One batch takes the message as it is; with more, this PE
// keeps one message per batch, sends the first and releases each next one
// from ReleaseNextBatch.
LBMigrateMsg* CentralLB::batchDecision(LBMigrateMsg* migrateMsg)
{
#if CMK_LBDB_ON
  LDStats* stats = statsData;
  const int n = (int)stats->objData.size();
  std::vector<int> batchOf;
  int nBatches = 1, refused = 0;
#if CMK_GPU
  // Under +LBAsync the application's sends share the communication buffers
  // during the step, so a batch is held to the margin there too.
  nBatches = LBBatchPlanner::plan(stats, batchOf, &refused, 0.95, nullptr,
                                  _lb_args.lbAsync() ? 0.95 : 1.0);
#endif
  const int forced = _lb_args.forceBatches();
  if (forced > 1) {
    nBatches = forced;
    batchOf.assign(n, 0);
    int k = 0;
    for (int i = 0; i < n; i++)
      if (stats->to_proc[i] != stats->from_proc[i])
        batchOf[i] = stats->objData[i].asyncArrival ? forced - 1 : (k++ % forced);
  }
  if (nBatches == 1) {
    if (refused > 0) {
      // The planner took moves back; the message must not carry them.
      delete migrateMsg;
      migrateMsg = createMigrateMsg(stats);
    }
    return migrateMsg;
  }

  int nMoves = 0, nAsyncLast = 0, nAsyncEarlier = 0;
  std::vector<int> perBatch(nBatches, 0);
  for (int i = 0; i < n; i++)
    if (stats->to_proc[i] != stats->from_proc[i])
    {
      nMoves++;
      if (stats->objData[i].asyncArrival) (batchOf[i] == nBatches - 1 ? nAsyncLast : nAsyncEarlier)++;
      if (batchOf[i] >= 0 && batchOf[i] < nBatches) perBatch[batchOf[i]]++;
    }
  if (_lb_args.debug())
  {
    std::string counts;
    for (int k = 0; k < nBatches; k++)
      counts += (k ? "/" : "") + std::to_string(perBatch[k]);
    CkPrintf("CharmLB> %s: executing this step's %d migrations in %d batches (%s), "
             "%d asynchronous arrival(s) in the last and %d in earlier ones\n",
             lbname, nMoves, nBatches, counts.c_str(), nAsyncLast, nAsyncEarlier);
  }
  std::vector<int> savedTo = stats->to_proc;
  lbBatchMsgs.clear();
  for (int k = 0; k < nBatches; k++) {
    for (int i = 0; i < n; i++)
      if (savedTo[i] != stats->from_proc[i] && batchOf[i] != k)
        stats->to_proc[i] = stats->from_proc[i];
      else
        stats->to_proc[i] = savedTo[i];
    LBMigrateMsg* bm = createMigrateMsg(stats);
    bm->lb_batch = k;
    bm->lb_nbatches = nBatches;
    bm->lb_batch_pe = CkMyPe();
    std::copy(statsAvailVector.begin(), statsAvailVector.begin() + CkNumPes(),
              bm->avail_vector);
    lbBatchMsgs.push_back(bm);
  }
  stats->to_proc = savedTo;
  delete migrateMsg;
  lbNextBatch = 1;
  return lbBatchMsgs[0];
#else
  return migrateMsg;
#endif
}

void CentralLB::t_LoadBalance()
{
    LoadBalance();
}

// Ship one decision message to every PE -- the send tail shared by the
// normal path and batched release.
//
// +LBPeerDecision (forced on by +LBAsync) sends each PE only the moves it is
// the source of, plus its own arrival counts, down a tree, instead of
// broadcasting the whole decision to everyone. Up to broadcastThreshold() PEs
// InitiateScatter broadcasts anyway.
void CentralLB::sendDecision(LBMigrateMsg* migrateMsg)
{
#if CMK_SCATTER_LB_RESULTS
  const bool scatter = true;
#else
  const bool scatter = _lb_args.lbPeerDecision();
#endif
  migrateMsg->rescale_seq = statsRescaleSeq;
  migrateMsg->rescale_kind = statsRescaleKind;
  if (scatter)
    InitiateScatter(migrateMsg);
  else
    thisProxy.ReceiveMigration(migrateMsg);
}

// A batch has landed on this PE once its arrivals are in (MigrationDoneImpl)
// and, on a GPU build, the payloads this process staged have been read and
// freed (ckStagedDeviceBlocks) and the landing blocks it posted have been
// unpacked and freed (ckLandingDeviceBlocks): the next batch is planned on the
// memory they hold. No arrival the barrier does not hold for is made before the last
// batch (batchDecision). Then this PE's share goes to the PE that holds the
// batches -- the one that decided, which need not be the next balancer PE.
void CentralLB::batchLanded(void* lbp)
{
  CentralLB* lb = (CentralLB*)lbp;
#if CMK_GPU
  if (ckStagedDeviceBlocks() > 0 || ckLandingDeviceBlocks() > 0) {
    CcdCallOnCondition(CcdSCHEDLOOP, batchLanded, lbp);
    return;
  }
#endif
  lb->contribute(CkCallback(CkReductionTarget(CentralLB, ReleaseNextBatch),
                            lb->thisProxy[lb->lbBatchPe]));
}

// Reduction target on the PE that holds the batches (lb_batch_pe): the
// previous batch has completed on every PE, so release the next one. The final batch flows into the normal
// MigrationDone path, which resumes clients.
void CentralLB::ReleaseNextBatch()
{
#if CMK_LBDB_ON
  if (lbNextBatch >= (int)lbBatchMsgs.size()) return;
  LBMigrateMsg* m = lbBatchMsgs[lbNextBatch++];
  if (lbNextBatch >= (int)lbBatchMsgs.size()) lbBatchMsgs.clear();
  sendDecision(m);
#endif
}

void CentralLB::InitiateScatter(LBMigrateMsg *msg) {

  if (CkNumPes() <= broadcastThreshold()) {
    thisProxy.ReceiveMigration(msg);
    return;
  }

  int middlePe = CkNumPes() / 2;
  // Every PE took the previous decision's vector, so an unchanged one stays out.
  const int availLen =
      memcmp(msg->avail_vector, lbmgr->decidedAvail().data(), CkNumPes()) ? CkNumPes() : 0;

  // allocate maximum possible size to avoid later copies
  // the messages will be resized before sending
  LBScatterMsg *leftMsg = new (middlePe, middlePe, availLen, msg->n_moves)
    LBScatterMsg(0, middlePe - 1);
  LBScatterMsg *rightMsg = new (CkNumPes() - middlePe, CkNumPes() - middlePe, availLen, msg->n_moves)
    LBScatterMsg(middlePe, CkNumPes() - 1);
  leftMsg->avail_len = rightMsg->avail_len = availLen;
  memcpy(leftMsg->avail_vector, msg->avail_vector, availLen);
  memcpy(rightMsg->avail_vector, msg->avail_vector, availLen);
  leftMsg->lb_batch = rightMsg->lb_batch = msg->lb_batch;
  leftMsg->lb_nbatches = rightMsg->lb_nbatches = msg->lb_nbatches;
  leftMsg->lb_batch_pe = rightMsg->lb_batch_pe = msg->lb_batch_pe;
  leftMsg->rescale_seq = rightMsg->rescale_seq = msg->rescale_seq;
  leftMsg->rescale_kind = rightMsg->rescale_kind = msg->rescale_kind;

  int *migrateTally = new int[CkNumPes()];
  memset(migrateTally, 0, CkNumPes() * sizeof(int));
  int *futureTally = new int[CkNumPes()];
  memset(futureTally, 0, CkNumPes() * sizeof(int));

  for (int i = 0; i < msg->n_moves; i++) {
    MigrateInfo* item = (MigrateInfo*) &msg->moves[i];
    if (item->async_arrival) futureTally[item->to_pe]++;
    else migrateTally[item->to_pe]++;
    if (item->from_pe < middlePe) {
      leftMsg->moves[leftMsg->numMigrates++] = *item;
    }
    else {
      rightMsg->moves[rightMsg->numMigrates++] = *item;
    }
  }

  memcpy(leftMsg->numMigratesPerPe, migrateTally, middlePe * sizeof(int));
  memcpy(rightMsg->numMigratesPerPe, &migrateTally[middlePe], (CkNumPes() - middlePe) * sizeof(int));
  memcpy(leftMsg->numFutureMigratesPerPe, futureTally, middlePe * sizeof(int));
  memcpy(rightMsg->numFutureMigratesPerPe, &futureTally[middlePe],
         (CkNumPes() - middlePe) * sizeof(int));

  delete [] migrateTally;
  delete [] futureTally;

  // shrink the size of the messages
  envelope *env = UsrToEnv(rightMsg);
  env->shrinkUsersize((msg->n_moves - rightMsg->numMigrates) * sizeof(MigrateDecision));

  // left message is not getting sent yet, but better resize it now
  // before we lose track of its original size
  env = UsrToEnv(leftMsg);
  env->shrinkUsersize((msg->n_moves - leftMsg->numMigrates) * sizeof(MigrateDecision));

  // send out results for right half of PEs first
  // to overlap communication with computation
  thisProxy[middlePe].ScatterMigrationResults(rightMsg);

  delete msg;
  // The left half starts at PE 0, which is this PE unless the decision was
  // made elsewhere (+LBCentPE).
  if (CkMyPe() == 0)
    ScatterMigrationResults(leftMsg);
  else
    thisProxy[0].ScatterMigrationResults(leftMsg);
}

void CentralLB::ScatterMigrationResults(LBScatterMsg *msg) {

  int finished = false;
  do {
    CkAssert(msg->firstPeInSpan == CkMyPe());
    int numPesInSpan = msg->lastPeInSpan - msg->firstPeInSpan + 1 ;

    if (numPesInSpan <= broadcastThreshold()) {
      for (int i = msg->firstPeInSpan; i < msg->lastPeInSpan; i++) {
        // TODO: multicast without allocating new message each time
        LBScatterMsg *msgCopy = new (numPesInSpan, numPesInSpan, msg->avail_len, msg->numMigrates)
          LBScatterMsg(msg->firstPeInSpan, msg->lastPeInSpan);
        msgCopy->lb_batch = msg->lb_batch;
        msgCopy->lb_nbatches = msg->lb_nbatches;
        msgCopy->lb_batch_pe = msg->lb_batch_pe;
        msgCopy->rescale_seq = msg->rescale_seq;
        msgCopy->rescale_kind = msg->rescale_kind;
        msgCopy->numMigrates = msg->numMigrates;
        msgCopy->avail_len = msg->avail_len;
        memcpy(msgCopy->avail_vector, msg->avail_vector, msg->avail_len);
        memcpy(msgCopy->numMigratesPerPe, msg->numMigratesPerPe,
               numPesInSpan * sizeof(int));
        memcpy(msgCopy->numFutureMigratesPerPe, msg->numFutureMigratesPerPe,
               numPesInSpan * sizeof(int));
        memcpy(msgCopy->moves, msg->moves,
               msg->numMigrates * sizeof(MigrateDecision));
        thisProxy[i].ReceiveMigration(msgCopy);
      }
      // use original message for last send
      thisProxy[msg->lastPeInSpan].ReceiveMigration(msg);
      finished = true;
    }
    else {
      int middlePe = (msg->firstPeInSpan + msg->lastPeInSpan + 1) / 2;
      // reuse received message, taking care not to overwrite needed data
      LBScatterMsg *leftMsg = msg;
      int numMigrates = leftMsg->numMigrates;
      int numPesInRightSpan = leftMsg->lastPeInSpan - middlePe + 1;
      LBScatterMsg *rightMsg =
        new (numPesInRightSpan, numPesInRightSpan, leftMsg->avail_len, leftMsg->numMigrates)
        LBScatterMsg(middlePe, leftMsg->lastPeInSpan);
      rightMsg->avail_len = leftMsg->avail_len;
      memcpy(rightMsg->avail_vector, leftMsg->avail_vector, leftMsg->avail_len);
      rightMsg->lb_batch = leftMsg->lb_batch;
      rightMsg->lb_nbatches = leftMsg->lb_nbatches;
      rightMsg->lb_batch_pe = leftMsg->lb_batch_pe;
      rightMsg->rescale_seq = leftMsg->rescale_seq;
      rightMsg->rescale_kind = leftMsg->rescale_kind;
      leftMsg->numMigrates = 0;
      leftMsg->lastPeInSpan = middlePe - 1;
      for (int i = 0; i < numMigrates; i++) {
        if (leftMsg->moves[i].fromPe < middlePe) {
          leftMsg->moves[leftMsg->numMigrates++] = leftMsg->moves[i];
        }
        else {
          rightMsg->moves[rightMsg->numMigrates++] = leftMsg->moves[i];
        }
      }

      memcpy(rightMsg->numMigratesPerPe,
             &leftMsg->numMigratesPerPe[middlePe - leftMsg->firstPeInSpan],
             (numPesInRightSpan) * sizeof(int));
      memcpy(rightMsg->numFutureMigratesPerPe,
             &leftMsg->numFutureMigratesPerPe[middlePe - leftMsg->firstPeInSpan],
             (numPesInRightSpan) * sizeof(int));

      // shrink the size of the messages
      envelope *env = UsrToEnv(rightMsg);
      env->shrinkUsersize((numMigrates - rightMsg->numMigrates)
                          * sizeof(MigrateDecision));

      // left message is not getting sent yet, but better resize it now
      // before we lose track of its original size
      env = UsrToEnv(leftMsg);
      env->shrinkUsersize((numMigrates - leftMsg->numMigrates)
                          * sizeof(MigrateDecision));

      thisProxy[middlePe].ScatterMigrationResults(rightMsg);
    }

  } while (!finished);

}

// test if sender and receiver in a commData is nonmigratable.
static bool isMigratable(LDObjData **objData, int *len, int count, const LDCommData &commData)
{
#if CMK_LBDB_ON
  for (int pe=0 ; pe<count; pe++)
  {
    for (int i=0; i<len[pe]; i++)
      if (objData[pe][i].objID() == commData.sender.objID() ||
          objData[pe][i].objID() == commData.receiver.get_destObj().objID())
      return false;
  }
#endif
  return true;
}

// rebuild LDStats and remove all non-migratble objects and related things
void CentralLB::removeNonMigratable(LDStats* stats, int count)
{
  int i;

  // check if we have non-migratable objects
  int have = 0;
  for (const auto& odata : stats->objData)
  {
    if (!odata.migratable) {
      have = 1; break;
    }
  }
  if (have == 0) return;

  std::vector<LDObjData> mig;
  std::vector<int> new_from_proc, new_to_proc;
  mig.reserve(stats->n_migrateobjs);
  new_from_proc.reserve(stats->n_migrateobjs);
  new_to_proc.reserve(stats->n_migrateobjs);
  for (i=0; i<stats->objData.size(); i++)
  {
    LDObjData &odata = stats->objData[i];
    if (odata.migratable) {
      mig.push_back(odata);
      new_from_proc.push_back(stats->from_proc[i]);
      new_to_proc.push_back(stats->to_proc[i]);
    }
    else {
      stats->procs[stats->from_proc[i]].bg_walltime += odata.wallTime;
#if CMK_LB_CPUTIMER
      stats->procs[stats->from_proc[i]].bg_cputime += odata.cpuTime;
#endif
    }
  }
  CmiAssert(stats->n_migrateobjs == mig.size());

  stats->makeCommHash();
  
  std::vector<LDCommData> newCommData;
  newCommData.reserve(stats->commData.size());
  for (auto& cdata : stats->commData)
  {
    if (!cdata.from_proc()) 
    {
      int idx = stats->getSendHash(cdata);
      CmiAssert(idx != -1);
      if (!stats->objData[idx].migratable) continue;
    }
    switch (cdata.receiver.get_type()) {
    case LD_PROC_MSG:
      break;
    case LD_OBJ_MSG:  {
      int idx = stats->getRecvHash(cdata);
      if (stats->complete_flag)
        CmiAssert(idx != -1);
      else if (idx == -1) continue;          // receiver not in this group
      if (!stats->objData[idx].migratable) continue;
      break;
      }
    case LD_OBJLIST_MSG:    // object message FIXME add multicast
      break;
    }
    newCommData.push_back(cdata);
  }

  if (mig.size() != stats->objData.size())
    CmiPrintf("Removed %zu nonmigratable objs (& %zu associated comms) from total n_objs:%zu (%d migratable objs left)\n",
              stats->objData.size() - stats->n_migrateobjs,
              stats->commData.size() - newCommData.size(), stats->objData.size(),
              stats->n_migrateobjs);

  // swap to new data
  stats->objData = mig;
  stats->from_proc = new_from_proc;
  stats->to_proc = new_to_proc;

  stats->commData = newCommData;

  stats->deleteCommHash();
  stats->makeCommHash();

}



void CentralLB::ReceiveMigration(LBScatterMsg *m) {
  if (concurrent) {
    if (CkMyPe() == 0) lbmgr->SetStrategyCost(CkWallTimer() - strat_start_time);
    // Zero out data structures for next cycle
    statsData->clear();
    statsAvailVector.clear();
    stats_msg_count=0;
  }
  storedMigrateMsg = NULL;
  storedScatterMsg = m;
  if (m->avail_len > 0) lbmgr->setDecidedAvail(m->avail_vector);
  if (m->rescale_seq != 0) lbmgr->setStepRescale(m->rescale_seq, m->rescale_kind);
#if CMK_MEM_CHECKPOINT
  CkResetInLdb();
#endif
  contribute(CkCallback(CkReductionTarget(CentralLB, ProcessMigrationDecision),
              thisProxy));

}

void CentralLB::ReceiveMigration(LBMigrateMsg *m)
{
  if (concurrent) {
    if (CkMyPe() == 0) lbmgr->SetStrategyCost(CkWallTimer() - strat_start_time);
    // Zero out data structures for next cycle
    statsData->clear();
    statsAvailVector.clear();
    stats_msg_count=0;
  }
  storedMigrateMsg = m;
  lbmgr->setDecidedAvail(m->avail_vector);
  if (m->rescale_seq != 0) lbmgr->setStepRescale(m->rescale_seq, m->rescale_kind);
#if CMK_MEM_CHECKPOINT
  CkResetInLdb();
#endif
  contribute(CkCallback(CkReductionTarget(CentralLB, ProcessReceiveMigration),
              thisProxy));
}

void CentralLB::ProcessMigrationDecision() {
#if CMK_LBDB_ON
  LBScatterMsg *m = storedScatterMsg;
  CkAssert(m != NULL);

  // Each PE is told only its own two arrival counts, which is all
  // ProcessReceiveMigration ever derives from the full move list. Every
  // destination has them before any source moves anything: this runs from the
  // reduction in ReceiveMigration, which every PE reaches first.
  //
  // Under batched execution (the memory contract's I-batch) the arrivals the
  // barrier does not hold for are all in the last batch (batchDecision), so
  // no boundary waits for one; they are counted over the whole step, and the
  // end of the step waits for the total (Migrated).
  lbCurBatch = m->lb_batch;
  lbCurNBatches = m->lb_nbatches;
  lbBatchPe = m->lb_batch_pe;
#if CMK_GPU
  // Each batch starts with the whole communication buffer
  // (LBMemoryContract.h): the previous batch's copies were all read before
  // it landed, so their blocks go back before this PE's moves start.
  if (m->lb_batch > 0) hapiReclaimCommBuffer();
#endif
  const int myIdx = CkMyPe() - m->firstPeInSpan;
  lbmgr->arrivalWaitBegin();
  migrates_expected = m->numMigratesPerPe[myIdx];
  future_migrates_expected = (m->lb_batch == 0 ? 0 : future_migrates_expected)
                             + m->numFutureMigratesPerPe[myIdx];

  for(int i = 0; i < m->numMigrates; i++) {
    MigrateDecision& move = m->moves[i];
    const int me = CkMyPe();
    if (move.fromPe == me) {
      if (move.toPe == me) {
        CkAbort("[%d] Error, attempting to migrate from myself to myself\n",
            CkMyPe());
      }
      DEBUGF(("[%d] migrating object to %d\n", move.fromPe, move.toPe));
      // The object by its database slot and its id: LBDatabase::Migrate checks
      // both, so an object that died between the statistics this decision was
      // planned from and now -- its slot empty, or reused by another object --
      // is not moved, and the destination is told to stop expecting it, as the
      // broadcast path does.
      LDObjHandle objInfo;
      objInfo.handle = move.dbIndex;
      objInfo.id = move.objId;
      if (lbmgr->Migrate(objInfo,move.toPe) == 0)
        thisProxy[move.toPe].MissMigrate(!move.asyncArrival);
    }
  }

  if (migrates_expected == 0 || migrates_completed == migrates_expected) {
    MigrationDone(1);
  }

  delete m;
#endif
}

void CentralLB::ProcessReceiveMigration()
{
#if CMK_LBDB_ON
	int i;
        LBMigrateMsg *m = storedMigrateMsg;
        CmiAssert(m!=NULL);

  lbCurBatch = m->lb_batch;
  lbCurNBatches = m->lb_nbatches;
  lbBatchPe = m->lb_batch_pe;
#if CMK_GPU
  // Each batch starts with the whole communication buffer
  // (LBMemoryContract.h): the previous batch's copies were all read before
  // it landed, so their blocks go back before this PE's moves start.
  if (m->lb_batch > 0) hapiReclaimCommBuffer();
#endif

  if (_lb_args.debug() > 1) 
    if (CkMyPe()%1024==0) CmiPrintf("[%d] Starting ReceiveMigration step %d at %f\n",CkMyPe(),step(), CmiWallTimer());

  lbmgr->lastLBInfo.expectedLoad.assign(m->expectedLoad,
                                        m->expectedLoad + CkNumPes());
  CmiAssert(migrates_expected <= 0 || migrates_completed == migrates_expected);
  lbmgr->arrivalWaitBegin();
  migrates_expected = 0;
  // Counted over all the batches of a step; see ProcessMigrationDecision.
  if (m->lb_batch == 0) future_migrates_expected = 0;
  for(i=0; i < m->n_moves; i++) {
    MigrateInfo& move = m->moves[i];
    const int me = CkMyPe();
    const bool iAmSource = (move.from_pe == me && move.to_pe != me);
#if CMK_GLOBAL_LOCATION_UPDATE
    // Every PE but the one the object is leaving learns the new location here,
    // before the move is acted on.
    //
    // The source is the exception. Its entry still says "the element is on me",
    // and emigrate() -> CkLocCache::recordEmigration is what turns that into
    // "it is on the destination" -- asserting on the way that it was here to
    // begin with. Updating it first makes that assert fail on the very first
    // migration of any centralized balancer.
    //
    // The destination is NOT an exception, even though it will learn the
    // location for itself when the element lands in createLocal. Between this
    // decision and that arrival it would otherwise still believe the element is
    // on the source, and address messages there; the source has already let it
    // go, so each one takes an extra hop -- which is precisely what
    // CkLocMgr::multiHop asserts against in this mode.
    if (!iAmSource) UpdateLocation(move);
#endif
    if (iAmSource) {
#if CMK_DRONE_MODE
      int to_pe_rank0 = CMK_RANK_0(move.to_pe);
      if(move.from_pe == to_pe_rank0) continue;
      move.to_pe = to_pe_rank0;
#endif

      DEBUGF(("[%d] migrating object to %d\n",move.from_pe,move.to_pe));
      // migrate object, in case it is already gone, inform toPe
      if (lbmgr->Migrate(move.obj,move.to_pe) == 0)
         thisProxy[move.to_pe].MissMigrate(!move.async_arrival);
    } else if (move.from_pe != me && move.to_pe == me) {
#if CMK_DRONE_MODE
      int to_pe_rank0 = CMK_RANK_0(move.to_pe);
      if(me != to_pe_rank0) continue;
#endif
       DEBUGF(("[%d] expecting object from %d\n",move.to_pe,move.from_pe));
      if (!move.async_arrival) migrates_expected++;
      else future_migrates_expected++;
    }

  }

  DEBUGF(("[%d] in ReceiveMigration %d moves expected: %d future expected: %d\n",CkMyPe(),m->n_moves, migrates_expected, future_migrates_expected));
  // if (_lb_debug) CkPrintf("[%d] expecting %d objects migrating.\n", CkMyPe(), migrates_expected);



#if 0
  if (m->n_moves ==0) {
    lbmgr->SetLBPeriod(lbmgr->GetLBPeriod()*2);
  }
#endif

  if (migrates_expected == 0 || migrates_completed == migrates_expected)
    MigrationDone(1);
  delete m;
#endif
}

void CentralLB::MigrationDone(int balancing)
{
    MigrationDoneImpl(balancing);
}
void CentralLB::MigrationDoneImpl (int balancing)
{

#if CMK_LBDB_ON
  // Batch boundary, not the end of the step: reset the arrival accounting
  // and, once the batch has landed here (batchLanded), tell the PE that holds
  // the batches to release the next one. The clients are not resumed (under
  // +LBAsync they keep running, as through the rest of the step); loads, step
  // counters and callbacks are untouched until the final batch flows through
  // below.
  if (lbCurBatch < lbCurNBatches - 1) {
    migrates_completed = 0;
    migrates_expected = -1;
    batchLanded(this);
    return;
  }
  lbCurBatch = 0;
  lbCurNBatches = 1;
#if CMK_GPU
  if (_lb_args.debug() > 0 && CkMyRank() == 0)
  {
    // Taken when rank 0's moves are done, which can be before other PEs of
    // this process have made the sends their emigrations queued: those count
    // in the next report.
    const int fellBack = CkRdmaDeviceTakeCommFallbacks();
    if (fellBack > 0)
      CkPrintf("CharmLB> process %d: %d device send(s) went by RDMA since this process's "
               "previous report, the communication buffer or the sender's IPC event slots "
               "being full\n",
               CkMyNode(), fellBack);
  }
#endif

  migrates_completed = 0;
  migrates_expected = -1;
  // clear load stats
  // A step that carries a rescale request clears them after the rescale, whose
  // time would count as load (ResumeAfterRescale).
  if (balancing && lbmgr->stepRescale() == 0) lbmgr->ClearLoads();
#if CMK_CUDA
  // Every PE of the process read this round's GPU loads before its stats left
  // (gpuLoadsReady), so the next round can build its own. From every PE: each
  // can take its next sample as soon as its own round is over.
  hapiCuptiRoundOver();
#endif
  // Increment to next step
  lbmgr->incStep();
	DEBUGF(("[%d] Incrementing Step %d \n",CkMyPe(),step()));
  // if sync resume, invoke a barrier


  LBManager::Object()->MigrationDone();    // call registered callbacks

  LoadbalanceDone(balancing);        // callback
  if (lbmgr->stepRescale() != 0) {
    // PE 0 orders the rescale point once every PE's barrier arrivals are in;
    // the moves of elements that joined with AtSync(0) are counted instead.
    // The step resumes through RescaleStepDone; this only counts it.
    lbmgr->takeSyncResume(balancing);
    rescaleBalancing = balancing;
    rescaleAwaited = 1 + lbmgr->rescaleSendSections(
        CkCallback(CkIndex_CentralLB::RescaleSectionsArrived(), thisProxy[CkMyPe()]));
    RescaleSectionsArrived();
  }
  // if sync resume invoke a barrier
  else if (lbmgr->takeSyncResume(balancing)) {
    contribute(CkCallback(CkReductionTarget(CentralLB, ResumeClients),
                thisProxy));
  }
  else{
    {
	thisProxy [CkMyPe()].ResumeClients(balancing);
    }	
  }	
#if CMK_GRID_QUEUE_AVAILABLE
  CmiGridQueueDeregisterAll ();
  CpvAccess(CkGridObject) = NULL;
#endif  // if CMK_GRID_QUEUE_AVAILABLE
#endif  // if CMK_LBDB_ON
}

// Reduction target: every PE's share of the step is done.
void CentralLB::ResumeClients()
{
  reportLanding();
  ResumeClients(1);
}

// +LBDebug, on the deciding PE, once the step's migrations have landed on
// every PE (doc/internals/async-lb.md, "Decision to landing").
void CentralLB::reportLanding()
{
#if CMK_LBDB_ON
  if (decisionTime < 0) return;
  printDecisionToLanding(step() - 1, decisionTime, decisionMigrations);
  decisionTime = -1.0;
#endif
}

// Contributes this PE's values once the PE that takes over its sections has them.
void CentralLB::RescaleSectionsArrived()
{
#if CMK_LBDB_ON
  if (--rescaleAwaited > 0) return;
  LBManager::RescaleStepData d = {};
  const int pendingArrivals = future_migrates_expected > future_migrates_completed
                                  ? future_migrates_expected - future_migrates_completed
                                  : 0;
  lbmgr->rescaleStepValues(&d, this, pendingArrivals);
  contribute(sizeof(d), &d, rescaleStepReducer,
             CkCallback(CkIndex_CentralLB::RescaleStepDone(nullptr), thisProxy[0]));
#endif
}

// PE 0: every PE has finished the step that carries a rescale request.
void CentralLB::RescaleStepDone(CkReductionMsg *m)
{
#if CMK_LBDB_ON
  CkAssert(m->getSize() == (int)sizeof(LBManager::RescaleStepData));
  const LBManager::RescaleStepData d = *(LBManager::RescaleStepData *)m->getData();
  delete m;
  reportLanding();
  int finished = 0;
  if (lbmgr->rescaleAtStep(lbmgr->stepRescale(), d, step() - 1, &finished))
    _ckRescaleOrderRequestPoint(
        CkCallback(CkIndex_CentralLB::RescalePointDone(nullptr), thisProxy[0]),
        lbmgr->rescalePointKeep(), lbmgr->rescalePointJoining());
  else
    thisProxy.ResumeAfterRescale(rescaleBalancing, finished, false);
#endif
}

void CentralLB::rescaleReset()
{
#if CMK_LBDB_ON
  CkAssert(stats_msg_count == 0);
  delete [] statsMsgsList;
  statsMsgsList = NULL;
  delete statsData;
  statsData = NULL;
  st = SpanningTree();
#endif
}

// PE 0: the rescale point's outcome (CkRescaleOrderPoint's callback).
void CentralLB::RescalePointDone(CkDataMsg *m)
{
#if CMK_LBDB_ON
  const int outcome = *(int *)m->getData();
  delete m;
  const int finished = lbmgr->rescalePointDone(outcome, step() - 1);
  thisProxy.ResumeAfterRescale(rescaleBalancing, finished,
                               outcome == CK_RESCALE_CARRIED_OUT &&
                                   CmiRescaleMembershipChanged() &&
                                   CmiRescaleKeptNodes() < CkNumPes());
#endif
}

// Every PE: the end of a step that carried a rescale request. When PEs joined,
// another step gives them elements before the clients resume.
void CentralLB::ResumeAfterRescale(int balancing, int finishedSeq, bool addedPes)
{
#if CMK_LBDB_ON
  if (finishedSeq != 0) lbmgr->rescaleFinished(finishedSeq);
  if (addedPes) {
    lbdone = 0;
    future_migrates_expected = -1;
    future_migrates_completed = 0;
    lbmgr->rescaleFollowUp();
    // The first step's BuildStatsMsg, which a PE that joined did not run,
    // switched the barrier off; it cannot fire here, as its step goes on.
    if (balancing && CmiRescaleFirstPass() != CmiRescalePass()) {
      LDOMHandle h;
      h.id.id.idx = 0;
      lbmgr->DoneRegisteringObjects(h);
    }
    InvokeLB();
    return;
  }
  if (balancing) lbmgr->ClearLoads();
  ResumeClients(balancing);
#endif
}

void CentralLB::ResumeClients(int balancing)
{
#if CMK_LBDB_ON
  DEBUGF(("[%d] Resuming clients. balancing:%d.\n",CkMyPe(),balancing));

  lbmgr->ResumeClients();
  if (balancing)  {

    CheckMigrationComplete();
    if (future_migrates_expected == 0 || 
            future_migrates_expected == future_migrates_completed) {
      CheckMigrationComplete();
    }
  }
#endif
}

/*
  migration of objects contains two different kinds:
  (1) objects want to make a barrier for migration completion
      (waitForBarrier is true)
      migrationDone() to finish and resumeClients
  (2) objects don't need a barrier
  However, next load balancing can only happen when both migrations complete
*/ 
void CentralLB::CheckMigrationComplete()
{
#if CMK_LBDB_ON
  lbdone ++;
  if (lbdone == 2) {
    double end_lb_time = CkWallTimer();
    if (_lb_args.debug() && CkMyPe()==0) {
      CkPrintf("CharmLB> %s: PE [%d] step %d finished at %f duration %f s\n\n",
                lbname, CkMyPe(), step()-1, end_lb_time,
		end_lb_time-start_lb_time);
    }

    lbmgr->SetMigrationCost(end_lb_time - start_lb_time);

    lbdone = 0;
    future_migrates_expected = -1;
    future_migrates_completed = 0;


    DEBUGF(("[%d] Migration Complete\n", CkMyPe()));
    // switch to the next load balancer in the list
    // subtle: called from Migrated() may result in Migrated() called in next LB
    if (!(_lb_args.metaLbOn() && _lb_args.metaLbModelDir() != nullptr))
      lbmgr->nextLoadbalancer(seqno);
    // Release the local barrier after the switch: the barrier can fire inside
    // this call (on a PE without elements that a kick has reached), and its
    // InvokeLB goes to the balancer that is current then.
    LDOMHandle h;
    h.id.id.idx = 0;
    lbmgr->DoneRegisteringObjects(h);
  }
#endif
}

// Remove edges from commData in LDStats which contains deleted elements
void CentralLB::removeCommDataOfDeletedObjs(LDStats* stats) {
  stats->makeCommHash();

  int n_comm = 0;
  for (auto& cdata : stats->commData) {
    switch (cdata.receiver.get_type()) {
      case LD_PROC_MSG:
        break;
      case LD_OBJ_MSG:  {
        if (!cdata.from_proc()) {
          int sidx = stats->getSendHash(cdata);
          int ridx = stats->getRecvHash(cdata);
          if (sidx == -1 || ridx == -1) continue;
        }
        break;
      }
      case LD_OBJLIST_MSG:  {
        if (!cdata.from_proc() && stats->getSendHash(cdata) == -1) continue;
        int nobjs;
        LDObjKey *objs = cdata.receiver.get_destObjs(nobjs);
        for (int id=0; id<nobjs; id++) {
          int idx = stats->getHash(objs[id]);
          if (idx == -1)
          {
            objs[id] = objs[nobjs-1];
            id--;
            nobjs--;
          }
        }
        if(nobjs == 0) continue;
        cdata.receiver.dest.destObjs.len = nobjs;
        break;
      }
    }

    stats->commData[n_comm] = cdata;
    n_comm++;
  }

  stats->commData.resize(n_comm);
}

void CentralLB::preprocess(LDStats* stats)
{
  if (_lb_args.ignoreBgLoad())
    stats->clearBgLoad();

  // Call the predictor for the future
  if (_lb_predict) FuturePredictor(statsData);
}

void CentralLB::printStrategyStats(LBMigrateMsg *msg) {
#if CMK_LBDB_ON
  envelope *env = UsrToEnv(msg);

  double strat_end_time = CkWallTimer();
  double lbdbMemsize = LBManager::Object()->useMem()/1000;
  CkPrintf("CharmLB> %s: PE [%d] Memory: LBManager: %d KB CentralLB: %d KB\n",
        lbname, CkMyPe(), (int)lbdbMemsize, (int)(useMem()/1000));
  CkPrintf("CharmLB> %s: PE [%d] #Objects migrating: %d, LBMigrateMsg size: %.2f MB\n", lbname, CkMyPe(), msg->n_moves, env->getTotalsize()/1024.0/1024.0);
  CkPrintf("CharmLB> %s: PE [%d] strategy finished at %f duration %f s\n",
      lbname, CkMyPe(), strat_end_time, strat_end_time-strat_start_time);
#endif
}

// default load balancing strategy
LBMigrateMsg* CentralLB::Strategy(LDStats* stats)
{
#if CMK_LBDB_ON
  strat_start_time = CkWallTimer();
  strategyCompute(stats);
  return strategyFinish(stats);
#else
  return NULL;
#endif
}

// On the helper thread this runs off any PE: CkMyPe() reads 0 there, so the
// prints below keyed on the decision PE still appear when that PE is 0.
void CentralLB::strategyCompute(LDStats* stats)
{
#if CMK_LBDB_ON
  if (_lb_args.debug() && (CkMyPe() == cur_ld_balancer))
    CkPrintf("CharmLB> %s: PE [%d] strategy starting at %f\n", lbname, cur_ld_balancer, strat_start_time);

  work(stats);

#if CMK_GPU
  // Memory contract: every strategy's output passes through the verifier,
  // memory-aware or not. Moves that would overfill a device are refused (the
  // object stays where it is, which is always feasible). MetisLB plans with
  // the same capacities as a constraint, so only what its tolerance leaves
  // over is refused.
  {
    std::vector<ContractVerifier::Move> cvMoves;
    for (int i = 0; i < (int)stats->objData.size(); i++) {
      if (!stats->objData[i].migratable) continue;
      if (stats->to_proc[i] == stats->from_proc[i]) continue;
      ContractVerifier::Move m;
      m.obj = i;
      m.fromPe = stats->from_proc[i];
      m.toPe = &stats->to_proc[i];
      cvMoves.push_back(m);
    }
    ContractVerifier::verifyAndRepair(stats, cvMoves, 0.95, nullptr);
  }
#endif

  if ((_lb_args.debug()>2) && (CkMyPe() == cur_ld_balancer))  {
    CkPrintf("CharmLB> Obj Map:\n");
    for (const auto& val : stats->to_proc) CkPrintf("%d ", val);
    CkPrintf("\n");
  }
#endif
}

LBMigrateMsg* CentralLB::strategyFinish(LDStats* stats)
{
#if CMK_LBDB_ON
  if (concurrent) return NULL;  // migrate msg will only be created on PE with best solution

  LBMigrateMsg *msg = createMigrateMsg(stats);

	/* Extra feature for MetaBalancer
  if (_lb_args.metaLbOn()) {
    int clients = CkNumPes();
    LBInfo info(clients);
    getPredictedLoadWithMsg(stats, clients, msg, info, 0);
    LBRealType mLoad, mCpuLoad, totalLoad, totalLoadWComm;
    info.getSummary(mLoad, mCpuLoad, totalLoad);
    lbmgr->UpdateDataAfterLB(mLoad, mCpuLoad, totalLoad/clients);
  }
	*/

  double strat_end_time = CkWallTimer();
  lbmgr->SetStrategyCost(strat_end_time - strat_start_time);

  if (_lb_args.debug() && (CkMyPe() == cur_ld_balancer)) {
    printStrategyStats(msg);
  }
  return msg;
#else
  return NULL;
#endif
}
/*
void CentralLB::changeFreq(int r)
{
	CkAbort("ERROR: changeFreq in CentralLB should never be called!\n");
}
*/
void CentralLB::changeFreq(int nFreq)
{
#ifdef TEMP_LDB
        //CkPrintf("PROC#%d in changeFreq numProcs=%d\n",CkMyPe(),nFreq);
//  for(int i=0;i<numProcs;i++)
  {
//        if(procFreq[i]!=procFreqNew[i])
        {
              char newfreq[10];
              snprintf(newfreq,sizeof(newfreq),"%d",nFreq);
              cpufreq_sysfs_write(newfreq,CkMyPe()%physicalCoresPerNode);//i%physicalCoresPerNode);
//            CkPrintf("PROC#%d freq changing from %d to %d temp=%f\n",i,procFreq[i],procFreqNew[i],procTemp[i]);
        }
  }
#else
	CmiAbort("You should never call CentralLB::changeFreq without using the flag TEMP_LDB\n");
#endif

}

void CentralLB::work(LDStats* stats)
{
  // does nothing but print the database
  stats->print();
}

// generate migrate message from stats->from_proc and to_proc
LBMigrateMsg * CentralLB::createMigrateMsg(LDStats* stats)
{
  int i;
  std::vector<MigrateInfo*> migrateInfo;
  for (i=0; i<stats->objData.size(); i++) {
    LDObjData &objData = stats->objData[i];
    int frompe = stats->from_proc[i];
    int tope = stats->to_proc[i];
    if (frompe != tope) {
      //      CkPrintf("[%d] Obj %d migrating from %d to %d\n",
      //         CkMyPe(),obj,pe,dest);
      MigrateInfo *migrateMe = new MigrateInfo;
      migrateMe->obj = objData.handle;
      migrateMe->from_pe = frompe;
      migrateMe->to_pe = tope;
      migrateMe->async_arrival = objData.asyncArrival;
      migrateInfo.push_back(migrateMe);
    }
  }

  int migrate_count=migrateInfo.size();
  LBMigrateMsg* msg = new(migrate_count,CkNumPes(),CkNumPes(),0) LBMigrateMsg;
  msg->n_moves = migrate_count;
  for(i=0; i < migrate_count; i++) {
    MigrateInfo* item = (MigrateInfo*) migrateInfo[i];
    msg->moves[i] = *item;
    delete item;
    migrateInfo[i] = 0;
  }
  return msg;
}

void CentralLB::simulationWrite() {
  if(step() == LBSimulation::dumpStep)
  {
    // here we are supposed to dump the database
    int dumpFileSize = strlen(LBSimulation::dumpFile) + 4;
    char *dumpFileName = (char *)malloc(dumpFileSize);
    while (snprintf(dumpFileName, dumpFileSize, "%s.%d", LBSimulation::dumpFile, LBSimulation::dumpStep) >= dumpFileSize) {
      free(dumpFileName);
      dumpFileSize+=3;
      dumpFileName = (char *)malloc(dumpFileSize);
    }
    writeStatsMsgs(dumpFileName);
    free(dumpFileName);
    CmiPrintf("LBDump: Dumped the load balancing data at step %d.\n",LBSimulation::dumpStep);
    ++LBSimulation::dumpStep;
    --LBSimulation::dumpStepSize;
    if (LBSimulation::dumpStepSize <= 0) { // prevent stupid step sizes
      CmiPrintf("Charm++> Exiting...\n");
      CkExit();
    }
    return;
  }
}

void CentralLB::simulationRead() {
  if (concurrent) CkAbort("Error: LB simulation not supported in concurrent mode");
  LBSimulation *simResults = NULL, *realResults;
  LBMigrateMsg *voidMessage = new (0,0,0,0) LBMigrateMsg();
  voidMessage->n_moves=0;
  for ( ;LBSimulation::simStepSize > 0; --LBSimulation::simStepSize, ++LBSimulation::simStep) {
    // here we are supposed to read the data from the dump database
    int simFileSize = strlen(LBSimulation::dumpFile) + 4;
    char *simFileName = (char *)malloc(simFileSize);
    while (snprintf(simFileName, simFileSize, "%s.%d", LBSimulation::dumpFile, LBSimulation::simStep) >= simFileSize) {
      free(simFileName);
      simFileSize+=3;
      simFileName = (char *)malloc(simFileSize);
    }
    readStatsMsgs(simFileName);

    // allocate simResults (only the first step)
    if (simResults == NULL) {
      simResults = new LBSimulation(LBSimulation::simProcs);
      realResults = new LBSimulation(LBSimulation::simProcs);
    }
    else {
      // should be the same number of procs of the original simulation!
      if (!LBSimulation::procsChanged) {
	// it means we have a previous step, so in simResults there is data.
	// we can now print the real effects of the load balancer during the simulation
	// or print the difference between the predicted data and the real one.
	realResults->reset();
	// reset to_proc of statsData to be equal to from_proc
        statsData->to_proc = statsData->from_proc;
	findSimResults(statsData, LBSimulation::simProcs, voidMessage, realResults);
	simResults->PrintDifferences(realResults,statsData);
      }
      simResults->reset();
    }

    // now pass it to the strategy routine
    double startT = CkWallTimer();
    preprocess(statsData);
    CmiPrintf("%s> Strategy starts ... \n", lbname);
    LBMigrateMsg* migrateMsg = Strategy(statsData);
    CmiPrintf("%s> Strategy took %fs memory usage: CentralLB: %d KB.\n",
               lbname, CkWallTimer()-startT, (int)(useMem()/1000));

    // now calculate the results of the load balancing simulation
    findSimResults(statsData, LBSimulation::simProcs, migrateMsg, simResults);

    // now we have the simulation data, so print it and loop
    CmiPrintf("Charm++> LBSim: Simulation of load balancing step %d done.\n",LBSimulation::simStep);
    // **CWL** Officially recording my disdain here for using ints for bool
    if (LBSimulation::showDecisionsOnly) {
      simResults->PrintDecisions(migrateMsg, simFileName, 
				 LBSimulation::simProcs);
    } else {
      simResults->PrintSimulationResults();
    }

    free(simFileName);
    delete migrateMsg;
    CmiPrintf("Charm++> LBSim: Passing to the next step\n");
  }
  // deallocate simResults
  delete simResults;
  CmiPrintf("Charm++> Exiting...\n");
  CkExit();
}

// Which device fields this build's statistics carry, as a dump of format 4
// records it: 0 none, a build without a GPU; 2 a GPU build's, the device
// memory with ProcStats::gpu_ipc_dests. 1 was a GPU layout without
// gpu_ipc_dests, which no build reads.
#if CMK_GPU
static const int kLBDumpGpuLayout = 2;
#else
static const int kLBDumpGpuLayout = 0;
#endif

static const char* lbDumpLayoutName(int layout)
{
  switch (layout)
  {
    case 0: return "a build without a GPU";
    case 1: return "a GPU build of an earlier layout, without gpu_ipc_dests";
    case 2: return "a GPU build";
    default: return "an unknown layout";
  }
}

void CentralLB::readStatsMsgs(const char* filename) 
{
#if CMK_LBDB_ON
  int i;
  FILE *f = fopen(filename, "r");
  if (f==NULL) {
    CkAbort("Fatal Error> Cannot open LB Dump file %s!\n", filename);
  }

  // at this stage, we need to rebuild the statsMsgList and
  // statsDataList structures. For that first deallocate the
  // old structures
  if (statsMsgsList) {
    for(i = 0; i < stats_msg_count; i++)
      delete statsMsgsList[i];
    delete[] statsMsgsList;
    statsMsgsList=0;
  }

  PUP::fromDisk pd(f);
  PUP::machineInfo machInfo;

  pd((char *)&machInfo, sizeof(machInfo));	// read machine info
  PUP::xlater p(machInfo, pd);

  if (_lb_args.lbversion() > 1) {
    p|_lb_args.lbversion();		// write version number
    CkPrintf("LB> File version detected: %d\n", _lb_args.lbversion());
    // Not an assertion: a production build compiles those out, and a dump from
    // a newer format would then be misread without a word.
    if (_lb_args.lbversion() > LB_FORMAT_VERSION)
      CkAbort("LB> %s is LB format %d; this build reads formats up to %d\n",
              filename, _lb_args.lbversion(), LB_FORMAT_VERSION);
  }
  // A GPU build's statistics carry device fields a build without a GPU does
  // not have; from format 4 on the dump says which kind wrote it.
  if (_lb_args.lbversion() > 3) {
    int gpuLayout = 0;
    p|gpuLayout;
    if (gpuLayout != kLBDumpGpuLayout)
      CkAbort("LB> %s was written by %s; this build is %s\n", filename,
              lbDumpLayoutName(gpuLayout), lbDumpLayoutName(kLBDumpGpuLayout));
  }
  p|stats_msg_count;

  CmiPrintf("readStatsMsgs for %d pes starts ... \n", stats_msg_count);
  if (LBSimulation::simProcs == 0) LBSimulation::simProcs = stats_msg_count;
  if (LBSimulation::simProcs != stats_msg_count) LBSimulation::procsChanged = true;

  // LBSimulation::simProcs must be set
  statsData->pup(p);

  CmiPrintf("Simulation for %d pes \n", LBSimulation::simProcs);
  CmiPrintf("n_obj: %zu n_migratable: %d \n", statsData->objData.size(), statsData->n_migrateobjs);

  // file f is closed in the destructor of PUP::fromDisk
  CmiPrintf("ReadStatsMsg from %s completed\n", filename);
#endif
}

void CentralLB::writeStatsMsgs(const char* filename) 
{
#if CMK_LBDB_ON
  FILE *f = fopen(filename, "w");
  if (f==NULL) {
    CkAbort("Fatal Error> writeStatsMsgs failed to open the output file %s!\n", filename);
  }

  const PUP::machineInfo &machInfo = PUP::machineInfo::current();
  PUP::toDisk p(f);
  p((char *)&machInfo, sizeof(machInfo));	// machine info

  p|_lb_args.lbversion();		// write version number
  if (_lb_args.lbversion() > 3) {
    int gpuLayout = kLBDumpGpuLayout;
    p|gpuLayout;
  }
  p|stats_msg_count;
  statsData->pup(p);

  fclose(f);

  CmiPrintf("WriteStatsMsgs to %s succeed!\n", filename);
#endif
}

// calculate the predicted wallclock/cpu load for every processors
// considering communication overhead if considerComm is true
void getPredictedLoadWithMsg(BaseLB::LDStats* stats, int count, 
                      LBMigrateMsg *msg, LBInfo &info, 
		      int considerComm)
{
#if CMK_LBDB_ON
	stats->makeCommHash();

 	// update to_proc according to migration msgs
	for(int i = 0; i < msg->n_moves; i++) {
	  MigrateInfo &mInfo = msg->moves[i];
	  int idx = stats->getHash(mInfo.obj.objID(), mInfo.obj.omID());
	  CmiAssert(idx != -1);
          stats->to_proc[idx] = mInfo.to_pe;
	}

	info.getInfo(stats, count, considerComm);
#endif
}


void CentralLB::findSimResults(LDStats* stats, int count, LBMigrateMsg* msg, LBSimulation* simResults)
{
    CkAssert(simResults != NULL && count == simResults->numPes);
    // estimate the new loads of the processors. As a first approximation, this is the
    // sum of the cpu times of the objects on that processor
    double startT = CkWallTimer();
    getPredictedLoadWithMsg(stats, count, msg, simResults->lbinfo, 1);
    CmiPrintf("getPredictedLoad finished in %fs\n", CkWallTimer()-startT);
}

void CentralLB::pup(PUP::er &p) { 
  if (p.isUnpacking())  {
    initLB(CkLBOptions(seqno)); 
  }
  p|reduction_started;
  int has_statsMsg=0;
  if (p.isPacking()) has_statsMsg = (statsMsg!=NULL);
  p|has_statsMsg;
  if (has_statsMsg) {
    if (p.isUnpacking())
      statsMsg = new CLBStatsMsg;
    statsMsg->pup(p);
  }
  p | use_thread;
}

int CentralLB::useMem() { 
  return sizeof(CentralLB) + statsData->useMem() + 
         CkNumPes() * sizeof(CLBStatsMsg *);
}


/**
  CLBStatsMsg is not a real message now.
  CLBStatsMsg is used for all processors to fill in their local load and comm
  statistics and send to processor 0
*/

CLBStatsMsg::CLBStatsMsg(int osz, int csz) {
  objData.resize(osz);
  commData.resize(csz);
}

CLBStatsMsg::~CLBStatsMsg() {
}

void CLBStatsMsg::pup(PUP::er &p) {
  p|from_pe;
  p|pe_speed;
#if CMK_GPU
  p|gpu_device_id;
  p|gpu_total_sms;
  p|gpu_mem_remaining;
  p|gpu_comm_free;
  p|gpu_ipc_slots;
  p|gpu_ipc_dests;
#endif
  p|total_walltime;
  p|idletime;
#if defined(TEMP_LDB)
	p|pe_temp;
#endif

  p|bg_walltime;
#if CMK_LB_CPUTIMER
  p|total_cputime;
  p|bg_cputime;
#endif
  p|objData;
  p|commData;

  p|avail_vector;
  if (from_pe == 0) {
    p|rescale_seq;
    p|rescale_kind;
  }
}

// CkMarshalledCLBStatsMessage is used in the marshalled parameter in
// the entry function, it is just used to use to pup.
// I don't use CLBStatsMsg directly as marshalled parameter because
// I want the data pointer stored and not to be freed by the Charm++.
void CkMarshalledCLBStatsMessage::free() { 
  int count = msgs.size();
  for  (int i=0; i<count; i++) {
    delete msgs[i];
    msgs[i] = NULL;
  }
  msgs.clear();
}

void CkMarshalledCLBStatsMessage::add(CkMarshalledCLBStatsMessage &&m)
{
  int count = m.getCount();
  for (int i=0; i<count; i++) add(m.getMessage(i));
}

void CkMarshalledCLBStatsMessage::pup(PUP::er &p)
{
  int count = msgs.size();
  p|count;
  for (int i=0; i<count; i++) {
    CLBStatsMsg *msg;
    if (p.isUnpacking()) msg = new CLBStatsMsg;
    else { 
      msg = msgs[i]; CmiAssert(msg!=NULL);
    }
    msg->pup(p);
    if (p.isUnpacking()) add(msg);
  }
}

SpanningTree::SpanningTree()
{
	double sq = sqrt(CkNumPes()*4.0-3.0) - 1; // 1 + arity + arity*arity = CkNumPes()
	arity = (int)ceil(sq/2);
	calcParent(CkMyPe());
	calcNumChildren(CkMyPe());
}

void SpanningTree::calcParent(int n)
{
	parent=-1;
	if(n != 0  && arity > 0)
		parent = (n-1)/arity;
}

void SpanningTree::calcNumChildren(int n)
{
	numChildren = 0;
	if (arity == 0) return;
	int fullNode=(CkNumPes()-1-arity)/arity;
	if(n <= fullNode)
		numChildren = arity;
	if(n == fullNode+1)
		numChildren = CkNumPes()-1-(fullNode+1)*arity;
	if(n > fullNode+1)
		numChildren = 0;
}

#include "CentralLB.def.h"
 
/*@}*/
