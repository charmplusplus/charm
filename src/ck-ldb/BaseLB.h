/**
 \defgroup CkLdb  Charm++ Load Balancing Framework 
*/
/*@{*/

#ifndef BASELB_H
#define BASELB_H

#include "LBManager.h"

#define PER_MESSAGE_SEND_OVERHEAD_DEFAULT   3.5e-5
#define PER_BYTE_SEND_OVERHEAD_DEFAULT      8.5e-9
#define PER_MESSAGE_RECV_OVERHEAD  	    0.0
#define PER_BYTE_RECV_OVERHEAD      	    0.0

/// Base class for all LB strategies.
/**
  BaseLB is the base class for all LB strategy class.
  it does some tracking about how many lb strategies are created.
  it also defines some common functions.
*/
class BaseLB: public CBase_BaseLB
{
protected:
  int  seqno;
  const char *lbname;
  LBManager *lbmgr;
  int  startLbFnHdl;
private:
  void initLB(const CkLBOptions &);
public:
  struct ProcStats {		// per processor data
    int n_objs;			// number of objects on the processor
    double pe_speed;		// processor frequency
#if defined(TEMP_LDB)
	float pe_temp;
#endif

    /// total time (total_walltime) = idletime + overhead (bg_walltime)
    ///                             + object load (obj_walltime)
    /// walltime and cputime may be different on shared compute nodes
    /// it is advisable to use walltime in most cases
    double total_walltime;
    /// time for which the processor is sitting idle
    double idletime;
    /// bg_walltime called background load (overhead in ckgraph.h) is a
    /// derived quantity: total_walltime - idletime - object load (obj_walltime)
    double bg_walltime;
#if CMK_LB_CPUTIMER
    double total_cputime;
    double bg_cputime;
#endif
    // double utilization;
    int pe;			// processor id
    bool available;
#if CMK_GPU
    // Device memory as the memory contract reads it (hapiLBDeviceMemory):
    // free device bytes; under +gpushm the free bytes of this process's
    // communication buffer on the device, the IPC event slots a batch may
    // use from this PE (both 0 without +gpushm), and the processes on this
    // host whose moves from here go through that buffer (empty without
    // +gpushm).
    size_t gpu_mem_remaining;
    size_t gpu_comm_free;
    int gpu_ipc_slots;
    std::vector<int> gpu_ipc_dests;
#endif
    /// GPU this PE is mapped to, as hapiMyDeviceKey() names it, so that the
    /// same device is one value across every process that shares it. -1 when
    /// this PE has no GPU, and on every PE of a build without one, so a
    /// strategy that groups PEs by device sees one group; there, under
    /// +LBTestDevices k, the PE's group of k (CentralLB), which a GPU build
    /// ignores. PEs with equal values form the GPU group a GPU-aware strategy
    /// balances across.
    uint64_t gpu_device_id;
    /// SM count of that GPU, 0 if it could not be queried.
    int gpu_total_sms;
    ProcStats(): n_objs(0), pe_speed(1), total_walltime(0.0), idletime(0.0),
#if CMK_LB_CPUTIMER
		 total_cputime(0.0), bg_cputime(0.0),
#endif
#if CMK_GPU
		 gpu_mem_remaining(0), gpu_comm_free(0), gpu_ipc_slots(0),
#endif
		 gpu_device_id((uint64_t)-1), gpu_total_sms(0),
	   	 bg_walltime(0.0), pe(-1), available(true) {}
    inline void clearBgLoad() {
      idletime = bg_walltime = 
#if CMK_LB_CPUTIMER
      bg_cputime = 
#endif
      0.0;
    }
    inline void pup(PUP::er &p) {
      p|total_walltime;
      p|idletime;
      p|bg_walltime;
#if CMK_LB_CPUTIMER
      p|total_cputime;
      p|bg_cputime;
#endif
      p|pe_speed;
      if (_lb_args.lbversion() < 1 && p.isUnpacking()) {
         double dummy;  p|dummy;    // for old format with utilization
      }
      p|available; p|n_objs;
      if (_lb_args.lbversion()>=2) p|pe;
#if CMK_GPU
      p|gpu_device_id;
      p|gpu_total_sms;
      // Format 4 adds the device memory the contract reads.
      if (_lb_args.lbversion() > 3) {
        p|gpu_mem_remaining; p|gpu_comm_free; p|gpu_ipc_slots; p|gpu_ipc_dests;
      }
#endif
    }
  };

  /** Passed to the virtual functions Strategy(...) and work(...) */
  struct LDStats {
    std::vector<ProcStats> procs;		// processor statistics

    int n_migrateobjs;		// total number of migratable objects
    std::vector<LDObjData> objData;	// LDObjData and LDCommData defined in lbdb.h
    std::vector<int> from_proc;	// current pe an object is on
    std::vector<int> to_proc;		// new pe you want the object to be on

    std::vector<LDCommData> commData;	// communication data - edge list representation
				// of the communication between objects

    std::vector<int> objHash;		// this a map from the hash for the 4 integer
				// LDObjId to the index in the vector "objData"
    int  hashSize;

    int complete_flag;		// if this ocg is complete, eg in HybridLB,
    // this LDStats may not be complete

    int is_prev_lb_refine;
    double after_lb_max;
    double after_lb_avg;

    size_t nprocs() const { return procs.size(); }
    void setNprocs(size_t count) { procs.resize(count); }
    LDStats(int npes = CkNumPes(), int complete_flag = 1);

    void assign(int oid, int pe) { CmiAssert(procs[pe].available); to_proc[oid] = pe; }
    /// build hash table
    void makeCommHash();
    void deleteCommHash();
    /// given an LDObjKey, returns the index in the objData vector
    /// this index changes every time one does load balancing even within a run
    int getHash(const LDObjKey &);
    int getHash(const CmiUInt8 &oid, const LDOMid &mid);
    int getSendHash(LDCommData &cData);
    int getRecvHash(LDCommData &cData);
    void clearCommHash();
    void clear() {
      n_migrateobjs = 0;
      objData.clear();
      commData.clear();
      from_proc.clear();
      to_proc.clear();
      deleteCommHash();
    }
    void clearBgLoad() {
      for (auto& proc : procs) proc.clearBgLoad();
    }
    void computeNonlocalComm(int &nmsgs, int &nbytes);
    double computeAverageLoad();
    void normalize_speed();
    void print();
    // edit functions
    void removeObject(int obj);
    void pup(PUP::er &p);
    int useMem();
  };

  BaseLB(const CkLBOptions &opt)  { initLB(opt); }
  BaseLB(CkMigrateMessage *m):CBase_BaseLB(m) {
    lbmgr = CProxy_LBManager(_lbmgr).ckLocalBranch();
  }
  virtual ~BaseLB() {}

  inline const char *lbName() { return lbname; }
  inline int step() { return lbmgr->step(); }
  virtual void turnOff();
  virtual void turnOn();
  virtual int  useMem()  { return 0; }
  virtual void pup(PUP::er &p);
  virtual void flushStates();
  // The number of PEs changed between two steps (doc/internals/rescale.md):
  // forget what is sized by it.
  virtual void rescaleReset() {}
  // This PE joined while the others wait at the end of a step.
  virtual void rescaleJoined() {}
//  virtual void AtSync(void) {  CmiAbort("AtSync not implemented"); } // Everything is at the PE barrier
  virtual void InvokeLB(void) { CmiAbort("InvokeLB not implemented"); }
  virtual void Migrated(int waitBarrier=1) { CmiAbort("Migrated not implemented"); }
  // A move this balancer ordered will not be made: the element was destroyed
  // first, moved elsewhere (migrateMe) before it, or, under +gpupool, found no
  // device memory for its staging copy at its safe point. The destination
  // counts it as the arrival, of the kind waitBarrier gives (MissMigrate calls
  // Migrated there), so the step ends without it. A move in DistBaseLB's move
  // ledger is retired there instead and does not come here
  // (CkLocRec::dropOrderedMove). HybridBaseLB overrides this with an abort.
  virtual void MoveDropped(int toPe, int waitBarrier)
  {
    thisProxy[toPe].MissMigrate(waitBarrier);
  }
  void MissMigrate(int waitBarrier) { Migrated(waitBarrier); }
  // Arrivals this PE still waits for before its share of the step ends, for
  // the stall report (LBManager::arrivalWaitBegin).
  virtual int outstandingArrivals() const { return 0; }
  // +LBDebug: the time from decisionTime to now and the step's migrations, on
  // the PE that decided (doc/internals/async-lb.md, "Decision to landing").
  void printDecisionToLanding(int step, double decisionTime, int migrations);

  CkGroupID getGroupID() {return thisgroup;}
};

/// migration decision for an obj.
struct MigrateInfo {  
    int index;   // object index in objData array
    LDObjHandle obj;
    int from_pe;
    int to_pe;
    int async_arrival;	    // if an object is available for immediate migrate
    MigrateInfo():  async_arrival(0) {
    }

    void pup(PUP::er &p) {
      p | index;
      p | obj;
      p | from_pe;
      p | to_pe;
      p | async_arrival;
    }
};

struct MigrateDecision {
  LDObjIndex dbIndex;
  // The object's id, checked against the one in dbIndex when the move is made:
  // the slot of an object destroyed since the statistics can hold another one.
  CmiUInt8 objId;
  int fromPe;
  int toPe;
  // Whether the balancer holds its migration barrier for this arrival. The
  // destination counts the two kinds separately, so a decision message that
  // leaves it out cannot tell the destination what to expect.
  bool asyncArrival;

  MigrateDecision &operator=(const MigrateInfo &mInfo) {
    dbIndex = mInfo.obj.handle;
    objId = mInfo.obj.id;
    fromPe = mInfo.from_pe;
    toPe = mInfo.to_pe;
    asyncArrival = mInfo.async_arrival;

    return *this;
  }

};

// A centralized decision scattered down a tree of PEs (+LBPeerDecision): each
// PE receives only the moves it is the source of, and its own arrival counts.
class LBScatterMsg : public CMessage_LBScatterMsg {
public:
  int numMigrates;
  int firstPeInSpan;
  int lastPeInSpan;
  // Batched migration execution (the memory contract's I-batch): which batch
  // of the step's decision this message carries, out of how many, and the PE
  // that holds the batches still to run.
  int lb_batch;
  int lb_nbatches;
  int lb_batch_pe;
  int rescale_seq;   // the rescale request the step carries, or 0 (LBManager::setStepRescale)
  int rescale_kind = 0;  // LBManager::rescaleKindForStep
  // The decision's availability vector has CkNumPes() entries, or none when it
  // equals the previous decision's.
  int avail_len;
  // Arrivals the balancer holds its barrier for, and arrivals it does not,
  // per PE in the span.
  int *numMigratesPerPe;
  int *numFutureMigratesPerPe;
  char *avail_vector;
  MigrateDecision *moves;  // last: shrinkUsersize trims it

  LBScatterMsg(int firstPe, int lastPe) {
    numMigrates = 0;
    firstPeInSpan = firstPe;
    lastPeInSpan = lastPe;
    lb_batch = 0;
    lb_nbatches = 1;
    lb_batch_pe = 0;
    rescale_seq = 0;
    avail_len = 0;
  }
};



/**
  message contains the migration decision from LB strategies.
*/
class LBMigrateMsg : public CMessage_LBMigrateMsg {
public:
  int level;			// which level in hierarchy, used in hybridLB

  int n_moves;			// number of moves
  MigrateInfo* moves;

  char * avail_vector;		// processor bit vector

  double * expectedLoad;	// expected load for future

  // Batched migration execution (the memory contract's I-batch): which batch
  // of the step's decision this message carries, out of how many, and the PE
  // that holds the batches still to run.
  int lb_batch;
  int lb_nbatches;
  int lb_batch_pe;
  int rescale_seq;   // the rescale request the step carries, or 0 (LBManager::setStepRescale)
  int rescale_kind = 0;  // LBManager::rescaleKindForStep

public:
  LBMigrateMsg(): level(0), n_moves(0), lb_batch(0), lb_nbatches(1),
                  lb_batch_pe(0), rescale_seq(0) {}
  void pup(PUP::er &p) {
    int i;
    p | level;
    p | n_moves;
    p | lb_batch;
    p | lb_nbatches;
    p | lb_batch_pe;
    // Warning: it relies on the fact that the message has been allocated already
    // with the correct number of moves!
    int numPes = CkNumPes();
    p | numPes;
    CkAssert(numPes == CkNumPes());
    for (i=0; i<n_moves; ++i) p | moves[i];
    p(avail_vector, numPes);
    for (i=0; i<numPes; ++i) p | expectedLoad[i];
  }
};

struct VectorMigrateInfo {  
    int from_pe;
    int to_pe;
    double load;
    int async_arrival;	    // if an object is available for immediate migrate
    VectorMigrateInfo():  async_arrival(0) {}
};

class LBVectorMigrateMsg : public CMessage_LBVectorMigrateMsg {
public:
  int level;			// which level in hierarchy, used in hybridLB

  int n_moves;			// number of moves
  VectorMigrateInfo* moves;

public:
  LBVectorMigrateMsg(): level(0), n_moves(0) {}
};

// Deprecated, left around to support external custom load balancers
// Internal load balancers should define lbinit directly and use LBRegisterBalancer<T>
//
// For a FooLB, the following macro defines these functions for each LB:
// CreateFooLB():        create BOC and register with LBManager with a
//                       sequence ticket,
// AllocateFooLB():      allocate the class instead of a BOC
// static void lbinit(): an init call for charm module registration
#if CMK_LBDB_ON

#  define CreateLBFunc_Def(x, str)                                                       \
    CMK_DEPRECATED_MSG("Use LBRegisterBalancer() instead of CreateLBFunc_Def()")         \
    void Create##x(const CkLBOptions& opts) { CProxy_##x::ckNew(opts); }                 \
    CMK_DEPRECATED_MSG("Use LBRegisterBalancer() instead of CreateLBFunc_Def()")         \
    BaseLB* Allocate##x(void) { return new x(static_cast<CkMigrateMessage*>(nullptr)); } \
    CMK_DEPRECATED_MSG("Use LBRegisterBalancer() instead of CreateLBFunc_Def()")         \
    static void lbinit(void) { LBRegisterBalancer(#x, Create##x, Allocate##x, str); }

#else /* CMK_LBDB_ON */

#  define CreateLBFunc_Def(x, str)                \
    void Create##x(void) {}                       \
    BaseLB* Allocate##x(void) { return nullptr; } \
    static void lbinit(void) {}

#endif /* CMK_LBDB_ON */

#endif

/*@}*/
