#ifndef CK_LOC_REC_H
#define CK_LOC_REC_H

class CkArray;//Array manager
class CkLocMgr;//Location manager
class CkMigratable;//Migratable object
struct CkPersistentObj;//ckpersistent-impl.h
class LBManager;

// A held arrival taken from its location record (CkLocRec::takeHeldArrival):
// what the balancer and the move ledger are told once the persistent family's
// acknowledgements have come, whether or not the element or its location
// record still exists then.
struct CkHeldArrival {
  LBManager *lbmgr = nullptr;
  int locMgr = -1;  // the location manager's group, for the ledger
  CmiUInt8 id = 0;
  int ledgerSrcPe = -1, ledgerStep = -1;
  int waiting = 0;  // records still waiting for acknowledgements (ckpersistent.C)
  void report();
};

// The users of migration holds (CkLocRec::noteMigrationHold), named by the
// warning about a migration that waits for them too long.
enum class CkMigrationHoldKind : unsigned char {
  DeviceChannel = 1,  // ckdevicechannel.C: puts, reads, closings and resolve requests in flight
  RegionWork = 2,     // ckpersistent.C: region and counter work at a step, or
                      // outside one under +region_messages
  PostTransfer = 4,   // ckrdma.C: a zero-copy post message's transfer
};
// This PE's records with migration holds, read by the rescale point.
long CkMigrationHeldRecords();
// The array elements (records) on this PE, those with an ordered move that has
// not left (CkLocRec::orderedMoveBuffered) left out and counted in *buffered;
// the first is named in b as "Cell(3) of array 5 on PE 2, which is not
// migratable" (or "which the load balancer did not move"). Read at a rescale
// request's step.
long CkLocalElements(char *b, size_t n, long *buffered);
// The singleton chares on this PE, and those elsewhere whose ids it made (cksingleton.C).
long CkLocalSingletons();
// This PE's reports of migrations held too long, in a line of their own or
// in the summary line (tests).
long CkMigrationHoldWarnings();
// ckrdma.C: the entry methods of the zero-copy post transfers that hold rec,
// as "Elem::recv, ..." in b; returns how many.
int CkPostHoldEntries(const CkLocRec *rec, char *b, size_t n);
void CkMigrationHoldInit(char **argv);

/**
 * A CkLocRec is our local representation of an array element.
 * The location manager's main hashtable maps array indices to
 * CkLocRec *'s.
 */
class CkLocRec {
private:
  CkLocMgr *myLocMgr;
  CkArrayIndex idx;/// Element's array index
  CmiUInt8 id;
  CmiUInt8 life; /// CkLocEntry::life of the element held here
  // One per invokeEntry call in progress on this record, on that call's stack:
  // what was deleted during the call.
  struct InvokeFrame {
    CkMigratable *obj;
    bool recDeleted = false, objDeleted = false;
    InvokeFrame *next;
  };
  InvokeFrame *frames = nullptr;
  bool running; /// True when inside a startTiming/stopTiming pair
#if CMK_LBDB_ON
  bool  asyncMigrate;  /// if readyMove is inited
  bool  readyMigrate;    /// status whether it is ready to migrate
  bool  lbOrderedMigrate; /// the pending departure was ordered by the load balancer
  int  nextPe;              /// next migration dest processor
  CkSyncBarrier* syncBarrier;
  LBManager *lbmgr;
  MetaBalancer *the_metalb;
  LDObjHandle ldHandle;
#endif

public:
  bool demandCreated = false;  // its creation was a demand creation the home approved

  //Creation and Destruction:
  CkLocRec(CkLocMgr *mgr,bool fromMigration,bool ignoreArrival, const CkArrayIndex &idx_, CmiUInt8 id);
  void migrateMe(int toPe); //Leave this processor
  void destroy(void); //User called destructor
  ~CkLocRec();

  // The element's regions, counters and targets (ckpersistent.C), or null.
  CkPersistentObj *persistent = nullptr;

  // Migration holds: work that keeps this element in place, such as a
  // CkChannel's puts whose sources the runtime has not finished reading,
  // reads into its receive buffers, closings of its channels that their
  // senders have not acknowledged, and a sender's resolve requests not yet
  // answered (ckdevicechannel.C). CkLocMgr::emigrate
  // defers a migration while migrationHolds is nonzero (pendingMigrateTo),
  // and the migration is driven again when it returns to zero.
  // The one-byte fields are grouped after the ints, so they share one slot.
  int migrationHolds = 0;
  int pendingMigrateTo = -1;
  // The request the queued resume message takes (_migrateResumeHandler), valid
  // while resumePosted is set; a later request replaces it.
  int resumeTo = -1;
  unsigned char holdKinds = 0;  // CkMigrationHoldKind bits raised since migrationHolds last rose from 0
  bool resumePosted = false;  // the resume message is on its way (noteMigrationRelease)
  // The migration emigrate is making leaves from the element's own safe point:
  // its ReadyMigrate(true) let a migration parked in nextPe go
  // (checkBufferedMigration), or such a migration that holds deferred resumes
  // (resumeDeferredMigration). Set just before emigrate, which reads and clears
  // it (cell M122).
  bool departsAtSafePoint = false;
  // The migration holds deferred (pendingMigrateTo, then resumeTo) had left from
  // the element's safe point; a request that replaces it clears it.
  bool deferredAtSafePoint = false;
  // An arrival the balancer has not been told of yet: an owner of regions and
  // counters whose origins have not all acknowledged their access updates
  // (CkPersistentArrived), and the move ledger's source and step to ack then.
  bool arrivalReportHeld = false;
  int heldLedgerSrcPe = -1, heldLedgerStep = -1;
  void reportHeldArrival();
  // The held arrival, which this record no longer reports, or null.
  CkHeldArrival *takeHeldArrival();
  void noteMigrationHold(CkMigrationHoldKind kind);
  // sets pendingMigrateTo, counted for a disk checkpoint; atSafePoint: the
  // migration left from the element's safe point (deferredAtSafePoint)
  void deferMigration(int toPe, bool atSafePoint = false);
  // A later request replaces a pending one: one waiting for migration holds
  // (pendingMigrateTo) or one whose resume message is queued (resumeTo).
  void replacePendingMigration(int toPe);
  // A request for this PE (CkLocMgr::emigrate): it replaces a pending request,
  // which then resumes as a stay, and a move left for the safe point.
  void requestStay();
  void noteMigrationRelease();
  // The deferred migration, from the scheduler: taken now if the element may
  // migrate, else left for its next safe point, as recvMigrate does.
  void resumeDeferredMigration(int toPe);

#if CMK_GPU
  // The serialized device size the load balancer last recorded for this
  // element (setGPUPupSize): what a move of it will stage.
  size_t lbGpuPupSize = 0;
  // Under +gpupool, the payload block a move the balancer ordered owes the
  // device pool until emigrate packs it: counted in the floor of owed packs
  // of its device (pendingPackDevice), which the migration admission check
  // keeps free.
  size_t pendingPackBytes = 0;
  int pendingPackDevice = 0;
#endif

  /** Invoke the given entry method on this element.
   *   Returns false if the element died during the receive.
   *   If doFree is true, the message is freed after send;
   *    if false, the message can be reused.
   */
  bool invokeEntry(CkMigratable *obj,void *msg,int idx,bool doFree);
  /// From ~CkMigratable: tells the invokeEntry calls in progress on el
  void noteElementDeleted(CkMigratable *el);

#if CMK_LBDB_ON  //For load balancing:
  /// Control the load balancer:
  void startTiming(int ignore_running=0);
  void stopTiming(int ignore_running=0);
  void setObjTime(double cputime);
  double getObjTime();
  void setObjGPUTime(double gputime);
  double getObjGPUTime();
  void *getObjUserData(int idx);
#else
  inline void startTiming(int ignore_running=0) {  }
  inline void stopTiming(int ignore_running=0) { }
#endif
  inline const CkArrayIndex &getIndex(void) const {return idx;}
  inline CmiUInt8 getID() const { return id; }
  inline CmiUInt8 getLife() const { return life; }
  inline void setLife(CmiUInt8 l) { life = l; }
  inline CkLocMgr *getLocMgr() const {return myLocMgr; }

#if CMK_LBDB_ON
public:
  inline CkSyncBarrier* getSyncBarrier() const { return syncBarrier; }
  inline LBManager *getLBMgr(void) const {return lbmgr;}
  inline MetaBalancer *getMetaBalancer(void) const {return the_metalb;}
  inline const LDObjHandle& getLdHandle() const{ return ldHandle; }
  static void staticMigrate(LDObjHandle h, int dest);
  static void staticMetaLBResumeWaitingChares(LDObjHandle h, int lb_ideal_period);
  static void staticMetaLBCallLBOnChares(LDObjHandle h);
  void recvMigrate(int dest);
  void setMigratable(int migratable);	/// set migratable
  void setPupSize(size_t obj_pup_size);
  void setGPUPupSize(size_t obj_gpu_pup_size);
  void AsyncMigrate(bool use);
  bool isAsyncMigrate()   { return asyncMigrate; }
  bool isLBOrderedMigrate() { return lbOrderedMigrate; }
  // A move recvMigrate posted to this PE's queue under +LBAsync, from the
  // scheduler: taken now if the element may migrate, else left for its next
  // safe point.
  void takeDeferredMove(int toPe);
  // Step of the balancer's move ledger this element's pending move is recorded
  // in, or -1. Set in recvMigrate while a step is recording its moves; consumed
  // by emigrate, which stamps the migration message so the destination knows
  // whom to ack once the element registers there. Survives any deferral in
  // between; never pupped (the message carries it instead).
  int lbLedgerStep = -1;
  // The destination of the move a balancer ordered for this element and the
  // kind of arrival it counts it as (AtSync(0): one it does not hold its
  // migration barrier for), from recvMigrate until emigrate takes the move.
  // The kind is the one the element joined the ordering step with: by the time
  // a buffered or posted move runs, the element may have joined a later step
  // with a different waitForMigration. If the element is destroyed while the
  // move is still to be made, the balancer is told (LBManager::OrderedMoveDropped)
  // so that the destination stops waiting for it.
  int lbOrderedTo = -1;
  bool lbOrderedAsync = false;
  int lbOrderedBy = -1;  // the ordering balancer's index in LBManager
  // The ordered move will not be made and the element stays here: the balancer
  // is told as for an element destroyed first.
  void dropOrderedMove(const char* why);
#if CMK_GPU
  // Set by checkBufferedMigration: the move emigrate is making is a balancer's
  // move buffered until the element's safe point, which it drops if the device
  // has no room for its staging copy.
  bool lbMoveAtSafePoint = false;
#endif
  // A move a balancer ordered, joined with waitForMigration, that is still
  // waiting for this element's migration holds (CkLocMgr::emigrate), or for
  // the resume message their release posted.
  bool orderedMoveWaiting() const
  {
    return (pendingMigrateTo != -1 || resumePosted) && lbOrderedTo >= 0 && !lbOrderedAsync;
  }
#if CMK_LBDB_ON
  // A move a balancer ordered that has not left: buffered until ReadyMigrate(true)
  // (recvMigrate), or its holds released and its resume message posted.
  bool orderedMoveBuffered() const
  {
    return (nextPe != -1 || resumePosted) && lbOrderedTo >= 0;
  }
#endif
  void ReadyMigrate(bool ready) { readyMigrate = ready; } ///called from user
  bool isReadyMigrate()	{ return readyMigrate; }
  int bufferedMoveTo() const { return nextPe; }  // a move left for the next safe point, or -1
  bool checkBufferedMigration();	// check and execute pending migration
  int   MigrateToPe();
#else
  void AsyncMigrate(bool use){};
#endif
};

#endif // CK_LOC_REC_H

