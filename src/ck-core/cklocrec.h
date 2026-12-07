#ifndef CK_LOC_REC_H
#define CK_LOC_REC_H

class CkArray;//Array manager
class CkLocMgr;//Location manager
class CkMigratable;//Migratable object
class envelope;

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
  bool *deletedMarker; /// Set this if we're deleted during processing
  bool running; /// True when inside a startTiming/stopTiming pair
#if CMK_LBDB_ON
  bool  asyncMigrate;  /// if readyMove is inited
  bool  readyMigrate;    /// status whether it is ready to migrate
  bool  lbOrderedMigrate; /// the pending departure was ordered by the load balancer
  bool  enable_measure;
  int  nextPe;              /// next migration dest processor
  CkSyncBarrier* syncBarrier;
  LBManager *lbmgr;
  MetaBalancer *the_metalb;
  LDObjHandle ldHandle;
#endif

public:

  //Creation and Destruction:
  CkLocRec(CkLocMgr *mgr,bool fromMigration,bool ignoreArrival, const CkArrayIndex &idx_, CmiUInt8 id);
  void migrateMe(int toPe); //Leave this processor
  void destroy(void); //User called destructor
  ~CkLocRec();

#if CMK_CUDA || CMK_HIP
  // Device-channel work that keeps this element in place (ckdevicechannel.C):
  // its puts whose sources the runtime has not finished reading, reads into
  // its receive buffers, and closings of its channels that their senders have
  // not acknowledged. CkLocMgr::emigrate defers a move while it is nonzero
  // (pendingMigrateTo) and the move is driven again when it returns to zero.
  int outstandingChannelWork = 0;
  int pendingMigrateTo = -1;
  void noteChannelWorkPosted() { outstandingChannelWork++; }
  void noteChannelWorkDone();
#endif
  // The deferred move, from the scheduler: taken now if the element may
  // migrate, else left for its next safe point, as recvMigrate does.
  void resumeDeferredMigration(int toPe);

  // Zerocopy Post API transfers into this record's elements that have started
  // and whose regular entry method has not run. A move decided while any is
  // outstanding is held: postMoveTo is its destination, and it is made when
  // the count reaches zero. See doc/internals/zerocopy-post-migration.md.
  int postTransfers = 0;
  int postMoveTo = -1;
  bool postKickPosted = false;
  // The broadcasts among them, as (array group index, broadcast epoch). A
  // point-to-point transfer is marked on its message (envelope::isPostCounted).
  std::vector<std::pair<int, int>> postBcasts;
  bool postMoveHeld() const { return postMoveTo != -1; }
  void notePostP2PStarted(envelope* env);
  // Counts the broadcast once per record, however often it is called.
  void notePostBcastStarted(int arrayGroup, int epoch);
  // The regular entry method of the transfer that delivered env is about to run.
  void notePostTransferDone(envelope* env);

  /** Invoke the given entry method on this element.
   *   Returns false if the element died during the receive.
   *   If doFree is true, the message is freed after send;
   *    if false, the message can be reused.
   */
  bool invokeEntry(CkMigratable *obj,void *msg,int idx,bool doFree);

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
  // A move a balancer ordered, joined with waitForMigration, that is still
  // waiting for this element's device-channel work or Post API transfers
  // (CkLocMgr::emigrate).
  bool orderedMoveWaiting() const
  {
#if CMK_CUDA || CMK_HIP
    const bool channelWait = pendingMigrateTo != -1;
#else
    const bool channelWait = false;
#endif
    return (channelWait || postMoveTo != -1) && lbOrderedTo >= 0 && !lbOrderedAsync;
  }
  void ReadyMigrate(bool ready) { readyMigrate = ready; } ///called from user
  bool isReadyMigrate()	{ return readyMigrate; }
  bool checkBufferedMigration();	// check and execute pending migration
  int   MigrateToPe();
  inline void setMeasure(bool status) { enable_measure = status; }
  inline bool isMeasured() const { return enable_measure; }
#else
  void AsyncMigrate(bool use){};
#endif
};

#endif // CK_LOC_REC_H

