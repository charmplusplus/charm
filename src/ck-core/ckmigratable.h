#ifndef CKMIGRATABLE_H
#define CKMIGRATABLE_H

class CkMigratable : public Chare {
protected:
private:
  int thisChareType;//My chare type
  // MetaBalancer's sample count. On the wall-time path: this element's AtSync
  // calls since its last step, minus one (-1 before the first); pupped on
  // migration, so an element keeps its count on its new PE
  // (doc/internals/async-lb.md, "MetaBalancer: where an element starts").
  int atsync_iteration;
  // Wall-time MetaBalancer, set on a migration arrival: metaLBArrivalEpoch is
  // the resume epoch it arrived in (its samples of indices the PE closed
  // without it are dropped in that epoch); metaLBAhead, that it arrived from a
  // PE that had resumed a step this PE has not, so it is credited here at
  // this PE's resume of that step. Neither is pupped.
  int metaLBArrivalEpoch;
  bool metaLBAhead;
  bool metaLBAheadStopped;  // stopped while ahead, at the credit's limit; pupped
  double prev_load;
  // The load UserSetLBLoad set (setObjTime) for an element with
  // usesAutoMeasure false, until the PE's statistics read it (lbStepLoad).
  double modelLoad = 0.0;
  enum state : uint8_t {
    OFF,
    ON,
    PAUSE,
    DECIDED,
    LOAD_BALANCE
  } local_state;
  bool can_reset;
  // This element's ResumeFromSync calls now running (ckResumeFromSync); one can
  // nest in another when, with no balancer, a step finishes inside it.
  // ~CkMigratable refuses the element's removal while it is above 0 (M129).
  // Not pupped: the element cannot move while it is above 0.
  int resumeFromSyncDepth = 0;
  friend void ckResumeFromSync(CkMigratable* el);
  // +LBAsync state. lbStepPending is set when AtSyncStart joins a step and
  // cleared when that step resumes clients here; waitParked records that
  // AtSyncWait found the step still running and stopped the element. lbWaitEpoch
  // is the LBManager resume epoch the element is waiting past, set at the join
  // to the larger of its PE's resume epoch and lbResumedEpoch; it lets an
  // element migrated by the very step it waits on notice, on arrival, that its
  // destination has already resumed. All three are pupped across migration.
  bool lbStepPending;
  // The step was joined with a blocking AtSync (waitForMigration): read by
  // CkLocMgr::migratesAtSyncStep, before the step migrates the element.
  bool lbJoinWaited;
  bool waitParked;
  int lbWaitEpoch;
  // The resume epoch at which this element's last step ended (it was handed
  // back, or AtSyncWait was left to), its PE's resume epoch when it was
  // created, or -1 when restored from a checkpoint. Pupped across migration: an
  // element handed back on one PE and moved, by a move it made at its own safe
  // point, to a PE still in the same step must not be resumed for it again
  // there (ResumeFromSyncHelper).
  int lbResumedEpoch;
  // This element's measurement window is closed: from its join until the
  // step is handed back to it, its work is not billed to it (LBObj::
  // setJoinedStep, hapiCuptiObjectJoinedStep). Pupped across migration, since
  // the destination's database starts the element with its window open.
  bool lbMeasurementClosed;
  void lbSetMeasurementClosed(bool closed);
  // MetaBalancer's GPU trigger (+MetaLBGpuTrigger). lbStepSeen is the
  // sequence number of the last step this element joined; AtSyncStart compares
  // it with CkpvAccess(_lbStepRequested), which is the whole cost of a call
  // with no step to join. lbIterNo counts this element's AtSyncStart calls:
  // the application makes them on a fixed cadence, so every element's k-th
  // call is the same iteration, and the step is agreed as a value of this
  // counter. lbStepBlocked: AtSyncStart stopped the element at the tentative
  // floor while the count was being agreed; released by recvLBPeriod, which
  // joins it with lbStepBlockedWait, the waitForMigration of that AtSyncStart.
  // All are pupped.
  int lbStepSeen;
  int lbIterNo;
  bool lbStepBlocked;
  int lbStepBlockedWait;
  // This PE's resume came while the element's zero-copy pup data was still
  // arriving: the arrival hands the step back (resumeIfParked). Not pupped: a
  // migration while it is set aborts (cell M124 zcPupWindow).
  bool resumeParked;
protected:
  bool usesAtSync;//You must set this in the constructor to use AtSync().
  bool usesAutoMeasure; //You must set this to use auto lb instrumentation.
  bool barrierRegistered;//True iff barrier handle below is set

private: //Load balancer state:
  LDBarrierClient ldBarrierHandle;//Transient (not migrated)
  LDBarrierReceiver ldBarrierRecvHandle;//Transient (not migrated)
public:
  CkArrayIndex thisIndexMax;

private:
  void commonInit(void);
public:
  CkMigratable(void);
  CkMigratable(CkMigrateMessage *m);
  virtual ~CkMigratable();
  virtual void pup(PUP::er &p);
  virtual void CkAddThreadListeners(CthThread tid, void *msg);

  virtual int ckGetChareType(void) const;// {return thisChareType;}
  const CkArrayIndex &ckGetArrayIndex(void) const {return myRec->getIndex();}
  CmiUInt8 ckGetID(void) const { return myRec->getID(); }

#if CMK_LBDB_ON  //For load balancing:
  inline LBManager *getLBMgr(void) const {return myRec->getLBMgr();}
  inline MetaBalancer *getMetaBalancer(void) const {return myRec->getMetaBalancer();}
#endif

  //Initiate a migration to the given processor
  inline void ckMigrate(int toPe) {myRec->migrateMe(toPe);}
  
  /// Called by the system just before and after migration to another processor:  
  virtual void ckAboutToMigrate(void); /*default is empty*/
  virtual void ckJustMigrated(void); /*default is empty*/

  /// Not hooks: the location manager calls the first two just before
  /// ckAboutToMigrate and ckJustMigrated, and ckMissedBroadcasts just after
  /// ckJustMigrated, so overrides of the hooks need not call the base class.
  /// ArrayElement tells the array's listeners; the broadcaster's delivery of
  /// the broadcasts the element missed is the last.
  virtual void ckListenersLeaving(void) {}
  virtual void ckListenersArrived(void) {}
  virtual void ckMissedBroadcasts(void) {}

  void recvLBPeriod(void *data);
  void metaLBCallLB();
  void clearMetaLBData(void);
#if CMK_LBDB_ON
private:
  void metaLBJoinOnUnpack(bool migrated);
public:
#endif

  //used for out-of-core emulation
  virtual void ckJustRestored(void); /*default is empty*/

  /// Delete this object
  virtual void ckDestroy(void);

  /// Execute the given entry method.  Returns false if the element 
  /// deleted itself or migrated away during execution.
  // TODO: Why does this have a different signature than other invoke calls?
  inline bool ckInvokeEntry(int epIdx,void *msg,bool doFree) 
	  {return myRec->invokeEntry(this,msg,epIdx,doFree);}

protected:
  /// MetaBalancer's sample count of this element (see atsync_iteration).
  int metaLBSampleCount() const { return atsync_iteration; }

  /// A more verbose form of abort
  CMK_NORETURN
#if defined __GNUC__ || defined __clang__
  __attribute__ ((format (printf, 2, 3)))
#endif
  virtual void CkAbort(const char *format, ...) const;

public:
  virtual void ResumeFromSync(void);
  virtual void UserSetLBLoad(void);  /// user define this when setLBLoad is true
  /// The load a balancer uses for this element at a step, in seconds, from
  /// its measured load for the step (for usesAutoMeasure false, the value
  /// UserSetLBLoad set). Called once per step on its PE when the PE's
  /// statistics are read. Default: as is.
  virtual double predictLBLoad(double measuredLoad);
  void setObjTime(double cputime);
  double getObjTime();
  void setObjGPUTime(double cputime);
  double getObjGPUTime();
#if CMK_LB_USER_DATA
  void *getObjUserData(int idx);
#endif

#if CMK_LBDB_ON  //For load balancing:
  // AtSyncStart() followed by AtSyncWait(): the element stops until the step
  // is over. Unlike AtSyncStart, AtSync may be called again before the step's
  // resume -- the element joins the next step too and is resumed once per step.
  void AtSync(int waitForMigration=1);

  // The first half of AtSync. It joins the load balancing step when one is due
  // and reports what it did:
  //   Continue -- no step at this call; carry on iterating.
  //   Started  -- this call joined the step.
  //   Blocked  -- MetaBalancer has not yet settled when this element joins.
  //               It is stopped: do not iterate, do not call AtSyncStart
  //               again. It is resumed through ResumeFromSync, or joined for
  //               you, once that is decided.
  // Without +LBAsync a joined element waits for ResumeFromSync, as under
  // AtSync. With +LBAsync it returns to its caller and keeps running while the
  // strategy and the migrations proceed; AtSyncWait() is where it finds out
  // the step is over. A step must be waited out before the next AtSyncStart:
  // calling it with the previous step still in flight aborts.
  enum class AtSyncStatus { Continue, Started, Blocked };
  AtSyncStatus AtSyncStart(int waitForMigration=1);

  // The second half. If the step this element joined is still in flight, it
  // stops the element until the step is over -- under +LBAsync, until every
  // migration the step planned, on every PE, has completed -- and the element
  // is then handed back through ResumeFromSync(). If no step was joined, or the
  // step is already over, it calls ResumeFromSync() inline. Either way the
  // element is resumed exactly once per AtSyncStart(), so an application
  // written to the split pattern runs correctly with or without +LBAsync.
  void AtSyncWait();

  // MetaBalancer's sampling hook under +MetaLBGpuTrigger: folds this element's
  // load into the PE's sample stream, from which PE 0 decides when the device
  // loads are imbalanced enough to balance. Not part of joining a step; a
  // no-op without MetaBalancer.
  void AtSyncSample();

  // True when the next AtSyncStart() will actually join a step, or will stop
  // (Blocked) at one whose iteration is still being agreed -- from there the
  // runtime can join the element without returning to it -- so an application
  // can do its pre-migration work -- draining device streams, say -- only on
  // the iterations where that work is needed.
  bool AtSyncPending() const;

  // True while this element owes AtSyncWait() to a step it has already joined,
  // including a step it was joined into by the runtime after AtSyncStart
  // returned Blocked: the application cannot see that join itself.
  bool AtSyncStepInFlight() const { return lbStepPending; }
  // That step was joined with a blocking AtSync (CkLocMgr::migratesAtSyncStep).
  bool AtSyncStepJoinWaited() const { return lbJoinWaited; }
  // The balancer's last order to migrate this element (CkLocRec::recvMigrate,
  // CkLocMgr::noteLBOrder): whether it had joined the step then (AtSync() or
  // AtSync(0); -1: no order yet). Read at the departure (cell M122,
  // CkPersistentDeparts); a new order replaces it.
  int8_t lbOrderJoined = -1;

  // This element is in a load balancing step, or stopped waiting for one to
  // be agreed: state a disk checkpoint does not save, so one waits until no
  // element anywhere holds it (CkStartCheckpoint).
  bool lbStepHeld() const { return lbStepPending || lbStepBlocked; }

  // Release an element that stopped in AtSyncWait() and was then migrated by
  // the step it was waiting on, arriving after its destination had already
  // resumed. Called from the migration arrival paths in CkLocMgr.
  void lbCheckWaitRelease();

  int MigrateToPe()  { return myRec->MigrateToPe(); }

private:
  void ResumeFromSyncHelper();
  void resumeIfParked();
  AtSyncStatus lbStart(int waitForMigration, bool split);
  void lbJoinStep(int waitForMigration);
  void recordLBSizes();
  void sampleMetaLBLoad();
  // The element's part of its location's load in the PE's statistics
  // (CkLocMgr::staticStepLoad); data is the load, a double.
  void lbStepLoad(void* data);
  friend class CkLocMgr;
public:

  void ReadyMigrate(bool ready);
  void ckFinishConstruction(int epoch = -1);
  void setMigratable(int migratable);
  void setPupSize(size_t obj_pup_size);
  void setGPUPupSize(size_t obj_gpu_pup_size);
#else
  void AtSync(int waitForMigration=1) { ResumeFromSync();}
  enum class AtSyncStatus { Continue, Started, Blocked };
  AtSyncStatus AtSyncStart(int waitForMigration=1) { return AtSyncStatus::Continue; }
  void AtSyncWait() { ResumeFromSync(); }
  void AtSyncSample() { }
  bool AtSyncPending() const { return false; }
  bool AtSyncStepInFlight() const { return false; }
  bool lbStepHeld() const { return false; }
  void lbCheckWaitRelease() { }
  void setMigratable(int migratable)  { }
  void setPupSize(size_t obj_pup_size) { }
  void setGPUPupSize(size_t obj_gpu_pup_size) { }
public:
  void ckFinishConstruction(int epoch = -1) { }
#endif

#if CMK_OUT_OF_CORE
private:
  friend class CkLocMgr;
  friend int CkArrayPrefetch_msg2ObjId(void *msg);
  friend void CkArrayPrefetch_writeToSwap(FILE *swapfile,void *objptr);
  friend void CkArrayPrefetch_readFromSwap(FILE *swapfile,void *objptr);
  int prefetchObjID; //From CooRegisterObject
  bool isInCore; //If true, the object is present in memory
#endif
};

#endif // CKMIGRATABLE_H
