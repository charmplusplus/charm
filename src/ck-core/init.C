/**
\addtogroup CkInit
\brief Controls the Charm++ startup process.

This file runs the entire Charm++ startup process.

The process begins with every processor finishing the 
Converse startup process and calling _initCharm.
This routine runs almost the entire Charm++ setup process.
It begins by setting up various Cpvs and subsystems.

The rank 0 processor of each node then does
the Charm++ registration, by calling the various _register
routines.  

Now processor 0:
<ol>
<li>Creates each mainchare, by allocating the chares
 and calling their constructors with argc/argv.
 This typically results in a number of chare/group creations.
<li>Sends off all readonly data to the other processors.
</ol>
After _initCharm, processor 0 immediately begins work.

The other processors, however, must wait until they recieve 
the readonly data and all group creations.  They do this by 
setting the _charmHandlerIdx to a special "_bufferHandler"
which simply saves all normal messages into a special queue.  

As the startup data (readonlies and group creations) streams
into _initHandler, it counts messages until it is fully 
initialized, then calls _initDone to clean out the queues 
and resume normal operation.  

Upon resume of normal operation, the user code is guaranteed that
all readonlies (both data and messages) have been set consistently
on all processors, and that the constructors for all nodegroups
and groups allocated from a mainchare have been called.

It is not guaranteed the order in which (node)groups allocated
outside of a mainchare are constructed, nor that the construction
will happen before other messages have been delivered by the scheduler.

Even though not exposed to the final users, the creation order of
groups and nodegroups allocated in mainchares is deterministic and
respects the following points:
<ul>
<li>On all processors, there is no guarantee of the order of creation
between (node)groups allocated from different mainchares;
<li>On processor zero, within a mainchare, all (node)groups are created
in the order specified by the source code (strictly), including array
allocation of initial elements;
<li>On processors other than zero, within a mainchare, the order
specified by the source code is maintained between different nodegroups
and between different groups;
<li>On processors other than zero, the ordering between groups and
nodegroups is NOT maintained, as all nodegroups are created before any
group is created.
</ul>

This process should not have race conditions, but it can
never be excluded...
*/
/*@{*/

#include "ckcheckpoint.h"
#include "ck.h"
#include "ckrescale.h"
#include "trace.h"
#include "ckrdma.h"
#include "CkCheckpoint.decl.h"
#include "ckmulticast.h"
#include <sstream>
#include <limits.h>
#include "spanningTree.h"
#include "CkSyncBarrier.decl.h"
#include "converse.h"
#include "conv-ccs.h"
#if CMK_CHARM4PY
#include "TreeLB.h"
#endif

#define CMK_GPU_COMM 1
#if CMK_CUDA || CMK_HIP
#include "hapi_impl.h"
#include "ckrdmadevice.h"

extern void (*hapiInvokeCallback)(void*, void*);
extern void CUDACallbackManager(void*, void*);

extern void (*hapiQdCreate)(int);
extern void (*hapiQdProcess)(int);
extern void QdCreate(int);
extern void QdProcess(int);
#endif

#if CMK_CHARM4PY && CMK_TRACE_ENABLED
extern void _registerTraceProjections();
extern void _registerTraceSummary();
extern void _createTraceprojections(char **argv);
extern void _createTracesummary(char **argv);

void _createTraces(char **argv) { (void)argv;
_createTraceprojections(argv);
_createTracesummary(argv);
}

#elif CMK_CHARM4PY
void _createTraces(char **argv){};
#endif

void CkRestartMain(const char* dirname, CkArgMsg* args);

#define  DEBUGF(x)     //CmiPrintf x;

#define CMK_WITH_WARNINGS 0

#include "TopoManager.h"

UChar _defaultQueueing = CK_QUEUEING_FIFO;

UInt  _printCS = 0;
UInt  _printSS = 0;

/**
 * This value has the number of total initialization message a processor awaits.
 * It is received on nodes other than zero together with the ROData message.
 * Even though it is shared by all processors it is ok: it doesn't matter when and
 * by who it is set, provided that it becomes equal to the number of awaited messages
 * (which is always at least one ---the readonly data message).
 */
UInt  _numExpectInitMsgs = 0;
/**
 * This number is used only by processor zero to count how many messages it will
 * send out for the initialization process. After the readonly data message is sent
 * (containing this counter), its value becomes irrelevant.
 */
UInt  _numInitMsgs = 0;
/**
 * Count the number of nodegroups that have been created in mainchares.
 * Since the nodegroup creation is executed by a single processor in a
 * given node, this value must be seen by all processors in a node.
 */
CksvDeclare(UInt,_numInitNodeMsgs);

#if CMK_SMP
std::atomic<UInt> numZerocopyROops = {0};
#else
UInt  numZerocopyROops = 0;
#endif
UInt  curROIndex = 0;
bool usedCMAForROBcastTransfer = false;
NcpyROBcastAckInfo *roBcastAckInfo;
int   _roRdmaDoneHandlerIdx;
CksvDeclare(int,  _numPendingRORdmaTransfers);

int   _infoIdx;
int   _charmHandlerIdx;
int   _initHandlerIdx;
int   _roRestartHandlerIdx;
int   _shrinkExpandRestartHandlerIdx;
int   _bocHandlerIdx;
int   _qdHandlerIdx;
int   _qdCommHandlerIdx;
int   _triggerHandlerIdx;

bool  _mainDone = false;
CksvDeclare(bool, _triggersSent);

CkOutStream ckout;
CkErrStream ckerr;
CkInStream  ckin;

CkpvDeclare(void*,       _currentChare);
CkpvDeclare(int,         _currentChareType);
CkpvDeclare(CkGroupID,   _currentGroup);
CkpvDeclare(void*,       _currentNodeGroupObj);
CkpvDeclare(CkGroupID,   _currentGroupRednMgr);
CkpvDeclare(GroupTable*, _groupTable);
CkpvDeclare(GroupIDTable*, _groupIDTable);
CkpvDeclare(CmiImmediateLockType, _groupTableImmLock);
CkpvDeclare(UInt, _numGroups);

CkpvDeclare(ReqTagPostMap, ncpyPostedReqMap);
CkpvDeclare(ReqTagBufferMap, ncpyPostedBufferMap);
CkpvDeclare(CkCoreState *, _coreState);

CksvDeclare(UInt, _numNodeGroups);
CksvDeclare(GroupTable*, _nodeGroupTable);
CksvDeclare(GroupIDTable, _nodeGroupIDTable);
CksvDeclare(CmiImmediateLockType, _nodeGroupTableImmLock);
CksvDeclare(CmiNodeLock, _nodeLock);
CksvDeclare(CmiNodeLock, _nodeZCPendingLock);

CksvDeclare(ReqTagPostMap, ncpyPostedReqNodeMap);
CksvDeclare(ReqTagBufferMap, ncpyPostedBufferNodeMap);
CksvDeclare(CmiNodeLock, _nodeZCPostReqLock);
CksvDeclare(CmiNodeLock, _nodeZCBufferReqLock);

CksvStaticDeclare(PtrVec*,_nodeBocInitVec);
CkpvDeclare(int, _charmEpoch);

CkpvDeclare(bool, _destroyingNodeGroup);

CksvDeclare(ObjNumRdmaOpsMap, pendingZCOps);
CkpvDeclare(Stats*, _myStats);
CkpvDeclare(MsgPool*, _msgPool);

CkpvDeclare(_CkOutStream*, _ckout);
CkpvDeclare(_CkErrStream*, _ckerr);

CkpvStaticDeclare(int,  _numInitsRecd);
CkpvStaticDeclare(bool,  _initdone);
CkpvStaticDeclare(PtrQ*, _buffQ);
CkpvStaticDeclare(PtrVec*, _bocInitVec);

//for interoperability
extern int userDrivenMode;
extern void _libExitHandler(envelope *env);
extern int _libExitHandlerIdx;
CpvCExtern(int,interopExitFlag);
void StopInteropScheduler();

#if CMK_SHRINK_EXPAND
//for shrink expand cleanup
int _ROGroupRestartHandlerIdx;
const char* _shrinkexpand_basedir;
// Non-static so machine layers and ConverseCommonInit can short-circuit
// expensive one-time init (timer calibration, isomalloc address scan) on a
// shrink/expand survivor restart, where the process is the same and those
// answers haven't changed.
bool _reuseRegistrationStateOnRestart = false;
#endif

int    _exitHandlerIdx;

#if CMK_WITH_STATS
static Stats** _allStats = 0;
#endif
static bool   _exitStarted = false;
static int _exitcode;

static InitCallTable _initCallTable;

#if CMK_WITH_STATS
#define _STATS_ON(x) (x) = 1
#else
#define _STATS_ON(x) \
          if (CkMyPe()==0) CmiPrintf("stats unavailable in optimized version. ignoring...\n");
#endif

// fault tolerance
typedef void (*CkFtFn)(const char *, CkArgMsg *);
static CkFtFn  faultFunc = NULL;
static char* _restartDir;


// flag for killing processes 
extern bool killFlag;
// file specifying the processes to be killed
extern char *killFile;
// function for reading the kill file
void readKillFile();

int _defaultObjectQ = 0;            // for obejct queue
bool _ringexit = 0;		    // for charm exit
int _ringtoken = 8;
extern int _messageBufferingThreshold;

extern bool useNodeBlkMapping;

extern int quietMode;
extern int quietModeRequested;

class CkWhenIdleRecord {
  int epIdx_;
  Chare *obj_;

 public:
  CkWhenIdleRecord(const int &epIdx, void *obj)
  : epIdx_(epIdx), obj_(static_cast<Chare *>(obj)) {}

  static void onIdle(CkWhenIdleRecord *self) {
    CkCallstackPush(self->obj_);
    ((CcdVoidFn)_entryTable[self->epIdx_]->call)(self->obj_, CmiWallTimer());
    CkCallstackPop(self->obj_);
    delete self;
  }
};

void CkCallWhenIdle(int epIdx, void *obj) {
  auto *record = new CkWhenIdleRecord(epIdx, obj);
  CcdCallOnCondition(CcdPROCESSOR_STILL_IDLE,
                    (CcdCondFn)CkWhenIdleRecord::onIdle, record);
}

// Modules are required to register command line opts they will parse. These
// options are stored in the _optSet, and then when parsing command line opts
// users will be warned about options starting with a '+' that are not in this
// table. This usually implies that they are attempting to use a Charm++ option
// without having compiled Charm++ to use the module that options belongs to.
std::set<std::string> _optSet;
void _registerCommandLineOpt(const char* opt) {
  // The command line options are only checked during init on PE0, so this makes
  // thread safety easy.
  if (CkMyPe() == 0) {
    _optSet.insert(opt);
  }
}

static inline void _parseCommandLineOpts(char **argv)
{
  if (CmiGetArgFlagDesc(argv,"+cs", "Print extensive statistics at shutdown"))
      _STATS_ON(_printCS);
  if (CmiGetArgFlagDesc(argv,"+ss", "Print summary statistics at shutdown"))
      _STATS_ON(_printSS);
  if (CmiGetArgFlagDesc(argv,"+fifo", "Default to FIFO queuing"))
      _defaultQueueing = CK_QUEUEING_FIFO;
  if (CmiGetArgFlagDesc(argv,"+lifo", "Default to LIFO queuing"))
      _defaultQueueing = CK_QUEUEING_LIFO;
  if (CmiGetArgFlagDesc(argv,"+ififo", "Default to integer-prioritized FIFO queuing"))
      _defaultQueueing = CK_QUEUEING_IFIFO;
  if (CmiGetArgFlagDesc(argv,"+ilifo", "Default to integer-prioritized LIFO queuing"))
      _defaultQueueing = CK_QUEUEING_ILIFO;
  if (CmiGetArgFlagDesc(argv,"+bfifo", "Default to bitvector-prioritized FIFO queuing"))
      _defaultQueueing = CK_QUEUEING_BFIFO;
  if (CmiGetArgFlagDesc(argv,"+blifo", "Default to bitvector-prioritized LIFO queuing"))
      _defaultQueueing = CK_QUEUEING_BLIFO;
  if (CmiGetArgFlagDesc(argv,"+objq", "Default to use object queue for every obejct"))
  {
#if CMK_OBJECT_QUEUE_AVAILABLE
      _defaultObjectQ = 1;
      if (CkMyPe()==0)
        CmiPrintf("Charm++> Create object queue for every Charm object.\n");
#else
      CmiAbort("Charm++> Object queue not enabled, recompile Charm++ with CMK_OBJECT_QUEUE_AVAILABLE defined to 1.");
#endif
  }

#if CMK_SHRINK_EXPAND
  if (!CmiGetArgStringDesc(argv, "+shrinkexpand_basedir", (char **)&_shrinkexpand_basedir,
                           "Checkpoint directory used for shrink-expand (defaults to /dev/shm)"))
# if defined __APPLE__
      _shrinkexpand_basedir = "/tmp";
# else
      _shrinkexpand_basedir = "/dev/shm";
# endif
#endif

  if(CmiGetArgString(argv,"+restart",&_restartDir))
      faultFunc = CkRestartMain;
#if __FAULT__
  if (CmiGetArgIntDesc(argv,"+restartaftercrash",&CpvAccess(_curRestartPhase),"restarting this processor after a crash")){	
# if CMK_MEM_CHECKPOINT
      faultFunc = CkMemRestart;
# endif
      if (!quietModeRequested)
        CkPrintf("CharmFT> Restarting node %d after crash...\n", CmiMyNode());
  }
  // reading the killFile
  if(CmiGetArgStringDesc(argv,"+killFile", &killFile,"Generates SIGKILL on specified processors")){
    if(faultFunc == NULL){
      //do not read the killfile if this is a restarting processor
      killFlag = true;
      if (CmiMyPe() == 0 && !quietModeRequested)
        CkPrintf("CharmFT> Using diagnostic kill file: %s\n", killFile);
    }
  }
#endif

  // shut down program in ring fashion to allow projections output w/o IO error
  if (CmiGetArgIntDesc(argv,"+ringexit",&_ringtoken, "Program exits in a ring fashion")) 
  {
    _ringexit = true;
    if (CkMyPe()==0)
      CkPrintf("Charm++> Program shutdown in token ring (%d).\n", _ringtoken);
    if (_ringtoken > CkNumPes())  _ringtoken = CkNumPes();
  }

        if (!CmiGetArgIntDesc(argv, "+messageBufferingThreshold",
                              &_messageBufferingThreshold,
                              "Message size above which the runtime will buffer messages directed at unlocated array elements")) {
          _messageBufferingThreshold = INT_MAX;
        }

	/* Anytime migration flag */
	_isAnytimeMigration = true;
	if (CmiGetArgFlagDesc(argv,"+noAnytimeMigration","The program does not require support for anytime migration")) {
	  _isAnytimeMigration = false;
	}
	
	_isNotifyChildInRed = true;
	if (CmiGetArgFlagDesc(argv,"+noNotifyChildInReduction","The program has at least one element per processor for each charm array created")) {
	  _isNotifyChildInRed = false;
	}

	if (CmiGetArgFlagDesc(argv,"+staticInsertion", "DEPRECATED")) {
		CmiPrintf("WARNING: +staticInsertion has been deprecated.\n"
		          "Static insertion is now the default behavior for arrays that are non-empty at construction.\n");
	}

        useNodeBlkMapping = false;
        if (CmiGetArgFlagDesc(argv,"+useNodeBlkMapping","Array elements are block-mapped in SMP-node level")) {
          useNodeBlkMapping = true;
        }

#if ! CMK_WITH_CONTROLPOINT
	// Display a warning if charm++ wasn't compiled with control point support but user is expecting it
	if( CmiGetArgFlag(argv,"+CPSamplePeriod") || 
	    CmiGetArgFlag(argv,"+CPSamplePeriodMs") || 
	    CmiGetArgFlag(argv,"+CPSchemeRandom") || 
	    CmiGetArgFlag(argv,"+CPExhaustiveSearch") || 
	    CmiGetArgFlag(argv,"+CPAlwaysUseDefaults") || 
	    CmiGetArgFlag(argv,"+CPSimulAnneal") || 
	    CmiGetArgFlag(argv,"+CPCriticalPathPrio") || 
	    CmiGetArgFlag(argv,"+CPBestKnown") || 
	    CmiGetArgFlag(argv,"+CPSteering") || 
	    CmiGetArgFlag(argv,"+CPMemoryAware") || 
	    CmiGetArgFlag(argv,"+CPSimplex") || 
	    CmiGetArgFlag(argv,"+CPDivideConquer") || 
	    CmiGetArgFlag(argv,"+CPLDBPeriod") || 
	    CmiGetArgFlag(argv,"+CPLDBPeriodLinear") || 
	    CmiGetArgFlag(argv,"+CPLDBPeriodQuadratic") || 
	    CmiGetArgFlag(argv,"+CPLDBPeriodOptimal") || 
	    CmiGetArgFlag(argv,"+CPDefaultValues") || 
	    CmiGetArgFlag(argv,"+CPGatherAll") || 
	    CmiGetArgFlag(argv,"+CPGatherMemoryUsage") || 
	    CmiGetArgFlag(argv,"+CPGatherUtilization") || 
	    CmiGetArgFlag(argv,"+CPSaveData") || 
	    CmiGetArgFlag(argv,"+CPNoFilterData") || 
	    CmiGetArgFlag(argv,"+CPLoadData") || 
	    CmiGetArgFlag(argv,"+CPDataFilename")    )
	  {	    
	    CkAbort("You specified a control point command line argument, but compiled charm++ without control point support.\n");
	  }
#endif
       
}

int CkRescaleBuffQLen(void)
{
  return CkpvAccess(_buffQ) ? CkpvAccess(_buffQ)->length() : -1;
}

static void _bufferHandler(void *msg)
{
  DEBUGF(("[%d] _bufferHandler called.\n", CkMyPe()));
  CkpvAccess(_buffQ)->enq(msg);
}

static void _discardHandler(envelope *env)
{
//  MESSAGE_PHASE_CHECK(env);

  DEBUGF(("[%d] _discardHandler called.\n", CkMyPe()));
#if CMK_MEM_CHECKPOINT
  //CkPrintf("[%d] _discardHandler called!\n", CkMyPe());
  if (CkInRestarting()) CpvAccess(_qd)->process();
#endif
  CmiFree(env);
}

#if CMK_SHRINK_EXPAND
/** What the exit flow does to the charm handler slots, from the moment a PE
 *  joins the exit sequence until the scheduler stops.
 *
 * On a plain exit the answer is discard: the job is over and stale messages
 * must die. A no-restart rescale is not over -- and the scheduler keeps
 * popping for the whole stats round-trip after this point, so whatever these
 * slots do is applied to every application message still queued or arriving.
 * Discarding here silently ate the last in-flight messages of a barrier-less
 * rescale (observed: ghosts lost with balanced transport counters and empty
 * queues -- they had "arrived", into the discard).
 *
 * So on the rescale path: a survivor buffers -- _buffQ lives across the
 * longjmp and _resumeBufferedCharmMessages delivers after the restore. A
 * departing PE keeps processing: its elements are already evacuated, so an
 * arriving message is a stray whose delivery forwards it to the element's
 * new host -- which is exactly what the pre-teardown flush pump needs; a
 * buffered message would exit with the process. */
extern "C" char willContinue;

#if CMK_SHRINK_EXPAND
#include <signal.h>
/** SIGUSR2: dump every charm-level structure a message could be parked in.
 *  Diagnostic for wedged rescale runs; converse's SIGUSR1 dump covers the
 *  queues below this layer. */
static void _seCharmDump(int)
{
  extern int CkRescaleBuffQLen(void);
  fprintf(stderr, "SEDUMP[%d] _buffQ=%d\n", CkMyPe(), CkRescaleBuffQLen());
  {
    QdState *qd = CpvAccess(_qd);
    fprintf(stderr, "SEDUMP[%d] qd stage=%d created=%lld processed=%lld "
            "callbacks=%d gated=%d\n", CkMyPe(), qd->getStage(),
            (long long)qd->getCreated(), (long long)qd->getProcessed(),
            qd->numCallbacks(), (int)qd->rescaleGated);
  }
  int numGroups = CkpvAccess(_groupIDTable)->size();
  for (int i = 0; i < numGroups; i++)
  {
    CkGroupID gID = (*CkpvAccess(_groupIDTable))[i];
    IrrGroup* obj = CkpvAccess(_groupTable)->find(gID).getObj();
    if (obj && obj->isLocMgr()) ((CkLocMgr*)obj)->debugDumpRescale();
    if (obj && obj->isReductionMgr()) ((CkReductionMgr*)obj)->debugDumpRescale();
  }
  fflush(stderr);
}
#endif

static void _rescaleExitRepointHandlers(void)
{
  if (get_shrinkexpand_exit()) {
    if (willContinue) {
      CkNumberHandler(_charmHandlerIdx, _bufferHandler);
      CkNumberHandler(_bocHandlerIdx, _bufferHandler);
    }
    // departing: leave the handlers live.
  } else {
    CkNumberHandler(_charmHandlerIdx, (CmiHandler)_discardHandler);
    CkNumberHandler(_bocHandlerIdx, (CmiHandler)_discardHandler);
  }
}
#endif

#if CMK_WITH_STATS
static inline void _printStats(void)
{
  DEBUGF(("[%d] _printStats\n", CkMyPe()));
  int i;
  if(_printSS || _printCS) {
    Stats *total = new Stats();
    _MEMCHECK(total);
    for(i=0;i<CkNumPes();i++)
      total->combine(_allStats[i]);
    CkPrintf("Charm Kernel Summary Statistics:\n");
    for(i=0;i<CkNumPes();i++) {
      CkPrintf("Proc %d: [%d created, %d processed]\n", i,
               _allStats[i]->getCharesCreated(),
               _allStats[i]->getCharesProcessed());
    }
    CkPrintf("Total Chares: [%d created, %d processed]\n",
             total->getCharesCreated(), total->getCharesProcessed());
  }
  if(_printCS) {
    CkPrintf("Charm Kernel Detailed Statistics (R=requested P=processed):\n\n");

    CkPrintf("         Create    Mesgs     Create    Mesgs     Create    Mesgs\n");
    CkPrintf("         Chare     for       Group     for       Nodegroup for\n");
    CkPrintf("PE   R/P Mesgs     Chares    Mesgs     Groups    Mesgs     Nodegroups\n");
    CkPrintf("---- --- --------- --------- --------- --------- --------- ----------\n");

    for(i=0;i<CkNumPes();i++) {
      CkPrintf("%4d  R  %9d %9d %9d %9d %9d %9d\n      P  %9d %9d %9d %9d %9d %9d\n",i,
               _allStats[i]->getCharesCreated(),
               _allStats[i]->getForCharesCreated(),
               _allStats[i]->getGroupsCreated(),
               _allStats[i]->getGroupMsgsCreated(),
               _allStats[i]->getNodeGroupsCreated(),
               _allStats[i]->getNodeGroupMsgsCreated(),
               _allStats[i]->getCharesProcessed(),
               _allStats[i]->getForCharesProcessed(),
               _allStats[i]->getGroupsProcessed(),
               _allStats[i]->getGroupMsgsProcessed(),
               _allStats[i]->getNodeGroupsProcessed(),
	       _allStats[i]->getNodeGroupMsgsProcessed());
    }
  }
}
#else
static inline void _printStats(void) {}
#endif

typedef struct _statsHeader
{
  int n;
} statsHeader;

static void * mergeStats(int *size, void *data, void **remote, int count)
{
  envelope *newData;
  statsHeader *dataMsg = (statsHeader*)EnvToUsr((envelope*) data), *newDataMsg;
  int nPes = dataMsg->n, currentIndex = 0;

  for (int i = 0; i < count; ++i)
  {
    nPes += ((statsHeader *)EnvToUsr((envelope *)remote[i]))->n;
  }

  newData = _allocEnv(StatMsg, sizeof(statsHeader) + sizeof(Stats)*nPes);
  *size = newData->getTotalsize();
  newDataMsg = (statsHeader *)EnvToUsr(newData);
  newDataMsg->n = nPes;

  statsHeader *current = dataMsg;
  Stats *currentStats = (Stats*)(current + 1), *destination = (Stats*)(newDataMsg + 1);
  memcpy(destination + currentIndex, currentStats, sizeof(Stats) * current->n);
  currentIndex += current->n;

  for (int i = 0; i < count; ++i)
  {
    current = ((statsHeader *)EnvToUsr((envelope *)remote[i]));
    currentStats = (Stats *)(current + 1);
    memcpy(destination + currentIndex, currentStats, sizeof(Stats) * current->n);
    currentIndex += current->n;
  }

  CmiFree(data);
  return newData;
}

static inline void _sendStats(void)
{
  DEBUGF(("[%d] _sendStats\n", CkMyPe()));
  envelope *env = _allocEnv(StatMsg, sizeof(statsHeader) + sizeof(Stats));
  statsHeader* msg = (statsHeader*)EnvToUsr(env);
  msg->n = 1;
  memcpy(msg+1, CkpvAccess(_myStats), sizeof(Stats));
  CmiSetHandler(env, _exitHandlerIdx);
  CmiReduce(env, env->getTotalsize(), mergeStats);
}

#if CMK_LOCKLESS_QUEUE
typedef struct _WarningMsg{
  int queue_overflow_count;
} WarningMsg;

/* General purpose handler for runtime warnings post-execution */
static void *mergeWarningMsg(int * size, void * data, void ** remote, int count){
  int i;

  WarningMsg *msg = (WarningMsg*)EnvToUsr((envelope*) data), *m;

  /* Reduction on warning information gained from children */
  for(i = 0; i < count; ++i)
  {
    m = (WarningMsg*)EnvToUsr((envelope*) remote[i]);
    msg->queue_overflow_count += m->queue_overflow_count;
  }

  return data;
}

/* Initializes the reduction, called on each processor */
extern CmiMemoryAtomicInt messageQueueOverflow;
static inline void _sendWarnings(void)
{
  DEBUGF(("[%d] _sendWarnings\n", CkMyPe()));

  envelope *env = _allocEnv(WarnMsg, sizeof(WarningMsg));
  WarningMsg* msg = (WarningMsg*)EnvToUsr(env);

  /* Set processor specific warning information here */
  msg->queue_overflow_count = messageQueueOverflow;

  CmiSetHandler(env, _exitHandlerIdx);
  CmiReduce(env, env->getTotalsize(), mergeWarningMsg);
}

/* Reporting warnings to the user */
static inline void ReportWarnings(WarningMsg * msg)
{
  if(msg->queue_overflow_count > 0)
  {
    CmiPrintf("WARNING: Message queues overflowed during execution, this can negatively impact performance.\n");
    CmiPrintf("\tModify the size of the message queues using: +MessageQueueNodes and +MessageQueueNodeSize\n");
  }
}
#endif /* CMK_LOCKLESS_QUEUE */


#if __FAULT__
//CpvExtern(int, CldHandlerIndex);
//void CldHandler(char *);
extern int index_skipCldHandler;
extern void _skipCldHandler(void *converseMsg);

void _discard_charm_message()
{
  CkNumberHandler(_charmHandlerIdx,_discardHandler);
//  CkNumberHandler(CpvAccess(CldHandlerIndex), _discardHandler);
  CkNumberHandler(index_skipCldHandler, _discardHandler);
}

void _resume_charm_message()
{
  CkNumberHandlerEx(_charmHandlerIdx, _processHandler, CkpvAccess(_coreState));
//  CkNumberHandler(CpvAccess(CldHandlerIndex), CldHandler);
  CkNumberHandler(index_skipCldHandler, _skipCldHandler);
}
#endif

static void _exitHandler(envelope *env)
{
  DEBUGF(("exitHandler called on %d msgtype: %d\n", CkMyPe(), env->getMsgtype()));
  switch(env->getMsgtype()) {
    case StartExitMsg: // Exit sequence trigger message
      CkAssert(CkMyPe()==0);
      if(_exitStarted) {
        CmiFree(env);
        return;
      }
      _exitStarted = true;

      // else fall through
    case ExitMsg: // Exit sequence trigger message using user registered exit function
      CkAssert(CkMyPe()==0);
      if (!_CkExitFnVec.isEmpty()) {
        CmiFree(env);
        CkExitFn fn = _CkExitFnVec.deq();
        fn();
        break;
      }

#if CMK_SHRINK_EXPAND
      _rescaleExitRepointHandlers();
#else
      CkNumberHandler(_charmHandlerIdx,_discardHandler);
      CkNumberHandler(_bocHandlerIdx, _discardHandler);
#endif
      env->setMsgtype(ReqStatMsg);
      env->setSrcPe(CkMyPe());
      // if exit in ring, instead of broadcasting, send in ring
      if (_ringexit){
	DEBUGF(("[%d] Ring Exit \n",CkMyPe()));
        const int stride = CkNumPes()/_ringtoken;
        int pe = 0;
        while (pe<CkNumPes()) {
          CmiSyncSend(pe, env->getTotalsize(), (char *)env);
          pe += stride;
        }
        CmiFree(env);
      }else{
	CmiSyncBroadcastAllAndFree(env->getTotalsize(), (char *)env);
      }
      break;
    case ReqStatMsg: // Request stats and warnings message
      DEBUGF(("ReqStatMsg on %d\n", CkMyPe()));
#if CMK_SHRINK_EXPAND
      _rescaleExitRepointHandlers();
#else
      CkNumberHandler(_charmHandlerIdx,_discardHandler);
      CkNumberHandler(_bocHandlerIdx, _discardHandler);
#endif
      {
#if CMK_WITH_STATS
         _sendStats();
#endif
#if CMK_WITH_WARNINGS
         _sendWarnings();
#endif
      _mainDone = true; // This is needed because the destructors for
                        // readonly variables will be called when the program
		        // exits. If the destructor is called while _mainDone
		        // is false, it will assume that the readonly variable was
		        // declared locally. On all processors other than 0,
		        // _mainDone is never set to true before the program exits.
#if CMK_TRACE_ENABLED
      if (_ringexit) traceClose();
#endif
    }
      if (_ringexit) {
        int stride = CkNumPes()/_ringtoken;
        int pe = CkMyPe()+1;
        if (pe < CkNumPes() && pe % stride != 0)
          CmiSyncSendAndFree(pe, env->getTotalsize(), (char *)env);
        else
          CmiFree(env);
      }
      else
        CmiFree(env);

#if CMK_CUDA || CMK_HIP
      // Clean up HAPI. Never on the no-restart rescale path: survivors keep
      // their device context and HAPI state alive across the longjmp (the GPU
      // elasticity design depends on exactly that), so tearing down the GPU
      // manager here would leave them running on freed state, and the second
      // rescale of a run then dies in glibc ("free(): invalid pointer" on
      // every survivor) when the teardown runs again on already-freed pools.
      // Doomed PEs skip the teardown too, which is harmless: they _exit
      // immediately after and the driver reclaims everything.
#if CMK_SHRINK_EXPAND
      {
        extern bool get_shrinkexpand_exit();
        if (!get_shrinkexpand_exit()) hapiExit();
      }
#else
      hapiExit();
#endif
#endif

#if CMK_SHRINK_EXPAND
      ConverseCleanup();
#endif

      //everyone exits here - there may be issues with leftover messages in the queue
#if !CMK_WITH_STATS && !CMK_WITH_WARNINGS
      DEBUGF(("[%d] Calling converse exit from ReqStatMsg \n",CkMyPe()));
      ConverseExit(_exitcode);
      if(CharmLibInterOperate)
	CpvAccess(interopExitFlag) = 1;
#endif
      break;
#if CMK_WITH_STATS
    case StatMsg: // Stats data message (in response to ReqStatMsg)
    {
      CkAssert(CkMyPe()==0);
      statsHeader* header = (statsHeader*)EnvToUsr(env);
      int n = header->n;
      Stats* currentStats = (Stats*)(header + 1);
      for (int i = 0; i < n; ++i)
      {
        _allStats[currentStats->getPe()] = currentStats;
	currentStats++;
      }
      DEBUGF(("StatMsg on %d with %d\n", CkMyPe(), n));
      _printStats();
      // broadcast to all others that they can now exit
      envelope* env = _allocEnv(StatDoneMsg);
      CmiSetHandler(env, _exitHandlerIdx);
      CmiSyncBroadcastAllAndFree(env->getTotalsize(), (char*)env);
    }
    break;

    case StatDoneMsg: // Indicates completion of stats reduction
      DEBUGF(("[%d] Calling converse exit from StatDoneMsg \n",CkMyPe()));
      ConverseExit(_exitcode);
      if (CharmLibInterOperate)
        CpvAccess(interopExitFlag) = 1;
      break;
#endif
#if CMK_WITH_WARNINGS
    case WarnMsg: // Warnings data message (in reponse to ReqStatMsg)
    {
      CkAssert(CkMyPe()==0);
      WarningMsg* msg = (WarningMsg*)EnvToUsr(env);
      ReportWarnings(msg);

      envelope* env = _allocEnv(WarnDoneMsg);
      CmiSetHandler(env, _exitHandlerIdx);
      CmiSyncBroadcastAllAndFree(env->getTotalsize(), (char*)env);
      break;
    }
    case WarnDoneMsg: // Indicates completion of warnings reduction
      DEBUGF(("[%d] Calling converse exit from WarnDoneMsg \n",CkMyPe()));
      ConverseExit(_exitcode);
      if (CharmLibInterOperate)
        CpvAccess(interopExitFlag) = 1;
      break;
#endif
    default:
      CmiAbort("Internal Error(_exitHandler): Unknown-msg-type. Contact Developers.\n");
  }
}

#if CMK_SHRINK_EXPAND
void _ROGroupRestartHandler(void * msg){
  CkResumeRestartMain((char *)msg);
}
#endif

/**
 * Create all groups in this processor (not called on processor zero).
 * Notice that only groups created in mainchares are processed here;
 * groups created later are processed as regular messages.
 */
static inline void _processBufferedBocInits(void)
{
  CkCoreState *ck = CkpvAccess(_coreState);
  CkNumberHandlerEx(_bocHandlerIdx,_processHandler, ck);
  PtrVec &inits=*CkpvAccess(_bocInitVec);
  int len = inits.size();
  for(int i=1; i<len; i++) {
    envelope *env = inits[i];
    if(env==0) {
#if CMK_SHRINK_EXPAND
      if(get_in_restart()){
        CkPrintf("_processBufferedBocInits: empty message in restart, ignoring\n");
        break;
      }
      else
        CkAbort("_processBufferedBocInits: empty message");
#else
      CkAbort("_processBufferedBocInits: empty message");
#endif
    }
    if(env->isPacked())
      CkUnpackMessage(&env);
    _processBocInitMsg(ck,env);
  }
  delete &inits;
}

/**
 * Create all nodegroups in this node (called only by rank zero, and never on node zero).
 * Notice that only nodegroups created in mainchares are processed here;
 * nodegroups created later are processed as regular messages.
 */
static inline void _processBufferedNodeBocInits(void)
{
  CkCoreState *ck = CkpvAccess(_coreState);
  PtrVec &inits=*CksvAccess(_nodeBocInitVec);
  int len = inits.size();
  for(int i=1; i<len; i++) {
    envelope *env = inits[i];
    if(env==0) CkAbort("_processBufferedNodeBocInits: empty message");
    if(env->isPacked())
      CkUnpackMessage(&env);
    _processNodeBocInitMsg(ck,env);
  }
  delete &inits;
}

static inline void _processBufferedMsgs(void)
{
  CkNumberHandlerEx(_charmHandlerIdx, _processHandler, CkpvAccess(_coreState));
  envelope *env;
  while(NULL!=(env=(envelope*)CkpvAccess(_buffQ)->deq())) {
#if CMK_SHRINK_EXPAND
    // Everything in _buffQ at restore time was buffered during the previous
    // world's exit window (post-restore arrivals dispatch directly), so a
    // message here addressed to the load balancer groups is an old-world
    // protocol fragment -- a stats contribution or migration broadcast of
    // the round that carried the rescale. Replaying it into the new world's
    // balancer starts a ghost round that runs concurrently with a real one:
    // stats built while the real round's migrations are in flight (observed:
    // "14 out of 14 total objs" on a 16-object array, then SEGV applying the
    // decisions). Application messages must survive the cut; these must not.
    if (env->getMsgtype() == ForBocMsg || env->getMsgtype() == ForNodeBocMsg)
    {
      extern CkGroupID _lbmgr;
      extern CkGroupID loadbalancer;
      const CkGroupID g = env->getGroupNum();
      if (g.idx == _lbmgr.idx || g.idx == loadbalancer.idx)
      {
        CmiPrintf("[%d] rescale drain: dropped stale balancer msg (gid %d ep %d)\n",
                  CkMyPe(), g.idx, env->getEpIdx());
        // Its send was counted, and the outstanding count carried across
        // the cut includes it: account for it, or QD waits on it forever.
        CpvAccess(_qd)->process();
        CmiFree(env);
        continue;
      }
    }
#endif
    if(env->getMsgtype()==NewChareMsg || env->getMsgtype()==NewVChareMsg) {
      if(env->isForAnyPE())
        _CldEnqueue(CLD_ANYWHERE, env, _infoIdx);
      else
        _processHandler((void *)env, CkpvAccess(_coreState));
    } else {
      _processHandler((void *)env, CkpvAccess(_coreState));
    }
  }
}

static int _charmLoadEstimator(void)
{
  return CkpvAccess(_buffQ)->length();
}

#if CMK_SHRINK_EXPAND
// Survivor-restart counterpart of the _initDone drain: restore normal message
// processing and deliver everything _bufferHandler queued during the rescale
// window (see the longjmp landing in charm_main). Called at the end of the
// survivor restore path, after groups are restored.
void _resumeBufferedCharmMessages(void)
{
  CkNumberHandlerEx(_bocHandlerIdx, _processHandler, CkpvAccess(_coreState));
  _processBufferedMsgs();
}
#endif

/**
 * This function is used to send other processors on the same node a signal so
 * they can check if their _initDone can be called: the reason for this is that
 * the check at the end of _initHandler can fail due to a missing message containing
 * a Nodegroup creation. When that message arrives only one processor will receive
 * it, and thus if no notification is sent to the other processors in the node, they
 * will never proceed.
 */
static void _sendTriggers(void)
{
  int i, num, first;
  CmiImmediateLock(CksvAccess(_nodeGroupTableImmLock));
  if (!CksvAccess(_triggersSent))
  {
    CksvAccess(_triggersSent) = true;
    num = CmiMyNodeSize();
#if CMK_REPLAYSYSTEM
    envelope *env = _allocEnvNoIncEvent(RODataMsg); // Notice that the type here is irrelevant
#else    
    envelope *env = _allocEnv(RODataMsg); // Notice that the type here is irrelevant
#endif    
    env->setSrcPe(CkMyPe());
    CmiSetHandler(env, _triggerHandlerIdx);
    first = CmiNodeFirst(CmiMyNode());
    for (i=0; i < num; i++)
      if(first+i != CkMyPe())
	CmiSyncSend(first+i, env->getTotalsize(), (char *)env);
    CmiFree(env);
  }
  CmiImmediateUnlock(CksvAccess(_nodeGroupTableImmLock));
}

/**
 * This function (not a handler) is called once and only once per processor.
 * It signals the processor that the initialization is done and regular messages
 * can be processed.
 *
 * On processor zero it is called by _initCharm, on all other processors either
 * by _initHandler or _triggerHandler (cannot be both).
 * When fault-tolerance is active, it is called by the fault-tolerance scheme itself.
 */
void _initDone(void)
{
  if (CkpvAccess(_initdone)) return;
  CkpvAccess(_initdone) = true;
  DEBUGF(("[%d] _initDone.\n", CkMyPe()));
  if (!CksvAccess(_triggersSent)) _sendTriggers();
  CkNumberHandler(_triggerHandlerIdx, _discardHandler);
  CmiNodeBarrier();
  if(CkMyRank() == 0) {
    _processBufferedNodeBocInits();
    quietMode = 0; // re-enable CmiPrintf's if they were disabled
  }
  CmiNodeBarrier(); // wait for all nodegroups to be created
  _processBufferedBocInits();
  DEBUGF(("Reached CmiNodeBarrier(), pe = %d, rank = %d\n", CkMyPe(), CkMyRank()));
  CmiNodeBarrier();
  DEBUGF(("Crossed CmiNodeBarrier(), pe = %d, rank = %d\n", CkMyPe(), CkMyRank()));
  _processBufferedMsgs();
  CkpvAccess(_charmEpoch)=1;
#if CMK_RECONVERSE
  // The runtime is up, so a randomized message queue may start perturbing
  // delivery order. Not before: bringing it up is a fixed sequence whose steps
  // read each other back synchronously. A library layered on top may still
  // have its own startup left (AMPI does) and will have suspended the window
  // again on its own account.
  CmiRandomizedQueueResume();
#endif
  if (userDrivenMode) {
    StopInteropScheduler();
  }
}

/**
 * Converse handler receiving a signal from another processors in the same node.
 * (On _sendTrigger there is the explanation of why this is necessary)
 * Simply check if with the NodeGroup processed by another processor we reached
 * the expected count. Notice that it can only be called before _initDone: after
 * _initDone, a message destined for this handler will go instead to the _discardHandler.
 */
static void _triggerHandler(envelope *env)
{
  DEBUGF(("Calling Init Done from _triggerHandler\n"));
  checkForInitDone(true); // RO ZCPY Bcast operation is already complete
  if (env!=NULL) CmiFree(env);
}

static inline void _processROMsgMsg(envelope *env)
{
  if(!CmiMyRank()) {
    *((char **)(_readonlyMsgs[env->getRoIdx()]->pMsg))=(char *)EnvToUsr(env);
  }
}

static inline void _processRODataMsg(envelope *env)
{
  //Unpack each readonly:
  if(!CmiMyRank()) {
    //Unpack each readonly
    PUP::fromMem pu((char *)EnvToUsr(env));
    CmiSpanningTreeInfo &t = *_topoTree;

#if CMK_SMP
    UInt numZerocopyROopsTemp;
    pu|numZerocopyROopsTemp;

    numZerocopyROops.store(numZerocopyROopsTemp, std::memory_order_relaxed);
#else
    pu|numZerocopyROops;
#endif
    // Set _numPendingRORdmaTransfers to numZerocopyROops
    CksvAccess(_numPendingRORdmaTransfers) = numZerocopyROops;

    // Allocate structure for ack tracking on intermediate nodes
    if(numZerocopyROops > 0 && t.child_count != 0) {
      readonlyAllocateOnSource();
    }

    for(size_t i=0;i<_readonlyTable.size();i++) {
      _readonlyTable[i]->pupData(pu);
    }

    // Forward message to peers after numZerocopyROops has been initialized
#if CMK_SMP
    if(CMI_IS_ZC_BCAST(env)) {
      // Send message to peers
      CmiForwardMsgToPeers(env->getTotalsize(), (char *)env);
    }
#endif
  } else {
    CmiFree(env);
  }
}

/**
 * This is similar to the _initHandler, only that the Groups and Nodegroups are
 * initialized from disk, so only one single message is expected.
 *
 * It is unclear how Readonly Messages are treated during restart... (if at all considered)
 */
static void _roRestartHandler(void *msg)
{
  CkAssert(CkMyPe()!=0);
  envelope *env = (envelope *) msg;
  CkpvAccess(_numInitsRecd)++;
  _numExpectInitMsgs = env->getCount();
  _processRODataMsg(env);
  // in SMP, potentially there us a race condition between rank0 calling
  // initDone, which sendTriggers, and PE 0 calls bdcastRO which broadcast
  // readonlys
  // if this readonly message arrives later, we need to call trigger again
  // to trigger initDone() on all ranks
  // we therefore needs to make sure initDone() is exactly 
  _triggerHandler(NULL);
}

static void _roRdmaDoneHandler(envelope *env) {

  switch(env->getMsgtype()) {
    case ROPeerCompletionMsg:
      CpvAccess(_qd)->process();
      checkForInitDone(true); // Receiving a ROPeerCompletionMsg indicates that RO ZCPY Bcast
                              // operation is complete on the comm. thread
      if (env!=NULL) CmiFree(env);
      break;
    case ROChildCompletionMsg:
      CpvAccess(_qd)->process();
      roBcastAckInfo->counter++;
      if(roBcastAckInfo->counter == roBcastAckInfo->numChildren) {
        // deregister
        for(int i=0; i < roBcastAckInfo->numops; i++) {
          NcpyROBcastBuffAckInfo *buffAckInfo = &(roBcastAckInfo->buffAckInfo[i]);
          CmiDeregisterMem(buffAckInfo->ptr,
                           buffAckInfo->layerInfo +CmiGetRdmaCommonInfoSize(),
                           buffAckInfo->pe,
                           buffAckInfo->regMode);
        }

        if(roBcastAckInfo->isRoot != 1) {
          if(_topoTree == NULL) CkAbort("CkRdmaIssueRgets:: topo tree has not been calculated \n");
          CmiSpanningTreeInfo &t = *_topoTree;

          //forward message to root
          // Send a message to the parent to signal completion in order to deregister
          QdCreate(1);
          envelope *compEnv = _allocEnv(ROChildCompletionMsg);
          compEnv->setSrcPe(CkMyPe());
          CmiSetHandler(compEnv, _roRdmaDoneHandlerIdx);
          CmiSyncSendAndFree(CmiNodeFirst(t.parent), compEnv->getTotalsize(), (char *)compEnv);
        }
        // Free the roBcastAckInfo allocated inside readonlyAllocateOnSource
        CmiFree(roBcastAckInfo);
      }
      break;
    default:
      CmiAbort("Invalid msg type\n");
      break;
  }
}

void checkForInitDone(bool rdmaROCompleted) {

  bool noPendingRORdmaTransfers = true;
  // Ensure that there are no pending RO Rdma transfers on Rank 0 when numZerocopyROops > 0
#if CMK_SMP
  if(numZerocopyROops.load(std::memory_order_relaxed) > 0)
#else
  if(numZerocopyROops > 0)
#endif
    noPendingRORdmaTransfers = rdmaROCompleted;
  if (_numExpectInitMsgs && CkpvAccess(_numInitsRecd) + CksvAccess(_numInitNodeMsgs) == _numExpectInitMsgs && noPendingRORdmaTransfers)
    _initDone();
}

/**
 * This handler is used only during initialization. It receives messages from
 * processor zero regarding Readonly Data (in one single message), Readonly Messages,
 * Groups, and Nodegroups.
 * The Readonly Data message also contains the total number of messages expected
 * during the initialization phase.
 * For Groups and Nodegroups, only messages with epoch=0 (meaning created from within
 * a mainchare) are buffered for special creation, the other messages are buffered
 * together with all the other regular messages by _bufferHandler (and will be flushed
 * after all the initialization messages have been processed).
 */
static void _initHandler(void *msg, CkCoreState *ck)
{
  CkAssert(CkMyPe()!=0);
  envelope *env = (envelope *) msg;
  
  if (ck->watcher!=NULL) {
    if (!ck->watcher->processMessage(&env,ck)) return;
  }
  
  switch (env->getMsgtype()) {
    case BocInitMsg: // Group creation message
      if (env->getGroupEpoch()==0) {
        CkpvAccess(_numInitsRecd)++;
        // _qd->process() or ck->process() to update QD counters is called inside _processBocInitMsg
        if (CkpvAccess(_bocInitVec)->size() < env->getGroupNum().idx + 1) {
          CkpvAccess(_bocInitVec)->resize(env->getGroupNum().idx + 1);
        }
        (*CkpvAccess(_bocInitVec))[env->getGroupNum().idx] = env;
      } else _bufferHandler(msg);
      break;
    case NodeBocInitMsg: // Nodegroup creation message
      if (env->getGroupEpoch()==0) {
        CmiImmediateLock(CksvAccess(_nodeGroupTableImmLock));
        CksvAccess(_numInitNodeMsgs)++;
        if (CksvAccess(_nodeBocInitVec)->size() < env->getGroupNum().idx + 1) {
          CksvAccess(_nodeBocInitVec)->resize(env->getGroupNum().idx + 1);
        }
        (*CksvAccess(_nodeBocInitVec))[env->getGroupNum().idx] = env;
        CmiImmediateUnlock(CksvAccess(_nodeGroupTableImmLock));
        // _qd->process() or ck->process() to update QD counters is called inside _processNodeBocInitMsg
      } else _bufferHandler(msg);
      break;
    case ROMsgMsg: // Readonly Message (for user declared readonly messages)
      CkpvAccess(_numInitsRecd)++;
      CpvAccess(_qd)->process();
      if(env->isPacked()) CkUnpackMessage(&env);
      _processROMsgMsg(env);
      break;
    case RODataMsg: // Readonly Data Message (for user declared readonly variables)
      CkpvAccess(_numInitsRecd)++;
      CpvAccess(_qd)->process();
      _numExpectInitMsgs = env->getCount();
      _processRODataMsg(env);
      break;
    default:
      CmiAbort("Internal Error: Unknown-msg-type. Contact Developers.\n");
  }
  DEBUGF(("[%d,%.6lf] _numExpectInitMsgs %d CkpvAccess(_numInitsRecd)+CksvAccess(_numInitNodeMsgs) %d+%d\n",CmiMyPe(),CmiWallTimer(),_numExpectInitMsgs,CkpvAccess(_numInitsRecd),CksvAccess(_numInitNodeMsgs)));
#if CMK_USE_CMA
  if(usedCMAForROBcastTransfer) {
    checkForInitDone(true); // RO ZCPY Bcast operation was completed inline (using CMA)
  } else
#endif
   checkForInitDone(false); // RO ZCPY Bcast operation could still be incomplete
}

#if CMK_SHRINK_EXPAND
void CkCleanup()
{
	// always send to PE 0
	envelope *env = _allocEnv(StartExitMsg);
	env->setSrcPe(CkMyPe());
	CmiSetHandler(env, _exitHandlerIdx);
	CmiSyncSendAndFree(0, env->getTotalsize(), (char *)env);
}
#endif

CkQ<CkExitFn> _CkExitFnVec;

// Trigger exit on PE 0,
// which traverses _CkExitFnVec to call every registered user exit function.
// Every user exit function should end with CkExit() to continue the chain.
// When compiled, #defines in charm.h rename this function to "realCkExit".
void CkExit(int exitcode)
{
  DEBUGF(("[%d] CkExit called \n",CkMyPe()));
    // always send to PE 0

  // Store exit code for use in ConverseExit
  _exitcode = exitcode;
  envelope *env = _allocEnv(StartExitMsg);
  env->setSrcPe(CkMyPe());
  CmiSetHandler(env, _exitHandlerIdx);
  CmiSyncSendAndFree(0, env->getTotalsize(), (char *)env);

  _TRACE_END_EXECUTE();
  //Wait for stats, which will call ConverseExit when finished:
	if(!CharmLibInterOperate)
  CsdScheduler(-1);
}

void CkContinueExit()
{
  envelope *env = _allocEnv(ExitMsg);
  env->setSrcPe(CkMyPe());
  CmiSetHandler(env, _exitHandlerIdx);
  CmiSyncSendAndFree(0, env->getTotalsize(), (char *)env);
}

/* This is a routine called in case the application is closing due to a signal.
   Tear down structures that must be cleaned up even when unclean exit happens.
   It is called by the machine layer whenever some problem occurs (it is thus up
   to the machine layer to call this function). */
void EmergencyExit(void) {
  /* Delete _coreState to force any CkMessageWatcher to close down. */
  if (CkpvAccess(_coreState) != NULL) {
    delete CkpvAccess(_coreState);
    CkpvAccess(_coreState) = NULL;
  }
}

static void _nullFn(void *, void *)
{
  CmiAbort("Null-Method Called. Program may have Unregistered Module!!\n");
}

extern void _registerLBManager(void);
extern void _registerTreeLevel(void);
extern void _registerMetaBalancer(void);
extern void _registerPathHistory(void);
#if CMK_WITH_CONTROLPOINT
extern void _registerControlPoints(void);
#endif
extern void _registerTraceControlPoints();
extern void _registerExternalModules(char **argv);
extern void _ckModuleInit(void);
extern void _CkSyncBarrierInit();
extern void _loadbalancerInit();
extern void _metabalancerInit();
#if CMK_SMP && CMK_TASKQUEUE
extern void _taskqInit();
#endif
#if CMK_SMP
extern void LBTopoInit();
#endif
extern void _initChareTables();
#if CMK_MEM_CHECKPOINT
extern void init_memcheckpt(char **argv);
#endif
extern "C" void initCharmProjections();
void CmiInitCPUTopology(char **argv);
void CmiCheckAffinity();
void CmiInitMemAffinity(char **argv);
void CmiInitPxshm(char **argv);

//void CldCallback();

void _registerInitCall(CkInitCallFn fn, int isNodeCall)
{
  if (isNodeCall) _initCallTable.initNodeCalls.enq(fn);
  else _initCallTable.initProcCalls.enq(fn);
}

void InitCallTable::enumerateInitCalls()
{
  int i;
  if(CkMyRank()==0) 
  {
    for (i=0; i<initNodeCalls.length(); i++) initNodeCalls[i]();
  }
  // initproc may depend on initnode calls.
  CmiNodeAllBarrier();
  for (i=0; i<initProcCalls.length(); i++) initProcCalls[i]();
}

CpvCExtern(int, cpdSuspendStartup);
void CpdFreeze(void);

extern int _dummy_dq;

void initQd(char **argv)
{
	CpvInitialize(QdState*, _qd);
#if CMK_SHRINK_EXPAND
	// A survivor keeps its QdState across the rescale -- pending requests
	// included -- and restarts the counters from the outstanding count the
	// exit flush carried. Replacing it would lose the requests and leave the
	// messages still queued from the old world counted as processed but
	// never created, so no later QD could ever fire.
	extern void CkQdRestoreAfterRescale(QdState *);
	extern void CkQdInstallRescaleHook(void);
	if (_reuseRegistrationStateOnRestart && CpvAccess(_qd) != NULL)
		CkQdRestoreAfterRescale(CpvAccess(_qd));
	else
		CpvAccess(_qd) = new QdState();
	CkQdInstallRescaleHook();
#else
	CpvAccess(_qd) = new QdState();
#endif
	if (CmiMyRank() == 0) {
#if !defined(CMK_CPV_IS_SMP)
	CpvAccessOther(_qd, 1) = new QdState(); // for i/o interrupt
#endif
	}
	CmiAssignOnce(&_qdHandlerIdx, CmiRegisterHandler((CmiHandler)_qdHandler));
	CmiAssignOnce(&_qdCommHandlerIdx, CmiRegisterHandler((CmiHandler)_qdCommHandler));
        if (CmiGetArgIntDesc(argv,"+qd",&_dummy_dq, "QD time in seconds")) {
          if (CmiMyPe()==0)
            CmiPrintf("Charm++> Fake QD using %d seconds.\n", _dummy_dq);
        }
}

void CpdBreakPointInit();

extern void (*CkRegisterMainModuleCallback)();

void _sendReadonlies() {
  for(int i=0;i<_readonlyMsgs.size();i++) /* Send out readonly messages */
  {
    void *roMsg = (void *) *((char **)(_readonlyMsgs[i]->pMsg));
    if(roMsg==0)
      continue;
    //Pack the message and send it to all other processors
    envelope *env = UsrToEnv(roMsg);
    env->setSrcPe(CkMyPe());
    env->setMsgtype(ROMsgMsg);
    env->setRoIdx(i);
    CmiSetHandler(env, _initHandlerIdx);
    CkPackMessage(&env);
    CmiSyncBroadcast(env->getTotalsize(), (char *)env);
    CpvAccess(_qd)->create(CkNumPes()-1);

    //For processor 0, unpack and re-set the global
    CkUnpackMessage(&env);
    _processROMsgMsg(env);
    _numInitMsgs++;
  }

  //Determine the size of the RODataMessage
  PUP::sizer ps;

#if CMK_SMP
  UInt numZerocopyROopsTemp;
  numZerocopyROopsTemp = numZerocopyROops;
  ps|numZerocopyROopsTemp;
#else
  ps|numZerocopyROops;
#endif

  for(int i=0;i<_readonlyTable.size();i++) _readonlyTable[i]->pupData(ps);

  if(CkNumNodes() > 1 && numZerocopyROops > 0) { // No ZC ops are performed when CkNumNodes <= 1
    readonlyAllocateOnSource();
  }

  //Allocate and fill out the RODataMessage
  envelope *env = _allocEnv(RODataMsg, ps.size());
  PUP::toMem pp((char *)EnvToUsr(env));
#if CMK_SMP
  numZerocopyROopsTemp = numZerocopyROops;
  pp|numZerocopyROopsTemp;
#else
  pp|numZerocopyROops;
#endif
  for(int i=0;i<_readonlyTable.size();i++) _readonlyTable[i]->pupData(pp);

  env->setCount(++_numInitMsgs);
  env->setSrcPe(CkMyPe());
  CmiSetHandler(env, _initHandlerIdx);
  DEBUGF(("[%d,%.6lf] RODataMsg being sent of size %d \n",CmiMyPe(),CmiWallTimer(),env->getTotalsize()));
  CmiSyncBroadcast(env->getTotalsize(), (char *)env);
#if CMK_SMP
  if(numZerocopyROops > 0) {
    // Send message to peers
    CmiForwardMsgToPeers(env->getTotalsize(), (char *)env);
  }
#endif
  CmiFree(env);
  CpvAccess(_qd)->create(CkNumPes()-1);
  _initDone();
}

/**
  This is the main charm setup routine.  It's called
  on all processors after Converse initialization.
  This routine gets passed to Converse from "main.C".
  
  The main purpose of this routine is to set up the objects
  and Ckpv's used during a regular Charm run.  See the comment
  at the top of the file for overall flow.
*/
void _initCharm(int unused_argc, char **argv)
{
#if CMK_SHRINK_EXPAND
  {
    extern double rescale_t_initcharm_enter;
    extern double rescale_wall_now();
    if (CmiMyPe() == 0) rescale_t_initcharm_enter = rescale_wall_now();
  }
#endif
  int inCommThread = (CmiMyRank() == CmiMyNodeSize());
#if CMK_SHRINK_EXPAND
  const bool reusingRegistrationState = _reuseRegistrationStateOnRestart;
#else
  const bool reusingRegistrationState = false;
#endif

  DEBUGF(("[%d,%.6lf ] _initCharm started\n",CmiMyPe(),CmiWallTimer()));
  std::set_terminate([](){
    std::exception_ptr exptr = std::current_exception();
    if (exptr)
    {
      try
      {
        std::rethrow_exception(exptr);
      }
      catch (std::exception &ex)
      {
        CkAbort("Unhandled C++ exception in user code: %s.\n", ex.what());
      }
    }
    else
    {
      CkAbort("Unhandled C++ exception in user code.\n");
    }
  });

	CkpvInitialize(size_t *, _offsets);
	CkpvAccess(_offsets) = new size_t[32];
	CkpvInitialize(PtrQ*,_buffQ);
	CkpvInitialize(PtrVec*,_bocInitVec);
	CkpvInitialize(void*, _currentChare);
	CkpvInitialize(int,   _currentChareType);
	CkpvInitialize(CkGroupID, _currentGroup);
	CkpvInitialize(void *, _currentNodeGroupObj);
	CkpvInitialize(CkGroupID, _currentGroupRednMgr);
	CkpvInitialize(GroupTable*, _groupTable);
	CkpvInitialize(GroupIDTable*, _groupIDTable);
	CkpvInitialize(CmiImmediateLockType, _groupTableImmLock);
        CkpvInitialize(bool, _destroyingNodeGroup);
        CkpvAccess(_destroyingNodeGroup) = false;
	CkpvInitialize(UInt, _numGroups);
	CkpvInitialize(int, _numInitsRecd);
	CkpvInitialize(bool, _initdone);
	CkpvInitialize(char**, Ck_argv); CkpvAccess(Ck_argv)=argv;
	CkpvInitialize(MsgPool*, _msgPool);
	CkpvInitialize(CkCoreState *, _coreState);
	CkpvInitialize(ReqTagPostMap, ncpyPostedReqMap);
	CkpvInitialize(ReqTagBufferMap, ncpyPostedBufferMap);

	_initChareTables();            // for checkpointable plain chares

	CksvInitialize(UInt, _numNodeGroups);
	CksvInitialize(GroupTable*, _nodeGroupTable);
	CksvInitialize(GroupIDTable, _nodeGroupIDTable);
	CksvInitialize(CmiImmediateLockType, _nodeGroupTableImmLock);
	CksvInitialize(CmiNodeLock, _nodeLock);
	CksvInitialize(CmiNodeLock, _nodeZCPendingLock);
	CksvInitialize(PtrVec*,_nodeBocInitVec);
	CksvInitialize(UInt,_numInitNodeMsgs);
	CksvInitialize(ReqTagPostMap, ncpyPostedReqNodeMap);
	CksvInitialize(ReqTagBufferMap, ncpyPostedBufferNodeMap);
	CksvInitialize(CmiNodeLock, _nodeZCPostReqLock);
	CksvInitialize(CmiNodeLock, _nodeZCBufferReqLock);
	CkpvInitialize(int,_charmEpoch);
	CkpvAccess(_charmEpoch)=0;
	CksvInitialize(bool, _triggersSent);
	CksvAccess(_triggersSent) = false;

	CksvInitialize(objNumRdmaOpsMap, pendingZCOps);

	CksvInitialize(int, _numPendingRORdmaTransfers);

	CkpvInitialize(_CkOutStream*, _ckout);
	CkpvInitialize(_CkErrStream*, _ckerr);
	CkpvInitialize(Stats*, _myStats);

	if (!reusingRegistrationState) {
		CkpvAccess(_groupIDTable) = new GroupIDTable(0);
		CkpvAccess(_groupTable) = new GroupTable;
		CkpvAccess(_groupTable)->init();
		CkpvAccess(_groupTableImmLock) = CmiCreateImmediateLock();
		CkpvAccess(_numGroups) = 1; // make 0 an invalid group number
		CkpvAccess(_buffQ) = new PtrQ();
	}
#if CMK_SHRINK_EXPAND
	signal(SIGUSR2, _seCharmDump);
#endif
	// _bocInitVec and _nodeBocInitVec are transient init queues that
	// _initDone deletes (`delete &inits;`); on a survivor restart we must
	// allocate fresh ones, otherwise CksvAccess returns a dangling pointer
	// and _processBufferedNodeBocInits aborts on stale entries.
	CkpvAccess(_bocInitVec) = new PtrVec();

	CkpvAccess(_currentNodeGroupObj) = NULL;

	if(CkMyRank()==0 && !reusingRegistrationState)
	{
	  	CksvAccess(_numNodeGroups) = 1; //make 0 an invalid group number
          	CksvAccess(_numInitNodeMsgs) = 0;

		CksvAccess(_numPendingRORdmaTransfers) = 0;

		CksvAccess(_nodeLock) = CmiCreateLock();
		CksvAccess(_nodeGroupTable) = new GroupTable();
		CksvAccess(_nodeGroupTable)->init();
		CksvAccess(_nodeGroupTableImmLock) = CmiCreateImmediateLock();
		CksvAccess(_nodeZCPendingLock) = CmiCreateLock();
		CksvAccess(_nodeZCPostReqLock) = CmiCreateLock();
		CksvAccess( _nodeZCBufferReqLock) = CmiCreateLock();

		CmiSetNcpyAckSize(sizeof(CkCallback));
	}
	if (CkMyRank() == 0) CksvAccess(_nodeBocInitVec) = new PtrVec();


	CkCallbackInit();
	
	CmiNodeAllBarrier();

	initQd(argv);

	CkpvAccess(_coreState)=new CkCoreState();

	CkpvAccess(_numInitsRecd) = 0;
	CkpvAccess(_initdone) = false;

	CkpvAccess(_ckout) = new _CkOutStream();
	CkpvAccess(_ckerr) = new _CkErrStream();

	CmiAssignOnce(&_charmHandlerIdx, CkRegisterHandler(_bufferHandler));
	CmiAssignOnce(&_initHandlerIdx, CkRegisterHandlerEx(_initHandler, CkpvAccess(_coreState)));
	CmiAssignOnce(&_roRestartHandlerIdx, CkRegisterHandler(_roRestartHandler));

	CmiAssignOnce(&_roRdmaDoneHandlerIdx, CkRegisterHandler(_roRdmaDoneHandler));

	CmiAssignOnce(&_exitHandlerIdx, CkRegisterHandler(_exitHandler));
	//added for interoperabilitY
	CmiAssignOnce(&_libExitHandlerIdx, CkRegisterHandler(_libExitHandler));
	CmiAssignOnce(&_bocHandlerIdx, CkRegisterHandlerEx(_initHandler, CkpvAccess(_coreState)));
#if CMK_SHRINK_EXPAND
	// for shrink expand cleanup
	CmiAssignOnce(&_ROGroupRestartHandlerIdx, CkRegisterHandler(_ROGroupRestartHandler));
	CmiAssignOnce(&_shrinkExpandRestartHandlerIdx, CkRegisterHandler(CkRecvGroupROData));
#endif

	_infoIdx = CldRegisterInfoFn((CldInfoFn)_infoFn);

	CmiAssignOnce(&_triggerHandlerIdx, CkRegisterHandler(_triggerHandler));
	_ckModuleInit();

	CldRegisterEstimator((CldEstimator)_charmLoadEstimator);

	_futuresModuleInit(); // part of futures implementation is a converse module
        _CkSyncBarrierInit();
	_loadbalancerInit();
        _metabalancerInit();

#if CMK_SMP
	if (CmiMyRank() == 0) {
		LBTopoInit();
	}
#endif
#if CMK_MEM_CHECKPOINT
        init_memcheckpt(argv);
#endif

	initCharmProjections();
#if CMK_TRACE_IN_CHARM
        // initialize trace module in ck
        traceCharmInit(argv);
#endif
 	
    CkpvInitialize(int, envelopeEventID);
    CkpvAccess(envelopeEventID) = 0;
	CkMessageWatcherInit(argv,CkpvAccess(_coreState));
	
	// Set the ack handler function used for the direct nocopy api
	CmiSetDirectNcpyAckHandler(CkRdmaDirectAckHandler);

#if (CMK_CUDA || CMK_HIP) && CMK_GPU_COMM
  loopback_handler = CmiRegisterHandler((CmiHandler) loopback_bridge);
#endif

#if CMK_USE_SHMEM
  CmiIpcInit(argv);
#endif

	// Set the ack handler function used for the entry method p2p api and entry method bcast api
	initEMNcpyAckHandler();

	/**
	  The rank-0 processor of each node calls the 
	  translator-generated "_register" routines. 
	  
	  _register routines call the charm.h "CkRegister*" routines,
	  which record function pointers and class information for
	  all Charm entities, like Chares, Arrays, and readonlies.
	  
	  There's one _register routine generated for each
	  .ci file.  _register routines *must* be called in the 
	  same order on every node, and *must not* be called by 
	  multiple threads simultaniously.
	*/
	if(CkMyRank()==0)
	{
		CmiArgGroup("Charm++",NULL);
		_parseCommandLineOpts(argv);
		if (!reusingRegistrationState) {
			SDAG::registerPUPables();
			_registerInit();
			CkRegisterMsg("System", 0, 0, CkFreeMsg, sizeof(int));
			CkRegisterChareInCharm(CkRegisterChare("null", 0, TypeChare));
			CkIndex_Chare::__idx=CkRegisterChare("Chare", sizeof(Chare), TypeChare);
			CkRegisterChareInCharm(CkIndex_Chare::__idx);
			CkIndex_Group::__idx=CkRegisterChare("Group", sizeof(Group), TypeGroup);
	                CkRegisterChareInCharm(CkIndex_Group::__idx);
			CkRegisterEp("null", (CkCallFnPtr)_nullFn, 0, 0, 0+CK_EP_INTRINSIC);
			
			/**
			  These _register calls are for the built-in
			  Charm .ci files, like arrays and load balancing.
			  If you add a .ci file to charm, you'll have to 
			  add a call to the _register routine here, or make
			  your library into a "-module".
			*/
			_registerCkFutures();
			_registerCkArray();
			_registerCkSyncBarrier();
			_registerLBManager();
			_registerTreeLevel();
			_registerMetaBalancer();
			_registerCkCallback();
			_registerwaitqd();
			_registerCkCheckpoint();
			_registerCkMulticast();
#if CMK_MEM_CHECKPOINT
			_registerCkMemCheckpoint();
#endif
#if CMK_CHARM4PY
    /**
       Load balancers are currently registered in Charm++ through a C file that is generated and
       and compiled by charmc when making an executable. That file contains appropriate calls to
       register whatever load balancers are being linked in.
       Without an executable (charm4py just uses libcharm.so), the load balancers in libcharm.so
       have to somehow be registered during init.
    */
    _registerTreeLB();

#if CMK_TRACE_ENABLED
      _registerTraceProjections();
      _registerTraceSummary();
#endif


#endif

			/**
			  CkRegisterMainModule is generated by the (unique)
			  "mainmodule" .ci file.  It will include calls to 
			  register all the .ci files.
			*/
#if !CMK_CHARM4PY
			CkRegisterMainModule();
#else
                // CkRegisterMainModule doesn't exist in charm4py because there is no executable.
                // Instead, we go to Python to register user chares from there
			if (CkRegisterMainModuleCallback)
				CkRegisterMainModuleCallback();
			else
				CkAbort("No callback for CkRegisterMainModule");
#endif

			/**
			  _registerExternalModules is actually generated by 
			  charmc at link time (as "moduleinit<pid>.C").  
			  
			  This generated routine calls the _register functions
			  for the .ci files of libraries linked using "-module".
			  This funny initialization is most useful for AMPI/FEM
			  programs, which don't have a .ci file and hence have
			  no other way to control the _register process.
			*/
#if !CMK_CHARM4PY
			_registerExternalModules(argv);
#endif
		}
	}
#if CMK_SHRINK_EXPAND
	{
	  extern double rescale_t_register_done;
	  extern double rescale_wall_now();
	  if (CmiMyPe() == 0) rescale_t_register_done = rescale_wall_now();
	}
#endif

	/* The following will happen on every virtual processor in BigEmulator, not just on once per real processor */
	CpdBreakPointInit();

	CmiNodeAllBarrier();

	// Execute the initcalls registered in modules.
	// Must run on survivor restart too: ConverseCommonInit resets the handler table
	// (CmiHandlerInit zeroes CmiHandlerCount), so any handlers registered by initprocs
	// (e.g. _ckArrayInit's ckinsertIdxFunc / CkCreateArrayAsync) must be re-registered
	// in the same order on every PE — otherwise survivor and newcomer end up with
	// misaligned handler indices and broadcasts (e.g. cputopology) dispatch to the
	// wrong handler. The init bodies are idempotent: CkpvInitialize is per-PE state
	// reset on every restart anyway, CkDisableTracing just toggles a flag, and
	// CmiAssignOnce overwrites the handler-index globals to their new (matching) value.
	_initCallTable.enumerateInitCalls();
#if CMK_SHRINK_EXPAND
	{
	  extern double rescale_t_pr_initcalls_done;
	  extern double rescale_wall_now();
	  if (CmiMyPe() == 0) rescale_t_pr_initcalls_done = rescale_wall_now();
	}
#endif

#if CMK_CHARMDEBUG
	CpdFinishInitialization();
#endif
	if (!reusingRegistrationState) _registerDone();
	CmiNodeAllBarrier();

	if (!reusingRegistrationState) {
		CkpvAccess(_myStats) = new Stats();
		CkpvAccess(_msgPool) = new MsgPool();
	}

	CmiNodeAllBarrier();

#if !(__FAULT__)
	// Originally 3 barriers (align all PEs before _TRACE_BEGIN_COMPUTATION).
	// On a shrink/expand event the world is already warmed up and ms-level
	// alignment is sufficient — collapse to one barrier to save ~2× ~80ms.
#if CMK_SHRINK_EXPAND
	{
	  extern bool _shrinkexpand_isNewcomer;
	  const bool collapse = reusingRegistrationState || _shrinkexpand_isNewcomer;
	  if (collapse) {
	    CmiBarrier();
	  } else {
	    CmiBarrier();
	    CmiBarrier();
	    CmiBarrier();
	  }
	}
#else
	CmiBarrier();
	CmiBarrier();
	CmiBarrier();
#endif
#endif
#if CMK_SMP_TRACE_COMMTHREAD
	_TRACE_BEGIN_COMPUTATION();	
#else
 	if (!inCommThread) {
	  _TRACE_BEGIN_COMPUTATION();
	}
#endif

#ifdef ADAPT_SCHED_MEM
    if(CkMyRank()==0){
	memCriticalEntries = new int[numMemCriticalEntries];
	int memcnt=0;
	for(int i=0; i<_entryTable.size(); i++){
	    if(_entryTable[i]->isMemCritical){
		memCriticalEntries[memcnt++] = i;
	    }
	}
    }
#endif

    if (CkMyRank() == 0) {
      TopoManager_init();
    }
    CmiNodeAllBarrier();

    if (!_replaySystem) {
        CkFtFn  faultFunc_restart = CkRestartMain;
        if (faultFunc == NULL || faultFunc == faultFunc_restart) {         // this is not restart from memory
            // these two are blocking calls
	  CmiInitCPUAffinity(argv);
          CmiInitMemAffinity(argv);
        }
#if CMK_SHRINK_EXPAND
        {
          extern double rescale_t_pr_aff_done;
          extern double rescale_wall_now();
          if (CmiMyPe() == 0) rescale_t_pr_aff_done = rescale_wall_now();
        }
#endif
        CmiInitCPUTopology(argv);
#if CMK_SHRINK_EXPAND
        {
          extern double rescale_t_pr_cputopo_done;
          extern double rescale_wall_now();
          if (CmiMyPe() == 0) rescale_t_pr_cputopo_done = rescale_wall_now();
        }
#endif
        if (CkMyRank() == 0) {
          TopoManager_reset(); // initialize TopoManager singleton
#if CMK_SHRINK_EXPAND
          ST_RecursivePartition_clearCache();
#endif
          _topoTree = ST_RecursivePartition_getTreeInfo(0);
        }
        CmiNodeAllBarrier(); // threads wait until _topoTree has been generated
#if CMK_SHRINK_EXPAND
        {
          extern double rescale_t_pr_topo_done;
          extern double rescale_wall_now();
          if (CmiMyPe() == 0) rescale_t_pr_topo_done = rescale_wall_now();
        }
        // hapiInit (called below) is also a consumer of
        // _reuseRegistrationStateOnRestart, so we defer the reset until after
        // it has run.
#endif
        // Warn about running more SMP threads than physical cores, and switch
        // idle PEs to sleeping if so. Reconverse owns its own idle policy and
        // has neither knob, so the warning does not apply there.
#if CMK_SHARED_VARS_POSIX_THREADS_SMP && !CMK_RECONVERSE
        if (CmiCpuTopologyEnabled()) {
            int *pelist;
            int num;
            CmiGetPesOnPhysicalNode(0, &pelist, &num);
#if !CMK_MULTICORE && !CMK_SMP_NO_COMMTHD
            // Count communication threads, if present
            // XXX: Assuming uniformity of node size here
            num += num/CmiMyNodeSize();
#endif
            if (!_Cmi_sleepOnIdle && !_Cmi_forceSpinOnIdle && num > CmiNumCores())
            {
              if (CmiMyPe() == 0)
                CmiPrintf("Charm++> Warning: Running with more SMP threads (%d) than physical cores (%d).\n"
                          "         Use +CmiSleepOnIdle (default behavior) or +CmiSpinOnIdle to silence this message.\n", num, CmiNumCores());
              CmiLock(CksvAccess(_nodeLock));
              if (! _Cmi_sleepOnIdle) _Cmi_sleepOnIdle = 1;
              CmiUnlock(CksvAccess(_nodeLock));
            }
        }
#endif
    }

    if(CmiMyPe() == 0) {
        char *topoFilename;
        if(CmiGetArgStringDesc(argv,"+printTopo",&topoFilename,"topo file name")) 
        {
            std::stringstream sstm;
            sstm << topoFilename << "." << CmiMyPartition();
            std::string result = sstm.str();
            FILE *fp;
            fp = fopen(result.c_str(), "w");
            if (fp == NULL) {
              CkPrintf("Error opening %s file, writing to stdout\n", topoFilename);
              fp = stdout;
            }
	    TopoManager_printAllocation(fp);
            fclose(fp);
        }
    }

#if CMK_CUDA || CMK_HIP
  // Perform HAPI initialization for GPU support
  hapiInit(argv);
  //hapiStartMemoryDaemon();

  // Initialize Charm++ layer functions
  hapiInvokeCallback = CUDACallbackManager;
  hapiQdCreate = QdCreate;
  hapiQdProcess = QdProcess;
#endif

#if CMK_SHRINK_EXPAND
  // All survivor-restart short-circuits (CmiTimerInit, CmiIsomallocInit,
  // CmiInitCPUAffinity, CmiInitMemAffinity, CmiInitCPUTopology, register
  // pass, hapiInit) have consulted _reuseRegistrationStateOnRestart by now;
  // clear it so a future *non-rescale* exit/restart path doesn't see a stale
  // flag.
  _reuseRegistrationStateOnRestart = false;
#endif

#if CMK_USE_SHMEM
#if CMK_SMP
    CmiNodeAllBarrier();
    if (inCommThread) {
      CmiMakeIpcManager(nullptr);
    } else
#endif
    {
      auto th = CthSelf();
      if (CmiMyRank() == 0) {
        CsvAccess(coreIpcManager_) = CmiMakeIpcManager(th);
      } else {
        CmiMakeIpcManager(th);
      }
      CmiAssert(CthIsSuspendable(th));
      CthSuspend();
    }
#endif

#if CMK_USE_PXSHM && ( CMK_CRAYXE || CMK_CRAYXC ) && CMK_SMP
      // for SMP on Cray XE6 (hopper) it seems pxshm has to be initialized
      // again after cpuaffinity is done
    if (CkMyRank() == 0) {
      CmiInitPxshm(argv);
    }
    CmiNodeAllBarrier();
#endif

    //CldCallback();

	if (faultFunc) {
#if CMK_WITH_STATS
		if (CkMyPe()==0) _allStats = new Stats*[CkNumPes()];
#endif
		if (!inCommThread) {
                  CkArgMsg *msg = (CkArgMsg *)CkAllocMsg(0, sizeof(CkArgMsg), 0, GroupDepNum{});
                  msg->argc = CmiGetArgc(argv);
                  msg->argv = argv;
#if CMK_SHRINK_EXPAND
                  {
                    extern double rescale_t_pr_to_faultfunc;
                    extern double rescale_wall_now();
                    if (CmiMyPe() == 0) rescale_t_pr_to_faultfunc = rescale_wall_now();
                  }
#endif
                  faultFunc(_restartDir, msg);
                  CkFreeMsg(msg);
                }
	}else if(CkMyPe()==0){
#if CMK_WITH_STATS
		_allStats = new Stats*[CkNumPes()];
#endif
		size_t i, nMains=_mainTable.size();

		// Check CkArgMsg and warn if it contains any args starting with '+'.
		// These args may be args intended for Charm++ but because of the specific
		// build, were not parsed by the RTS.
		int count = 0;
		int argc = CmiGetArgc(argv);
		for (int i = 1; i < argc; i++) {
			// The +vp option for TCharm is a special case that needs to be checked
			// separately, because the number passed does not need a space after
			// the vp, and the option can be specified with a '+' or a '-'.
			if (strncmp(argv[i],"+vp",3) == 0) {
				if (_optSet.count("+vp") == 0) {
					count++;
					CmiPrintf("WARNING: %s is a TCharm command line argument, but you have not compiled with TCharm\n", argv[i]);
				}
			} else if (strncmp(argv[i],"-vp",3) == 0) {
				CmiPrintf("WARNING: %s is no longer valid because -vp has been deprecated. Please use +vp.\n", argv[i]);
			} else if (argv[i][0] == '+' && _optSet.count(argv[i]) == 0) {
				count++;
				CmiPrintf("WARNING: %s is a command line argument beginning with a '+' but was not parsed by the RTS.\n", argv[i]);
			} else if (argv[i][0] == '+' && _optSet.count(argv[i]) != 0) {
				fprintf(stderr,"%s is used more than once. Please remove duplicate arguments.\n", argv[i]);
				CmiAbort("Bad command-line argument\n");
			}
		}
		if (count) {
			CmiPrintf("If any of the above arguments were intended for the RTS you may need to recompile Charm++ with different options.\n");
		}

		CmiCheckAffinity(); // check for thread oversubscription

		for(i=0;i<nMains;i++)  /* Create all mainchares */
		{
			const auto &chareIdx = _mainTable[i]->chareIdx;
			auto *obj = CkAllocateChare(chareIdx);
			_mainTable[i]->setObj(obj);
			CkpvAccess(_currentChare) = obj;
			CkpvAccess(_currentChareType) = _mainTable[i]->chareIdx;
			CkArgMsg *msg = (CkArgMsg *)CkAllocMsg(0, sizeof(CkArgMsg), 0, GroupDepNum{});
			msg->argc = CmiGetArgc(argv);
			msg->argv = argv;
			quietMode = 0;  // allow printing any mainchare user messages
			CkInvokeEP(obj, _mainTable[i]->entryIdx, msg);
			if (quietModeRequested) quietMode = 1;
		}
                _mainDone = true;

		_STATS_RECORD_CREATE_CHARE_N(nMains);
		_STATS_RECORD_PROCESS_CHARE_N(nMains);

		if (!userDrivenMode) {
			_sendReadonlies();
		}
	} else {
		// check for thread oversubscription
		CmiCheckAffinity();
		// NOTE: this assumes commthreads will not block from this point on
	}


	DEBUGF(("[%d,%d%.6lf] inCommThread %d\n",CmiMyPe(),CmiMyRank(),CmiWallTimer(),inCommThread));
	// when I am a communication thread, I don't participate initDone.
        if (inCommThread) {
                CkNumberHandlerEx(_bocHandlerIdx, _processHandler, CkpvAccess(_coreState));
                CkNumberHandlerEx(_charmHandlerIdx, _processHandler, CkpvAccess(_coreState));
                _processBufferedMsgs();
        }

#if CMK_CHARMDEBUG
        // Should not use CpdFreeze inside a thread (since this processor is really a user-level thread)
       if (CpvAccess(cpdSuspendStartup))
       { 
	 if(CkMyPe()==0) CmiPrintf("In Parallel Debugging mode .....\n");
          CpdFreeze();
       }
#endif


#if __FAULT__
	if(killFlag){                                                  
                readKillFile();                                        
        }
#endif
}

#if CMK_SHRINK_EXPAND
#include <setjmp.h>
jmp_buf _shrinkexpand_jmpbuf;

// True only for ranks whose first init in this process is via the +newcomer
// path joining a running cluster. Cleared once the integrating restart
// completes so subsequent rescales (where this rank is now a survivor) take
// the survivor branches in CkRecvGroupROData.
bool _shrinkexpand_isNewcomer = false;

// Defined in machine.C (UCX or MPI layer, via machine-common-core.C linkage)
extern bool _shrinkexpand_restarting;
extern int  _shrinkexpand_new_numnodes;
extern int  _shrinkexpand_my_node;
extern const char *_shrinkexpand_basedir;
extern char **Cmi_argvcopy;  // Full copy of original argv, set in ConverseInit
#endif

int charm_main(int argc, char **argv)
{
  int stack_top=0;
  memory_stack_top = &stack_top;

#if CMK_TRACE_ENABLED
  registerTraceInit(traceInit);
#endif

#if CMK_RECONVERSE && CMK_SHRINK_EXPAND && (CMK_CUDA || CMK_HIP)
  // A joining process has seconds of idle time before it is admitted. Bring
  // the GPU up in that window: otherwise the processes already running stall
  // at their next barrier while this one creates its context, which measured
  // as most of the cost of an expansion.
  hapiNewcomerWarmupArgv = argv;
  registerNewcomerWarmup(hapiNewcomerWarmup);
#endif
#if CMK_RECONVERSE && CMK_CCS_AVAILABLE
  // Reconverse has no ConverseCommonInit, which is where classic Converse
  // calls CcsInit. Hook it in so it still runs on every PE before the start
  // function, keeping the handler-registration order the same on every rank.
  registerCcsInit(CcsInit);
#endif

#if CMK_RECONVERSE
  // Same reason, for Isomalloc: it is initialized from ConverseCommonInit in
  // classic Converse, and it has to be up before CthInit, which is the first
  // thing that could ask for a migratable thread stack.
  {
    extern void CmiIsomallocHookIntoReconverse(void);
    CmiIsomallocHookIntoReconverse();
  }
#endif

#if CMK_SHRINK_EXPAND
  // Newcomer launched by external manager: ensure +restart <basedir> is in argv
  // so faultFunc=CkRestartMain wires up. PE 0 (a survivor) reads checkpoint
  // files and broadcasts RO+groups; the newcomer just needs to be in restart
  // mode so it processes the broadcast in CkRecvGroupROData (rank>=_numPes
  // branch) instead of running main().
  bool _is_newcomer = false;
  for (int i = 1; i < argc; i++) {
    if (strcmp(argv[i], "+newcomer") == 0) { _is_newcomer = true; break; }
  }
  _shrinkexpand_isNewcomer = _is_newcomer;
  if (_is_newcomer) {
    bool hasRestart = false;
    for (int i = 1; i < argc; i++) {
      if (strcmp(argv[i], "+restart") == 0) { hasRestart = true; break; }
    }
    if (!hasRestart) {
# if defined(__APPLE__)
      const char *defaultBasedir = "/tmp";
# else
      const char *defaultBasedir = "/dev/shm";
# endif
      char **newArgv = new char*[argc + 3];
      for (int i = 0; i < argc; i++) newArgv[i] = argv[i];
      newArgv[argc]     = const_cast<char*>("+restart");
      newArgv[argc + 1] = const_cast<char*>(defaultBasedir);
      newArgv[argc + 2] = nullptr;
      argv = newArgv;
      argc += 2;
    }
  }

  if (setjmp(_shrinkexpand_jmpbuf) != 0) {
    {
      extern double rescale_t_after_longjmp;
      extern double rescale_wall_now();
      if (CmiMyPe() == 0) rescale_t_after_longjmp = rescale_wall_now();
    }
    // Returned via longjmp from ConverseCleanup.
    // Transport layer is already re-initialized among surviving ranks
    // (UCX: new endpoints via PMI, MPI: new communicator via MPI_Comm_split).
    // Preserve the existing registration tables: translator-generated module
    // registration functions are one-shot and keep internal _done flags, so a
    // second registration pass after _registerReset() drops user/runtime
    // readonlies and breaks checkpoint restore.
    _reuseRegistrationStateOnRestart = true;

    // The exit-via-rescale path on PE 0 set _exitStarted (gate in StartExitMsg)
    // and every PE set _mainDone (gate against post-main readonly writes).
    // Without resetting, the next rescale's CkCleanup -> StartExitMsg is
    // silently dropped at the _exitStarted check, and readonly restoration
    // during the next checkpoint resume aborts.
    _exitStarted = false;
    _mainDone = false;

    // The exit flow also pointed _charmHandlerIdx and _bocHandlerIdx at
    // _discardHandler (correct for the kill-and-restart model, where stale
    // old-world messages must die). On the no-restart path the survivors keep
    // their registration tables, so those slots stay on _discardHandler deep
    // into the restart, silently eating messages from faster-restoring peers
    // (location informs/requests, leading to permanently buffered ghost
    // messages and a wedged first post-rescale iteration). Re-point them at
    // _bufferHandler: arrivals queue in _buffQ and are drained by
    // _processBufferedMsgs once this PE finishes its restore. No survivor can
    // send before every survivor passes this point, because the transport
    // re-init (worker address exchange) barriers first.
    CkNumberHandler(_charmHandlerIdx, _bufferHandler);
    CkNumberHandler(_bocHandlerIdx, _bufferHandler);

    // ArmRescaleCut set this flag to route ConverseCleanup down the
    // rescale path (instead of clean exit). It's never reset elsewhere, so
    // without this clear the next CkExit() after the application finishes
    // would also be misrouted into the rescale path, sending an empty
    // COMMIT and aborting in CkRestartMain (no stashed _rescaleResumeCb).
    set_shrinkexpand_exit(false);

    // The cached broadcast spanning tree references the pre-shrink node count.
    // Drop it so the first broadcast in the second ConverseInit (e.g. from
    // CmiIsomallocInit) falls back to the NULL-tree path that uses the
    // current CmiNumNodes(). _initCharm rebuilds it later via
    // ST_RecursivePartition_getTreeInfo after CmiInitCPUTopology.
    ST_RecursivePartition_clearCache();
    _topoTree = NULL;

    // Build new argv from the saved original, adding +restart <basedir>
    int orig_argc = 0;
    while (Cmi_argvcopy[orig_argc]) orig_argc++;

    // Allocate space: original args + "+restart" + basedir + NULL
    char **restart_argv = new char*[orig_argc + 3];
    int new_argc = 0;
    for (int i = 0; i < orig_argc; i++) {
      // Strip any existing +restart and its value
      if (strcmp(Cmi_argvcopy[i], "+restart") == 0) {
        i++;  // skip the value too
        continue;
      }
      restart_argv[new_argc++] = Cmi_argvcopy[i];
    }
    restart_argv[new_argc++] = const_cast<char*>("+restart");
    restart_argv[new_argc++] = const_cast<char*>(_shrinkexpand_basedir);
    restart_argv[new_argc] = NULL;

    {
      extern double rescale_t_converseinit_call;
      extern double rescale_wall_now();
      if (CmiMyPe() == 0) rescale_t_converseinit_call = rescale_wall_now();
    }
    ConverseInit(new_argc, restart_argv, (CmiStartFn) _initCharm, 0, 0);

    delete[] restart_argv;
    return 0;
  }
#endif

  ConverseInit(argc, argv, (CmiStartFn) _initCharm, 0, 0);

  return 0;
}

void FTN_NAME(CHARM_MAIN_FORTRAN_WRAPPER, charm_main_fortran_wrapper)(int *argc, char **argv)
{
  charm_main(*argc, argv);
}

// user callable function to register an exit function, this function
// will perform task of collecting of info from all pes to pe0, and call
// CkContinueExit() on pe0 again to recursively traverse the registered exitFn.
// see trace-summary for an example.
void registerExitFn(CkExitFn fn)
{
#if CMK_SHRINK_EXPAND
  CkAbort("registerExitFn is called when shrink-expand is enabled!");
#else
  _CkExitFnVec.enq(fn);
#endif
}

/*@}*/
