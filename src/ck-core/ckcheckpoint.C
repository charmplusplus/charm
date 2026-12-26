/*
Charm++ File: Checkpoint Library
added 01/03/2003 by Chao Huang, chuang10@uiuc.edu

More documentation goes here...
--- Updated 12/14/2003 by Gengbin, gzheng@uiuc.edu
    see ckcheckpoint.h for change log
*/

#include <stdio.h>
#include <stdlib.h>
#ifndef _WIN32
#include <unistd.h>
#endif
#include <string.h>
#include <atomic>
#include <sstream>
using std::ostringstream;
#include <errno.h>
#include "charm++.h"
#include "ck.h"
#include "ckcheckpoint.h"
#include "cksyncbarrier.h"
#include "memory-isomalloc.h"
#include "CkCheckpoint.decl.h"

void noopit(const char*, ...)
{}

//#define DEBCHK   CkPrintf
#define DEBCHK noopit

#define SUBDIR_SIZE 256

CkGroupID _sysChkptWriteMgr;
CkGroupID _sysChkptMgr;

// On this PE: migrateMe requests sent and handled, array elements sent and received.
struct PeMigrations
{
  long long started = 0, finished = 0;
};
CkpvStaticDeclare(PeMigrations, peMigrations);
void CkInitMigrationCounts() { CkpvInitialize(PeMigrations, peMigrations); }

// In node 0's process: written by CkCheckpointWriteMgr::MigrationCounts, an
// [exclusive] nodegroup entry that may run on any PE of node 0.
static std::atomic<long long> _checkpointMigrationWaits{0};
long long CkCheckpointMigrationWaits()
{
  return _checkpointMigrationWaits.load(std::memory_order_relaxed);
}
void CkResetMigrationCounts() { CkpvAccess(peMigrations) = PeMigrations(); }
void CkMigrationStarted() { CkpvAccess(peMigrations).started++; }
void CkMigrationFinished() { CkpvAccess(peMigrations).finished++; }
void CkMigrationCounts(long long *started, long long *finished)
{
  *started = CkpvAccess(peMigrations).started;
  *finished = CkpvAccess(peMigrations).finished;
}

struct GroupInfo
{
  CkGroupID gID;
  int MigCtor;
  std::string name;
  bool present;

  void pup(PUP::er& p)
  {
    p | gID;
    p | MigCtor;
    p | name;
    p | present;
  }
};

bool _inrestart = false;
bool _restarted = false;
int _oldNumPes = 0;
bool _chareRestored = false;

#ifndef CMK_CHARE_USE_PTR

CkpvExtern(std::vector<void *>, chare_objs);
CkpvExtern(std::vector<int>, chare_types);
CkpvExtern(std::vector<VidBlock *>, vidblocks);
CkpvExtern(int, currentChareIdx);

#endif

void CkCreateLocalChare(int epIdx, envelope *env);

// helper class to get number of array elements
class ElementCounter : public CkLocIterator {
private:
	int count;
public:
        ElementCounter():count(0){};
        void addLocation(CkLocation &loc)  { count++; }
	int getCount() { return count; }
};

// helper class to pup all elements that belong to same ckLocMgr
class ElementCheckpointer : public CkLocIterator {
private:
        CkLocMgr *locMgr;
        PUP::er &p;
public:
        ElementCheckpointer(CkLocMgr* mgr_, PUP::er &p_):locMgr(mgr_),p(p_){};
        void addLocation(CkLocation &loc) {
                CkArrayIndex idx=loc.getIndex();
		CkGroupID gID = locMgr->ckGetGroupID();
                CmiUInt8 id = loc.getID();
		p|gID;	    // store loc mgr's GID as well for easier restore
                p|idx;
                p|id;
	        p|loc;
		//CkPrintf("[%d] addLocation: ", CkMyPe()), idx.print();
        }
};


extern void _initDone();

static void bdcastRO(void){
	int i;
	// Determine the size of the RODataMessage
	PUP::sizer ps(PUP::er::IS_CHECKPOINT);
	UInt numZerocopyROopsSize; // only used for sizing.
	ps|numZerocopyROopsSize;
	for(i=0;i<_readonlyTable.size();i++) _readonlyTable[i]->pupData(ps);

	// Allocate and fill out the RODataMessage
	envelope *env = _allocEnv(RODataMsg, ps.size());
	PUP::toMem pp((char *)EnvToUsr(env), PUP::er::IS_CHECKPOINT);
	// _processRODataMsg reads a zerocopy count first; a checkpoint packs every
	// readonly by value, so it is 0.
	UInt numZerocopyROopsNone = 0;
	pp|numZerocopyROopsNone;
	for(i=0;i<_readonlyTable.size();i++) _readonlyTable[i]->pupData(pp);
	
	env->setCount(++_numInitMsgs);
	env->setSrcPe(CkMyPe());
	CmiSetHandler(env, _roRestartHandlerIdx);
	CmiSyncBroadcastAndFree(env->getTotalsize(), (char *)env);
}

// Print out an array index to this string as decimal fields
// separated by underscores.
void printIndex(const CkArrayIndex &idx,char *dest) {
	const int *idxData=idx.data();
	for (int i=0;i<idx.nInts;i++) {
		snprintf(dest,12,"%s%d",i==0?"":"_", idxData[i]);
		dest+=strlen(dest);
	}
}

static bool checkpointOne(const char* dirname, CkCallback& cb, bool requestStatus);

static void addPartitionDirectory(ostringstream &path) {
  if (CmiNumPartitions() > 1) {
    path << "/part-" << CmiMyPartition();
  }
}

static std::string getCheckpointFileName(const char* dirname, const char* basename,
                                         const int id = -1)
{
  ostringstream out;
  out << dirname;
  addPartitionDirectory(out);
  if (id != -1)
  {
    const int subdir_id = id / SUBDIR_SIZE;
    out << "/sub" << subdir_id;
  }
  out << "/" << basename;
  if (id != -1)
  {
    out << "_" << id;
  }
  out << ".dat";
  return out.str();
}

static FILE* openCheckpointFile(const char *dirname, const char *basename,
    const char *mode, const int id = -1) {
  std::string filename = getCheckpointFileName(dirname, basename, id);
  FILE *fp = CmiFopen(filename.c_str(), mode);
  if (!fp) {
    CkAbort("PE %d failed to open checkpoint file: %s, mode: %s, status: %s",
        CkMyPe(), filename.c_str(), mode, strerror(errno));
  }
  return fp;
}

class CkCheckpointWriteMgr : public CBase_CkCheckpointWriteMgr
{
private:
  const int firstPE = CkNodeFirst(CkMyNode());
  const int nodeSize = CkMyNodeSize();
  int numWriters = CkMyNodeSize();
  int numComplete = 0;
  int index = 0;
  bool inProgress = false;

  std::string dirname;  // the message holding the parameter is freed after Checkpoint
  CkCallback cb;
  bool requestStatus;
  long long lastFinished = -1;  // on node 0
  double stepWaitSince = -1.0;  // on node 0: since when a balancing step holds the write
  bool stepWaitReported = false;
  double stepWaitDelayMs = 1.0;  // on node 0: until the next count while a step holds it

  static void recount(void*, double)
  {
    CProxy_CkCheckpointMgr(_sysChkptMgr).CountMigrations();
  }

  // Migrations in progress (zero-copy post messages too, waiting for their
  // buffers or in flight): counted again after a delay that starts at 0.05 ms
  // and doubles up to 100 ms, as the step wait's does, so the counts' traffic
  // leaves room for quiescence detection, which may be what lets the program
  // post the buffers.
  double migrationWaitSince = -1.0;
  bool migrationWaitReported = false;
  double migrationWaitDelayMs = 0.05;

public:
  CkCheckpointWriteMgr() {}

  CkCheckpointWriteMgr(CkMigrateMessage* m) : CBase_CkCheckpointWriteMgr(m) {}

  void Checkpoint(const char* dirname, CkCallback cb, bool requestStatus = false,
                  int writersPerNode = 0)
  {
    // If currently checkpointing, drop new requests
    if (inProgress) return;
    inProgress = true;
    numComplete = 0;

    if (writersPerNode > 0) numWriters = std::min(writersPerNode, nodeSize);

    this->dirname = dirname;
    this->cb = cb;
    this->requestStatus = requestStatus;
    // The writes wait until no array element is inside a migration message or
    // has a migrateMe request queued, since no PE would write it. This node's
    // PEs count first once it has the request, so Write comes after it.
    for (int pe = firstPE; pe < firstPE + nodeSize; pe++)
      CProxy_CkCheckpointMgr(_sysChkptMgr)[pe].CountMigrations();
  }

  // On node 0: if all migrations started by this count had finished by the
  // previous one, none was in progress between them (four-counter method).
  // The write also waits while a load balancing step is in flight anywhere
  // (counts[2], see CountMigrations), checking again after a delay that starts
  // at a millisecond and doubles up to 100 ms: each check is a broadcast and a
  // reduction over every PE, and traffic that never stops can keep quiescence
  // detection -- which ends some balancers' steps (DistributedLB) -- from
  // finding the quiet it needs.
  void MigrationCounts(CkReductionMsg* m)
  {
    const long long* counts = (const long long*)m->getData();
    const long long started = counts[0], finished = counts[1];
    long long inStep = counts[2];
    delete m;
    if (inStep > 0)
    {
      lastFinished = -1;
      const double now = CkWallTimer();
      if (stepWaitSince < 0.0) stepWaitSince = now;
      else if (!stepWaitReported && now - stepWaitSince > 10.0)
      {
        stepWaitReported = true;
        CkPrintf("Checkpoint> waiting for a load balancing step in flight (%lld PEs "
                 "and elements in it). A checkpoint started during a step is written "
                 "after the step ends, so nothing the step needs may wait for the "
                 "checkpoint: call AtSyncWait() (or ReadyMigrate(true), or CkStartLB) "
                 "before waiting on it.\n", inStep);
      }
      CcdCallFnAfter(recount, nullptr, stepWaitDelayMs);
      stepWaitDelayMs = std::min(2.0 * stepWaitDelayMs, 100.0);
      return;
    }
    stepWaitSince = -1.0;
    stepWaitDelayMs = 1.0;
    stepWaitReported = false;
    bool settled = started == lastFinished;
    lastFinished = settled ? -1 : finished;
    if (settled)
    {
      migrationWaitSince = -1.0;
      migrationWaitDelayMs = 0.05;
      migrationWaitReported = false;
      thisProxy.Write();
    }
    else if (started != finished)
    {
      _checkpointMigrationWaits.fetch_add(1, std::memory_order_relaxed);
      const double now = CkWallTimer();
      if (migrationWaitSince < 0.0) migrationWaitSince = now;
      else if (!migrationWaitReported && now - migrationWaitSince > 10.0)
      {
        migrationWaitReported = true;
        CkPrintf("Checkpoint> waiting for %lld migrations in progress (array elements "
                 "migrating, or zero-copy post messages waiting for their buffers or in "
                 "flight); the checkpoint is written once none is.\n", started - finished);
      }
      CcdCallFnAfter(recount, nullptr, migrationWaitDelayMs);
      migrationWaitDelayMs = std::min(2.0 * migrationWaitDelayMs, 100.0);
    }
    else CProxy_CkCheckpointMgr(_sysChkptMgr).CountMigrations();
  }

  void Write()
  {
    for (index = firstPE; index < firstPE + numWriters; index++)
      CProxy_CkCheckpointMgr(_sysChkptMgr)[index].Checkpoint(dirname.c_str(), cb, requestStatus);
  }

  void FinishedCheckpoint()
  {
    numComplete++;

    // If there's another PE to kick off, do so
    if (index < firstPE + nodeSize)
    {
      CProxy_CkCheckpointMgr(_sysChkptMgr)[index].Checkpoint(dirname.c_str(), cb, requestStatus);
      index++;
    }
    // If there isn't, then check if all the PEs are finished
    else if (numComplete == nodeSize)
    {
      inProgress = false;
    }
  }
};

/**
 * There is only one Checkpoint Manager in the whole system
**/
class CkCheckpointMgr : public CBase_CkCheckpointMgr {
private:
	CkCallback restartCB;
	double chkptStartTimer;
	bool requestStatus;
	int chkpStatus;
public:
	CkCheckpointMgr() { }
	CkCheckpointMgr(CkMigrateMessage *m):CBase_CkCheckpointMgr(m) { }
	void Checkpoint(const char *dirname, CkCallback cb, bool requestStatus = false);
	void SendRestartCB(void);
	void CountMigrations(void);
	void pup(PUP::er& p){ p|restartCB; }
};

// Each PE counts in its own scheduler, after any entry method it is running,
// so a migrateMe called after the contribute that led to the checkpoint is seen.
//
// It also counts its part in a load balancing step in flight: its AtSync
// barrier fired and the step has not resumed its clients, or elements joined a
// step or stopped waiting for one to be agreed. None of that is saved -- a
// balancer's own step state would make it refuse every later step after a
// restart, and an element stopped in AtSyncWait would never be resumed -- so
// the write waits until no PE has any. Under +LBAsync an application can start
// a checkpoint while its elements run through a step.
void CkCheckpointMgr::CountMigrations(void)
{
  long long inStep = 0;
#if CMK_LBDB_ON
  CkSyncBarrier* barrier = CkSyncBarrier::object();
  if (barrier && barrier->stepInFlight()) inStep++;
  int i;
  const int numGroups = CkpvAccess(_groupIDTable)->size();
  CKLOCMGR_LOOP(inStep += mgr->lbStepHolds(););
#endif
  long long counts[3] = {CkpvAccess(peMigrations).started, CkpvAccess(peMigrations).finished,
                         inStep};
  contribute(sizeof(counts), counts, CkReduction::sum_long_long,
             CkCallback(CkIndex_CkCheckpointWriteMgr::MigrationCounts(NULL),
                        CProxy_CkCheckpointWriteMgr(_sysChkptWriteMgr)[0]));
}

// broadcast
void CkCheckpointMgr::Checkpoint(const char *dirname, CkCallback cb, bool _requestStatus){
	chkptStartTimer = CmiWallTimer();
	requestStatus = _requestStatus;
	// make dir on all PEs in case it is a local directory
	CmiMkdir(dirname);

	// Create partition directories (if applicable)
	ostringstream dirPath;
	dirPath << dirname;
	if (CmiNumPartitions() > 1) {
		addPartitionDirectory(dirPath);
		CmiMkdir(dirPath.str().c_str());
	}

	// Due to file system issues we have observed, divide checkpoints
	// into subdirectories to avoid having too many files in a single directory.
	// Nodegroups should be checked separately since they could go into
	// different subdirectory.

	// Save current path for later use with nodegroups
	ostringstream dirPathNode;
	dirPathNode << dirPath.str();

	// Create subdirectories
	int mySubDir = CkMyPe() / SUBDIR_SIZE;
	dirPath << "/sub" << mySubDir;
	CmiMkdir(dirPath.str().c_str());

	// Create Nodegroup subdirectory if needed
	if (CkMyRank() == 0) {
		int mySubDirNode = CkMyNode() / SUBDIR_SIZE;
		if (mySubDirNode != mySubDir) {
			dirPathNode << "/sub" << mySubDirNode;
			CmiMkdir(dirPathNode.str().c_str());
		}
	}

	bool success = true;
	if (CkMyPe() == 0) {
    success &= checkpointOne(dirname, cb, requestStatus);
  }

#ifndef CMK_CHARE_USE_PTR
  // only create chare checkpoint file if this PE actually has data
  if (CkpvAccess(chare_objs).size() > 0 || CkpvAccess(vidblocks).size() > 0)
  {
    // save plain singleton chares into Chares.dat
    FILE* fChares = openCheckpointFile(dirname, "Chares", "wb", CkMyPe());
    PUP::toDisk pChares(fChares, PUP::er::IS_CHECKPOINT);
    CkPupChareData(pChares);
    if (pChares.checkError()) success = false;
    if (CmiFclose(fChares) != 0) success = false;
  }
#endif

  // save groups into Groups.dat
  // content of the file: numGroups, GroupInfo[numGroups], _groupTable(PUP'ed),
  // groups(PUP'ed)
  FILE* fGroups = openCheckpointFile(dirname, "Groups", "wb", CkMyPe());
  PUP::toDisk pGroups(fGroups, PUP::er::IS_CHECKPOINT);
  CkPupGroupData(pGroups);
  if (pGroups.checkError()) success = false;
  if (CmiFclose(fGroups) != 0) success = false;

  // save nodegroups into NodeGroups.dat
  // content of the file: numNodeGroups, GroupInfo[numNodeGroups],
  // _nodeGroupTable(PUP'ed), nodegroups(PUP'ed)
  if (CkMyRank() == 0)
  {
    FILE* fNodeGroups = openCheckpointFile(dirname, "NodeGroups", "wb", CkMyNode());
    PUP::toDisk pNodeGroups(fNodeGroups, PUP::er::IS_CHECKPOINT);
    CkPupNodeGroupData(pNodeGroups);
    if (pNodeGroups.checkError()) success = false;
    if (CmiFclose(fNodeGroups) != 0) success = false;
  }

  // DEBCHK("[%d]CkCheckpointMgr::Checkpoint called dirname={%s}\n",CkMyPe(),dirname);
  FILE* datFile = openCheckpointFile(dirname, "arr", "wb", CkMyPe());
  PUP::toDisk p(datFile, PUP::er::IS_CHECKPOINT);
  CkPupArrayElementsData(p);
  if (p.checkError()) success = false;
  if (CmiFclose(datFile) != 0) success = false;

#if ! CMK_DISABLE_SYNC
#if CMK_HAS_SYNC_FUNC
        sync();
#elif CMK_HAS_SYNC
	system("sync");
#endif
#endif
	chkpStatus = success?CK_CHECKPOINT_SUCCESS:CK_CHECKPOINT_FAILURE;
	restartCB = cb;
	DEBCHK("[%d]restartCB installed\n",CkMyPe());

	// Use barrier instead of contribute here:
	// barrier is stateless and multiple calls to it do not overlap.
	barrier(CkCallback(CkReductionTarget(CkCheckpointMgr, SendRestartCB), 0, thisgroup));
	CProxy_CkCheckpointWriteMgr(_sysChkptWriteMgr)[CkMyNode()].FinishedCheckpoint();
}

void CkCheckpointMgr::SendRestartCB(void){
	DEBCHK("[%d]Sending out the cb\n",CkMyPe());
	CkPrintf("Checkpoint to disk finished in %fs, sending out the cb...\n", CmiWallTimer() - chkptStartTimer);
	if(requestStatus)
	{
	  CkCheckpointStatusMsg * m = new CkCheckpointStatusMsg(chkpStatus);
	  restartCB.send(m);
	}
	else
	  restartCB.send();
}

void CkPupROData(PUP::er &p)
{
	int _numReadonlies = 0;
	int _numReadonlyMsgs = 0;
	if (!p.isUnpacking()) _numReadonlies=_readonlyTable.size();

	p|_numReadonlies;

	if (p.isUnpacking()) {
	  if (_numReadonlies != _readonlyTable.size())
	    CkAbort("You cannot add readonlies and restore from checkpoint...");
	}
	for(int i=0;i<_numReadonlies;i++) _readonlyTable[i]->pupData(p);

	// The element id layout of the launch that wrote the checkpoint: hash keys of
	// that width live inside the ids being restored, so it replaces the one
	// computed at this startup.
	ck::objid::pupLayout(p);
	if (!p.isUnpacking()) _numReadonlyMsgs=_readonlyMsgs.size();
        p|_numReadonlyMsgs;
	for(int i=0;i<_numReadonlyMsgs; i++){
		ReadonlyMsgInfo *c = _readonlyMsgs[i];
		CkPupMessage(p,c->pMsg);
	}
}

// handle main chare
void CkPupMainChareData(PUP::er &p, CkArgMsg *args)
{
	int nMains=_mainTable.size();
	DEBCHK("[%d] CkPupMainChareData %s: nMains = %d\n", CkMyPe(),p.typeString(),nMains);
	for(int i=0;i<nMains;i++){  /* Create all mainchares */
		const auto& chareIdx = _mainTable[i]->chareIdx;
		ChareInfo *entry = _chareTable[chareIdx];
		int entryMigCtor = entry->getMigCtor();
		if(entryMigCtor!=-1) {
			Chare* obj;
			if (p.isUnpacking()) {
				DEBCHK("MainChare PUP'ed: name = %s, idx = %d, size = %d\n", entry->name, i, entry->size);
				obj = CkAllocateChare(chareIdx);
				_mainTable[i]->setObj(obj);
				//void *m = CkAllocSysMsg();
#ifndef CMK_CHARE_USE_PTR
				// Chare::Chare takes its slot from currentChareIdx, which the
				// last restored singleton chare left set.
				int callingChareIdx = CkpvAccess(currentChareIdx);
				CkpvAccess(currentChareIdx) = -1;
#endif
				CkInvokeEP(obj, entryMigCtor, args);
#ifndef CMK_CHARE_USE_PTR
				CkpvAccess(currentChareIdx) = callingChareIdx;
#endif
			}
			else 
			 	obj = (Chare *)_mainTable[i]->getObj();
			obj->virtual_pup(p);
		}
	}
	// to update mainchare proxy
	// only readonly variables of Chare Proxy are taken care of here;
	// in general, if chare proxy is contained in some data structure,
	// such as CkCallback, it is user's responsibility to
	// update them after restarting
	if (p.isUnpacking() && CkMyPe()==0)
		bdcastRO();

}

#ifndef CMK_CHARE_USE_PTR

// handle plain non-migratable chare
void CkPupChareData(PUP::er &p)
{
  int i, n = 0;
  if (!p.isUnpacking()) n = CkpvAccess(chare_objs).size();
  p|n;
  for (i=0; i<n; i++) {
        int chare_type = 0;
	if (!p.isUnpacking()) {
		chare_type = CkpvAccess(chare_types)[i];
	}
	p | chare_type;
	bool pup_flag = true;
	if (!p.isUnpacking()) {
	  if(CkpvAccess(chare_objs)[i] == NULL){
	    pup_flag = false;
	  }
	}
	p|pup_flag;
	// A chare's id holds its slot i in chare_objs, so on unpack every slot,
	// present or not, must land at index i: CkCreateLocalChare appends the
	// restored chare, and a chare deleted before the checkpoint is appended
	// as an empty slot.
	if (p.isUnpacking() && CkpvAccess(chare_objs).size() != (size_t)i)
	  CkAbort("Restart: chare slot %d of PE %d would land at index %zu: a chare "
	          "was created on this PE while its singleton chares were being "
	          "restored (for example by a singleton chare's migration constructor "
	          "or pup) [combo P51]. Create it after the restart callback.\n",
	          i, CkMyPe(), CkpvAccess(chare_objs).size());
	if(pup_flag)
	{
	  if (p.isUnpacking()) {
		  int migCtor = _chareTable[chare_type]->migCtor;
		  if(migCtor==-1) {
			  CkAbort("Chare %s needs a migration constructor and PUP'er routine for restart.\n", _chareTable[chare_type]->name);
		  }
		  void *m = CkAllocSysMsg();
		  envelope* env = UsrToEnv((CkMessage *)m);
		  CkCreateLocalChare(migCtor, env);
		  CkFreeSysMsg(m);
	  }
	  Chare *obj = (Chare*)CkpvAccess(chare_objs)[i];
	  obj->virtual_pup(p);
	}
	else if (p.isUnpacking())
	{
	  CkpvAccess(chare_objs).push_back(NULL);
	  CkpvAccess(chare_types).push_back(chare_type);
	}
  }

  if (!p.isUnpacking()) n = CkpvAccess(vidblocks).size();
  p|n;
  for (i=0; i<n; i++) {
	VidBlock *v;
	bool pup_flag = true;
	if (!p.isUnpacking()) {
	  if(CkpvAccess(vidblocks)[i]==NULL)
	  {
	    pup_flag = false;
	  }
	}
	p|pup_flag;
	// A virtual id holds its index i in vidblocks, so as for chare_objs every
	// entry lands at index i on unpack, a deleted chare's as an empty entry.
	if (p.isUnpacking()) {
	  if (CkpvAccess(vidblocks).size() != (size_t)i)
	    CkAbort("Restart: virtual id %d of PE %d would land at index %zu: a chare "
	            "was created on this PE while its singleton chares were being "
	            "restored (for example by a singleton chare's migration "
	            "constructor or pup) [combo P51]. Create it after the restart "
	            "callback.\n",
	            i, CkMyPe(), CkpvAccess(vidblocks).size());
	  CkpvAccess(vidblocks).push_back(pup_flag ? new VidBlock() : NULL);
	}
	if(pup_flag)
	{
	  v = CkpvAccess(vidblocks)[i];
	  v->pup(p);
	}
  }
}
#else
void CkPupChareData(PUP::er &p)
{
   // not implemented
}
#endif

typedef void GroupCreationFn(CkGroupID groupID, int constructorIdx, envelope *env);

static void CkPupPerPlaceData(PUP::er &p, GroupIDTable *idTable, GroupTable *objectTable,
                              unsigned int &numObjects, int constructionMsgType,
                              GroupCreationFn creationFn
                             )
{
  int numGroups = 0, i;

  if (!p.isUnpacking()) {
    numGroups = idTable->size();
  }
  p|numGroups;
  DEBCHK("[%d] CkPupPerPlaceData %s: numGroups = %d\n", CkMyPe(),p.typeString(),numGroups);

  std::vector<GroupInfo> tmpInfo(numGroups);
  if (!p.isUnpacking()) {
    for (i = 0; i < numGroups; i++) {
      tmpInfo[i].gID = (*idTable)[i];
      TableEntry ent = objectTable->find(tmpInfo[i].gID);
      tmpInfo[i].present = ent.getObj() != NULL;
      tmpInfo[i].MigCtor = _chareTable[ent.getcIdx()]->migCtor;
      tmpInfo[i].name = _chareTable[ent.getcIdx()]->name;
      //CkPrintf("[%d] CkPupPerPlaceData: %s group %s \n", CkMyPe(), p.typeString(), tmpInfo[i].name);

      if(tmpInfo[i].MigCtor==-1) {
        CkAbort("(Node)Group %s needs a migration constructor and PUP'er routine for restart.\n", tmpInfo[i].name.c_str());
      }
    }
  }
  p|tmpInfo;

  int maxGroup = 0;
  for (i = 0; i < numGroups; i++) 
  {
    if (!tmpInfo[i].present)
      continue;

    CkGroupID gID = tmpInfo[i].gID;
    if (p.isUnpacking()) {
      int eIdx = tmpInfo[i].MigCtor;
      if (eIdx == -1) {
        CkPrintf("[%d] ERROR> (Node)Group %s's migration constructor is not defined!\n", CkMyPe(), tmpInfo[i].name.c_str());
        CkAbort("Abort");
      }
      void *m = CkAllocSysMsg();
      envelope* env = UsrToEnv((CkMessage *)m);
      env->setMsgtype(constructionMsgType);

      {
        creationFn(gID, eIdx, env);
      }
      if(gID.idx > maxGroup)
          maxGroup = gID.idx;

      CkFreeSysMsg(m);
    }   // end of unPacking
    IrrGroup *gobj = objectTable->find(gID).getObj();


    // if using migration constructor, you'd better have a pup
    gobj->virtual_pup(p);
  }

  if (p.isUnpacking()) {
    if(CkMyPe()==0)
      numObjects = maxGroup+1;
    else
      numObjects = 1;
  }
}

// The name of a group or nodegroup of this PE that has no migration constructor,
// or null.
const char *CkGroupWithoutMigCtor()
{
  auto find = [](const GroupIDTable &ids, GroupTable *table) -> const char * {
    for (const CkGroupID &id : ids) {
      const ChareInfo *c = _chareTable[table->find(id).getcIdx()];
      if (c->migCtor == -1) return c->name;
    }
    return nullptr;
  };
  const char *name = find(*CkpvAccess(_groupIDTable), CkpvAccess(_groupTable));
  return name != nullptr ? name
                         : find(CksvAccess(_nodeGroupIDTable), CksvAccess(_nodeGroupTable));
}

const char *CkGroupRescaleRefusal(const char **name)
{
  auto find = [name](const GroupIDTable &ids, GroupTable *table) -> const char * {
    for (const CkGroupID &id : ids) {
      const IrrGroup *obj = table->find(id).getObj();
      const char *why = obj != nullptr ? obj->ckRescaleRefusal() : nullptr;
      if (why == nullptr) continue;
      *name = _chareTable[table->find(id).getcIdx()]->name;
      return why;
    }
    return nullptr;
  };
  const char *why = find(*CkpvAccess(_groupIDTable), CkpvAccess(_groupTable));
  return why != nullptr ? why : find(CksvAccess(_nodeGroupIDTable), CksvAccess(_nodeGroupTable));
}

void CkPupGroupData(PUP::er &p
  )
{
        CkPupPerPlaceData(p, CkpvAccess(_groupIDTable), CkpvAccess(_groupTable),
                          CkpvAccess(_numGroups), BocInitMsg, &CkCreateLocalGroup
                         );
}

void CkPupNodeGroupData(PUP::er &p
  )
{
          CkPupPerPlaceData(p, &CksvAccess(_nodeGroupIDTable),
                            CksvAccess(_nodeGroupTable), CksvAccess(_numNodeGroups),
                            NodeBocInitMsg, &CkCreateLocalNodeGroup
                           );
}

// handle chare array elements for this processor
void CkPupArrayElementsData(PUP::er &p, int notifyListeners)
{
 	int i;
	// safe in both packing/unpacking at this stage
        int numGroups = CkpvAccess(_groupIDTable)->size();

	// number of array elements on this processor
	int numElements = 0;
	if (!p.isUnpacking()) {
	  ElementCounter  counter;
	  CKLOCMGR_LOOP(mgr->iterate(counter););
          numElements = counter.getCount();
	}
	p|numElements;

	DEBCHK("[%d] CkPupArrayElementsData %s numGroups:%d numElements:%d \n",CkMyPe(),p.typeString(), numGroups, numElements);

	if (!p.isUnpacking())
	{
	  // let CkLocMgr iterate over and store every array element
          CKLOCMGR_LOOP(ElementCheckpointer chk(mgr, p); mgr->iterate(chk););
        }
	else {
	  // loop and create all array elements ourselves
	  //CkPrintf("total chare array cnts: %d\n", numElements);
	  for (int i=0; i<numElements; i++) {
		CkGroupID gID;
		CkArrayIndex idx;
                CmiUInt8 id;
		p|gID;
                p|idx;
                p|id;
		CkLocMgr *mgr = (CkLocMgr*)CkpvAccess(_groupTable)->find(gID).getObj();
		if (notifyListeners){
		  mgr->resume(idx, id, p, true);
		}
                else{
		  mgr->restore(idx, id, p);
		}
	  }
	}
	// finish up
        if (notifyListeners)
        for(i=0;i<numGroups;i++) {
                IrrGroup *obj = CkpvAccess(_groupTable)->find((*CkpvAccess(_groupIDTable))[i]).getObj();
		if (obj)
                  obj->ckJustMigrated();
	}
}

// also used by the in-memory checkpoint, which does not need __FAULT__
#if __FAULT__ || CMK_MEM_CHECKPOINT
int  CkCountArrayElements(){
    int numGroups = CkpvAccess(_groupIDTable)->size();
    int i;
    ElementCounter  counter;
    CKLOCMGR_LOOP(mgr->iterate(counter););
  int numElements = counter.getCount();
    return numElements;
}
#endif

void CkPupProcessorData(PUP::er &p)
{
    // save readonlys, and callback BTW
    if(CkMyRank()==0) {
        CkPupROData(p);
    }

    // save mainchares into MainChares.dat
    if(CkMyPe()==0) {
      CkPupMainChareData(p, NULL);
    }
	
    // save non-migratable chare
    CkPupChareData(p);

    // save groups 
    CkPupGroupData(p);

    // save nodegroups
    if(CkMyRank()==0) {
        CkPupNodeGroupData(p);
    }

    // pup array elements
    CkPupArrayElementsData(p);
}

// called only on pe 0
static bool checkpointOne(const char* dirname, CkCallback& cb, bool requestStatus){
	CmiAssert(CkMyPe()==0);
	
	// save readonlys, and callback BTW
	FILE* fRO = openCheckpointFile(dirname, "RO", "wb", -1);
	PUP::toDisk pRO(fRO, PUP::er::IS_CHECKPOINT);
	int _numPes = CkNumPes();
	pRO|_numPes;
	int _numNodes = CkNumNodes();

	pRO|_numNodes;
	pRO|cb;
	CkPupROData(pRO);
	pRO|requestStatus;

	if(pRO.checkError())
	{
	  return false;
	}

	if(CmiFclose(fRO)!=0)
	{
	  return false;
	}

	// The address range Isomalloc managed, so that a restart with another
	// process count unpacks the checkpointed thread stacks and heaps at the
	// same addresses (CmiIsomallocInitExtent reads it from +restart's directory).
	if (!CmiIsomallocWriteRegion(getCheckpointFileName(dirname, "Isomalloc").c_str()))
	{
	  return false;
	}

	// save mainchares into MainChares.dat
	{
		FILE* fMain = openCheckpointFile(dirname, "MainChares", "wb", -1);
		PUP::toDisk pMain(fMain, PUP::er::IS_CHECKPOINT);
		CkPupMainChareData(pMain, NULL);
		if(pMain.checkError())
		{
		  return false;
		}
		if(CmiFclose(fMain) != 0)
		{
		  return false;
		}
	}
	return true;
}

void CkRemoveArrayElements()
{
  int i;
  int numGroups = CkpvAccess(_groupIDTable)->size();
  CKLOCMGR_LOOP(mgr->flushAllRecs(););
/*  GroupTable *gTbl = CkpvAccess(_groupTable);
  for(i=0; i<numGroups; i++){
    IrrGroup *obj = CkpvAccess(_groupTable)->find((*CkpvAccess(_groupIDTable))[i]).getObj();
    if(obj->isLocMgr()) {
	CkLocMgr *mgr = (CkLocMgr *)obj;
	mgr->flushAllRecs();
    }
  }*/
}

/*
void CkTestArrayElements()
{
  int i;
  int numGroups = CkpvAccess(_groupIDTable)->size();
  //CKLOCMGR_LOOP(mgr->flushAllRecs(););
  GroupTable *gTbl = CkpvAccess(_groupTable);
  for(i=0; i<numGroups; i++){
    IrrGroup *obj = CkpvAccess(_groupTable)->find((*CkpvAccess(_groupIDTable))[i]).getObj();
    CkPrintf("An object at [%d]: %p | isLocMgr: %d\n", i, obj, obj->isLocMgr());
  }
}
*/

void CkStartCheckpoint(const char* dirname, const CkCallback& cb, bool requestStatus,
                       int writersPerNode)
{
  if (cb.isInvalid())
    CkAbort("callback after checkpoint is not set properly");

  if (cb.containsPointer())
    CkAbort("Cannot restart from a callback based on a pointer");

  CkPrintf("[%d] Checkpoint starting in %s\n", CkMyPe(), dirname);

  // hand over to checkpoint managers for per-processor checkpointing
  CProxy_CkCheckpointWriteMgr(_sysChkptWriteMgr)
      .Checkpoint(dirname, cb, requestStatus, writersPerNode);
}

/**
  * Restart: There's no such object as restart manager is created
  *          because a group cannot restore itself anyway.
  *          The mechanism exists as converse code and get invoked by
  *          broadcast message.
  **/

CkCallback globalCb;
void CkRestartMain(const char* dirname, CkArgMsg *args){
	int i;
	
        if (CmiMyRank() == 0) {
          _inrestart = true;
          _restarted = true;
          CkMemCheckPT::inRestarting = true;
        }

	// restore readonlys
	FILE* fRO = openCheckpointFile(dirname, "RO", "rb", -1);
	int _numPes = -1;
	PUP::fromDisk pRO(fRO, PUP::er::IS_CHECKPOINT);
	pRO|_numPes;
	int _numNodes = -1;
	pRO|_numNodes;
	pRO|globalCb;
	if (CmiMyRank() == 0) CkPupROData(pRO);
	bool requestStatus = false;
	pRO|requestStatus;
	CmiFclose(fRO);
	DEBCHK("[%d]CkRestartMain: readonlys restored\n",CkMyPe());
        _oldNumPes = _numPes;

	CmiNodeBarrier();

#ifndef CMK_CHARE_USE_PTR
        // restore chares only when number of pes is the same
        if (CkNumPes() == _numPes)
        {
          // A chare checkpoint file only exists when the PE actually contained singleton
          // chares at checkpoint time, so check to see if the file exists before trying
          // to restore
          std::string filename = getCheckpointFileName(dirname, "Chares", CkMyPe());
          FILE* fChares = CmiFopen(filename.c_str(), "rb");
          if (fChares)
          {
            PUP::fromDisk pChares(fChares, PUP::er::IS_CHECKPOINT);
            // Restored chares and virtual ids keep their indices, so both
            // tables must still be empty.
            if (!CkpvAccess(chare_objs).empty() || !CkpvAccess(vidblocks).empty())
              CkAbort("Restart: PE %d has %zu singleton chares and %zu virtual ids "
                      "created before its singleton chares were restored "
                      "[combo P51]. Create chares after the restart callback.\n",
                      CkMyPe(),
                      CkpvAccess(chare_objs).size(), CkpvAccess(vidblocks).size());
            CkPupChareData(pChares);
            CmiFclose(fChares);
            _chareRestored = true;
          }
        }
#endif

        // Restore mainchares on PE 0, after the singleton chares: a mainchare's
        // migration constructor may create a singleton chare (ChaNGa's does), and
        // its virtual id must take the index after the restored ones.
        if (CkMyPe() == 0)
        {
          FILE* fMain = openCheckpointFile(dirname, "MainChares", "rb");
          if (fMain)
          {
            PUP::fromDisk pMain(fMain, PUP::er::IS_CHECKPOINT);
            CkPupMainChareData(pMain, args);
            CmiFclose(fMain);
            DEBCHK("[%d]CkRestartMain: mainchares restored\n", CkMyPe());
          }
        }

	// restore groups
	// content of the file: numGroups, GroupInfo[numGroups], _groupTable(PUP'ed), groups(PUP'ed)
	// restore from PE0's copy if shrink/expand
	FILE* fGroups = openCheckpointFile(dirname, "Groups", "rb",
                                     (CkNumPes() == _numPes) ? CkMyPe() : 0);
	PUP::fromDisk pGroups(fGroups, PUP::er::IS_CHECKPOINT);
    CkPupGroupData(pGroups);
	CmiFclose(fGroups);

	// restore nodegroups
	// content of the file: numNodeGroups, GroupInfo[numNodeGroups], _nodeGroupTable(PUP'ed), nodegroups(PUP'ed)
	if(CkMyRank()==0){
                FILE* fNodeGroups = openCheckpointFile(dirname, "NodeGroups", "rb",
                                                       (CkNumNodes() == _numNodes) ? CkMyNode() : 0);
                PUP::fromDisk pNodeGroups(fNodeGroups, PUP::er::IS_CHECKPOINT);
        CkPupNodeGroupData(pNodeGroups);
		CmiFclose(fNodeGroups);
	}

	// for each location, restore arrays
	//DEBCHK("[%d]Trying to find location manager\n",CkMyPe());
	DEBCHK("[%d]Number of PE: %d -> %d\n",CkMyPe(),_numPes,CkNumPes());
	if(CkMyPe() < _numPes) 	// in normal range: restore, otherwise, do nothing
          for (i=0; i<_numPes;i++) {
            if (i%CkNumPes() == CkMyPe()) {
              FILE *datFile = openCheckpointFile(dirname, "arr", "rb", i);
	      PUP::fromDisk  p(datFile, PUP::er::IS_CHECKPOINT);
	      CkPupArrayElementsData(p);
	      CmiFclose(datFile);
            }
	  }

	// _inrestart is one flag per process, and CkLocMgr::pup reads it while a PE
	// restores its groups (CkPupGroupData above): clear it only once every PE of
	// the process is past that, as it was set before the barrier after the
	// readonlys. It is cleared before _initDone, not after: _initDone runs the
	// messages buffered during startup, and one creating a group (sent by the
	// program once PE 0 has delivered the restart callback) would abort in
	// Group::Group while _inrestart is set (ckreduction.C).
	CmiNodeBarrier();
	if (CmiMyRank() == 0) _inrestart = false;

	// Every PE finishes its own initialization here. The other ranks of a
	// process used to rely on the readonly broadcast from PE 0
	// (bdcastRO -> _roRestartHandler) to reach _initDone. On
	// reconverse that broadcast is relayed to the ranks of a remote process by the
	// process's rank 0, inside a handler, and rank 0 was already blocked in the first
	// node barrier of its own _initDone waiting for those very ranks: a deadlock
	// whenever a process had more than one PE (charm #4018).
	_initDone();
	CkMemCheckPT::inRestarting = false;
	if(CkMyPe()==0) {
		CmiPrintf("[%d]CkRestartMain done. sending out callback.\n",CkMyPe());
		if(requestStatus)
		{
		  CkCheckpointStatusMsg * m = new CkCheckpointStatusMsg(CK_CHECKPOINT_SUCCESS);
		  globalCb.send(m);
		}
		else
		{
		  globalCb.send();
		}
	}
}

// Main chare: initialize system checkpoint manager
class CkCheckpointInit : public Chare {
public:
  CkCheckpointInit(CkArgMsg *msg) {
    _sysChkptWriteMgr = CProxy_CkCheckpointWriteMgr::ckNew();
    _sysChkptMgr = CProxy_CkCheckpointMgr::ckNew();
    delete msg;
  }
  CkCheckpointInit(CkMigrateMessage *m) {delete m;}
};

#include "CkCheckpoint.def.h"
#include "CkCheckpointStatus.def.h"
