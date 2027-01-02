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
#include <climits>
#include <sstream>
using std::ostringstream;
#include <errno.h>
#include "charm++.h"
#include "ck.h"
#include "ckcheckpoint.h"
#include "cksingleton.h"
#include "pup_stl.h"
#include "lbdb.h"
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

// On this PE: migrateMe requests sent and handled, array elements sent and received,
// notices sent to and handled by a singleton chare's home (cksingleton.C).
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
  static int firstPE() { return CkNodeFirst(CkMyNode()); }  // a rescale can change it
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

  bool busy() const { return inProgress; }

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
    for (int pe = firstPE(); pe < firstPE() + nodeSize; pe++)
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
                 "migrating, zero-copy post messages waiting for their buffers or in "
                 "flight, or singleton chares being created or deleted); the checkpoint "
                 "is written once none is.\n", started - finished);
      }
      CcdCallFnAfter(recount, nullptr, migrationWaitDelayMs);
      migrationWaitDelayMs = std::min(2.0 * migrationWaitDelayMs, 100.0);
    }
    else CProxy_CkCheckpointMgr(_sysChkptMgr).CountMigrations();
  }

  void Write()
  {
    for (index = firstPE(); index < firstPE() + numWriters; index++)
      CProxy_CkCheckpointMgr(_sysChkptMgr)[index].Checkpoint(dirname.c_str(), cb, requestStatus);
  }

  void FinishedCheckpoint()
  {
    numComplete++;

    // If there's another PE to kick off, do so
    if (index < firstPE() + nodeSize)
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

bool CkDiskCheckpointInProgress()
{
  return CProxy_CkCheckpointWriteMgr(_sysChkptWriteMgr).ckLocalBranch()->busy();
}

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

  // save singleton chares into Chares.dat; if this PE has none, remove the file
  // of an earlier checkpoint in the directory
  if (CkLocalSingletons() == 0) remove(getCheckpointFileName(dirname, "Chares", CkMyPe()).c_str());
  else {
    FILE* fChares = openCheckpointFile(dirname, "Chares", "wb", CkMyPe());
    PUP::toDisk pChares(fChares, PUP::er::IS_CHECKPOINT);
    CkPupChareData(pChares);
    if (pChares.checkError()) success = false;
    if (CmiFclose(fChares) != 0) success = false;
  }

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

	// Before the barrier, so that the callback finds no checkpoint in progress.
	auto *writer = CProxy_CkCheckpointWriteMgr(_sysChkptWriteMgr).ckLocalBranch();
	CmiLock(writer->__nodelock);
	writer->FinishedCheckpoint();
	CmiUnlock(writer->__nodelock);

	// Use barrier instead of contribute here:
	// barrier is stateless and multiple calls to it do not overlap.
	barrier(CkCallback(CkReductionTarget(CkCheckpointMgr, SendRestartCB), 0, thisgroup));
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

extern const char* const CmiCommitID;
bool _ckptTestOtherBuild = false;  // +checkpoint_test_other_build (init.C): inverts the hash read

// First in RO.dat and in every CkPupROData: a file written by a build without it
// starts with its PE count or its readonly count instead.
static const int IDENTITY_MARKER = 0x4F424A34;  // "OBJ4"

// Build options and sizes that change what pup methods write.
static std::vector<std::pair<const char*, int>> layoutOptions()
{
  return {
#if CMK_ERROR_CHECKING
      {"error checking", 1},
#else
      {"error checking", 0},
#endif
#if CMK_LBDB_ON
      {"load balancing", 1},
#else
      {"load balancing", 0},
#endif
#if CMK_MEM_CHECKPOINT
      {"in-memory checkpoint", 1},
#else
      {"in-memory checkpoint", 0},
#endif
#if CMK_GRID_QUEUE_AVAILABLE
      {"grid queue", 1},
#else
      {"grid queue", 0},
#endif
#ifdef CMK_CHARE_USE_PTR
      {"chare pointers", 1},
#else
      {"chare pointers", 0},
#endif
#ifdef BINOMIAL_TREE
      {"binomial reduction tree", 1},
#else
      {"binomial reduction tree", 0},
#endif
#if CMK_AMPI_WITH_ROMIO
      {"AMPI with ROMIO", 1},
#else
      {"AMPI with ROMIO", 0},
#endif
#if CMK_GPU
      {"GPU", 1},
#else
      {"GPU", 0},
#endif
#if CMK_LB_CPUTIMER
      {"LB CPU timer", 1},
#else
      {"LB CPU timer", 0},
#endif
#if CMK_LB_USER_DATA
      {"LB user data", 1},
#else
      {"LB user data", 0},
#endif
#if COMPRESS_LDB
      {"compressed LB data", 1},
#else
      {"compressed LB data", 0},
#endif
      {"LB time bytes", (int)sizeof(LBRealType)},
      {"refnum bytes", (int)sizeof(CMK_REFNUM_TYPE)},
      {"array index ints", CK_ARRAYINDEX_MAXLEN},
      {"array listener ints", CK_ARRAYLISTENER_MAXLEN},
      {"envelope bytes", (int)sizeof(envelope)},
      {"collection bits", (int)ck::ObjID::bits::COLLECTION_BITS},
      {"wide collection bits", (int)ck::ObjID::bits::WIDE_COLLECTION_BITS},
  };
}

// FNV-1a over what the program registered, in registration order: checkpoints
// hold entry, chare, message and reducer numbers and readonly bytes.
static CmiUInt8 registrationHash()
{
  CmiUInt8 h = 0xcbf29ce484222325ULL;
  auto addBytes = [&h](const void* bytes, size_t n) {
    const unsigned char* b = (const unsigned char*)bytes;
    for (size_t i = 0; i < n; ++i)
    {
      h ^= b[i];
      h *= 0x100000001b3ULL;
    }
  };
  auto addInt = [&](CmiInt8 v) { addBytes(&v, sizeof(v)); };
  auto addName = [&](const char* s) {
    if (s == nullptr) s = "";
    addBytes(s, strlen(s) + 1);
  };
  addInt(_entryTable.size());
  for (size_t i = 0; i < _entryTable.size(); ++i)
  {
    const EntryInfo* e = _entryTable[i];
    addName(e ? e->name : nullptr);
    addInt(e ? e->chareIdx : -1);
    addInt(e ? e->msgIdx : -1);
  }
  addInt(_chareTable.size());
  for (size_t i = 0; i < _chareTable.size(); ++i)
  {
    const ChareInfo* c = _chareTable[i];
    addName(c ? c->name : nullptr);
    addInt(c ? (CmiInt8)c->size : -1);
    addInt(c ? c->chareType : -1);
    // A CkDyn class registered with 0 dimensions takes its count at run time
    // (noteDims, ckdyn.C).
    addInt(c ? (c->isDynamic ? -2 : c->ndims) : -1);
  }
  addInt(_msgTable.size());
  for (size_t i = 0; i < _msgTable.size(); ++i)
  {
    addName(_msgTable[i] ? _msgTable[i]->name : nullptr);
    addInt(_msgTable[i] ? (CmiInt8)_msgTable[i]->size : -1);
  }
  addInt(_readonlyTable.size());
  for (size_t i = 0; i < _readonlyTable.size(); ++i)
  {
    const ReadonlyInfo* r = _readonlyTable[i];
    addName(r->name);
    addName(r->type);
    addInt(r->size);
  }
  addInt(_readonlyMsgs.size());
  for (size_t i = 0; i < _readonlyMsgs.size(); ++i)
  {
    addName(_readonlyMsgs[i]->name);
    addName(_readonlyMsgs[i]->type);
  }
  // An unnamed reducer hashes as its index, so two unnamed custom reducers that
  // trade places are not detected.
  const std::vector<const char*> reducers = CkReduction::reducerNames();
  addInt(reducers.size());
  for (size_t i = 0; i < reducers.size(); ++i)
    addName(reducers[i] ? reducers[i] : ("(unnamed reducer " + std::to_string(i) + ")").c_str());
  return h;
}

// The build identity as text, one item a line. A process that joins at a rescale
// is refused before its admission if its text is not the job's
// (CmiRescaleSetIdentity), so no process of another build unpacks PE 0's state.
std::string _ckBuildIdentity()
{
  std::string s = std::string("Charm++ ") + CmiCommitID + "\n";
  for (const auto& o : layoutOptions())
    s += std::string(o.first) + " " + std::to_string(o.second) + "\n";
  char hash[17];
  snprintf(hash, sizeof(hash), "%016llx", (unsigned long long)registrationHash());
  return s + "program with registrations " + hash + "\n";
}

// A restart refuses another build's checkpoint before reading anything else. A
// process that joins had the job's identity at its start, and rescaleRefusal
// refuses a request after a late registration (P84).
static void refuseBuild(const std::string& why)
{
  if (_ckRescaleJoining())
    CkAbort("This process cannot join the job: %s.\n", why.c_str());
  CkAbort("%s. Restart with the program and Charm++ build that wrote the"
          " checkpoint.\n", why.c_str());
}

static std::string describeOptions(const std::vector<int>& theirs, const std::vector<int>& ours,
                                   const std::vector<std::pair<const char*, int>>& names)
{
  if (theirs.size() != ours.size()) return "a different set of options";
  std::string d;
  for (size_t i = 0; i < ours.size(); ++i)
    if (theirs[i] != ours[i])
      d += (d.empty() ? "" : "; ") + std::string(names[i].first) + " " +
           std::to_string(theirs[i]) + " there, " + std::to_string(ours[i]) + " here";
  return d;
}

// The marker, the Charm++ commit, the build options and the program's
// registrations: a checkpoint restarts only with the program and Charm++ build
// that wrote it.
static void pupBuildIdentity(PUP::er& p)
{
  int marker = IDENTITY_MARKER;
  p | marker;
  if (p.isUnpacking() && marker != IDENTITY_MARKER)
    refuseBuild("Checkpoint was written by another Charm++ build (one that did not record"
                " its build); this build cannot restore it");
  std::string commit = CmiCommitID;
  p | commit;
  if (p.isUnpacking() && commit != CmiCommitID)
    refuseBuild(std::string("Checkpoint was written by Charm++ ") + commit +
                "; this program uses Charm++ " + CmiCommitID);
  const std::vector<std::pair<const char*, int>> named = layoutOptions();
  std::vector<int> ours;
  for (const auto& o : named) ours.push_back(o.second);
  std::vector<int> options = ours;
  p | options;
  if (p.isUnpacking() && options != ours)
  {
    const std::string d = describeOptions(options, ours, named);
    refuseBuild("Checkpoint was written by Charm++ " + commit + " built with different options"
                    " (error checking or another option that changes the checkpoint layout: " +
                    d + ")");
  }
  const CmiUInt8 current = registrationHash();
  CmiUInt8 hash = current;
  p | hash;
  if (p.isUnpacking() && hash != (_ckptTestOtherBuild ? ~current : current))
    refuseBuild("Checkpoint was written with the same Charm++ commit (" + commit +
                    ") and options, but the program's entry methods, chares, messages,"
                    " readonlies or reducers differ from this program's, or classes were"
                    " registered after start-up (CkDyn late registration)");
}

// The readonlies, the element id layout and the readonly messages.
static void pupReadonlies(PUP::er &p)
{
	int _numReadonlies = 0;
	int _numReadonlyMsgs = 0;
	if (!p.isUnpacking()) _numReadonlies=_readonlyTable.size();

	p|_numReadonlies;

	// The build identity, read first, covers both readonly counts.
	CkAssert(!p.isUnpacking() || _numReadonlies == (int)_readonlyTable.size());
	for(int i=0;i<_numReadonlies;i++) _readonlyTable[i]->pupData(p);

	// The element id layout of the launch that wrote the checkpoint: hash keys of
	// that width live inside the ids being restored, so it replaces the one
	// computed at this startup.
	ck::objid::pupLayout(p);
	if (!p.isUnpacking()) _numReadonlyMsgs=_readonlyMsgs.size();
        p|_numReadonlyMsgs;
	CkAssert(!p.isUnpacking() || _numReadonlyMsgs == (int)_readonlyMsgs.size());
	for(int i=0;i<_numReadonlyMsgs; i++){
		ReadonlyMsgInfo *c = _readonlyMsgs[i];
		CkPupMessage(p,c->pMsg);
	}
}

void CkPupROData(PUP::er &p)
{
	pupBuildIdentity(p);
	pupReadonlies(p);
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
				CkPupScope scope(CK_PUP_MAIN_CTOR);
				DEBCHK("MainChare PUP'ed: name = %s, idx = %d, size = %d\n", entry->name, i, entry->size);
				obj = CkAllocateChare(chareIdx);
				_mainTable[i]->setObj(obj);
				//void *m = CkAllocSysMsg();
				CkInvokeEP(obj, entryMigCtor, args);
			}
			else 
			 	obj = (Chare *)_mainTable[i]->getObj();
			CkPupScope scope(chareIdx);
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

typedef void GroupCreationFn(CkGroupID groupID, int constructorIdx, envelope *env);

// The number that this place (PE or process) gives to the next group it creates
// after a restart: past those in the restored ids that _getGroupIdx can make here
// (for PE 0 the ids themselves), also when the number of places has changed.
static unsigned int nextGroupNumber(const std::vector<GroupInfo> &groups, int place,
                                    int numPlaces)
{
  int next = 1;
  const int first = place == 0 ? 0 : -_getGroupIdx(numPlaces, place, 0);
  const int count = place == 0 ? INT_MAX : -_getGroupIdx(numPlaces, 1, 0);
  for (const GroupInfo &g : groups)
  {
    const int number = (place == 0 ? g.gID.idx : -g.gID.idx) - first;
    if (number >= next && number < count) next = number + 1;
  }
  return next;
}

static void CkPupPerPlaceData(PUP::er &p, GroupIDTable *idTable, GroupTable *objectTable,
                              unsigned int &numObjects, int constructionMsgType,
                              GroupCreationFn creationFn, int place, int numPlaces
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

      // a destroyed group is saved as not present and needs none
      if (tmpInfo[i].present && tmpInfo[i].MigCtor == -1) {
        CkAbort("(Node)Group %s needs a migration constructor and PUP'er routine for restart.\n", tmpInfo[i].name.c_str());
      }
    }
  }
  p|tmpInfo;

  if (p.isUnpacking()) numObjects = nextGroupNumber(tmpInfo, place, numPlaces);

  for (i = 0; i < numGroups; i++) 
  {
    if (!tmpInfo[i].present)
      continue;

    CkGroupID gID = tmpInfo[i].gID;
    const int eIdx = tmpInfo[i].MigCtor;
    if (p.isUnpacking()) {
      if (eIdx == -1) {
        CkPrintf("[%d] ERROR> (Node)Group %s's migration constructor is not defined!\n", CkMyPe(), tmpInfo[i].name.c_str());
        CkAbort("Abort");
      }
    }
    CkPupScope scope(_entryTable[eIdx]->chareIdx);
    if (p.isUnpacking()) {
      void *m = CkAllocSysMsg();
      envelope* env = UsrToEnv((CkMessage *)m);
      env->setMsgtype(constructionMsgType);

      {
        creationFn(gID, eIdx, env);
      }
      CkFreeSysMsg(m);
    }   // end of unPacking
    IrrGroup *gobj = objectTable->find(gID).getObj();


    // if using migration constructor, you'd better have a pup
    gobj->virtual_pup(p);
  }
}

// The name of a group or nodegroup of this PE, not destroyed, that has no
// migration constructor, or null.
const char *CkGroupWithoutMigCtor()
{
  auto find = [](const GroupIDTable &ids, GroupTable *table) -> const char * {
    for (const CkGroupID &id : ids) {
      TableEntry &ent = table->find(id);
      if (ent.getObj() == nullptr) continue;
      const ChareInfo *c = _chareTable[ent.getcIdx()];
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
                          CkpvAccess(_numGroups), BocInitMsg, &CkCreateLocalGroup, CkMyPe(), CkNumPes()
                         );
}

void CkPupNodeGroupData(PUP::er &p
  )
{
          CkPupPerPlaceData(p, &CksvAccess(_nodeGroupIDTable),
                            CksvAccess(_nodeGroupTable), CksvAccess(_numNodeGroups),
                            NodeBocInitMsg, &CkCreateLocalNodeGroup, CkMyNode(), CkNumNodes()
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
	pupBuildIdentity(pRO);
	int _numPes = CkNumPes();
	pRO|_numPes;
	int _numNodes = CkNumNodes();

	pRO|_numNodes;
	pRO|cb;
	pupReadonlies(pRO);
	pRO|requestStatus;
	CkSingletonSaveKeys(pRO);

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
  CKLOCMGR_LOOP(mgr->flushAllRecs(););
}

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
	pupBuildIdentity(pRO);
	pRO|_numPes;
	int _numNodes = -1;
	pRO|_numNodes;
	pRO|globalCb;
	if (CmiMyRank() == 0) pupReadonlies(pRO);
	bool requestStatus = false;
	pRO|requestStatus;
	if (CkpvAccess(_singletons).nextSerial != 1)
	  CkAbort("Restart: singleton chares were created on PE %d before its singleton chares "
	          "were restored [combo P51]. Create chares after the restart callback.\n", CkMyPe());
	// Chares created from here on get keys that the checkpointed run did not use.
	if (CmiMyRank() == 0) CkSingletonRestoreKeys(fRO, _numPes);
	CmiFclose(fRO);
	DEBCHK("[%d]CkRestartMain: readonlys restored\n",CkMyPe());
        _oldNumPes = _numPes;

	CmiNodeBarrier();

        // restore chares only when number of pes is the same
        if (CkNumPes() == _numPes)
        {
          // There is no file for a PE without singleton chares.
          std::string filename = getCheckpointFileName(dirname, "Chares", CkMyPe());
          FILE* fChares = CmiFopen(filename.c_str(), "rb");
          if (fChares)
          {
            PUP::fromDisk pChares(fChares, PUP::er::IS_CHECKPOINT);
            CkPupChareData(pChares);
            CmiFclose(fChares);
            _chareRestored = true;
          }
        }

        // Restore mainchares on PE 0, after the singleton chares: a mainchare's
        // migration constructor may create a singleton chare or use a restored one
        // (ChaNGa's does the first).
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
