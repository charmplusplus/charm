/*
 * No-restart rescale: the rescale point's order and handler, and the end of
 * the survivor pass. See doc/internals/rescale.md.
 */
#include "charm++.h"
#include "ckrescale.h"
#include "ckcallback-ccs.h"
#include "ckcheckpoint.h"
#include "persistent.h"
#include "qd.h"
#include "spanningTree.h"
#include "LBManager.h"
#include "cksyncbarrier.h"
#include "ckpersistent-impl.h"
#include "cksingleton.h"
#include "TopoManager.h"
#include <algorithm>

// init.C
bool _ckExitStarted();
bool _ckInitDone();
bool _ckInCkExit();
void _ckReleaseHeldExit();
extern bool _ckRescalable;
void _initDone();
extern int _ringtoken;
long CkArrayHeldMessages();  // ckarray.C: this PE's
extern CmiSpanningTreeInfo *_topoTree;
#if CMK_GPU
int CkDeviceChannelCount();
#endif

int _ckRescalePointHandlerIdx;
int _ckRescaleStateHandlerIdx;

namespace {

// The order of a rescale point: a Converse message, which quiescence
// detection does not count.
struct RescalePointMsg {
  char header[CmiMsgHeaderSizeBytes];
  int joining;   // the number of processes to take in
  int numKeep;   // the length of keep: CkNumPes(), or 0 when every PE stays
  char keep[1];  // nonzero for a PE that stays
};

// What a PE that joins gets from PE 0; the PUP::er data follows.
struct RescaleStateMsg {
  char header[CmiMsgHeaderSizeBytes];
  int startNode, startCount;  // g_startNode and g_startCount
  int barrierEpoch;           // CkSyncBarrier's
  int resumeEpoch;            // LBManager's
  int lbIndex;                // LBManager's current balancer
  int centralPe;              // +LBCentPE's, in the present numbering
  int syncResume;             // _lb_args': CkLBSetAsync(true) leaves it set
  int regionMessages;         // +region_messages
  size_t size;
};

// The rescale point being reached changes the set of PEs, and removes some
// (every process).
bool g_changes = false;
bool g_removes = false;
bool g_leaves = false;  // ... this one among them
std::vector<char> g_keep;  // the PEs that stay, if g_removes
bool g_renumbers = false;  // ... and gives this one another number
bool g_joining = false;    // _ckRescaleJoining

int g_oldNode = 0, g_oldCount = 0;       // set at each point
int g_startNode = -1, g_startCount = 0;  // set at the first point that changes the PEs
int g_groupNode = -1;                    // _ckRescaleGroupNode, if it differs
int g_nextStartNode = 0;                 // PE 0: for the next process that joins

// PE 0: a rescale point is ordered, whether a rescale request ordered it
// (_ckRescaleOrderRequestPoint), and the callback for its outcome.
bool g_ordered = false;
bool g_forRequest = false;
CkCallback g_done;
// PE 0: the done of a CkRescaleOrderPoint call made during a request's
// rescale point, sent with CK_RESCALE_POSTPONED when that point ends.
bool g_waiting = false;
CkCallback g_waitingDone;

// PE 0: the rescale point was carried out or postponed. Every mark is cleared
// before the callbacks are sent: one that runs inline may order again.
void finishOrder(int outcome) {
  g_ordered = false;
  g_forRequest = false;
  _ckReleaseHeldExit();
  CkCallback done = g_done;
  g_done = CkCallback(CkCallback::ignore);
  const bool waiting = g_waiting;
  CkCallback waitingDone = g_waitingDone;
  g_waiting = false;
  g_waitingDone = CkCallback(CkCallback::ignore);
  done.send(CkDataMsg::buildNew(sizeof(int), &outcome));
  if (waiting) {
    const int postponed = CK_RESCALE_POSTPONED;
    waitingDone.send(CkDataMsg::buildNew(sizeof(int), &postponed));
  }
}

// Charm++'s entries in the rescale point's vote. See doc/internals/rescale.md,
// "Charm++'s check at the rescale point".
const int kCheckKinds[] = {CMI_RESCALE_POINT_OPEN, CMI_RESCALE_POINT_PAIR,
                           CMI_RESCALE_POINT_OPEN, CMI_RESCALE_POINT_OPEN,
                           CMI_RESCALE_POINT_PAIR, CMI_RESCALE_POINT_OPEN,
                           CMI_RESCALE_POINT_PAIR, CMI_RESCALE_POINT_OPEN,
                           CMI_RESCALE_POINT_OPEN, CMI_RESCALE_POINT_OPEN,
                           CMI_RESCALE_POINT_OPEN};
const char *const kCheckNames[] = {"reduction rounds", "reduction messages",
                                   "section contributions", "migration holds",
                                   "migrations and post messages",
                                   "regions and channels",
                                   "entry method messages",
                                   "quiescence detection",
                                   "sections",
                                   "elements or singleton chares",
                                   "held array messages"};
const int kCheckEntries = sizeof(kCheckKinds) / sizeof(kCheckKinds[0]);

// Fills this process's values, in the order of kCheckKinds. Reads only.
void pointCheck(long *v) {
  // One started after the step counted them.
  if (g_changes && CkDiskCheckpointInProgress()) _ckRescaleCheckpointAbort("rescale point");
  const CkReductionCounts &r = CkpvAccess(_ckReductionCounts);
  long long started, finished;
  CkMigrationCounts(&started, &finished);
  v[0] = CkReductionOpenRounds();
  v[1] = r.sent;
  v[2] = r.handled;
  v[3] = r.sectionContributed - r.sectionReduced;
  v[4] = CkMigrationHeldRecords();
  v[5] = (long)started;
  v[6] = (long)finished;
  // One entry for the three.
  int refused[3];
  _ckRescaleRefusedState(refused);
  v[7] = refused[0] + refused[1] + refused[2];
  // Checked only when the PEs change: a message that is still counted would be
  // lost or would name PEs by old numbers, and the counts start again from zero.
  QdState *qd = CpvAccess(_qd);
  v[8] = g_changes ? (long)qd->getCreated() : 0;
  v[9] = g_changes ? (long)qd->getProcessed() : 0;
  v[10] = g_changes && qd->active();
  v[11] = g_removes ? CkSectionsRefusingRemoval(g_keep) : 0;
  if (g_leaves) v[11] += CkSectionsChanged();
  // One can have arrived after the step counted them.
  char what[128];
  long buffered = 0;
  v[12] = g_leaves ? CkLocalElements(what, sizeof(what), &buffered) : 0;
  if (g_leaves || g_renumbers) v[12] += CkLocalSingletons();
  // For elements not found yet: lost with this PE, or with the element's old home.
  v[13] = g_changes ? CkArrayHeldMessages() : 0;
}

// Does nothing once PE 0 has started the exit or held an exit request.
void orderPoint(const CkCallback &done, bool forRequest,
                const std::vector<char> &keep = {}, int joining = 0) {
  CkAssert(!g_ordered);
  if (_ckExitStarted()) return;
  g_ordered = true;
  g_forRequest = forRequest;
  g_done = done;
  const int size = sizeof(RescalePointMsg) + keep.size();
  RescalePointMsg *m = (RescalePointMsg *)CmiAlloc(size);
  m->joining = joining;
  m->numKeep = keep.size();
  std::copy(keep.begin(), keep.end(), m->keep);
  CmiSetHandler(m, _ckRescalePointHandlerIdx);
  CmiSyncBroadcastAllAndFree(size, (char *)m);
}

} // namespace

void _ckRescaleInit() {
  if (_ckRescalable && CmiMyRank() == 0)
    CmiRescaleSetPointCheck(kCheckEntries, kCheckKinds, kCheckNames, pointCheck);
}

int CkRescaleWaiting() { return CmiRescaleWaiting(); }

int _ckRescaleGroupNode() { return g_groupNode >= 0 ? g_groupNode : _ckRescaleStartNode(); }
int _ckRescaleOldNode() { return g_oldNode; }
bool _ckRescaleJoining() { return g_joining; }
bool _ckRescaleMoved() { return g_startNode >= 0; }
int _ckRescaleStartNode() { return g_startNode >= 0 ? g_startNode : CmiMyNode(); }
int _ckRescaleStartCount() { return g_startNode >= 0 ? g_startCount : CmiNumNodes(); }

bool CkRescalable() { return CmiRescaleRefusal() == nullptr; }

void _ckRescaleCheckpointAbort(const char *where) {
  CkAbort("Rescale: a disk checkpoint is in progress at the load balancing step that "
          "carries a rescale request, found at the %s [combo P76]: with +rescalable, start a checkpoint "
          "(CkStartCheckpoint) only between load balancing steps, after a barrier, and wait "
          "for its callback before the next AtSync\n", where);
}

bool _ckRescalePointOrdered() { return g_ordered; }

void _ckRescaleRefusedState(int *counts) {
  counts[0] = CkPersistentLiveCount();
#if CMK_GPU
  counts[1] = CkDeviceChannelCount();
#else
  counts[1] = 0;
#endif
  counts[2] = CmiPersistentHandleCount();
}

void _ckRescaleOrderRequestPoint(const CkCallback &done, const std::vector<char> &keep,
                                 int joining) {
  orderPoint(done, true, keep, joining);
}

void CkRescaleOrderPoint(const CkCallback &done) {
  const char *why = CmiRescaleRefusal();
  if (why != nullptr)
    CkAbort("CkRescaleOrderPoint: this run cannot rescale: %s%s\n", why,
            !CMK_SHRINK_EXPAND ? " (Charm++: build it with --enable-shrinkexpand "
                                 "and start the program with +rescalable)"
            : !_ckRescalable   ? ": start the program with +rescalable"
                               : "");
  if (CkMyPe() != 0)
    CkAbort("CkRescaleOrderPoint: called on PE %d: a rescale point is ordered "
            "on PE 0 only; call it from an entry method that runs on PE 0\n",
            CkMyPe());
  if (!_ckInitDone())
    CkAbort("CkRescaleOrderPoint: called before Charm++ startup finished "
            "(for example in a mainchare constructor): order the rescale "
            "point from an entry method after startup, for example a "
            "quiescence detection callback (CkStartQD)\n");
  if (_ckExitStarted()) return;
  if (g_ordered && g_forRequest && !g_waiting) {
    // Postponed by the request's point; done is sent when that point ends
    // (finishOrder), so a done that orders again does not run inside this call.
    g_waiting = true;
    g_waitingDone = done;
    return;
  }
  if (g_ordered)
    CkAbort("CkRescaleOrderPoint: a rescale point is already ordered: order "
            "the next one after the done callback of this one has run\n");
  orderPoint(done, false);
}

// On every PE. The message is freed before ConverseCleanup, which does not
// return when the rescale is carried out.
void _ckRescalePointHandler(void *msg) {
  const RescalePointMsg *m = (RescalePointMsg *)msg;
  std::vector<char> keep(m->keep, m->keep + m->numKeep);
  const int joining = m->joining;
  CmiFree(msg);
  if (!_ckInitDone())
    CkAbort("Rescale point: PE %d has not finished Charm++ startup: order the "
            "rescale point after startup, for example from a quiescence "
            "detection callback (CkStartQD)\n",
            CkMyPe());
  // The jump out of ConverseCleanup would abandon the entry method that runs
  // this scheduler; CkExit's scheduler never returns to it in any case.
  if (CkActiveObj() != nullptr && !_ckInCkExit())
    CkAbort("Rescale point: on PE %d it was reached in a scheduler run inside "
            "an entry method (CsdSchedulePoll or CsdScheduler), which the "
            "rescale would abandon: do not run the scheduler from an entry "
            "method while a rescale point is ordered; wait in a [threaded] "
            "entry method or with a callback instead\n",
            CkMyPe());
  // One PE per process: a PE's number is its process's.
  const int left = std::count(keep.begin(), keep.end(), 0);
  g_removes = left > 0;
  if (g_removes) g_keep = keep;
  g_changes = left > 0 || joining > 0;
  g_leaves = left > 0 && !keep[CmiMyNode()];
  g_renumbers = left > 0 && !g_leaves && std::count(keep.begin(), keep.begin() + CmiMyNode(), 0) > 0;
  g_oldNode = CmiMyNode();
  g_oldCount = CmiNumNodes();
  CmiRescaleRequest(left > 0 ? keep.data() : nullptr, CmiNumNodes(),
                    CmiNumNodes() - left + joining);
  std::vector<char>().swap(keep);  // ConverseCleanup may not return
  CmiSetRescalePending(1);
  if (ConverseCleanup() == CMI_RESCALE_POSTPONED) {
    CmiSetRescalePending(0);
    g_changes = g_removes = g_leaves = g_renumbers = false;
    if (CkMyPe() == 0) finishOrder(CK_RESCALE_POSTPONED);
  }
}

// PE 0's readonlies, groups and nodegroups, in the order of a checkpoint, and
// homes to compare. CkPupROData comes first: its build identity refuses a
// process of another build before anything else is read.
static void pupState(PUP::er &p, std::vector<int> &homes) {
  CkPupROData(p);
  CkSingletonPupKeys(p);
  CkPupSectionHomes(p);
  CkPupGroupData(p);
  CkPupNodeGroupData(p);
  p | homes;
}

// PE 0, after its resets and before anything else runs: sends the state to
// every PE that has just joined.
static void sendState() {
  std::vector<int> homes;  // before the sizing: a map may keep what it computes
  CkLocationRescaleGetHomes(homes);
  PUP::sizer s(PUP::er::IS_CHECKPOINT);
  pupState(s, homes);
  for (int pe = CmiRescaleKeptNodes(); pe < CkNumPes(); pe++) {
    const size_t bytes = sizeof(RescaleStateMsg) + s.size();
    if (bytes > INT_MAX)
      CkAbort("Rescale: the readonlies and groups for a new PE take %zu bytes; at most %d\n",
              s.size(), INT_MAX);
    RescaleStateMsg *m = (RescaleStateMsg *)CmiAlloc((int)bytes);
    m->startNode = g_nextStartNode++;
    m->startCount = g_startCount;
    m->barrierEpoch = CkSyncBarrier::object() != nullptr ? CkSyncBarrier::object()->epoch() : 0;
    m->resumeEpoch = LBManager::Object() != nullptr ? LBManager::Object()->resumeEpoch() : 0;
    m->lbIndex = LBManager::Object() != nullptr ? LBManager::Object()->currentLB() : 0;
    m->centralPe = _lb_args.central_pe();
    m->syncResume = _lb_args.syncResume();
    m->regionMessages = CkPersistentMessageMode();
    m->size = s.size();
    PUP::toMem p(m + 1, PUP::er::IS_CHECKPOINT);
    pupState(p, homes);
    if (p.size() != s.size())
      CkAbort("Rescale: the readonlies and groups for a new PE took %zu bytes when sized, and %zu "
              "when packed: a pup method gives a different size the second time\n",
              s.size(), p.size());
    CmiSetHandler(m, _ckRescaleStateHandlerIdx);
    CmiSyncSendAndFree(pe, (int)bytes, (char *)m);
  }
}

// The group ids that a process which joined creates: it takes the number of a
// process of the start of the run, and a part of the upper half of the numbers
// that process has (_getGroupIdx, ck.C), which it does not reach itself.
static void setGroupNumbers() {
  const int later = g_startNode - g_startCount;
  int nodeBits = 0;
  while ((1 << nodeBits) < g_startCount) nodeBits++;
  const int half = 1 << (30 - nodeBits);
  const int parts = std::min(1024, half);
  const int part = later / g_startCount;
  if (part >= parts)
    CkAbort("Rescale: %d processes have joined this run; at most %lld can\n", later + 1,
            (long long)parts * g_startCount);
  g_groupNode = later % g_startCount;
  const int first = half + part * (half / parts);
  CkpvAccess(_numGroups) = first;
  CksvAccess(_numNodeGroups) = first;
}

// What this PE waits for, and one while it is still beginning.
static int g_notices = 0;
static bool g_sectionStage = false;  // PE 0: it is still to come

void _ckRescaleStageDone() {
  if (!g_sectionStage) {
    finishOrder(CK_RESCALE_CARRIED_OUT);
    return;
  }
  g_sectionStage = false;
  LBManager *mgr = LBManager::Object();
  CProxy_LBManager(mgr->ckGetGroupID()).RescaleSectionStage();
}

void _ckRescaleSectionStage() {
  g_notices = 1;
  CkSectionBuildTrees();
  _ckRescaleHomeNotice(-1);
}

void _ckRescaleHomeNotice(int n) {
  g_notices += n;
  if (g_notices != 0) return;
  // Not on LBManager, whose reductions a CCS client can start at any time (collectObjLoads).
  CkSyncBarrier::object()->contribute(CkCallback(CkIndex_LBManager::RescaleHomesInformed(nullptr), 0,
                                                 LBManager::Object()->ckGetGroupID()));
}

// On a PE that has just joined, whose other Charm++ messages are buffered until
// _initDone.
void _ckRescaleStateHandler(void *msg) {
  RescaleStateMsg *m = (RescaleStateMsg *)msg;
  g_startNode = m->startNode;
  g_startCount = m->startCount;
  _lb_args.central_pe() = m->centralPe;
  _lb_args.syncResume() = m->syncResume != 0;
  CkPersistentSetMessageMode(m->regionMessages != 0);
  _inrestart = g_joining = true;
  PUP::fromMem p(m + 1, PUP::er::IS_CHECKPOINT);
  std::vector<int> homes;
  pupState(p, homes);
  CkAssert(p.size() == m->size);
  CkLocationRescaleCheckHomes(homes);
  _inrestart = g_joining = false;
  if (CkSyncBarrier::object() != nullptr) CkSyncBarrier::object()->setEpoch(m->barrierEpoch);
#if CMK_LBDB_ON
  if (LBManager::Object() != nullptr) LBManager::Object()->rescaleJoined(m->resumeEpoch, m->lbIndex);
#endif
  setGroupNumbers();
  CmiFree(msg);
  _initDone();
  g_notices = 1;
  _ckRescaleHomeNotice(-1);
}

void CkRescaleResume() {
  g_changes = g_removes = g_leaves = g_renumbers = false;
  const bool joined = CmiRescaleFirstPass() == CmiRescalePass();
  if (CmiRescaleMembershipChanged()) {
    if (g_startNode < 0 && !joined) {
      g_startNode = g_oldNode;
      g_startCount = g_nextStartNode = g_oldCount;
    }
    TopoManager_reset();
    // The trees over the processes come first: the resets below use them.
    if (CkMyRank() == 0) {
      ST_RecursivePartition_forgetTrees();
      _topoTree = ST_RecursivePartition_getTreeInfo(0);
      _ringtoken = std::min(_ringtoken, CkNumPes());
    }
    CpvAccess(_qd)->rescaleReset();
    CkpvAccess(_ckReductionCounts) = CkReductionCounts();
    CkResetMigrationCounts();
    // The rest of its state comes from PE 0 (_ckRescaleStateHandler).
    if (joined) return;
#if CMK_LBDB_ON
    LBManager::Object()->rescaleReset();
#endif
    g_waitingDone.rescaleRenumber();
  } else {
    if (CkMyPe() == 0 && g_ordered) finishOrder(CK_RESCALE_CARRIED_OUT);
    return;
  }
  CkReductionRescaleReset();
  CkSectionRescaleReset(g_oldCount);
  CkSingletonRescale(g_oldCount);
  g_sectionStage = CmiRescaleKeptNodes() < g_oldCount;
  g_notices = 1;
  CkLocationRescaleReset();
  if (CkMyPe() == 0 && CmiRescaleKeptNodes() < CkNumPes()) sendState();
  // PE 0 goes on (_ckRescaleStageDone) when every PE has got here and has its answers.
  _ckRescaleHomeNotice(-1);
}
