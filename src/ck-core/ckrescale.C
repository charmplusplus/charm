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
#include <algorithm>

// init.C
bool _ckExitStarted();
bool _ckInitDone();
bool _ckInCkExit();
void _ckReleaseHeldExit();
extern bool _ckRescalable;
extern int _ringtoken;
long CkArrayHeldMessages();  // ckarray.C: this PE's
extern CmiSpanningTreeInfo *_topoTree;
#if CMK_GPU
int CkDeviceChannelCount();
#endif

int _ckRescalePointHandlerIdx;

namespace {

// The order of a rescale point: a Converse message, which quiescence
// detection does not count.
struct RescalePointMsg {
  char header[CmiMsgHeaderSizeBytes];
  int numKeep;   // the length of keep: CkNumPes(), or 0 when every PE stays
  char keep[1];  // nonzero for a PE that stays
};

// The rescale point being reached removes PEs (every process).
bool g_removes = false;
bool g_leaves = false;  // ... this one among them

int g_oldNode = 0, g_oldCount = 0;       // set at each point
int g_startNode = -1, g_startCount = 0;  // set at the first point that removes PEs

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
                                   "section trees",
                                   "elements on leaving PEs",
                                   "held array messages"};
const int kCheckEntries = sizeof(kCheckKinds) / sizeof(kCheckKinds[0]);

// Fills this process's values, in the order of kCheckKinds. Reads only.
void pointCheck(long *v) {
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
  // Checked only when PEs leave: a message that is still counted would be lost
  // or would name PEs that are gone, and the counts start again from zero.
  QdState *qd = CpvAccess(_qd);
  v[8] = g_removes ? (long)qd->getCreated() : 0;
  v[9] = g_removes ? (long)qd->getProcessed() : 0;
  v[10] = g_removes && qd->active();
  v[11] = g_removes ? r.sectionTrees : 0;
  // One can have arrived after the step counted them.
  char what[128];
  long buffered = 0;
  v[12] = g_leaves ? CkLocalElements(what, sizeof(what), &buffered) : 0;
  // For elements not found yet: lost with this PE, or with the element's old home.
  v[13] = g_removes ? CkArrayHeldMessages() : 0;
}

// Does nothing once PE 0 has started the exit or held an exit request.
void orderPoint(const CkCallback &done, bool forRequest,
                const std::vector<char> &keep = {}) {
  CkAssert(!g_ordered);
  if (_ckExitStarted()) return;
  g_ordered = true;
  g_forRequest = forRequest;
  g_done = done;
  const int size = sizeof(RescalePointMsg) + keep.size();
  RescalePointMsg *m = (RescalePointMsg *)CmiAlloc(size);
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

int _ckRescaleOldNode() { return g_oldNode; }
bool _ckRescaleMoved() { return g_startNode >= 0; }
int _ckRescaleStartNode() { return g_startNode >= 0 ? g_startNode : CmiMyNode(); }
int _ckRescaleStartCount() { return g_startNode >= 0 ? g_startCount : CmiNumNodes(); }

bool CkRescalable() { return CmiRescaleRefusal() == nullptr; }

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

void _ckRescaleOrderRequestPoint(const CkCallback &done, const std::vector<char> &keep) {
  orderPoint(done, true, keep);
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
  g_leaves = left > 0 && !keep[CmiMyNode()];
  g_oldNode = CmiMyNode();
  g_oldCount = CmiNumNodes();
  CmiRescaleRequest(left > 0 ? keep.data() : nullptr, CmiNumNodes(), CmiNumNodes() - left);
  std::vector<char>().swap(keep);  // ConverseCleanup may not return
  CmiSetRescalePending(1);
  if (ConverseCleanup() == CMI_RESCALE_POSTPONED) {
    CmiSetRescalePending(0);
    g_removes = g_leaves = false;
    if (CkMyPe() == 0) finishOrder(CK_RESCALE_POSTPONED);
  }
}

void CkRescaleResume() {
  g_removes = g_leaves = false;
  if (CmiRescaleMembershipChanged()) {
    if (g_startNode < 0) {
      g_startNode = g_oldNode;
      g_startCount = g_oldCount;
    }
    // The trees over the processes come first: the resets below use them.
    if (CkMyRank() == 0) {
      ST_RecursivePartition_forgetTrees();
      _topoTree = ST_RecursivePartition_getTreeInfo(0);
      _ringtoken = std::min(_ringtoken, CkNumPes());
    }
    CpvAccess(_qd)->rescaleReset();
    CkpvAccess(_ckReductionCounts) = CkReductionCounts();
    CkResetMigrationCounts();
#if CMK_LBDB_ON
    LBManager::Object()->rescaleReset();
#endif
  }
  // Before finishOrder: done may start a reduction or send to an element.
  CkReductionRescaleReset();
  CkLocationRescaleReset();
  if (CkMyPe() == 0 && g_ordered) finishOrder(CK_RESCALE_CARRIED_OUT);
}
