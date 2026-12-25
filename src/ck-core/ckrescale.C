/*
 * No-restart rescale: the rescale point's order and handler, and the end of
 * the survivor pass. See doc/internals/rescale.md.
 */
#include "charm++.h"
#include "ckrescale.h"
#include "ckcallback-ccs.h"
#include "ckcheckpoint.h"
#include "persistent.h"

// init.C
bool _ckExitStarted();
bool _ckInitDone();
bool _ckInCkExit();
void _ckReleaseHeldExit();
extern bool _ckRescalable;
#if CMK_GPU
int CkDeviceChannelCount();
#endif

int _ckRescalePointHandlerIdx;

namespace {

// The order of a rescale point: a Converse message, which quiescence
// detection does not count.
struct RescalePointMsg {
  char header[CmiMsgHeaderSizeBytes];
};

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
                           CMI_RESCALE_POINT_PAIR, CMI_RESCALE_POINT_OPEN};
const char *const kCheckNames[] = {"reduction rounds", "reduction messages",
                                   "section contributions", "migration holds",
                                   "migrations and post messages",
                                   "regions and channels"};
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
  // One entry for the three (reconverse takes at most 8 values).
  int refused[3];
  _ckRescaleRefusedState(refused);
  v[7] = refused[0] + refused[1] + refused[2];
}

// Does nothing once PE 0 has started the exit or held an exit request.
void orderPoint(const CkCallback &done, bool forRequest) {
  CkAssert(!g_ordered);
  if (_ckExitStarted()) return;
  g_ordered = true;
  g_forRequest = forRequest;
  g_done = done;
  RescalePointMsg *m = (RescalePointMsg *)CmiAlloc(sizeof(RescalePointMsg));
  CmiSetHandler(m, _ckRescalePointHandlerIdx);
  CmiSyncBroadcastAllAndFree(sizeof(RescalePointMsg), (char *)m);
}

} // namespace

void _ckRescaleInit() {
  if (_ckRescalable && CmiMyRank() == 0)
    CmiRescaleSetPointCheck(kCheckEntries, kCheckKinds, kCheckNames, pointCheck);
}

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

void _ckRescaleOrderRequestPoint(const CkCallback &done) {
  orderPoint(done, true);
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
  CmiRescaleRequest(nullptr, CmiNumNodes(), CmiNumNodes());
  CmiSetRescalePending(1);
  if (ConverseCleanup() == CMI_RESCALE_POSTPONED) {
    CmiSetRescalePending(0);
    if (CkMyPe() == 0) finishOrder(CK_RESCALE_POSTPONED);
  }
}

void CkRescaleResume() {
  // Before finishOrder: done may start a reduction or send to an element.
  CkReductionRescaleReset();
  CkLocationRescaleReset();
  if (CkMyPe() == 0 && g_ordered) finishOrder(CK_RESCALE_CARRIED_OUT);
}
