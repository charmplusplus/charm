/*
 * No-restart rescale: the rescale point's order and handler, and the end of
 * the survivor pass. See doc/internals/rescale.md.
 */
#include "charm++.h"
#include "ckrescale.h"
#include "ckcallback-ccs.h"

// init.C
extern bool _ckRescalable;
bool _ckExitStarted();
bool _ckInitDone();
bool _ckInCkExit();
void _ckReleaseHeldExit();

int _ckRescalePointHandlerIdx;

namespace {

// The order of a rescale point: a Converse message, which quiescence
// detection does not count.
struct RescalePointMsg {
  char header[CmiMsgHeaderSizeBytes];
};

// PE 0: a rescale point is ordered, and the callback for its outcome.
bool g_ordered = false;
CkCallback g_done;

// Why this run cannot rescale, with the remedy, or nullptr.
const char *refusal() {
  if (!CMK_SHRINK_EXPAND)
    return "this Charm++ was built without --enable-shrinkexpand: build it "
           "with --enable-shrinkexpand and start the program with +rescalable "
           "to order a rescale point";
  if (!_ckRescalable)
    return "+rescalable was not given: start the program with +rescalable to "
           "order a rescale point";
  return nullptr;
}

// PE 0: the rescale point was carried out or postponed.
void finishOrder(int outcome) {
  g_ordered = false;
  _ckReleaseHeldExit();
  CkCallback done = g_done;
  g_done = CkCallback(CkCallback::ignore);
  done.send(CkDataMsg::buildNew(sizeof(int), &outcome));
}

} // namespace

bool CkRescalable() { return refusal() == nullptr; }

bool _ckRescalePointOrdered() { return g_ordered; }

void CkRescaleOrderPoint(const CkCallback &done) {
  const char *why = refusal();
  if (why != nullptr) CkAbort("CkRescaleOrderPoint: %s\n", why);
  if (CkMyPe() != 0)
    CkAbort("CkRescaleOrderPoint: called on PE %d: a rescale point is ordered "
            "on PE 0 only; call it from an entry method that runs on PE 0\n",
            CkMyPe());
  if (!_ckInitDone())
    CkAbort("CkRescaleOrderPoint: called before Charm++ startup finished "
            "(for example in a mainchare constructor): order the rescale "
            "point from an entry method after startup, for example a "
            "quiescence detection callback (CkStartQD)\n");
  if (g_ordered)
    CkAbort("CkRescaleOrderPoint: a rescale point is already ordered: order "
            "the next one after the done callback of this one has run\n");
  if (_ckExitStarted()) return;
  g_ordered = true;
  g_done = done;
  RescalePointMsg *m = (RescalePointMsg *)CmiAlloc(sizeof(RescalePointMsg));
  CmiSetHandler(m, _ckRescalePointHandlerIdx);
  CmiSyncBroadcastAllAndFree(sizeof(RescalePointMsg), (char *)m);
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
  if (CkMyPe() == 0 && g_ordered) finishOrder(CK_RESCALE_CARRIED_OUT);
}
