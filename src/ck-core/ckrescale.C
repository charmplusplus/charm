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
void _ckReleaseHeldExit();
void _ckHoldCharmMessages();
void _ckReleaseCharmMessages();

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

// Why this run cannot rescale, or nullptr.
const char *refusal() {
#if CMK_SHRINK_EXPAND
  if (!_ckRescalable)
    return "the run was not started with +rescalable";
  return nullptr;
#else
  return "this Charm++ was built without --enable-shrinkexpand";
#endif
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
  if (CkMyPe() != 0)
    CkAbort("CkRescaleOrderPoint: called on PE %d; it must be called on PE 0\n",
            CkMyPe());
  const char *why = refusal();
  if (why != nullptr)
    CkAbort("CkRescaleOrderPoint: this run cannot rescale: %s\n", why);
  if (g_ordered)
    CkAbort("CkRescaleOrderPoint: a rescale point is already ordered\n");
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
#if CMK_SHRINK_EXPAND
  CmiRescaleRequest(nullptr, CmiNumNodes(), CmiNumNodes());
  CmiSetRescalePending(1);
  if (ConverseCleanup() == CMI_RESCALE_POSTPONED) {
    CmiSetRescalePending(0);
    if (CkMyPe() == 0) finishOrder(CK_RESCALE_POSTPONED);
  }
#else
  CkAbort("_ckRescalePointHandler: this Charm++ was built without "
          "--enable-shrinkexpand\n");
#endif
}

#if CMK_SHRINK_EXPAND
void _ckRescaleResumeHook(int pass) {
  (void)pass;
  _ckHoldCharmMessages();
}
#endif

void CkRescaleResume() {
  _ckReleaseCharmMessages();
  if (CkMyPe() == 0 && g_ordered) finishOrder(CK_RESCALE_CARRIED_OUT);
}
