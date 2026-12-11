/*
 * No-restart rescale: Charm++'s side of reconverse's rescale point. A build
 * with --enable-shrinkexpand can run a program started with +rescalable (one
 * PE per process) through a rescale point, after which every process runs
 * _initCharm again and keeps its state. This version carries out the no-op
 * rescale only: every process and PE stays. Usage is in the manual, section
 * "Malleability: Shrink/Expand Number of Processors"; the mechanism is in
 * doc/internals/rescale.md.
 */
#ifndef CKRESCALE_H
#define CKRESCALE_H

#include "ckcallback.h"

// The int in the CkDataMsg that CkRescaleOrderPoint's callback receives.
#define CK_RESCALE_POSTPONED 0
#define CK_RESCALE_CARRIED_OUT 1

// True when this run can rescale: the build has --enable-shrinkexpand and
// the run was started with +rescalable.
bool CkRescalable();

// On PE 0: orders a rescale point. Every PE leaves its scheduler at the
// rescale point, every process runs its survivor pass, and done is sent on
// PE 0 after it with CK_RESCALE_CARRIED_OUT; or every PE returns to its
// scheduler and done is sent with CK_RESCALE_POSTPONED. This version runs no
// check of Charm++'s own state: call it when no message, reduction round or
// migration is in progress, for example at quiescence. Aborts off PE 0, in a
// run that cannot rescale, and while a rescale point is ordered. Does nothing
// once the exit has started on PE 0.
void CkRescaleOrderPoint(const CkCallback &done);

// Runtime internals, called from init.C.
extern int _ckRescalePointHandlerIdx;
void _ckRescalePointHandler(void *msg);
// PE 0: a rescale point is ordered and has not been carried out or postponed.
bool _ckRescalePointOrdered();
#if CMK_SHRINK_EXPAND
// Reconverse's resume hook (CmiSetRescaleResumeHook).
void _ckRescaleResumeHook(int pass);
#endif
// The end of the survivor pass of _initCharm, on every PE.
void CkRescaleResume();

#endif
