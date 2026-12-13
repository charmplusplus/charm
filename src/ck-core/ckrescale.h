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
// Values distinct from reconverse's CMI_RESCALE_POSTPONED (1).
#define CK_RESCALE_POSTPONED 2
#define CK_RESCALE_CARRIED_OUT 3

// True when this run can rescale (reconverse's CmiRescaleRefusal() is NULL):
// the build has --enable-shrinkexpand, the run was started with +rescalable,
// and reconverse has refused none of its options at startup.
bool CkRescalable();

// On PE 0: orders a rescale point. Every PE leaves its scheduler at the
// rescale point, every process runs its survivor pass, and done is sent on
// PE 0 after PE 0's survivor pass with CK_RESCALE_CARRIED_OUT; or every PE
// returns to its scheduler and done is sent with CK_RESCALE_POSTPONED. done
// may not be delivered when an exit follows, since the exit discards it.
// The rescale point is postponed while a reduction round, a section
// reduction, a migration or a migration hold is in progress (_ckRescaleInit).
// Aborts off PE 0, before startup has finished, in a run that cannot rescale
// and while a rescale point is ordered. Does nothing once PE 0 has started
// the exit or held an exit request. The manual, section "No-restart
// rescale", has the rules.
void CkRescaleOrderPoint(const CkCallback &done);

// Runtime internals, called from init.C.
// First pass of _initCharm: registers Charm++'s check of the rescale point
// in a run started with +rescalable.
void _ckRescaleInit();
extern int _ckRescalePointHandlerIdx;
void _ckRescalePointHandler(void *msg);
// PE 0: a rescale point is ordered and has not been carried out or postponed.
bool _ckRescalePointOrdered();
// The end of the survivor pass of _initCharm, on every PE.
void CkRescaleResume();

#endif
