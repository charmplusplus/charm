/*
 * No-restart rescale: Charm++'s side of reconverse's rescale point. A build
 * with --enable-shrinkexpand can run a program started with +rescalable (one
 * PE per process) through a rescale point, after which every process runs
 * _initCharm again and keeps its state. A rescale keeps every PE (a no-op),
 * removes some of them or takes in processes started later (+coordinator,
 * +newcomer). Usage is in the manual, section
 * "Malleability: Shrink/Expand Number of Processors"; the mechanism is in
 * doc/internals/rescale.md.
 */
#ifndef CKRESCALE_H
#define CKRESCALE_H

#include "ckcallback.h"
#include <vector>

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
// reduction, a migration or a migration hold is in progress, and while
// regions, counters, targets, device channels or Converse persistent
// channels exist (_ckRescaleInit). Aborts off PE 0, before startup has
// finished, in a run that cannot rescale and while a rescale point the
// program ordered is in progress. Does nothing once PE 0 has started the exit
// or held an exit request. Called while the rescale point of a rescale request
// is in progress, it orders nothing and sends done with CK_RESCALE_POSTPONED
// when that point has been carried out or postponed, never from inside this
// call; a second such call aborts. The manual, section "No-restart rescale",
// has the rules.
void CkRescaleOrderPoint(const CkCallback &done);

// The outcome in a CkRescaleReply, besides CK_RESCALE_CARRIED_OUT.
#define CK_RESCALE_SUPERSEDED 4
#define CK_RESCALE_REFUSED 5
#define CK_RESCALE_EXPIRED 6

// The data of the CkDataMsg that CkRescaleRequest's reply callback receives.
struct CkRescaleReply {
  int outcome;       // CK_RESCALE_CARRIED_OUT, CK_RESCALE_SUPERSEDED,
                     // CK_RESCALE_REFUSED or CK_RESCALE_EXPIRED
  int seq;           // the request's number, as CkRescaleRequest returned it
  int step;          // the load balancing step of the outcome, or -1
  int postponements; // the steps at which the request was postponed
  char text[480];    // the outcome in words; for a refusal, the reason and remedy
};

// On PE 0, after Charm++ startup: requests a rescale to targetNumPes PEs,
// keeping the PEs whose entry in keep (CkNumPes() chars) is nonzero; keep may
// be NULL (every PE stays). The rescale is carried out at the end of a load
// balancing step of a centralized balancer (a CentralLB) at which every array
// element that uses AtSync is held; a step at which it cannot be is a
// postponement, and the request is refused after +rescale_max_postponements
// (default 10) of them. Returns the request's number (1, 2, ...). reply is
// sent once, with CK_RESCALE_CARRIED_OUT, CK_RESCALE_SUPERSEDED (a newer
// request replaced this one before its rescale point), CK_RESCALE_REFUSED or
// CK_RESCALE_EXPIRED.
// PE 0 must stay. If targetNumPes is larger than the number of PEs kept,
// processes that wait to join (CkRescaleWaiting) become the last PEs; the
// request is refused if too few wait. It must not be smaller. The step
// moves the array elements off the PEs that leave; everything else on them is
// lost. The PEs that stay keep their order and are numbered from 0 without
// gaps. A process
// that leaves returns from charm_main. Under the test option
// +rescale_test_evacuate the step only empties the PEs, which stay. Aborts off PE 0 and before startup has
// finished. The manual, section "No-restart rescale", lists the refusals and
// the rule for programs.
//
// giveUpAfter > 0 is for PEs that will be taken away: the seconds after which
// a rescale is too late. No number of postponements refuses such a request.
// If it has not been carried out by then, it is withdrawn
// (CK_RESCALE_EXPIRED) and the callbacks of CkRescaleOnExpired are sent. They
// are sent then also if it was refused, unless a newer request was accepted.
// A rescale point in progress at that time is finished first.
int CkRescaleRequest(int targetNumPes, const char *keep, const CkCallback &reply,
                     double giveUpAfter = 0);

// On PE 0: the number of processes that wait to join this job. They were
// started with the same program and +newcomer, run with the job's options, and
// both they and the job have +coordinator <host>:<port>. A process that joins gets the readonlies
// and PE 0's copy of every group and nodegroup, as a restart on more PEs does,
// so these need migration constructors and pup routines. Array
// elements come to it in the load balancing step that takes it in.
int CkRescaleWaiting();

// On this PE: the PEs that the newest request announced here removes, in the
// numbering of now; empty when no request is armed or none leaves.
std::vector<int> CkRescaleLeavingPes();

// On this PE: the number of the newest request announced here and not
// carried out or refused since; 0 when none.
int CkRescaleArmed();

// On this PE: cb is sent, with a CkDataMsg holding the request's number (an
// int), when a request is announced here, after CkRescaleArmed() has become
// that number. Not sent for an older request than one already announced, or
// for a request already answered here. The registrations are not saved in a
// disk checkpoint: a run restarted with +restart registers again, for a group
// in its pup when unpacking (thisProxy is not yet valid in its migration
// constructor).
void CkRescaleOnRequest(const CkCallback &cb);

// On this PE: cb is sent, with a CkDataMsg holding the request's number (an
// int), when a request with a giveUpAfter was not carried out in time. The
// program writes a disk checkpoint at its next safe point and exits.
// Registrations are kept and lost as those of CkRescaleOnRequest.
void CkRescaleOnExpired(const CkCallback &cb);

// Runtime internals, called from init.C.
// First pass of _initCharm: registers Charm++'s check of the rescale point
// in a run started with +rescalable.
void _ckRescaleInit();
extern int _ckRescalePointHandlerIdx;
void _ckRescalePointHandler(void *msg);
// A PE that has just joined: the readonlies, groups and nodegroups from PE 0.
extern int _ckRescaleStateHandlerIdx;
void _ckRescaleStateHandler(void *msg);
// PE 0: a rescale point is ordered and has not been carried out or postponed.
bool _ckRescalePointOrdered();
// PE 0: orders a rescale point for a rescale request (LBManager.C), during
// which a call of CkRescaleOrderPoint is answered with CK_RESCALE_POSTPONED
// after the point ends. After it the PEs whose entry in keep is zero have left
// (empty: all stay), and joining processes that wait have become PEs.
void _ckRescaleOrderRequestPoint(const CkCallback &done, const std::vector<char> &keep,
                                 int joining);
// This PE's state that a rescale refuses: regions, counters, targets and
// destroys in progress of the persistent family; device channel ends;
// Converse persistent channel ends.
void _ckRescaleRefusedState(int *counts);
// CkMulticastMgr's sections homed on this PE that a rescale cannot carry over
// when only the PEs with a nonzero stays do, and the CkDyn sections made here.
int CkSectionsRefusingRemoval(const std::vector<char> &stays);
// Nonzero if this PE's sections have changed since CkSectionsSend sent them.
int CkSectionsChanged();
// ckdyn.C: the entries of this PE's table of CkDyn sections, which hold PE numbers.
int CkDynSectionsMade();
// On every PE at the end of a step that carries a request that removes PEs, with
// the step's availability vector. An unavailable PE sends its sections to the PE
// that has them if it leaves; arrived is sent as many times as this returns.
int CkSectionsSend(const std::vector<char> &avail, const CkCallback &arrived);
// On every PE that stays, after a rescale that changed the oldPes PEs.
void CkSectionRescaleReset(int oldPes);
// On every PE, after a rescale that removed PEs, when the homes of the array
// elements know where these are: builds the trees of the sections homed here.
// Counted with _ckRescaleHomeNotice.
void CkSectionBuildTrees();
class CkSectionInfo;
// Replaces the tree entry in a member's cookie from before a rescale that
// removed PEs by the one of this PE. False if this PE has none.
bool CkSectionRefreshCookie(CkSectionInfo &id);
// What a PE that joins needs to know of the sections.
void CkPupSectionHomes(PUP::er &p);
// This PE has just joined and is unpacking the state of the running job.
bool _ckRescaleJoining();
// The end of the survivor pass of _initCharm, on every PE.
void CkRescaleResume();

// Counts what this PE waits for in the present stage of the end of a rescale
// (1: begun, -1: done). First stage: notices to the homes of the elements.
// Second, only if PEs left: CkSectionBuildTrees.
void _ckRescaleHomeNotice(int n);
// PE 0: no PE waits any more.
void _ckRescaleStageDone();
// Every PE: the second stage.
void _ckRescaleSectionStage();

// This process's number before the last rescale.
int _ckRescaleOldNode();
// Whether a rescale of this run has changed the set of processes, and this
// process's number and the number of processes at the start of the run. A
// process that joined later has the next number not used by any before it.
bool _ckRescaleMoved();
int _ckRescaleStartNode();
int _ckRescaleStartCount();
// The step that carries a rescale request found a disk checkpoint in progress.
void _ckRescaleCheckpointAbort(const char *where);
// The process number in the ids of groups created on this process.
int _ckRescaleGroupNode();

#endif
