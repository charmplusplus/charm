# Asynchronous load balancing

A balancing step is joined in two halves, `AtSyncStart()` and `AtSyncWait()`;
`AtSync()` is the two back to back. Under `+LBAsync` an element keeps running
between them, so the strategy and the migrations overlap the application. This
chapter describes how an element joins and is handed back a step, how a
distributed step knows its moves are done (the move ledger), how a centralized
decision reaches the PEs (`+LBPeerDecision`), how MetaBalancer agrees on when to
balance from GPU loads (`+MetaLBGpuTrigger`), and how loads are measured while
elements keep running. User-facing behavior is in the manual, section "Load
Balancing Chare Arrays".

## Joining and handing back a step

`CkMigratable` (src/ck-core/ckmigratable.h, cklocation.C) keeps, per element:

| field | meaning |
|---|---|
| `lbStepPending` | the element has joined a step that has not been handed back |
| `waitParked` | the element is stopped in `AtSyncWait()` |
| `lbWaitEpoch` | the resume epoch it waits past: when it joined, the larger of `LBManager::resumeEpoch()` and its `lbResumedEpoch` |
| `lbResumedEpoch` | `resumeEpoch()` when its last step ended here (`ResumeFromSyncHelper`, or on arrival in `lbCheckWaitRelease`); for a new element, its PE's `resumeEpoch()` when it is created; -1 for one restored from a checkpoint; on MetaBalancer's wall-time path also set when the element arrives from an epoch its new PE has finished (`metaLBJoin`) |
| `lbMeasurementClosed` | its measurement window is closed (below) |
| `lbStepSeen`, `lbIterNo`, `lbStepBlocked`, `lbStepBlockedWait` | GPU trigger state (below) |
| `atsync_iteration` | MetaBalancer's sample count (below) |
| `metaLBArrivalEpoch`, `metaLBAhead` | wall-time MetaBalancer state of an arrival (below) |
| `metaLBAheadStopped` | stopped by `AtSync` at the last index of the ring of sample slots while ahead of its PE (below) |

All but `metaLBArrivalEpoch` and `metaLBAhead` are pupped on migration (not on
checkpoint, like the barrier epoch).

`AtSyncStart()` (`lbStart(wait, split=true)`) returns `Continue` when no
balancer is listening or no step is due, `Blocked` when MetaBalancer stops the
element, and otherwise joins: `lbJoinStep` sets `AsyncMigrate`/`ReadyMigrate`,
records sizes, closes the window, sets `lbStepPending`, and calls
`LBManager::AtLocalBarrier` last. `AtSync()` calls `lbStart(wait, false)` then
`AtSyncWait()`; only the split form aborts when called with a step pending, so
an `AtSync()` repeated before a resume joins the next step, as it always did.

The step can end inside the `atBarrier` call that completes the PE's barrier
(no balancer: `LBManager::InvokeLB` resumes inline), so the element is resumed
by exactly one of:

- `AtSyncWait()` with `lbStepPending` clear: no step, or the step is over.
  Opens the window, calls `ResumeFromSync()`.
- `ResumeFromSyncHelper` (the barrier's resume) with `waitParked` set: the
  element is stopped in `AtSyncWait()`, or was stopped by an `AtSyncStart()`
  that returned `Blocked` and then joined: by `recvLBPeriod` under the GPU
  trigger, or by `metaLBCallLB()` on MetaBalancer's wall-time path, which
  records the join as `lbJoinStep` does (`lbStepPending`, `lbWaitEpoch`,
  `waitParked`) so that a move of the element onto a PE that has resumed is
  handed back there. `metaLBCallLB()` records it only for an element in
  `PAUSE` or `LOAD_BALANCE`, the states a `Blocked` return leaves; an element
  still running (it arrived after its PE closed the period's last index) is
  counted at the barrier and nothing else.
- `ResumeFromSyncHelper` with neither flag set: the second step of a repeated
  `AtSync()`.
- `lbCheckWaitRelease` on arrival (below).

`ResumeFromSyncHelper` with `lbStepPending` set and `waitParked` clear only
clears `lbStepPending`; `AtSyncWait()` later finds the step over. It does
nothing for an element whose `lbWaitEpoch` is not below the PE's
`resumeEpoch()`: that element joined a later step, on a PE that had already
resumed this one, and was then moved here (by a move the application made, or
one an earlier step ordered that ran late); or this step was handed back to it
on the PE it left, and it moved here and joined the next step before this
PE's resume, so its `lbWaitEpoch` is at least its `lbResumedEpoch`. It waits
for its own step's resume. Nor does it resume an element with neither flag set whose
`lbResumedEpoch` is not below `resumeEpoch()`: that step was handed back to it
already, on the PE it left (a TCharm thread's own move at `allow_migrate`,
say), and it arrived while this PE was still in the step; or it was created
during this resume (an insertion from another element's `ResumeFromSync` on
this PE), or on a PE that had resumed this step.

Neither skip holds an element past the step its join counts for, when the
element moved by a balancer's order or outside a step after the program's own
synchronization. `lbResumedEpoch` is always some PE's `resumeEpoch()`, and a
PE fires a step only when every client's barrier epoch is above its fired
count, before it resumes that step; so such a client's barrier epoch is at
least its `lbResumedEpoch`, and its next join counts for a step whose resume
makes `resumeEpoch()` greater than its `lbWaitEpoch`. (A `migrateMe()` in
flight across a whole step, outside the manual's rule, lands with a barrier
epoch below its new PE's fired count; that PE's resume then sets its
`lbResumedEpoch` above its barrier epoch.) The fire of that step is attempted even when
every client of the PE joined it before the PE's resume, so that the resume
hands none back: `CkSyncBarrier::resumeClients` calls the end receivers before
the client loop, where each array's location manager releases its
registration (`LBDatabase::DoneRegisteringObjects`), and the PE's last release
calls `turnOn`, which calls `checkBarrier`; `resumeClients` then calls
`checkBarrier` itself, before the loop, which attempts the fire also when the
PE's last registration was released earlier in the step (its location managers
deleted, or an array bound to one created there or given its
`doneInserting()`), so that a kick recorded during the step is acted on.
`CentralLB`, in a step that balances, holds an anonymous registration from its
statistics (`SendStats`) until after the client loop
(`CentralLB::CheckMigrationComplete`, which `CentralLB::ResumeClients` calls
after resuming the PE; a rescale step reaches it through `RescaleStepDone` and
`ResumeAfterRescale`), and `DistBaseLB` holds one from the start of every step
until after the loop (`DistBaseLB::ResumeClients`); there `checkBarrier`
returns at once and their release is the attempt. A CentralLB step that skips
balancing (`QueryBalanceNow` false, or one PE) sends no statistics and takes no
hold, so there, as under TreeLB and HybridBaseLB and in a step with no
balancer, the attempt is `resumeClients`', before the loop. When the PE's only
client joined the next step before the resume, that attempt fires the next
step before the loop, which then skips the client (`ResumeFromSyncHelper`):
resume_once's `twicesolo` runs that case under all three (TreeLB:
`+p2 +balancer RotateLB`). The attempt counts a kick only if the kick carries
the epoch of the step another PE started, which is above this PE's `curEpoch`
after `reset()` (`curKickEpoch`); a late kick of the step that just ended
carries an epoch no greater than `curEpoch` and is ignored.
load_balancing/resume_recheck runs the early releases under TreeLB, with a
recorded kick (`destroy`, `bound`) and with a client that joined the next step
early (`ahead`).

The client loop walks `clients`, a `std::list`, and calls each client's
function, which runs the element's `ResumeFromSync` through `ckResumeFromSync`.
An element migrated or destroyed synchronously inside its own call (`ckMigrate`,
`ckEmigrate`, `ckDestroy`) is removed from the list by its destructor
(`removeClient`), and the loop then advances from the erased node.
`ckResumeFromSync` therefore counts the element's calls in
`resumeFromSyncDepth` (a count: with no balancer a step can finish, and resume
the element again, inside one, since `LBManager::InvokeLB` calls
`ResumeClients` directly), and `~CkMigratable` aborts while it is above 0 (rule
M129 resumeDirectMove in [feature-combinations.md](feature-combinations.md)).
The count is kept on every route that calls `ResumeFromSync`, so the outcome
does not depend on the route. `CkExit` is exempt: its scheduler never returns
to the loop. Removing a different element erases a node the loop is not
standing on, which a `std::list` allows. A deletion sent as a message
(`thisProxy[thisIndex].ckDestroy()`, `ckDestroyLater()`) runs after the call.
load_balancing/resume_direct_move checks both.

On a GPU build `ResumeFromSyncHelper` also leaves joined an element whose move
this step ordered, with
`waitForMigration`, is still waiting for the element's migration holds, or
for the message their release posted (`CkLocRec::orderedMoveWaiting`,
`pendingMigrateTo`, `resumePosted`): handed back on the
source, the element would run on before a move made for a stopped element left.
It is handed back where it lands; its MetaBalancer state is reset with its
PE's before this return, since the PE's resume has reset the indices it
counted. Holding the PE's resume instead could stop
two PEs for good: a put waiting for credit holds its sender until the receiving
application frees its buffer.

`AtSyncWait()` re-asserts `ReadyMigrate(true)` for a step joined with
`waitForMigration`, so a move buffered in `nextPe` by an element that narrowed
its window departs when its entry method returns (`checkBufferedMigration`). A
step joined with `AtSyncStart(0)` leaves readiness to the application (TCharm
moves its thread only at `allow_migrate`).

Every PE runs `LBManager::ResumeClients` once per step, in every mode: at a
step resumed together (`LBManager::takeSyncResume`: the default `_lb_args.syncResume()`
set in `LBManager.C` unless `+LBNoSyncResume` is given; a rescale step always,
through `CentralLB::RescaleStepDone`) from a
global reduction, otherwise (under `+LBNoSyncResume`) when its own share of the
step is done. `+LBSyncResume` is accepted as a no-op; `+LBNoSyncResume` aborts
if combined with `+LBSyncResume`, `+LBAsync` / `CkLBSetAsync(true)`, or
persistent regions and counters. TreeLB's `lb_done` asks `takeSyncResume` at
every step (`TreeLB.C`), so subtree steps resume every PE together too. So `resume_epoch` counts the same steps
on every PE. An element moved by the step it joined carries
`lbStepPending`/`waitParked`/`lbWaitEpoch`; on arrival (`immigrateWithDevice`,
`processAfterActiveRgetsCompleted`) `lbCheckWaitRelease` hands it back if its
new PE's epoch is already past `lbWaitEpoch`. Its MetaBalancer state needs no
reset there: such an arrival starts this PE's epoch at -1 (see "MetaBalancer:
where an element starts"). Nothing holds a destination's resume
for an asynchronous arrival (`AtSync(0)`), with or without `+LBAsync`, so this is the
usual path for one. In-memory checkpoint recovery flushes every group, and
`LBManager::flushStates` sets `resume_epoch` back to 0 on every PE, where a
restarted PE starts. `MetaBalancer::flushStates`, which runs after the
elements are removed and before they are restored, starts MetaBalancer's
wall-time sample stream again on every PE as a resume does, and also zeroes
the per-index counts and clears the PE 0 state of the notice protocol (below):
the group's reductions start again at their first, so every PE's next
contribution must carry the same index, whatever each had reached or
contributed empty before the flush. While the rollback runs
(`CkInRestarting`), the removal of an element does not close indices
(`AdjustCountForDeadContributor` is skipped in `~CkMigratable`), an emptied PE
does not report (`NoteDeparture`), and a trigger is ignored
(`TriggerAdaptiveReduction`); the restored elements do not sample before the
rollback is over. A contribution sent before one PE's flush could reach
another PE after its own ("Recv'd late remote contribution").

TCharm's `async_migrate()` joins with `AtSync(0)` and lets its thread keep
running; `TCharm::ResumeFromSync` consumes that step's resume
(`asyncStepResumes`) instead of waking the thread, which its arrival
(`ckJustMigrated`) restarts if the step moves it.

The framework is one step at a time: CentralLB and DistBaseLB both hold the
AtSync barrier off (`RegisteringObjects`) from the start of a step until its
clients are resumed, so an element still running cannot start the next step.

A location manager holds a registration (one flag per manager, which the
arrays bound to it share) from its creation, or from an array's
`beginInserting()` (`CkLocMgr::startInserting`, which an in-memory rollback
also calls for every manager), until that array's `doneInserting()` reaches
the PE; and from each fire of the PE's barrier until the PE's resume (its
begin and end receivers). The two intervals overlap on the one flag, so an
end receiver releases an insertion registration it did not take: that of a
manager created during a step, or of a `beginInserting()` during a step, and
at the resume of a `CkStartLB` or manual step that of any manager. A PE can
then fire the next step while such an array is still inserting. That is a
known limit, outside the manual's rule (insertions and AtSync do not
interleave, M13); removing the location managers' per-step registration,
planned for `next`, closes it. A manager deleted while
it holds one, when the last array of the manager is destroyed on the PE before
that `doneInserting()` or during a step there, releases it in
`LBDatabase::UnregisterOM`. If it was the
PE's last, the barrier is turned on and, unless a step is in flight there, its
check is sent to the PE (`CkSyncBarrier::turnOnFromScheduler`), so the
barrier's receivers do not run inside the destruction (during a step the PE's
resume checks again, `CkSyncBarrier::resumeClients`, above); without
the release the PE's barrier stays off and the
PE fires no later step. load_balancing/array_destroy runs both cases, and a
series of deletions of which only the last may start the step (`held`). A
bound array destroyed between its `beginInserting()` and `doneInserting()`
while another array of its manager lives on is not covered: the manager is
not deleted, and the registration stays.

Under `+LBAsync`, `CkLocRec::recvMigrate` does not pack the element inline in
the decision loop: it enters the move in the PE's table of posted moves
(`lbPostedMoves`, by sequence number) and posts an `LBDeferredMoveMsg` carrying
the number to the PE's own queue (`_lbDeferredMoveHandler`, registered in
init.C), which takes the move by element id when it runs, or buffers it in
`nextPe` if the element has closed its window since. `LBManager::ResumeClients`
takes every move still in the table first (`CkTakePostedLBMoves`), so a step's
moves leave before the step is handed back on their source, however the
scheduler orders the posted message against the resume; the message then finds
nothing to do. Until its message has run, a posted move counts as a migration
in progress (`CkMigrationStarted`/`CkMigrationFinished`) and as a message for
quiescence detection (`QdCreate`/`QdProcess`).

`recvMigrate` also records the move's destination, the kind of arrival the
balancer counts it as (`lbOrderedTo`, `lbOrderedAsync`, from the element's
`AtSync` argument at its join) and the balancer that ordered it
(`lbOrderedBy`; a PE can switch balancers before a buffered move is made).
`emigrate` stamps the message with that kind, not the element's current one,
and clears the record; a record destroyed with the move still to be made calls
`LBManager::OrderedMoveDropped`, and the ordering balancer's `MoveDropped`
tells the destination to stop waiting: `BaseLB::MoveDropped` sends the
`BaseLB` entry `MissMigrate`, which calls the balancer's `Migrated` at the
destination, so the move is counted as an arrival of the kind it carries
(CentralLB, DistBaseLB, TreeLB, and a balancer derived from BaseLB directly);
HybridBaseLB overrides `MoveDropped` with an abort (M63). A
move made somewhere else (a `migrateMe` between the decision and the
move) is reported the same way and sent as an arrival the balancer does not
count. A request to stay (`migrateMe(CkMyPe())`) that replaces the move, or
a request that replaced it, drops it the same way and the element stays
(`CkLocRec::requestStay`; ckchannel.md, "The receiving element"). The ledger
retires a recorded move itself. Under `+gpupool` a move
buffered for the element's safe point is not in the admission check's floor of
owed packs; at the safe point `emigrate` sizes the element and takes its staging
block before anything else, and if the pool has no room the move is dropped the
same way (`CkLocRec::dropOrderedMove`) and the element stays; under `+LBDebug`
`LBManager::ResumeClients` prints the PE's count of such drops since its
previous resume (`CkReportDroppedLBMoves`). The drop also
clears the closing mark `CkDeviceChannelsBeforeMigrate` set on the element's
channels (`CkDeviceChannelsMigrationDropped`), so later puts go direct again,
and calls the element's `lbCheckWaitRelease`: a move that waited for channel
work was skipped by the PE's resume (`orderedMoveWaiting`), and if that resume
has already run, this call hands the step back to the element. A move whose
channel work completed after the element closed its window again
(`ReadyMigrate(false)`) is put back to wait for the next safe point
(`CkLocRec::resumeDeferredMigration`); that does the same two things. As at
the drop, no closing is out then: channel work posted after the kick (a sender
that resolved meanwhile is closed again from `CkChannel::event`) sets
`pendingMigrateTo` again, as `emigrate` does, and the last completion kicks
the move again and its window is checked again. The skip at the resume also
resets the element's MetaBalancer state, which the hand-back does not.

TreeLB counts elements at level 0 only. A PE ends its part of the step
(`TreeLB::checkLoadExchanged`) when `load_received[0]` reaches
`expected_incoming[0]`, the arrivals its level-0 decision names
(`num_incoming`), and `load_sent[0]` reaches `expected_outgoing[0]`, its
elements whose destination that decision leaves open: they go to another
subtree, whose level above picks the PE and sends the move back to the
source (`multicastIDM`). `migrateObjects` counts such a move as sent when it
hands it to `LBManager::Migrate`, whether or not `Migrate` still finds the
element, not when the element leaves, and a move whose destination the
decision names is not counted at the source at all, so a dropped move changes
nothing at the source. At the destination `MissMigrate` calls
`TreeLB::Migrated`, that is `objMovedIn`, which counts the move as received,
so `load_received[0]` still reaches the count the decision gave.
The levels above count load tokens (`recvLoadTokens`), the descriptions of
elements that one subtree passes to another before the receiving subtree
picks their PEs; a dropped move does not change them.
`MissMigrate` carries the kind of arrival: a dropped move of an element that
joined with `AtSync(0)` aborts at the destination with the message of an
asynchronous arrival, as that arrival would. TreeLB opens no move ledger.

Arrival accounting: the migration message carries "ordered by the balancer"
(`ignoreArrival` false) and "asynchronous" (`asyncArrival`, from
`AtSync(0)`) separately. An ordered asynchronous arrival is reported as
`Migrated(h, false)` once the element has registered (after
`pupElementsFor`): CentralLB counts it in `future_migrates_completed` and holds
the end of the step (`CheckMigrationComplete`) until all are in, and the last
one can turn the AtSync barrier on inside the call. TreeLB refuses
asynchronous arrivals. An arrival whose `pup_buffer` data comes by zero-copy
gets is reported at the unpack too, before the data has landed: a step that
orders the element again before then aborts in `CkLocMgr::emigrate` (cell
M124 zcPupWindow, array-broadcast-migration.md).

`CheckMigrationComplete` switches to the next balancer under `+LBLoop`
(`nextLoadbalancer`) before it releases the barrier hold that `SendStats` took.
The release can fire the barrier inside the call: on a PE whose elements have
all called `AtSync` again, or on a PE without elements that the next step's
kick reached while its own step was still in flight (`CkSyncBarrier::kick`
records the epoch, and `turnOn` checks it). The barrier calls `InvokeLB` of the
balancer that is current at that moment.

A step can have a single AtSync client in the whole job. SpECTRE starts its
steps that way: its elements set `usesAtSync` false and never call `AtSync`;
after quiescence `Main` calls `AtSync` on a one-element, non-migratable array on
PE 0. That PE's barrier fires, `CkSyncBarrier::propagateKick` starts the step
on the PEs without a client (`kick` calls `checkBarrier` on a PE with no
clients), the statistics hold every registered migratable element whether it
uses AtSync or not, and the resume calls `ResumeFromSync` only on the barrier's
clients. An element that does not call `AtSync` is not asked for its load
(`recordLBSizes` runs at the join), so a model-loaded one sets it with
`setObjTime` before the step. Because synchronized resume is the default across
all balancers and modes (including TreeLB subtree steps, manual `CkStartLB`,
and `+LBPeriod`), the single-trigger pattern and un-pinned non-AtSync helper
arrays work without any extra flag and without per-step bit gathering. Under
`+LBNoSyncResume`, each PE resumes on its own. The flag is unsupported for
programs with a single AtSync trigger or with migratable non-AtSync elements:
the program must be correct when elements on one PE run after `ResumeFromSync`
while elements on other PEs are still stopped or in transit. `load_balancing/lbsweep` `-trigger 1` tests this
pattern under the default with GreedyRefineLB, RotateLB, and DiffusionLB in 1,
2, and 3 processes (RotateLB in 3), checking balance, migrations, state
survival, single-trigger resume, and post-resume message delivery;
`load_balancing/lbsweep/sync_resume_check` deterministically checks
`LBManager::syncResumeSteps()` across element modes, manual `CkStartLB`,
`TreeLB` (`3level.json` and default 3-level tree), `+LBPeerDecision`,
`+LBForceBatches`, `DistributedLB`, and `DiffusionLB`, both under the default
and under `+LBNoSyncResume`. Its `-hold 0` rows (one process x 4 PEs and 2 x 2;
GreedyCentralLB with every element calling AtSync and with a single trigger,
TreeLB, DiffusionLB) check the resume on every PE: the elements on PE 0 hold
the moves of step 0 with `ReadyMigrate(false)`, and at quiescence the
destination of each held move must not have resumed step 0
(`LBManager::resumeEpoch`, per PE) in either mode, and the most steps any PE
has resumed must be 0, or 1 under `+LBNoSyncResume`. Under `+LBNoSyncResume`
the destination check is what tests a balancer's arrival counts (DiffusionLB's
`arrivalsByRank`, read only in that mode). DistributedLB cannot run `-hold`:
it starts its own quiescence detection inside the step, and one detection
runs every pending callback.

A CentralLB decision can run in batches, one after another
(`CentralLB::batchDecision`, `ReleaseNextBatch`): on a GPU build when the
memory contract cannot stage all its moves at once (`LBBatchPlanner`), and
on any build under `+LBForceBatches`. The step is then one step with several
decision messages: `lbCurBatch`, `lbCurNBatches` and the PE that holds the
remaining batches (`lb_batch_pe`, the PE that decided) come with each, and
the barrier arrivals are counted per batch. An asynchronous arrival is made
only in the last batch: its move can wait for the step to resume (a TCharm
thread departs only where it calls `allow_migrate`), so no batch boundary
waits for one, and those arrivals are counted over the step as before. A PE
contributes to the next batch's release once its barrier arrivals for the
batch are in and, on a GPU build, every payload its process staged has been
freed (`batchLanded`), since the next batch is planned on the memory this one
leaves. Under `+gpupool` a payload is sent only once its destination's
admission check has taken the blocks the arrival needs (`CkLocMgr::
requestArrival`, `admitArrivals` in cklocation.C), so a batch also waits for
its arrivals to be admitted; the plan counts the pool's free bytes with the
device's, and the check holds an arrival only when the device is short of
what the plan counted. Under `+gpushm` each PE then returns the communication-buffer blocks
of its process that the batch's receivers have read (`hapiReclaimCommBuffer`,
in `ProcessReceiveMigration` and `ProcessMigrationDecision`) before it makes
the next batch's moves, so each batch starts with the whole buffer, as the
planner counts it. `CheckMigrationComplete` is reached only after the last
batch. Under
`+LBAsync` the elements keep running through the batches, and the step
resumes its clients once, after the last.

An element destroyed during a step, or moved elsewhere with `migrateMe`:
`LBDatabase::Migrate` checks a move's slot and object id, so an object no
longer registered there, or another one in its slot, is not moved and the
caller is told (CentralLB sends `MissMigrate`, on both the broadcast and the
scatter path; DistBaseLB under the ledger records nothing, and counting
arrivals sends `MissMigrate`; TreeLB's `PELevel` calls
`LBManager::OrderedMoveDropped` with the element's `asyncArrival` from its
statistics, in `processDecision` for a move its level-0 decision names and in
`migrateObjects` for one sent back by the level above, so `BaseLB::MoveDropped`
sends `MissMigrate` as for a move dropped after its order; HybridBaseLB
aborts). A move delivered but not yet made is covered by `OrderedMoveDropped`
above. So every balancer but HybridBaseLB accounts for an element that leaves
at any point of a step: before its PE's statistics it is not in the decision;
between the statistics and its order `Migrate` returns 0; after the order its
record reports the drop.

## The move ledger

At a step resumed together (`LBManager::syncResumeStep`) a DistBaseLB step
ends on the ledger in `LBManager`
(src/ck-ldb/LBManager.{h,C}) instead of arrival counts:

1. `DistBaseLB::ProcessMigrationDecision` calls `ledgerOpen(step)` before its
   `Migrate` loop.
2. Each move reaches `CkLocRec::recvMigrate` synchronously, which calls
   `ledgerRecord(locMgrGroup, elementId, toPe)` and tags the record
   (`lbLedgerStep`) before any deferral.
3. `ledgerClose(fn)` after the loop; `fn` (`MigrationDone(1)`) runs when the
   ledger is empty.
4. `CkLocMgr::emigrate` stamps `lbLedgerSrcPe`/`lbLedgerStep` into the
   migration message and clears the tag; the destination, once the element
   has registered, sends `ledgerRetire(locMgrGroup, id, step)` to the source.
5. A record destroyed with its tag set retires its entry locally.

An ack that matches no entry aborts; `ledgerWatch` (once a second) prints the
outstanding entries of a ledger that has not drained after two minutes, and
every minute after (ten seconds with `+LBDebug`; the first wait is
`+LBStallReportDelay` when given; never with `++quiet`). The
key is (location manager group, element id) because element ids are unique
only within one location manager. A source's MigrationDone no longer waits for
its own arrivals; the global resume waits for every source's ledger, which
covers every arrival. At other steps, DistBaseLB counts its own
arrivals as before, a dropped move's `MissMigrate` among them; a dropped move
under the ledger is retired there and never reaches `MoveDropped`. CentralLB
and TreeLB never open a ledger.

CentralLB and TreeLB have a stall report instead. Each calls
`LBManager::arrivalWaitBegin` when the PE learns its moves
(`ProcessReceiveMigration`, `ProcessMigrationDecision`, TreeLB's level-0
`receiveDecision`), and `LBManager::ResumeClients` clears it. The same
once-a-second callback (`arrivalWatch`, from `ledgerWatch`) prints once per
step, after the ledger's first delay, the arrivals this PE still waits for
(`BaseLB::outstandingArrivals`) and the elements on this PE whose ordered
move has not left (`lbOrderedTo` set; `CkReportHeldLBMoves`, with the reason:
a closed migration window, migration holds, a move left in `nextPe` after the
window was opened outside an entry method, or a queued move). Moves of
elements that joined with `AtSync(0)` are counted apart, since the step does
not wait for them. At a step resumed together (under synchronized resume, and
at a step that carries a rescale request whatever the flag, `step_rescale`),
when the PE waits for an arrival or holds a move the step waits for, it adds
that no PE resumes before the step's moves have landed, and either that
`+LBNoSyncResume` gives per-PE resume or, at a rescale step, that the step
resumes together under `+LBNoSyncResume` too. A PE with neither prints
nothing and looks again a second later, so a slow step on many PEs prints only
where the moves are.
`LBManager::arrivalWaitReportedForTest` says whether the report printed;
lbsweep's `sync_resume_check -stall 1` (with `+LBStallReportDelay 0`) holds
one move with `ReadyMigrate(false)` and checks the lines of both PEs. The report only prints; it changes no protocol state. Its usual
cause is a move that leaves only after some `ResumeFromSync`: under
synchronized resume no PE resumes until the step's moves have landed, so such
a move never leaves. Under `+LBNoSyncResume` a source PE has usually resumed
and cleared its report by then, so only the destination's outstanding
arrivals are printed, not the held elements; DistributedLB and DiffusionLB
then end the step on arrival counts and print no stall report. HybridBaseLB
opens no ledger and does not call `arrivalWaitBegin`, so it has neither
report.

## Peer decision

With `+LBPeerDecision` (forced by `+LBAsync`) `CentralLB::ApplyDecision` calls
`InitiateScatter` instead of broadcasting. The decision is split by source PE
down a binary tree of `LBScatterMsg`s (`ScatterMigrationResults`); each
carries, per PE of its span, the arrivals the balancer waits for
(`numMigratesPerPe`) and those it does not (`numFutureMigratesPerPe`), and the
availability vector when it changed (next section). Spans of at most `+LBScatterThreshold`
PEs (32) are broadcast. `ProcessMigrationDecision` sets the two expected
counts and issues its own moves; a move whose object died since the
statistics sends `MissMigrate` (`LBDatabase::Migrate` returns 0 for an
unregistered slot or a different object id, which `MigrateDecision` carries).
The left half of the tree starts at PE 0, which need not be the PE that made
the decision (`+LBCentPE`).

## The availability vector

`set_avail_vector` (src/ck-ldb/LBManager.C) is called on PE 0, and the vector
reaches the other processes with the decisions.

- The vector is `LBManager::avail_vector`, one per process under
  `avail_vector_lock`. In PE 0's process it is the vector `set_avail_vector`
  writes; a call on any other PE aborts. In the other processes it is the
  vector of the last decision.
- PE 0's `CentralLB::BuildStatsMsg` attaches PE 0's vector to its statistics
  at every step, and `LoadBalance` plans from the vector in PE 0's statistics
  only. Every PE that plans the step, the deciding PE or, in greedy
  refinement's parameter search (`+LBGreedyRefineTolerance 0`), every PE,
  receives the same statistics and so plans from the same vector, whichever
  balancer instance runs the step. A call made after PE 0 built its
  statistics counts from the next step.
- The decision carries the vector to every PE: the broadcast `LBMigrateMsg`
  always, an `LBScatterMsg` only when it differs from the previous
  decision's, since every PE holds that one already. `LBManager::setDecidedAvail`
  keeps it once per PE (`decided_avail`, shared by every balancer instance)
  and, outside PE 0's process, writes it to the process's vector. A decision
  never writes PE 0's process's vector. Each PE calls it in `ReceiveMigration`,
  before it contributes to the reduction that starts the moves, so every PE
  holds the new vector before any PE resumes and sends the next step's
  statistics. Only a CentralLB decision carries the vector: a TreeLB or
  DistributedLB step under `+LBLoop` leaves `decided_avail` as it was.
- The deciding PE (`cur_ld_balancer`) is derived from `decided_avail`:
  `+LBCentPE` while it is available, else the lowest available PE. No message
  carries it. `CentralLB::setDecidingPe` derives it in `ProcessAtSync` and
  again in `ReceiveStats` and `ReceiveStatsFromRoot`, because another PE's
  statistics can reach a PE before that PE's own `ProcessAtSync` of the step.
  With the counts reduction (`USE_REDUCTION`) no PE sends its statistics
  before every PE has run `ProcessAtSync`; under syncft (`CMK_MEM_CHECKPOINT`)
  there is no counts reduction. In greedy refinement's parameter search the
  deciding PE forwards every statistics message it receives to the other
  PEs (`ReceiveStats`) and drops the forwarded copies sent back to it
  (`ReceiveStatsFromRoot`); with the previous step's deciding PE in either
  check, some PE never receives every PE's statistics.
- `LBManager::pup`: PE 0's unpack restores PE 0's process's vector; every PE
  restores `decided_avail`, and outside PE 0's process the process's vector
  from it.

## MetaBalancer: which elements count

MetaBalancer (src/ck-ldb/MetaBalancer.{h,C}) closes a sample index on a PE
once each of the PE's contributors has sampled it or is credited for it. The
contributors are the PE's elements that use `AtSync`, the clients of its
`CkSyncBarrier` (`MetaBalancer::contributors()`, `CkSyncBarrier::numClients()`),
whether or not they are migratable at the moment (`setMigratable`), and
whatever `+LBObjOnly` makes the load balancing database count. An element that
does not use `AtSync` never samples and is not counted. A client added with
`LBManager::AddLocalBarrierClient` (NAMD's `LdbCoordinator`) would be counted
and never sample, so `AddLocalBarrierClient` aborts under `+MetaLB`
(`[combo M150]`).

An element joins the count in `ckFinishConstruction`, right after it becomes a
barrier client (`metaLBJoin`; `barrierRegistered` is set only then, and only
for an element with `usesAtSync`): after its constructor for a new element, at
the end of its unpack for an arrival or a restored one. It leaves the count in
`~CkMigratable`, where it is removed from the barrier before
`AdjustCountForDeadContributor`, so that call compares the counts of the open
indices with the contributors that remain and closes, in order, the ones now
complete; and `NoteDeparture` reports the PE empty when none remain. Under the
GPU trigger an element that leaves before its first sample on the PE
(`atsync_iteration` -1) makes the same call: its debit is empty, and the
indices the others completed close. In the sections below a PE "without
objects" is a PE without contributors; a PE whose only elements do not use
`AtSync` reports as one (`ReportNoObj`, `TriggerAdaptiveReduction`,
`GpuEmptyReport`).

The same count scales the PE's background and idle time to one sample index
(`ContributeStats`), bounds the contributions to an index (`max_objs_vec`),
and is the PE's `SUM_OBJ_COUNT` in the statistics, which PE 0 divides the
summed load by for the average load per element.

Two limits follow from sampling only in `AtSync` (cells M148 metaLbPinnedAtSync
and M149 metaLbNonAtSyncElems in feature-combinations.md):

- The load of an element that does not use `AtSync` is in no sample, and not in
  the background either: the background is the PE's time minus the time of
  every load balancing object (`LBDatabase::BackgroundLoad`, `obj_walltime`).
  MetaBalancer's view of a PE's load leaves it out.
- The elements of bound arrays share one location record and its load
  balancing object. Each of them that uses `AtSync` reads the record's load in
  its own samples (`myRec->getObjTime()`, each with its own `prev_load`), so the
  record's load is counted once per such element.

## MetaBalancer's GPU trigger

With `+MetaLBGpuTrigger` (src/ck-ldb/MetaBalancer.{h,C}) each sample index
closes per PE once all its elements have called `AtSyncSample()`
(`sampleMetaLBLoad` -> `AddLoad` -> `ContributeStats`). The PE's contribution
carries its device id and its share of that device's load
(`hapiPrepareCuptiLoads(epoch)`, `GetTotalObjGPULoad`; a HIP build has no
CUPTI, so only loads the application declared count) and goes point to point
to PE 0 (`ReceiveGpuSample`), which accumulates by sample index rather than
through a reduction: a free-running stream cannot keep every PE's Nth
contribution describing the same sample. PE 0 evaluates a complete index
(`EvaluateGpuSample`), skipping samples flagged as taken during a step; at
max/mean above `+MetaLBGpuTolerance` it opens a vote:

1. `GpuCollectIter(seq, tentative)` to all PEs: set `_lbStepRequested = seq`,
   `_lbStepTentative`, `_lbStepPeriod = 0`; reply with the largest `lbIterNo`
   reached locally (`GpuReportIter`).
2. PE 0 broadcasts `RequestLBStep(seq, max + 1)`, which sets `_lbStepPeriod`
   and releases elements stopped at the floor (`MetaLBResumeWaitingChares` ->
   `recvLBPeriod`).

`AtSyncStart` increments `lbIterNo` on every call; with a step requested it
continues until the agreed count, or stops at the tentative floor
(`Blocked`, `lbStepBlocked`, remembering its `waitForMigration` in
`lbStepBlockedWait`) while the count is open. `recvLBPeriod` joins a stopped
element whose count is reached, with that `waitForMigration` (under +LBAsync
handing it back at once; otherwise marking it stopped in `AtSyncWait` before
joining), or lets it continue. `AtSyncPending()` is true while the count is
open if the next `AtSyncStart` would stop at the floor, since the element can
be joined from there without returning to the application.

`lb_step_in_flight_` (samples taken during a step are flagged) is set by the
vote (`GpuCollectIter`) and `RequestLBStep` only for a step this PE has not
resumed yet: under the trigger the k-th step is the one with sequence number
k, and `gpu_steps_resumed_` counts them. A PE without elements does not wait
for `RequestLBStep`, which can therefore reach it after its resume.

A PE without objects registers with PE 0 (`ReportNoObj` ->
`RegisterNoObjCallback`, once per PE) when PE 0 asks (`RequestNoObjReport`,
see "PEs without objects" below) and when it resumes a step; also from
`MetaBalancer::NoteDeparture`, from
`~CkMigratable`, when the last element leaves, whether or not it ever
sampled. PE 0 asks it for the sample index it is
waiting on, and after each evaluation (or each index it gives up when more
than 64 are open) for the next one (`GpuEmptyReport`). The empty PE reports
that index with zero load on its device and moves its own counters there, so
elements that arrive later join the stream where the other PEs are.

A newcomer's credit (`AdjustCountForNewContributor`) can complete an index: the
indices it credits are contributed, in order, when their count reaches the
count of contributors, as `AdjustCountForDeadContributor` does for a departure. No
element contributes index 0, so both start at 1 (`firstOpenIndex`) even while
nothing has finished.

An element joins its PE's sample stream at its first sample, also after
arriving from another PE (its count is -1 on arrival); the source's stream
lets it go in `~CkMigratable`. The stream is not reset at a step's
resume. The wall-time path keeps its reduction (`lbDataCollection`, with a
device tail in the payload) and its old stream handling.

## MetaBalancer: PEs without objects

On the wall-time path every PE contributes each sample index once to one
reduction (`lbDataCollection`), in order, starting at 1 after each resume; PE
0 handles the result in `ReceiveMinStats`. A PE with objects contributes an
index when all its elements have sampled it. A PE without objects contributes
index 1 empty and registers with PE 0 (`ReportNoObj` ->
`RegisterNoObjCallback(pe, 1)`; under the GPU trigger it only registers):

- after a balancing step, when it resumes the step (`ResumeClients`);
- before the first step (`LBManager::resumeEpoch() == 0`), when PE 0 asks. The
  first contribution a PE makes sends `SampleStreamOpen` up the PE spanning
  tree (a PE forwards the first notice it sees, unless the request has
  already reached it), and PE 0 broadcasts `RequestNoObjReport`. No timer is
  involved: until the request, every PE's index is -1. The request follows a
  contribution of index 1, which an element makes at its second `AtSync`. So
  in an application that starts an iteration only when every element has
  finished the previous one, every element of the first iteration exists
  before any PE reports empty, and starts at -1. `+MetaLBNoObjTimer` is
  accepted and ignored.

After `ReceiveMinStats(i)` that starts no step, PE 0 triggers the registered
PEs (`TriggerNoObjPes(i)` -> `TriggerAdaptiveReduction(epoch, i + 1)`); one
that still has no objects contributes index i + 1. A registration that
carries the iteration just triggered is triggered on arrival. A PE ignores a
trigger whose epoch is not its own or whose index is not the one after its
last contribution.

PE 0 withholds the trigger after an index that no PE contributed with objects
(`SUM_OBJ_COUNT` is 0, `withheld_iter_`): once every element is gone (an array
destroyed) the empty contributions would otherwise keep each other going. An
element can still exist then, counted on no PE: in transit, or arrived on a PE
that had already contributed the index empty (its sample is dropped), or
created on a PE that has just contributed it. So a PE that has reported empty
in this epoch (`reported_empty_`: it registered or contributed empty) and then
gets an object (`NoteObjectArrived`, from `metaLBJoin` for a new, restored or
arriving element) sends PE 0 one `ObjectNotice(epoch, finished index)`. PE 0 then
triggers the withheld index, or, if the notice comes first, triggers the
statistics of any index up to the noticed one when they arrive
(`noticed_iter_`). A step clears the withheld index (`StartLBStep`), so a
notice never triggers inside one; a PE accepts one trigger per index, so a
notice that races the ordinary trigger adds no contribution. A trigger of the
withheld index or a later one clears it (`TriggerNoObjPes`), so a late notice
does not trigger it again.

On the wall-time path a PE whose last object leaves in mid-epoch
(`NoteDeparture`, from `~CkMigratable`) reports as `ReportNoObj` does
(`ReportEmpty`): it registers with the last index it contributed, after
contributing index 1 empty if it has none in this epoch (before the first
step, only once PE 0's request has reached it). During a step it reports at
its resume instead. PE 0 triggers a registration that carries the iteration
just triggered also when the PE is listed already: it may have had an object
when the trigger reached it. A PE that registers twice for one index is
triggered at most once more for it, and ignores that trigger.

## MetaBalancer: where an element starts

An element's sample count (`atsync_iteration`) is the number of its `AtSync`
calls since its last step, minus one; `sampleMetaLBLoad` increments it and
contributes it as the sample index (index 0 is not contributed), and the
step's resume sets it back to -1 (`clearMetaLBData`). A PE contributes an
index once its count of that index (`total_count_vec`) reaches its count of
contributors. An element that joins a PE is credited (`AdjustCountForNewContributor`)
for the indices up to its count that are still open there, so they can close
without it, and the PE's highest index (`get_iteration()`) becomes at least its
count.

A new element starts at its PE's index (below). Its `lbResumedEpoch`, the
PE's resume epoch when it is created (in every mode), places its count in that
epoch, and a resume the PE is running when the element is created (one made
inside another element's `ResumeFromSync`) neither resumes it nor resets its
count: in `ResumeFromSyncHelper` the return for a step handed back already
comes before the reset.

An element that migrates carries its count (`CkMigratable::pup`), and its
destination places it when the unpack is done (`metaLBJoin`), by the
epoch the element last resumed (`lbResumedEpoch`, -1 read as 0) against the
destination's `resumeEpoch()`:

| epochs | count on arrival | credit |
|---|---|---|
| same | carried | at once |
| element's is older (moved by a step, or across one) | -1; `lbResumedEpoch` becomes the destination's | none |
| element's is newer (the destination has not resumed that step) | carried (`metaLBAhead`) | at the destination's resume of that step, which does not resume the element again (`ResumeFromSyncHelper`); until then its samples are not added and its `AtSync` does not stop it, since the destination's period is the finished step's, except at the last index of the PE's ring of sample slots (`SampleRingSize() - 1`), where it stops (`metaLBAheadStopped`, pupped) so that the credit does not wrap the ring; that resume then hands it back, or, if it moves while stopped to a PE it is not ahead of, its arrival does (`lbCheckWaitRelease`) |

For an element ahead of its PE, `AtSyncPending()` is true only when its next
sample reaches the ring's last index, where `AtSync` stops it, not when it
reaches the PE's period.

The ring of 50 sample slots (`VEC_SIZE`, slot = index % 50) holds the open
indices of one PE. An element more than 50 indices past its PE's finished
index F makes two open indices share a slot (index F + 51 uses the slot of
F + 1), and a later contribution or `AddLoad`'s check then aborts. A
synchronized application cannot get there; an element that iterates on its
own can, and the stop above covers only its growth while it waits on a PE that
has not resumed. Not covered: an element that arrives ahead with a count of 50
or more already (its first sample there stops it at 51 or more, and the
resume's credit of 1..count shares a slot); and the samples after the
hand-back that reach index 51 (slot 1) while a resident of that PE has not yet
sampled index 1: the second one after a stop at 49, or the first one after an
arrival with a count of exactly 49, which stops at 50.

The destination may have closed indices the element has not sampled (a PE
without objects contributes them empty; a PE with objects closes an index the
source had not). In the epoch of its arrival (`metaLBArrivalEpoch`) the
element's samples of indices the PE has finished are dropped; for every other
element such a sample aborts, as a second contribution. Its source let it go
in `~CkMigratable` (`AdjustCountForDeadContributor`), which closes the indices
the others had finished.

Under the GPU trigger an arrival joins its new PE's stream at its first
sample, as a new element does. A new element and a restored one (disk or
in-memory restart) start from the PE's index (`get_iteration()`), and the next
`AtSync` takes the index after it. On a PE with objects that is the highest index sampled or credited there;
on a PE without objects it is the last index contributed empty, which is not
exact for every order. With c the iteration (counted from 0 at the start or at
the last resume) in which a PE without objects handles the creation, and m the
iteration of the element's first `AtSync`, in an application that waits for
all elements between iterations:

| c | m | index needed | before the first step | after a step |
|---|---|---|---|---|
| 0 | 0 | -1 | -1, right | 1, two ahead |
| 0 or 1 | 1 | 0 | -1, one behind | 1, one ahead |
| 1 | 2 | 1 | -1, two behind | 1, right |
| k >= 2 | k | k-1 | k, one ahead | k, one ahead |
| k >= 2 | k+1 | k | k, right | k, right |

(Rows k >= 2 assume the PE has handled the trigger for index k.) An element
that starts ahead stops alone at the balancing period, and one that starts
behind runs on when the others stop; either way a synchronized application
stops. Exact starting indices for a new element need the creator's count to
travel with the insertion.

## Measuring while elements run

Under `+LBAsync` an element's window closes at its join (under the barrier a
joined element waits, and it is never closed) and opens when the step is handed back
(`lbSetMeasurementClosed`), PE-locally in three places: `LBObj::joinedStep`
stops `IncrementTime`/`IncrementGPUTime`, `LBDatabase::Send`/`MulticastSend`
stop recording its traffic and `EstObjGPULoad` ignores a declared device load
(counted under `+LBDebug`), and HAPI pushes the no-object correlation for its
entry methods (`hapiCuptiObjectJoinedStep`), leaving its kernels unattributed.

The window closes and opens inside an entry method (`AtSyncStart`,
`AtSyncWait`), while `ObjectStop` bills the whole entry by the window at its
end. `LBDatabase::SetObjJoinedStep` therefore bills the running object's entry
up to a close and restarts its clock at an open; the process's object time
counts the whole entry.

`LBObj` banks the time its window was open (`windowTime()`) and the span it
was active, from its first `StartTimer` after `ClearLoads` to its join (the
statistics carry neither; the LB format is unchanged). `LBDatabase::GetObjData` multiplies host and cpu load by
`activeSpan / windowTime` (`sampleScale`, at most 10), `GetCommData` each
record by its sender's factor (`LBCommTable::GetCommData(data, scale)`). Under
the barrier span and window coincide. Device load is not scaled.

Every PE ends its CUPTI round (`hapiCuptiRoundOver`, from `MigrationDoneImpl`):
under `+LBNoSyncResume` a PE can take its next sample before another PE of its
process ends the round, and would read the round's map. The first call resets
the round's build; a sampler's build since then stays.

Under `+LBAsync` HAPI flushes CUPTI without `CUPTI_ACTIVITY_FLAG_FLUSH_FORCED`
(`hapiCuptiSetAsyncLB`, `hapiCuptiFlushFlag`): a forced flush returns buffers
with incomplete records that CUPTI later completes from inside a launch on
another, still running PE, after the buffer has been freed. The cost is that
the kernels in the buffer being filled are read one round late.

## Checkpoints

A disk checkpoint (`CkStartCheckpoint`) waits until no PE has a load balancing
step in flight: its `CountMigrations` reduction also sums, per PE, whether the
AtSync barrier fired and the step has not resumed its clients
(`CkSyncBarrier::stepInFlight`) and the elements in a step or stopped for one
(`CkLocMgr::lbStepHolds`, `CkMigratable::lbStepHeld`). None of that is saved: a
CentralLB written between `ProcessAtSync` and `SendStats` would refuse every
later step after a restart (`reduction_started`), and an element stopped in
`AtSyncWait` would never be resumed. Node 0 checks again after a delay that
doubles from 1 ms to 100 ms (each check is a broadcast and a reduction, and
traffic that never stops can keep quiescence detection from ending a
DistributedLB step), and after ten seconds says so and states the rule: nothing
the step needs may wait for the checkpoint. An element that never joins holds
the checkpoint with the step. The mode `CkLBSetAsync` chose is pupped with `LBManager`.

At `+restart` each balancer group is rebuilt by its migration constructor and
then its `pup`. Since no step was in flight, a balancer saves no step state;
its unpack sets what its constructor sets. The unpack is the place, not the
migration constructor, because the base classes' unpacks run after the
migration constructor and before the derived class's own, and they set what
that code needs: `seqno` and `lbmgr` (`BaseLB::pup`), the start handle
(`DistBaseLB::pup`), and `lbname`, which `BaseLB::pup` resets to "Unknown"
when it registers the balancer with `LBManager` again (`initLB`).
`CentralLB::pup` calls its `initLB`, which names the balancer "CentralLB", so
a CentralLB subclass (GreedyRefineCentralLB, MetisLB, ...) prints that name
after a restart. `TreeLB::pup` builds the tree again from the configuration it
saved. `DistBaseLB::pup` calls its `initLB`: it registers `barrierDone` again
as the start function, which `CkStartLB` runs (`LBManager::StartLB` walks the
registered functions and runs those that are on), and keeps its handle,
`startLbFnHdl`, which `turnOn` and `turnOff` use at a hand-over between
`+balancer` entries; it turns the balancer off when `seqno > 0` or with
`+MetaLB` and `+MetaLBModelDir`, resets `lb_started` and the arrival counts,
and sets `myStats.pe_speed` and `myStats.from_pe`. `DistributedLB::pup` sets
the strategy's name and constants again (`InitLB`), and `DiffusionLB::pup` its
name, the process layout and the counters (`initState`), along with the
communication recording that a run of several processes needs. The neighbour
graph is built again at the first step after the restart.

The position in the `+balancer` list is not saved: `LBManager::pup` does not
save `currentLBIndex`, and TreeLB's `current_strategy` is rebuilt at 0. A
restart therefore starts the list again at its first entry, whichever entry
the checkpointed run had reached.

## Helper thread

`LBOffThread.h`: one persistent thread per process (Linux), started on first
use and pinned by `CHARM_LB_HELPER` (or `CHARM_LB_CUPTI_OFFTHREAD`,
`CHARM_LB_STRATEGY_THREAD`). `CentralLB::InvokeLB` runs
`hapiPrepareCuptiLoads` on it and fans out `gpuLoadsReady` from a
`CcdSCHEDLOOP` poll; `CentralLB::LoadBalance` runs `strategyCompute` (work)
on it for a balancer with `strategyOffThreadOk` (MetisLB) and continues in
`strategyFinishOffThread` on the PE. On the helper, `CkMyPe()` reads 0.

## Limits

- A balancer that ends its phases by quiescence (DistributedLB's gossip)
  finishes under `+LBAsync` only once the application is quiet, such as with
  its elements stopped in `AtSyncWait()`.
- Device transport: an element with device zerocopy sends in flight is not
  held back from a deferred move here; the migration holds that device
  channels and device post transfers into the element raise
  (`CkLocRec::migrationHolds`; zerocopy-post.md, Device posts) still apply,
  and the element is handed back where it lands (above).
- The GPU trigger needs a GPU build; without one it never fires.

## Where in the source

- src/ck-core/ckmigratable.h, cklocation.C: `CkMigratable::AtSync`,
  `AtSyncStart`, `lbStart`, `lbJoinStep`, `AtSyncWait`, `AtSyncSample`,
  `AtSyncPending`, `ResumeFromSyncHelper`, `lbCheckWaitRelease`,
  `lbSetMeasurementClosed`, `recvLBPeriod`, `sampleMetaLBLoad`,
  `ckFinishConstruction` and `metaLBJoin` (MetaBalancer's count);
  `CkLocRec::recvMigrate`, `takeDeferredMove`, `_lbDeferredMoveHandler`;
  `CkLocMgr::emigrate`, `immigrateWithDevice` (ledger stamps and acks,
  asynchronous arrivals).
- src/ck-core/cklocation.h, cklocrec.h: migration message fields, `lbLedgerStep`.
- src/ck-ldb/LBManager.{h,C,ci}: `+LBAsync`, `CkLBSetAsync`, `resume_epoch`,
  the ledger, `+LBPeerDecision`, `+LBScatterThreshold`, `+MetaLBGpuTrigger`,
  `set_avail_vector`, `setDecidedAvail`.
- src/ck-ldb/DistBaseLB.C: barrier hold, ledger use, `initLB` and `pup`
  (restart); DistributedLB.C, DiffusionLB.C: their `pup`.
- src/ck-ldb/CentralLB.C, BaseLB.{h,ci}: scatter, helper thread, the
  availability vector's hand-off.
- src/ck-ldb/MetaBalancer.{h,C,ci}: GPU sample stream and vote;
  `contributors()`, the count a sample index closes at
  (src/ck-core/cksyncbarrier.h `numClients`).
- src/ck-ldb/LBObj.{h,C}, LBDatabase.{h,C}, LBComm.{h,C}, lbdb.h: window,
  scaling.
- src/arch/cuda/hybridAPI/hapi.h, hapi_impl.cpp: joined-object exclusion,
  flush flag.
- tests/charm++/load_balancing/async_arrival; lbsweep (`-leave`, `-return`,
  `-availpe`, the `decider` lines); meta_lb_test (period_selection: sample
  counts across migrations, empty PEs and steps, PEs whose only element does
  not use `AtSync` (`-idle`); contributors: non-migratable elements, elements
  without `AtSync`, a departure and insertions while an index is open, the
  M150 refusal); ckpt_async (restarts under a CentralLB
  balancer, DistributedLB and DiffusionLB). tests/charm++/ckpt_restart (two
  DistBaseLB balancers, a restart on more PEs and processes) and
  restart_manual_lb (`-manual`: `CkStartLB` after a restart, also with a
  `+balancer` list).
