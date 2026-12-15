# No-restart rescale: the Charm++ side

A build with `--enable-shrinkexpand` can take a running job through reconverse's rescale point and survivor pass (reconverse's chapter: `contrib/reconverse/doc/internals/rescale.md`; its README, section "No-restart rescale", has the Converse API). This version carries out only the no-op rescale, in which every process and every PE stays. A program requests a rescale on PE 0 with `CkRescaleRequest`, or a client outside the job through the CCS handlers `set_bitmap` and `realloc`, and the next load balancing step of a centralized balancer carries it out at its end (section "The request and the load balancing step"); the lower-level `CkRescaleOrderPoint` orders a rescale point directly. In both cases PE 0 orders the rescale point; every PE runs reconverse's rescale point from a Converse handler; every process then runs `_initCharm` a second time, which keeps all Charm++ state and returns. How a program uses it is in the manual, section "Malleability: Shrink/Expand Number of Processors".

At the rescale point Charm++ adds six entries to reconverse's vote (section "Charm++'s check at the rescale point"): a reduction round, a reduction manager's message, a section reduction, a migration hold, a migration in progress, or regions, counters, targets and channels that exist (`regions and channels`) postpone the rescale point on every PE. Reconverse's own checks (messages between processes in flight, Converse reductions open) apply as well. With `CkRescaleOrderPoint` a program orders the rescale point itself, for example at quiescence (`tests/charm++/rescale -raw`).

## Build and start

`--enable-shrinkexpand` (`-DSHRINKEXPAND=ON`) sets reconverse's `RECONVERSE_SHRINK_EXPAND` before the reconverse subdirectory is added (`CMakeLists.txt`), and writes `CMK_SHRINK_EXPAND` into `conv-mach-opt.h` and `conv-mach-opt.mak`: Charm++ code does not include reconverse's `converse_config.h`, and test Makefiles read the `.mak`.

A build with the option still runs several PEs per process, so a run asks for rescaling with `+rescalable`. `charm_main` (`src/ck-core/init.C`) removes the flag from `argv` before `ConverseInit`, sets `_ckRescalable` and starts the run with `ConverseInitRescalable` instead of `ConverseInit`. Reconverse then refuses, at startup and with exit status 1, more than one PE per process and the options under which it cannot rescale (`+ipc`, `+randomized_msgq`, `+partitions`, a shared-memory pool, a backend without allreduce). In a build without the option, `ConverseInitRescalable` is `ConverseInit` and `_initCharm` aborts on `+rescalable`. The code has one path in both builds: reconverse declares every rescale call in both and stubs them without the option. Charm++ tests `CMK_SHRINK_EXPAND` with a plain `if` for the `+rescalable` abort, and to add the Charm++ remedy to `CkRescaleOrderPoint`'s refusal (in a build with the option, the remedy for a run started without `+rescalable`). The interoperation entry points (`CharmLibInit`, `CharmBeginInit`) do not go through `charm_main` and cannot rescale; reconverse refuses interoperation in `ConverseInitRescalable` anyway.

On the first pass of a rescalable run, `_initCharm` replaces its `argv` with a copy (`CmiCopyArgs`) that the run keeps. Reconverse frees the first pass's array at the first survivor pass, and `CkpvAccess(Ck_argv)` and the mainchares' `CkArgMsg` point into Charm++'s array, so they stay valid, with Charm++'s options already removed.

## The rescale point

`CkRescaleOrderPoint(done)` (`src/ck-core/ckrescale.C`) runs on PE 0. It sets the PE's "ordered" mark, keeps `done`, and broadcasts a plain Converse message to every PE with handler `_ckRescalePointHandlerIdx`. The message is not a Charm++ message: quiescence detection does not count it, and it is never held in `_buffQ`. It aborts in a run that cannot rescale (`CmiRescaleRefusal()` is not NULL; `CkRescalable()` returns the same test), off PE 0, before PE 0's `_initdone` (an order from a mainchare constructor; `_mainDone` would not do, since it stays false in a run restarted from a disk checkpoint), and while a rescale point it ordered is in progress (during a request's point, below, it waits instead). Once PE 0 has started the exit or held an exit request (below) it does nothing, and `done` is never sent; that check comes before the others that depend on the ordered mark. `orderPoint`, which both paths call, asserts that no point is ordered and does nothing after the exit has started.

`_ckRescalePointHandler` runs on every PE. It frees the message first: `ConverseCleanup` does not return when the rescale is carried out, so nothing on the handler's stack may need to be released after it. It then checks two rules, each with an abort:

- the PE has finished Charm++ startup (`CkpvAccess(_initdone)`). Before `_initDone`, `_charmHandlerIdx` and `_bocHandlerIdx` are `_bufferHandler` and `_initHandler`; an order that reaches a PE ahead of the readonlies would otherwise take the PE through a rescale point in the middle of startup.
- the handler is not running in a scheduler nested inside an entry method: `CkActiveObj() != nullptr` and the PE is not inside `CkExit`'s scheduler (`_inCkExit`, a per-PE flag that `CkExit` sets before its `CsdScheduler(-1)`). The jump out of `ConverseCleanup` would abandon the entry method, `CkCallstackPop` and, for an array element, the rest of `CkLocRec::invokeEntry`. `CkExit`'s scheduler is allowed because it never returns to its caller. Gaps: `CkCallstackUnwind` (a chare deleted inside its own entry method) leaves `nullptr` on the object stack, which hides a nested scheduler run below it; and a nested scheduler inside a plain Converse handler (not an entry method) is not seen. A scheduler-depth count kept by reconverse would cover both and would replace this test.

It then calls `CmiRescaleRequest(NULL, n, n)` (the no-op), `CmiSetRescalePending(1)` and `ConverseCleanup()`. The handler is registered in every run, rescalable or not, so that handler indices do not depend on the option or the flag.

If `ConverseCleanup` returns `CMI_RESCALE_POSTPONED` (a Converse reduction was open, or an entry of Charm++'s check failed), every PE withdraws the request with `CmiSetRescalePending(0)`, so that a later exit does not meet a pending rescale, and PE 0 clears its mark, releases a held exit request (below) and sends `done` with `CK_RESCALE_POSTPONED`.

## Charm++'s check at the rescale point

`_ckRescaleInit` (`ckrescale.C`), called on the first pass of `_initCharm` in a run started with `+rescalable`, registers `pointCheck` with `CmiRescaleSetPointCheck`. Reconverse calls it in every flush round, on every process, after the job's messages between processes have been flushed; it only reads counters. When the counts are quiet, an OPEN entry whose job-wide sum is not zero, or a PAIR whose two sums differ, postpones the rescale point, and PE 0 prints reconverse's warning with the first failing entry's name: `Reconverse> Warning: rescale N postponed: <name>: ...`. A rescalable run has one PE per process, so each value is the PE's.

| # | Kind | Name | Value | Where it is counted |
|---|---|---|---|---|
| 0 | OPEN | `reduction rounds` | reduction managers (groups and arrays: `CkReductionMgr`; nodegroups: `CkNodeReductionMgr`) with a round started and not finished, or contributions queued (`msgs`, `futureMsgs`, `futureRemoteMsgs`, and a nodegroup's `futureLateMigrantMsgs`) | `CkReductionOpenRounds` and `roundOpen`, `ckreduction.C` |
| 1 | PAIR | `reduction messages` | messages one reduction manager sent to another (`RecvMsg`, `ReductionStarting`, `AddToInactiveList`, `LateMigrantMsg`, `MigrantDied`, `Barrier_RecvMsg`, a nodegroup's `RecvMsg`), and those handled | `CkReductionCounts::sent` at each send, `handled` at the start of each entry method; the internal re-delivery of a future message goes through `recvRemote`, not the entry method |
| 2 | OPEN | `section contributions` | `CkMulticastMgr` section reduction fragments contributed on this PE, less the contributions completed at their section's root on this PE | `sectionContributed` in `CkMulticastMgr::contribute`, `sectionReduced` (the fragment's `gcount`) in `reduceFragment` at the root, `ckmulticast.C` |
| 3 | OPEN | `migration holds` | location records with `migrationHolds > 0` | `CkLocRec::noteMigrationHold` (0 to 1), `noteMigrationRelease` (1 to 0) and `~CkLocRec`, `cklocation.C` |
| 4 | PAIR | `migrations and post messages` | `peMigrations.started` and `finished` (`ckcheckpoint.C`), the counts a disk checkpoint waits on | `CkMigrationCounts` |
| 5 | OPEN | `regions and channels` | the sum of `_ckRescaleRefusedState`'s three counts: regions, counters, targets and destroys in progress of the persistent family (`CkPersistentLiveCount`), device channel ends (`CkDeviceChannelCount`, GPU builds) and Converse persistent channel ends (`CmiPersistentHandleCount`) | `ckpersistent.C`, `ckdevicechannel.C`, reconverse's `persistent` module |

All eight of reconverse's longs are used, so entry 5 is one sum.

- Entry 0 counts rounds open now, and a `Group::barrier` in progress (`barrier_nContrib`, `barrier_nRemote`; `CkCheckpointMgr` uses one). A round that waits for a contribution that a program makes later (an element that contributes only after the rescale point's callback, `-withhold`) postpones every rescale point until it is made.
- Entry 1 covers a round that is closed on the sender and not yet started on the receiver: a partial result queued at its parent, whose own manager shows nothing open yet. A counting site that is missed makes the two sums differ for ever; the failure is a rescale point that is always postponed, with the entry named in the warning. A manager message that reaches a PE whose array (or group) was destroyed is freed without running in `_lookupGroupAndBufferIfNotThere` (`ck.C`), which counts it as handled through `CkReductionNoteDropped` when its entry is one of the counted ones; an element deleted just before its array sends such messages (`AddToInactiveList`, `MigrantDied`), `-destroyarray`.
- Entry 2 is nonzero exactly while some section reduction has a contribution that has not reached a completed round at its root. A section's reductions are not seen by entry 0, because `CkMulticastMgr` is not a `CkReductionMgr`: their state is in each section's `mCastEntry`, which the manager does not list. Contributions that reach the root through an old tree after a rebuild are counted at the root when their fragment completes, as the others are. An array destroyed while one of its sections has a reduction in progress deletes its `CkMulticastMgr` branch with the contributions in it, so the entry stays nonzero for the rest of the run; the manual states the rule, unchecked.
- Entry 3 counts holds of every user, whether or not a migration waits for them: device channel operations, region and counter work at a step, and zero-copy post transfers (`CkMigrationHoldKind`). It is voted before entry 4 so that the warning for a post transfer in flight, which entry 4 also counts, names the hold.
- Entry 5 is the state a rescale request refuses (section "Refusals" below). In the vote it is the enforcement, with no window between a check and the rescale point; the step's check of the same counts is what answers a request with a refusal. A rescale point that a program orders itself with `CkRescaleOrderPoint` is therefore also postponed while such state exists.
- Entry 4 counts a `migrateMe` request from the call until its message runs, an element from its pack until its install, a migration deferred by holds from the deferral until its resume message runs, a balancer's posted move, and (zero-copy post API) a post message from its first wait for a buffer or its transfer until its regular entry method runs.

The entries do not decide what happens to a message or an element: in a no-op rescale a message queued at the rescale point is delivered on the survivor pass, and an element in flight lands there. They exist for the rescales that change the membership, where the reduction trees are rebuilt and leaving PEs must be empty, and a postponement costs one rescale point.

### Warning: a migration that waits for its holds

`CkLocRec::deferMigration` records the time a record's migration starts to wait for its holds, in a per-PE table (`MigrationHoldPe::waiting`, `cklocation.C`); `noteMigrationRelease`, when it posts the resume message, and `~CkLocRec` remove the record. While the table is not empty, a Ccd timer (every half of the warning's time, at most every second) reports each record that has waited `+migration_hold_warn_seconds` (default 5), and again every 10 s while the wait lasts (`kHoldWarnEvery`). Of the records due in one poll, the `kHoldWarnLines` (3) that have waited longest get a line each: the element (`Cell(3)`, from its first element's type and its index), the destination, the time waited, the number of holds and the kinds raised since the count last rose from 0, which `noteMigrationHold` keeps as bits (`holdKinds`; a kind released since is still named). For zero-copy post transfers the line adds the entry methods of the messages whose transfers hold the record now (`CkPostHoldEntries`, `ckrdma.C`, which reads the tracked messages) and the advice to pause zero-copy messages to an element before its `AtSync()` or `migrateMe()`. The rest get one line with their number and the longest wait. A record held only by region and counter work at a step is left out: `stepHoldPoll` (`ckpersistent.C`) already reports those migrations on the same schedule. The timer only prints. `CkMigrationHoldWarnings()` returns the PE's count of records reported, in a line of their own or in the summary, for tests.

The zero-copy post API's `postPoll` (`ckrdma.C`, after `+zc_post_warn_seconds`) reports only a message that waits for its buffer; a migration that waits for a post transfer is reported by this line.

## The survivor pass of `_initCharm`

After the jump, reconverse calls `ConverseInit` again, which calls `_initCharm` with a fresh copy of the first pass's arguments. Charm++ sets no resume hook.

`_initCharm` checks `CmiRescalePass()` first and, on a survivor pass, runs `_initCharmSurvivor` and returns. `_initCharmSurvivor` calls `CmiRescaleKeepHandlers(-1)` and `CkRescaleResume()`, and nothing else of `_initCharm` runs again: the `Ckpv` and `Cksv` cells, the group and nodegroup tables, the readonlies, the mainchares, the registration tables, the initcalls, quiescence detection's `QdState`, the load balancer, tracing, the CPU topology, the binding and `TopoManager` are all kept as they are. `Ck_argv` stays valid because the first pass works on a copy of `argv` (above), not on the array reconverse frees.

### Keeping the handler registrations

Reconverse replays the start function's handler registrations on a survivor pass: registration k must get the index it got on the first pass, from the same function. `_initCharm` registers handlers in about a dozen module initializations, in the CPU topology and affinity calls, and in every `initnode` and `initproc`, and each of these also allocates or resets state. The survivor path therefore keeps all registrations with `CmiRescaleKeepHandlers(-1)`, including those a mainchare constructor made on PE 0, instead of repeating them.

On a no-op rescale nothing resets the topology or the binding, and no Charm++ code waits on `CcdTOPOLOGY_AVAIL`, so the topology calls need not run again. A membership change (R2b/C2b) must gather the topology again: the survivor path will then keep the registrations made before the topology calls, make the calls again (they replay their own registrations) and keep the rest, with the two counts recorded on the first pass by `CmiRescaleStartupHandlerCount()`.

Charm++ messages are not held during the survivor pass: in a no-op rescale nothing in it polls the scheduler, and a PE that had not finished startup cannot reach the rescale point (above), so it keeps its startup handlers and `_buffQ` throughout. A membership change needs a hold, because a PE that has finished its survivor path can send to one that has not: a resume hook will point `_charmHandlerIdx` and `_bocHandlerIdx` at `_bufferHandler`, and the end of the survivor path will point them back and deliver `_buffQ`. That hold must test `CkpvAccess(_initdone)` and leave a PE that has not finished startup alone, or it would run that PE's buffered messages before the readonlies arrive.

### `CkRescaleResume`

On PE 0, when a rescale point was ordered, `CkRescaleResume` clears the mark, releases a held exit request and sends `done` with `CK_RESCALE_CARRIED_OUT`. PE 0 sends `done` after its own survivor pass, without waiting for the other processes' passes; messages sent to them wait in their queues. Messages that were queued at the rescale point are in reconverse's queues and run once `_initCharm` has returned. A `done` callback that runs inline (`CkCallback` to a C function on PE 0) runs inside the survivor pass's `_initCharm`.

## The request and the load balancing step

`CkRescaleRequest(targetNumPes, keep, reply)` (declared in `ckrescale.h`, defined with the rest of the request in `src/ck-ldb/LBManager.C`) runs on PE 0 after startup; it aborts elsewhere and before `_initdone`. It numbers the request (`seq` = 1, 2, ...) and returns the number. `reply` receives one `CkDataMsg` holding a `CkRescaleReply` (outcome, `seq`, step, the number of postponements, text), with the final outcome: carried out, superseded or refused. A postponement sends no reply; PE 0 prints a line for it (below).

### Refusals

A refused request changes nothing; its reply says why and names the remedy, and PE 0 prints `Charm++> Rescale request N refused: <text>`. The ids are those of `doc/internals/feature-combinations.md` (planned there). One function, `LBManager::rescaleRefusal`, checks them all: at the request with what PE 0 knows by itself, and again at the end of every step that carries the request, with the values every PE contributes to the step's reduction.

| Refused when | Seen | Id |
|---|---|---|
| the run cannot rescale (`CmiRescaleRefusal()`), PE 0 has started the exit, PE 0 is named as leaving, the request is not the no-op (another PE count, or a PE not kept), an in-memory checkpoint build (`CMK_MEM_CHECKPOINT`), `+MetaLB`, a balancer that is not a `CentralLB` (TreeLB, DistributedLB, the hybrid balancers), no balancer | on PE 0 | M35, M15, M55 |
| `+LBAsync` or `CkLBSetAsync`; timer load balancing (`+LBPeriod`, `LBManager::SetLBPeriod`) | on PE 0, and at the step from every PE's bit (`SetLBPeriod` is per process, and `CkLBSetAsync` reaches PE 0 by a message) | M23, M37 |
| regions, counters, targets or destroys of the persistent family; device channel ends (`CkChannel`); Converse persistent channel ends | at the step, summed over the PEs (`_ckRescaleRefusedState`) | M30, M32, M33 |

A request refused at the request is not announced and does not supersede a pending one. The exit, once started, refuses the request at its next step. The same three counts are entry 5 of the vote, so state created after the step's reduction postpones the rescale point and the next step refuses the request.

### Announcement

An accepted request becomes PE 0's pending request (`rescale_pending`), replacing a pending one, whose reply says superseded. PE 0 broadcasts `LBManager::RescaleAnnounced(seq)` once, with no acknowledgement. Each PE records the newest number announced to it (`CkRescaleArmed()`) and then sends, with that number, the callbacks the program registered on the PE with `CkRescaleOnRequest`, in registration order, from a copy of the list (a callback that runs inline may register another). An announcement older than one already seen, or for a request already finished on the PE, does nothing. `CkRescaleArmed()` is cleared by `rescaleFinished(seq)` in `ResumeAfterRescale`, at the end of the step that carried the request out or refused it; the number finished is kept, so a late announcement cannot raise it again, and a newer request already announced is never lowered. A superseded request needs no message of its own: the newer request's announcement raises the number. The list (`_rescaleOnRequest`, per PE, created in `_loadbalancerInit`) is not saved in a disk checkpoint; a restarted run registers again (manual), for a group in its `pup` when unpacking, since `thisgroup` is restored by `IrrGroup::pup`, after the migration constructor.

PE 0's statistics carry the pending request from the next step on: a request made after PE 0 built its statistics for a step waits for the next one.

### The step

| Message | Field | Set | Read |
|---|---|---|---|
| `CLBStatsMsg` | `rescale_seq` (packed in PE 0's message only) | PE 0, `BuildStatsMsg`, from `rescaleSeqForStep()` | `ReceiveStats` on the deciding PE: `statsRescaleSeq` |
| `LBMigrateMsg` | `rescale_seq` | `sendDecision`, from `statsRescaleSeq` (every batch) | `ReceiveMigration` on every PE: `setStepRescale` |
| `LBScatterMsg` | `rescale_seq` | `InitiateScatter`, `ScatterMigrationResults` (copied) | `ReceiveMigration` on every PE: `setStepRescale` |

`setStepRescale(seq)` also makes the step one that is resumed on every PE together (`step_sync_resume`), so the persistent family's rule for owners with origins elsewhere sees it as one. With one PE there is no decision: `InvokeLB` sets the step's request from PE 0's pending one. A step that does not balance (`QueryBalanceNow` false) carries nothing.

At the end of the step's last batch, `MigrationDoneImpl` on a PE whose step carries a request contributes `LBManager::kRescaleValues` values to `CentralLB::RescaleStepDone` on PE 0, instead of resuming its clients (alone, or through the sync-resume reduction). The reduction orders the rescale point after every PE has installed its barrier arrivals: a PE inside the rescale point runs no handler, so a migration still in progress to or from it would not finish. The values (`rescaleStepValues`), summed over the PEs:

| Value | Read | Use |
|---|---|---|
| `kRescaleRegions`, `kRescaleChannels`, `kRescaleHandles` | `_ckRescaleRefusedState` | refusal |
| `kRescaleAsync`, `kRescalePeriod` | `_lb_args.lbAsync()`, `_lb_args.lbperiod() != -1` | refusal |
| `kRescaleRounds` | `CkReductionOpenRounds(this)`: every reduction manager but the balancer's own group, whose `RescaleStepDone` round can already be open on an interior PE of the tree (`roundOpen` is true once a child's contribution has arrived) | postponement |
| `kRescaleSections` | `sectionContributed - sectionReduced` | postponement |
| `kRescaleHolds` | `CkMigrationHeldRecords()` | postponement |
| `kRescaleArrivals` | `future_migrates_expected - future_migrates_completed`: the moves of elements that joined with `AtSync(0)` or `AtSyncStart(0)`, which `MigrationDone` does not wait for | postponement |

The postponement values are a pre-check of the vote's entries 0, 2 and 3 and of the asynchronous arrivals that entry 4 would see, so that an obvious postponement orders no rescale point (each costs at least two flush rounds, each a barrier and an allreduce). They are read one reduction and one broadcast earlier than the vote, so they report an open round slightly more often than the vote would. The pair of reduction messages (entry 1) is not pre-checked: the step's own reduction messages are in flight.

`RescaleStepDone` on PE 0 (`LBManager::rescaleAtStep`):

- the step's request was superseded during the step: no rescale point; the clients are resumed and the newer request waits for the next step;
- `rescaleRefusal` with the values refuses it: the reply's text starts with "at step N" for the refusals that the step can find (M23, M30, M32, M33, M37, P22; the same texts start with "at the request" when made there), and the request is finished;
- a postponement value is nonzero, or a rescale point the program ordered with `CkRescaleOrderPoint` is in progress: a postponement (below);
- otherwise the request moves to `rescale_in_point` and PE 0 orders the rescale point with `_ckRescaleOrderRequestPoint`, whose callback is `CentralLB::RescalePointDone`. While it is in progress, a call of `CkRescaleOrderPoint` by the program orders nothing: PE 0 keeps its `done` (`g_waiting`), and `finishOrder` sends it with `CK_RESCALE_POSTPONED` after the request's point has been carried out or postponed and every mark has been cleared, so a `done` that runs inline and orders again starts a new point instead of recursing. A second such call aborts as for an ordered point.

`RescalePointDone` (`LBManager::rescalePointDone`): carried out, the reply says so and the request is finished; postponed by the vote, the request becomes pending again and the postponement is counted, or, when a newer request arrived while the rescale point was ordered, the reply says superseded. PE 0 then broadcasts `CentralLB::ResumeAfterRescale(balancing, finished)`, which finishes the request on every PE (`rescaleFinished`) and calls `ResumeClients(balancing)`, as the sync-resume reduction would have. The clients are released by the step's own `ResumeClients`, so `ResumeFromSync` reaches every element that called `AtSync`, on the far side of a carried-out rescale point.

### Postponements and their bound

`rescalePostpone` counts a postponement of the pending request. Below the bound (`+rescale_max_postponements`, default 10, `CkLBArgs::rescaleMaxPostponements`) PE 0 prints `Charm++> Warning: rescale request S postponed at LB step T (k of K): <cause>` and the request stays pending for the next step. The K-th refuses it, with a reply that names the last step's cause and a remedy. The causes found by the pre-check are named in the line; for a postponement decided by the vote, the line refers to reconverse's `Reconverse> Warning: rescale N postponed: <entry>` line printed just before it, since reconverse returns only `CMI_RESCALE_POSTPONED`, and a refusal there gives a remedy for each entry (`kRemedyVote`) rather than one.

Every reply site updates PE 0's state before it sends: `rescaleReply` takes the callback by value and is the last call at each site, so a reply callback that runs inline (`CkCallback(fn, param)` on PE 0, `isendChare`) can request again.

### The rule for programs

A step that carries a request holds only the elements that call `AtSync`, and only those that wait for the step (`AtSync()`, `AtSync(1)`). A program whose elements always have a reduction round open at the step, or that never pauses the other elements, cannot be rescaled: its request is postponed at every step and refused after K. This covers:

- an element with `usesAtSync` false (SpECTRE's pattern: one element calls AtSync, and the balancer moves the others; M56): it keeps running until the rescale point, and pauses only inside the rescale point, where handlers do not run;
- elements that join with `AtSync(0)` or `AtSyncStart(0)` (M57): their moves are not awaited by the step, and while one is in flight the request is postponed with that cause;
- manual load balancing (`TurnManualLBOn` and `CkStartLB`): `StartLB` broadcasts `ProcessAtSync`, and elements that did not call AtSync are not held;
- a scheduler run inside an entry method (`CsdScheduler`, `CsdSchedulePoll`) that is not held by the step: the rescale point's handler aborts there (above), at a time the program did not choose.

A program becomes rescalable by pausing: from the callback registered with `CkRescaleOnRequest`, or when `CkRescaleArmed()` is nonzero at an iteration boundary, it starts no new reduction and enters the AtSync step with none open. The manual states the rule.

### Requests from a CCS client

`LBManager::init` calls `rescaleCcsInit` on every PE, in every run, which registers the CCS handlers `set_bitmap` and `realloc` (`CcsRegisterHandlerFn`; payloads and reply format in the manual). A CCS handler is an entry in reconverse's table by name, with no Converse handler index, and the survivor pass keeps that table and the server socket, so nothing is registered again after a rescale. Each handler runs as the Converse handler of the forwarded request (`req_fw_handler`) on the PE the client named. It takes the reply token with `CcsDelayReply` first, so CCS sends no empty reply when the handler returns, and then:

- off PE 0, before `_initDone` ([combo P27]), or with a payload of the wrong length or a bitmap whose entry count is not `CkNumPes()`: replies at once (`rescaleCcsRefuse`, `seq=0`) and prints `Charm++> CCS rescale request (<handler>) refused on PE N: <text>`;
- otherwise calls `CkRescaleRequest(target, keep, CkCallback(rescaleCcsReplyFn, token))`, `keep` being the bitmap, or PEs 0 to target - 1 for `realloc`. The callback is a C function on PE 0 whose parameter is a heap copy of the token; `rescaleReply` sends it once (inline for a refusal at the request), and `rescaleCcsReplyFn` writes the line `<OUTCOME> seq=S step=T postponements=K: <text>` with `CcsSendDelayedReply` and frees the token.

The token holds the client's socket. It stays valid across a rescale because PE 0's process stays in every rescale and keeps its descriptors. A job that exits with a request pending closes the socket without a reply. PE 0's CCS server reads a request synchronously inside its `CcdPERIODIC` check, waiting up to 600 s per read (reconverse#366, open): a client that connects and sends nothing stops PE 0, and a rescale with it (manual).

## Exit against the rescale point

Reconverse requires one PE to order both exit and rescale (its chapter, "Exit against the rescale point"). In Charm++ that PE is PE 0, where every `CkExit` arrives as a `StartExitMsg`:

- `_exitHandler` on PE 0 keeps a `StartExitMsg` that arrives while a rescale point is ordered (`_heldExitMsgs`), and records that it held one (`_exitRequestHeld`). PE 0 sends the held messages to itself when the rescale point has been carried out (`CkRescaleResume`) or postponed (the handler), and the exit then proceeds as usual. An `ExitMsg` exists only after the exit has started, when no rescale point can be ordered, so it is never held.
- `CkRescaleOrderPoint` does nothing once PE 0's exit has started or PE 0 has held an exit request. Without the second condition, a `done` run inline after the release could order a second rescale point, and the re-sent exit request would be held again.
- `done` may not be delivered when an exit follows: the released `StartExitMsg` is ahead of `done`'s message in PE 0's queue, and the exit points `_charmHandlerIdx` at `_discardHandler`.

`CkExit` sends the request to PE 0 and runs the scheduler until the exit ends the process. The rescale point can be ordered while it does, and its handler then runs inside that scheduler. On the PE's main thread this is allowed (the `_inCkExit` exception above): the jump abandons the frame of `CkExit` and of the entry method that called it, which would not have returned in any case; the abandoned entry method's object stays on the PE's object stack. `_inCkExit` is therefore never cleared, and the survivor pass does not reset it: that object stays on `runningObjs`, so `CkActiveObj()` is not null at the PE's top-level scheduler from then on, and a second rescale point on that PE would otherwise abort falsely. As a consequence, after a `CkExit` on a PE's main thread the nested-scheduler check is off on that PE. Inside a user-level thread (a `[threaded]` entry method) `ConverseCleanup` aborts, so in a rescalable run `CkExit` called from a user-level thread suspends the thread instead, and the PE's own scheduler runs the handler. `CkExit` called inside a Ccd callback runs its scheduler there, and a rescale point handled in it aborts in `ConverseCleanup` (a rule in the manual, not checked by Charm++).

Which message PE 0 handles first decides whether the hold is used. `CkRescaleOrderPoint` followed by `CkExit` in one entry method queues PE 0's copy of the order ahead of the `StartExitMsg`, so the rescale point is handled inside `CkExit`'s scheduler and the exit request after the survivor pass, without a hold (`-exit`). An entry method that sends itself the order and then calls `CkExit` queues the `StartExitMsg` first, which is then held (`-exitheld`).

## What this version does not do

- No check of user-level threads waiting, Ccd timers, quiescence detection in progress, or messages in a PE's own queues that are not reduction messages: in a no-op rescale they all survive unchanged.
- No deferral of `migrateMe` from the step to the rescale point (C2a-5).
- No wait, in a step that carries a request, for the arrivals of elements that joined with `AtSync(0)`: such a step is postponed instead.
- No rescale at a step of TreeLB, DistributedLB or the hybrid balancers, under `+MetaLB`, `+LBAsync` or timer load balancing: the request refuses them.
- No membership change: nothing is renumbered, and nothing in Charm++ is rebuilt.

## Tests

`tests/charm++/rescale` (`rescale.C` describes each mode). Every mode prints a line at each phase of a rescale (`rescale: phase: order 1`, `postponed 1`, `retry 1`, `carried out 1`) and aborts with the last phase when none follows within 60 s. With the option:

- `-raw`: three or four rescales at quiescence in 1, 2 and 3 processes, checking on every PE the pass number and the state of array elements, a group, a nodegroup, a plain chare and the readonlies, and that a quiescence detection requested before the rescale point fires;
- `-lb` (1 and 2 processes, `+balancer GreedyRefineCentralLB`): a blocking `AtSync` step of the array before each of the three rescales, so that two of the steps run after a rescale and each rescale's checks see the Cells where the balancer put them; with 2 processes the test requires that some Cell migrated;
- `-exit` and `-exitthreaded`: exit requested in the entry method that ordered the rescale point (no hold);
- `-exitheld` (1 and 2 processes): the exit request is held; an exit function checks it runs on pass 1;
- `-withhold`, `-section`, `-migratemeearly` and `-hold` (1, 2 and 3 processes): entries 0, 2, 4 and 3 of Charm++'s check, each postponing rescale 1 on pass 0 (the test requires reconverse's warning naming the entry) and then carried out; `-migratemeearly` also checks that the Cell reached the PE its `migrateMe` asked for;
- `-delaymsg` (2 and 3 processes, with the test hook below): entry 1, `reduction messages`, postpones rescale 1 with no round open on any PE, then the rescale is carried out;
- `-withholdgroup`, `-withholdnode`, `-withholdbarrier` (2 and 3 processes): entry 0 for a group reduction, a nodegroup reduction and a `Group::barrier` that the branch on the last PE (node) leaves open, each `reduction rounds: 1 open`;
- `-holddestroy` (1, 2 and 3 processes): two holds of one kind on one record give `migration holds: 1 open` (records, not holds); the element is then destroyed with its holds open, and the next rescale is carried out;
- `-region` (1 and 2 processes): entry 5, a counter of the persistent family owned by the group branch on the last PE, `regions and channels: 1 open`; the counter is then destroyed and the next rescale is carried out;
- `-destroyarray` (2 and 3 processes): an element and then its array destroyed in one entry method; the element's `AddToInactiveList` is dropped at its parent PE, and no rescale may be postponed;
- `-holdwarn` (2 processes, `+migration_hold_warn_seconds 1`): at least two warning lines about the Holder's held migration (after 1 s and after 11 s), naming `Holder::recv`, the release ordered by the PEs' warning counts, not by a delay;
- `-postpone` and `-postponeexit` (2 and 3 processes): a Converse reduction open at the rescale point postpones it on pass 0; then carried out, or the held exit released and run on pass 0. `-postponeexit` requires reconverse's postponement warning before the exit function's line, which fails if PE 0 does not hold the exit request;
- `-raw -ckpt DIR` then `+restart DIR` (1 and 2 processes, `+balancer GreedyRefineCentralLB`): a disk checkpoint after rescale 1, and a restart with `+rescalable` that carries out the remaining rescales and then makes a rescale request, which every Tally branch must report through the `CkRescaleOnRequest` callback it registers again in its `pup` (fails if the registration is lost at the restart);
- expected aborts, message checked: `-orderinmain` (1 and 2 processes), `-pollnested` (1 and 2 processes; if the rescale point were carried out in the nested scheduler, `done` aborts with a FAIL text instead of the run waiting forever), more than one PE per process, ordering without `+rescalable`, and the startup refusal of `+randomized_msgq`.

### Test hook: a reduction message kept back

Entry 1's state is a manager message that has been sent and not handled while no manager shows the round open, for example a partial result on its way to a parent that has no contribution of its own yet. The receiver handles nothing between the order and the vote, so no message handshake can keep a real message in that state until the vote. The test therefore uses a hook in `ckreduction.C` that is refused unless the run was started with `+ckreduction_test_delay_one`:

- `CkReductionTestDelayNextUp()` arms the PE: the next partial result a `CkReductionMgr` on it sends to its parent (`finishReduction`) is counted as sent and kept, with its destination, instead of being sent;
- `CkReductionTestReleaseDelayed()` sends it.

`-delaymsg` arms the hook on the last PE in the entry method in which the only element of a one-element array (the Holder) contributes. That PE finishes its part of the round and keeps its result back, no other PE has started the round, and the vote sees one manager message sent and not handled. After the postponement the test releases the message from an entry method on that PE. Charm++ programs do not call the hook; it is not in the manual.

Not tested: the handler's `_initdone` abort on a PE other than 0 (the order must overtake the readonly message between two processes, which no test arranges deterministically), and `CkRescaleOrderPoint`'s silent return after PE 0 has held an exit request (it needs a `done` that runs inline and orders again).

`lbrescale` (same directory) tests the request at load balancing steps under `+balancer GreedyRefineCentralLB`, on an uneven array with no element on the last PE, in 1, 2 and 3 processes. Every reply is checked for its step (the steps resumed so far), and after each final reply every PE checks that the `CkRescaleOnRequest` callback ran for the newest request and, with more than one PE, that it took part in every step that carried a request (`syncResumeSteps()`); a step that does not resume within 120 s aborts with its iteration. Modes: the default (three requests, each carried out with no postponement, Cells migrated); `-gap 2` (two steps without a request after each final reply); `-withhold` (Cell 0 contributes only in `ResumeFromSync`, so each request is postponed by the pre-check, `reduction rounds: 1 open`, then carried out), with `-holdsteps 2`, and with `-holdsteps 3 +rescale_max_postponements 3 -expectrefused` (refused after the third); `-sameentry`; `-supersede`; `-supersedestep` (a second request made from a function registered with `AddMigrationDoneFn` on PE 0, before PE 0's share of the step is done: superseded during the step); `-supersederefused` (a refused request does not supersede); `-inlineretry` (the reply is a C function on PE 0 that requests again inside the refusal's reply); `-orderretry` (a `CcdSCHEDLOOP` callback armed from `AddMigrationDoneFn` on PE 0 calls `CkRescaleOrderPoint` after the request's point is ordered and before PE 0 handles it; its `done`, a C function, orders again on `CK_RESCALE_POSTPONED`; the first outcome must be postponed, after the request's point, and the retry carried out, with no `done` inside another); `-oneatsync` (only Cell 0 uses AtSync; the test requires that the balancer moved one of the others); `-asyncjoin` (`ReadyMigrate(false)` and `AtSync(0)`: the first step is postponed with the cause named; with `+rescale_max_postponements 4`, so that a request can be refused before the test's limit of 8 steps); `+LBPeerDecision` with `+LBScatterThreshold 1` and 2 (both copies of the scatter), batches and `+LBCentPE 1`. Its refusal lines check each refusal's message and id; `-refuseregion` and `-refusepersistent` are refused at the step. `-requestinmain` and `-requestoffpe0` abort. Not tested on this platform: the device channel refusal (GPU builds) and the in-memory checkpoint refusal (a `--enable-syncft` build).

`examples/charm++/shrink_expand` tests the CCS handlers with a client (`client.C`) and a program that balances at every iteration (`server.C`); `test.sh` starts the program with `++server-port 0` and waits for its port and for a line it prints after startup, so no request arrives before `_initDone`. With `+rescalable`, in 1 and 2 processes: a same-size `realloc` and a same-size `set_bitmap` are carried out, a `realloc` to one more PE is refused with [combo P26], and with 2 processes a request sent to PE 1 is refused with [combo P27]. Without `+rescalable`, and in a build without the option, a request is refused with "this run cannot rescale". Not tested: a request before `_initDone` (no deterministic order of a client and startup), and a malformed payload (checked by hand).

Without the option the test checks the two refusals of such a build, and `lbrescale`'s refusal of a request. The `reconverse-linux-x86_64-shrinkexpand` CI job builds with the option and runs the whole `TEST_DIRS` list, this test included.

## Where in the source

- `src/ck-core/ckrescale.h`, `ckrescale.C`: `CkRescaleOrderPoint`, `_ckRescaleOrderRequestPoint`, `_ckRescalePointHandler` and its two checks, `CkRescaleResume`, the vote entries, `pointCheck` and `_ckRescaleRefusedState`.
- `src/ck-ldb/LBManager.C`, `.h`, `.ci`: `CkRescaleRequest`, `CkRescaleArmed`, `CkRescaleOnRequest`, `RescaleAnnounced`, the refusals, the step's values, `rescaleAtStep`, `rescalePointDone`, `rescalePostpone`, the CCS handlers (`rescaleCcsInit`, `rescaleCcsSetBitmap`, `rescaleCcsRealloc`); `CentralLB.C`: the fields in the three messages, `MigrationDoneImpl`'s branch, `RescaleStepDone`, `RescalePointDone`, `ResumeAfterRescale`.
- `src/ck-core/ckreduction.C`, `.h`: `CkReductionCounts`, `CkReductionOpenRounds`, `roundOpen`; `ckmulticast.C`: the section counts; `ckcheckpoint.C`: `CkMigrationCounts`; `cklocation.C`, `cklocrec.h`: the held-record count, `CkMigrationHoldKind` and the warning.
- `src/ck-core/init.C`: `charm_main` (`+rescalable`), `_initCharm` and `_initCharmSurvivor`, the exit hold in `_exitHandler` and `_ckReleaseHeldExit`, `CkExit` (`_inCkExit`, the suspended thread).
- `CMakeLists.txt`, `buildcmake`: the build option.
