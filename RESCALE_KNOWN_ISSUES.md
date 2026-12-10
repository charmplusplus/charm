# Known latent issues: collectives under rescale

> Companion: `BARRIERLESS_RESCALE.md` explains the full barrier-less
> rescale pipeline these issues live in.

Status as of 2026-08-25 (was 2026-08-23), after the era-mixed gcount fix (post-rescale
structural-predicate tolerance + `CkDriveReductionsAfterRescale` end-of-restore
re-drive), and after the AMPI shrink/expand work of 2026-08-25 (R2b, R6b, R7).
Entries marked FIXED are fixed; the rest are documented, not fixed. Ordered by
severity within each section.

## Background

The no-restart cut (longjmp rescale) preserves survivor group state across the
transport rebuild, so reduction and broadcast bookkeeping spans the cut.
Reduction trees are rebuilt (`rebuildTreeForRescale`), array-manager counters
rebased (`rebaseCountersForRescale`, called from `CkArray`), and a round left
completable by the tree shrink is re-driven at the end of the restore. The
first post-rescale round at the root completes on the structural predicate
(all current-tree children reported + all locals in) instead of the era-mixed
gcount arithmetic. Everything below is what that machinery does NOT cover.

## Reduction

### R1. Interior doomed PE holding a partial (FIXED 2026-08-24 -- doomed-exit flush + generation stamp)

The original issue: at >=8 PEs a doomed PE can be an interior reduction-tree
node holding child A's subtree contribution while waiting on child B; that
partial was state, not a message -- invisible to the transport flush, dying
at the cut. Verified live on the first 8->7 interior-hole shrink campaign
(TopoTree at 8 PEs: PE 4 is interior with kids 5,6,7).

Fix, three parts (all landed):

1. **Doomed-exit flush** -- `CkReductionMgr::flushForDoomedExit`, invoked on
   departing nodes by reconverse's ConverseCleanup through
   `CmiRescaleDoomedFlushFn` before the exit flush loop. Every held message
   is forwarded to the tree parent: kid subtree messages as-is (preserving
   their `fromPE`), local contributions merged into one partial stamped with
   the doomed PE, future-round messages forwarded for the parent to
   future-queue. The manager then enters pass-through (`doomedPassThrough`):
   any straggler arriving during the exit pump is relayed upward unmerged.
   Chains of doomed PEs compose hop by hop.

2. **Generation stamp** -- `CkReductionMsg::worldGen`. PE numbering changes
   at every commit (an interior hole renumbers every PE above it), so a
   `fromPE` is only meaningful within its generation. RecvMsg translates a
   previous-generation `fromPE` through the old->new survivor mapping
   (`CmiRescaleOldPeToNew`, computed from the availability vector that drove
   the cut) before the per-kid gate consults it; a doomed sender maps to -1,
   which no gate consults; messages two or more generations old are dropped.
   Without this the gate could pass without the flushed subtree (silently
   partial reduction) and the late replay then aborted.

3. **Dead-world location keys** (found by the same campaign; not reduction
   bugs but interior-hole exposures): a carried element id whose embedded
   home PE left the world is stripped to the by-index path in
   `CkArray::handleUnknown`; `CkLocCache::requestLocation` refuses to send
   to an out-of-range decoded home; buffered location-request tables
   (`bufferedIdRequests`, `bufferedLocationRequests`) are cleared at rescale
   reset; and a replayed dead-world request's `peToTell` is range-guarded on
   the home side. Each of these was an observed "Destnode 7 out of range 7"
   abort before its guard.

Verified: repeated 8->7 interior-doom shrinks clean (including runs where the
doomed-exit flush demonstrably forwarded a held subtree message), plus the
full 4-PE battery. Residual: nodegroup reductions (R4) never got any of this.

### R2. Structural predicate could mask a lost contribution (FIXED 2026-08-24: per-kid gate)

Caught live (1/25 double-shrink cycles once the evacuate-only placer changed
round timing): the original gate compared `nRemote` (which counts OLD-tree
messages) against `treeKids()` (the NEW tree), so the root could complete the
spanning round while a *surviving* kid's contribution was still in flight --
the round finished with that subtree's data missing, and the contribution
aborted with "Recv'd late remote contribution!" when it landed post-restore.

Fix: `kidsSeen` (per-round set of kid PEs whose subtree message actually
arrived, recorded in `RecvMsg` from `m->fromPE`, cleared at every round
completion). For the round with `postRescaleRound` set, completion requires
every current-tree kid to be in `kidsSeen` or inactive for the round; the
era-mixed `nRemote` count is ignored. Verified 25/25 double-shrink cycles.
Residual: a kid re-parented from a doomed interior PE whose round-N message
died with that PE still hangs the gate -- that is R1, unchanged.

`fromPE` is now initialized to -1 in `CkReductionMsg::buildNew` (it was
garbage on locally-built messages; only tree-forwarded messages stamp it).

### R2b. Structural predicate truncated rounds that were not era-mixed (FIXED 2026-08-25)

Follow-on to R2, and the cause of roughly one failed expansion in three.
`postRescaleRound` made the root complete the first round after a cut on the
structural predicate for *every* such round, not only for rounds that actually
span the cut. An element migrating during that round -- evacuation before a
shrink, the populate round after an expand -- belongs to neither PE's locals,
so the shortfall it causes is indistinguishable from era-mixed noise. The round
closed without it and its contribution then landed on a closed round:
"Recv'd late remote contribution!". Reproduced on plain Charm++ (jacobi2d) as
readily as on AMPI.

Fix: `eraMixedRound`, set in `RecvMsg` only when a message built in the
previous generation is folded into this round, and required alongside
`postRescaleRound` before the predicate may truncate. A round with no
old-world message has consistent counts, and the ordinary
`totalElements > nSources` test then correctly waits for the migrant.

### R6b. A barren PE promised not to contribute, then contributed (FIXED 2026-08-25)

The remaining share of the same failure, seen at >=6 PEs on an interior node
whose kid was the newcomer. `informParentInactive` announces "inactive from
redNo N", which the parent reads as a promise covering N and every later round.
A newcomer cannot keep that promise: it is barren only until the post-rescale
load balancing round populates it, and an element landing there contributes to
the very round the PE excused itself from.

Fix: `_rescaleReductionSettling`, a window from the restore until the end of
the load balancing round that follows it. Inside it `checkIsActive` never
declares inactivity and `sendReductionStartingToKids` prompts every kid rather
than only the quiet ones -- the optimization is simply off, which is correct by
construction at the cost of one empty message per barren PE per round.

Two placement details are load-bearing. The window must open at the very top of
`CkRecvGroupROData`: a newcomer's reduction managers are constructed inside
`CkPupGroupData`, and a barren manager announces itself the moment it exists,
so opening the window after that misses the only announcement that matters.
And the all-kids prompt must be range-guarded, because the window opens before
the trees are rebuilt and `kids[]` can still name a PE that left in this
rescale ("Destnode N out of range N").

### R7. Zero-copy PUP raced its own bookkeeping (FIXED 2026-08-25)

Not a rescale bug -- it needs only load balancing -- but it surfaces first
under the migration traffic a rescale generates, and it aborted AMPI runs
within a few thousand rounds. `zcPupIssueRgets` issued its Rgets and then
recorded them in `pendingZCOps` and `bufferedActiveRgetMsgs`. A transport that
can satisfy an Rget without going to the network -- shared memory between two
processes on one host, the ordinary case for a local run on LCI -- invokes the
completion handler from inside `CmiIssueRget`, which looked the object up in
tables that did not exist yet and aborted with "zcPupGetCompleted: object not
found". Both tables are now populated before the first Rget is issued.

### R3. Only the FIRST post-rescale round is tolerated (LOW-MEDIUM)

`postRescaleRound` clears at the first completion. If two rounds are in
flight at the cut (streamable/partial reductions, pipelined contributes with
multiple outstanding redNos), the second round's counts can be era-mixed too
-- same hang, no tolerance. Current apps contribute one round at a time.
Streamable partial merges at interior nodes across a cut are entirely
untested (`partialReduction` path in `finishReduction`).

### R4. NodeGroup reductions have no gcount rebase (UNTESTED)

`rebaseCountersForRescale` is called only from `CkArray` (ckarray.C:1795).
`CkNodeReductionMgr` gets `resetReductionForRescale` and
`driveCompletionAfterRescale`, but no counter rebase and no structural
tolerance: a node-group reduction in flight at the cut has the same era-mixed
exposure with no recovery path. No node-group reductions exist in the current
test apps.

### R5. Plain Group reductions rely on full flush-reset (BY DESIGN, sharp edge)

Non-array `CkReductionMgr`s reset via `flushStates` (redNo -> 0 on all
survivors together). Runtime-internal groups tolerate this because their
protocols restart from scratch after the cut. An *application* Group running
its own reduction across the cut would silently lose the in-flight round
(contributions discarded by the flush). Documented as a usage constraint
until someone needs it.

### R6. Contributed-then-migrated element on the spanning round (UNOBSERVED -- wedge)

An element that contributes to round N on PE A and then migrates to PE B
before the cut normally reconciles via `adjVec` (`contributorLeaving` on A /
`contributorArriving` on B). `rebaseCountersForRescale` clears `adjVec` and
sets `gcount = lcount`: after the cut, B's `lcount` includes the migrant but
B's `nContrib` does not (its contribution is travelling up the OLD tree as
remote data), so B's local gate `nContrib < lcount` can never be satisfied
for round N -- a hang. Not yet observed; requires an element to contribute
and migrate within the evacuation window. Evacuation is exactly such a
migration, so this is plausible under load. Fix direction: fold the in-flight
adjustment into the rebased counters (preserve `adj(redNo).lcount` for the
spanning round instead of clearing it), or give the local gate the same
post-rescale treatment as the remote gate.

## Broadcast

A broadcast cannot hang the job the way a stuck reduction does -- there is no
completion barrier -- so the worst case in every scenario below is a missed or
stale delivery to individual elements, or unbounded memory, not a wedge.

### B1. Newcomer broadcast-epoch misalignment (TOP broadcast risk -- expand only)

Survivors keep `bcastSendEpoch` and the `storedBcasts` circular queue
(`headEpoch`..`curMaxEpoch`) across the longjmp; a newcomer starts at epoch 0
with an empty queue. Consequences on a broadcast-active app:

- A migrant element arriving on the newcomer with `elBcastNo = N` (cluster
  epoch) makes `bringUpToDate` look up epochs the newcomer's queue has never
  seen.
- The first incoming broadcast stamped ~N inserts at offset `N - headEpoch(0)`,
  forcing the storage to resize to next-pow2(N): unbounded growth with
  cluster uptime, and the delivery/epoch checks around the empty slots are
  unaudited.

Fix direction: align the newcomer's broadcast epoch at admission -- pup
`bcastSendEpoch` and initialize `headEpoch` to the cluster's current epoch.
Same class as the already-fixed `CkSyncBarrier::curEpoch` pup. Not hit today
only because the test app broadcasts strictly after the post-restore reduction
completes, so no broadcast ever spans the cut or lands on a cold newcomer.

**Verified stale (2026-08-26, during R16):** the premise does not hold in
this tree. A newcomer's groups are built by migration constructor and then
unpacked with the full polymorphic pup; `CkArray::pup` carries `listeners`,
and `CkArrayBroadcaster::pup` carries both `bcastSendEpoch` and
`storedBcasts`. The newcomer therefore inherits PE 0's epoch and PE 0's
retained broadcast queue at admission -- exactly the fix direction above,
already in effect through the ordinary pup path. Four structural facts make
broadcasts sound under the collective gate: the epoch serializer is PE 0,
which is never doomed; epoch numbers are a monotone counter with no PE
numbering in them, so they stay meaningful across a cut; a broadcast in
flight at the cut between survivors is redelivered through the ordinary
buffered-message path and lands in `storedBcasts` under its original epoch;
and an element migrating to the newcomer is brought up to date from the
inherited queue like any other migrant. Exercised by every jacobi2d
campaign: `begin_iteration` is an array broadcast per iteration on the
critical path, so a lost or duplicated broadcast hangs or corrupts the run.

### B2. Broadcast in flight at the cut (FIXED 2026-10-09 for spanning-tree broadcasts)

With `SPANTREE` off -- the default on this branch until the 2026-10-09
cherry-picks -- `CmiSyncBroadcast` sends a copy from the sender straight to
every PE: every copy is a counted send and the flush drains it.

With `SPANTREE` on (upstream's default since reconverse #251), a PE relays a
broadcast only when its scheduler processes the copy, recomputing the tree
from the root node stored in the message and the *current* numbering. A
survivor stops scheduling for the cut, so a copy reaching it then stayed
unrelayed: the flush cannot see copies never sent, and after the restore the
relay ran on renumbered nodes. Its old subtree never received the broadcast,
and since QD counted every copy at the sender, QD then never fired.
Reproduced with `examples/charm++/shrink_expand/bcast-rescale` (every PE
streams group broadcasts; 8 PEs so the width-4 tree has relays; shrink-only
chains with interior PEs): 3 of 4 runs stalled after the first commit.

Fix (reconverse): every survivor runs a relay pass in each flush round
(`CmiRescaleRelayQueuedBroadcasts`), relaying every queued spanning-tree copy
in the old tree and leaving it as a plain local delivery; relays count as
flush activity. Departing PEs already relayed through their pump. After the
fix 6/6 (1-173 copies relayed per survivor per cut), and qdtest and sssp
pass 8→7→6→7→8 chains with `SPANTREE` on.

Prerequisite, cherry-picked from upstream: #249 (the spanning-tree broadcast
had borrowed the seed balancer's header slots -- every Charm++ broadcast
went to the wrong handler, so `SPANTREE=ON` hung Charm++ at startup) and #251
(`SPANTREE` on by default). #249 grows `CmiMessageHeader` from 20 to 24 bytes:
every Charm++ application must be recompiled, not relinked.

### B3. springCleaning across the rescale window (LOW)

`storedBcasts` cleaning frees broadcasts older than `oldMaxEpoch`; a periodic
cleaning firing between the rescale decision and the cut could free a
broadcast a mid-evacuation migrant still needs for catch-up. Plain LB
migration has the same exposure; the rescale window (and especially
overlapped evacuation) widens it.

### R8. Hold-boundary never released its clients (FIXED 2026-08-25)

`+rescaleholdboundary` -- the mode that removes the in-flight-at-the-cut
exposure entirely, by holding every chare through the drain and cut -- did not
work: the rescale completed and the application never took another step, so
the safe mode was not usable and every campaign ran in the risky one.

`CkSyncBarrier::resetForRescale` clears `startedAtSync` so the next AtSync
round can fire, and `startedAtSync` was the only record that a round had fired
whose clients had not yet been resumed. Once a round fires, every client's
epoch equals `curEpoch` and `atCount` is back to zero, so nothing else in the
barrier's state tells "parked in AtSync, waiting" from "idle".

Fix: `clientsAwaitingResume`, set where the round fires in `checkBarrier` and
cleared in `resumeClients()`. It survives the rescale reset, and
`resumeClientsIfHeld` consults it. With it, hold-boundary is reliable: AMPI
5/5 and 4/4 on 4-PE chains and 3/3 on a six-step 6-PE chain; the Charm++
reference 5/5 where early release gave 3/5.

### R9. Address-space randomization now affects every job (2026-08-25, BY DESIGN)

Isomalloc is in the build as of the AMPI work, so every job negotiates a global
address range -- including jobs that never create a migratable thread. A
process that joins later probes its own free region, and with randomization on
it can differ; it is then refused, correctly, with the range it found and the
range the job needs. This had been showing up as intermittent expansion
failures on plain Charm++.

Every process in a rescaling job needs `setarch $(uname -m) -R`. The examples
carry `jacobi1d_norand` / `jacobi2d_norand` wrappers because ranks are started
through ssh and do not inherit the launcher's personality. Measured on the
Charm++ reference, 4-3-4-3-4 in early-release mode: 5/6 with randomization on,
6/6 with it off.

### R10. A PE left barren by the populate round never said so (FIXED 2026-08-25)

The settling window from R6b is a promise-suppressor: while it is open, no PE
declares itself inactive. But `checkIsActive` only runs on events --
contributorLeaving, contributorArriving, round completion -- and for a
newcomer that the post-rescale load balancing round leaves with *zero*
elements, every one of those events happens inside the window. When the window
closed it had no occasion to announce, so it was neither on its parent's
inactive list (which would have got it prompted) nor contributing.

The parent, back on the ordinary `nRemote >= treeKids()` gate, waited for it
forever. The whole job froze, and the SIGUSR2 dump named it exactly: the root
at `redNo=1840 inProg=1 nContrib=4 nRemote=3 kids=4 inactive=0` while every
other PE sat at `redNo=1841` with nothing in flight.

Fix, two parts:

1. `CkReEvaluateReductionActivity()`, called where the window closes in
   `LBManager::ResumeClients`: sweep every reduction manager and give it the
   `checkIsActive` it would otherwise never get.

2. `checkAndAddToInactiveList` now prompts a newly-quiet kid whenever its
   announced round is at or before the one in progress (`red_no <= redNo`),
   and prompts it for the round the parent is actually in. Requiring the two
   to be equal lost the case where a kid's announcement is a round behind its
   parent, which is exactly what a late-populated newcomer produces.

Charm++ 6-5-4-5-6 with `+rescaleholdboundary` went from 0/3 to 3/3.

### R11. AMPI's startup depends on message order (2026-08-25, BY DESIGN)

Found by the randomized message queue added to Reconverse
(`+randomizedqueue <window>`, see `AMPI_SHRINK_EXPAND_PLAN.md` A10). With
delivery order perturbed from the first message, AMPI does not start: PEs die
in `ampiParent::init` on a null `ampiPeMgrProxy.ckLocalBranch()`, and in
`ampi::findParentAfterCreation` on a null `parentProxy[thisIndex].ckLocal()`.

AMPI brings itself up as a chain -- the `ampiPeMgr` group, the `TCharm` array,
`ampiParent` bound to it, `ampi` bound to that -- and each link reaches the
previous one synchronously through a local lookup. Nothing enforces that the
previous link exists; it holds because the creations are broadcast in order
and delivered in order. In an optimized build the assumption is not even
checked: the `CkAbort("AMPI can't find its parent!")` beside the lookup is
inside `#if CMK_ERROR_CHECKING`, so the symptom is a segmentation fault with
no diagnostic.

Not treated as a bug to fix. A bootstrap is a fixed sequence that runs once,
not concurrency, and reordering it does not model anything that can happen in
a real run. Instead the randomized window starts suspended and each layer
resumes it when its own startup is finished -- Charm++ in `_initDone`, AMPI in
`ampiInit` once `MPI_COMM_WORLD` exists -- and a rescale suspends it again for
the restore. Worth recording because it is a real constraint on the runtime:
any change that made group and array creation messages arrive out of order,
or that delivered them through a different path, would break AMPI startup in
this way.

### R12. A migrated rank can resume before its bound MPI_COMM_SELF arrives (FIXED 2026-08-25)

Seen once in three runs of AMPI 6 PE, 6-5-4-5-6, under `+randomizedqueue 8`.
A rank that the rescale's load balancing round moved to a different PE
segfaults on the far side, inside `AMPI_Migrate`:

```
removeUnimportantArrayObjsfromPeCache()   ampi.C:1213
AMPI_Migrate
AMPI_Main
```

`AMPI_Migrate` calls that function whenever `TCHARM_Migrate()` returns on a
different PE than it left. It does

```c
arrayObjs.erase(getAmpiInstance(MPI_COMM_SELF)->ckGetID().getID());
```

and `getAmpiInstance` is `comm2ampi`, which for anything but `MPI_COMM_WORLD`
resolves through `getCommStruct(comm).getProxy()[thisIndex].ckLocal()`. The
disassembly confirms the fault is the dereference immediately after
`ampiParent::comm2ampi(1000001)` returns: the rank's `MPI_COMM_SELF` element
is not local on the new PE at the moment its thread resumes.

So AMPI assumes that when `TCHARM_Migrate()` returns, every array element
bound to the rank has already arrived and been constructed. There is no null
check -- the `#if CMK_ERROR_CHECKING` guard that would have caught it is
elsewhere -- so the symptom is a bare SIGSEGV, the same shape as R11.

Reordering is what brings it out. The same campaign, run both ways:

| | Result |
|---|---|
| without `+randomizedqueue` | 6/6 |
| with `+randomizedqueue 8` | 5/6, and 2/3 in the matrix -- 2 failures in 9 |

Two failures in nine against none in six is not, by itself, a decisive count.
What makes it convincing is that the mechanism is an arrival-order dependency
and the two crashes are identical -- same instruction, different PE each time.

**Fixed** by guarding the lookup: 10/10 afterwards, with reordering on and
every run confirmed to have rescaled four times. The function is cache pruning, and an
element that has not arrived has nothing in this PE's cache to prune, so
skipping it is not a workaround for a missing wait -- there is nothing to wait
for. The other two erases are the running thread's own objects and cannot be
absent.

### R13. A non-blocking collective resumed a thread waiting on a different one (FIXED 2026-08-25)

Not a rescale bug at all — it reproduces on one process with no rescale in
sight — but it was found while building the test for the one gap R3 names, and
it would have made that test meaningless.

`ampi::irednResult`, the completion path for `MPI_Iallreduce` and friends,
ended with

```c
if (parent->resumeOnColl && parent->numBlockedReqs==0) thread->resume();
```

`resumeOnColl` means two different things. A thread parked inside a *blocking*
collective sets it and leaves `numBlockedReqs` at zero, tracking its own
request in `parent->blockingReq` instead. A thread parked in `MPI_Wait` on a
non-blocking collective sets it too, with `numBlockedReqs` at one. The test
above cannot tell them apart, so any unrelated non-blocking collective that
finished while a thread sat in a blocking one woke it early. The blocking call
then returned with its output buffer never written — silently, and with a
plausible-looking zero in it.

The same line has the opposite failure next to it. `MPI_Waitall` blocks
through `blockOnRecv`, which sets `resumeOnRecv`, not `resumeOnColl` — so the
test never fired for it and a `Waitall` on non-blocking collectives hung.
`MPI_Wait` escaped only because `RednReq::wait` happens to route through
`blockOnColl`.

Isolated with a four-mode probe: blocking-only, blocking-then-blocking, and
non-blocking-waited-immediately all passed; only a non-blocking collective left
outstanding across a blocking one failed.

Fixed by resuming when the thread is waiting on requests under *either* flag
and is not parked in a blocking collective of its own, which `blockingReq`
distinguishes. All four probe modes pass afterwards.

### R14. A late placeholder contribution was fatal (FIXED 2026-08-25)

Found by `examples/ampi/shrink_expand/subcomm.c`, which runs four reduction
trees per iteration instead of one. Two runs in two failed at the third
rescale with `Recv'd late remote contribution!`, and the diagnostic named it:

```
message redNo=25530 fromPE=4 nSources=0 worldGen=3;
this manager is at redNo=25531 (completed 25530, ... lcount=0 gcount=1
parent=-1 kids=4) in generation 3, group 41
```

`nSources=0`. `ckreduction.h` defines `sourceFlag == 0` as "a placeholder
message (meaning: nothing to report)" -- it carries no contribution at all.
The R6b settling window makes every barren PE send one of these per round in
place of declaring itself inactive, and closing the window does not recall the
ones already in flight, so one can arrive after its round has completed.

Aborting on it was wrong: it carried no data, the round completed without
needing it, and an empty message never touches the inactive list either.
`RecvMsg` now drops a late placeholder and still aborts for a late message
that actually carries sources -- which would genuinely mean a round closed
while data was outstanding.

Why several trees make it near-certain where one made it rare: each
communicator is its own manager with its own barren PEs, so the number of
placeholders in flight when the window closes scales with the number of trees.

### R15. The counter rebase dropped elements in flight (FIXED 2026-08-25)

The failure R6 predicted, arriving by a different route than R6 describes: not
early release, but hold-boundary mode with several reduction trees. Roughly
two runs in three ended at an expand with `ERROR! Too many contributions at
root!`. Instrumenting the abort gave the whole answer in one line:

```
6 sources but totalElements=5 (result->gcount=5 + gcount=0 + adj=0);
postRescale=1 eraMixed=0 lcount=1 nContrib=1 nRemote=3 kids=4 group=46
```

Six-member communicator, six sources, and a cluster sum of five. The root held
`lcount=1` with `gcount=0` -- a local contributor its global count did not
account for.

`rebaseCountersForRescale()` sets `gcount = lcount`. The commentary at the top
of `ckreduction.C` explains why that cannot be right in general:

> `gcount` is the net birth-death contributor count on this PE. When a
> contributor migrates away, `gcount` stays the same... We need a separate
> `gcount` because for a short time, a migrant [is in neither PE's `lcount`].

So `gcount = lcount` holds only when nothing is in flight, and at a rescale
something usually is. An element between two PEs at that instant is in
nobody's `lcount` and is dropped from the cluster sum permanently; every later
round then finds one more source than the count allows.

That is also why it looked like an early-release-only bug. With a single tree
the era-mixed override happened to mask it; with four trees there is always
some tree whose first post-rescale round is not era-mixed.

Fixed by repairing rather than tolerating. When the root can first *measure*
the truth -- every child subtree reported, all locals in -- the difference
between the sources that arrived and the count is exactly what the rebase
dropped, so it is added back to the root's own `gcount`, the only one that is
summed. One repair per rebase, the licence cleared by the round that measures
it, and the abort still fires for any mismatch a rebase does not explain.

Not reproduced in 8 further attempts, having reproduced on the first attempt
before.

### R16. The collective gate replaced the spanning-round machinery (2026-08-26)

`QUIESCENT_RESCALE_PLAN.md`, implemented. Instead of making a reduction
round survive the cut, the runtime now guarantees no round is crossing it:
after the rescale's migrations complete, every application (array) reduction
manager closes a gate, the cluster agrees per manager on the highest round
any PE holds state for, rounds drain to that mark, and only then does the
sequence proceed to the cut. The restore reopens the gates and drives
whatever queued behind them.

This *deletes* rather than supersedes: the doomed-exit flush and pass-through
(R1), the generation stamp and fromPE translation on reduction messages, the
per-kid completion gate (R2), the structural predicate and its era-mixed
licence (R2b), the settling window and placeholder protocol (R6b, and with
them R14's tolerance), and the counter repair (R15) are all gone from the
tree. The counter rebase is exactly `gcount = lcount`, correct because the
gate makes "nothing in flight" true rather than assumed. R6's hazard is
retired the same way: `adjVec` is no longer cleared, and any adjustment
still alive at a cut belongs to a gated future round the normal machinery
handles when it runs.

Where the old machinery ran, assertions now stand: a round in flight at
restore entry, a late remote contribution, or a count mismatch at the root
is fatal and named, never silently tolerated -- there is nothing left to
fall back to, by design.

One residual piece of cut-awareness remains in the protocol: inactivity
announcements (`CkReductionInactiveMsg`) carry the membership generation,
because one in flight at the cut names a PE in old-world numbering; stale
generations are dropped, and the reopen re-announces against the new tree.

Entries R1, R2, R2b, R6, R6b, R14 and R15 above are retained as history of
the counting problem this replaced.

Four gate bugs were found and fixed during validation, all local to the
gate's ~150 lines rather than spread across the deleted machinery: the
reopen must clear `is_inactive` before re-announcing (a suppressed
announcement is otherwise never re-made); the reopen must not be driven by
`maxStartRequest` (never-reducing arrays would wedge the next drain); the
close-report must include `completedRedNo` (a completed round's subtree
message may still be climbing the tree elsewhere — caught by the
restore-entry assertion in the first barrier-less campaign); and the raise
must drive parked rounds, not merely permit them (nothing else starts a
round whose contributions have all already arrived).

Validated: AMPI multi-tree 4/4 + 3/3 reordered, AMPI single-tree 4/4
reordered, Charm++ hold-boundary 3/3, early release 4/4, and — for the
first time ever — **barrier-less 5/5** (4→3→2→3→4 chains, no AtSync in the
application, collective drains of 33–93 ms per rescale with rounds
genuinely in flight).

### R17. Quiescence detection did not survive a rescale (FIXED 2026-10-08)

Every survivor re-runs `_initCharm` after the longjmp, and `initQd` allocated
a fresh `QdState` unconditionally. Three consequences, the third the worst:

1. PE 0's queue of pending `CkStartQD` callbacks was discarded, so a request
   outstanding at the cut never fired.
2. A detection round in flight at the cut met fresh state in the wrong stage
   (`_handlePhase2`'s stage assertion; compiled out in production builds, so
   silent corruption there).
3. The counters restarted at zero while survivors still held messages
   created before the cut. Those were later counted as processed against no
   creation, so the cluster-wide sums could never be equal again: **no QD
   after any rescale could fire**, request pending at the cut or not, unless
   nothing at all was queued at the cut.

Reproduced with `examples/charm++/shrink_expand/qd-rescale` (every phase ends
by QD alone, so a request is always pending): one barrier-less 4→3 shrink,
COMMIT seen, then no phase ever completed.

Fix:
- **Requests survive.** A survivor keeps its `QdState` (`initQd` →
  `CkQdRestoreAfterRescale`); `CkCoreState` and handlers registered with it
  hold that pointer anyway. The spanning tree is rebuilt for the new
  numbering.
- **Rounds are cancelled, not waited for.** At `RescaleGateClose` PE 0 stops
  starting rounds and queues new requests directly. A round already under
  way is abandoned: the restore resets every PE's round state, PE 0 stamps
  each round with the membership generation (`_rescaleGeneration`), and
  stale round messages are dropped wherever they turn up (Ccd condition
  lists are thread-local and survive the longjmp, so parked ones do turn
  up). The first version waited for the round instead and measured 60–250
  ms of gate drain in a busy application — a QD round advances only as PEs
  go idle; cancelling brought it back to 0.4–5 ms.
- **Counts are carried.** Reconverse's exit flush carries a fourth value in
  its allreduce (`CmiRescaleFlushCountFn`): each node's created-minus-
  processed. Its sum in the converged round — old world, departing nodes
  included, nothing in flight — is exactly the number of Charm++ messages
  still owed processing. After the restore every survivor's counters are
  zero except PE 0's, which takes that sum (`CmiRescaleFlushCarried`); QD
  compares only sums, so this is exact.
- **Deliberate drops are counted.** The restore's filter that drops
  old-world balancer messages now counts each as processed; otherwise the
  carried count stays ahead forever and QD never fires. Any future drop
  site on the rescale path has the same obligation.
- `CkQdReopenAfterRescale` (next to the collective gates' reopen) starts one
  fresh round for everything queued.

Any lasting imbalance in either direction makes QD hang rather than fire
early, so a QD-terminated phase completing after a cut is itself the check
that the carried count is exact; the test also verifies each phase's token
count, which catches early firing.

Validated (4 PE, barrier-less, every chain 4→3→2→3→4 with interior holes
unless noted; a step passes only on a new COMMIT followed by ≥5 more
QD-terminated phases with exact token counts): long phases 4/4, short
phases (QD firing every few ms, so the gate window often contains a phase
boundary) 3/3, `+randomizedqueue 8` 2/2, tail-only 1/1. A traced run showed
the round in progress cancelled at 3 of 4 cuts, stale phase-0 and phase-1
messages dropped after them, and 45–73 outstanding messages carried per cut.
Regressions with the change in: jacobi2d barrier-less 3/3 and boundary mode
(early release) 3/3, same chains.

Edges: on the UCX machine layer there is no carried count (requests survive,
counters restart at zero). TreeLB's rescale path bypasses the gate; the
cancellation and the carried count still apply there, only the stop on new
rounds before the cut does not.

### R18. A renumbered survivor's checkpoint writer named a dead PE (FIXED 2026-10-08)

`CkCheckpointWriteMgr` (a nodegroup, kept by survivors across the longjmp)
cached `firstPE = CkNodeFirst(CkMyNode())` at construction. A shrink that
removes an interior PE renumbers every PE above it; at the *next* rescale
that survivor's `ArmRescaleCut` sent its own checkpoint step to its old
number — "Destnode 3 out of range 3" on a 4→3 (remove PE 2) → 2 chain.
Tail-only chains never renumber anyone, which is why earlier campaigns never
hit it. The node range is now refreshed on every request.

### R19. A survivor's expected-load array kept its startup size (FIXED 2026-12-09)

`LBManager::lastLBInfo.expectedLoad` pointed at a node-static array that
`initnodeFn` sized to `CkNumPes()` once. A survivor keeps its `LBManager`
across the longjmp, so after an expand the pointer still named the startup
array (the re-run `initnodeFn` allocated a correctly sized one and leaked it),
and `CentralLB::ProcessReceiveMigration` wrote the new `CkNumPes()` doubles
into it at every LB step. On a job started at 4 PEs and grown to 8 that is 32
bytes past a 32-byte allocation, into whatever follows it on PE 0's heap; with
the usual layout that is an `_optSet` node, so the next rescale's re-init died
in `_registerCommandLineOpt` (`std::_Rb_tree_decrement`, SIGSEGV). Seen live
on AWS (4-2-6-8, then a swap of PEs 2-5 for four replacements) and reproduced
locally every time; at 6 PEs the overrun only reaches the next chunk's malloc
header, which is why the run survived until the job reached 8. The array is
now a vector owned by `LastLBInfo` and resized whenever it is written.
Verified live on AWS (ami-0162bb4ccfec2df56): started at 4 PEs, grew to 8, ran
LB at 8, then two rebalance swaps (4 out/4 in, 2 out/2 in) with no fault.
`globalSpeeds` (cklocation.C, proportional map only) has the same shape and is
not fixed.

### R20. A GPU newcomer probed for Isomalloc space after starting CUDA (FIXED 2026-12-09)

A joining process adopts the job's Isomalloc range and refuses to join if it
cannot host all of it (`CmiIsomallocAdoptRegion`). The original processes
probe for that range in `converseRunPe`, before `hapiInit`. A GPU newcomer
runs `hapiNewcomerWarmup` (CUDA context, CUPTI) while it waits to be
admitted, which is earlier than its own Isomalloc initialization, so its probe
ran after the driver had mapped memory below the shared libraries. On a T4
that lowered the top of the region it found by 768 MB, and the first GPU
expand over LCI on AWS (g4dn.xlarge, stencil2d, 4-3-4) aborted the newcomer:
"the job uses 10000000 - 7fffe0000000, and only 10000000 - 7fffb0000000 is
free here". `CmiIsomallocProbeEarly` now runs first thing in the warmup,
records the region, and `CmiIsomallocInitExtent` uses it instead of probing
again. CPU newcomers have no warmup and are unaffected. Verified on AWS
(ami-05b9d674f8e367d4e, LCI over tcp): three 4-3-4 trials, then a live
capacity-rebalance run that grew 2-3-4 and swapped 2 and then 1 spot nodes;
every newcomer joined.

### R21. GPU objects were never moved to a newcomer (FIXED 2026-12-09)

`GreedyRefineCentralLB`'s GPU-group path refused to move an object with device
data unless both GPU groups had room for it in the pool buffer. That buffer is
the `+gpushm` shared-memory staging area, and without the flag every PE
reports 0 bytes of it, so every such move between live PEs was vetoed. Only
objects leaving a departing PE moved (their source group is not looked up, so
the check is skipped). After a GPU expand the newcomer stayed empty: on AWS,
4-3-4 left the objects at 22/21/21/0 through every later LB step, while the
balancer printed `max_load=22, migrations=0` from all four of its solutions.
The pool check now applies only under `+gpushm`; the device-memory check still
applies. Not specific to rescaling: without `+gpushm` this balancer never
moved a GPU object between live PEs. The UCX GPU runs from 2026-08-14 predate
this code path, which is why they balanced. Verified on AWS
(ami-05b9d674f8e367d4e): after each expand and each swap the newcomers took
their share (16 objects per GPU at 4 GPUs), and a 4-GPU job ran at 3.2-3.3 s
per 1000 iterations against 4.4 s with the newcomer left empty.

## Residual failures on long chains (2026-08-25, OPEN)

With R2b, R6b, R7, R8, R10 and the R9 requirement understood, campaigns pass
repeatedly:

| Configuration | Result |
|---|---|
| Charm++ 6 PE, 6-5-4-5-6, held | 3/3 (was 0/3) |
| Charm++ 4 PE, 4-3-4-3-4, held | 3/3 |
| Charm++ 4 PE, 4-3-4-3-4, early release | 5/6 (was 2/5) |
| AMPI 4 PE, 4-3-4-3-4, defaults | 3/3 |
| AMPI 4 PE, 4-3-2-3-4, defaults | 3/3 |
| AMPI 6 PE, six-step chain, defaults | 2/2 |

One thing remains.

**Early release can still end a spanning round with "ERROR! Too many
contributions at root!"**, during the expand populate round. This is R6
observed rather than hypothesised: `rebaseCountersForRescale` clears `adjVec`,
so an element that migrated while the round was in flight is reconciled
nowhere.

Partly addressed: the rebase now marks the manager `eraMixedRound` when it was
mid-round at the cut, because the partial it is holding was built against the
counters the rebase just moved and no later message would flag it. That took
the 4-PE 4-3-4-3-4 campaign in early-release mode from roughly 4/6 to 5/6 --
an improvement, on a sample too small to call it more than that. What is left
needs the send gate `BARRIERLESS_RESCALE.md` calls for, plus preserving the
spanning round's adjustment across the rebase rather than only flagging it.

Hold-boundary avoids the whole class by construction, and is what AMPI uses by
default.

Measured pass rates, five runs each, driven by
`examples/ampi/shrink_expand` and `examples/charm++/shrink_expand/jacobi2d-iter`:
AMPI 4 PE shrink+expand 4/5, AMPI 4 PE 4-3-4-3-4 5/5, Charm++ 4 PE
shrink+expand 5/5, Charm++ 4 PE 4-3-4-3-4 2/5. The comparison is the useful
part: on the deeper campaign the plain Charm++ application fails more often
than the AMPI one, so what remains is in the shared machinery.

## Test gaps that would exercise these

1. >=8 PE shrink dooming an interior reduction-tree PE (R1, R2).
2. Broadcast-every-iteration app with a barrier-less cut mid-iteration (B1, B2).
3. Expand followed immediately by broadcasts, before the first post-restore
   reduction completes (B1).
4. A node-group reduction app across a cut (R4).
5. Pipelined / streamable reductions across a cut (R3).
