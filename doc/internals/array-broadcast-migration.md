# Array broadcasts and migrating elements

A broadcast to a chare array is one message per PE, delivered by that PE's
branch of the array manager (`CkArray::recvBroadcast`, src/ck-core/ckarray.C)
to every element that is local when the message is processed. Elements move
between PEs, by `migrateMe` or at a load balancing step, while broadcasts are
in flight. The `CkArrayBroadcaster` listener (ckarray.C, ckarray.h) makes
every element receive every broadcast exactly once regardless.

## Epochs

PE 0 serializes the array's broadcasts (`CkArray::sendBroadcast`): each gets
the next epoch number before it is sent to all PEs. Each element carries the
epoch of the next broadcast it expects, in the broadcaster's listener data
(`bcastNo`, pupped with the element). After an array's initial population
(`ckNew(n)`, or inserts by any chares followed by `doneInserting`), only
elements of the same array insert, and a new element inherits its creator's
position in the sequence of reductions, broadcasts and AtSync steps (manual,
"Dynamic Insertion"; nothing checks the rule yet, feature-combinations.md,
section 5). The runtime implements the inheritance with the state of the
inserting PE: a new element is stamped on the PE that calls `insert()`,
during the call, not on the PE that constructs it:
`CProxy_ArrayBase::ckInsertIdx` runs `CkArray::prepareCtorMsg`, which calls
every listener's `ckElementStamp`, before it sends `insertElement`. The
broadcaster stamps the highest epoch that PE has seen plus one, so the
element receives every broadcast that had not reached the inserting PE at the
call. The reduction manager is stamped in the same loop:
`CkReductionMgr::contributorStamped` (ckreduction.C) adds the element to the
inserting PE's `gcount` and gives it that PE's current reduction number, or
the next one if a round is in progress there; `contributorCreated` on the
constructing PE excludes it from that PE's `lcount` for the earlier rounds.
That state is the creator's own position when the creator contributed to
the current round before inserting, or when the insert happens in a
quiescent phase (the AMR mini-app inserts between phases separated by
quiescence detection). An element that contributes and then inserts
therefore gives its children its own next round
(tests/charm++/member_insert), unless a contribution to that next
round had already reached its PE: `finishReduction` then starts the next
round as it completes the current one, and the children get the round after.
Before `doneInserting` has reached the PE, and between `beginInserting` and
`doneInserting` (`creating` in both cases), a contribution does not start
the round (`startReduction`), so children inserted after it get the current
round unless the round had started before; they do not receive the
broadcast being handled.

## Delivery

On arrival a broadcast is stored in the PE's `storedBcasts` queue, indexed by
epoch (`ingestIncoming`), then offered to every local element
(`attemptDelivery`). An element whose expected epoch is lower has missed an
earlier broadcast and is skipped for now; one whose epoch is higher has
already received this broadcast elsewhere and is skipped for good. An element
that takes the broadcast then also takes every stored broadcast that follows
in sequence (`bringUpToDate`).

When an element arrives on a PE, after its pup, the broadcaster runs the same
catch-up (`ckElementArriving`). The location manager calls the array's
listeners itself, outside the element's overridable hooks, through `final`
methods of `ArrayElement`, so an override of a hook that does not call the
base class still leaves the reduction manager's contributor counts and the
broadcast epochs right. Leaving: `ckListenersLeaving` (every listener), then
`ckAboutToMigrate`. Arriving (`CkLocMgr::callArrived`), for every element
bound to the location in turn at each step: `ckListenersArrived` (every
listener but the broadcaster: the reduction manager's count, user
listeners), then `ckJustMigrated`, then `ckMissedBroadcasts` (the
broadcaster's catch-up). The hook can thus contribute or migrate the element
with the count already right, and a missed broadcast finds the element set
up by its hook. The location manager stops after any step that removed the
location's record: the element migrated away, or deleted itself with no bound
element left. A bound element that deleted itself is skipped by the later
steps. `CkLocRec::invokeEntry` returns false when the entry method deleted the
element, also when the record lives on for a bound element: each call in
progress has a frame on its stack, linked from the record, which
`~CkMigratable` and `~CkLocRec` mark. An `invokeEntry` call must return, or
its record must already be deleted, before its stack is released: a thread
freed while suspended inside a nested `invokeEntry` would leave its frame
linked. So a broadcast of `ckDestroy` to one of two
bound arrays delivers nothing more to a deleted element. This covers both orders in which a broadcast
and a migration can meet: a broadcast that reached the destination PE before
the element is in the store and is delivered on arrival; one that reached the
source PE before the element left was delivered there, and its epoch tells
the destination to skip it.

An element whose pup used `pup_buffer` and arrived from another process is
in the local element table before its zero-copy reads complete, and its
`ckJustMigrated` runs only when they have (`CkLocMgr::immigrateWithDevice`,
`processAfterActiveRgetsCompleted`). While the reads are pending the element
is listed in the location manager's `bufferedActiveRgetMsgs`, where ordinary
messages to it wait. `attemptDelivery` skips such an element without
advancing its epoch, so the broadcast stays in the store and the catch-up
after `ckJustMigrated` delivers it.

The store (`BcastQueue`, ckarray.h) keeps one slot per epoch from its head
upward. A slot records whether its broadcast has arrived (seen) and the
message while the store still owns it. Freeing always starts at the head and
stops at the first epoch not seen yet, because a broadcast still on its way
may be older than a stored one (the next section says why). Spring cleaning
(`CkArrayBroadcaster::springCleaning`, on the array's periodic timer) frees
up to the newest epoch seen at the previous pass under that rule, so a
broadcast is kept for one to two minutes after it arrived.

Epochs are 32-bit sequence numbers that wrap around. They are never compared
with `<`: `ck::bcastEpoch::diff(a, b)` (ckarray.h) gives the signed distance
from `b` to `a`, and `next` and `later` are built on it. That is right as long
as the epochs in use at one time (from the store's head to the newest
broadcast sent) span less than 2^31, which the cleaning above guarantees for
any realistic broadcast rate. The testing option `+bcastEpochBits N` makes the
epochs wrap at 2^N, so that a short run crosses the wrap many times
(`tests/charm++/bcast_epoch_wrap` uses 16); because a minute of broadcasts can
exceed such a small range, the store then also runs the cleaning pass every
2^(N-3) broadcasts, after the broadcast that reaches the count has been
delivered. The option is therefore valid only while every migrating element
arrives within 2^(N-3) broadcasts, where a normal run allows one to two
minutes. A broadcast that arrives more than half the range away
from the head aborts with "arrived after the broadcast store released it".

A checkpoint saves the head and the newest epoch seen, not the messages
(`BcastQueue::pup`). On restart the head starts past the newest epoch seen,
because the epochs below it do not arrive again and a head waiting for one of
them would never move, so every later broadcast would stay stored. The
elements restored on the PE expect that same epoch or a later one.

An in-memory rollback (memckpt.md) restores elements in the same processes,
whose array managers have kept counting. After the rollback's quiescence
every stored broadcast has reached every local element, so
`CkArrayBroadcaster::flushState` empties the store and moves its head past
the newest epoch seen, keeping that epoch (`BcastQueue::clear`), and each
restored element is restamped to expect the next one
(`CkArray::restampBroadcast`, called from `CkLocMgr::pupElementsFor` with
`rebuild`). The epoch saved in the element's checkpoint is discarded: the
broadcasts it would ask for were delivered before the rollback and are not
sent again.

A slot's message can leave the store before its epoch is freed: on an array
with stable locations (next sections) the last local element to receive a
broadcast takes the original message, which its delivery frees, and the store
marks the slot consumed (`consumeBcast`): the message is gone, but the epoch
counts as seen, so the head can move past it. A `nocopy` broadcast reaches
`recvBroadcast` with its transfer complete, as `CMK_ZC_SEND_DONE_MSG`, which
carries its payload inline and is stored and delivered like any other
broadcast. A `nocopypost` entry method takes point-to-point messages only; a
broadcast to one aborts at the sender.

## Order

The epochs also order broadcasts. A PE processes broadcasts in whatever order
the machine layer delivers them, and on reconverse two broadcasts from one PE
can arrive in either order: a group broadcast travels within a process as one
node-level message, which whichever PE is free takes from the process's node
queue and fans out to the PEs, so two broadcasts taken by two PEs are fanned
out concurrently. The element that expects epoch n is skipped for epoch n+1,
which waits in the store, and takes both in sequence when n arrives. Every
element therefore receives the array's broadcasts in one order, the order in
which PE 0 stamped them, in both modes below.

That consistency is the whole guarantee. A broadcast issued on another PE
reaches PE 0 as a point-to-point message to the array manager's branch
(`sendBroadcast`), and two such messages can be reordered on the way like
any other pair of messages, so two broadcasts issued by one PE may be stamped
in either order. The reduction results checked by tests/charm++/
atsync_reduction `-o` are issued on PE 0, where the reductions complete, so
they are stamped in completion order; that is a property of the test, not a
promise.

## Arrays with stable locations

`CkArray::stableLocations` is set when both hold at array creation:

- the array was created with static insertion (`CkArrayOptions::
  setStaticInsertion(true)`, the default for a `ckNew` with a nonzero
  initial size);
- anytime migration is off (`CkArrayOptions::setAnytimeMigration(false)`, or
  `+noAnytimeMigration` on the command line, which makes that the default).

These flags are the program's promise that no broadcast to the array is in
flight while an element moves. Elements of such an array may still migrate at
a load balancing step, so the promise covers that step: every broadcast,
including the result of a reduction whose callback broadcasts to the array,
must have been delivered everywhere before the elements call `AtSync`. A
broadcast that reaches the source PE after an element left and the destination
before it arrived is lost to that element; in the other order the element
receives it twice.

Under the promise no element will ever need a broadcast that every element on
its PE has received, so such an array keeps no spring cleaning timer and
instead frees the stored broadcasts after every delivery path: at the end of
`recvBroadcast`, and after an arriving or newly created element has caught up
(`CkArrayBroadcaster::releaseDelivered`).
It frees every stored broadcast older than the lowest expected epoch among
the PE's elements, under the same stopping rule as spring cleaning. A
broadcast is then held only while an earlier one is still on its way, and the
ordering above holds. When the last local element to receive a plain
broadcast is the one the store would free right afterwards, it takes the
original message instead of a copy (`isFinalRecipient`, then
`consumeBcast`), so an array with one
element per PE receives broadcasts without a copy, as it did before
broadcasts were stored for it. Everything else, storing, the epoch check and
the catch-up, is the same code in both modes.

If the promise is broken, an element arrives expecting an epoch below the
head of the store on its new PE; it could never catch up and would receive
no further broadcast. `bringUpToDate` aborts in that case and names the
cause.

In the tree, TCharm, AMPI and CkIO sessions create their arrays with these
flags. AMPI keeps the promise by refusing `AMPI_Migrate` with a non-blocking
collective outstanding (`checkNoCollectiveOutstanding`, ampi.C), because the
results of `MPI_Iallreduce`, `MPI_Ibarrier` and the others are broadcasts to
the ampi array. With `+ampiMigrateWithCollectives`, or
`+ampiEnableMigrateToPe` which implies it, AMPI creates its arrays with
anytime migration on and allows collectives to be outstanding across a
migration, at the memory cost of broadcasts kept until spring cleaning.

## Where in the source

- src/ck-core/ckarray.C: `CkArray::CkArray` (sets `stableLocations`),
  `CkArray::sendBroadcast`, `CkArray::recvBroadcast`,
  `CkArrayBroadcaster::ingestIncoming`, `attemptDelivery`,
  `bringUpToDate`, `releaseDelivered`, `springCleaning`.
- src/ck-core/ckarray.h: `BcastQueue` (`releaseBelow`, `consume`, `pup`, `clear`).
- src/ck-core/ckarray.C: `CkArrayBroadcaster::flushState`, `CkArray::restampBroadcast`
  (in-memory rollback).
- src/ck-core/ckarray.h: `CkArrayBroadcaster` (`ckElementStamp`,
  `ckElementArriving`), `CkArray::stableLocations`.
- src/ck-core/ckarray.C: `ArrayElement::ckListenersLeaving`,
  `ckListenersArrived`, `ckMissedBroadcasts`; src/ck-core/cklocation.C:
  `CkLocMgr::callArrived` and the calls in `emigrate`, `immigrateWithDevice`,
  `processAfterActiveRgetsCompleted`, `resume`.
- tests/charm++/migrate_hooks: elements whose hook overrides skip, or call,
  the base class migrate, with a broadcast in flight; a user listener checks
  it runs once per migration, before the hooks.
- src/ck-core/init.C: `+noAnytimeMigration`.
- src/libs/ck-libs/ampi/ampi.C: `isMigrateWithCollsEnabled`,
  `checkNoCollectiveOutstanding`, the `setAnytimeMigration` calls.
- tests/charm++/bcast_zcpup: broadcasts while elements with `pup_buffer`
  data migrate to another process; the handler checks that `ckJustMigrated`
  ran first.
- src/ck-core/ckarray.C: `CProxy_ArrayBase::ckInsertIdx`,
  `CkArray::prepareCtorMsg` (stamping on the inserting PE);
  src/ck-core/ckreduction.C: `CkReductionMgr::contributorStamped`,
  `contributorCreated`.
- tests/charm++/member_insert: elements contribute, then split by inserting
  two children on their PE and destroying themselves; every round must count
  exactly the live elements, and the children must contribute first to the
  next round and receive the next broadcast but not the current one.
- tests/charm++/atsync_reduction: reductions in flight across an AtSync
  balancing step; with `-s -d`, an array with stable locations keeping the
  promise; `-o` checks the delivery order; `-z` starts each step with a
  zero-copy broadcast.
- contrib/reconverse/README.md, "Messages to one destination can be
  reordered".
