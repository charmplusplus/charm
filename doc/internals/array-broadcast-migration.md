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
(`bcastNo`, pupped with the element). A new element is stamped with the
highest epoch its PE has seen plus one (`ckElementStamp`), so it receives
only broadcasts sent after its creation.

## Delivery

On arrival a broadcast is stored in the PE's `storedBcasts` queue, indexed by
epoch (`ingestIncoming`), then offered to every local element
(`attemptDelivery`). An element whose expected epoch is lower has missed an
earlier broadcast and is skipped for now; one whose epoch is higher has
already received this broadcast elsewhere and is skipped for good. An element
that takes the broadcast then also takes every stored broadcast that follows
in sequence (`bringUpToDate`).

When an element arrives on a PE, after its pup, the broadcaster runs the same
catch-up (`ckElementArriving`). This covers both orders in which a broadcast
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
advancing its epoch, so the broadcast stays in the store and the catch-up on
`ckJustMigrated` delivers it.

The store (`BcastQueue`, ckarray.h) keeps one slot per epoch from its head
upward. A slot records whether its broadcast has arrived (seen), the message
while the store still owns it, and whether the message is held by a zero-copy
transfer. Freeing always starts at the head and stops at the first epoch not
seen yet, because a broadcast still on its way may be older than a stored one
(the next section says why), and at a held slot. Spring cleaning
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

A zero-copy broadcast (`CMK_ZC_BCAST_RECV_MSG`) reaches one PE of each
process, where it is delivered first to one local element, the primary, which
posts its buffers; the transfer then runs on the same message. When it has
read the data, the other local elements receive the message as
`CMK_ZC_BCAST_RECV_DONE_MSG` (`CkArray::forwardZCMsgToOtherElems`), each with
its post entry method, then the other PEs of the process
(`sendRecvDoneMsgToPeers`). When all have posted, the primary receives the
message once more as `CMK_ZC_BCAST_RECV_ALL_DONE_MSG`, which frees it
(`CkArrayBroadcaster::zcAllDone`, which finds the primary by its id).

One count per process decides when that happens. It starts with one unit per
PE of the process. Each PE, the first one when the data has been read
(`CkArray::zcTransferDone`) and every other one when the message reaches it,
adds the local elements at or behind the broadcast's epoch (`zcCount`), hands
the message to those at the epoch, and then takes its own unit off
(`decBcastCount`), so a PE with no element never leaves the count waiting. A
counted element takes one off after its regular entry method. An element
behind the epoch is counted and gets the message, with its post entry method,
when it catches up. One still reading its pup buffers is not counted.

The store holds the slot from the first delivery (`performDelivery`) until
every counted local element has the message and the PE's unit is off the
count (`zcMaybeRelease`). Before the PE counts, the catch-up
(`bringUpToDate`) stops at the held slot and the element waits at that epoch;
the delivery after the count reaches it. After the count, an element that was
not counted, one that arrived since or was reading its pup buffers, gets the
regular entry method from a packed `CMK_ZC_SEND_DONE_MSG` copy that carries
the data (`CkRdmaBcastCopyWithData`), made by the first PE when the data has
been read and shared by the other PEs, one reference each. Once the slot is
released it keeps the copy, for elements that arrive later; each delivery
unpacks its own copy of the stored one, so the PEs share it read-only. The
copy, one payload per process, is kept until cleaning, as an ordinary
broadcast is; making it costs an allocation and a copy of the data on the
first PE per broadcast, which an array with stable locations avoids. A counted element
that leaves or is destroyed before it takes the message comes off the count,
and one that leaves gets the copy where it arrives. One whose entry method
destroys or moves it has taken the message, so the slot is checked after that
delivery too. One that has taken the message but has not yet posted its
buffers with `CkPostBuffer` keeps its unit, so leaving or being destroyed
before it posts leaves the count waiting (the manual does not support
migrating a chare with pending transfers). A primary that leaves before its
regular entry method aborts the run; one that is destroyed is skipped.
(Reconverse completes a broadcast of the zero-copy send API on the sending
side and forwards the payload inline as `CMK_ZC_SEND_DONE_MSG`, so that
broadcast does not take the receive path.)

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
`recvBroadcast`, after an arriving or newly created element has caught up,
and after the zero-copy forwarding (`CkArrayBroadcaster::releaseDelivered`).
It frees every stored broadcast older than the lowest expected epoch among
the PE's elements, under the same stopping rule as spring cleaning. A
broadcast is then held only while an earlier one is still on its way, and the
ordering above holds. When the last local element to receive a plain
broadcast is the one the store would free right afterwards, it takes the
original message instead of a copy (`isFinalRecipient`), so an array with one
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
- src/ck-core/ckarray.h: `BcastQueue` (`releaseBelow`, `hold`, `release`, `consume`, `pup`, `clear`).
- src/ck-core/ckrdma.C: `CkRdmaBcastCopyWithData`, `updateTagArray`, `decBcastCount`.
- src/ck-core/ckarray.C: `CkArrayBroadcaster::flushState`, `CkArray::restampBroadcast`
  (in-memory rollback).
- src/ck-core/ckarray.h: `CkArrayBroadcaster` (`ckElementStamp`,
  `ckElementArriving`), `CkArray::stableLocations`.
- src/ck-core/init.C: `+noAnytimeMigration`.
- src/libs/ck-libs/ampi/ampi.C: `isMigrateWithCollsEnabled`,
  `checkNoCollectiveOutstanding`, the `setAnytimeMigration` calls.
- tests/charm++/bcast_zcpup: broadcasts while elements with `pup_buffer`
  data migrate to another process; the handler checks that `ckJustMigrated`
  ran first.
- tests/charm++/zerocopy/bcast_post_migrate: an element arrives during a
  Post API broadcast: on the first receiving PE before the data is read and
  before the ALL_DONE delivery, and on another PE of the process.
- tests/charm++/zerocopy/bcast_post_many: Post API broadcasts sent back to
  back, so elements are behind when the next one is counted, on a default
  array with an element moving each round and on a stable-locations array; a
  process whose other PEs have no element; a posted buffer smaller than the
  source; a primary that posts A after B, so every other element catches up
  to B through the held slot, where one of them destroys or moves itself. Every
  line checks the order of the post entry methods.
- tests/charm++/atsync_reduction: reductions in flight across an AtSync
  balancing step; with `-s -d`, an array with stable locations keeping the
  promise; `-o` checks the delivery order; `-z` starts each step with a
  zero-copy broadcast.
- contrib/reconverse/README.md, "Messages to one destination can be
  reordered".
