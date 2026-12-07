# Zerocopy Post API transfers and migrating array elements

A message to a `nocopypost` entry method reaches the receiving array element
twice. The first delivery runs the post entry method, in which the element
names the buffer the data goes into; the runtime then copies (same process),
reads with CMA (same host) or issues an RDMA get (otherwise) into that buffer,
and when the data is in place it queues the same message again, now an
ordinary message (`CMK_REG_NO_ZC_MSG`) whose buffer pointer is the posted
buffer. The second delivery runs the regular entry method with that pointer.
Between the two deliveries the element must not move: the pointer and the
data in flight belong to the copy of the element on this PE, which a move
packs and destroys. This chapter describes how a move decided in that window
is held until the regular entry methods have run.

## The count

Each location record (`CkLocRec`, cklocrec.h) counts its Post API transfers
that have started and whose regular entry method has not run
(`postTransfers`). Every counted transfer is recorded, so that a regular entry
method takes off the count only the transfer it belongs to:

- A point-to-point message is counted when its post entry method is about to
  run: the generated code calls `CkMigratable::ckPostTransferStarted`, which
  sets a bit in the message's envelope (`envelope::isPostCounted`). The same
  message is queued again for the regular entry method, so the bit travels
  with the transfer.
- A broadcast to an array is recorded on the record as the pair (array group,
  broadcast epoch) in `postBcasts`. Recording the same pair again does
  nothing. On each PE the broadcast is counted for every local element that
  has not yet taken that epoch (`CkArrayBroadcaster::awaits`): these are the
  elements that run its post and regular entry methods on this PE, at the
  delivery or from the broadcast store once they have the earlier epochs. An
  element whose epoch is already past it (it took the broadcast on another PE
  before moving here, or was inserted after the broadcast arrived) is not
  counted and does not receive it.
  - On the PE that makes the transfer, the count is taken when the first
    element's post entry method is about to run (`ckPostTransferStarted` ->
    `CkArray::notePostBcastStarted`): that element, which has already taken
    the epoch, and the awaiting ones.
  - On the other PEs of the process, which receive
    `CMK_ZC_BCAST_RECV_DONE_MSG` after the transfer, the count is taken in
    `CkArray::recvBroadcast` before the first post entry method runs there.
  The number of elements the per-process completion waits for
  (`NcpyBcastRecvPeerAckInfo`, `CkRdmaAsyncPostPreprocess` and
  `updateTagArray` in ckrdma.C) is the same number, `numAwaitingBcast`, and so
  is the test for "no other element here" in
  `handleArrayMsgOnChildPostCompletionForRecvBcast`. The tag array is indexed
  by an element's position among the PE's elements and is sized for all of
  them.
- The two loops that hand `CMK_ZC_BCAST_RECV_DONE_MSG` to the other elements
  (`CkArray::forwardZCMsgToOtherElems` on the PE that made the transfer, and
  the peer-PE branch of `recvBroadcast`) run from the last element to the
  first, so that an element that leaves in its entry method moves only an
  element already visited into its place, and skip an element that does not
  expect this epoch (`CkArrayBroadcaster::expects`) before calling
  `attemptDelivery`. The skip is needed because the regular entry method of
  the last counted element (`updatePeerCounter`) changes the type of the
  transfer's message to `CMK_ZC_BCAST_RECV_ALL_DONE_MSG`, for which
  `attemptDelivery` makes no epoch test, and a loop may still be running on
  that message. That is so for the forward loop in a process with one PE
  (with more PEs the change waits for the other PEs, which register after
  the loop), and for the peer-PE loop when the entry method is `[nokeep]`
  (otherwise each peer PE works on its own copy of the message).
- The count goes down just before each regular entry method runs: the
  generated code calls `CkMigratable::ckPostTransferDone` in the three places
  a regular entry method of a `nocopypost` entry of an array runs (the primary
  element's last message, which is the point-to-point `CMK_REG_NO_ZC_MSG` or
  the broadcast's `CMK_ZC_BCAST_RECV_ALL_DONE_MSG`, and the two paths of a
  secondary element of a broadcast). `notePostTransferDone` clears the
  envelope bit or removes the broadcast's pair; a regular entry method whose
  transfer is not recorded is an error (`CkAssert`), and changes nothing in a
  build without assertions.

Bound arrays share a location record, so the count covers all elements that
move together; the array group in the pair keeps their broadcasts apart.

## Holding a move

`CkLocMgr::emigrate` is the point every move passes through: `migrateMe`, a
balancer's order (`CkLocRec::recvMigrate`, directly, from the `readyMigrate`
buffer, or from the `+LBAsync` posted move), and a move resumed after another
deferral. When the record's count is not zero, `holdPostMove` records the
destination in `postMoveTo` and returns. A later decision replaces the
destination. While a move is held the location manager counts it in
`numPostMoveHolds`, and the held move counts as a migration in progress
(`CkMigrationStarted`) and as outstanding work for quiescence detection
(`QdCreate`), until the hold ends (`finishPostMoveHold`).

The regular entry method that brings the count to zero posts a
`PostMoveKickMsg` to the PE's own queue (`notePostTransferDone`); the move is
not made inline because that regular entry method still has to run on this
copy of the element. The kick's handler makes the move through
`resumeDeferredMigration`, which leaves it for the element's next safe point
when the application has closed its migration window (`ReadyMigrate(false)`),
as for any deferred move. If a new transfer was counted before the kick is
handled, the kick does nothing and the next completion posts another.

## Messages and broadcasts for an element whose move is held

- Point-to-point messages to the element are kept in
  `CkLocMgr::postHeldMsgs` (`holdForPostMove`, called from
  `_processArrayEltMsg` in ck.C and from `CkArray::deliverToElement`), with
  these exceptions:
  - the regular-entry-method message of a counted point-to-point transfer
    (its envelope bit is set);
  - any message that is not a new Post API message
    (`CMK_ZC_P2P_RECV_MSG`), while a request matched with `CkMatchBuffer` or
    `CkMatchNodeBuffer` on this PE or node still waits for its `CkPostBuffer`
    (`CkPostMatchesPending`), or while the record has a counted broadcast
    outstanding. Such a message may be the one whose entry method calls
    `CkPostBuffer`, on this element or (for a broadcast, whose first element
    waits for every element of the process) by way of another element.
  A new Post API message is always kept: it would start a transfer and
  lengthen the wait. It carries only source buffer descriptors; nothing has
  been copied for it.
- Broadcasts, ordinary and Post API, are delivered to the element as to any
  other. A Post API broadcast that starts during the hold is counted on the
  element before its post entry method runs, and the move then also waits for
  that broadcast's regular entry method.

When the hold ends, `finishPostMoveHold` sets the Charm++ handler on each kept
message (one kept on the inline delivery path was never queued) and pushes
them to the end of the PE's own queue, in the order they were kept. If the
element left, they are forwarded to its new PE like any message that arrives
after a move; if it stayed, they are delivered here. A message that was
already in the queue when the hold ended is handled before them. A message
kept after the scheduler counted it as processed is counted as created again
(`QdCreate`) so that its second processing balances.

## How long a move waits

The hold ends when the count is zero at the moment the kick is handled. The
count holds the point-to-point transfers outstanding when the move was
decided, a fixed set, and every Post API broadcast to the record's arrays
that starts on the PE before that moment. A broadcast's regular entry method
runs on the first element of the process only after every counted element of
the process has posted its buffer, and on an interior node of the broadcast's
spanning tree only after the child nodes have acknowledged. The wait is
finite when the application sends finitely many Post API broadcasts to the
array without waiting for the element to arrive.

The hold never ends if the `CkPostBuffer` of a counted transfer is called
only

- from a `nocopypost` entry method of a point-to-point message to the same
  element (that message is kept until the hold ends), or
- from `ResumeFromSync` of a load balancing step that ordered the element's
  move (the element is resumed where it lands, and it does not leave before
  the post).

This holds for a transfer of a broadcast as for a point-to-point one. The
manual states the rule.

## Load balancing

A balancer's order is recorded before any deferral (`recvMigrate`: the move
ledger entry, `lbOrderedTo`), and `emigrate` consumes it when the move is
made, so a held move is neither lost nor counted as dropped; the destination
counts the arrival when it comes. `CkLocRec::orderedMoveWaiting` covers a held
move as it covers a move waiting for device-channel work: an element whose
ordered move is held stays joined to the step when its PE resumes its clients,
and is handed back where it lands (async-lb.md).

## Limits

- A message delivered by a direct call that bypasses the array manager
  (`[inline]` and `[local]` entry methods) is not kept.
- An element destroyed (`ckDestroy`) while a transfer into it is outstanding
  is outside this protocol; so is the device Post API (ckrdmadevice.C), which
  has its own deferral (`outstandingChannelWork`). In a GPU build a move that
  waits for channel work after its Post API hold ended no longer keeps
  messages.
- Not changed by this protocol, and still open in ckrdma.C and ckarray.C:
  - A Post API broadcast starts on a process only if the PE that receives
    `CMK_ZC_BCAST_RECV_MSG` has an element, and its first element has not
    taken the epoch; a PE of the process with no awaiting element that is the
    last to register does not complete the per-process count
    (`updateTagArray` lowers the peer count and makes no completion test;
    only `updatePeerCounter` does). The first element's regular entry method
    then never runs, its count stays at 1, and every later move of it is
    held for ever.
  - The element that starts a broadcast's transfer on a PE is taken to be
    `localElemVec[0]`: `CMK_ZC_BCAST_RECV_MSG` and
    `CMK_ZC_BCAST_RECV_ALL_DONE_MSG` are handed to it, and the forward loop
    starts after it. If another element starts the transfer (it took the
    stored message through `bringUpToDate`), the regular entry method runs
    twice on `localElemVec[0]` and never on that element, whose count stays
    at 1: its later moves are held for ever.
  - An element that has not taken the epoch and reaches a PE after that PE
    counted its elements (it left a peer PE before
    `CMK_ZC_BCAST_RECV_DONE_MSG` arrived there, or another process before
    the broadcast did) is not counted. What it gets depends on the stored
    message at that time: the transfer started again, a secondary delivery
    nobody counted, the final delivery, or, when the store's slot has been
    consumed, nothing: it then stays at that epoch and receives no later
    broadcast.
  - A Post API broadcast taken from the store by an element that arrives, or
    that is behind because an earlier Post API broadcast is still in
    transfer, is delivered with whatever type the stored message has at that
    time (charm #4383). Two Post API broadcasts to one array whose transfers
    overlap on a process are not reliable for that reason.
  - An array created with `setBroadcastViaScheduler(true)` cannot receive a
    Post API broadcast: the per-element copy is a `ForArrayEltMsg`, which
    `handleMsgOnChildPostCompletionForRecvBcast` rejects.

## Where in the source

- src/ck-core/cklocrec.h, cklocation.C: `CkLocRec::postTransfers`,
  `postBcasts`, `postMoveTo`, `notePostP2PStarted`, `notePostBcastStarted`,
  `notePostTransferDone`, `_postMoveKickHandler`;
  `CkMigratable::ckPostTransferStarted`, `ckPostTransferDone`;
  `CkLocMgr::emigrate`, `holdPostMove`, `holdForPostMove`,
  `finishPostMoveHold`.
- src/ck-core/envelope.h: `isPostCounted`.
- src/ck-core/ckrdma.C: `CkRdmaAsyncPostPreprocess`, `updateTagArray`,
  `handleArrayMsgOnChildPostCompletionForRecvBcast`, `CkPostMatchesPending`.
- src/ck-core/ckarray.C, ckarray.h: `CkArray::recvBroadcast`,
  `notePostBcastStarted`, `numAwaitingBcast`, `deliverToElement`;
  `CkArrayBroadcaster::awaits`.
- src/ck-core/ck.C: `_processArrayEltMsg`.
- src/xlat-i/xi-Entry.C: the generated `ckPostTransferStarted` and
  `ckPostTransferDone` calls.
- tests/charm++/zerocopy/zc_post_migrate (one element, point-to-point) and
  zc_post_migrate_bcast (several elements per PE, broadcasts).
