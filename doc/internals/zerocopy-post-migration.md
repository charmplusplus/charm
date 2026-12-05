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
(`postTransfers`):

- It goes up when the post entry method is about to run, in
  `CkRdmaAsyncPostPreprocess` (ckrdma.C), called by the generated code before
  the post entry method. For a point-to-point message the receiving element is
  counted and the message is remembered (`postP2PMsgs`). For a broadcast to an
  array, the per-PE transfer that starts at the first local element covers
  every local element (the peer counts and the tag array in
  `NcpyBcastRecvPeerAckInfo` are sized from the local element count then), so
  every local element is counted (`CkArray::notePostBcastStarted`).
- It goes down just before each regular entry method runs: the generated code
  calls `CkMigratable::ckPostTransferDone` in the three places a regular entry
  method of a `nocopypost` entry of an array runs (the primary element's last
  message, which is the point-to-point `CMK_REG_NO_ZC_MSG` or the broadcast's
  `CMK_ZC_BCAST_RECV_ALL_DONE_MSG`, and the two paths of a secondary element
  of a broadcast). An element that arrived during a broadcast's transfer was not
  counted and runs a regular entry method anyway; the count does not go below
  zero.

Bound arrays share a location record, so the count covers all elements that
move together.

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
as for any deferred move.

## Messages for an element whose move is held

The wait is bounded only if no new transfer starts during it. So while a move
is held:

- Messages to the element are kept in `CkLocMgr::postHeldMsgs`
  (`holdForPostMove`, called from `_processArrayEltMsg` in ck.C and from
  `CkArray::deliverToElement`), except the regular-entry-method messages of the
  counted point-to-point transfers, recognized by their address in
  `postP2PMsgs`. A Post API message kept this way carries only source buffer
  descriptors; nothing has been copied for it.
- Exception: while any request matched with `CkMatchBuffer` or
  `CkMatchNodeBuffer` on this PE or node is still waiting for its
  `CkPostBuffer` (`CkPostMatchesPending`), only Post API messages are kept.
  Any other message may be the one whose entry method calls `CkPostBuffer` for
  a counted transfer, and keeping it would stop the count from ever reaching
  zero.
- A Post API broadcast to the array that arrives while any element of the PE
  holds a move is not started (`CkArray::recvBroadcast`): it stays in the
  broadcast store, held, with its epoch in the broadcaster's
  `deferredPostEpochs`, and no element takes that epoch from the store
  (`bringUpToDate`). Skipping only the leaving element is not possible, because
  the per-PE transfer counts every local element. When the last hold on the
  PE ends, a kick (`id == 0`) starts the deferred broadcasts
  (`CkArray::startDeferredPostBcasts`) at the first local element, as
  `recvBroadcast` would have; an element that left is no longer counted, and
  receives the broadcast where it lands.
- Ordinary broadcasts are delivered to the element as usual: its broadcast
  epoch moves with it.

When the hold ends, `finishPostMoveHold` pushes the kept messages to the PE's
own queue in order. If the element left, they are forwarded to its new PE like
any message that arrives after a move; if it stayed, they are delivered here.
A message kept after the scheduler counted it as processed is counted as
created again (`QdCreate`) so that its second processing balances.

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
- A Post API broadcast that reaches an element through the store on its
  arrival (charm #4383) is outside this protocol.

## Where in the source

- src/ck-core/cklocrec.h, cklocation.C: `CkLocRec::postTransfers`,
  `postMoveTo`, `postP2PMsgs`, `notePostTransferStarted`,
  `notePostTransferDone`, `_postMoveKickHandler`; `CkLocMgr::emigrate`,
  `holdPostMove`, `holdForPostMove`, `finishPostMoveHold`,
  `startDeferredPostBcasts`.
- src/ck-core/ckrdma.C: `CkRdmaAsyncPostPreprocess`, `CkPostMatchesPending`.
- src/ck-core/ckarray.C, ckarray.h: `CkArray::recvBroadcast`,
  `notePostBcastStarted`, `startDeferredPostBcasts`, `deliverToElement`;
  `CkArrayBroadcaster::deferredPostEpochs`, `bringUpToDate`.
- src/ck-core/ck.C: `_processArrayEltMsg`.
- src/xlat-i/xi-Entry.C: the generated `ckPostTransferDone` calls.
- tests/charm++/zerocopy/zc_post_migrate.
