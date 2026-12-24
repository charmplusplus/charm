# Routing a send to an array element

A message to a chare array element is routed on the sending PE. `CkSendMsgArray`
(src/ck-core/ckarray.C) looks up the sending PE's copy of the array's manager
group (`CkArray`, which holds the `CkLocMgr`), asks it where the element is,
and forwards the message to that PE or to the element's home PE. The lookup
needs the manager group to exist on the sending PE.

An array manager is a group, created by a broadcast from the PE that called
`ckNew`. Messages between two PEs are not delivered in order (Converse makes
no such promise, and reconverse's shared per-process receive queue, drained by
every PE thread, does reorder them), so a PE can receive a message that names
an array, such as a `CkCallback` into it or a proxy in a marshalled parameter,
before it has processed the broadcast that creates the array's manager. Both
sides of array messaging allow for this.

## Receiving for a group that does not exist yet

A message that arrives for a group, or for an array whose manager group is
not yet created on the receiving PE, is held in that PE's group table
(`_lookupGroupAndBufferIfNotThere`, src/ck-core/ck.C). When
`CkCreateLocalGroup` creates the group, `CkReadyEntry` re-enqueues the held
messages. Array element messages arriving at a PE without the manager take
this path through `_processArrayEltMsg`.

A group that was created and then destroyed on the PE has a ready entry with
no object: the object is set before the constructor runs, the entry is marked
ready after it, and `~IrrGroup` clears the object. `CkArray::ckDestroy`
deletes the array's `CkArray` and its `CkMulticastMgr` (every array has one by
default), and its `CkLocMgr` and `CkLocCache` when no other array is bound to
them; otherwise `CkLocMgr::deleteManager` removes the array from the manager's
list, and the arrays bound to it go on, whichever of them was created first.
CkIO deletes its `BufferNodeMap` and `ReadAssembler` groups. A message
that reaches such a group can never be delivered, so
`_lookupGroupAndBufferIfNotThere` frees it and counts it processed for
quiescence. This needs every message passed to it to have been counted:
Charm++ messages are counted when they are sent, and `_createGroup` and
`_createNodeGroup` count every copy of a creation message, the creating PE's
own included.

The dependency check (`isGroupDepUnsatisfied`) uses the same lookup, so any
message with a group dependency whose dependency was destroyed on the PE is
freed the same way: a creation message, or an entry-method call made with
`CkEntryOptions::setGroupDepID` or CkDyn's `group_dep`. The entry method does
not run. For a creation message this leaves that group missing on the PE
(charm#4400, item 1).

## Sending from a PE that has no manager yet

`CkSendMsgArray`, `CkSendMsgArrayInline` and `CProxyElement_ArrayBase::ckSend`
(the path of a generated proxy call such as `a[i].foo()`) hold the send when
the sending PE has no local branch of the manager, and
`CProxy_ArrayBase::ckInsertIdx` (the path of `a[i].insert()`) holds the
insert. A generated call to an `[inline]` entry method is not held: it calls
`ckLocal()` before `ckSend`, and `ckLocal()` needs the branch.
The send (entry index, message, element index, options) or the insert
(constructor entry index, constructor message, element index, proposed PE)
goes into a per-PE table keyed by the manager's group id
(`deferredArraySends`, ckarray.C). `CkCreateLocalGroup` calls
`_ckArrayFlushDeferredSends` after the new group is ready. The flush
re-issues every held send for that group id through `CkSendMsgArray`, in the
order it was held. A held inline send (`CkSendMsgArrayInline`, or `ckSend`
with `CK_MSG_INLINE`) is re-issued as a queued send, since there was no
manager to deliver inline to when it was called.

The flush does not perform a held insert. It queues it on this PE as a
Converse message (`CkInsertIdxMsg`, at the back of the scheduler queue), and
the message's handler, `ckInsertIdxHandler`, calls `ckInsertIdx` on a later
scheduler turn. So a held send is issued before the inserts held with it; a
send to an element whose insert has not run yet waits until the element's
location is known, as any send to an element not inserted yet does.

Queuing the insert makes its element's constructor run after the handler
that created the branch has returned. When the element is placed on this PE
(the PE given to `insert()`, else `CkArray::findInitialHostPe`'s choice), the
constructor would otherwise run inside that handler, because
`insertElement` is `[inline]`. At startup on a PE other than 0 that handler
is `_processBufferedBocInits` (src/ck-core/init.C), which creates the groups
the main chare created, in creation order. The queued insert runs after
`_initDone` has set `_charmEpoch` to 1, so every group the main chare created
has a branch on the PE and the constructor runs as any entry method does
after startup.

If the array was already destroyed on the sending PE (its group-table entry
is ready, as above), `deferArraySend` frees the message instead of holding
it: a send or insert to an array already destroyed on this PE is a program
error, and no flush would ever come for it. A queued insert whose array is
destroyed on the PE before its handler runs takes the same path:
`ckInsertIdx` finds no branch, and `deferArraySend` frees the constructor
message.

The table is per PE and keyed by group id. A group creation costs one hash
lookup in it, and nothing else.

## Quiescence

A send counts toward quiescence (`CpvAccess(_qd)->create()`) in
`_prepareOutgoingArrayMsg`, when the message is handed to the machine layer,
which is after the manager lookup; an insert is counted when `ckInsertIdx`
sends its `insertElement` message. A held send or insert is therefore not
counted yet.
The manager's creation message is counted by `_createGroup`, with one
`create(CkNumPes())` for the broadcast copies and the creating PE's own copy,
and is unprocessed on this PE for as long as the send or insert is held; the
flush runs inside the handler that processes that message, before control
returns to the scheduler. The flush counts each insert it queues
(`QdCreate(1)`), and `ckInsertIdxHandler` counts it processed (`QdProcess(1)`)
in the same handler call in which `ckInsertIdx` counts the `insertElement`
message. So at every point where a quiescence sample can be taken, the
creation message, the re-issued send, the queued insert or its
`insertElement` message is counted as outstanding.

A held send or insert waits only until the creation broadcast is processed on
its PE, and the flush is unconditional then. The exception is an array whose
creation message was freed because a group it depends on was destroyed on the
PE (above): what is held for it there is never re-issued, and since it is not
counted, quiescence still completes.

## Where in the source

- src/ck-core/ckarray.C: `DeferredArraySend`, `deferArraySend`,
  `_ckArrayFlushDeferredSends`, `CkInsertIdxMsg`, `queueHeldInsert`,
  `ckInsertIdxHandler`, `CkSendMsgArray`, `CkSendMsgArrayInline`,
  `CProxyElement_ArrayBase::ckSend`, `CProxy_ArrayBase::ckInsertIdx`,
  `CkArray::sendMsg`.
- src/ck-core/ck.C: `CkCreateLocalGroup` (calls the flush after
  `CkReadyEntry`), `_lookupGroupAndBufferIfNotThere`, `isGroupDepUnsatisfied`,
  `_processArrayEltMsg`, `_prepareOutgoingArrayMsg` (quiescence count),
  `_createGroup`, `_createNodeGroup`.
- src/ck-core/init.C: `_processBufferedBocInits`, `_initDone` (startup on a
  PE other than 0).
- contrib/reconverse/README.md, "Messages to one destination can be
  reordered", for the delivery-order property this design allows for.
