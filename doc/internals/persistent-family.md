# Regions, counters and targets: the Charm++ layer

This chapter describes the Charm++ layer of the persistent family:
`CkRegion`, `CkCounter`, `CkTarget`, `CkPut`, `CkGet` and `CkSignal`
(`src/ck-core/ckpersistent.h`), as implemented in
`src/ck-core/ckpersistent.C`, with the runtime's records in
`src/ck-core/ckpersistent-impl.h`. It sits on reconverse's regions, counters
and attachments (`contrib/reconverse/include/conv-region.h`), which have their
own chapter, `contrib/reconverse/doc/internals/persistent-family.md`. The
design, including the parts not built yet, is `doc/persistent-family-design.md`
(lifetime in section 10); the user's view is the manual's "Regions, Counters
and Targets" section.

What exists today (milestone 1 of phase 4, and milestone 2a: the migration
of origins and of owners at load-balancing steps): owners that are array elements, groups, nodegroups
or chares; origins that are array elements, group branches or chares, in the
owner's process or in another; teardown by `destroy`, by the owner's deletion
and by the destruction of an origin's whole array (deleting a single origin
element that holds targets of live regions or counters aborts). An origin
element, and an owner element with its regions and counters, migrate at a
load-balancing step joined with a blocking `AtSync`, and nowhere else (see
Migration and checkpoints, and Owner migration). An element's load-balancing
step is the interval from its `AtSync()` call to the `ResumeFromSync()` the
runtime system calls on it; the balancer migrates elements only in this
interval. This chapter calls it the step. The section "What remains"
lists what is not built yet; migration at any time is kept for milestone 2b,
on the branch `persistent-m2b`.

## Layers

| Charm++ object | runtime record (`ckpersistent-impl.h`) | Converse object |
|---|---|---|
| `CkRegion` (handle: `impl`, `restored`) | `CkRegionImpl` | `CmiRegion` |
| `CkCounter` (handle: `impl`, `restored`) | `CkCounterImpl` | `CmiCounter` |
| `CkTarget` (a value, packed into messages) | the origin's `CkTargetCache` entry, through the copy's `cache` pointer | `CmiTarget` (inside the value) and, once used, a `CmiAttachment` in the entry |
| the owner object | `CkPersistentObj`, owner side (`regions`, `counters`, `origins`, `teardowns`) | none |
| the origin object | `CkPersistentObj`, origin side (`used`) | none |

Every record is touched by one PE only, the PE of its object. The Converse
objects are the only state that other threads or processes read. Origin
calls and copies of a target therefore run on the origin object's own PE
thread, never in a CkLoop or OpenMP helper: a registered copy's transfer
updates its entry (`attach`, `issued`) and its copies count references in
the record, with no synchronization. Error-checking builds check this on
the path of a registered copy (`checkOriginPe`, below). The data
path never goes through the Charm++ layer on the owner's side: a put is a
`CmiPut` through the origin's attachment, and Converse runs the counter's
action function, `ckCounterFired`, on the owner's PE.

## Object identity

`CkObjId` names an owner or origin object: a kind (array element, group
branch, nodegroup branch, chare), `mgr` (the array or group id, or a chare's
PE), `id` (an array element's 64-bit id, a branch's PE, or a chare's object
pointer), `inc` (an owner record's incarnation, below; 0 in an origin id) and
`idx` (an array element's index). `objIdOf` fills it from a `Chare*`. A
nodegroup owner's id carries the PE that made the call: a nodegroup's region
or counter belongs to the PE that created it.

`sameObj` compares an origin id with the running object. An origin id is made
from a proxy (`CkOrigin`), which carries no element id and no incarnation, so
array elements compare by array and index. A chare is named by its own
`thisProxy`; the proxy that `ckNew` returns does not say which PE the chare is on, which
`CkOrigin` refuses.

## The running object

Owner calls and first uses act for "the running object". `currentObject` and
`runningObject` return `CkActiveObj()`, except inside a `CkPersistentScope`:
a per-PE pair (`scopeObj`, `scopeActive`) set by the location manager around
its calls of an element's methods (`callMethod`: `ckJustMigrated`,
`ckAboutToMigrate`, `recvLBPeriod`, `lbCheckWaitRelease`; `resumeFromSync`,
which every call of `ResumeFromSync` in `cklocation.C` goes through: the
barrier's resume, `AtSyncWait`, MetaBalancer's `recvLBPeriod`, the release on
arrival and the resume after zero-copy gets; the element's pup at its
arrival), made while one of the runtime's groups is the running object. Inside it, the
element (`scopeObj`) is the running object as long as the active object is
still the one the scope saw (`scopeActive`). `CkArray::ckDestroy` (an array
destroyed whole) sets one around each element's `ckDestroy`, and
`_ckDestroyLaterHandler` (`ck.C`, where no object is running) around the
chare's, so that owner calls in a destructor are the element's.

- `runningObject` aborts when the active object is a runtime group (location
  manager, array manager, `CkSyncBarrier`, `LBManager`, `BaseLB`) outside a
  scope: such a group is never an owner or origin.
- An object whose constructor has not run yet (`ckInitialized` false: its
  constructor's parameters are being unpacked) is not touched. For an array
  element, `CkArrayElementConstructing` (`ckarray.C`) says so, using
  `ArrayElement_initInfo::allocated` (set in `allocate`, cleared in
  `initBasics`), and gives its location record and array; a target unpacked
  then is registered through the location record. A group or chare under
  construction is skipped.
- A `[threaded]` entry method that suspends keeps the active object only
  where a thread listener restores it (array elements in builds with load
  balancing, and groups); the header and the manual tell users to make owner
  calls and first uses before such a method suspends.
- TRAM's `ArrayMeshStreamer::localDeliver` calls a local element's method
  directly while the streamer group is the active object (not one of the
  runtime groups above): an owner call there belongs to the group's record.
  The header and the manual say owner calls and first uses in a method TRAM
  calls are not supported.

## Records

`CkPersistentObj` exists for each object that owns a region or counter or has
a target entry. It is found:

- for an array element, from `CkLocRec::persistent`, a list with one record
  per bound array (`next`), since bound arrays share a location record
  (`recordOfArray`);
- for any other object, in the PE's table `PersistentPe::objs`, keyed by
  `CkObjId` (`recordOfOther`, `inTable` set);
- for every record, in `PersistentPe::byInc`, keyed by its incarnation, for
  the acknowledgements of an owner's access updates (Owner migration).

A record keeps the PE whose tables hold it (`pe`, set in `newRecord`). The
incarnation, `self.inc`, is `(PE << 40) | n` (after a rescale that changed the
processes, `_ckRescaleStartNode()` in place of the PE, a number that is not used
again: a record keeps its incarnation when its element moves off a process that
leaves, and a process that joins can get that one's PE number; `putByInc` aborts
on a duplicate), with n from the PE's counter
`nextInc`, so it is unique in the job; `newRecord` aborts at 2^40 records on
one PE. It is part of every target key, so that an owner that is set up again
(re-created, or re-inserted at the same index) never matches the keys of its
earlier targets. Region and counter ids (`nextRegionId`, `nextCounterId`) are
never reused within a record.

A record is freed by `maybeFree` once it holds nothing: no live region or
counter (`live`), no Converse attachment (`handles`), no detach callback
pending (`pendingDetaches`), no target copy referring to one of its entries
(`copies`), no destroy waiting (`teardowns`); and, for a table record, no
entry and no origin record. An array element's record also waits for the
element: `~ArrayElement`, after the element's own destructor, calls
`CkPersistentElementDestroyed`, which takes the record off the location
record's list and clears `rec` (at a deletion, and when the element migrates
away). Bound elements keep the location record, so a deleted element's record
does not stay on it: the partner's migration check does not see it, and an
element re-inserted at the same index gets a new record. `~CkLocRec` calls
`CkPersistentRecGone`, which clears `rec` of any record still on the list.

## Regions, counters and targets on the owner's side

`newRegion` registers the memory (`CmiRegionCreate`, or `CmiRegionAlloc` for
`CkRegion::alloc`), gives it the record's next region id, and for the simple
form creates its own counter (`own`, a counter of 1 with
`CkCounter::AutoRearm`). `newCounter` checks the action's entry method (no
marshalled parameters; a message only if it is `CkDataMsg` or `CkMessage`),
copies a priority into `prio`, maps `AutoRearm` and `CheckRounds` to
Converse's flags, and creates the `CmiCounter` with `ckCounterFired` as its
action function, or with no action.

A target (368 bytes on a 64-bit build, with the 256-byte `CmiTarget`; it packs
to 356) is made by
`CkRegion::makeTarget` or `CkCounter::target`: `CmiTargetMake` fills `conv`;
the value also carries the owner's id with its incarnation, the origin's id,
the region id (`kNone` for a counter-only target), the piece, the counter id
(`kNone` for an uncounted target), the owner's `epoch` (its migrations so
far) and flags (`SimpleForm`, `RestoredFromCheckpoint`).
`addOrigin` records the target in the owner's `origins` set (`CkOriginRec`:
origin, region, piece, counter); making the same target again for the same
origin adds nothing.

## Targets on the origin's side

An origin record keeps one entry per target key in `used`
(`CkTargetCache`); the copies of a target in the object share it. The key
(`CkTargetKey`) is the owner's incarnation, kind, manager and id, and the
region, piece and counter. An entry holds the `CmiTarget`, its state
(`Unattached`, `Attached`, `Destroyed`), the owner's epoch of the
`CmiTarget`, the owner's PE (`ownerPe`, the `CmiTarget`'s) and the owner's id
with an element's index (`owner`), the `CmiAttachment` once attached,
`countIt`, the count of transfers since the last report (`issued`), which
travels with the object, for an array owner this PE's load-balancing manager (`lbmgr`, for
the load-balancer edge), and `refs`, the number of copies whose `cache` points to it.

A copy's `cache` pointer is set in two ways:

- **Registration at unpacking.** `CkTarget::pup`, on unpacking (not from a
  checkpoint), calls `CkTargetUnpacked`. If the current object is the
  target's origin, `CkTargetRegister` creates or finds the entry and points
  the copy at it. A copy flagged `RestoredFromCheckpoint` is not registered
  (see Migration and checkpoints). This covers a target that arrives as an
  entry method parameter (for an array element also a constructor parameter,
  at creation or `insert`; a group or chare under construction is skipped),
  and the copies in an element's own state at its arrival (the pup runs in a
  scope). A copy unpacked anywhere else stays unregistered. The comparison
  is made once per unpacked copy. A copy that is never unpacked keeps the
  sender's `cache` pointer and is not registered: one copied by bytes (a
  message member, a `PUPbytes` struct, an array parameter such as
  `CkTarget ts[n]`, which charmxi copies with `memcpy`), and one passed to an
  `[inline]` entry method of an array element on the same PE, which the
  generated proxy calls directly (`ckLocal()`, then a C++ call). The header
  and the manual forbid both.
- **First use.** `CkPut`, `CkGet` or `CkSignal` through a copy with no
  `cache` calls `CkTargetFirstUse`: it aborts for an invalid target, one
  restored from a checkpoint, no running object, or a running object other
  than the origin; then it registers the copy.

A new entry takes the copy's `CmiTarget` and epoch. An entry that exists
already keeps its state and `CmiTarget`, except that a copy whose epoch is
newer acts as the access update would (`takeAccess`): a target made after the
owner's migration carries the new access.

Copying a `CkTarget` copies the pointer and adds a reference
(`CkTargetAddRef`, which also counts the record's `copies`); destroying or
overwriting a copy releases it (`CkTargetRelease`). A `Destroyed` entry is
erased when its last reference goes, so that until then a use through any
copy finds it and aborts. After `CkPersistentExit` (the end of the exit
sequence) releases touch nothing, since static objects may be destroyed after
the runtime's state.

The data path, `CkTargetPath::enter`, then reads only the entry. In
error-checking builds a copy registered already is checked first
(`checkOriginPe`): its entry's record must be this PE's (`pe`), or the call
aborts, naming the rule that origin calls run on the origin object's own PE
thread. Then a check that the target has a region and that the transfer
fits in the piece; if the entry is not `Attached`, `prepare`, which attaches
it (`CmiAttachTarget`), aborts for a `Destroyed` entry; then the
load-balancer edge (below). `put` and `get` call `CmiPut` or `CmiGet`;
`CkSignal` makes the same PE check, checks for a counter and calls
`CmiSignal`. After a put or signal, `issued` grows by `countIt`: 1 when
Converse counts the target's transfers (it has a counter, or its owner is in
another process), else 0.

Source completion: `.local(&c)` passes the counter's `CmiCounter` as
Converse's `local` and adds 1 to the counter's `localIssued` (`localOf`).
Converse counts each completion in the counter's landed count
(`CmiCounterLanded`), as it counts a contribution through a target, but no
notice reports it. So the counter's teardown (`destroy`, a move assignment
over the handle, `~CkCounter`, also from the deletion of the object that holds
it) waits for the completions in the wait on reported transfers (Teardown,
step 6), and its owner's migration at a step is held while one is missing
(Step holds; the check of Owner migration, step 1, aborts only for one
started in `ckAboutToMigrate`): `counterLanded` compares the landed count
with `expected` plus `localIssued`. Without that wait the teardown would reach
`CmiCounterDestroy` at once, and a completion after it would write to the
freed Converse counter; `CmiCounterMove` has the same requirement. Counting
the completions on both sides also keeps the wait exact for a counter that is
a target's too: a completion cannot make up for a reported contribution that
has not landed. `localIssued` does not travel with a migrating counter: the
landed count starts again at the new PE, and the migration's check found every
completion in. A destroy whose Converse destroy waits for `.local` completions is
counted in `CkPersistentMigrationCounts::localHeld`, for tests.
`.done(cb)` makes a Converse counter of 1 (`DoneSlot`) for the transfer, whose
action destroys it and sends `cb`. The counter is in no target and its action
is running, not queued, so the destroy completes at once and frees the
counter's index (reconverse `CmiCounterDestroy`). Each `.done` transfer in flight holds one of the
PE's Converse counters (at most 65,536, `+counter_table`) until `cb` runs;
past the limit `CmiCounterCreate` aborts. The manual points to `.local` for
many transfers. No `.done` counter outlives its transfer, so a rescale that
gives the process another PE number finds none: quiescence detection counts
each from the moment it is made until its action runs, and the rescale point
checks quiescence. It is made at the issue; in message mode at the
transfer's completion: for a get in `getComplete`, at the reply or, for a
destination in device memory, once the reply's copy into it has completed
(`runCopy`), and for a put through a device region in `runCopy`, once its
source has been read (the request, reply and data messages and the copies
before that are counted themselves).

The load-balancer edge: for an array owner, `recordEdge` adds the transfer's
bytes to the load-balancing database's communication graph as a message from
the origin to the owner element (`LBManager::Send` with the owner's location
manager and id), when the database is collecting communication. The entry
keeps this PE's `LBManager` (`lbmgr`, set when the entry is created: in
`CkTargetRegister`, and in `CkPersistentPupElement` at an arrival), never
the owner's location manager, which is freed with the owner's array, and
the array can be destroyed on the origin's PE before the destroy's detach
arrives. When not collecting, the edge costs a load and the
`CollectingCommStats` test. When collecting, `recordEdgeCollecting` looks up
the owner's array by its group id (the target's `owner.mgr`) with
`CkLocalBranch`, skips the edge if the array is not there or is destroyed or
being destroyed (`CkArrayGoneHere`), and takes the location manager from
it.

## Rounds

`ckCounterFired` runs on the owner's PE when Converse's counter fires, from
the handler of the counter's message (see the Converse chapter's section on
counting and firing). It does nothing for a counter that is not `Live` (a
destroy drops the round), increments `round`, records the Projections event,
and builds the action's message: a `CkDataMsg` holding the round as a
`uint32_t` for an entry method that takes a `CkDataMsg*` or `CkMessage*`, a
system message otherwise, with the priority if the counter has one. The
reference number is the round (its low `CMK_REFNUM_TYPE` bits), unless the
callback carries its own. Delivery, for an entry method that is not
`[immediate]` and a counter without a priority:

- an action for an array element is sent with `CK_MSG_INLINE`, so an element
  on this PE runs it in the same scheduler entry;
- an action for a group branch on this PE runs inline
  (`CkSendMsgBranchInline`);
- an action for this node's nodegroup branch runs inline on this PE
  (`CkSendMsgNodeBranchInline`), the owner's PE, where owner calls may be
  made;
- an action for a chare or the main chare on this PE runs inline
  (`CkSendMsgInline`). That call is not traced, so Projections shows the
  round's user event but no entry method execution for it.

A counter with a priority whose action is for an object on this PE (an array
element that `CkArray::lookup` finds here, this PE's group branch, a chare on
this PE; callback kinds `sendArray`, `sendGroup`, `sendChare`) queues a
`QueuedAction` instead (`actionHere`): a Converse message carrying the owner's
record (`ownerInc`), the counter's id, the round and the action's message,
enqueued with `CsdEnqueueGeneral` at the action's priority and counted for
quiescence detection. Its handler (`queuedActionHandler`) finds the counter
(`byInc`, then the record's `counters`) and delivers the action inline
(`sendActionInline`, the branches above) only if the counter is still `Live`;
a counter destroyed meanwhile (a destroy called, finished or not) has its
action freed undelivered (Kale's decision Q25). The counter's `queued` counts its
`QueuedAction`s not yet handled; the owner's migration aborts while it is not
0 (Owner migration, step 1). The check is a hash lookup
and a map lookup per prioritized action; the action still takes one scheduler
entry.

Otherwise `CkCallback::send` queues the action, and a destroy does not cancel
it: an action for an object on another PE can run after the destroy's
callback. A nodegroup's action with a priority is queued for the node and may
run on another PE of it, where `rearm` aborts. A callback of an inline kind
(`isendArray`, `isendGroup`, `isendNodeGroup`, `isendChare`: made with
`forceInline`, or to an `[inline]` entry method) given a priority goes through
`CkCallback::send`, which delivers it inline for an object on this PE, so the
priority has no effect there.

A queued action counts as started when it is queued: `round` is incremented
before the message is sent, so `rearm`'s check (`round < armed`) and
Converse's accept a re-arm from then on, and the state check at the top of
`ckCounterFired` is the only place a destroy drops a round. A destroy that
starts while the action's message is queued drops it only for a
`QueuedAction` (above); any other queued action can run after the destroy's
callback.

`rearm` aborts for an `AutoRearm` counter, and, for a counter with an action,
when `round < armed` (the current round's action has not started); it then
increments `armed` and calls `CmiCounterRearm`.

## Control messages

| op | from, to | transport | payload |
|---|---|---|---|
| `OpDetach` | owner's PE to each origin object of the destroyed region or counter | array element: an expedited array message to `ArrayElement::ckPersistentControl`, routed by the location manager, missing-element policy `abortdeleted`; group branch or chare: an urgent Converse message to its PE; an owner element's own targets: handled at once | `CtlHdr` (token, owner PE, owner id) and the `CkTargetKey`s of the targets made for that object |
| `OpDetachReply` | origin object's PE to the owner's PE | urgent Converse | `CtlHdr` (token, origin id) and a `CkTargetCount` per key |
| `OpUpdate` | owner element's new PE to each origin object in its records, after its arrival | as `OpDetach` | `CtlHdr` (new epoch, owner PE, incarnation and id) and an `AccessItem` (key and new `CmiTarget`) per target |
| `OpUpdateAck` | origin object's PE to the owner's PE | urgent Converse | `CtlHdr` (owner incarnation, origin id) |
| `OpCountRequest` | owner element's PE, when the balancer migrates it at a step, to each origin object in its records but itself (Step holds, contributions in flight) | as `OpDetach`; the owner's own entries are read at once | `CtlHdr` (request token, owner PE, incarnation and id) and the `CkTargetKey`s of the targets made for that object |
| `OpCountReply` | origin object's PE to the owner's PE | urgent Converse | `CtlHdr` (request token, owner incarnation, origin id) and a `CkTargetCount` per key |
| `OpRelease` | the PE where a `CkRegion` or `CkCounter` handle was destroyed, to the owner's PE | urgent Converse | the record's address |
| `OpDestroy` | another PE of a nodegroup's node, to the owner's PE | urgent Converse | the record's address and the packed callback |

`sendToElement` sends nothing to an element of an array that is destroyed
on the sending PE, or being destroyed there (`CkArrayGoneHere`, `ckarray.C`:
the group-table entry is ready and empty, or `CkArray::ckDestroy` is
deleting the elements), and a destroy or an arrival does not wait for such
an element (`sendDetaches`, `sendUpdates`; Deletion). Such an array is
destroyed on every PE, and on a PE where it is already gone the message
would wait in the group table for a branch that never comes, holding
quiescence. This covers an array destroyed whole
(`CProxy_CkArray(id).ckDestroy()`) while its elements own regions written by
each other: each element's `~CkRegion` starts a destroy whose detaches would
go to elements of the same array.

The array can also be destroyed on the receiving PE after the sending PE's
check: an owner outside the array destroys while the array is being
destroyed whole, before its own PE has destroyed the array. Such a detach
finds no element in `_processArrayEltMsg` (`ck.C`) and falls back to the
array manager, and `_lookupGroupAndBufferIfNotThere` drops it and counts it
processed, as it does any message for a group destroyed on its PE
(`array-send-order.md`, "Receiving for a group that does not exist yet").

A detach or update that an owner element sends to its own targets (a target
made for itself) is not sent: `sendDetaches` and `sendUpdates` call
`handleDetach` or `handleUpdate` on the record at once (`toSelf`). As a
message it could reach the element after its deletion, and abort there
(below); a detach's reply is still a message, and an update to itself needs
no acknowledgement.

An expedited array message stays expedited however the location manager
routes it. `msg_prepareSend` (`ckarray.C`), which every send to an array
element runs, records `CK_MSG_EXPEDITED` from the sender's options in the
envelope's attribute bit `isExpedited` (`envelope.h`). `CkArray::sendToPe`,
through which every forward and re-send of an element message leaves, puts
the option back: `recvMsg`'s forward (`CkArray::deliver` passes no options),
the forwards to the home, and the re-sends of buffered messages
(`bufferForLocation`, `sendBufferedMsgs`, `releaseRetiredMsgs`).
`ckPersistentControl` and `ckDeviceChannelControl` are `[expedited]`
(`ckarray.ci`); since the attribute adds the option only to proxy calls,
`sendToElement` and `CkChannel` (`doc/internals/ckchannel.md`) name it.
`sendToElement` also sets the envelope's policy for a missing element
(`CkSetMsgArrayIfNotThere`; `CkSendMsgArray` leaves it as allocated): a
detach or update to an origin element `CkArray_IfNotThere_abortdeleted`,
which aborts at the element's home if the home knows the element was deleted
(deleting it with targets of live regions or counters is an error; Deletion),
and otherwise holds the message as `buffer` does. It never creates the
element: a message that reaches the PE an element
is migrating to before the element (the process's location table names that
PE from the emigration on) would otherwise take `CkArray::sendToPe`'s path for
a bound sibling and try to create it. On
reconverse an expedited message to another PE goes to that PE's thread queue
with Charm++'s handler, which the scheduler drains before `CsdSchedQueue`, so
it waits only for the entry method running there; one to the sending PE
itself goes into `CsdSchedQueue` at priority `INT_MIN` (`_noCldEnqueue`,
`ck.C`), ahead of the ordinary messages queued there.
`region_migrate -d` checks a forward.

Converse messages carry one handler, `ctlHandler`, registered in
`CkPersistentInit`. It handles replies, acknowledgements, releases and
nodegroup destroys on the owner's PE, and dispatches a detach or access
update to the record of the group branch or chare it names
(`recordOfOther`). `ckPersistentControl` dispatches a detach or access update
to the element's record (`dispatch`). A `CkTargetCount` carries the key and
the transfers since the last report (`issued`).

Replies and acknowledgements go to a PE, the owner PE named in the detach or
update, and find the destroy by token or the owner record by incarnation
(`byInc`): an owner does not migrate while a destroy waits for replies (the
migration's check aborts), nor while its arrival waits for acknowledgements
(the step is not over), so the PE is right. A detach or update to an origin
element that has migrated is
forwarded by the location manager, and stays expedited (above); the reply
goes from wherever the element is.

## Teardown

`CkRegion::destroy` and `CkCounter::destroy` check the handle, forward a
nodegroup's call made on another PE of the node (`forwardDestroy`, which sets
`destroySent` on the handle's record before it sends `OpDestroy`, so that a
release that reaches the owner's PE first does not start a second teardown),
check the owner call, and start the teardown:

1. `regionStartDestroy` or `counterStartDestroy` sets the state to
   `Destroying` (for a region, also its own counter's), stores the callback,
   counts one created for quiescence detection, and takes a token from the
   PE's `nextToken`.
2. `sendDetaches` takes from the owner's `origins` set the records of the
   region (any target with its region id) or, for a counter, of its
   counter-only targets; targets that name a region and a counter are the
   region's. It sends one `OpDetach` per origin object with their keys, and
   returns the objects; an element of an array destroyed on this PE gets
   none and is not returned (Deletion). It scans every origin record of the
   owner, and the sends, like the replies
   in step 5, are handled one after another on the owner's PE: a destroy
   with K origin objects costs O(K) there, and an owner destroying R regions
   scans its records R times.
3. `startTeardown` stores a `Teardown` in the PE's `teardowns` map under the
   token (region or counter, owner record, and `waiting`: the origin
   objects) and the token in the owner record. With no origin it goes on
   at once. In error-checking builds, `teardownWatch` runs after 10 seconds
   and prints the origins still waited for.
4. At the origin, `handleDetach` ends the entry of each key (`endEntry`): its
   attachment, if any, is collected, its counts are taken and reset, its
   state becomes `Destroyed`, and it is erased if no copy refers to it. A key
   with no entry (a target never registered there) reports zero counts. With
   no attachment the reply goes at once; otherwise `CmiDetachTargets` is
   called with `detachDone`, which sends the reply once the owner has applied
   this process's detach (Converse's done callback), so the owner's Converse
   destroy, started after the last reply, sees the notices of every process
   it must wait for.
5. At the owner, `handleReply` finds the teardown by token and removes the
   origin from `waiting`. `applyCounts` adds the reported counts
   to the counter's `expected` (transfers through a target with a counter)
   or the region's `expectedUncounted` (puts without one). With `waiting` empty, `finishTeardown` calls
   `regionDetached` or `counterDetached`.
6. The wait on landed counts. `regionDetached` goes on once `regionLanded`
   holds: `CmiRegionLandedUncounted` has reached `expectedUncounted`, and
   `counterLanded` holds for each counter the region's targets name
   (`counterIds`, filled by `makeTarget`): `CmiCounterLanded` has reached the
   counter's `expected` plus its `localIssued` (the transfers that named it
   in `.local`, Targets on the origin's side). `counterDetached` waits for
   `counterLanded`. Until
   then a timer (`landWaitPoll`, `CcdCallFnAfter`, 50 us) looks again, and
   after 30 seconds prints, once, what it waits for. Then
   `regionConvDestroy` (`CmiRegionDestroy`, and `CmiCounterDestroy` for the
   region's own counter) or `CmiCounterDestroy`. The counts travel with a
   migrating origin, so its reply covers the transfers it made from a
   process it has left, whose registration may not have reached the owner:
   Converse's destroy waits only for the processes whose registration it has
   seen, and this wait covers the others. Converse's landed counts start at
   the creation of the region or counter, and each transfer is reported
   once, so a reported transfer can be made up for only by a transfer not
   reported yet through another target of the same counter: the
   shared-counter rule (manual) covers that, as in Converse.
7. Converse's done callback (`regionConvDone`, once for each Converse object
   pending, or `counterConvDone`) marks the record `Destroyed`, removes it
   from the owner record, sends the callback, frees the record if its handle
   is gone (`handleGone`), and counts one processed.

Converse's counter destroy completes after the regions paired with the
counter in `CmiTargetMake` are destroyed (by `makeTarget`, and again from
each region's `counterIds` at a migrated owner's arrival, Owner migration
step 4), which gives the rule that a counter's destroy completes after its
regions'; until then the counter's destroy also holds its quiescence count.
`regionLanded` reads the landed count of every counter in `counterIds` that
is still in the owner record, so it relies on this pairing: a counter whose
Converse destroy has completed is still in the record until its done
callback runs. A reply that answers no
waiting teardown (the origin's array was destroyed on the owner's PE since,
`CkPersistentArrayGone`) is dropped, with its counts.

**Handles.** `~CkRegion` and `~CkCounter` call `releaseRegion` and
`releaseCounter`. On another PE (a nodegroup's handle, destroyed on another
PE of its node) they send `OpRelease` to the owner's PE. On the owner's PE a `Live`
record without `destroySent` starts its teardown with no callback; the record
is freed at once if it is `Destroyed`, or else marked `handleGone` and freed
by its done callback. `pup` of a handle releases what it held on unpacking;
it packs only a flag saying the object was live, and a live handle unpacked
from a checkpoint is marked `restored`, which every owner call checks.

## Deletion

**An owner.** Deleting an owner object destroys its `CkRegion` and
`CkCounter` members, which start their teardowns with no callback (above).
The owner's record outlives the object: `maybeFree` keeps it while a teardown
waits; for an array element, `CkPersistentElementDestroyed` takes it off the
location record once the destructor has run (so an owner call in the
destructor still finds it), and it is freed when its last teardown ends.

**An origin element** (Kale, 2026-12-08, Q23). Deleting a single array
element that holds targets of live regions or counters of other objects is a
program error and aborts. `ArrayElement::ckDestroy` calls
`CkPersistentElementDeleted` before the element is deleted (not at a
migration). Unless the element's array is being destroyed whole (below), an
entry that is not `Destroyed` and whose owner is another object (its key's
owner incarnation is not the record's) aborts there, naming the element and
up to three owners (the entry's `owner`). An entry is `Destroyed` once the
owner's detach has been handled, which happened before the owner's destroy
callback; the rule for applications (manual) is therefore to wait for the
destroy callbacks before deleting the element.

A target made for an element that never registered it (never sent, still on
its way, or held unread, for example in a message SDAG has buffered) has no
entry there; the owner recorded it when making it. The owner's detach or
access update goes to the element with the array policy
`CkArray_IfNotThere_abortdeleted` (object-ids.md, section 3): at the element's
home, if the home has processed the element's death and knows of no later
element of its index (`CkLocMgr::homeKnowsDeleted`), `CkArray::abortDeleted`
calls the entry method's function, `ifDeleted` here (registered by
`CkPersistentRegister`, from `init.C` after the built-in modules), which
aborts naming the element, the owner (`CtlHdr::owner`) and the call: the
owner's destroy or access update. Any other PE forwards such a
message to the home, never re-addressing it to a newer element of the index
first; an element in migration, or bound to a live sibling, has a location the
home knows (or the message is held where it is in transit), and the message
is forwarded or held, never aborted.

A message that reaches the home before the element's death notice is held
there (`bufferForLocation`: `bufferedIDMsgs` by id, or `bufferedIndexMsgs`
for an index without an id). When the death notice adds the id to
`homeDeadIds` (`CkLocMgr::homeNoteDeath`) and `homeKnowsDeleted` holds, each
array of the location manager re-checks the messages it holds for that id and
index (`CkArray::abortDeletedHeld`), and one sent with
`CkArray_IfNotThere_abortdeleted` aborts (or is dropped, for an entry whose
hook returns) as it would have on arriving after the notice; otherwise it would wait for a location that never comes. No test
reaches this order deterministically in one process: the element's deletion
sends its death notice to the home before the owner can learn of the
deletion and destroy, so the notice is queued first.

The element's entries then end with no message to anyone: their handles are
detached with one `CmiDetachTargets` (`detachLocally`, counted for quiescence
until its done callback, `localDetachDone`, and holding the record through
`pendingDetaches`), and their counts are dropped, except those of its own
regions and counters (an element that is the origin of its own targets),
which are applied to them. Its origin records naming itself go, so the
teardowns its destructor starts do not wait for it; its own detaches never
were messages (`toSelf`, Control messages).

**A whole array.** `CkArray::ckDestroy` (`CProxy_CkArray(id).ckDestroy()`, on
every PE) deletes the PE's elements with `CkArrayGoneHere` true for the
array, so `CkPersistentElementDeleted` does not abort: every entry ends as
above, with no message. Then `CkPersistentArrayGone` tells the owners on that
PE: each destroy's `waiting` drops the array's elements (a destroy left with
none goes on, `finishTeardown`), each arrival's `acksWaiting` too (one left
with none releases its held arrival, and its deferred destroys start,
`acksDone`), and each
owner record forgets the
targets it made for them (`origins`). A destroy or access update started later
skips them (`sendDetaches`, `sendUpdates`), and messages that still reach a
PE where the array is gone are dropped (Control messages). An owner in the
array destroys its regions and counters in its destructor as any deleted
owner, without waiting for origins of the same array. Converse's destroys
still wait for the notices the elements' detaches send, and for the
transfers those notices report.

A group branch or chare sends nothing at its deletion: its record stays in
the PE's table after the object is deleted, as long as it holds entries, and
a detach for it is dispatched by id (`recordOfOther`), finds the record and
is answered as if the object were alive.

## Migration and checkpoints

**The rule (milestone 2a, Kale, 2026-12-08).** An array element with records
(`CkLocRec::persistent`) that owns live regions or counters (`live`) or holds
attachments (`handles`) migrates only at a load-balancing step that it joined
with a blocking `AtSync`. `CkLocMgr::migratesAtSyncStep` decides it in
`emigrate`: the migration is the one a balancer ordered (`isLBOrderedMigrate`,
`lbOrderedTo` equal to the destination), the step was not joined with
`AtSync(0)` or `AtSyncStart(0)` (`lbOrderedAsync`), `+LBAsync` is off, and every
element of the location record joined the step with a blocking `AtSync`
(`AtSyncStepInFlight`, which a join keeps true until the step's resume, and
`AtSyncStepJoinWaited`, the join's `waitForMigration`; an element that never
called `AtSync` can be moved by a balancer too, and is refused).
`lbOrderedAsync` is the location record's, from the element that joined last,
so it does not see a bound element that joined with `AtSync(0)` before the
owner's `AtSync()`; that element keeps running while the step migrates the
pair, and the per-element `lbJoinWaited` refuses it (`region_bound
bound_async`). `lbJoinWaited` is set from the join's own `waitForMigration`:
in `lbJoinStep`, and under MetaBalancer at `AtSyncStart` (`lbStart`), since
the join itself comes later from `metaLBCallLB`, which does not know it. The
elements are checked before `lbOrderedAsync`, so that when an element that
joined with `AtSync(0)` was the last to join, the abort still names it
(`region_bound bound_async_rev`). Not tested under MetaBalancer: it starts a
step only when its load samples predict a gain, and a short test cannot make
it order a given migration. The last rule is Kale's decision Q38: an element bound to the
owner that did not join that way is named in the abort (`migratesAtSyncStep`
returns the arrays of those elements, and `CkPersistentBeforeMigrate` names
one other than the record's own element; `region_bound bound_absent`). When
the record's own element is among them, the abort is the one for a migration
outside such a step, not one naming the element as its own partner
(`region_bound bound_owner_absent`). At the step the
element is stopped, and the program promises no destroy in progress and no
object using its targets or regions until the step's `ResumeFromSync`. What
the element still has in progress at the step -- transfers of its own in
flight, an action queued or pending, contributions its origins have issued
into it that have not landed -- delays its migration until it completes
(Kale's decisions Q53, Q54; Step holds, below). A partly filled round travels
with the owner (Q62). Every
other migration of such an element (`migrateMe`,
`ckMigrate`, an asynchronous step) aborts; an element with none migrates as
before, and so does one whose entries hold no attachment (targets it has never
used, or used before the migration that detached them).

`emigrate` makes three calls for an element with records, and `immigrate` a
fourth at the new PE.

1. **`CkPersistentBeforeMigrate`**, first in `emigrate`, with the step's
   answer. For each record with live regions or counters or attachments it
   aborts unless the migration is at such a step, saying to destroy first.
   Then, at the step, each record with a cause of a step hold and no destroy
   in progress raises a migration hold of the location record (Step holds),
   and `emigrate` defers the migration.
2. **`CkPersistentPack`**, after `ckAboutToMigrate`, before the pack. A record
   that became live in `ckAboutToMigrate` of a migration outside a step aborts
   (made there, or a target first used there). For an owner, `packOwner`
   (Owner migration, below). Then the origin's check: `heldBy` sums the
   transfers in flight through each `Attached` entry's handle
   (`CmiAttachmentInFlight`), and `detachInFlight`; if not 0 it aborts,
   naming the element: the pack frees the sources and destinations. The step
   hold waited for the transfers in flight at the step, so these were issued
   in `ckAboutToMigrate`, after step 1 (`region_errors inflight`, in `make
   test` with two processes). `detachInFlight` covers
   an owner's detach handled before the pack (an owner outside the step
   destroyed while the origin waited in it): `handleDetach` sums
   `CmiAttachmentInFlight` over the handles it takes before
   `CmiDetachTargets`, whose transfers still read their sources until the
   notice goes (`conv-region.h`), keeps the sum in the detach's context and
   the record, and `detachDone` subtracts it. A handle cannot be asked after
   its detach, so the sum is the one at the detach: an origin whose transfers
   completed after it, packed before the owner has applied the notice, aborts
   too, and its message says that the count may include such transfers. The
   exact count needs a reconverse hook: a callback from `noticeHandler`'s
   side when the process's notice is sent, which is when the transfers have
   completed locally; `detachInFlight` would drop then instead of at
   `detachDone`. Not tested: on this transport the owner's PE serves a
   transfer before it handles the destroy that sends the detach, so a test
   could not have the detach reach the origin with a transfer still in
   flight. A detach callback
   still pending (`pendingDetaches`) does not otherwise hold the migration:
   `maybeFree` keeps the record on the old PE after the element leaves, and
   `detachDone` sends the reply from the record's id and the counts it
   carried in its context. Transfers within the
   owner's process, from a host peer through shared memory, puts sent as
   messages and transfers the network completes during the call are complete
   when the call returns, so they never count. Then each `Attached` entry's
   handle is detached with `CmiDetachTarget(h, nullptr, nullptr)` and the
   entry becomes `Unattached`; Converse sends the process's notice when its
   last handle to that region or counter goes. It returns true when the owner
   has origins other than itself: `emigrate` then sets the migration
   message's `persistentArrival` (for an arrival the balancer counts). This
   covers an owner that has such origins only since its `AtSync` or its
   `ckAboutToMigrate` (a target made then for another object): its arrival is
   held like any other, and the step's resume, always global since regions
   and counters refuse `+LBNoSyncResume`, waits for it (`region_migrate
   late_target`).
3. **`CkPersistentPupElement`**, called by `pupElementsFor` before the
   element's own pup (when packing, only for an element with a record; the
   caller packs a 0 otherwise). Its first int is twice the number of entries,
   plus 1 when an owner's part follows. It carries every entry that is not
   `Destroyed` (as `Unattached`), so that the element's deletion at the new PE
   still finds them (Deletion) and its replies carry their counts, and its
   `Destroyed` entries that a copy refers to, so that a use of that copy still
   aborts: per entry the key, the `CmiTarget`, the owner's id, the epoch,
   `ownerPe`, `issued` and the state. `countIt` is not carried: the new PE
   computes it from its own node, as `CkTargetRegister` does, and `issued`
   holds what earlier transfers counted where they were made. The copies in
   the element's state unpack in a scope and register against the carried
   entries, with `cache` cleared, so the first use of each at the new PE
   attaches again (`prepare`). The owner's part follows (Owner migration).
4. **`CkPersistentArrived`**, in `immigrate` after the element's pup and
   before `ckJustMigrated` (or, when the element's zero-copy pup buffers are
   still being read, in `processAfterActiveRgetsCompleted`, before its
   `ckJustMigrated`): the owner's access updates (Owner migration, step 4).
   An arrival with `persistentArrival` is created with `ignoreArrival` set, so
   the `CkLocRec` constructor does not report it to the balancer
   (`LBManager::Migrated`), and the move ledger's acknowledgement to the
   source (`ledgerRetire`, at a step resumed together in `DistBaseLB`) is not sent;
   the record keeps them (`arrivalReportHeld`, `heldLedgerSrcPe`,
   `heldLedgerStep`). After the updates, `CkPersistentArrived` takes them out
   of the location record (`CkLocRec::takeHeldArrival`, a `CkHeldArrival`
   with the balancer, the location manager's group, the element's id and the
   ledger's source and step) and gives it to every record of the location
   record whose `acksWaiting` is not empty (`held`, counted in `waiting`);
   with none waiting it is reported at once (`CkHeldArrival::report`:
   `LBManager::Migrated`, which does not read the object's handle, and
   `ledgerRetire`). Each record releases it when its last acknowledgement
   comes or the origins' array is destroyed (`acksDone`, `releaseHeld`), and
   the last release reports it. The report runs balancer code inline
   (`CentralLB::Migrated` may call `MigrationDone`, which increments the step,
   clears loads, switches balancers and runs the callbacks registered with
   `LBManager::AddMigrationDoneFn`, none in the tree); the resume of the
   elements is a message (`ResumeClients`, `TreeLB::resumeClients`), so no
   `ResumeFromSync` runs inside it. `CkPersistentArrayGone` still walks the
   PE's records by incarnation and looks each up again, so that a record
   freed meanwhile (by `acksDone`, or by such a callback) is skipped. The report does not need the element or its
   location record: an owner whose array is destroyed in the window keeps
   its record (its deferred destroys keep `live` above 0), and the report
   waits for the origins of other arrays, whose acknowledgements still come.
   When the owner is bound to an element of another array, which keeps the
   location record, the arrival is reported then too (`region_bound
   bound_array_gone`); before, the report stayed in the location record,
   which the owner's record had left, and the step never ended. When the
   owner is alone on its location record, `~CkLocRec` no longer reports it
   at once, before origins in other arrays had applied the update
   (`region_errors delete_array_justmigrated` counts
   `heldAfterDelete`). `~CkLocRec` still reports an arrival it holds (an
   element whose records wait for nothing). At a step resumed together (below) every balancer
   resumes the step from one global reduction after every PE's arrivals are
   counted (`CentralLB::MigrationDoneImpl`, `DistBaseLB::MigrationDone` on the
   ledger, `TreeLB::lb_done`), so no object's `ResumeFromSync` runs before
   every origin has the new access. Every step with a region or counter is
   resumed together: under `+LBNoSyncResume`, where each PE resumes when its
   own share is done, no region or counter can be made (P62). A group or chare origin is not stopped by the
   step; the manual tells the program to keep it from using the targets until
   the step is over.

**Step holds (Kale's decision Q53, 2026-12-09).** At a step, an element that
is not quiet has its migration held instead of aborted. `stepHoldCause` names
the first cause it finds, for a record with no destroy in progress (a destroy
in progress still aborts, in `packOwner`), in this order:

1. `Transfers`: transfers of the element in flight (`heldBy`, including
   `detachInFlight`).
2. Then for the owner (`ownerHoldCause`), for each counter:
   - `Pending`: a round that has fired and whose action has not started
     (`CmiCounterActionPending`; the counter's message is queued);
   - `Queued`: an action `ckCounterFired` queued at the counter's priority
     (`queued` above 0);
   - `Contributions`: fewer contributions landed (`CmiCounterLanded`) than
     are owed (`counterLanded`: `expected`, what the origins reported in
     count replies and in earlier destroys' detach replies, plus
     `localIssued`, the `.local` completions; the `.local` part is inexact,
     Limits). One cause and one warning, with the landed and owed counts and
     the two parts.
3. Then, once the owner has asked its origins for their counts
   (`countsCause`; `requestCounts`, below):
   - `Counts`: a reply to the request has not come (`countsWaiting`);
   - `Contributions`: a region with fewer puts without a counter landed
     (`CmiRegionLandedUncounted`) than reported (`expectedUncounted`).

A round partly filled is no cause (Kale's decision Q62, 2026-12-10): with the
counts above, every contribution an origin reported has landed before the
pack, and `CmiCounterMove` carries the round's remaining count to the new PE,
where the contributions made after the access update complete it
(`region_errors partly_filled`, `region_ready -split`). A round whose action
has fired or is queued still holds.

**Contributions in flight (Kale's decision Q54, option 5).** Origins may call
`AtSync` with transfers into an owner still in flight, also when none of a
round has landed (the halo shape: a neighbour puts, then both call `AtSync`),
which leaves the counter's value at `armedN`, as if the round had not begun,
so the causes above do not see it. When the balancer migrates an owner
that has live regions or counters and an origin other than itself
(`hasOtherOrigins`), `requestCounts`, called from the second pass of
`CkPersistentBeforeMigrate` before the causes are evaluated, sends each origin
object one `OpCountRequest` with the keys of the targets made for it (and the
owner's epoch in `aux`), and reads the owner's own entries at once. The origin
answers (`handleCountRequest`) with each entry's `issued`, the count `CkPut`
and `CkSignal` keep of transfers Converse counts (`countIt`), and resets it to
0, as a destroy's detach does (`endEntry`); the reply is sent as a detach
reply is (`sendCounts`), with the owner's epoch in `token`.
`handleCountRequest` also detaches the handle of every asked entry that is
attached (`takeHandle`; the entry attaches again at its next use, with the
access it has then), and replies as `handleDetach` does (`detachAndReply`,
shared by the two): when no transfer through those handles is in flight
(`CmiAttachmentInFlight`, read before the detach) it detaches them with no
callback and replies at once; otherwise it adds the count to
`detachInFlight` (which `heldBy` reads, so the origin is not packed under
it), counts a pending callback for quiescence detection, and detaches them
with `CmiDetachTargets` and a callback, `detachDone`, which sends the reply
(`DetachCtx`: the op, the owner's PE, record and epoch, the counts) once
the owner's PE has applied this process's detach notice, and counts
`repliesDeferred`. Converse sends that notice only after the transfers in
flight through the detached attachments have completed locally (a get from
another process counts until its data is in place), so the owner, held on
`Counts` until every reply comes, is not packed while a get reads its
memory, which no count at the owner shows (`region_holds halo -nocounter
-get`: 2 processes; a test hook, `CkPersistentCountRequestHookForTest`,
issues a get as the request arrives, so every reply waits, counted
exactly under `+nordma` with `-deferred`).

The notice covers the whole process: Converse sends one per region (or
counter) once the process's last attachment to it is detached, so the
callback waits for every attachment of the process to that region. The
wait therefore relies on every origin being asked, as `requestCounts` does
in every job: an origin in the same process that was not asked would keep
its attachment and the reply would wait for its next detach. This rules out skipping same-process array element origins (the
owner cannot tell where an element is anyway, Cost below).

`handleCountReply` adds the counts per counter, or per region for puts
without a counter (`applyCounts`, to `expected` and `expectedUncounted`, as
for a destroy), and, for a reply that answers a request (`countsWaiting`),
counts `countsReported`; the last one calls `countsIn`, which rechecks the
hold and starts the destroys that waited (below). Since the origin's count
restarted, a reply is never dropped while its owner is unpacked: it is
matched by incarnation and epoch (a record found by incarnation with another
epoch has migrated since, and its counters start again). When the last
reply leaves a `Contributions` hold, `stepHoldSoon` schedules one recheck at
the first poll interval and restarts the poll's back-off: the landing of
what is reported calls nothing here.

At the pack, `packOwner` counts, for an owner that asked, whether every
counter's landed count equals `expected + localIssued` and every region's
`CmiRegionLandedUncounted` equals `expectedUncounted` (`packsExact`), and
whether any is above (`packsOver`): `region_ready` (every tier) and
`region_holds halo` (two processes) check that every pack is exact.

**Ordering around the request.** A destroy started while a count request is
unanswered (`countsWaiting` not empty; the owner was deleted while its
migration was held, with its array) keeps its detaches, as one started
while access updates are unacknowledged does (`detachesWait`,
`deferredDestroys`), and sends them from `countsIn`: a detach and a request
from one owner can reach an origin in either order, and a request handled
after the detach would make, in a group or chare origin, an entry that no
update ever makes ready. `heldWatch` reports such a wait as it does one for
acknowledgements (`deferDestroy` starts its clock).

**Array destruction (Kale's decision Q67, 2026-12-10).** The manual's rule:
do not destroy an array whose elements hold targets while any owner can be
between its `AtSync` and `ResumeFromSync`, or before their last transfers have
completed (normally destroy it at the end of a phase, after the reduction
that ends it). An array whose elements hold no other object's targets may be
destroyed during a step (Kale's decision Q79, 2026-12-13). The runtime system
checks one case only: `CkPersistentArrayGone` aborts when it finds an element
of the array in an owner's `countsWaiting` (a count request outstanding,
between the owners' `AtSync` and `ResumeFromSync`), and names the element,
the owner and the rule. The rest of the rule is the program's to keep.
Outside a step, the elements' counts not yet reported (`CkPersistentElementDeleted`, entries of
other owners with `issued` above 0) go to each owner as a count reply that
answers no request, applied while the owner's epoch is the entries': the
owner's next step then waits for those transfers to land.

A load-balancing migration dropped without a pack after the request (under CMK_GPU,
no device memory for the staging copy, `emigrate` calling
`CkPersistentMigrationDropped`) clears `countsAsked` and sends each asked
origin an `OpCountCancel` with the same keys, epoch and request number;
`handleCountCancel` clears `awaitUpdate` on the entries that request marked
and sends their `whenReady` callbacks. Every reply had come (the migration
had no hold), so no request is still on its way. The Converse objects stay,
so the counts already applied stay valid, and the next step asks again. The
epoch does not change without a pack, so each request has its own number
(`countsReq`, from the PE's `nextToken`, sent in the header's `token`, kept
in the entry's `waitReq`): a cancel that arrives after the next request at
the same epoch does not clear that request's mark. A cancel and its own
request, or a cancel and the origin's resume, are not ordered with each
other; the request number covers the late-cancel case only.

The two sides count the same thing: `CmiCounterLanded` and
`CmiRegionLandedUncounted` count from the Converse object's creation, at the
owner's last migration (`CmiCounterCreateFrom` starts at 0), `expected` and
`expectedUncounted` start at 0 in the unpacked record, and each entry's
`issued` restarts at 0 when it takes the access of that migration
(`takeAccess`), travels with an origin's migration and is reset otherwise
only when it is reported, by a count reply or a destroy's detach reply,
whose counts the owner adds. So `expected` holds every transfer reported
since the owner's last migration, and the comparison holds also for a
counter that targets of several regions name, one of them destroyed earlier
(its origins' counts came in its detach replies). The counts are final when the request reaches the origin
for an array element origin that calls `AtSync`: the balancer decides after
every element's `AtSync`, the element uses no target until its
`ResumeFromSync` (the program's rule), and that comes after the owner's
migration, since the held migration is a late arrival that a step resumed
together waits for, and the owner's arrival is reported only after every
origin's acknowledgement of the access update. A group branch or chare
origin does not call `AtSync` and keeps running between the owner's `AtSync`
and `ResumeFromSync`: a transfer it issues after answering is
not waited for, so the hold never waits on a count that grows; the program's
rule (Migration, item 4; the manual) keeps it from using the targets until the step
is over. A request to an origin element in transit follows it as an access
update does, and is answered by its record at its new PE.

Cost: nothing when the balancer migrates no owner with other origins.
Otherwise one request and one reply per origin object of each migrated
owner, in a job of one process too, where they are local messages and no
reply waits (every transfer has landed when its call returns: `CmiPut` and
`CmiSignal` within a process, and through shared memory to a host peer,
decrement the counter before returning). There the request is what makes
an origin's targets not ready until the access update (Ready targets,
below): an array element origin whose elements do not call `AtSync`, not
asked, would put into the owner's old buffer while the owner is packed and
in transit. Origins on the owner's host are asked
too: the owner cannot tell where an array element origin is, and the
location cache, which can name an element that has just arrived in the
owner's process, cannot tell from which process its transfers were issued.
`+persistent_test_no_count_hold` turns the request off, for the test that
shows the case is reached (`region_holds halo`).

**Ready targets (Kale's decision Q60).** A group branch or chare origin is
asked at every owner migration that has it as an origin, as every origin is,
also in a job of one process. Its answer
marks each entry it reports not ready (`CkTargetCache::awaitUpdate`, with
`waitEpoch`, the owner's epoch sent in the request's `aux`); for such an
origin `handleCountRequest` creates the entry of a target not used yet, so
that a first use before the access update finds it marked. The owner's own
entries, which its request reads at once (`toSelf`), are neither marked nor
created: its own pack, unpack and the self path of `sendUpdates` give them
its new access, so a transfer through them before the pack (a promise the
manual asks the program not to break; `region_errors action_pending` breaks
it on purpose) is not refused as not ready. `takeAccess` clears the
mark when it takes an access of a later epoch, from the access update or a
target copy made since the migration; a detach that destroys the entry
clears it too. `CkTarget::ready` reads the mark (through the copy's `cache`,
or the running object's record by key); a copy not yet registered whose
epoch is above `waitEpoch` is ready, since its first use takes its access.
`CkTarget::whenReady` keeps the callback in the entry (`readyCbs`, a pointer
to a vector, so that the entry the put path reads stays small), and the
callbacks are sent at the two transitions that make an entry ready: in
`handleUpdate` after the loop (by key, since an inline callback can change
the entries), and in `CkTargetRegister` after the copy's `cache` is set and
counted (an inline callback may put through the same copy); and in
`endEntry`, after the entry is erased, when a detach destroys it. An array
element's deletion drops its callbacks (`CkPersistentElementDeleted`).
`ready()` and `whenReady` work for every origin kind (Kale's decision Q68):
an array element origin carries `awaitUpdate`, `waitEpoch`, `waitReq` and
its callbacks in its migration (`CkPersistentPupElement`), and the access
update follows it to its new PE. The callback
is a message, so a count request can arrive between its send and its
delivery; the manual tells the program to check `ready()` where it runs.
`region_ready` checks, from a hook called after the answer
(`CkPersistentCountReplyHookForTest`, with the origin and the owner), that
the owner's targets are then not ready, and puts from a group branch or a
chare (`-chare`) in every round across steps; in each round in which the
owner migrates every put
waits for `whenReady` (counted exactly), `-split` makes the owner migrate
with its round partly filled, and `-late` makes the origin's entry at the
request. A callback that finds its target not ready again calls `whenReady`
again; the test counts these and allows them only with `-split`, at most
one per migration. `-element` makes the origin an element of an array whose
elements do not call `AtSync` (asked in one process too: every put of a round
in which the owner migrates waits, as many waits as migrations). In builds with error checking a transfer through an entry with
`awaitUpdate` aborts in `prepare` (the count request took its handle, so the
transfer reaches it), naming the origin and the owner
(`region_errors not_ready_put`). Such a transfer is not counted in any
reply, and with two origins of the owner in one process it can also keep
the owner's step from ending: the process's detach notice, which the other
origin's reply waits for, does not come while the new attachment lasts.

**ReadyMigrate (Kale's decision Q63, 2026-12-10).** An element of a location
record that owns live regions or counters with other origins does not call
`ReadyMigrate(false)` between a blocking `AtSync` and its `ResumeFromSync`:
`CkMigratable::ReadyMigrate` calls `CkPersistentReadyMigrateOff`, which
aborts naming the owner (`region_errors ready_migrate_off`). A migration
left at the element's next safe point would be made after `ResumeFromSync`,
which aborts, and would leave the owner's request asked (`countsAsked`) and its
group and chare origins' targets not ready until a later update. The abort
says to keep the window open from `AtSync` until `ResumeFromSync`, and to
use `setMigratable(false)`, or destroy the regions and counters before
`AtSync`, to keep the element on its PE.

Where each is raised and released:

- **Raised** in `CkPersistentBeforeMigrate`, in a second pass over the
  records once every abort check has passed and only when `atSync`:
  `raiseStepHold` sets the record's `stepHeld`, adds the record to the PE's
  `stepHeld` list (`stepHeldIdx`, for removal in O(1)), counts the hold as
  created for quiescence detection, counts the cause
  (`CkPersistentMigrationCounts::holdTransfers`, `holdQueued`,
  `holdPending`, `holdCounts`) and calls `CkLocRec::noteMigrationHold`. `emigrate` then finds `migrationHolds`
  above 0 and defers the migration (`deferMigration`, which counts it as a
  migration in progress for a disk checkpoint, `CkMigrationStarted`) before
  `ckAboutToMigrate` runs. A record already held raises nothing more.
- **Released** by `recheckStepHold`, which recomputes the cause and, when it
  is gone (or a destroy has begun, which then aborts at the pack), drops the
  hold (`dropStepHold`: off the list, processed for quiescence detection),
  counts `holdsReleased` and calls `CkLocRec::noteMigrationRelease`. That posts `MigrateResumeMsg` once the
  location record has no other hold (a device channel's, under CMK_GPU), and
  `_migrateResumeHandler` calls `resumeDeferredMigration`, which calls
  `emigrate` again: step 1 runs again, finds the record quiet, and the
  migration proceeds. The recheck runs at the end of `queuedActionHandler`
  (the queued action has run), at the end of `ckCounterFired` (the round's
  action has started; its inline action may have completed another round),
  and from `stepHoldPoll`, which runs while the PE's list is not empty, first
  0.05 ms after a hold is raised and then at intervals that double up to
  1 ms (and once 0.05 ms after the last count reply, `stepHoldSoon`): a
  transfer's completion and the round of a counter without an action call
  nothing in this layer. The poll walks only the held records, through
  a scratch copy of the list.
- **Dropped without a release** where the record's element goes: in
  `CkPersistentElementDestroyed`, before it clears `rec`, the hold is dropped
  and `noteMigrationRelease` called, since the location record stays for the
  bound elements, whose migration it then resumes; in `CkPersistentRecGone`
  it is only dropped (`~CkLocRec` ends the deferral). So `rec` is set while a
  record is held. A hold is counted for quiescence detection from its raise
  to its drop: between a transfer's completion, which Converse counts as
  processed, and the poll that releases the hold, quiescence would otherwise
  be detected in the middle of the step.

The hold is raised at the step, not at each transfer's issue: holding at
issue would put a hold and a release on every put's path, while the cause
matters only at a step's migration, and a transfer's completion has no
callback here to release it from. A migration hold raised in step 1, before
`ckAboutToMigrate`, leaves the element whole: no Converse object has ended
and no handle has been detached. A cause that arises in `ckAboutToMigrate`
(a transfer issued or a round fired there) is after the check and still
aborts at the pack (`region_errors action_pending`, `inflight`).

The zero-copy post API holds every migration of an element through the same
`CkLocRec::noteMigrationHold` and `noteMigrationRelease`, from the start of
each post message's first transfer to the element until its regular entry method
(zerocopy-post.md, Migration). It is not a step hold (no `stepHeld` entry, no
cause, no step-hold warning, no count for quiescence detection, since the
transfer itself is counted until its regular entry method releases the hold),
and the location record resumes the migration once both kinds are released.
A post transfer that starts in `ckAboutToMigrate` aborts at the pack, as a
cause that arises there does here.

The deferred migration goes through the same path as a device channel's: the
ordered move stays recorded (`isLBOrderedMigrate`, `lbOrderedTo`), so step
1's `migratesAtSyncStep` holds again at the resume; the element, still
joined, is skipped by its PE's resume while the move waits
(`orderedMoveWaiting`, `pendingMigrateTo` or `resumePosted`) and handed back
where it lands (`lbCheckWaitRelease`); the destination's arrival report,
`TreeLB`'s level counts, `CentralLB`'s count of migrations and `DistBaseLB`'s
move ledger see a later arrival, and a step resumed together waits for it
before any `ResumeFromSync`; MetaLB's resume epochs (`lbWaitEpoch`) keep the
element joined to its step. No balancer code changed. `DistributedLB` ends
its gossip at quiescence, which a queued action and a transfer in flight keep
from being detected, so its decision comes after the cause has cleared and it
raises no hold in practice (`region_holds -mayhold`). A partly filled round
also keeps quiescence from being detected (Converse counts its contributions
as created until the round fires), so under `DistributedLB` a round that only
a contribution sent after `ResumeFromSync` would complete keeps the balancer
from ever deciding; no
hold is raised, and no warning is printed. Nothing in the hold reads the destination PE: `pendingMigrateTo`
keeps it for the resume message. A rescale (lb-strats' shrink and expand)
that empties a PE must wait for the held migrations off that PE, as the
step's own resume does; a destination that a rescale removes while a
migration to it is held is the rescale's to redirect.

Holds that persist are reported by `stepHoldPoll`, one line per PE once its
oldest hold is 5 s old and every 10 s after that, flushed: the number of held
migrations and the first three elements, each with its wait and its cause
(the transfers in flight; the queued action's round and counter; the fired
round; the counts not yet come; a counter's landed and owed counts).
`stepWarned` starts far in the past, so the first warning comes 5 s after the
hold, not 10 s after start-up.

**Synchronized resume (Kale's decision Q34, Q243).** Every load-balancing step
is resumed on every PE together by default (`_lb_args.syncResume()`, set true
in `LBManager.C` unless `+LBNoSyncResume` is given), including `TreeLB`
subtree steps (`takeSyncResume` in `TreeLB::lb_done`). Creating
a `CkRegion` or `CkCounter` under `+LBNoSyncResume` aborts immediately
(`[combo P62]`, in `runningRecord`, which every creation calls), naming the
flag and explaining why.

Previously, when per-PE resume was the default, each balancer gathered a
per-step bit (`LBManager::stepSyncBit` / `CkPersistentStepNeedsSync`) through
its statistics and decisions so steps with persistent owners resumed together.
That bit, `CkPersistentStepNeedsSync`, the per-balancer bit plumbing in
`CentralLB`, `TreeLB`, `DistributedLB`, and `DiffusionLB`, the timing rule
against making a target for another object between `AtSync` and migration
(`region_errors about_target`, `late_target`; such a target is now held for
by `CkPersistentPack`'s arrival hold and tested passing by `region_migrate
late_target`), and the `TreeLB` subtree-step
refusal (`P4`) were removed once synchronized resume became the default,
since every step now resumes together (and `+LBNoSyncResume` is refused at
region/counter creation). `LBManager::takeSyncResume` counts the steps resumed
together (`syncResumeSteps`, which the tests read). Every other migration rule
— blocking `AtSync` only, bound partners joining with blocking `AtSync`,
step holds for transfers/actions/rounds/counts in flight, `ReadyMigrate(false)`
refusal (`Q63`), and no owner destroy/delete between arrival and
`ResumeFromSync` (`Q36`, `Q41`) — is unchanged.

A detach on its way when an origin element migrates follows it through the
location manager (an expedited array message, forwarded expedited); at the new
PE the entry has no handle, so the reply goes at once, with the counts carried
from the PEs the element left. The owner's wait on landed counts (Teardown,
step 6) covers those transfers.

### Owner migration

An owner element's regions and counters migrate with it (design 10.3, plan
details 5.1). The steps:

1. **The check** (`packOwner`, from `CkPersistentPack`). `ownerNotQuiet` names
   what makes the owner not quiet, and `packOwner` aborts with it. At a step
   all but the first were step holds (Migration, Step holds), so they reach
   here only when they arose in `ckAboutToMigrate`: a destroy in
   progress (a teardown, or a region or counter not `Live`); a round that has
   fired and whose action has not started (`CmiCounterActionPending`; the
   round's counter message is queued, and `CmiCounterMove` would refuse it); a
   transfer that named one of its
   counters in `.local` and has not completed (`counterLanded`, inexact: see
   Limits), or a contribution its origins reported that has not landed; and
   an action of its own that `ckCounterFired` queued at the
   counter's priority (a `QueuedAction`) and that has not run: the counter's
   `queued`, incremented as `ckCounterFired` enqueues it and decremented by
   `queuedActionHandler` whatever the counter's state (without the check
   `packOwner` would move the counter, and the handler, no longer finding the
   record in `byInc`, would drop the round's action; at a step it is a hold,
   `region_holds queued`); and contributions in flight from its origins
   (`countsCause`, Step holds, contributions in flight), a hold at a step
   once the owner has asked for its origins' counts. Not seen: an action
   queued by `CkCallback::send` for an object on another PE, the program's
   promise. A partly filled round travels (`CmiCounterMove` carries the
   remaining count; Q62).
2. **The pack.** Each region's contents are found live or dead (Dead contents,
   below). The live contents of each `CkRegion::alloc` region are copied to
   `packed`, and `base` points there: `CmiRegionDestroy` may free the memory
   once its attached processes have detached, and it must come first, since
   `CmiCounterMove` refuses a counter paired with a live region. Then
   `CmiRegionDestroy(conv, 0, nullptr, nullptr)` for each region and
   `CmiCounterMove(conv, &migrated)` for each counter, the simple form's own
   included; each becomes `Moved`. Origins still attached keep the old
   Converse region's destroy open until their access updates detach them
   (step 4); none uses it meanwhile, by the rule. `CmiCounterMove` waits for
   no attached process; their later notices are dropped. The record's epoch is
   incremented, `live` set to 0, `moved` set, and the record leaves `byInc`, so
   that acknowledgements by incarnation no longer find it there.
3. **What travels.** `CkPersistentPupElement` adds the owner's part
   (`pupOwnerSection`): the incarnation, which target keys hold, the epoch,
   `nextRegionId`, `nextCounterId`, the origin records, and the ids of the
   regions and counters. The element's pup carries each handle:
   `CkCounter::pup` at a migration packs the counter's id, action, flags,
   round, `armed`, `armedN`, `rearms`, priority and `CmiCounterState`
   (`pupCounterFields`); `CkRegion::pup` the id, size, kind, pieces,
   `counterIds`, `skipDeadContents`, `uncountedTargets`, its own counter if it
   has one, and for a `CkRegion::alloc` region a flag and, if live, its
   contents. `expected`, `expectedUncounted` and `localIssued` are not carried:
   they compare with Converse's landed counts, which start again at the new PE,
   and the check found every `.local` transfer complete. When packing, a live
   handle not `Moved` aborts (a handle moved into an object that is not its
   owner); a sizing pass, such as the load balancer's size of the element
   (`recordLBSizes`), sizes it as it would pack. At the new PE the record is
   made with the travelled incarnation (entered in `byInc`) and marked
   `arrived`; each handle's unpack (`arrivingRecord`) makes its record again: a
   counter with `CmiCounterCreateFrom` (new index and generation, its round
   numbers and armed count kept), a `CkRegion::alloc` region with
   `CmiRegionAlloc`, its pieces and its contents if they travelled, a region of
   user memory with no Converse region until `reopen(buf)`, which the owner's
   pup calls after unpacking the buffer (`CmiRegionCreate` and
   `CmiRegionAddPiece` per piece; checked: once, by the owner). On an empty
   handle (a region destroyed before the migration or a checkpoint, or
   restored from one) `reopen` does nothing, as `CkChannel::reopen` on a
   destroyed channel, so a pup may call it on every unpack.
4. **The access update** (`CkPersistentArrived`). Every region and counter
   whose id travelled must have arrived, and every region of user memory must
   have been reopened, or the migration aborts. `sendUpdates` first pairs
   each region again with every counter in its `counterIds` still in the
   record (`CmiTargetMake` with `CMI_PIECE_ALL`; the target is not used),
   also when no origin record names the pair any more because the origins'
   array was destroyed (`CkPersistentArrayGone` erased the records): without
   it the counter's Converse destroy completes at once and frees the Converse
   counter that the region's later destroy reads (`regionLanded`;
   `region_pairs`). For a device region the call also exports the region's
   IPC handle when the process has the shared counter area, and marks the
   counter to flush the device's network writes when it fires, as
   `makeTarget` did before the migration and as the calls for the origin
   records do. Then each origin object in the
   records gets one `OpUpdate` (`sendUpdates`) with the new epoch, the owner's
   PE and incarnation and, per target, a `CmiTarget` made from the new region
   and counter (`CmiTargetMake`; the pairing above has paired every region
   and counter an origin record names, so this call only makes the target);
   the objects other than the owner itself are entered in `acksWaiting` (a hash
   set by object, `CkObjIdHash`: one lookup per acknowledgement), and the
   owner's own targets are updated at once (`toSelf`). At the origin
   (`handleUpdate`) each key's entry is found or created and takes the access
   (`takeAccess`) if the update's epoch is newer than its own: an `Attached`
   entry first detaches its old handle (`CmiDetachTarget`, which lets the old
   region's Converse destroy complete), its `issued` restarts at 0 (its
   transfers all landed before the pack, by the rule, and the owner's landed
   counts restart), it recomputes `countIt` and becomes `Unattached`; its next
   transfer attaches. A `Destroyed` entry stays. Then the origin answers with
   an `OpUpdateAck`, an urgent Converse message to the owner's PE, which finds
   the record by incarnation and removes the origin from `acksWaiting`
   (`handleUpdateAck`); when no record that shares the element's held arrival
   waits, it goes to the balancer (Migration, step 4). The destruction of an origin's
   array, once it reaches the owner's PE, removes its elements from
   `acksWaiting` too (`CkPersistentArrayGone`). An update that finds its
   origin element deleted aborts at the element's home, as a detach does
   (Deletion).

A copy of a target made after the owner's migration may reach its origin
before the update: `CkTargetRegister` gives an existing entry the copy's access
through `takeAccess` when the copy's epoch is newer, and the update then
finds the entry current. No step relies on the order of two messages: a
target copy and the update carry epochs; the next migration's update follows
the step's resume, which follows every acknowledgement of this one; and a
destroy's detach, after the resume, finds the entry with the new access.

**No destroy before ResumeFromSync (Kale's decision Q36).** A detach sent
before an origin has applied the owner's update could reach it first: the
origin would report transfers made through the old access, which landed on
the old PE, against the new counter, whose landed count started at 0
(`CmiCounterCreateFrom`), and its entry, `Destroyed`, would refuse the update
that follows; the owner's destroy would then wait forever. So an owner that
migrated at a step makes no destroy between its arrival and its
`ResumeFromSync`, its `pup` and `ckJustMigrated` included. The record's
`arrived` is set during the element's `pup` (`pupOwnerSection`, before the
element's own data) until `CkPersistentArrived`, which sets `stepArrived`
when the owner brought live regions or counters and is not a message-mode
owner (`msgOwner`, which has `arrived` only);
`CkPersistentResumeFromSync`, called by `ckResumeFromSync` before the
element's `ResumeFromSync`, clears `stepArrived`. While either is set,
`CkRegion::destroy`, `CkCounter::destroy` and the release of a live handle (assigning over it, its
destructor) abort with a message naming the owner and the call
(`checkNotArriving`; `region_errors destroy_justmigrated`,
`release_justmigrated`, `destroy_in_pup`, `release_in_pup`;
`destroy_resumed` destroys from `ResumeFromSync`). A destroy in the `pup`
that waits for no origin would also complete at once and free a Converse
region or counter that `sendUpdates` then passes to `CmiTargetMake`.
At a step resumed together every acknowledgement has come before any
`ResumeFromSync`; an owner whose only origin is itself sends no update that
can be overtaken.

**No deletion before ResumeFromSync (Kale's decision Q41).** The deletion of
such an owner element alone (`ckDestroy` of the element, `CkArrayGoneHere`
false) aborts like a destroy, naming the owner (`CkPersistentElementDeleted`;
`region_errors delete_justmigrated`, which keeps the origin's PE busy so
that the deletion comes before the acknowledgement). The destruction of its
whole array is allowed: `CkPersistentElementDeleted` clears `stepArrived`,
since the destructor's destroys are not the program's call and a program
cannot keep an array's destruction away from its elements' step. The manual
allows it only for an array whose elements hold no other object's targets
(Q79, Array destruction), and the runtime system checks only the case of
Q67. A destroy
started while the record's `acksWaiting` is not empty (`regionStartDestroy`,
`counterStartDestroy`), which only that destruction can start, does
everything but send its detaches: it is kept in `deferredDestroys`, and
`acksDone`, run when the last acknowledgement comes (`handleUpdateAck`) or
the destruction of the origins' array empties the set
(`CkPersistentArrayGone`), releases the held arrival (Migration, step 4) and
then sends the detaches (`startDeferredDestroys`). Origins in the owner's own
array are gone and no longer waited for; origins in other arrays are, and
each has applied the update before its acknowledgement, so the detach finds
the new access, and the step's resume follows its acknowledgement. Counted
in `CkPersistentMigrationCounts::deferredDestroys` (`region_errors
delete_array_justmigrated`, with the origin in another array, whose PE is
kept busy so that the acknowledgement comes after the destruction;
`region_bound bound_array_gone` for an owner bound to a surviving element).
A deferred destroy whose acknowledgement never comes (an origin in another
array never inserted) is reported by `heldWatch`, armed when the destroy is
deferred, naming the owner and one origin (`region_errors
deferred_never_acked`); the wait it reports runs from `sendUpdates`, which
sets `heldSince` whenever it leaves `acksWaiting` not empty.

A destroy or deletion that another object asks for while the owner is in
that window is the program's to delay: the owner keeps the request (a flag)
and acts on it in `ResumeFromSync`. The abort messages and the manual say so.

**Dead contents** (Kale, 2026-12-04; opt-in since Q27, 2026-12-08).
`packOwner` decides, before the Converse objects end, whether each region's
contents must travel (`regionContentsLive`, kept in the record's
`contentsLive`). They are dead when all of these hold:

- for a `CkRegion::alloc` region, it was made with
  `CkRegion::SkipDeadContents` (`skipDeadContents`); without the flag an
  alloc region's contents always travel. A region of user memory needs no
  flag: the rule below gives `contentsLive()`, and the owner's pup decides
  whether to carry the buffer;
- every target made for it names a counter: none was made without one
  (`uncountedTargets`, set by `makeTarget`) and at least one was made
  (`counterIds` not empty). A region with no target, or with an uncounted
  piece, travels;
- each counter in `counterIds` is still the owner's, has been re-armed at
  least once (`rearms`: each `rearm`, and each round of an `AutoRearm`
  counter, which Converse re-arms before `ckCounterFired`), and its value
  still equals `armedN`. A round that fired and was not re-armed leaves it at
  0, and keeps the contents.

At a step the check (step 1) leaves each counter's value at `armedN` or 0, so
of the conditions on the value only the fired round can be seen, and the
condition M2 had for an `AutoRearm` counter whose action was queued
(`actionLater`) is gone: the rule's promise that every action has run covers
it. The rule assumes that the origins' transfers are the region's contents and
that the round's action (for a counter without `AutoRearm`, the code before its
re-arm) is their last reader. A region the owner writes into itself, for
example for origins to read with `CkGet` through a counted target, breaks that
assumption, which is why the flag is opt-in (Q27); the manual tells a program
to give it only to a region that just receives transfers. A dead
`CkRegion::alloc` region is not copied (`base` is null on the handle left
behind) and is counted in `CkPersistentMigrationCounts::contentsSkipped`;
`CkRegion::pup` packs the flag and no bytes, and the new PE's `CmiRegionAlloc`
memory holds whatever it holds (error-checking builds fill it with 0xdb, so
that a program that reads it shows). `contentsLive()` returns the decision on
a `Moved` handle, so in the owner's pup (its sizing and packing passes both run
after `packOwner`), and true at any other time; an owner's pup uses it to leave
out a region of its own memory, whose contents the runtime never carries.
`armedN` and `rearms` travel with the counter, `skipDeadContents` and
`uncountedTargets` with the region. `region_contents` tests each condition with
the flag, and, without it, a region in the state the rule calls dead (`keep`)
and one the owner wrote and reads back with `CkGet` (`owner_written`), whose
contents travel.

**Device contents** (Kale's decisions Q103, Q116 (a), 2026-12-16; Q131,
2026-12-16). The contents of a `CkRegion::alloc` region of device memory
travel as host bytes in the migration message, through the device table
(`g_deviceOps`) only, with two copies the PE waits for (`deviceCopyWait`):

- At the pack, `packOwner` copies each such region whose contents are live
  into its packed host copy (`packed`, as for a host region) with `copyAsync`
  on the region device's `runtimeStream`, before `CmiRegionDestroy`; the step
  hold has already waited for every contribution, so the copy reads the
  contents after they have landed. `CmiRegionLandedUncounted` runs first, to
  flush landed network writes without a counter (a no-op unless a flush is
  pending). `CkPersistentPack` checks the element's transfers in flight
  (`heldBy`) before `packOwner`, since the copy's wait polls the device table
  and can complete a batch begun in `ckAboutToMigrate`, and `packOwner`
  checks the owner is quiet again after its copies (`region_errors
  device_inflight`).
- At the new PE the region is allocated on that PE's device
  (`arrivalDevice`: the device current on the PE, which the table's
  `copyAsync` returns for 0 bytes on the NULL stream; in a CUDA or HIP build
  the one HAPI made current under `+gpumap block` or `roundrobin`, the one
  the program made current under `+gpumap none`). A PE whose process sees no
  device (`numDevices` 0, or `CkPersistentSetPeDeviceForTest`) aborts the
  unpack of any device region (Q103). `CkRegion::pup` unpacks the bytes into
  a temporary host buffer and copies them to the region on the device's
  `runtimeStream`, then frees the buffer. So the contents are on the device
  before `ckJustMigrated`, and the access updates and the arrival report
  need no change: no origin has the new access before the contents are
  there (`region_device -live` checks them in `ckJustMigrated`, and a group
  origin outside the step puts half of its piece as soon as its target is
  ready while the owner's action finds the other half from the copy).
- `deviceCopyWait` registers a completion with `onComplete` and calls the
  table's `poll` until it has run, so it needs a table with `poll` (both
  installed tables have one; it aborts otherwise). `poll` also runs the
  other completions that are ready on the PE; the only other ones
  registered with the table are reconverse's batch completions
  (`batchDone`), which only enqueue messages (`CmiPushPE` for counter
  firings and notices, `postDoneOn` for done callbacks) or issue network
  operations, and message mode's copies (`copyDone`, Message mode, "Device
  regions"), which only queue themselves for `copyHandler`, so no entry
  method or action runs inside the wait. Under `+region_messages` no copy of
  a message into the region is in flight at the pack: the migration hold
  waits for them (`msgCopies`).
- The copies run on the runtime's stream and do not wait for the program's
  streams: the program's device work on the region is complete at `AtSync`,
  an entry method or action that runs between the `AtSync` and the
  migration finishes its device work on the region before it returns, and
  the element's `ckAboutToMigrate` and packing `pup` start none and leave
  none pending, since the pack's copy follows `ckAboutToMigrate` at once and
  `CmiRegionDestroy` may free the memory before the `pup`
  (feature-combinations.md, P32; `region_device -live` writes a region in such
  an entry method and checks the bytes at the new PE).
- The PE runs nothing else during the two copies. The blocking time could
  overlap other work; that is left until a measurement shows it matters
  (Kale, 2026-12-16).

Dead contents (`SkipDeadContents`) are not copied. A region of device memory
the program allocated travels as any region of user memory: the program
carries its buffer (`pup_buffer_device`) and calls `reopen`, which takes the
device from the new buffer.

**The handles left behind.** The element's destructor at the old PE frees
the `Moved` records (`releaseRegion`, `releaseCounter`, with the copied
contents); `destroy` on a `Moved` handle does nothing, since a destructor that
destroys its regions also runs for the copy a migration leaves behind, and
other owner calls on it abort.

**Milestone 2b** (branch `persistent-m2b`) keeps migration at any time: the
owner closes its origins' direct access and waits for what they issued, puts
and signals made meanwhile travel as messages, gets as requests the owner
answers, and origins hold their migration while a transfer is in flight.

### Checkpoints

A target unpacked from a checkpoint gets `RestoredFromCheckpoint` and is not
registered; `CkTargetFirstUse` aborts on it. The flag is packed with the
target, so a copy sent after the restart as an entry method parameter, or
carried in the element's state by a migration, still has it, and
`CkTargetUnpacked` does not register a flagged copy: its use reaches
`CkTargetFirstUse` and aborts. Registering it would be wrong, not only
unchecked: incarnations (`nextInc`) and Converse's region and counter slots
start again in the new run, so a region and counter made after the restart
can take the key and the slot, generation included, that the old target
names, and its put would pass both layers and write to the old run's
address. The copy constructor and assignment copy `flags` and `cache`
together from one source, and only a registered copy has a `cache`, so no
path gives a flagged copy an entry. A region or counter handle unpacked
from a checkpoint is marked `restored`, and every call on it aborts.

## Message mode

Under `+region_messages` (`g_messages`, read in `CkPersistentInit`) the
transfers of some targets are Charm++ messages instead of Converse
transfers, so that their owners and origins may migrate at any time
(feature-combination cells P3, M24, M40; design 10.4, a mode chosen per
run), and an element may keep using its targets after its `AtSync` (M42:
`region_async -nostop`, also with `-device`). Nothing protects an element whose `[threaded]` entry method is
suspended (for example in a get's `.done` with `CkCallbackResumeThread`): its
thread does not migrate, and the manual's rule (Kale's decision Q252) forbids
its migration until the entry method returns. The Gets hold ends in
`getComplete` (from `handleGetReply`, or from `runCopy` once a reply's copy
into device memory has completed) before `.done` resumes such a thread. Regions and counters still abort under
`+LBNoSyncResume` (P62): no program needs the flag with them. The choice is static, made from the owner's kind alone on both sides
(`msgKind`: at the origin from the target's owner, at the owner from its
record, `msgOwner`): a target goes by messages when its owner is an array
element, through its host and its device regions alike (device regions:
"Device regions" below, stage S1b; until then cell M94 msgDeviceRefused refused them, now
retired). The regions of group branches, nodegroup branches and chares,
device regions included, and all their targets, stay direct.

**Transport.** `CkTargetPath::enter` branches before `prepare`, so a
message-mode entry never attaches and never records an LB edge (the array
layer records the message as any other). `putMsg`, `getMsg` and `CkSignal`
build a `CkDataMsg` holding a `DataHdr` (op, piece, region and counter ids,
the owner record's incarnation, offset, bytes, a get's token, the origin)
and the put's bytes, and send it with `sendData`: an array message to
`ArrayElement::ckPersistentData` (`ckarray.ci`), not expedited, with the
policy `CkArray_IfNotThere_abortdeleted`, as the control messages: the
element's home decides, and a message for an element its home knows was
deleted is passed to the entry's `ifDeleted` hook (`dataDeleted`, which counts
it, or aborts for a get: `getToDeleted`, rule M120 msgGetUnanswered, Kale's decision Q207, as
`handleOwnerData` does for a get that finds a newer owner at the index).
Rule M120 msgGetUnanswered also aborts at the origin (`getUnanswered`, one function for every
site): in `getMsg` when the owner's array is destroyed on the get's PE
(`sendData` would drop the request), and in `CkPersistentArrayGone` for a get
in `msgGets` whose target's entry (`CkMsgGet::key`) is not yet ended by its
region's destroy. A destroy that reached the origin is not checked: one the
program started and waited for has waited for the get, whose reply is then on
its way; one started by the owner's deletion, or not waited for before the
array's destruction, gives up when the owner's record goes (`stagedDone`), and
the get is then lost with no abort (rule-unchecked, M120 msgGetUnanswered's row). Tests: `region_async -destroy-get` and `-gone-get`. A hook that returns has the message dropped
(`CkArray::abortDeleted` frees it; also for messages the home held when it
learned of the death, `abortDeletedHeld`); the control messages' hook always
aborts. A message for an array destroyed on the sending PE is dropped there. The
location manager forwards a message to an element that migrated, so the
same handler serves both.

**Priority** (Kale's decision Q206). A put or signal through a target whose
counter has an action with a priority (`CkCounterImpl::prio`, the
`CkEntryOptions` given to `CkCounter`) is sent at that priority, so the
message that completes a round is handled where the round's action would
be, and an action at a high priority is not delayed behind ordinary
messages. The owner copies the priority into the target when it makes it
(`CkTargetPath::setPrio`, from `CkRegion::makeTarget` and
`CkCounter::target`; `CkTarget::prioSet`, `prioQueueing`, `prioBits`,
`prioWords`, packed with the target), so the origin learns it with no
message of its own; `newDataMsg` puts it in the message's envelope
(`MsgPrio`). A bitvector priority keeps its first 64 bits. A put without a
counter, a signal or put through a counter without an action (or one
whose action has no priority), and a get's request go at the default
priority; a get's reply is a Converse message. Test: `region_sdag
priority` under `+region_messages` (the action at priority -1000 runs
before entry methods at -100, as without the option; it runs after them
when the put's message goes at the default priority). The element's targets
go through `CkTarget::pup` before its puts, so the check covers the
priority an unpacked target carries.

**Owner apply** (`handleOwnerData`, from `CkPersistentData`). The record must
be the one the target names (incarnation); one of a newer element at the
index drops the message. The region and piece are found by id and the bounds
checked against the piece, then the bytes are copied to `r->base`, the
region's current address; `ownerApply` then balances the message, and a
counted put or a signal calls `CmiCounterContribute(c->conv, 1)`, whose completing contribution queues the
fire message (the action never runs inside the handler); a get replies with
the piece's bytes in a Converse message to the PE that issued it
(`replyPe`), where `dataHandler` finds the origin's record by its
incarnation (`origin.inc`, `byInc`) and the get by its token, and copies the
get's own size (`CkMsgGet::bytes`, which the reply must match). The origin
has not migrated meanwhile (the Gets hold below); a record or get no longer
there (the origin was deleted, which drops its gets) drops the reply,
counted. A message whose region or
counter is gone, or whose Converse destroy has begun, is dropped if its
origin's array is destroyed on this PE (the destroy stopped waiting for it,
`CkPersistentArrayGone`), or if the owner stopped waiting for a destroyed
array's origins on an earlier PE, and aborts otherwise. Under
`+region_messages` an origin's transfer has completed once its `.local` or
`.done` has fired, so the program may destroy the origin's array while its
messages are in flight, and the owner may migrate to a PE that the array's
destruction has not yet reached. The owner record therefore keeps one flag,
`originsGone`, set where `CkPersistentArrayGone` erases an array's origin
records or ends a teardown's wait for its elements, and where `sendDetaches`
skips an origin whose array is gone (`noteOriginsGone`; packed with the
owner next to `msgBal`), and `dataLate` drops a late message from any
origin once it is set, wherever the owner is (tests `region_msgdestroy
array_gone_migrated`, `detach_gone_migrated` and `teardown_gone_migrated`,
one per site, in two processes). It keeps no array ids, so after one origin
array is destroyed a late message of a live array's origin is dropped too,
not reported: a weaker diagnostic of a runtime defect (the destroy's wait per
origin, `msgBal`, is what keeps such messages from being late). Before any
origin array is destroyed, a late message still aborts.

**Completions.** `.local` and `.done` mean that the source (a get's
destination) may be used again. A put's source is copied into the message,
so `putMsg` completes it at once with `CmiCounterContribute` on the `.local`
counter (`localIssued` counted as for a direct put) or on the transfer's
`.done` counter (`doneCounter`): the action or callback runs from the
scheduler, as a direct in-process put's does (`putSourceDone`). Through a
device region (`putStaged`, for more than 0 bytes or with a stream) the
source is read only after its stream's work, so `putSourceDone` runs in
`runCopy`, once the put's message has been sent ("Device regions" below). A
get's completes in `getComplete`, which `handleGetReply` calls once the
reply's bytes are in its destination, or `runCopy` once a reply's copy into
device memory has completed. Neither needs an acknowledgement from the owner.

**Counts** (hazard 1 of the survey). Each origin entry counts its message
transfers in `staged` (puts, signals and gets), apart from `issued`; both
travel with the origin (`CkPersistentPupElement`), and `staged` is reported
only in a detach reply (`CkTargetCount::staged`). The owner keeps a balance
per origin object and target (`msgBal`, keyed as the origin records,
`CkOriginRec`): each message applied adds one (a get counts where its key
does), each detach reply subtracts its count (`handleReply`). The part of a
balance below zero is owed: `stagedOwed` of the counter, or of the region for
an uncounted target (`stagedBalance`). A detach reply is applied only while
its destroy is in progress, and a destroyed region's or counter's balances go
with it (`dropBalances`, which takes what a negative one owed back out of a
counter that still lives), so nothing is owed outside a destroy. A destroy in
progress aborts a migration at a step and delays one outside a step, so
`stagedOwed` is 0 at every pack (`pupCounterFields` and `CkRegion::pup`
check it) and only `msgBal` travels with the owner (`pupOwnerSection`).
`counterLanded` and `regionLanded`
need nothing owed, or the owner deleted (`stagedDone`: its record has lost
its location record, and the messages to it are dropped). The balance is per
origin so that a destroy waits for exactly the messages of the origins it
detached: messages applied from an origin no destroy asked cannot make up
for another origin's still in flight (test `region_msgdestroy lost_count`).
An origin deleted with its array reports none of its messages
(`CkPersistentElementDeleted` sends a count reply for direct transfers,
`issued`, only), and a destroy stops waiting for the array's elements
(`sendDetaches` skips one whose array is gone on the owner's PE,
`CkPersistentArrayGone` ends a teardown's wait for them). So no destroy
waits for that origin's messages, which is right: the array may be destroyed
only after its transfers have completed, which in message mode means after
their `.local` or `.done` fired, so its messages still in flight are applied
if they come before the region's Converse destroy begins and dropped at the
owner, wherever it has migrated, if they come later (`dataLate`; tests `region_msgdestroy
origin_deleted`, and `origin_deleted_migrated`, where the owner migrates
between the origin's deletion and the destroy). Where the array's
destruction reaches the owner's PE, `CkPersistentArrayGone` erases its
elements' positive balances, messages applied that no reply will report, so
they do not travel with every later migration of the owner; a negative one
stays, since the messages it owes are on their way and their arrival clears
it (test `region_msgdestroy origin_deleted_applied`). A message applied after
that, a put into a device region whose copy completes once its origin's
array is gone here, leaves no positive balance either: `stagedBalance`
erases it (after the message's +1, which clears a negative one; test
`region_msgdestroy origin_deleted_applied -device`, the owner's copies held
by the test gate).
A message applied here
adds its contribution to the counter's `expected` (`handleOwnerData`), since
`CmiCounterLanded` counts the contribution `CmiCounterContribute` made; both
start again at 0 at the owner's arrival (`expected` is not packed, and
`CmiCounterCreateFrom` starts the landed count at 0), so the landed count is
compared with what is owed as in direct mode (test `region_async
-local-get-msgs`: a counter with messages applied waits at its destroy for a
`.local` get).

**A counter destroyed before its region.** The manual allows destroying a
region and its counter in either order without waiting. Converse completes a
counter's destroy only after the destroys of the regions paired with it
(`tryCompleteCounter`; `makeTarget` pairs them), so the counter stays in
`po->counters` until then. A message through a region that still exists and
a counter whose Converse destroy has begun (`convDestroying`) is applied
without its contribution (`handleOwnerData`; counted in `msgToDestroying`):
`CmiCounterContribute` needs a live Converse counter, and the counter's
rounds are over (`ckCounterFired` drops a round once the destroy is called,
as Converse does for a direct put after `CmiCounterDestroy`). Its balance
is still recorded, which is what the region's destroy waits for through the
counter's `stagedOwed`. A message through a counter-only target goes to
`dataLate`. Cell P3 (and M24, M40); test `region_msgdestroy counter_first`,
`region_first` and `counter_first_migrated` (with `-fifo`, at least one put
applied to the destroying counter, and its destroy callback after the
region's), each aborting in `dataLate` without the rule.

**Pairing after a migration.** `CmiCounterCreateFrom` makes a counter that no
`CmiTargetMake` has paired with a region, so its Converse destroy would not
wait for the region's. `sendUpdates` pairs each region again with every
counter in its `counterIds` (the pairs `makeTarget` made), in both modes,
also when `CkPersistentArrayGone` has erased every origin record of the pair
(Owner migration step 4, #4648); for message-mode regions it then sends no
update. The pairing is required: without it the counter's Converse destroy
completes at once and frees the Converse counter, while a message through
the region still needs it and `regionLanded` still reads its landed count
(tests `region_msgdestroy origins_gone_migrated`, and `region_pairs` in both
modes: "CmiCounterLanded: the counter belongs to PE 0" without it). The Q36
refusal before the owner's arrival completes (`arrived`: its unpacking pup,
or an `[inline]` or `[local]` call while its `pup_buffer` data is still
being fetched) holds in message mode too, for a migration at a step or
outside one: a counter destroyed there would complete its Converse destroy
at once and the pairing would read it (tests `region_errors destroy_in_pup`
and `release_in_pup` in both modes, and `destroy_in_pup_migrateme`, a
`migrateMe` under the option, in the PR tier).

**Migration at any time.** `msgOwner`: an array element under the option.
`CkPersistentBeforeMigrate` refuses a migration outside a
blocking step only for a record with direct attachments (`handles`) or one
that owns live regions or counters and is not a `msgOwner`; the refusal
names the three cells it covers, `[combo P3/M24/M40]` (P3: `migrateMe` or
`ckMigrate`; M24: `+LBAsync`, `AtSync(0)` or `AtSyncStart(0)`; M40: the
element did not join the step; a bound element that did not join has its own
abort, `[combo M40]`, which names it) and, without the option, names it as the remedy
(`msgRemedy`; under the option it says that direct attachments are not covered). `CkPersistentPack` lets such a record be packed outside a
step (`packsAsync` counts it). `hasOtherOrigins` and `askedOrigins` skip a
`msgOwner`'s records, and `sendUpdates` pairs its regions with their
counters again but sends no access update for its records, so it asks no
counts, sends no access updates, needs no synchronized resume, has no held
arrival, and is not `stepArrived`: Q41, and Q36 after the arrival, protect
the access updates it does not send. Q36's refusal before the arrival
completes (`arrived`: its unpacking pup, or an `[inline]` or `[local]` call
while its `pup_buffer` data is still being fetched, multi-process only)
applies to it, at a step or outside one, since the pairing at the arrival
reads its counters (Pairing after a migration). Migrations outside a step
raise the same `CkLocRec` hold as the step
holds (`raiseStepHold`, `heldAsync` set), for these causes:

| Cause | Why | Released by | Supported cell, and the test that fails without it |
|---|---|---|---|
| `Pending`, `Queued` (existing causes, now raised outside a step too) | `CmiCounterMove` aborts while a round's action is pending; a queued action is dropped by the pack | `ckCounterFired`, `queuedActionHandler`, the poll | P3, M24: `region_async` (a neighbor migrates with `ckMigrate` right after a put whose `.local` counter's round fired; `-prio` queues it) |
| `Gets` | a reply writes into the origin's memory (`dst`) | `handleGetReply`, the poll | P3, M24: `region_async` (the same migration, right after a get) |
| `Destroying` (outside a step only) | the pack aborts while a destroy is in progress; the destroy's replies come to this PE | `regionConvDone`, `counterConvDone`, the poll | P3: `region_async` (each element migrates at once after starting its destroys) |
| `Transfers`, from `msgCopies` in `heldBy` (also at a step) | a device copy of a message in flight: the owner's into or out of its region, or the origin's of a put's source; its completion needs the record, its counters and the region on this PE | `runCopy` (from `copyHandler`) | P3, M24 (device regions, M123 msgDeviceSupported): `region_async -gate owner`, `-gate ownerget` (the owner's copies in and out) and `-gate origin-done` (a put's source; without the hold the migration leaves inside `ckMigrate`, and a source the destructor scribbles reaches the owner); at a step, M42 (an element that keeps computing after its `AtSync`): `-gate nostop` (a put's source, the balancer's migration deferred) |
| `Gets`, until a reply's copy into device memory completes | the copy writes into the origin's memory | `runCopy` (`getComplete`) | P3, M24 (M123 msgDeviceSupported): `region_async -gate get` (released at the reply, the element leaves before the copy) |

`heldBy` counts the gets waiting, so `CkPersistentPack` aborts for a get
issued in `ckAboutToMigrate`, after the hold was checked. A hold outside a
step counts each new cause a recheck finds (`countHold`), for the tests.
`stepHoldCause` checks direct transfers, then the owner's causes, then gets. The
warning a hold that lasts prints (`stepHoldPoll`) describes each record with
`holdText`, which names a destroy in progress for a hold outside a step
(`stepHoldCause` has no text for it) and marks such holds. A destroyed
counter that a live region's targets name is named with that region: its
destroy ends only after the region's, so a program that destroys the region
only after the migration holds the migration for ever (the manual says to
destroy such regions before the migration or together with the counter).
A stream of new gets, or of rounds whose actions keep firing, delays the
migration until it pauses, as for the post API's hold (M60).

At a step a `msgOwner` asks no counts, so its migration does not wait for
the transfers its origins issued before their `AtSync`: they follow it.
Neither mode tells a program anything at `ResumeFromSync` about the
transfers issued before `AtSync` (Kale's decision Q219, 2026-12-25). Direct
mode waits for them only to migrate an owner (`requestCounts`, whose one
caller is `CkPersistentBeforeMigrate` for an element leaving its PE), so that
the migration loses no data; an owner that stays can resume before they land,
and a get can read a piece after its owner resumed. The rules for programs are
the manual's, in both modes ("What a program may rely on at
`ResumeFromSync`"): a counter's action (for puts without a counter,
quiescence detection or a destroy) says that puts have landed, and the owner
changes a piece only after the origins that read it have signalled that
their gets are done. `region_holds halo -nocounter` and `-nocounter -get`
follow these rules with any balancer, in `make test` and `make
test-messages`, and check that no transfer is lost across a migration: each
owner checks its piece once quiescence is detected after the round (and,
without the option, in `ckAboutToMigrate`, after the wait), counting the
puts still on their way at its migration under the option; each getter
checks its bytes at its get's `.done`, then signals the owner, whose action
writes the next round's bytes. Without `requestCounts` the direct lines fail
in two processes (a piece or a get without the round's bytes), and with a
forwarded data message dropped the message-mode lines fail in two processes
(a piece without its put; a get or signal lost, the watchdog).

**Known limits of the home's decision.** A message for a deleted owner is
dropped only where the element's home knows of the death
(`CkLocMgr::homeKnowsDeleted`); two cases inherited from
`abortdeleted`, which for the control messages abort or wait, now lose a put
or signal silently or wait forever:

- An owner of a bound array whose bound partner lives: no home records the
  deleted element's death, and `CkArray::sendToPe` holds the message in
  `bufferedIDMsgs` until the job ends. A put or signal is neither dropped nor
  counted (its memory is kept); a get neither aborts nor completes, and its
  origin's Gets hold never ends.
- An owner deleted and re-created at the same index on a PE other than the
  home, with a message reaching the home before the home learns the new
  element's location: the id is still in `homeDeadIds`, so the message for
  the live new owner is dropped (a put) and its round never completes. The
  incarnation check (`handleOwnerData`: a message naming an earlier owner
  record is dropped) needs the message to reach the element, which this
  does not. No program in the tests reaches this order.

Neither is in a supported cell's tests; a program that deletes owners while
transfers to them may be in flight should not also bind their arrays or
re-create them at the same index.

**What the mode does not cover.** A message-mode transfer through a host
region with a stream aborts with P35's message, and error-checking builds
abort on a device source or destination there, which `memcpy` cannot read or
write (`msgHostPointer`, from `putMsg` and `getMsg`; direct mode checks it
in reconverse; tests `region_errors msg_device_src` and `msg_device_dst`).
One transfer moves at most `INT_MAX` bytes less the `DataHdr` and 1 KiB for
the other headers (`kMsgMaxBytes`; `checkMsgBytes` aborts above that with
M121 msgTooBig's message, in `newDataMsg` for a put and in `getMsg` for a get, whose
reply carries the bytes), and a large put is copied twice: into the message
at the origin and into the region at the owner's PE, where every put into
that owner lands. `CheckRounds` sees only contributions through attachments.
A rescale (M30) is refused while regions, counters or targets exist, in
message mode as in direct mode; message-mode regions crossing a rescale (S4)
wait until an application needs regions together with rescale. The run-time
switch between modes (S2, S3) will not be built: the mode is chosen once per
run (Kale, 2026-12-27).

**Device regions** (stage S1b; cell M123 msgDeviceSupported). A put or get through a target of
an array element's device region is a message too; the copies between host
and device memory are made where the data is, each as a
`CmiDeviceCopyNotify` in the PE's device batch of reconverse (its "Copies of
the layer above"), with pinned buffers from reconverse's pool
(`CmiDeviceStagingAcquire`). The batch's completion can run inside a poll of
the device table, `deviceCopyWait`'s at a pack or unpack included, so
`copyDone` only queues the copy's context (`MsgCopy`) and sends one Converse
message to its own PE; `copyHandler` runs each next step (`runCopy`) from the
scheduler. Each copy is counted for quiescence detection from its issue
until that step has run. No timer decides anything: each step follows its
copy's completion.

- **Put, at the origin** (`putStaged`, from `putMsg` for more than 0 bytes).
  The header is made and `e->staged` counted at the call. A source in device
  memory (`pointerDevice` of the device table) is copied on the put's stream
  (the NULL stream without one) into a pinned buffer; a host source is read
  once the stream's work queued before the call has completed (a 0-byte
  copy), as a direct device put starts after it. At that completion the
  message is made from the buffer or the source and sent, and the source
  completes (`putSourceDone`: `.local`, whose `localIssued` was counted at
  the call, or `.done`). A 0-byte put without a stream is sent at once; with
  one it waits for it as any other (`streamGiven`), as reconverse's own
  0-byte device puts do except on its network path. The batch's completion
  is recorded at the PE's next scheduler pass, so the wait also covers work
  queued on the stream after the `CkPut` until then (the manual says to give
  the puts a stream of their own).
- **At the owner** (`ownerCopy`, from `handleOwnerData` after its checks). A
  put's bytes are copied from the message into a pinned buffer and then into
  the region on `runtimeStream` of the region's device; a get's are copied
  out of the region into a pinned buffer on the same stream. At the copy's
  completion a put is applied (`ownerApply`: the contribution, or
  `msgToDestroying` when the counter's Converse destroy has begun, the
  balance and the counts), and a get's reply is sent from the buffer. So
  the contribution follows the copy, a kernel the round's action launches
  sees the bytes, and no GPUDirect flush is needed (the copy's completion
  was observed). A copy writes or reads `r->base`, so the region keeps a
  count of its copies (`CkRegionImpl::msgCopies`), which `regionLanded`
  waits for, also when the owner was deleted (`stagedDone` stops waiting
  for messages then, not for copies): test `region_async -gate delete`.
- **Get, at the origin** (`getMsg`). The request waits for the get's stream
  as a put does (for 0 bytes only when a stream is given), then goes
  (`CkCopyGetWait`); the get is in `msgGets` from the call. A reply into device memory (`dstDev`, from `pointerDevice(dst)`
  at the call) is copied into a pinned buffer and then into `dst` on
  `runtimeStream` of dst's device (`getDstCopy`); the get completes
  (`getComplete`) at that copy's completion, and its Gets hold lasts until
  then. A reply into host memory is copied in the handler, as before.
- **Holds** (the table above): every copy whose completion needs the record
  on this PE is counted in `CkPersistentObj::msgCopies`, which `heldBy`
  adds, so the `CkLocRec` hold (`StepHold::Transfers`) waits for it at a step
  and outside one, and `CkPersistentPack` aborts on one begun in
  `ckAboutToMigrate` (`region_errors device_inflight` under the option).
  A get request's wait is not counted: `msgGets` holds it, and a request
  is sent even for a deleted origin, whose reply is then dropped, so that
  the owner's balance closes. Puts that keep arriving delay an owner's
  migration until they pause, as gets and firing rounds do.
- **The program's device work** (P32's rule, extended): the runtime's copies
  do not wait for the program's streams, so the program's device work on a
  region is complete when the element calls `migrateMe` or `ckMigrate`, or
  `AtSync(0)`/`AtSyncStart(0)`, and entry methods that run before the
  migration finish theirs before returning (rule-unchecked). An element
  the balancer migrates at a step it did not join (it did not call `AtSync`
  or `AtSync(0)`; M40's step, with or without `+LBAsync`) cannot follow that
  rule, and its migration aborts when it owns a device region (cell M122 msgDeviceUnjoined,
  Kale's decision Q224), unless the migration leaves from the element's own
  safe point (Kale's decision Q228): its window was closed
  (`ReadyMigrate(false)`) when the migration was parked, and its
  `ReadyMigrate(true)`, the program's word that its device work on the
  region is done (rule-unchecked), lets the migration go. A migration is
  parked in `nextPe` at three points: at the order
  (`CkLocRec::recvMigrate`), when a migration posted under `+LBAsync` runs
  (`takeDeferredMove`), and when a migration that holds deferred resumes
  (`resumeDeferredMigration`); it leaves from `checkBufferedMigration`,
  after the entry method that reopened the window, which sets the record's
  `departsAtSafePoint` for the `emigrate` it calls. `emigrate` reads and
  clears it; if holds defer the migration, `deferMigration` keeps it as
  `deferredAtSafePoint` for the resume, and a request that replaces the
  deferred migration clears it (`replacePendingMigration`). Any other
  `emigrate`, the application's own `migrateMe` to the destination of an
  order still recorded included, is not at the safe point. The check is
  made when the element departs, once its holds are released
  (`CkPersistentDeparts`, from `emigrate` after the holds check), so an
  element whose window was open at the order, and whose migration holds
  deferred until it had closed and reopened its window, is accepted.
  Whether it joined is recorded on each element of the location record
  when the balancer orders the migration (`CkMigratable::lbOrderJoined`,
  set by `CkLocMgr::noteLBOrder` from `CkLocRec::recvMigrate`, the one
  point every ordered migration passes before any deferral; whatever
  persistent records the element has then, since its first region may
  come after the order) and read at the departure
  (`unjoinedDeviceMove`), since a migration held past the step's resume (by the
  element's closed window, or by a migration hold) no longer sees the
  element in the step. Without the option, the remedy of the P3/M24/M40
  aborts names M122 when the element owns a device region (`msgRemedy`).
  Tests: `region_bound bound_owner_absent_device`, with and without
  `+LBAsync` (aborts), `bound_absent_device` (its bound partner did not
  join: passes), and `region_async -async-held` (`AtSync(0)` joiners under
  GreedyCentralLB whose migrations leave after the resume, packed outside a
  step: pass; on the earlier code, which read the element's step flag at
  the departure, M122 msgDeviceUnjoined refused them; `-late`, whose elements make their
  device regions only after the order, failed on a record made then), and
  `region_safepoint` (an element that did not join, whose migration is parked at
  the order, by `takeDeferredMove` (`-posted`, `+LBAsync`) or by
  `resumeDeferredMigration` (`-hold`), and leaves from its
  `ReadyMigrate(true)`: pass, checking the region's bytes at the new PE;
  each aborted with M122 msgDeviceUnjoined before Q228).
- **An origin deleted early** (M123 msgDeviceSupported, rule-checked): a put's wait for its
  stream and copy of its source, and a reply's copy into the destination,
  are the origin's (`originCopies`, counted apart from the owner's copies,
  which a deleted owner may legally have); `CkPersistentElementDeleted`
  aborts when the element is deleted, alone or with its array, while one is
  in flight, since its `.local` or `.done` has not fired: tests
  `region_async -gate=origin-gone`, `-gate=origin-gone-get` and
  `-gate=self-gone` (an owner deleted while its own put into its own region
  waits); `-gate origin-after` destroys the array after both `.done` and
  passes.
- **Tests:** `region_async -device` (every scenario of `region_async` with
  device regions, sources and destinations), the `-gate` modes (the test
  gate `CkPersistentGateCopiesForTest` holds a kind of copy's next step, and
  `CkPersistentCopyParkedHookForTest` says when): `owner`, `ownerget`,
  `origin-done` and `get` one per hold, `origin` (`.local` only after the
  source's copy), `delete` (the region's destroy waits for its copy, checked
  when the gate opens), `streamorder` (a put reads its source only after the
  work queued on its stream, also at an offset inside the piece, and a
  0-byte put's `.local` and a 0-byte get's `.done` follow their stream) and
  `origin-gone` (M123 msgDeviceSupported's abort),
  `region_device` and `region_errors migrate_owner_device` under the option,
  and `cuda/persistent`'s `test-messages`, `test-2nodes-messages` and
  `test-mock-messages`.

## Quiescence detection

| event | created | processed |
|---|---|---|
| a Converse control message (`sendConverse`) | 1 at the send | 1 in `ctlHandler` |
| a detach or access update to an array element | Charm++'s own count of the array message: 1 for each hop, as it is sent (`_prepareOutgoingArrayMsg`) | 1 for each hop as it arrives (`_processArrayEltMsg`, before delivery): so a message then held for a missing element (`buffer`, or `abortdeleted` short of aborting) or dropped on a PE where its array is destroyed (`_lookupGroupAndBufferIfNotThere`, before the array layer) holds nothing; an abort ends the job |
| a detach or access update to the owner element's own targets (`toSelf`) | nothing: handled at once, not sent | |
| a destroy | 1 in `regionStartDestroy` or `counterStartDestroy` | 1 in its Converse done callback (for a region with its own counter, after both) |
| an origin's detach callback pending (`handleDetach` with attachments) | 1 | 1 in `detachDone` |
| an element's handles detached at its deletion, alone or with its array (`detachLocally`) | 1 | 1 in `localDetachDone` |
| a counter's migration | nothing: at a step the hold waits until a counter is re-armed with nothing received or its round is complete, so it carries no contribution (`CmiCounterMove`) | |
| an owner's arrival held for acknowledgements | nothing: each access update and acknowledgement is a message, counted as any, and the arrival is reported in the handler of the last one | |
| an origin's access update detaching its old handle (`takeAccess`) | nothing: `CmiDetachTarget` with no callback; Converse counts its notice | |
| a step hold (`raiseStepHold`) | 1 | 1 in `dropStepHold`, at its release or where the element goes |
| a count request and its reply (`requestCounts`) | as a detach and its reply: an array message, or a Converse control message | the same |
| the resume message of a deferred migration (`MigrateResumeMsg`, after the last migration hold, `CkChannel`'s, a step hold or a post transfer's, is released) | 1 when `noteMigrationRelease` posts it | 1 in `_migrateResumeHandler`, also when the element is gone |
| a destroy waiting for reported transfers to land (`landWaitPoll`) | counted by the destroy's own 1 | |
| transfers and rounds | by Converse through `CmiRegionSetQdHook(qdHook)`, installed in `CkPersistentInit` before any contribution | the same |
| a round's action message | Charm++'s own accounting of the send, inline or queued | the same |
| a put, signal or get request under `+region_messages` (`sendData`, an array message to the owner element) | Charm++'s own count of the array message, for each hop | the same, as it arrives (`_processArrayEltMsg`) |
| a get's reply under `+region_messages` (`sendDataConverse`) | 1 at the send | 1 in `dataHandler` |

`qdHook` turns Converse's counts into `QdState::create` and `process` calls on
the PE thread where Converse reports them (see the Converse chapter's section
on quiescence detection).

## Tracing and record-replay

In builds with tracing (`CMK_TRACE_ENABLED`), `CkPersistentInit` registers
four user events in the same order on every PE, so with the same ids:
"CkPut", "CkGet", "CkSignal" (recorded on the origin's PE as the call is
made) and "counter round" (on the owner's PE in `ckCounterFired`, before the
action). In builds with record-replay (`CMK_REPLAYSYSTEM`), the first region a
PE creates under `+record` or `+replay` (`_ckRecordReplay`, set in `ck.C`)
prints a warning: a put lands without a message and is not recorded.

## Limits and diagnostics

- Nodegroups cannot be origins: `checkOrigin` aborts. A nodegroup branch's
  entry methods run on several PEs at once, and a detach on one PE would not
  see a put running on another.
- Every misuse aborts with the call's name and the owner object's
  description (`describe`): owner calls on another PE in every build, and
  from another object in error-checking builds (`checkOwnerCall`).
- A destroy waiting more than 10 seconds for replies is reported in
  error-checking builds (`teardownWatch`), and one waiting more than 30
  seconds for reported transfers to land in every build (`landWaitPoll`);
  Converse reports its own waits after 30 seconds in every build.
- A registered copy of a target used on another PE than its origin's (in a
  CkLoop or OpenMP helper) aborts in error-checking builds
  (`checkOriginPe`). Production builds do not check; such a use can attach
  twice, leaking a handle whose process notice never goes, so the owner's
  destroy waits forever.
- Device memory aborts in `newRegion` without device operations (a build
  without CUDA or HIP, P34), and from an array element's `CkRegion::alloc`
  under `+gpupool` (P41; any element, since `setMigratable(true)` can follow
  the alloc).
- A migration's misuse aborts: a migration of an element with live regions,
  counters or attachments outside a step joined with a blocking `AtSync`; at
  such a step a destroy in progress, or a transfer, fired round or queued
  action that arose in `ckAboutToMigrate` (those present at the step are
  held: Step holds), `ReadyMigrate(false)` between the `AtSync` and the
  `ResumeFromSync` of an owner with other origins (Q63), and creating a region
  or counter under `+LBNoSyncResume` (P62); a region or counter of the element that does
  not arrive (its handle not pupped), a region of user memory not reopened in
  pup, `reopen` called twice or on a region not waiting for it, and a live
  handle packed by the migration of an object that does not own it.
- A destroy by an owner between its arrival at a step and its
  `ResumeFromSync`, its `pup` included, aborts (Q36, Owner migration); its
  deletion there is allowed, and its destroys send their detaches once every
  origin has acknowledged the access update.
- The `.local` part of the owner's check and of a counter's destroy is
  inexact. `counterLanded` compares `CmiCounterLanded`, which counts every
  contribution and every `.local` completion together, with the origins'
  reported contributions (`expected`, from detach replies) plus
  `localIssued`. Two cases pass while a `.local` transfer has not completed:
  at a migration, where `expected` is 0 (no detach reply), any contribution
  through a target that has landed stands in for a missing completion; and
  at a counter's destroy, contributions through targets of a region naming
  the counter, whose detach replies go to the region's destroy (the counter
  destroyed first, as the manual's example destructor does), count toward
  the counter's landed total but not its `expected`. Converse has no count
  of `.local` completions apart from contributions (conv-region.h:
  `CmiCounterLanded` counts every path), so an exact check needs a Converse
  change; the program's rule (no `.local` transfer in flight at `AtSync` or
  at a destroy of its counter) is what holds.
- An owner element in transit when its array is destroyed whole (its
  migration message is dropped at the destination; limit below): no destroy
  runs and no access update is sent, so nothing reaches its origins. Their
  entries keep the old access (`Attached` to the old region, or
  `Unattached`), never `Destroyed`; the old Converse region's destroy, started by the pack,
  waits for their notices; their records are never freed; a transfer through
  such an entry lands in the old region and nothing reports it: for a
  `CkRegion::alloc` region the memory stays, but for a region of the
  element's own memory the old copy of the element frees the buffer (its
  destructor runs after the pack), so the put writes freed memory; and a later deletion of such an origin element (other than by
  its own array's destruction) aborts as holding a target of a live region.
  A program that destroys an owner array uses its targets no more, and
  destroys or keeps the origins' arrays whole.
- A target made for an array element that is never inserted: the owner's
  count request at its step waits at the element's home, the migration is
  held on `Counts`, and the step-hold warning names the owner and that
  element (`region_errors never_inserted`). Under
  `+persistent_test_no_count_hold` (the tests that need the arrival) the
  owner migrates, and its
  access update waits at the element's home (`CkArray_IfNotThere_abortdeleted`
  waits for an element the home does not know, since it may still be
  inserted, and the home cannot tell an element never inserted from one not
  inserted yet), no acknowledgement comes, and the held arrival keeps the step
  from ending. `heldWatch`, scheduled on the owner's new PE while a held
  arrival or a deferred destroy waits (a record with `acksWaiting` not empty
  and `held` set or `deferredDestroys` not empty, whether or not the element
  still exists), prints a warning after 5 s and every 10 s after that,
  naming the owner, the number of origins not yet answered and one of them
  (`region_errors never_inserted`, `deferred_never_acked`). It flushes
  stdout after printing: glibc's `abort()`, unlike macOS's, does not, and
  `CmiAbort` ends with it, so a warning still in the buffer was lost when the
  program aborted later (both tests end with an abort from their watchdog,
  which also flushes stdout first).
- A step hold whose cause never clears (a round whose missing contribution
  was never issued, or issued after the sender's `AtSync`) holds the step
  forever; `stepHoldPoll` warns (Step holds).
- A transfer into an owner that an origin issues after answering the owner's
  count request at a step is not waited for (Step holds, contributions in
  flight): it lands in the old region or counter and is lost, or aborts
  there. The program's rule excludes it, and builds with error checking abort
  at the transfer (`prepare`).
- An access update dropped because its origin's array was destroyed on the
  receiving PE after the owner's PE sent it gets no acknowledgement, and the
  owner's arrival, never reported, holds the step; the owner's PE stops waiting
  once the array's destruction reaches it (`CkPersistentArrayGone`).
- Deleting an origin element with targets of live regions or counters aborts
  only where it can be seen: at the deletion for a registered target, at the
  element's home for one not registered (Deletion). The home cannot know of
  the deletion of an element of bound arrays whose partner lives on (the
  location record stays, and no death reaches the home), and an owner whose
  process has no id for an element of an array without bounds holds the
  message at its own PE while the home holds the request for the location; in
  both cases the owner's destroy, or its arrival at a step, waits for that
  element forever, as before (`teardownWatch`).
- The home cannot tell a deleted element from one inserted again at its index
  on another PE whose location has not reached the home yet. A detach or
  update that reaches the home in that window aborts as for the deleted
  element, even for a target made for the new one. Once the home knows the new
  element, a message for the deleted one reaches the new one, which answers it
  (with zero counts for a target it never registered).
- After an origin array's destruction an owner's destroy waits for no reply
  from its elements. A reply's counts covered the transfers an element made
  from a process it left before that process's registration reached the
  owner (Teardown, step 6); now only Converse's destroy waits, for the
  processes whose registration or notice has arrived. A put from such a
  process that has not landed when the owner destroys is not waited for.
- An owner element whose array's destruction reaches its destination PE
  before its migration message does is lost there: the message, for a group
  destroyed on that PE, is dropped (`_lookupGroupAndBufferIfNotThere`). Its
  counters carry no contribution at a step (the check), so nothing stays
  counted for quiescence (limit (e) of Q30 does not arise).
- `homeDeadIds` (object-ids.md, section 3), which the home's abort test
  reads, keeps every deleted element's id that no later element reused, as
  the retired ids do, until its location manager is deleted with the last
  array bound to it (`CkLocMgr::deleteManager`); while a bound array lives,
  the ids stay valid for it.
- Costs of an owner's migration: per origin object, an access update and its
  acknowledgement, which the step's resume waits for; for a `CkRegion::alloc`
  region whose contents are live, a copy of its contents at the old PE besides
  the pack's.
- A copy of a target that arrives after its entry was erased registers and
  attaches again; Converse, not the Charm++ layer, catches its use. This
  includes the first and only copy when the owner destroys soon after
  sending it: the detach is expedited and the target's message is not, so the
  origin can reply with zero counts before the target arrives.

## Statistics

`CHARM_PERSISTENT_STATS`, read once at start-up into the constant `g_stats`,
turns on recording into the PE's `PersistentPe::stats` (`CkPersistentStats`,
`ckpersistent-impl.h`: count, minimum, mean and maximum per quantity), and
`CkPersistentExit` prints one line, `[PERSISTENT-STATS <pe>]`, on each PE
that recorded anything. Every site that records checks `g_stats` once; none
is on the path of a transfer through an `Attached` entry.

| quantity, per | recorded | the check |
|---|---|---|
| origin objects updated, per owner arrival | in `sendUpdates`: the size of `acksWaiting` | `sendUpdates` |
| acknowledgement wait, per owner arrival | `CkPersistentArrived` keeps its `CkWallTimer` in the record (`arrivedAt`); `handleUpdateAck`, removing the last of `acksWaiting`, records now less it | `CkPersistentArrived`, `handleUpdateAck` |
| re-attach, per origin entry and access update | `CkPersistentArrived` puts the owner's `CkWallTimer` in each `OpUpdate` (`CtlHdr::t`); `handleUpdate` keeps it and the update's arrival in each entry that takes the new access (`statArrived`, `statUpdated`); `prepare`, attaching an `Unattached` entry, records now less each, and clears them | `handleUpdate`, per entry; `prepare`'s `Unattached` case, which a transfer reaches only through an entry that is not `Attached` |
| `CkRegion::alloc` regions whose contents did not travel, counter destroys that waited for `.local` transfers | `CkPersistentMigrationCounts` (`contentsSkipped`, `localHeld`), counted in every build | none |

- The re-attach from the owner's arrival compares the `CkWallTimer` of two
  processes. Reconverse sets each process's start (`Cmi_startPoint`, a
  `std::chrono::steady_clock` time point) right after a barrier at
  start-up, so the two differ by the barrier's exit skew and the clocks'
  drift since; the figure from the update's arrival is read on one PE. An
  entry records no re-attach when its origin migrates between the update
  and its next transfer.
- Unset, the cost is a load of the constant and a predictable branch at each
  site in the table; `CtlHdr` carries the 8-byte time in every build.
- `region_migrate -measure` resets every PE's statistics and counts, migrates
  one owner at every M-th round's step (`AtSync`), gathers them, and checks
  one acknowledgement wait per migration.

### Measurements

The measurements of milestone 2 (Anvil, 2026-12-07, owner migration at any
time: the closes' wait, staged transfers) belong to milestone 2b and are kept
with that branch. For this milestone, `region_migrate +p4 -measure -migs 6
-every 3 +balancer RotateLB +LBSyncResume` on a laptop (one process, 4 PEs,
three origin objects) gave an acknowledgement wait of 8-23 us (mean 12) and a
re-attach of 14-63 us from the owner's arrival; a round with a step took about
70 us against 5 us for a round without. Cluster runs (Anvil, Delta) have not
been made.

`putcost` measures `CkPut` against `CmiPut` per put; the layer's data path is
the same as milestone 2's, which measured about 2 ns per put within a process
and under 13 ns between processes on Anvil.

## What remains

- **Migration at any time** for direct targets (milestone 2b, branch
  `persistent-m2b`): the owner
  closes its origins before an asynchronous migration. `+region_messages`
  (Message mode) covers host regions of array elements for a whole run.
- **Converse's detach reply as an urgent message** (item (b)):
  `sendDetachReply` (reconverse `conv-region-attach.cpp`) uses a non-urgent
  `CmiSyncNodeSendAndFree`, while design 10.2 sends teardown messages urgent.
  A reconverse change.

## Where in the source

- `src/ck-core/ckpersistent.h`: the API; `CkMem` and `CkPutOpts` (shared with
  `CkChannel`, `ckdevicechannel.h` includes it); the runtime hooks.
- `src/ck-core/ckpersistent-impl.h`: `CkTargetKey`, `CkTargetCount`,
  `CkTargetCache`, `CkCounterImpl`, `CkRegionImpl`, `CkOriginRec`,
  `CkPersistentObj`; for tests, `CkPersistentMigrationCounts` (per-PE counts
  of records moved, access updates handled and acknowledged, arrivals held
  for acknowledgements, counter destroys that waited for `.local`
  completions, `CkRegion::alloc` regions whose contents a migration did
  not carry, and destroys whose detaches waited for acknowledgements;
  `CkPersistentMigrationCountsHere`), `CkTargetStateForTest`, and
  `CkPersistentStats` (`CkPersistentStatsHere`, Statistics).
- `src/ck-core/ckpersistent.C`: everything above, in sections: object ids,
  per-PE state, records, control messages, owner teardown, origin detach and
  access update, counters, checks, origin first use, origin calls, the
  handles (with their pup at a migration and `reopen`), runtime hooks (the
  step check, `ownerNotQuiet`, `stepHoldCause`, `packOwner`, `sendUpdates`,
  the acknowledgements, the count requests (`requestCounts`, `sendToAsked`,
  `handleCountReply`, `countsIn`, `CkPersistentMigrationDropped`), the step
  holds (`raiseStepHold`, `stepHoldRecheck`, `stepHoldPoll`),
  `pupOwnerSection`, `CkPersistentArrived`), and
  the statistics' output (`CkPersistentExit`).
- `src/ck-core/cklocrec.h`: `CkLocRec::persistent`; the held arrival
  (`arrivalReportHeld`, `heldLedgerSrcPe`, `heldLedgerStep`,
  `reportHeldArrival`, `takeHeldArrival`, `CkHeldArrival`).
- `src/ck-core/cklocation.C`: `CkPersistentScope` around `callMethod`,
  `resumeFromSync` and the element's pup at arrival;
  `CkPersistentResumeFromSync` in `ckResumeFromSync` (Q36);
  `CkPersistentPupElement` in `pupElementsFor`; `CkLocMgr::migratesAtSyncStep`,
  `CkPersistentBeforeMigrate` and `CkPersistentPack` in `emigrate` (and
  `CkPersistentMigrationDropped` where CMK_GPU drops the move), which sets
  the migration message's `persistentArrival` (`cklocation.h`);
  `CkPersistentArrived` in `immigrate` and `processAfterActiveRgetsCompleted`,
  before `ckJustMigrated` (`persistentArrived`), and the held arrival's
  report (`CkLocRec::reportHeldArrival`, `CkHeldArrival::report`, also in
  `~CkLocRec`); the blocking join (`CkMigratable::lbJoinWaited`,
  `ckmigratable.h`);
  `CkPersistentRecGone` in `~CkLocRec`; the migration hold that `CkChannel`,
  the step holds and the post API use (`noteMigrationHold`, `noteMigrationRelease`,
  `MigrateResumeMsg`, counted for quiescence detection); `CkLocMgr::homeNoteDeath`, which calls
  `CkArray::abortDeletedHeld` (`ckarray.C`) for the messages held for an id
  the home now knows dead.
- `src/ck-ldb`: synchronized resume by default (`LBManager.h`: `syncResumeStep`,
  `takeSyncResume`, `syncResumeSteps`; `LBManager.C`: `+LBNoSyncResume`;
  `CentralLB.C`, `TreeLB.C`, `DistBaseLB.C`, `HybridBaseLB.C`).
- `src/ck-core/envelope.h`: the `isExpedited` attribute bit.
- `src/ck-core/ckarray.ci`, `ckarray.h`, `ckarray.C`:
  `ArrayElement::ckPersistentControl`, the expedited option recorded in
  `msg_prepareSend` and restored in `CkArray::sendToPe`, `CkArrayElementConstructing`,
  `ArrayElement::ckPersistentData` (Message mode),
  `CkArrayGoneHere`, `CkPersistentElementDeleted` in `ckDestroy`,
  `CkPersistentElementDestroyed` in `~ArrayElement`, a `CkPersistentScope`
  around each element's `ckDestroy` in `CkArray::ckDestroy` and
  `CkPersistentArrayGone` after them; the policy `CkArray_IfNotThere_abortdeleted`
  (`charm.h`; `holdsIfNotThere`, `handleUnknownByID`, `handleUnknown`,
  `abortDeleted`), with `CkLocMgr::homeKnowsDeleted` and `homeDeadIds`
  (`cklocation.h`, `cklocation.C`) and `CkRegisterIfDeleted` (`register.C`).
- `src/ck-core/init.C`: `CkPersistentInit` at start-up, `CkPersistentRegister`
  after the built-in modules are registered, `CkPersistentExit` in the exit
  sequence. `src/ck-core/ck.C`: `_ckRecordReplay` and a `CkPersistentScope`
  in `_ckDestroyLaterHandler`.
- `cmake/reconverse/CMakeLists.txt`: `RECONVERSE_ERROR_CHECKING` follows
  Charm++'s `CMK_ERROR_CHECKING`, so Converse's checks are on exactly in
  Charm++'s error-checking builds.
- `tests/charm++/persistent`: `region_basic`, `region_teardown`,
  `region_sdag`, `region_qd`, `region_errors` (with the deletion aborts),
  `region_ckpt`, `region_bound`, `region_arraygone` (arrays destroyed whole),
  `region_migrate` (migrations at steps, with `-measure`), `region_contents`,
  `region_holds` (step holds), `region_pairs` (a counter's destroy after its
  regions' once the owner migrated with no origin record of the pair left;
  `mixed_origins`: a record left for the region and another counter;
  `-device`: the region is a device region, under the mock device),
  `region_async` (Message mode; `make test-messages` runs every line again
  under `+region_messages`).
  `benchmarks/charm++/persistent`: `putcost`.
