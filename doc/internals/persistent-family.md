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

What exists today (milestone 1 of phase 4): owners that are array elements,
groups, nodegroups or chares; origins that are array elements, group branches
or chares, in the owner's process or in another; teardown by `destroy`, by
the owner's deletion and by an origin element's deletion. An array element
that owns live regions or counters, or holds an attachment, does not migrate:
`CkLocMgr::emigrate` aborts (the migration abort, below). The section "What
milestone 2 must add" lists what the migration of owners and origins needs.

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
`thisProxy`; the proxy that `ckNew` returns names a virtual chare id, which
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
  the messages of deleted origins (below).

A record keeps the PE whose tables hold it (`pe`, set in `newRecord`). The
incarnation, `self.inc`, is `(PE << 40) | n` with n from the PE's counter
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

A target (272 bytes on a 64-bit build; it packs to 264) is made by
`CkRegion::makeTarget` or `CkCounter::target`: `CmiTargetMake` fills `conv`; the value also carries the owner's id with its
incarnation, the origin's id, the region id (`kNone` for a counter-only
target), the piece, the counter id (`kNone` for an uncounted target), the
owner's `epoch` (0 in milestone 1), flags (`SimpleForm`,
`RestoredFromCheckpoint`) and an issue number. `addOrigin` records the target
in the owner's `origins` set (`CkOriginRec`: origin, region, piece, counter)
and stamps it with the record's next issue number (`nextIssue`); making the
same target again for the same origin updates the stamp. The issue number
lets the owner tell a deleted element's notice about older targets from a
newer target made since for an element re-inserted at the same index.

## Targets on the origin's side

An origin record keeps one entry per target key in `used`
(`CkTargetCache`); the copies of a target in the object share it. The key
(`CkTargetKey`) is the owner's incarnation, kind, manager and id, and the
region, piece and counter. An entry holds the `CmiTarget`, its state
(`Unattached`, `Attached`, `Destroyed`; `Staging` is for milestone 2), the
`CmiAttachment` once attached, `countIt`, the counts of transfers since the
last report (`issued`, and `staged` for milestone 2), for an array owner
this PE's load-balancing manager (`lbmgr`, for the load-balancer edge), the
largest issue number among the copies registered, and `refs`, the number of
copies whose `cache` points to it.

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
it (`CmiAttachTarget`) or aborts for a `Destroyed` entry; then the
load-balancer edge (below). `put` and `get` call `CmiPut` or `CmiGet`;
`CkSignal` makes the same PE check, checks for a counter and calls
`CmiSignal`. After a put or signal, `issued` grows by `countIt`: 1 when
Converse counts the target's transfers (it has a counter, or its owner is in
another process), else 0.

Source completion: `.local(&c)` passes the counter's `CmiCounter` as
Converse's `local`. Such a use is not an origin record of the counter, so
nothing holds the counter's destroy for it: `destroy`, a move assignment over
the handle, and `~CkCounter` (also from the deletion of the object that holds
it) reach `CmiCounterDestroy` at once, and a completion that comes later
writes to the freed Converse counter. The header and the manual require
that such a counter not be destroyed until every transfer naming it has
completed (its action has run, or its value shows the completions).
`.done(cb)` takes a counter of 1 from the PE's pool
(`DoneSlot`, `CMI_COUNTER_AUTO_REARM`), whose action sends `cb` and returns
the slot to the pool. Each `.done` transfer in flight holds one of the PE's
Converse counters (at most 65,536, `+counter_table`), and the pool never
frees its slots, so it keeps the peak; past the limit `CmiCounterCreate`
aborts. The manual points to `.local` for many transfers.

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

Otherwise, and always for a counter with a priority, `CkCallback::send`
queues it. A nodegroup's action with a priority is queued for the node and
may run on another PE of it, where `rearm` aborts. A callback of an inline
kind (`isendArray`, `isendGroup`, `isendNodeGroup`, `isendChare`: made with
`forceInline`, or to an `[inline]` entry method) given a priority goes
through `CkCallback::send`, which delivers it inline for an object on this
PE, so the priority has no effect there.

A queued action counts as started when it is queued: `round` is incremented
before the message is sent, so `rearm`'s check (`round < armed`) and
Converse's accept a re-arm from then on, and the state check at the top of
`ckCounterFired` is the only place a destroy drops a round. A destroy that
starts while the action's message is queued does not cancel it; the action
can run after the destroy's callback.

`rearm` aborts for an `AutoRearm` counter, and, for a counter with an action,
when `round < armed` (the current round's action has not started); it then
increments `armed` and calls `CmiCounterRearm`.

## Control messages

| op | from, to | transport | payload |
|---|---|---|---|
| `OpDetach` | owner's PE to each origin object of the destroyed region or counter | array element: an expedited array message to `ArrayElement::ckPersistentControl`, routed by the location manager; group branch or chare: an urgent Converse message to its PE | `CtlHdr` (token, owner PE) and the `CkTargetKey`s of the targets made for that object |
| `OpDetachReply` | origin object's PE to the owner's PE | urgent Converse | `CtlHdr` (token, origin id) and a `CkTargetCount` per key |
| `OpOriginGone` | a deleted origin element's PE to each owner's PE | urgent Converse | `CtlHdr` (owner incarnation, origin id) and a `CkTargetCount` per target |
| `OpRelease` | the PE where a `CkRegion` or `CkCounter` handle was destroyed, to the owner's PE | urgent Converse | the record's address |
| `OpDestroy` | another PE of a nodegroup's node, to the owner's PE | urgent Converse | the record's address and the packed callback |

`sendToObject` sends no detach to an element of an array that is destroyed
on the sending PE, or being destroyed there (`CkArrayGoneHere`, `ckarray.C`:
the group-table entry is ready and empty, or `CkArray::ckDestroy` is
deleting the elements). Such an array is destroyed on every PE, and on a PE
where it is already gone the message would wait in the group table for a
branch that never comes, holding quiescence. The element's deletion notice
answers the destroy instead (for a target it registered). This covers an
array destroyed whole (`CProxy_CkArray(id).ckDestroy()`) while its elements
own regions written by each other: each element's `~CkRegion` starts a
destroy whose detaches go to elements of the same array.

The array can also be destroyed on the receiving PE after the sending PE's
check: an owner outside the array destroys while the array is being
destroyed whole, before its own PE has destroyed the array. So
`_processArrayEltMsg` (`ck.C`), where a message for an element not on the PE
falls back to the array manager, drops a message whose entry is
`ArrayElement::ckPersistentControl` when the PE has no manager for the array
and `CkArrayGoneHere` holds, and counts it processed, as a delivery is
counted. Other messages to a destroyed array are buffered in the group table
as before.

Converse messages carry one handler, `ctlHandler`, registered in
`CkPersistentInit`. It handles replies, notices, releases and nodegroup
destroys on the owner's PE, and dispatches a detach to the record of the
group branch or chare it names (`recordOfOther`). `ckPersistentControl`
dispatches a detach to the element's record. A `CkTargetCount` carries the
key, the transfers since the last report (`issued`, `staged`) and the largest
issue number among the copies the origin registered.

The owner side sends replies and notices to a PE, `conv.ownerPe` of the
target or the owner PE named in the detach. This is correct only because an
owner with live regions or counters, or a destroy pending, does not migrate
in milestone 1.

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
   returns the objects, each with the largest issue number sent to it. It
   scans every origin record of the owner, and the sends, like the replies
   in step 5, are handled one after another on the owner's PE: a destroy
   with K origin objects costs O(K) there, and an owner destroying R regions
   scans its records R times.
3. `startTeardown` stores a `Teardown` in the PE's `teardowns` map under the
   token (region or counter, owner record, and `waiting`: origin object to
   issue number) and the token in the owner record. With no origin it goes on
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
5. At the owner, `handleReply` finds the teardown by token; `answered`
   removes the origin from `waiting`. `applyCounts` adds the reported counts
   to the counter's `expected` or the region's `expectedUncounted` (nothing
   waits on them in milestone 1). With `waiting` empty, `finishTeardown`
   calls `regionDetached` (`CmiRegionDestroy`, and `CmiCounterDestroy` for
   its own counter) or `counterDetached` (`CmiCounterDestroy`).
6. Converse's done callback (`regionConvDone`, once for each Converse object
   pending, or `counterConvDone`) marks the record `Destroyed`, removes it
   from the owner record, sends the callback, frees the record if its handle
   is gone (`handleGone`), and counts one processed.

Converse's counter destroy completes after the regions paired with the
counter in `CmiTargetMake` are destroyed, which gives the rule that a
counter's destroy completes after its regions'; until then the counter's
destroy also holds its quiescence count. A reply that answers no
waiting teardown (a deleted origin's notice answered it first, or an element
re-inserted at the same index answered a detach buffered for its index) is
dropped.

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

**An origin element.** `ArrayElement::ckDestroy` calls
`CkPersistentElementDeleted` before the element is deleted (not at a
migration). It groups the element's entries that are not `Destroyed` by
Converse registration: owner incarnation and region id, or counter id for a
counter-only target. For each group it ends the entries (`endEntry`) and
sends one `OpOriginGone` to the owner's PE with their counts: at once if the
element attached none of them, otherwise from `goneDone`, the done callback
of a `CmiDetachTargets` of that group's attachments. One notice per
registration means a notice never waits for the detach of another region,
which other objects of the process may still hold.

At the owner, `handleOriginGone` finds the owner record by incarnation in
`byInc` (none: the owner is gone, and the notice is dropped). It removes the
origin records the notice covers, unless a newer target was made for that
index since (its issue number is larger than the one reported), applies the
counts, and answers each waiting teardown of a region or counter the notice
names, if the notice's issue number covers the one the teardown waits for.

A detach sent to an element that is deleted meanwhile stays buffered at the
element's home PE, the location manager's default for a message to a missing
element; the notice has answered for it. A target made for an element but not
registered there before its deletion (still on its way, or never sent) is
covered by no notice: the owner's destroy waits for that element forever, and
`teardownWatch` reports it. A group branch or chare sends no notice: its
record stays in the PE's table after the object is deleted, as long as it
holds entries, and a detach for it is dispatched by id (`recordOfOther`),
finds the record and is answered as if the object were alive.

## Migration and checkpoints in milestone 1

`CkPersistentBeforeMigrate` runs in `CkLocMgr::emigrate` before and after
`ckAboutToMigrate`: it aborts if any record of the element has a live region
or counter or holds an attachment (the migration abort). Every migration
reaches `emigrate` through `CkLocRec::migrateMe`: one the application asks
for, one a balancer orders (`recvMigrate`), one buffered in `nextPe` until the
element is ready (`checkBufferedMigration`), and under `+LBAsync` a posted
migration (`takeDeferredMove`, from `_lbDeferredMoveHandler` or
`CkTakePostedLBMoves`); a migration deferred for device-channel work calls
`emigrate` again. An origin with no
attachment migrates, and `CkPersistentPupElement`, called by
`pupElementsFor` before the element's own pup at a migration (when packing,
only for an element with a record; the caller packs a 0 otherwise), carries its
`Unattached` entries, so that its deletion at the new PE still notifies
their owners, and its `Destroyed` entries that a copy refers to, so that
a use of that copy still aborts. `countIt` is not carried: the new PE
computes it from its own node, as `CkTargetRegister` does. The copies in the
element's state unpack in a scope and register against the carried entries.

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

## Quiescence detection

| event | created | processed |
|---|---|---|
| a Converse control message (`sendConverse`) | 1 at the send | 1 in `ctlHandler` |
| a detach to an array element | Charm++'s own count of the array message | the same; a message buffered for a deleted element, or dropped on a PE where its array is destroyed (`_processArrayEltMsg`), counts as processed |
| a destroy | 1 in `regionStartDestroy` or `counterStartDestroy` | 1 in its Converse done callback (for a region with its own counter, after both) |
| an origin's detach callback pending (`handleDetach` with attachments) | 1 | 1 in `detachDone` |
| a deleted origin's notice pending (`goneDone`) | not counted: a destroy waiting for it holds its own count | |
| transfers and rounds | by Converse through `CmiRegionSetQdHook(qdHook)`, installed in `CkPersistentInit` before any contribution | the same |
| a round's action message | Charm++'s own accounting of the send, inline or queued | the same |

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
- A destroy waiting more than 10 seconds is reported in error-checking builds
  (`teardownWatch`); Converse reports its own waits after 30 seconds in every
  build.
- A registered copy of a target used on another PE than its origin's (in a
  CkLoop or OpenMP helper) aborts in error-checking builds
  (`checkOriginPe`). Production builds do not check; such a use can attach
  twice, leaking a handle whose process notice never goes, so the owner's
  destroy waits forever.
- `CkRegion::reopen` aborts.
- Device memory aborts in `newRegion`.
- A copy of a target that arrives after its entry was erased registers and
  attaches again; Converse, not the Charm++ layer, catches its use. This
  includes the first and only copy when the owner destroys soon after
  sending it: the detach is expedited and the target's message is not, so the
  origin can reply with zero counts before the target arrives. It also
  includes a copy that reaches an element re-inserted at the same index after
  the old element's notice erased the owner's record: the new element
  registers it by index, and if it attaches, the owner's next destroy sends it
  no detach, so Converse's destroy waits for that element's process until the
  element is deleted.

## What milestone 2 must add

- **Pack the incarnation and the next ids with the owner.** Target keys hold
  the owner's incarnation and its region and counter ids. An owner that
  migrates must carry `self.inc`, `nextRegionId`, `nextCounterId`,
  `nextIssue` and `epoch` (incremented at each migration), its regions'
  and counters' records and its `origins` set, and enter the record in the
  new PE's `byInc` under the same incarnation.
- **Waits on landed counts.** `applyCounts` accumulates what the origins
  report (`expected`, `expectedUncounted`, `stagedExpected`), but nothing
  waits on it: in milestone 1 no origin holding an attachment migrates, so
  Converse's destroy, which waits for the notices of the processes it knows,
  covers every transfer. Once origins migrate, a transfer made from a process
  the origin has left can be reported by the origin's reply before that
  process's registration reaches the owner. The destroy must then wait until
  the counter's landed count (less the contributions staged at the owner)
  reaches `expected`, the region's landed uncounted puts reach
  `expectedUncounted`, and the staged messages applied reach
  `stagedExpected`, using Converse's `CmiCounterLanded` and
  `CmiRegionLandedUncounted` (reconverse, planned before milestone 2).
- **Route the origin's notice and the detach reply to the owner object.**
  `OpOriginGone` and `OpDetachReply` go to a PE (the target's `ownerPe`, the
  detach's `ownerPe`) and find the owner record there by incarnation or
  token. Once owners migrate, they must be sent to the owner object (an array
  message through the location manager, as the detach is), or the owner's
  migration must wait for them.
- **Hold the destroy of a counter named in `.local`.** In milestone 1 the
  header and the manual forbid destroying such a counter before its
  transfers complete (see Targets on the origin's side). Milestone 2 holds
  its Converse destroy until the transfers that name it have completed,
  using the landed counts of reconverse#361.
- Also: the `Staging` state and the `staged` counts (puts made while the
  owner migrates), `CkRegion::reopen`, entries attached at departure
  detached and packed, the migration hold, expedited messages kept
  expedited when the location manager forwards them, and the removal of
  the migration abort.

## Where in the source

- `src/ck-core/ckpersistent.h`: the API; `CkMem` and `CkPutOpts` (shared with
  `CkChannel`, `ckdevicechannel.h` includes it); the runtime hooks.
- `src/ck-core/ckpersistent-impl.h`: `CkTargetKey`, `CkTargetCount`,
  `CkTargetCache`, `CkCounterImpl`, `CkRegionImpl`, `CkOriginRec`,
  `CkPersistentObj`.
- `src/ck-core/ckpersistent.C`: everything above, in sections: object ids,
  per-PE state, records, control messages, owner teardown, origin detach,
  counters, checks, origin first use, origin calls, the handles, runtime
  hooks.
- `src/ck-core/cklocrec.h`: `CkLocRec::persistent`.
- `src/ck-core/cklocation.C`: `CkPersistentScope` around `callMethod`,
  `resumeFromSync` and the element's pup at arrival;
  `CkPersistentPupElement` in `pupElementsFor`; `CkPersistentBeforeMigrate`
  in `emigrate`; `CkPersistentRecGone` in `~CkLocRec`.
- `src/ck-core/ckarray.ci`, `ckarray.h`, `ckarray.C`:
  `ArrayElement::ckPersistentControl`, `CkArrayElementConstructing`,
  `CkArrayGoneHere`, `CkPersistentElementDeleted` in `ckDestroy`,
  `CkPersistentElementDestroyed` in `~ArrayElement`, a `CkPersistentScope`
  around each element's `ckDestroy` in `CkArray::ckDestroy`.
- `src/ck-core/init.C`: `CkPersistentInit` at start-up, `CkPersistentExit`
  in the exit sequence. `src/ck-core/ck.C`: `_ckRecordReplay`, a
  `CkPersistentScope` in `_ckDestroyLaterHandler`, and the drop of a detach
  for an array destroyed on the receiving PE in `_processArrayEltMsg`.
- `cmake/reconverse/CMakeLists.txt`: `RECONVERSE_ERROR_CHECKING` follows
  Charm++'s `CMK_ERROR_CHECKING`, so Converse's checks are on exactly in
  Charm++'s error-checking builds.
- `tests/charm++/persistent`: `region_basic`, `region_teardown`,
  `region_sdag`, `region_qd`, `region_errors`, `region_gone`, `region_ckpt`,
  `region_bound`, `region_arraygone`.
