# Object ids and element location

Every chare array element has a 64-bit id, `ck::ObjID` (`src/ck-core/objid.h`).
The runtime keys message delivery, the location tables and checkpoints on it.
An id names the element's array (the collection number) and the element within
the array (the payload); it does not name a PE. The home PE of an element, which
holds the authoritative record of where the element is, is computed from the id
or from the index, so ids survive migration, checkpoint and restart with a
different number of processes.

This chapter describes the standard layout and the location machinery of the
`recharm` line after the 64-bit redesign (charm #3994). The wide layout, which
adds a second id layout for programs with very many arrays, is PR 1d (#4050) and
is described in its own section below. Reasons, alternatives and measurements
are in `doc/objid64-design.md`, `doc/objid64-analysis.md` and
`doc/objid64-perf.md`.

Terminology: a *process* is an OS process, what Converse calls a node and counts
with `CkNumNodes()`; a *PE* is a worker thread, counted by `CkNumPes()`.

## 1. The id

    bit   63 62 61 | 60                      49 | 48                          0
         +---------+----------------------------+------------------------------+
         |  0 0 0  |   COLLECTION   (C = 12)    |      PAYLOAD   (64-3-C = 49) |  standard layout
         +---------+----------------------------+------------------------------+

    bit   63 62 61 | 60                      37 | 36            0
         +---------+----------------------------+----------------+
         |  0 0 1  |   COLLECTION   (24)        |  PAYLOAD (37)  |  wide layout (PR 1d)
         +---------+----------------------------+----------------+

    PAYLOAD of an array with bounds (packed kind, either layout):
         +----------------------------------------------------------------------+
         |              the element's index, packed into the field              |
         +----------------------------------------------------------------------+

    PAYLOAD of an array without bounds (hashed kind, standard layout only):
         +-----------------------+----------------------------------------------+
         |   HOME KEY (H bits)   |        UNIQUE NUMBER (49 - H bits)           |
         +-----------------------+----------------------------------------------+

    Singleton chare (section 8):
    bit   63 62 61 | 60                      33 | 32            0
         +---------+----------------------------+----------------+
         |  0 1 0  |   HOME KEY (28)            |  SERIAL (33)   |
         +---------+----------------------------+----------------+

**Tag.** Three bits name the layout: `000` standard, `001` wide, `010` a
singleton chare. The other five values are reserved.

**Collection.** The number of the chare array. PE 0 assigns it in
`CkCreateArray` from a counter, densely and never reused: standard numbers run
from 1 to 2^C - 1, and C is `CMK_OBJID_COLLECTION_BITS` (default 12, a build
flag). The counters are plain statics, so `CkCreateArray` aborts on any other
PE, in every build: another process's counters would hand out numbers PE 0
also hands out, and another PE of PE 0's process would update them without
synchronization. A creation from another PE goes to PE 0 as an asynchronous
request (the `CkCallback` form of `ckNew`). Before the redesign this field
held the array's `CkGroupID`, which counted every group in the program; now it
counts arrays. An array bound to another with `bindTo` has its own number but
shares the other array's location manager and layout. `bindTo` records that
layout in the options (`boundWideCollection`) on the PE that calls it, where
the other array's branch exists, and `CkCreateArray` on PE 0 takes it from
there: PE 0 may not have built the location manager yet when an asynchronous
creation request arrives (#4174). Only a location manager set directly with
`setLocationManager` is read from its branch on PE 0.

The elements of one index in all the arrays bound together share one location
record and migrate in one message. `CkLocMgr::pupElementsFor` writes, for a
migration, the number of elements and then each element's array id and chare
type before the element data; the receiving PE creates each element in the
array named by its id, and `CkLocMgr::immigrate` holds the message until every
named array has a manager there (`hasManagersFor`). The order of the
`managers` map is not used: it differs between PEs when bound arrays are
created from several PEs at once, as AMPI's communicators are. Checkpoints use
the same layout after a marker (see section 5).

**Payload.** What the payload means is decided per array, by its `CkLocMgr`,
from whether the array has bounds:

- *Packed kind.* An array whose bounds fit in the payload stores the element's
  index itself, packed by `FixedArrayIndexCompressor` (`ckarrayindex.h`). Every
  `CkArrayOptions` constructor that takes a size sets the bounds to that size, so
  almost every array is packed kind. A 3D array of 65,536^3 elements needs 48
  bits.
- *Hashed kind.* An array without usable bounds (an empty `CkArrayOptions`, or
  bounds wider than the payload) mints a payload per element at insertion: a home
  key, which is a hash of the index, followed by a number that is unique within
  the array. The key width H is `ceil(log2(processes * F))`, at most 24, where F
  is the expand factor (`+objid_expand`, default 8); it is computed at the first
  launch, stored in the checkpoint and reused by every restart, because keys are
  embedded in live ids. F is headroom for shrink/expand: a restart can grow to F
  times the launch-time process count and every process still owns home keys.

`ObjID` itself has no kind bit. The accessors are `getCollectionNumber()`,
`getElementID()` (the payload, which the location tables key on) and
`getID()` (the whole word; two ids name the same element iff they are equal).

## 2. The home of an element

The home PE holds the directory entry for an element: where it currently is.
One function computes it from either the index or the id, and both routes give
the same answer by construction:

- Packed kind: `homePe(index)` of the array's map, exactly as before the
  redesign; from an id, decompress first.
- Hashed kind: the home process is `key % CkNumNodes()`, and the PE within that
  process is `CkNodeFirst(process) + (key / CkNumNodes()) % CkNodeSize(process)`,
  so that a process's homes are spread over its PEs. The map's `homePe` is not
  consulted for hashed-kind arrays; its `procNum` still decides where elements
  are placed. The key is `ck::indexHashKey(index)`, a splitmix64 mix of the
  index words, a pure function of the index so every PE and every restart agrees.

No PE number is stored anywhere in an id, which is what makes G2 of the design
hold: a home is always defined under the current process count. If a restart has
more than 2^H processes, homes still exist (the modulo is always defined); only
the directory spread is limited to 2^H processes, and the runtime prints a
warning.

## 3. Location tables and delivery

The record table and the buffered messages are per PE; the location table, the
index table and the retired ids are per process since objid PR 3, shared by all
PEs of the process without a lock on the lookup path. The shared tables are the
chapter [process-location-cache.md](process-location-cache.md); this section
gives the protocol they serve.

| table | key | value | owner |
|---|---|---|---|
| `CkLocMgr::hash` | id | `CkLocRec*` (index, LB handle, timing) | the PE that holds the element |
| `ck::objid::LocTable` (`locTable()`) | full id | {pe, epoch, waiter bits} | every process that has heard where the element is; authoritative at the home |
| `ck::objid::IndexTable` (`indexTable()`) | (collection, index) | full id | hashed kind only: the process that created or holds the element, and the home's |
| `ck::objid::RetiredIds` (`retiredIds()`) | full id | index | hashed kind only: ids that no longer name a live element: an id this process rebound to a newer one, and, at the home, every dead element's id; any PE re-addresses messages sent to such an id |
| `CkArray::bufferedIDMsgs` and siblings | id or index | messages waiting for a location | the sending PE |

Delivery by id: a message carries the element id. The sender looks the id up in
its process's location table; a hit sends the message to that PE, a miss sends
it to the home. A PE that receives a message for an element it no longer holds forwards it
along its own cache entry, and the forwarded delivery teaches the original
sender the current location (the sender-repair rule), so a stale cache costs one
extra hop once. Delivery never needs the index on the sender's PE; the index
travels in the message only for insertion and demand creation.

Delivery by index (a proxy indexed by `CkArrayIndex`): packed kind compresses
the index to the id locally and proceeds as above. Hashed kind needs the id of an
element its process has never heard of, so it buffers the message and asks the
home (`requestLocation(index)`); the home answers with the id and location from
its index table, and the sender's process records both.

Migration: the element's record moves with it; the new PE registers the location
at the home (an epoch counter orders updates from the same element, so a late
message from an earlier migration cannot overwrite a newer location). The load
balancer's global update path (`CMK_GLOBAL_LOCATION_UPDATE`, off in every build)
finds the location manager from the migration record's object-manager id, which
is the manager's group id, and the element from the id's payload.

Load balancer ids: elements register with the balancer, and its communication
records name them, by `CkLocMgr::lbObjID`: the element id, or the full id with
the collection bits (`makeID`) under `CMK_GLOBAL_LOCATION_UPDATE`. It is defined
in `cklocation.C` because user code is compiled without that macro.

Deletion: the home drops the directory entry but keeps the index-to-id binding
and records the dead id in `retiredIds` (`CkLocMgr::noteDead`, from `reclaim` when
the element died on the home and from `reclaimRemote` otherwise); a message that
still reaches a PE by id for a deleted element is handed to the home, which
recovers the index from that table, in constant time, and holds the message by
index until an element of that index exists again (or creates one, if the message
asks for demand creation).

A message whose policy for a missing element (`CkArray_IfNotThere`, in the
envelope) is `CkArray_IfNotThere_abortdeleted` aborts instead at the home, when
the home knows the element it names was deleted and knows of no later element of
its index (`CkLocMgr::homeKnowsDeleted`): no location for the id here or in the
process's table, and the id either in `homeDeadIds` (the ids whose death notice
the home has processed and of which it has recorded no life since; never pruned)
or, for the hashed kind, retired. Any other PE forwards such a message to the
home, without re-addressing it to a newer id of the index (`CkArray::
handleUnknownByID`, `handleUnknown`), and a PE where the element is in transit or
bound to a live sibling holds it as `buffer` does; so does a sender that has no id
for the index (hashed kind). Before aborting, `CkArray::abortDeleted` calls the
entry method's `CkRegisterIfDeleted` function, which may abort with its own
message; when that function returns, the message is dropped instead (the
persistent family's message-mode data, `ArrayElement::ckPersistentData`). The home cannot tell a deleted element from one being inserted
elsewhere, whose location has not reached it yet, after an earlier element of
the index died: such a message aborts too. Deaths during the destruction of the
whole array are not reported to the homes (`duringDestruction`), and messages to
the destroyed array are dropped where it is gone. The persistent family sends its
detaches and access updates to origin elements with this policy
(persistent-family.md, Deletion). The other processes keep the dead element's location,
and one of them may be told to create it again. A demand creation the home
approved (`CkArray::demandCreateElement`) is created on the requesting PE without
looking at that entry: the home grants it only when its table has no location
for the id, and bound arrays share the id, so no sibling is alive.
`CkArray::insertElement` forwards an explicit insertion to the PE the entry names,
and the inserting proxy (`CkArray::findInitialHostPe`) places an insertion there,
only when the location manager serves bound arrays
(`CkLocMgr::servesBoundArrays`), where the entry is a live sibling's; when every
sibling has died the entry is stale and the insertion is misplaced (#4031).
Otherwise the entry may be a dead element's and is not consulted: an insertion
with a PE goes to that PE, one without goes to the map's PE.

Re-creation under a new id: an element inserted without a PE argument lands on
the map's PE, which for the hashed kind is not its home, so a deleted index
re-created on a PE that never saw it gets a fresh unique number. PEs that cached
the old id keep sending to it. Any PE that rebinds an index to a different id
records the old id in `retiredIds` too; a PE that recovers an index from the
table and finds it bound to a newer id re-addresses the message to that id
(`CkArray::handleUnknownByID`), and the home also sends the original sender the
new binding by index. Messages a PE held under the old id while it asked the home
are re-addressed by that PE when the answer, by index, names the new id
(`CkArray::releaseRetiredMsgs`). The table grows like the index-to-id table and
is never pruned.

## 4. Unique numbers for the hashed kind

Each process holds a tranche of unique numbers per hashed-kind array, so local
insertion mints an id synchronously. The initial tranche is half of the unique
space divided by the launch-time process count; the other half is the pool of an
allocator on PE 0, which hands out refills on request and serves every process
after a restart, when the launch-time shares are already spent. An insertion that
finds its tranche empty is deferred: the message is re-sent once the refill
arrives. `+objid_tranche_log2` caps the tranche size (used by tests to force
refills).

## 5. Checkpoint and restart

The checkpoint stores, before the array data, a marker and the per-run layout:
H, the unique width, F, the tranche cap and the launch-time process count. A
checkpoint from before the redesign has no marker and is refused at the marker.
(PR 1d adds C and the wide width to the record, so that a build with another C
refuses the checkpoint with a message naming `CMK_OBJID_COLLECTION_BITS`;
before that, such a restore is not detected.) Element ids are restored
unchanged, including under a different process count. Directories are rebuilt
from the restored elements, not restored: each element registers at its home,
which the new process count defines. With PR 1d, each `CkLocMgr` and `CkArray`
pups its collection number and kind, and PE 0 moves its counters past every
restored number before any new array is created.

The array data of a checkpoint is written per location record in the
migration layout (section 1), after the marker -2, which is not a chare type.
The order of the `managers` map differs between the writing PE and the
restoring PE when bound arrays were created from several PEs at once, and
restoring on fewer PEs reads one PE's records in another's order. Only builds
before 9.0.0-beta1 wrote records without the -2 marker (one chare type per
manager, in map order), and the restart refuses such a checkpoint at the layout
record ("OBJ3", `ck::objid::pupLayout`, read from RO.dat by `CkRestartMain`
before any group or array data); a record without the marker aborts.
In-memory checkpoints, including the on-disk copy kept by
`CkDiskCheckPTInfo`, use the same code and so the same layout; the out-of-core
swap file pups each element directly and does not reach it.

## 6. Limits and their diagnostics

Every limit aborts, or warns, with a message that names what to change:

| limit | what happens |
|---|---|
| 2^C - 1 arrays (4,095 at C = 12) | at half the range PE 0 prints a suggestion once (naming `setWideCollection`); at the limit `CkCreateArray` aborts naming the option and the build flag |
| packed index wider than the payload | the array silently becomes hashed kind; a sized array without a compressor is a sign of bounds wider than 49 bits |
| unique space too small (U < 16 at startup, or a tranche request that cannot be served) | abort naming `+objid_expand` and `setBounds` |
| more than 2^H processes at restart | warning; homes still defined |
| location or index table full | grows by a segment four times larger; `+objid_table_log2` sets the initial size, `+objid_diag` prints the sizes and counters per process at exit |

## 7. The wide layout (PR 1d, #4050)

A program that creates very many small arrays (AMPI: one per communicator)
exhausts 4,095 collection numbers. `CkArrayOptions::setWideCollection()` gives an
array the wide layout: tag `001`, a 24-bit collection number from a second
counter (standard arrays keep the low range, so a wide array never pushes a
standard array out of numbers), and a 37-bit payload that must be a packed
index; a wide array without bounds that pack into 37 bits aborts at creation.
Only the decoder of the collection field (the global location update) needs the
tag; delivery keys on the whole id word. The checkpoint records the wide width
next to C. Collection numbers are not reused when an array is destroyed, so a
library that creates an array per operation takes the wide layout: TCharm (one
array per AMPI communicator) and CkIO (one per write session, `WriteSession`,
and one per read session, `BufferChares`).

## 8. Singleton chares

A chare created with `ckNew` has a permanent 64-bit id, tag `010`: a key and a
serial number. It never changes and is never reused, and its home is the PE that
made it. Every PE mints ids by itself, with one key at a time: `base +
CkMyPe()`. The base is 0 in a new run. A restart, and a rescale that removes or
adds PEs, take a new one, above every key used so far, so a PE that gets the
number of one that left makes other ids.

Every process has the list of bases (`keyBases`, `cksingleton.C`), also those of
earlier runs, and `CkSingletonHome` subtracts from an id's key the largest base
not above it. The home of an id therefore does not change with the number of PEs,
and a rescale moves no home entry and sends no notice. This needs the rule
P73 (rescaleSingletonChare): a request to remove PEs is refused while a chare, or
the PE that made its id, is at or above the first PE that leaves. The PEs below
it keep their numbers. `CkLocalSingletons` is the table's size, since the table
has just these two kinds of entries. An id whose home is no PE of the run any
more is that of a dead chare, or of one that a restart did not restore; the
modulus in `CkSingletonHome` sends a message for it to some PE, which aborts. The
list gets one number per restart or rescale; a PE that joins gets it from PE 0
(`CkSingletonPupKeys`). A run that uses up the 2^28 keys or a PE that uses up the
2^33 serials of its key aborts.

**The handle.** `CkChareID` keeps its 16 bytes. For a singleton chare `objPtr`
holds the id and `onPE` is a hint: the chare's PE in the chare's own
`thishandle`, and `-(home + 1)` in the handle that `ckNew` returns, whose chare
is not placed yet. Comparisons must use `objPtr` (`CkCallback::operator==`
does). Main chares and group branches still have their address in `objPtr`;
the tag bits of an address are `000`, which tells the two apart
(`CkSingletonId`, `objid.h`).

**The table.** Each PE has one hash table keyed by id (`ck::singleton::Table`),
with an entry for every chare on the PE and for every live chare whose home it
is. A home entry gives the chare's PE, or says that the chare is not placed
yet, and then holds the messages for it. Entries are erased when the chare
dies, so the table's size follows the number of live chares, not the number
created.

**Creation.** `ckNew` mints an id, enters it as not placed, and sends the
creation message (`NewChareMsg`) with the id in it. The PE that constructs the
chare enters it in its table before it calls the constructor and, if it is not
the home, sends the home a location notice (`FillVidMsg`); the home then sends
on the messages it held. The form with a null `CkChareID*` sends id 0: the
constructing PE mints one and is the home, and no notice is sent.

While the constructor runs, `PeState::constructing` has the chare's id and
memory range, and every `Chare` base inside the range takes the id
(`Chare::ckSetHandle`): a chare that inherits from two chares has two. Objects
the constructor makes elsewhere do not. `CkSingletonConstruction` saves and
restores it, because a constructor may run the scheduler and so another chare's
constructor. A restart does the same around the migration constructor.

**Sending.** `CkSingletonDest` only picks the PE, in this order: another PE that
the handle names (chares do not move, so it is right; the stage that moves
chares has to put the table and the cache first); this PE's table; the sender's
cache; the home. A message for a chare that is not placed yet, or not restored
yet, is therefore a queued message like any other. A PE that is handed a message
without having the chare passes it to the home (`CkSingletonForward`), and the
home sends it to the chare's PE, or holds it.

The first message that a PE sends through the home of an id asks for the
location (`envelope::wantsLocation`, and a cache slot marked as asked); the home
answers with one location notice when it forwards that message, and later sends
go directly. So a burst, or messages held before the placement, cause one notice
per sender. The cache is direct mapped, 1024 slots per PE allocated at the first
question; it doubles, up to 65536 slots, when more than a quarter of its size
has been displaced since it last grew. A displaced entry costs one more trip
through the home and one more notice. The count is a total, not a rate, and the
slots of dead chares stay in use, so a PE that sends to many short-lived chares
through `ckNew`'s handles reaches the largest size (1 MB) in the end.

**Death.** `~Chare` erases the entry; if the PE is not the home it sends a death
notice (`DeleteVidMsg`), at which the home erases its own. `CkSingletonDestroyed`
acts only for a `Chare` base inside the memory of the chare in the table: a copy
of a chare by value has the same handle. A `Chare`-typed subobject that ends
before its owner (in a `std::optional`, for example) is not supported: its
destructor removes the owner from the table. A death notice can reach the home
before the location notice: the home then marks the entry dead, and the location
notice erases it. A message to a chare whose id is not at the home aborts there
(`CkSingletonGone`), naming the entry, the chare and the id. Until the death
notice arrives, such a message can go back and forth between the home and the
chare's last PE.

A chare message through a handle without an id aborts in `_prepareMsg` if it does
not name a PE of this run: checkpoints of versions without ids have such handles.

**Quiescence.** The notices are counted as messages. A message counts as created
when it is sent, also if it is held at once, and as processed when it is
delivered, so one that is held or on its way through the home keeps quiescence
from being detected.

**Checkpoint and restart.** Each PE writes its chares, with their ids and types,
and the locations it keeps as a home (`CkPupChareData`), also when it has none:
the directory may hold an earlier checkpoint. A chare that is not constructed yet
is not written, and neither is its creation message. A checkpoint therefore waits
until no home has anything left to learn, and a rescale point does too: these
count as migrations in progress (`CkMigrationStarted`) from `ckNew` until the
home has the chare's location, and from the send of a death notice until the
home has handled it. A creation with a null `CkChareID*` is not counted: no home
waits for it. So the checkpoint has the chares whose handles were obtained before
it started; a program that keeps creating or deleting chares while the checkpoint
is being written is outside this guarantee (manual: a checkpoint is taken at a
synchronization point), and can postpone it for as long as it does so. A
singleton class with another polymorphic base before `Chare` can be used, but not
checkpointed: the restore calls `pup` through the start of the object. The bases and the number of keys
used so far are at the end of the `RO` file; a restart, on any number of PEs,
takes its base above them, so the chares it creates have ids that no earlier run
used, also those created by a main chare's migration constructor. (A singleton
chare's must not create any: P77, createInPup.) On the same PE count the restart restores the
chares under their ids, and a message that one sends while it is restored is
delivered after the restart; on another count it does not restore them, and a
message to one aborts and says so. An older version's singleton chares are
refused with a message.

Singleton chares do not migrate. Groups and nodegroups are addressed by
`CkGroupID` alone; no `ObjID` is minted for them.

## 9. Where in the source

| what | where |
|---|---|
| id layout, accessors | `src/ck-core/objid.h` |
| index packing | `src/ck-core/ckarrayindex.h`, `FixedArrayIndexCompressor` |
| per-run layout (H, F), hash key, tranche allocator, location manager, cache, checkpoint of the layout | `src/ck-core/cklocation.h`, `src/ck-core/cklocation.C` (namespace `ck::objid`, class `CkLocMgr`, class `CkLocCache`) |
| process-level location table, index table, retired ids | `src/ck-core/cklocnode.h`, `src/ck-core/cklocnode.C` (chapter [process-location-cache.md](process-location-cache.md)) |
| collection numbers, delivery by id, buffering | `src/ck-core/ckarray.C` (`CkCreateArray`, `CkArray::deliver*`) |
| array options (bounds, wide) | `src/ck-core/ckarrayoptions.h` |
| singleton chares: minting, table, notices, checkpoint | `src/ck-core/cksingleton.h`, `src/ck-core/cksingleton.C`; delivery in `ck.C` (`_processHandler`) |
| tests | `tests/charm++/singleton_ids`, `objid_bound`, `objid_home`, `objid_insert`, `objid_sections`, `objid_tranche`, `objid_wide`, `objid_migrate6`, `objid_loctable`, `ckpt_restart`, `unbounded_migration` |
