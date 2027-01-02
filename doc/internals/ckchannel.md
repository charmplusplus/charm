# CkChannel: device channels

A channel is one fixed device buffer on a receiving chare (its owner) that one
sending chare writes into repeatedly with `CkPut`. The owner constructs a
`CkChannel` on its buffer, which exports the buffer; copies of the object reach
the sender by pup, as an entry-method argument. Each put carries only the
bytes, a sequence number and a tag; the receiver's `arrived` entry method learns
of it once the bytes are in its buffer, and the receiver's `release()` lets the
sender write again. How the bytes travel is chosen per pair of PEs: a batched
device copy within a process, a device copy through a CUDA/HIP IPC mapping
between processes on one host, or an RDMA read by the receiver otherwise.
Either side may migrate without the application exchanging the channel again.
Channels exist only in CUDA and HIP builds, and only for device memory.

What an application calls is in the manual, section "GPU Channels"
(`doc/charm++/manual.rst`). The reasons behind the protocol are in the
description of charm PR #4312, and the measurements that led to it (reading
against writing across hosts, batched copies, unordered messages between two
PEs) in `doc/persistent-family-design.md`, appendix A.

Terminology: a *process* is an OS process (a Converse node); a *PE* is a worker
thread. *Owner* is the receiver's `CkChannel` object; a *copy* is a sender's.

## Files

- `src/ck-core/ckdevicechannel.h`: `CkDeviceChannelEndpoint`, `CkChannelEvent`,
  `CkMem`, `CkPutOpts`, `CkChannel`, `CkPut`, the CkDyn endpoint transfers and
  the hooks called from the core. Included by `ckrdmadevice.h` inside its
  `CMK_GPU` block.
- `src/ck-core/ckdevicechannel.C`: everything else. The whole file is under
  `#if CMK_GPU`; other builds compile it to nothing.
- Hooks elsewhere: `init.C` registers the ten Converse handlers and calls
  `CkDeviceChannelInit` per PE and `CkRdmaDeviceExit` at exit; `ckarray.ci`,
  `ckarray.C` define the entry `ArrayElement::ckDeviceChannelControl`;
  `cklocrec.h` and `cklocation.C` hold the two calls in `CkLocMgr::emigrate`
  and the migration hold the channel raises and lowers: `migrationHolds`,
  `pendingMigrateTo`, `noteMigrationHold/Release`, `resumeDeferredMigration`
  and `_migrateResumeHandler`, built and registered in every build (the
  migration at any time of region and counter owners, milestone 2b of the
  persistent family, uses the same hold);
  `ck.C`'s `CkCallstackPop` calls `CkDeviceChannelBatchFlush`.

## Objects, ids and per-PE tables

`CkDeviceChannelEndpoint` names one device buffer: pointer, length, PE, process
(`node`), host (`phys_node`), the CUDA/HIP IPC handle of the allocation holding
it with the buffer's offset in that allocation (`ipc_offset`; pool allocators
hand out pieces of allocations, and an IPC handle maps the whole allocation),
an `id`, and optionally its network registration (`rdma`, `rdma_valid`).
`open()` takes the IPC handle (the allocation base from `hapiAllocationBase`)
and enters the buffer in its process's registration table `chan_reg`, under an id
of node (20 bits) | run token (16 bits) | counter (28 bits). The memory is
registered with the network (`chanRegisterLocked`: `CmiNcpyBuffer::init` with
`CMK_BUFFER_REG`, `CMK_BUFFER_NODEREG`) the first time `registration()` is
asked for it, or when another process asks for it (the registration request,
see Staged puts), so a run that never needs RDMA never registers device
memory.
`close()` deregisters and removes the entry. IPC mappings of other processes'
allocations are shared by every holder in a process and reference counted
(`chan_ipc`, keyed by the handle's bytes; `view()` takes a reference,
`releaseView()` drops it and the last one closes the mapping). A handle that
does not open is kept with a null base, so that the failure is printed once.

A `CkChannel` object plays one role. The owner holds `dst` (its exported
buffer), `arrived` (the application's entry) and `control` (where runtime
events go: for an owner opened in an array element's entry method with an
`arrived` that sends to an array element (`CkCallback::sendArray`), that
element's `ckDeviceChannelControl` entry; otherwise `arrived`). A copy holds
the owner's endpoint as last resolved, its credit count, and its token.

Channel ids and sender tokens come from one per-PE counter,
`deviceChannelToken()`: PE << 40 | counter. Per PE (`Ckpv`):

| table | key | value |
|---|---|---|
| `device_channel_owners` | channel id | the owner object; also a destroyed owner, and an owner that arrived by migration and is not reopened yet |
| `device_channel_senders` | token | the copy |
| `device_channel_early_credits` | token | credits that arrived before their resolution (see Credits) |
| `device_channel_staged` | (token, seq) | the staging buffer of a staged put, and the sending element |
| `device_channel_destroyed` | channel id | channels destroyed on this PE whose owner object has been deleted (see Teardown) |
| `device_channel_batch` | | the open batch of copies (see Push mode) |
| `device_channel_shm_waiters` | | copies with a put waiting for a shared-memory credit |

Converse handlers find the object by these keys, never by pointer: a copy may
have been assigned elsewhere since the message was sent.
`chanSendControl` sends the protocol's control messages (the closing, its
ack, the resolution, the credit and the DONE) with
`CmiSyncSendAndFreeUrgent`, so the destination PE runs them ahead of its
queued work; a send to the same PE would otherwise wait behind its whole
scheduler queue. No step of the protocol relies on message order.

## The tier of a pair

A copy chooses how to reach the buffer when a resolution arrives
(`onResolved`): `tier = dst.mode()`, from `CkDeviceChannelEndpoint::mode()`:

| tier | condition | path |
|---|---|---|
| 0 | the buffer's process is this process | a device copy on the producing stream |
| 1 | same host, the endpoint carries an IPC handle, and `view()` opens it here | a device copy through the IPC mapping |
| 2 | anything else: another host, or an IPC handle that does not open (each process sees only its own GPU) | the receiver reads with RDMA |

Tiers 0 and 1 are push mode; tier 2 is pull mode (`pull_mode = (tier == 2)`).
A failed IPC open prints `IPC open of PE n's buffer failed; RDMA is used for
it` once per process and handle. RDMA requires a network layer that moves RDMA
data directly; `chanCheckRdmaUsable` aborts under LCW or `+nordma`
(`CmiUseCopyBasedRDMA`).

## Push mode: batched copies, notes and credits

`CkChannel::put` (reached through `CkPut`) issues a put when the copy is
resolved and holds a credit (`credits > 0`); `issue()` gives it the next
sequence number, records it in `direct_issued`, `last_direct_seq` and
`last_put_bytes`, and adds the copy to this PE's open batch
(`deviceChannelBatchAdd`): destination (the buffer, or its IPC view),
source, size, and an entry with the token, the sequence number, the
application's source-done callback and the receiver's note.

A batch holds the puts one PE issues on one stream. It is flushed
(`deviceChannelBatchFlush`) when the stream changes, at 256 entries, when the
entry method that opened it returns (`CkCallstackPop` calls
`CkDeviceChannelBatchFlush`, which flushes only a batch opened inside an
element's entry method, so the copies are launched while that element is the
running object), and at every scheduler iteration and idle callback
(`deviceChannelBatchPoll` on `CcdSCHEDLOOP`, `CcdPROCESSOR_BEGIN_IDLE`,
`CcdPROCESSOR_STILL_IDLE`). A flush is one `hapiMemcpyBatchAsync`
(`cudaMemcpyBatchAsync`, CUDA 12.8 and later, more than one entry), or else
one `hapiMemcpyAsync` per entry with `hapiMemcpyDefault`, then one
`hapiAddCallback` on the stream. A batch of puts with no stream (stream 0) is
always copied one by one, on the legacy default stream, which waits for earlier
work on every blocking stream: `cudaMemcpyBatchAsync` refuses the legacy
stream, and hapi_impl.cpp makes its own stream 0 per-thread, which would not
wait, so `hapiMemcpyBatchAsync` returns `hapiErrorNotSupported` for it. Its completion,
`deviceChannelBatchDoneFn`, calls `onSrcDone` on each copy still in the
senders table, sends each source-done callback, and sends each note.

The note is the receiver's DATA event: a `CkDataMsg` holding a
`CkChannelEvent`, with the tag as its reference number, sent to `arrived`.
For a pair on one host in different processes (`chanShmPair`) the note goes
through shared memory instead (`deviceChannelShmNoteFn`, below). A zero-byte
put sends its note at once and completes its source at once.

The receiver passes the message to `event()`, which records the put (`last`,
`have_last`, `busy`, `taken_seq`) and returns it. `release()` credits the
current sender, if one is resolved: a `DeviceChannelCredit` message carrying
the put's seq and the epoch of the resolution, or an increment of a
shared-memory credit slot. The copy's `onCredit` adds the credit and, if the
count is then positive, issues a put queued behind it: the count can be -1 for
a while, when a staged put's DONE is handled before the previous put's credit
(the two messages are not ordered), and the buffer then still holds that put. A put made with no credit is queued in `pending`, one
deep; a second one aborts (`a put is already queued behind the credit`).

### Shared memory between processes on one host

`deviceChannelLateInit`, at the first channel use on a PE (the host topology
is not known when `CkDeviceChannelInit` runs), maps one segment per host when
other processes share the host: `charm-chan-<host>` and the launch suffix of
`hapi_map::shmLaunchSuffix` (hapi_mapping.h: `-<id>` for each of
`SLURM_JOB_ID`, `SLURM_STEP_ID`, `PMIX_NAMESPACE` and the last component of
`LCT_PMI_FILE_DIR` that is set; the parent pid when none is), created or
opened with `shm_open`, sized with `ftruncate`, unlinked at exit. Zero is the
empty state of everything in it, so no process waits for another. Each PE of
the host owns a `ChanShmArea`:

- 8192 credit slots (`ChanShmCredit`: channel, epoch, count). The owner
  allocates one for a same-host sender in `replyResolve`
  (`chanShmAllocCredit`; with none free, credits for that resolution go by
  message) and frees it at the next resolution, the closing ack, the pack
  and the teardown (`retireCreditSlot`). `release()` increments `count`. The
  copy reads the slot (`chanShmReadCredit`, which checks channel and epoch
  before and after reading `count`) at a put with no credit, and from the
  per-PE poll while a put of its waits (`pollShmCredit`). Shared-memory
  credits carry no sequence number: they come in put order.
- A circular buffer of 8192 arrival notes (`ChanShmNote`: the event and the
  owner's `arrived` callback). A writer takes a ticket from `note_head`,
  fills entry ticket % 8192, and stores ticket + 1 in its `ready`, which is
  how the poll tells an entry of this lap from one of the previous lap;
  when 512 or fewer entries are free it sends the note as a message instead.
- `credit_qd`, the credits granted to this PE's copies since its last poll.

`deviceChannelShmPoll`, on `CcdSCHEDLOOP` of each PE of such a host from its
first channel use (`deviceChannelLateInit`), turns up
to 64 ready notes into `CkDataMsg`s sent to their callbacks, then polls the
copies listed in `device_channel_shm_waiters`.

## Pull mode: announces and reads

In tier 2 a put needs no credit. `issue()` opens the source as an endpoint once
per source buffer, and again for a larger put from the same buffer (`src_ep`,
registered at once with
`registration(&src_ep.rdma)`, since the reader is on another host or cannot map
it), keeps the source-done callback in `done_cbs[seq]`, and builds an ANNOUNCE
event: the event followed by the pupped source endpoint. The announce is sent
to `control` (an element message when `control` is the element's
`ckDeviceChannelControl`) from a
`hapiAddCallback` on the producing stream, so it leaves once the source is
complete. A source buffer replaced by another is closed once every put
announced from it has been read (`retireSource`, `retired_srcs`, `onDone`).

The owner's `event()` takes an ANNOUNCE and returns NULL; `onAnnounce` inserts
it into `pulls`, kept in put order (announces can arrive out of order).
`startPull` reads the head when the object is the owner and not being
destroyed, the buffer is free (`!busy`), no read is in progress, and the head
is the next put (`seq == taken_seq + 1`; a direct put whose note is still on
its way is taken and released first). The read, `chanRead`, is an RDMA get
(`chanIssueGet`, `CmiNcpyBuffer::rdmaGet` with the direct API's
acknowledgement) into the receive buffer, registered on first use; a source in
this process or mappable through IPC is copied instead (`hapiMemcpyAsync` on
`hapiStreamPerThread`). While a read is in progress the owning element does not
migrate (`noteMigrationHold`). At completion (`deviceChannelPulledFn`,
`onPulled`) the buffer is busy, a `DeviceChannelDone` goes to the sender, and
the DATA event goes to `arrived`. The copy's `onDone` sends the source-done
callback.

`release()` sends a credit in pull mode too; the copy ignores a credit of its
current resolution while in pull mode.

## Credits

A channel has one buffer and therefore one credit. The copy's count is not
reset at each resolution but reconciled by sequence number, because the
owner's credits, DONEs and resolutions reach the copy in any order.

`DeviceChannelResolved` carries `free` (the buffer is not busy) and
`taken_seq`: the last of this sender's puts in the buffer at the reply (taken
by `event()`, or holding the buffer untaken: read by `onPulled` or named by a
closing ack, `landed_seq`, zero-byte puts included). In `onResolved` the copy computes, with `acct_seq = taken_seq`:

- 1 if `free`, else 0, and `occupant_credit_due = !free` (the first credit of
  this resolution frees the put held at the reply);
- minus one per direct put issued after `acct_seq` and not yet credited
  (`direct_issued`): each will occupy the buffer;
- minus one per staged put read after `acct_seq` whose DONE arrived before
  the reply (`dones_seen`);
- plus one per credit of this epoch that arrived early
  (`device_channel_early_credits`) for a put after `acct_seq`, or for the
  occupant.

Afterwards, `onStagedDone` debits one credit for a staged put read after
`acct_seq` (the read occupies the buffer as a direct put would, and its
release will credit), and `creditedPut` decides which put a credit frees. A
shared-memory credit carries no seq: it frees the occupant first, then the
oldest direct put. A message credit carries its put's seq: at or before
`acct_seq` it frees the occupant; otherwise the direct put with that seq, or
none if the seq is older than every direct put left (a staged put's release).

The messages of a resolution name it by an epoch: `DeviceChannelResolved`,
`DeviceChannelCredit` and `DeviceChannelClosing` carry `epoch`, which the owner
increments in each `replyResolve`. A DONE names its put by seq, and the owner
matches a close ack to the closing it has out (`closing_sent`). The copy drops
a resolution whose closing it has received (`epoch_ <= closed_epoch`;
`onClosing` raises `closed_epoch` when the closing arrives, before the
acknowledgement, which waits for the puts in flight) or one not newer
than the one it holds; keeps a credit of a later epoch in
`device_channel_early_credits` until that resolution arrives; and refuses a
credit of an older one. No step relies on two messages between two PEs
arriving in order.

## Resolution

A copy resolves before its first put: `attach()`, or `put()` on an unresolved
copy, calls `requestResolve`, which registers the copy's token and sends a
RESOLVE event to `control`. When `control` is the element's
`ckDeviceChannelControl`, that is an element message, so the location manager
delivers it wherever the owning element lives. The
event names the sending element (location manager and id, recorded by
`noteHolder` at the first put or attach) for the one-sender check.

Every request holds the sending element in place until its answer.
`requestResolve` takes a migration hold (`CkMigrationHoldKind::DeviceChannel`,
`request_held`; the record is found by the holder's id, `holderRecord`, since a
request from a staged put or a credit is sent from a Converse handler) before
it sends the request, if the copy holds none yet, and `noteAnswered` releases
it when every request of the copy has an answer (`unanswered` reaches 0): a
resolution in `onResolved`, used or stale, or the destroy news of a NOACK
closing. The copy's requests are then all handled before it can leave. A
put's own hold does not cover its request: a staged put's ends at the
receiver's DONE, which can come before the answer (the announce can reach the
receiver's new PE while the request waits at its old one). Without the hold,
an element that attached, or whose staged put was read, and that then
migrated made a second request from its new PE; if the receiver handled the
first one last, `replyResolve` made the copy that had left the current
sender, so credits and closings went to a token nobody held. A copy assigned
over or destroyed with a lookup unanswered releases the hold in `retire()`,
and the late answer finds no copy ("Copies and `takeOver`"); a copy unpacked
from a pup starts with no request and no hold. A request to a receiving element that
was deleted is buffered by the location manager and never answered, so the
sender keeps the hold (the manual's rule against messages to a deleted element
covers it).

`ckDeviceChannelControl` is `[expedited]`, and the resolve and the announce
(`requestResolve`, `deviceChannelAnnounceReadyFn`) are sent with
`CK_MSG_EXPEDITED` when `control` is that entry (`chanControlOpts`: a
`sendArray` callback to its entry index), so on reconverse they wait only for
the entry method running on the owner's PE, not behind the queued ones. The
array manager records the option in the envelope and keeps it on every hop it
forwards or re-sends, so a staged announce that reaches the PE an owner has
left stays expedited (`doc/internals/persistent-family.md`, Control messages).
When `control` is `arrived` (an owner that is not an array element, or one
opened outside an element's entry method), they go without options, as
ordinary messages to the application's entry.

The owner's `event()` answers a RESOLVE:

- after `destroy`: `sendDestroyed`, a closing marked
  `CHAN_CLOSING_DESTROYED | CHAN_CLOSING_NOACK`;
- while the object is not the owner (`!is_owner`: it arrived by migration and
  is not reopened yet): queued in `waiting`, answered by `reopen`;
- otherwise `checkOneSender` (aborts when another element's resolution is
  open: `has a second sender`), then `replyResolve`, which makes the asking
  copy the current sender (`sender_pe`, `sender_token`), increments `epoch`,
  allocates a shared-memory credit slot for a same-host pair, and sends
  `DeviceChannelResolved` with the pupped endpoint. A resolve answered while
  a migration of the element is pending is closed again at once
  (`closingForMigration`), so that its puts complete before the element
  migrates.

The owner keeps one resolution at a time: credits and closings go to
`sender_pe`/`sender_token`. A resolve from another copy of the same element
replaces it.

## Staged puts while a receiver migrates

A copy whose resolution was closed by a migration (`!resolved &&
closed_epoch > 0`), or that has staged puts not yet read (`resolved &&
staged_outstanding > 0`), stages every put (`issueStaged`), so that a direct
put never races a read:

1. A staging buffer from `CkDeviceMalloc`; the bytes are copied into it on the
   producing stream; the application's source-done is sent from a
   `hapiAddCallback` after that copy (`deviceChannelStagedCopiedFn`).
2. The staging buffer is opened as an endpoint, **not** registered.
3. An entry in `device_channel_staged` under (token, seq) keeps the buffer and
   the sending element; `staged_outstanding` counts it.
4. The ANNOUNCE goes to `control` from a `hapiAddCallback` on the stream. As an
   element message it follows the element. Once the element has been packed,
   it waits at the new home, where `reopen` starts the reads in put order. If
   it arrives while the element's move is still deferred (another put of its
   own in flight, another channel's closing ack), the owner reads it there
   like any announce (`onAnnounce`, `startPull`), and the move waits for that
   read.
5. `requestResolve` if no resolution is held or requested.

The reader, in `chanRead`, finds no registration in a staged announce
(`!src.rdma_valid`). If it needs RDMA (another host, or no IPC), it asks the
source's process (`endpointAskRegistration`, `channel = true`): a
`device_endpoint_reg_req_handler` message to the source's PE, whose
`device_endpoint_reg_req_bridge` registers the buffer (`chanRegisterLocked`) and
replies with `device_endpoint_reg_rep_handler`; the reply's bridge issues the
get, and aborts if the source could not be registered. The registration is
not kept, since a staging buffer is read once. A staged put read through IPC
or within a process is never registered.

The reader's DONE reaches `device_channel_done_bridge`, which finds the
(token, seq) entry, closes the staging endpoint (deregistering it if it was
registered), frees the buffer with `CkDeviceFree`, lets the sending element
migrate again (`noteMigrationRelease` on its record, found by location manager
and id, so this works even if the copy is gone), and calls `onStagedDone` on
the copy if it is still here. `issueStaged` takes its staging buffer from
`CkDeviceMalloc`, which never returns null: when no arena has room it makes a
new one, and the buddy allocator aborts (`Failed to allocate GPU memory`) if
`hapiMalloc` fails. So a staged put with no device memory left aborts the run.

## Migration

### The receiving element

`CkLocMgr::emigrate` calls `CkDeviceChannelsBeforeMigrate(rec)`, which calls
`closingForMigration(rec)` on every owner in the table owned by that element
(`ownedBy(mgr, id)`). Each notes the pending migration (`closing_gen`,
`closing_rec`) and, if a sender is resolved and not yet closed, sends it a
`DeviceChannelClosing` of its epoch (`sendClosing`) and raises one migration
hold on the element (`noteMigrationHold`, `closing_held`). While
`migrationHolds` is nonzero, `emigrate` records `pendingMigrateTo` and
returns; the element keeps running.

The copy's `onClosing` records `closed_epoch`. A closing of an epoch older than
the copy's current resolution is acknowledged at once. Otherwise the copy
becomes unresolved (its shared-memory slot and its place in the credit poll
go). It acknowledges when nothing of it is in flight (`in_flight == 0`),
releasing its IPC view of the buffer first; otherwise it sets `close_ack_due`
and acknowledges from `onSrcDone` when the last put completes. A put queued for
a credit is staged at once. `DeviceChannelCloseAck` carries `last_direct_seq`
and `last_put_bytes`: the last put written into the buffer. A closing for a
token no longer on its PE (the copy migrated or was deleted) is acknowledged by
the handler itself with `last_seq = UINT64_MAX`.

`onCloseAck` sets `landed_unseen`/`landed_seq` when the acknowledged put is
later than `taken_seq` (its note is still queued; `unseenBytes()` tells the
application's pup to carry those bytes; `SIZE_MAX` when unknown), frees the
credit slot, and marks the sender closed, unless the sender resolved again
while the closing was out (`resolved_during_closing`: its request crossed the
ack): the slot it frees is then that new resolution's, and that resolution is
closed too (`closingForMigration`, or `sendClosing(NULL)` while the channel
is being destroyed), before the ack's count-down so the element's count never
reaches zero in between. Then `noteMigrationRelease`; at zero,
`CkLocRec::noteMigrationRelease` posts a `MigrateResumeMsg` to the PE's own
queue (never inline: the completion may run inside the handler that has just
queued the element's note), and `resumeDeferredMigration` calls `emigrate`
again. The message is counted for quiescence detection from the post to its
handler (`_migrateResumeHandler`, also when the element is gone), so
quiescence is not detected between the release and the migration it resumes.
The message names the element by id and life; the handler treats a record of
another life (the element was destroyed and re-inserted meanwhile) as gone.
The life travels with a migrating element, so a message left from before the
element migrated away and back reaches the new record; it acts only as the
rule below allows, on the new record's current request. Until the handler runs,
`resumePosted` keeps a migration a balancer ordered counted as waiting
(`orderedMoveWaiting`), so the PE's resume does not hand the step back to the
element on the PE it is leaving. The handler clears it before calling
`resumeDeferredMigration`, which deletes the record if the element migrates
and sets `pendingMigrateTo` again if the migration waits again.

A later migration request replaces a pending one (charm#4463). The resume
message carries no destination: the record holds the request it resumes
(`CkLocRec::resumeTo`, set with `resumePosted` at the post), and the handler
acts only if `resumePosted` is set, and clears it. The first message to run
after a post takes the record's current request; any other finds the flag
cleared. A request can be pending in three places: waiting for holds, with
its resume message queued, or left for the safe point. A later request
replaces it in each, and a request to stay is a request:

- **Waiting for holds** (`pendingMigrateTo`) **or with its resume message
  queued** (`resumeTo`). A later request deferred by holds (`deferMigration`)
  sets `pendingMigrateTo` and clears `resumePosted`, so the queued message
  does nothing. A balancer's move buffered for the safe point (`recvMigrate`,
  `takeDeferredMove`, under `ReadyMigrate(false)`) replaces the pending
  destination too (`replacePendingMigration`): the message that runs later
  sets `nextPe` to the newer destination and calls `lbCheckWaitRelease`, which
  hands the step back to an element its PE's resume skipped
  (`orderedMoveWaiting`).
- **Left for the safe point** (`nextPe`). `deferMigration` clears it, so
  `checkBufferedMigration` does not issue the older destination again at the
  entry method's return.
- **A request for the element's own PE** is a request too. `emigrate` calls
  `requestStay` before its early return: a pending request becomes a stay
  (destination `CkMyPe()`), and `nextPe` is cleared. The stay waits and
  resumes as any request, and waits again for a hold raised since its resume
  message was posted, as a move does (below); `resumeDeferredMigration` then
  leaves the element where it is, calls the drop hooks of regions and device
  channels and `lbCheckWaitRelease`, and the handler delivers the zero-copy
  post messages kept back. A balancer's move still to be made is dropped
  (`dropOrderedMove`) when a stay replaces a request, whether the request is
  that move or a later one that replaced it, as a move dropped at a safe
  point for lack of device memory. That includes a move left in `nextPe`
  with no hold (a step joined with `AtSync(0)` under `ReadyMigrate(false)`),
  so `migrateMe(CkMyPe())` cancels it. A balancer that does not support a dropped
  move (HybridBaseLB, through `HybridBaseLB::MoveDropped`) aborts then.
  The element gets the step back in either order of the stay and its PE's
  resume. If the PE resumed the step first, that resume skipped an element
  whose move waited for holds or for its resume message
  (`orderedMoveWaiting`), and the stay's resume hands it back
  (`lbCheckWaitRelease`); a move left in `nextPe` kept no step from the
  element. If the PE resumes the step after the drop (a step
  resumed together, or a PE still waiting for other arrivals),
  `orderedMoveWaiting` is false by then, so that resume hands the element
  back while the stay may still wait for its holds; the drop hooks then run
  after `ResumeFromSync`, and origins and channel senders wait longer for the
  cancel or the reopen. `zc_post_rules` `stale_resume -lb_here +LBNoSyncResume`
  tests the first order, `-lb_here` (default synchronized resume) the second.

A message that finds `resumePosted` cleared still counts its deferral as
finished (`CkMigrationFinished`) and its quiescence count, as for a gone
element, and delivers no kept post messages (`CkPostMigrationResumed`): a
request is still pending, and the message that takes it delivers them. Not
covered: a balancer's move posted under `+LBAsync` (`LBDeferredMoveMsg`)
before a request, a request to stay included, and run after it still
replaces that request.

If the application has turned migration off for the element meanwhile
(`readyMigrate` false), `resumeDeferredMigration` puts the move back for the
element's next safe point instead (`nextPe`), as for a move the load balancer
orders. A migration hold raised after the resume message was posted (a sender
that resolved meanwhile was closed again from `event`) is waited for first, as `emigrate` waits:
`pendingMigrateTo` is set again, and the last release posts the resume message
again. A deferred migration counts as a migration in progress for a disk
checkpoint (`CkMigrationStarted` in `CkLocRec::deferMigration` when
`pendingMigrateTo` is first set, `CkMigrationFinished` in
`_migrateResumeHandler`, or in `~CkLocRec` for a record that dies with it set),
so `CkStartCheckpoint` does not write while it waits (charm#4432). A move
can also be dropped at the element's safe point: under `+gpupool`, `emigrate`
drops a balancer's move whose staging copy the device has no room for
(`doc/internals/async-lb.md`), after the closings' acks. Either way the element
stays, and `CkDeviceChannelsMigrationDropped(rec)` calls `migrationDropped` on
each channel it owns, which clears the closing mark (`closing_gen`,
`closing_rec`); kept, it would close every later resolve at once from `event`,
and every put after it would go staged. The move waited for every closing's
ack, so none is out then (`migrationDropped` asserts `!closing_held`). A sender
closed for the move resolves again at its next put, which goes staged, and that
resolution stands; the next `emigrate` marks the channels again.

For a move that is made, `emigrate`, past the wait, calls
`CkDeviceChannelsPack(rec)`, and each owned channel's `packForMigration` frees
its credit slot, closes its export (`dst.close()`), leaves the owners table and
stops being the owner. The application's pup then carries the object.
`CkChannel::pup` carries the endpoint, callbacks, id, generation, epoch, the
current sender's identity, `destroyed`, the taken event (`last`, `have_last`,
so a release after the migration finds it), the sequence numbers,
`landed_unseen`, the direct puts not yet credited (`direct_issued`), the
announces not yet read (`pulls`) and the resolves not yet answered
(`waiting`). On unpack the object is neither owner nor resolved and
holds no token, slot, view or staged put.

At the new home:

- `arriving()`, from the pup on unpack, puts the object in the owners table
  (`registerOwner`) without making it the owner. Events reaching the element
  before `reopen` then find it: a RESOLVE is queued in `waiting`, an ANNOUNCE in
  `pulls`. Without it, `CkDeviceChannelControl` finds no object and aborts,
  naming `arriving()`. A copy unpacked as an entry-method parameter must not
  call it. `registerOwner` replaces whatever the table holds for the id, so on
  the owner's PE the parameter would take the real owner's entry. When the
  parameter is destroyed, `retire()` removes that entry, and the next event
  aborts naming `arriving()`. After `peer = param;` the entry passes instead
  to the sender's copy, whose `event()` queues every RESOLVE in `waiting`,
  where nothing answers it.
- `reopen(new_dst)` builds a new endpoint of the same capacity, increments
  `generation`, opens it, becomes the owner, registers, forgets the previous
  sender (`sender_known = false`; each sender re-resolves), answers `waiting`
  and starts reading `pulls`. On a destroyed channel it does nothing.

### The sending element

`put()` raises one migration hold on the sending element
(`noteMigrationHold` on `sender_rec`) for every put, released when the
put's source is done: `onSrcDone` for a direct or pulled put, the DONE of a
staged put. So a sending element does not migrate with a put in flight or
unread. A resolve request holds it too, until its answer (Resolution, above).
The sending element is the running object, or the element the runtime is
calling under a `CkPersistentScope` (`chanActiveRec`, through
`CkPostCurrentObject`): `callMethodWhileHere` opens one for `ckJustMigrated`
(and the listeners' and missed broadcasts' calls), `ckResumeFromSync` for
`ResumeFromSync`, `callMethod` for `ckAboutToMigrate`, `ckJustRestored` and
`ckDestroy`, and the scope is also open in the element's pup at a migration and
in its deletion by `ckDestroyLater` or an array's destroy. `ckAboutToMigrate`
runs after `emigrate` has checked the migration holds, so a hold taken there
holds nothing (the manual says to make no channel call there). `put()` records
the put's communication edge (`deviceChannelRecordSend`), but `LBDatabase::Send`
takes the source from the running object, so a put in `ckJustMigrated` or
`ResumeFromSync` records the edge from the PE. The sending element's copy
travels by pup and arrives unresolved with no token; the next
put or `attach` resolves. The copy keeps `direct_issued`: a direct put's source
is done once its bytes are in the receiver's buffer, so the element may migrate
before the receiver takes the put, and the reply's `taken_seq` (as of the
receiver's last take) does not count that put. `onResolved` counts it against
the credit (the list above); without it the copy would be granted the buffer
and its next put written over the one not yet taken. Credits and closings
still addressed to the old token find nobody on the old PE: a credit is
dropped and counted, a closing is acknowledged by the handler.

### Copies and `takeOver`

The copy constructor and assignment call `takeOver`: the copy takes the
original's entries in the senders and owners tables, its IPC views
(`takeView`), its registered sources, its stale views and its place in the
credit poll, and a teardown in progress. The original is left holding
nothing: `moved_from` is set to the channel id, and every call on it except
the queries aborts (`checkLive`); its pup writes `moved_from` only. This is
what makes `peer = param;` in an entry method work, after which the parameter
is destroyed. Assignment first `retire()`s what the target held; for an owner
that was not destroyed that is not a teardown (see Teardown).

Two rules for a sender's copy are checked here. `operator=` aborts when the
same channel is assigned again over a copy that has put and the source is
behind it (`o.send_seq < send_seq`), or over a copy with a lookup out
(`unanswered`): the copy's numbering would restart at 1 while the receiver
counts on from its last take (a put written over one not taken, or a staged
put never read), and the receiver could handle the old lookup after the new
copy's and take the gone copy for its current sender. `retire()`, which
assignment and the destructor share, aborts for a sender's copy with a put not
done, outside the exit sequence: a direct or pulled put not done (`in_flight`)
or a queued put (`pending`). Such a put's migration hold is released through
the copy's token, which `retire()` erases, so the element would never migrate
again and the put's done callback never run. A staged put does not count: its
done callback runs when its staging copy completes, and its hold and staging
buffer are found by element id and `(token, seq)` in `device_channel_staged`,
not through the copy. A lookup still out does not count either: `retire()`
releases its request hold (`releaseRequestHold`, the record found by the
holder's id). From the destructor of an element being deleted the record is
still in the location manager's table (it leaves in `~CkMigratable`, after the
members), and a deferred migration that the last release lets go is posted as
a message (`noteMigrationRelease`), which finds no record of that life once
the element is gone. The late answer finds no copy for the token and is dropped
(`device_channel_resolved_bridge`), as are credits to it, and a closing to it
is acknowledged by the handler: the receiver holds the gone token as its
sender, as after an idle resolved copy is discarded, until a copy resolves
again. The same channel received again after the copy was cleared (`peer =
CkChannel(); peer = ch;`) is not detected; it breaks the rule, and with the
old lookup out the receiver could take the gone token for its sender. A copy
moved from by `takeOver` holds nothing and passes.

## Teardown: `destroy(cb)`

`destroy(cb)` (owner only; a second call aborts) calls `startDestroy(cb,
true)`:

1. `destroying = true`; the owning element counts one unit of channel work
   (`destroy_hold`), so it does not migrate during the teardown.
2. Each announce in `pulls` is dropped: `dropAnnounce` sends its sender a
   DONE, which hands back the source or frees the staging buffer.
3. If a sender is resolved and not closed and no closing is out, it is sent a
   closing marked `CHAN_CLOSING_DESTROYED`. A closing already out (a
   migration's) is acknowledged first and the sender is then closed; it
   learns of the destroy at its next attach.
4. `destroyCheck` completes the teardown once no closing is out and no read is
   in progress: `destroyed = true`, the credit slot is freed, `dst.close()`
   deregisters the buffer, the element may migrate again, and `cb` is sent.

The copy's `onClosing` with `CHAN_CLOSING_DESTROYED` sets `destroyed` (a put
waiting in `pending` aborts), then acknowledges as for a migration, once its
puts into the buffer have completed and its IPC view is released. The answer
to an attach after the destroy (`chanSendDestroyed`) carries
`CHAN_CLOSING_NOACK` together with `CHAN_CLOSING_DESTROYED`: the copy becomes
destroyed and unresolved and sends no acknowledgement, and a put it made while
waiting for that answer (queued in `pending`) aborts. A later `put` or
`attach` on a destroyed copy aborts.

The destroyed owner stays in the owners table, so a late event still finds it:
`event()` answers a RESOLVE with `sendDestroyed`, drops an ANNOUNCE with a
DONE, and returns NULL for a DATA note. When the owner object itself is deleted
or assigned over, `retire()` removes it from the table and adds its channel id
to the per-PE set `device_channel_destroyed`; `CkDeviceChannelControl` consults
the set for an event that finds no owner, and answers a RESOLVE or drops an
ANNOUNCE the same way. A copy that learned of the destroy also adds the id to
its PE's set when it is deleted. The set is never pruned.

An owner deleted without `destroy` (the destructor finds `is_owner` set and
`destroyed` not, outside the exit sequence) creates a heap copy (`self_owned`)
that takes over the export and the table entries, runs the same teardown with
no callback, and deletes itself in `destroyCheck`. An owner deleted during its
teardown does the same, and the heap copy sends `destroy`'s callback.

An owner assigned over without `destroy` gets no such teardown: `operator=`
only `retire()`s it, which closes the export and leaves the owners table but
sends the sender no closing. The resolved sender keeps its resolution and its
view of the buffer. A push-mode put still copies into the old buffer, with
its note sent as before. An announce finds no owner and aborts in
`CkDeviceChannelControl`, naming `arriving()`; the id is not in
`device_channel_destroyed`, since the channel was never destroyed.

## Quiescence

Every protocol message is counted created when allocated
(`deviceChannelMsg`: `QdCreate(1)`) and processed in its handler
(`QdProcess(1)`); so are the registration request and reply, and the RDMA get
(`chanIssueGet`, matched in `CkRdmaDirectAckHandler`). A shared-memory note is
counted by its writer and processed by the poll that takes it. A
shared-memory credit is counted by the owner that grants it and processed at
the next poll of the sender's PE (`credit_qd`), whether or not a put waits for
it, since a credit that no put waits for is not work. The message that resumes a
deferred migration is counted when `noteMigrationRelease` posts it and
processed in its handler.

## Load balancing

`put()` records the bytes on the edge from the sending element to the owning
element (`deviceChannelRecordSend`, keyed by the owner's location manager and
element id) while the sending element is the running object; a put issued
later from a credit or resolve handler would otherwise be charged to whatever
object runs then. The migration hooks above are what let the balancer
migrate either side at any time.

## Quiet steps

At a quiet step (`CkStartQuietStep`, [async-lb.md](async-lb.md), "Quiet
steps"; cell M147 quietCkChannel) channels stay open, and the migration of a
receiver that the balancer orders goes as above: its closing and the sender's
acknowledgement, the answer to a lookup, the DONE of a read and the reads
themselves are Converse messages, which the step's delivery check never sees.
The program promises total quiet: every put has landed and been released at
the call, and no channel call is made until `done`. Of the element entry
`ckDeviceChannelControl`, the check (`CkLocRec::invokeEntry`, error-checking
builds) classifies each event with `CkDeviceChannelQuietEntry`. A RESOLVE (a
sender's lookup) passes. Every lookup comes from a program `attach` or `put`
made before the call (the four callers of `requestResolve`); the check cannot
tell one that breaks the promise from the lookup `issueStaged` sends beside a
staged put's announce, which can still be in flight after a put that kept the
promise has landed and been released. An ANNOUNCE (a put read by the
receiver: between hosts, or staged while the receiver's channel was closed)
comes from a put made before the call and aborts, naming M147. A DATA event
goes to the application's `arrived` entry and aborts as any message does. A
release's credit comes from a program call: `chanCheckNotQuiet` refuses `put`,
`attach`, `release`, `destroy`, the constructor and the destructor of a live
owner (which starts the same teardown as `destroy`) on a PE whose step is in
flight; `reopen` and `arriving` in the receiver's `pup` are not checked, and
neither is the destructor of the copy a migration leaves (its pack cleared
`is_owner`).

A lookup that passes is not always answered inside the step. A receiver that
has arrived and not yet reopened (`arriving()` only) keeps it in `waiting`
until its `reopen`, and the sender holds a migration hold until the answer
(`requestResolve`, released in `noteAnswered`). If the balancer also orders
the sender to migrate, `emigrate` defers it, no PE resumes (a quiet step
resumes all PEs together, M140), and `done` never runs; the held-migration
warning names a hold for device channel operations. Quiet-step elements get
no `ResumeFromSync`, so a `reopen` that comes later than the `pup` comes after
`done`: a receiver that other elements may attach or put to reopens in its
`pup`. A put queued behind a lookup (`pending`) broke the promise; `onResolved`
issues it inside the step, with no check.

## What CkDyn shares with it

CkDyn's persistent device buffers (`doc/internals/ckdyn.md`, "Persistent
device buffers") are `CkDeviceChannelEndpoint`s with no channel around them.
Shared: the endpoint (`open`, `close`, `mode`, `view`, `releaseView`,
`registration`, `pup`; `takeView` is used by channels only), the per-process
IPC table `chan_ipc` and
registration table `chan_reg`, `chanIssueGet`, and the registration request
pair `device_endpoint_reg_req_handler`/`device_endpoint_reg_rep_handler`
(`EndpointPending::channel` tells a channel's request, whose answer is not
kept, from CkDyn's). CkDyn's alone: `CkDeviceEndpointGet`,
`CkDeviceEndpointPut`, `CkDeviceEndpointForget`, `chan_remote` (other
processes' registrations kept by id), the put-as-get pair
`device_endpoint_put_handler`/`device_endpoint_ack_handler`, and
`+gpupersistverbose`. CkDyn's release of a peer view synchronizes the device
before the last reference closes the mapping (`releaseView(true)`); a channel
releases a view only when none of its copies through it are in flight, and
needs no synchronize.

## Diagnostics

- `CHARM_DEBUG_CHANNEL`: one line per protocol event (`[CHAN-OPEN]`,
  `[CHAN-PUT]`, `[CHAN-RESOLVE]`, `[CHAN-CREDIT]`, `[CHAN-CLOSE]`,
  `[CHAN-STAGED]`, `[CHAN-READ]`, `[CHAN-REG-ASK]`, `[CHAN-DESTROY]`, ...), and
  a scan of stuck copies and owners every 10 s.
- The stall check, `deviceChannelWatch`, always on: after two 10 s periods in
  which a PE handled no channel event, it prints a summary of the copies and
  owners waiting on something with up to 12 examples (`describeStall`), then
  again once a minute; it names a sibling PE that stopped running it. It
  prints nothing in a process none of whose PEs has held a sender or owner
  copy (`device_channel_held`, set where a copy enters the tables), so a long
  entry method in a program without channels is not reported. The flag is
  never cleared: once a PE of the process has held a copy, a sibling that runs
  one entry method for more than 25 s is named, also after the channels are
  destroyed. A copy
  waiting for a credit with nothing in flight sends `DeviceChannelProbe` to
  the owner's PE, which prints its own view (`[CHAN-PROBE]`). Counters of
  credits dropped, refused or early, resolutions dropped or ignored, and
  closings acknowledged for absent copies are printed with it.
- Each object keeps its last 24 protocol events (`Hist`, `note`), printed by
  `printHist` in every stall report.
- `CHARM_CHANNEL_STATS`: at exit (`CkRdmaDeviceExit`) each PE prints how long
  closings waited for their acknowledgement, how long attaches waited for
  their answer, and how long staged puts waited to be read (`ChanWaitStat`);
  then how many copies went out in a batched copy and how many batches
  `hapiMemcpyBatchAsync` refused, whose copies went one by one (every batch
  of two or more on HIP, before CUDA 12.8, and on stream 0).
  The first is printed as the time receiving elements' moves were held for
  the closing ack, but `sendClosing` starts its timer for every closing, so it
  also counts the closing a `destroy` sends (up to two per chantest run, from
  its final destroys) and a migration's second closing after
  `resolved_during_closing`.
- A credit or resolution delivered to a PE other than its address prints
  `[CHAN-MISDELIVERED]`.

## Limits

- Device memory only: `CkMem::Host` aborts, and a buffer that
  `hapiPointerDevice` does not report as device or managed memory on the named
  device aborts.
- One sender per channel, checked at resolution between array elements only;
  a sender outside an array element is not checked. The owner closes only the
  current resolution, so a second copy held by the same element is not closed
  when another copy of that element resolves.
- One put queued per copy. A sender's copy is bound to the PE whose table
  holds its token, the PE of its first put or attach (credits, closings and
  DONEs are handled there, on counters that are not atomic).
  `chanCheckSenderPe` aborts a put, an attach, a copy, or an assignment over or
  destruction of the copy (`retire()`, skipped once `channel_exiting` is set)
  on any other PE, for example from a nodegroup's entry method on another PE
  of the process. Two first uses of a fresh copy on two PEs at the same time
  are not detected: the token is not claimed atomically.
- Migration needs an owner opened in an array element's entry method, with an
  `arrived` that sends to an array element, so that `control` is the element's
  `ckDeviceChannelControl`. An owner opened in a group or a singleton chare
  has `control = arrived` and no migration hooks.
- An owner must be destroyed, and its `destroy` callback have run, before it
  is assigned over: assigning over a live owner starts no teardown, and its
  sender keeps writing into the old buffer. Assigning over an owner whose
  teardown is in progress `retire()`s it too: the export closes while the
  sender may still map the buffer, and the owner leaves the owners table, so
  the teardown's messages find no owner and `cb` never runs. The destructor
  handles both cases with a copy on the heap; `operator=` does not (see
  Teardown). The manual says so under "GPU Channels".
- RDMA: aborts under copy-based RDMA (LCW, `+nordma`), for a buffer of 2 GiB
  or more (the registration takes an int length), and when the network layer
  does not register the device memory.
- A channel is not restored from a checkpoint. The run token in an endpoint id
  (16 bits, from the time and the process id) almost always differs between a
  run and its restart, so an endpoint restored from a checkpoint is unlikely
  to name a buffer of the new run. A copy unpacked from a checkpoint
  (`p.isCheckpoint()`: a disk restart or an in-memory rollback) starts with
  `send_seq` 0, because the channel id can repeat: the per-PE counter starts
  at 0 in every run, so the receiver's channel constructed again after the
  restart can get the restored copy's id, and `operator=` would take the
  assignment over the restored copy for the same channel sent again.
- `device_channel_destroyed` grows by one entry per owner (and per informed
  copy) deleted on the PE after a destroy, for the life of the run, and does
  not migrate with the element: a late attach that reaches an element whose
  destroyed channel object it deleted before migrating aborts in
  `CkDeviceChannelControl` with the message naming `arriving()`.

## Tests

No CI job runs a channel. `.github/workflows/reconverse-cuda.yaml` builds
`./build charm++ <target> cuda -j4 -g` on x86_64 and arm8 and compiles
`examples/charm++/cuda` (which includes `gpudirect/chantest` and
`gpudirect/jacobi3d`) and `benchmarks/charm++/cuda` (`gpudirect/channel`); it
runs nothing, its path filter includes `src/ck-core/ckdevicechannel.*` and the
core files with CUDA-only channel code, and it is advisory, not a required
check. It also compiles `tests/charm++/cuda/chanattach` and
`tests/charm++/cuda/chanrestart`. `reconverse-hip.yaml`,
its HIP counterpart (also advisory), builds with `amd`, so it compiles
`ckdevicechannel.C` as a HIP build, and compiles both tests as well.
`reconverse-ci.yaml` builds without CUDA, where `ckdevicechannel.C` compiles to
nothing. The `gpudirect` examples are left
out of `make test` on purpose and carry `test` rules for running by hand.

`examples/charm++/cuda/gpudirect/chantest` is the channel test. Two array
elements put into each other's channel every iteration and verify what arrived;
every run ends with `destroy` on both channels, checks that no sender's copy
still holds a resolution (and, without `-a`, that both were told of the
destroy), and prints PASS at quiescence. Modes: `-l` (the elements swap PEs
every few iterations; receivers reopen in their pup), `-a` (puts run free while
receivers migrate from their arrival handler, so some puts are staged), `-q`
(each iteration ends by quiescence, which checks that the protocol messages,
notes and credits are counted), `-r` (attach before the first put), `-d N -u
us` (filler elements keep each PE's scheduler queue deep), `-w S` (the first
release is held for S seconds; with S of 35 or more, two quiet 10 s periods
pass and the stall check probes the owner), `-b K` (K puts per step with no
stream, from a source a 10 ms kernel on another stream writes, so every copy
must wait for that kernel; with `-S` the puts name that stream instead; `make
test-batch`, part of `make test`, runs both and checks every PE's `CHAN-STATS`
line: no batched copy without a stream, and, built with CUDA 12.8 or later,
batched copies with `-S`; one host only), six scripted modes in which
element 0 keeps a put's note without taking it, as a receiver whose SDAG waits
for the tag does, and every step waits for a reply or for quiescence (a
quiescence before a step's reply aborts, naming the phase and the reply it
waited for): `-H` (the
sender migrates, `-m N` times, with direct put 2 untaken; put 3 must wait for
put 2's release), `-B` (as `-H`, then the receiver migrates and its closing is
acknowledged blind, which the receiver's `unseenBytes()` must report as
`SIZE_MAX`), `-Z` (put 2 has zero bytes and the receiver migrates before
taking it; puts 3 and 4 must complete), `-Y` (`-Z`, then the sender
migrates) and `-K` (the receiver migrates and the sender's live copy
acknowledges with put 2's size; the sender migrates; the sender attaches and
migrates at once, and the migration waits for the attach's answer, so the
receiver has answered a copy that then leaves its PE, and a pack of the sender
before the answer fails the run; the receiver migrates again and its closing
is acknowledged blind on the PE the sender left; put 3's resolve must name put 2, the put holding the buffer, as
`replyResolve` takes it from `landed_seq`) and `-G` (one process only: the
receiver migrates away and back with put 2 untaken, so put 3, of zero bytes,
is staged; the release of put 2 reads it at once and sends its DONE before put
2's credit, and the receiver's inline arrival callback has the sender make put
4 between the two; that credit must not issue put 4 while put 3 is in the
buffer, the count check in `onCredit`), `-W` (element 0 replaces its idle
copy with a second channel and puts through it), `-Q` (a quiet step every few
iterations after quiescence, with `+balancer RotateLB`: both elements migrate
at each, and the next puts find the receivers again), `-L` (element 0 is pinned
with `setMigratable(false)` for a first quiet step, so only its receiver
migrates and its copy is closed; after `done` it attaches, PE 0 holds the
lookup back and hands it on as the second step starts, and it must pass), and
fourteen expected aborts: `-A` (as `-L`, but element 0 puts, staged, and the
announce handed on inside the step must abort, M147), six `-E` rows (element 0
makes a channel call in its `ckJustMigrated` at a quiet step; `-C` picks the
call: `release()` (the default), a put, `attach()`, `destroy()`, a new channel,
or the destructor of a copy that took the ownership over),
`-x` (a second sender), `-e` (a put after the destroy), `-c` (a put through the
original of a copied channel), `-n` (a nodegroup puts from PE 0, then from PE
1), `-o` (a nodegroup puts from PE 0, then PE 1 assigns over its copy), `-R`
(the receiver sends its channel again and the sender assigns it over its copy)
and `-D` (the sender puts and assigns over its copy in the same entry method);
`-n` and `-o` need one process with `+p2`. `make test-abort` (part of `make
test`) runs the fourteen and checks each abort's message; under `TESTRUN_PROCS=2`
it counts `-n` and `-o` as skipped. `jacobi3d -k` uses one
channel per neighbour and iteration parity;
`benchmarks/charm++/cuda/gpudirect/channel` measures latency and rate against
`nocopydevice` sends.

`tests/charm++/cuda/chanattach` checks the request hold (cell M132
migrateMeCkChannel), in three processes of two PEs (`+pe 6`). The receiver
migrates, PE 2 (its old PE) spins on a flag, and the sender attaches, so its
request waits on PE 2; it then calls `migrateMe` and sends itself a message,
queued behind the migration. With the hold the message runs on the old PE with
the migration deferred (`pendingMigrateTo`), and the main chare ends the spin;
the answer releases the hold, the sender migrates, and puts 2 to 4 must
complete with their data checked. Without the hold the message runs on the new
PE and the run fails, naming the cell (`-variant 2` at its check of the
element's holds); a run whose request did not wait on PE 2 aborts with "did
not reach the case" instead. `-variant 1`: the receiver
migrates once more before put 3. `-variant 2`: the sender attaches in its
`ckJustMigrated`, which must raise its migration holds. `-variant 3`: the
receiver destroys its channel after migrating, so the answer is the NOACK
closing, which must release the hold; the sender lands with `isDestroyed()`.
`-variant 4`: the sender's put 2 is staged (its copy was closed) while its
lookup waits on PE 2, and in the put's done callback the sender assigns an
empty `CkChannel()` over its copy, which must not abort and must release the
lookup's hold: the receiver reads put 2, its answer is dropped, and the sender
must then migrate. `-variant 5`: the same, but in the done callback the sender
calls `migrateMe`, which waits for the hold, and a message queued behind it
deletes the element; put 2 must still be read and verified. `chantest -G` reports whether put 4 was queued, and
says it did not reach the case when put 3's DONE was handled after put 4 was
made (possible under `+randomized_msgq`).

`tests/charm++/cuda/chanrestart` follows the manual's instruction for a
restart: run 1 exchanges a channel between two elements on two PEs, makes two
puts and writes a disk checkpoint; run 2 restarts on the same PEs, and the
receiver constructs its channel again, which gets the restored copy's id (the
first channel made on PE 1 in each run); the sender assigns it over its
restored copy and makes two more puts, all with their data checked. The test
prints the ids and fails with "did not reach the case" if they differ. Without
the reset of `send_seq` at a checkpoint's unpack, run 2 aborts in `operator=`.

`doc/release-testing.md`, run 6, is where these run before a release:
`chantest -a +pe 2`, 25 times per layout with `CHARM_CHANNEL_STATS=1`, in one
process (tier 0), two processes on one host seeing both GPUs (tier 1), two
processes on one host each seeing only its own GPU (tier 2, with staged puts
read through the registration request), and two hosts with one process each
(tier 2 between hosts). Run 6 also runs `chanattach` with `-variant 0` to `5`
three times each, in three processes on one node; `chantest -W` and `make
test-abort` (`-R` and `-D` among its expected aborts) in one process and in two;
and `chanrestart`'s two runs in one process and in two.

## Where in the source

- `src/ck-core/ckdevicechannel.h`: `CkDeviceChannelEndpoint`, `CkChannelEvent`,
  `CkMem`, `CkPutOpts`, `CkChannel` (fields grouped by role), `CkPut`,
  `CkDeviceEndpointGet/Put/Forget`, the handler declarations,
  `CkDeviceChannelInit`, `CkDeviceChannelControl`,
  `CkDeviceChannelsBeforeMigrate`, `CkDeviceChannelsPack`,
  `CkDeviceChannelsMigrationDropped`, `CkDeviceChannelBatchFlush`,
  `CkDeviceChannelQuietEntry`.
- `src/arch/cuda/hybridAPI/hapi_impl.cpp`: the vendor calls the channel makes
  through hapi (`hapiAllocationBase`, `hapiPointerDevice`,
  `hapiMemcpyBatchAsync`).
- `src/ck-core/ckdevicechannel.C`, in file order: the endpoint transport
  (`chan_ipc`, `view`, `releaseView`, `mode`, `chan_reg`, `chanRegisterLocked`,
  `open`, `close`, `registration`, `chanIssueGet`, `chanRead`); the CkDyn
  endpoint transfers (`endpointAskRegistration`, `device_endpoint_reg_req_bridge`,
  `device_endpoint_reg_rep_bridge`, `device_endpoint_put_bridge`,
  `device_endpoint_ack_bridge`, `CkDeviceEndpointGet/Put/Forget`); the
  protocol messages (`DeviceChannelCredit`, `Probe`, `Closing`, `CloseAck`,
  `Done`, `Resolved`), the per-PE tables and `chanSendControl`; shared memory
  (`ChanShmArea`, `chanShmMap`, `chanShmAllocCredit`, `chanShmReadCredit`,
  `deviceChannelShmNoteFn`, `deviceChannelShmPoll`); the stall check
  (`device_channel_probe_bridge`, `deviceChannelWatch`); `CkDeviceChannelInit`,
  `deviceChannelLateInit`, `deviceChannelToken`, `chanCheckSenderPe`; the Converse handlers
  (`device_channel_credit_bridge`, `closing_bridge`, `closeack_bridge`,
  `done_bridge`, `resolved_bridge`); `deviceChannelRecordSend`,
  `deviceChannelSrcDoneFn`; the batch (`deviceChannelBatchDoneFn`,
  `deviceChannelBatchFlush`, `deviceChannelBatchAdd`,
  `CkDeviceChannelBatchFlush`); `chanCheckNotQuiet` and
  `CkDeviceChannelQuietEntry` (Quiet steps); `CkChannel` (constructors, `takeOver`,
  `checkLive`, destructor, `retire`, `open`, `reopen`, `destroy`,
  `startDestroy`, `destroyCheck`, `sendClosing`, `event`, `checkOneSender`,
  `replyResolve`, `retireCreditSlot`, `pollShmCredit`, `release`,
  `closingForMigration`, `migrationDropped`, `onCloseAck`, `describeStall`,
  `packForMigration`,
  `put`, `arriving`, `noteHolder`, `attach`, `requestResolve`, `onResolved`,
  `onClosing`, `sendCloseAck`, `onSrcDone`, `onDone`, `onAnnounce`,
  `startPull`, `onPulled`, `issue`, `issueStaged`, `onStagedDone`,
  `creditedPut`, `onCredit`, `pup`); `CkDeviceChannelControl`,
  `CkDeviceChannelsBeforeMigrate`, `CkDeviceChannelsMigrationDropped`,
  `CkDeviceChannelsPack`.
- `src/ck-core/cklocation.C`, `cklocrec.h`: the migration holds
  (`migrationHolds`), the deferred migration in `CkLocMgr::emigrate` and its
  drop there, and the resume message and put-back in
  `CkLocRec::noteMigrationRelease` and `resumeDeferredMigration`.
- `src/ck-core/ckarray.ci`, `ckarray.C`: `ArrayElement::ckDeviceChannelControl`,
  `[expedited]`.
- `src/ck-core/init.C`: handler registration, `CkDeviceChannelInit`,
  `CkRdmaDeviceExit`.
- `src/ck-core/ck.C`: `CkCallstackPop` flushes the batch.
- `examples/charm++/cuda/gpudirect/chantest`, `jacobi3d`;
  `benchmarks/charm++/cuda/gpudirect/channel`.
