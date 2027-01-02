# Zero-copy post API: tags per object, migration and checkpoint rules

Written 2026-12-10 with the post API rules (Kale's decisions Z1, Z4, Z5, Z13,
Z14 and Q53 in the post API review), revised 2026-12-11 for decisions Q55 to
Q58, Q72 and Q74, 2026-12-13 for Q78 (point to point only), and 2026-12-14 for
Q90 (the registration modes of a posted buffer are ignored). Files: `src/ck-core/ckrdma.C` (the PE-level match and post,
and the section "Zerocopy Post API: rules" at its end), `src/ck-core/init.h`
(the tables), `src/xlat-i/xi-Entry.C` (the calls the generated post entry code
makes), the hooks in `cklocation.C` (`emigrate`, `pupElementsFor`,
`_migrateResumeHandler`, `flushLocalRecs`, `~CkLocRec`), `ckarray.C`
(`ArrayElement::ckDestroy`, `~ArrayElement`) and `ck.C` (`~Chare`), and the
disk checkpoint's wait in `ckcheckpoint.C`. The node-level calls
(`CkMatchNodeBuffer`, `CkPostNodeBuffer`) are not covered here.

## Point to point only

The post API is point to point (decision Q78). Every proxy form that charmxi
generates without an element (array, group and nodegroup broadcasts, group
sends to a list of PEs or a `CmiGroup`, section multicasts) calls `CkAbort`
for an entry method with `nocopypost` parameters, at the start of the
generated marshalling code (`ParamList::size` in `xi-Parameter.C`), before any
message is allocated. The same is done for an entry method with `nocopy`
parameters in a section multicast, and in a group send to a list of PEs or a
`CmiGroup` (`Entry::genGroupDefs` in `xi-Entry.C`): those sends skip
`CkRdmaPrepareZCMsg`, which a `nocopy` message needs. The check is made at run
time on the sender rather than by omitting these forms, as charmxi does for
`[sync]` and `[local]` entry methods, so that the error names the entry method
and the alternatives instead of being a C++ "no member" error (issue
charm#4484 proposes omitting them). A constructor with `nocopypost`
parameters, and a group, nodegroup or array constructor with `nocopy`
parameters, is a charmxi error (`Entry::check`), and so is an `[inline]` or
`[local]` entry method with zero-copy parameters: such entry methods take plain
parameters only (P88 inlineLocalNocopy). So the only post message is `CMK_ZC_P2P_RECV_MSG`, and every `NcpyEmInfo` of the post API has
mode `P2P_RECV`.

## Tables keyed by object

A point-to-point post message runs its post entry method first, which calls
`CkMatchBuffer` for an operation, and the receiver calls `CkPostBuffer` with
the same tag before or after. The two per-PE tables are `CkPostTable`s
(`init.h`): a map from the receiving object to a map from the tag to the entry,
so an object's entries are found without a scan of the PE's. An object's inner
map stays when it empties, until `eraseObj` at the object's pack or deletion,
and the count `n` of entries keeps `empty()` exact in constant time:

- `ncpyPostedReqMap` (`ObjTagPostMap`): operations of delivered messages that
  wait for a buffer, with the time of the match (`CkPostWaiting`);
- `ncpyPostedBufferMap` (`ObjTagBufferMap`): posted buffers that wait for a
  message.

The object of a match is the one the message was delivered to: the generated
code passes `impl_obj` to `CkRdmaAsyncPostPreprocess`, which stores it in the
message's `NcpyEmInfo::recvObj`. The object of a post is the current one,
`CkPostCurrentObject` (`ckpersistent.C`): the element a runtime call is made
for (`CkPersistentScope`, set around `ckJustMigrated`, `ResumeFromSync` and the
other `callMethod` calls), else the running object unless it is one of the
runtime's groups (an array element never is, so its type is read from the chare
table instead of a `dynamic_cast`) or not yet constructed. None aborts. A
`[threaded]` entry method's object is the running object after each resume
because every chare kind adds `CkChareThreadListener` (`ck.C`), which pushes the
object at a resume and pops it at a suspend: `Chare`, `Group` and `IrrGroup`
(nodegroups) through their `CkAddThreadListeners`, and `CkMigratable` with or
without load balancing.
`CkPostBuffer(buf, n, tag, obj)` names the object explicitly; CkIO's
`ReadAssembler` uses it, since its posts are made inside `Ck::IO::read`, called
by another object.

## One transfer path

Every operation of a post message is transferred by `postTransferOp`
(ckrdma.C). A late post (`CkMatchBuffer` in the post entry method,
`CkPostBuffer` before or after) calls `CkPerformRget` at the match or the post
that finds the other half; it reads the message's descriptors up to that
operation's and calls `postTransferOp` for it. An inline post, where the post
entry method sets every buffer pointer itself, reaches
`CkRdmaIssueRgets(env, ptrs, sizes, post)` from the generated code, which calls
`postTransferStarts` once and then reads the message once, calling
`postTransferOp` for each operation in order (`PostWalk` reads the header and
the transfer mode once per walk). After the transfer `postTransferOp` rewrites
only the operation's own descriptor, and in it only `ptr`, which the regular
entry method reads.

The size rules (charm#3989) are checked by `CkPostCheckSize`, for
host posts in `postTransferOp` and for device (`nocopydevice`) posts in
`CkRdmaDeviceIssueRgets` (ckrdmadevice.C); every violation is a `CkAbort` in
every build. In the inline host form and the device form, the posted size is
computed from the length parameter, the same expression the sender used, so
it differs from the source's only if the post entry method wrote the length
parameter: these forms set only the pointer, and a posted size that differs
aborts with a message that names that rule, the entry method, the operation
index and both sizes. A late post (`CkPostBuffer`, `CkPostNodeBuffer`) states
its size explicitly and must be at least the source's: a smaller one aborts
(the message also names the tag), and a larger one receives the source's
bytes: the destination buffer is built with the source's size, so the memcpy,
the RDMA get and the registration of the posted buffer cover only those bytes,
and the rest of the posted buffer is left untouched. On the device path the
copies (`hapiMemcpyAsync`), the RDMA get's buffer and `DeviceRdmaOp::size` use
the source's size. The regular entry method gets the sender's length: the
generated code unpacks it from the message again for that delivery (for an SDAG
`when`, into a new closure). Posted sizes pass through
`int`, so a source larger than `INT_MAX` aborts before the comparison ("posts of
2 GiB or more are not supported"). CkDyn posts, host and device, require equal
sizes (`zcCheckPostLen`, ckdyn.C); device ones also pass through
`CkPostCheckSize`, so a device slot of 2 GiB or more aborts.

The registration modes of a posted buffer (`CkNcpyBufferPost::regMode` and
`deregMode`) are ignored (decision Q90). `postTransferOp` builds every
destination as `CK_BUFFER_UNREG`, as the Send API's receive side does;
`performEmApiRget` registers it before an RDMA get, a memcpy does not, and
`CkRdmaEMAckHandler` (`deregisterDestBuffer`) releases it when the get completes.

A memcpy transfer is done inside the call, and the call that completes the last
operation retypes the message `CMK_REG_NO_ZC_MSG`, frees the `NcpyEmInfo` and
enqueues the regular entry method (`enqueuePostCompletion`). An RDMA get is
issued in the call, and `CkRdmaEMAckHandler` completes the message after the
last get. The count of completed operations (`NcpyEmInfo::counter`) is a
`std::atomic<int>`, updated with `fetch_add` (acquire-release) at both places:
two completions of one message can run on different PEs at once, even with one
LCI device and default flags. A get from a registered source completes inside
the progress call of the PE that polls the device, and a get from a
`CK_BUFFER_UNREG` source completes as an `EM_ACK` message that `_ncpyAckHandler` handles on the
destination PE, outside the device's progress lock. `+lci_ndevices` above 1
and the PEs of a node-level post add more such cases. (`+backend_poll_thread
k` starts no thread: it selects which PE ranks call progress.) The
completion whose increment returns `numOps` completes the message; the others
read nothing of the `NcpyEmInfo` after their increment. Until then the message
stays `CMK_ZC_P2P_RECV_MSG`; whether the runtime frees a message after its post
entry method is decided before that entry method runs.

## Tracking a message: `PostMsg`

Per PE, `PostPe::msgs` maps a point-to-point message's envelope to a
`PostMsg {obj, info, started, rec, po, slot}` (`po`: the object's `PostPe::objs`
entry; `slot`: the message's index in that entry's list, so `messageEnds`
removes it by swapping with the last one and updating that one's slot) from its
first wait in `ncpyPostedReqMap`
(`postMessageWaits`) or the start of its transfer (`postTransferStarts`, called
before `CkPerformRget` and in `CkRdmaIssueRgets`) until the generated code
delivers its regular entry method and calls `CkRdmaPostDelivered`.
`PostPe::objs` keeps, per object, its tracked envelopes and how many have a
transfer started, so the checks at a migration or a destruction take constant
time for an object with none. A `PostMsg` counts as a migration in progress for
the disk checkpoint (`CkMigrationStarted` at creation, `CkMigrationFinished` in
`messageEnds`), so a checkpoint started while a message waits for its buffer or
its transfer is in flight is written after the message's regular entry method
(below, Checkpoint).

## Migration: one rule

Every migration of an element waits for the post transfers to it that are in
flight: a balancer's, under `+LBAsync` too, and the program's own `migrateMe`
or `ckMigrate` (Q57).

1. **The hold.** `postTransferStarts` takes `CkLocRec::noteMigrationHold` on
   the receiving element's record when the message's first transfer starts, as
   device channels do (ckchannel.md), and stores the record in `PostMsg::rec`.
   A device post takes the same hold (below, Device posts).
   `emigrate` finds `migrationHolds` above 0 and defers the migration
   (`deferMigration`). The message's `CkRdmaPostDelivered` releases it
   (`releaseHold`: `noteMigrationRelease`, which posts `MigrateResumeMsg` once no
   hold of any kind remains; the migration is never taken inline). A migration
   that waits longer than `+migration_hold_warn_seconds` is reported by the
   location manager's warning for every kind of hold (rescale.md, "Warning: a
   migration that waits for its holds"), which names the entry methods of the
   messages holding it through `CkPostHoldEntries`; `PostPe::held` counts the
   holds.
2. **Pending.** `migrationPending(obj)` is true while the record's migration
   is deferred (`pendingMigrateTo`) or its resume message is queued
   (`resumePosted`). The generated post entry code first calls
   `CkRdmaPostHeldBack(env, impl_obj)`: a point-to-point message to a pending
   element is kept in `PostPe::heldBack[rec]`, counted for quiescence detection,
   and its post entry method does not run. So no new message's transfer starts
   while the migration waits. A match that already waited when the migration was
   deferred, and whose buffer the element posts meanwhile, starts on this PE and
   holds the migration too; there are finitely many such matches, so the wait is
   bounded.
3. **The element stays.** `_migrateResumeHandler`, after
   `resumeDeferredMigration`, calls `CkPostMigrationResumed(rec)` when the
   record is still here, of the same life, and no longer pending (the element
   called `ReadyMigrate(false)`, so the migration waits for its next safe
   point): kept messages are delivered again to this PE
   (`CkArrayManagerDeliver`). So does one whose request a later request to
   stay replaced. A resume message that finds `resumePosted` cleared delivers
   nothing: a later request is still pending, or another message took the
   request (ckchannel.md, "The receiving element"; charm#4463).
4. **The pack.** After `ckAboutToMigrate`, `CkPostPackElement` for each
   element of the record:
   - a transfer started since the wait aborts: it began in `ckAboutToMigrate`
     (Kale's decision Q72; programs post in `ckJustMigrated`). The test reads
     `PostPe::objs`, since a single-operation transfer has already left the
     tables;
   - kept messages are sent after the element (`CkArrayManagerDeliver` to this
     PE, which finds the element gone and forwards them); their post entry
     method runs at the new PE;
   - a message whose match waits for a buffer goes with the element (Q55):
     its operations (index, tag, registration modes) are taken out of
     `ncpyPostedReqMap`, its `NcpyEmInfo` freed, its tracking ended and its
     envelope packed (`CkPackMessage`) into `PostPe::carry`;
   - the element's posted buffers are dropped: the pack frees them.
5. **The migration message.** `pupElementsFor`, at a migration, calls
   `CkPostPupElement` after the persistent family's entries: the number of
   carried messages, then for each its envelope's bytes, its operation count
   and its matched operations. The unpack copies the envelope
   (`CkUnpackMessage`), makes a new `NcpyEmInfo` for the new PE
   (`CkRdmaAsyncPostPreprocess`, which reads the transfer mode again) and calls
   `CkMatchBuffer` for each operation, so the match waits there for the
   element's post; the post entry method does not run again. The element's
   re-post in `ckJustMigrated` matches it. The re-posting itself is not
   tracked (Q56).

**Device posts.** A `nocopydevice` message has no `NcpyEmInfo` and no late
form: its post entry method sets every pointer, and `CkRdmaDeviceIssueRgets`
(ckrdmadevice.C), called by the generated code with the receiving object,
copies the message into the one that will carry the regular entry method and
calls `CkRdmaDevicePostStarts(copy, obj)` before it issues any transfer. That
tracks the copy as a `PostMsg` (`info` null, `started` set) through the same
`transferStarts` as a host post, so the element's record is held in every
device mode: a device-to-device copy in the process (MEMCPY, and a sender
without a location for the element, `CK_DEVICE_DEST_UNKNOWN`, whose receiver
turns out to be in its process), a copy out of the sender's communication
buffer (IPC) and a network get (RDMA). Each mode's completion
(`CkRdmaDeviceRecvHandler`, `deviceUnknownDestCopied`) enqueues the copy with
`enqueuePostCompletion` once all its buffers have landed, and the generated
regular entry method calls `CkRdmaPostDelivered`, which releases the hold as
for a host post. The hold covers the receiving element; the sender keeps its
source buffer until its callback, as before. A generated `[exclusive]`
nodegroup entry method whose node lock is taken re-sends a copy of the
message and frees the original, so for a post or device entry its wrapper
calls `CkRdmaPostDelivered` on a `CMK_REG_NO_ZC_MSG` delivery before it
copies it (a host post's regular delivery and a device copy alike; test
`zerocopy/zc_post_exclusive`). Two differences from a host post:

- A device message delivered while the element's migration is pending is not
  kept back (`CkRdmaPostHeldBack` is for host messages): its post entry method
  runs on the present PE and its transfer holds the migration too (Kale's
  decision Q87; `d2dtest -m`, round 2). A kept device message would be
  forwarded after the element, and a device message that reaches a process
  other than the one its sender named aborts (`CkRdmaDeviceIssueRgets`). The
  wait is bounded by the device messages sent to the element before the
  program stops sending (the AtSync step, or the program's own order around
  `migrateMe`). Under `+LBAsync` or MetaLB the element keeps running while its
  migration waits, so a steady stream of device messages delays the migration
  until its senders stop; to be revisited with message-based regions (the
  cloud spiral).
- CkDyn delivers the regular entry method itself, not through generated code:
  its device slots (`zcDeviceIssue`, ckdyn.C) pass the running object
  (`CkPostCurrentObject()`: the `ArrayElemDyn`, `ChareDyn`, `MainchareDyn`,
  `GroupDyn` or `NodeGroupDyn` that `CkInvokeEP` pushed) to
  `CkRdmaDeviceIssueRgets`, and `zcArrive` calls `CkRdmaPostDelivered` on the
  second delivery, the `CMK_REG_NO_ZC_MSG` copy, before the binding's hook,
  both from `dispatch` and from `CkDynMgr::deposit` (a future value with a
  device slot, whose receiving object is the `CkDynMgr` branch). Only an
  `ArrayElemDyn` has a record to hold; for the others the call ends the
  tracking. An exclusive `NodeGroupDyn` entry whose node lock is taken
  re-sends a copy of the message without reaching `dispatch`, so
  `NodeGroupDyn::callEntry` calls `CkRdmaPostDelivered` on the device delivery
  before it copies it. The tests are `ckdyntest`'s `device/migrate` and
  `device/future` phases, and its `migration_counts` phase, which checks that
  every migration counted as started has finished.

The location manager's own device post, `CkLocMgr::immigrateGPU` (the device
half of a migration, received by the location manager group), is tracked like
any object's post but takes no hold: a group branch has no record. It counts as
a migration in progress for the disk checkpoint until its regular entry method,
as the element's migration does anyway.

**A message with several buffers (Q74).** An element does not call AtSync() or
migrateMe() while a message with several nocopypost buffers has some of its
buffers posted and others not. Between AtSync() and ResumeFromSync(), the
buffers of one multi-buffer message are all posted or none, whether or not the
message has arrived: a buffer posted before the message arrives starts its
transfer when the message comes. A message whose first transfer
has started holds the element's migration until all its buffers are filled, so
a buffer held back until after the migration (ckJustMigrated or
ResumeFromSync) is never posted. `postPoll` reports such a message with its own
warning (below).

## Destruction

- `ArrayElement::ckDestroy` calls `CkPostElementDestroyed`: a started message
  to the element aborts, with its own message when the whole array is being
  destroyed (a network get can still write into the deleted element). Waiting
  and unstarted posts and matches are dropped quietly (below).
- `~ArrayElement`, while the element's record is still linked, calls
  `CkPostElementGone`: any started transfer of the element would end there and
  release its hold, since the record stays for bound elements (as
  `CkPersistentElementDestroyed` does for step holds); every deletion with a
  transfer in flight aborts first, so none is expected. Messages kept for it
  are freed.
- `~CkLocRec` calls `CkPostRecGone`, which in builds with error checking
  aborts if a `PostMsg` still names the record or messages are still kept for
  it: a record dies after its last element's `~ArrayElement`.
- `~Chare` calls `CkPostObjectGone`. A started transfer here belongs to a
  plain chare deleted with a transfer in flight, by `ckDestroy` or by `delete
  this` (both allowed by the manual), and aborts (Q58); a plain chare's type
  is read from the message's entry method, since `ckGetChareType` has none.
  User group and nodegroup branches are not destroyed (`IrrGroup::ckDestroy`
  aborts). Then
  the object's posted buffers and waiting operations are dropped, its waiting
  messages freed and its `PostPe::objs` entry erased.
- `CkLocMgr::flushLocalRecs`, which an in-memory checkpoint rollback uses to
  remove every array element (`CkMemCheckPT::removeArrayElements`; also
  `CkRemoveArrayElements`), runs under `CkPostRemovalScope`: a transfer in
  flight then aborts with a message that names the removal of array elements
  (in-memory checkpoint rollback) and the post API, a combination that is not
  supported (feature-combination guideline G2: refused with one check and one
  message, since a quiet removal would leave a get writing into a freed
  element). The program's exit drops nothing explicitly.

## Quiescence

A post hold needs no count of its own. From the start of a transfer to its
regular entry method the transfer is counted: a get by `zcQdIncrement`, a
copy's completion by the `QdCreate` before it is enqueued; the regular entry
method releases the hold, and `noteMigrationRelease` counts the resume message
before that entry method has finished. (The persistent family counts its step
holds because their release comes from a poll after the transfer's completion
was processed; persistent-family.md, Step holds.) A kept message is counted
from `CkRdmaPostHeldBack` until it is delivered again or freed.

## Checkpoint

`CkCheckpointWriteMgr::MigrationCounts` counts migrations again while some
are in progress (`started != finished`), after a delay that starts at 0.05 ms
and doubles up to 100 ms, as the wait for a load-balancing step does. The
counts' broadcasts and reductions would otherwise run back to back and keep
quiescence detection from finding the quiet it needs, which a program that
posts its buffers from a `CkStartQD` callback waits for. After 10 s it prints
one line saying the checkpoint waits for migrations in progress.
`CkCheckpointMigrationWaits()` returns how many such delayed counts there were
(tests).

## Warnings

`postPoll`, a `CcdCallFnAfter` timer on while a match waits, every
`min(1 s, warn/2)`, reports, after `+zc_post_warn_seconds` (10 s) and then
every 60 s, an operation in `ncpyPostedReqMap` that has waited that long: a message with
  a transfer already started whose element's migration is pending gets the Q74
  warning, naming the element, the message's entry method and the rule above;
  any other gets the Z5 warning, which says that a migration drops an object's
  unmatched posts, to be posted again in `ckJustMigrated`.

It flushes stdout after printing.

A migration that waits for a post transfer in flight is reported by the location manager's shared warning (`CkLocRec::deferMigration`, `holdPoll` in `cklocation.C`; see `rescale.md`), after `+migration_hold_warn_seconds` (5 s) and then every 10 s; `CkPostHoldEntries` gives it the entry methods of the element's messages with transfers in flight. `postPoll` prints no warning of its own for it.

## Testing hooks

- `CkPostTestParkCompletions(true)` keeps each point-to-point completion
  (`enqueuePostCompletion`, host and device) on its PE until
  `CkPostTestParkCompletions(false)` enqueues them, so tests keep a transfer
  in flight across a migration or a checkpoint's start without a delay.
- `CkPostCountsForTest()`: this PE's counts of holds, releases (and those made
  while a migration waited), kept messages (delivered here or sent after their
  element), carried matches (out and in), and the three warnings.

Tests: `tests/charm++/zerocopy/zc_post_rules`, one mode per rule; each mode
that passes checks every count rather than timing. Device posts:
`tests/charm++/cuda/d2dtest -m` (check 9), on a GPU machine only.

## Tests

The post API's tests (`zc_post_rules`, `chare_post`, `zc_bcast_abort`,
`post_early_late` in `zc_post_async`) start their main `.C` file with a fixed
header:
`// Covers:` names the functions in `src/` the test reaches (continued on
`//   ` lines), `// Rules:` the rule each mode checks, and `// From:` the PRs
and issues that added or extended the test. The tests to run before changing
a function, including names on continuation lines:
`grep -rn -A8 "^// Covers:" tests/ | grep -w CkPostBufferInternal`.

## Combination with other features

The tests are modes of `tests/charm++/zerocopy/zc_post_rules`.

Supported:
- blocking AtSync with a balancer: transfers hold the migration (`hold_lb`).
- `migrateMe`: waits for transfers in flight (`hold_me`, `held_back`, `stay`, `carry`, `pair_pending`).
- `+LBAsync`: the same hold (`hold_lb +LBAsync`).
- MetaLB: the same hold at the steps it balances (`hold_lb +MetaLB`).
- device posts with `migrateMe` and with AtSync and a balancer: the same hold,
  in every device mode (`cuda/d2dtest -m +balancer RotateLB`, and CkDyn device
  slots in `ckdyntest` `device/migrate`; GPU only: CI builds d2dtest and does
  not run it, and ckdyntest's device phases print SKIP on a build without CUDA
  or HIP), for a migration within a process, and for a migration to another
  process when no sender has the element's old location (below, Known limits;
  with `CMK_GLOBAL_LOCATION_UPDATE`, every AtSync migration).
- disk checkpoint: written after waiting and in-flight messages complete (`ckpt`, `ckpt_qd`).
- whole-array destruction with waiting or unstarted posts and matches: dropped quietly (`whole_array`).
- bound arrays: a hold is on the shared record; destroying one bound array leaves none there (`whole_array`), and the surviving array can migrate afterwards (charm#4460, fixed; `tests/charm++/bound_destroy`).

Supported with a rule:
- messages with several buffers around AtSync: post all or none (Q74); warned, not checked (`partial`, `two_ops`).
- rescale (shrink/expand): by mechanism, once rescale waits for migration holds (lb-strats C2a-2); no test yet.

Refused (abort with a message):
- in-memory checkpoint rollback (removal of array elements) with a transfer in flight (`rollback_remove`).
- whole-array destruction with a transfer in flight (`whole_array_started`).
- a transfer started in `ckAboutToMigrate` (Q72; `about_to_migrate`).
- `ckDestroy` of an element, or `ckDestroy`/`delete` of a chare, with a transfer in flight (`destroy`, `chare_destroy`, `chare_delete_this`).
- a broadcast or section multicast to a `nocopypost` entry method, at the sender (`zc_bcast_abort`).

Not yet considered:
- the node-level calls (`CkMatchNodeBuffer`, `CkPostNodeBuffer`): no test.
- device posts under `+LBAsync` and MetaLB: the same hold, no test; a stream
  of device messages delays the migration until its senders stop (above,
  Device posts).

## Known limits

- A device post message that reaches an element after it migrated to another
  process aborts (`CkRdmaDeviceIssueRgets`: the sender named the process,
  "Destination process does not match the one the sender determined"). The
  location table is per process and only the processes the element left and
  reached learn of a migration, so the message comes from a sender in a third
  process that still has the old location. `d2dtest -m` round 4 sends from such
  a sender (the previous process) after RotateLB's step; with 3 or more
  processes it aborts there (an expected abort, README.txt). Workaround: build
  Charm++ with `-DCMK_GLOBAL_LOCATION_UPDATE=1`, which the manual already
  requires for migrating GPU applications (the note on GPU load balancing and
  "Global Location Update"): every process then learns the new locations at
  each load balancing step. With it, migrations must happen at AtSync
  (`migrateMe` and `+LBAsync` are not supported in that mode), so AtSync
  migration of device post receivers across 3 or more processes works with
  that build (not run for this change). The general fix, in the device send
  path, is a follow-up of charm#4459.
- `CkPostTestParkCompletions` acts on the PE that handles the completion; with
  completions handled by another PE of the process it may not keep them.
