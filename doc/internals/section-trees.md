# Section multicast trees: build, rebuild, free

How `CkMulticastMgr` (`src/ck-core/ckmulticast.C`, `.h`, `.ci`) keeps the
spanning tree of an array or group section alive across element migration,
and when it frees a tree it has replaced. The user-facing side (section
proxies, delegation) is in the manual.

## Entries

Every PE in a section's spanning tree holds one `mCastEntry` per tree it
takes part in. The entry records its parent (`parentGrp`, null at the root),
its children (`children`, one `CkSectionInfo` per child entry on another
PE), the local members (`localElem`, or `localGrpElem` for a group
section), the root's id (`rootSid`), buffers for messages that arrive before
the tree is built (`msgBuf`, `packetBuf`), the reduction state (`red`), and
a flag: `COOKIE_NOTREADY` while the subtree is being built, `COOKIE_READY`
when the children have reported in (`recvCookie`, `childrenReady`), and
`COOKIE_OLD` once the tree is replaced.

Inside a tree, a cookie (`CkSectionInfo`) names an entry by PE and pointer:
`rootSid`, `parentGrp`, `children`, the cookie in a multicast message, and
the one a member takes from it (`CkGetSectionInfo`) and contributes with.

## The home PE and the proxy cookie

A section's root entry is always on the section's home PE, the PE where the
section was registered with the manager (delegation, `setSection`). It does
not follow the chare that owns the proxy; `resetSection` does nothing.
CkDyn sections follow the same rule one level up: a send from another PE
goes to the section's fixed `root_pe` in one hop (`ckdyn.md`).

The cookie in a section proxy (`CkSectionID::_cookie`) does not name an
entry. It names the section's record (`mCastRoot`) on the home PE, by PE and
pointer. The record holds `cur`, the current root entry, which a rebuild
replaces; `cur` is never an obsolete entry. A record is not freed, so the
proxy and every copy of it, made at any time and held on any PE, stay valid
while entries are replaced and freed. Records and entries start with
different tag words, so that `recvRedMsg` can tell a contribution made with
a copy of the proxy cookie (below); they are checked where a cookie is used
(`checkRoot`, `checkEntry`), so that a member's cookie given to `rebuild`
aborts with a message.

- **Multicast.** `sendToSection` on the home PE calls `sendFromHome`; on any
  other PE it sends the whole message to the home PE (`recvFromRemote`),
  which calls `sendFromHome` when the message's turn comes (see "Order of
  what a PE forwards" below). That one function applies the rebuild rule
  below, and `sendFromRoot` counts the multicast in the root's `injected`
  and hands it to the root, which copies it to each child (`recvMsg`, or
  `recvPacket` for a message above `split_threshold`) and delivers it to
  the local members (`sendToLocal`).
- **Reduction client.** `setReductionClient` stores a copy of the
  `CkCallback` in the root entry (`homeSectionClient`) and deletes the copy
  it replaces; the caller keeps its pointer. A null pointer stores none, and
  a result then goes to the callback of the contributions. The root sends a
  result through a copy of the stored callback, because a client that runs
  inline may set the next client. On another PE the callback is sent to the
  home PE (`recvSectionClient`), all sub-sections of a cross-array section
  in one message; it takes effect when the home PE handles the message, in
  the sender's order. A section over several arrays or several groups has
  one final reducer (`XArraySectionReducer`), made when the section is
  delegated (`initDelegateMgr`, `initGrpDelegateMgr`), so with no client its
  sub-sections' results are combined into one result for the callback of
  the contributions. Each sub-section's record
  holds it (`xred`) together with the stored callback the sub-section roots
  share (`xcb`), which deposits a sub-section's result with the reducer.
  Setting a client replaces only the reducer's final callback (`setFinalCB`;
  the reducer too sends through a copy), so sub-section results that are
  arriving are kept, and the reduction goes to the old client or the new
  one. A sub-section that was given a client of its own, through a proxy
  made from one `CkSectionID` of the cross-array proxy, keeps the shared
  callback undeleted and takes it back at the next cross-array client. Off
  the home PE a `call1Fn`
  callback (`CkCallback(Ck1CallbackFn)`), whose function would run on the
  home PE, and the `redClientFn` form abort; a `callCFn` callback is sent like any
  other and runs on the PE that made it. A proxy with no section sets
  nothing.
- `rebuild(CkSectionInfo&)`, valid only on the home PE, makes the next
  multicast rebuild the tree (it sets `needRebuild`); it does nothing while
  the tree is being built, or for a group section.
  `setSection(CkSectionInfo&)` aborts: a registered section has its tree.

### Contributions with a copy of the proxy cookie

A member may contribute with a copy of its section proxy's cookie
(`proxy.ckGetSectionInfo()`) instead of a cookie from `CkGetSectionInfo`, as
a program must whose section only reduces and never receives a multicast
(charm issue #3351). `contribute` sends such a contribution to the cookie's
PE, the home PE. There `recvRedMsg` sees that the cookie has no `home`, as
only a proxy's cookie, and hands the message to the record's `cur` as a contribution sent on from an old tree
(`sourceFlag` 0, `rebuilt` 0): it is counted only in `gcount`, and the root
completes the reduction (`mixTreeUp`) when every member has contributed.
The proxy cookie's `redNo` starts at 0 and each copy counts the
contributions made with it, so a copy is in step with the root only if it
was used for every reduction of the section; a copy that is behind, such as
one taken after reductions have completed, aborts in `recvRedMsg`. After a
restart from disk a copy is empty, like every cookie, and the member takes a
new one from the delegated-again proxy (`section_restart -copy`). The first
such contribution to reach a record prints a warning, once per section
(`mCastRoot::warned`).

Each member stores its own copy (for example a member variable assigned
from `proxy.ckGetSectionInfo()` once), taken before the section's first
reduction, and never contributes through a shared proxy such as a readonly
or a proxy held by a group: `ckGetSectionInfo()` returns a reference, and
`contribute` advances the `redNo` of the cookie it is given. Members that
share one copy give one reduction's contributions different numbers, so the
root never completes it; a copy taken again before the section's first
reduction completes counts its member twice in it, and one taken after
aborts (above). Sharing one copy, or taking a new copy later, stalls or
double-counts a reduction.

`recvRedMsg` refuses two kinds of contribution made with a copy. A copy of a
cross-array or multi-group section's cookie (the record has `xred`) names
only the first sub-section (`ckGetSectionInfo()` returns `_sid[0]._cookie`).
A contribution split into fragments (`nFrags` > 1) would never complete:
every copy message arrives with `sourceFlag` 0, so only `mixTreeUp` can
complete the reduction, and it reduces only the fragment of the last
message.

Cost: every member sends one message per reduction to the home PE and
nothing is combined on the way, so the home PE receives and reduces one
message per member. A reduction completed by `mixTreeUp` also sends
`updateRedNo` to every other entry of the tree (`sendRedNoToChildren`).

All members of one reduction must use the same kind of cookie. A tree entry
sends its partial result up only when all its local members and children
have contributed through the tree (`currentTreeUp`). A member that
contributes through the proxy cookie is never counted there, so its entry
holds the tree contributions of its subtree, the root's `gcount` stays short
of the member count, and the reduction stalls (#4670).

Test: `tests/charm++/section_proxycookie`, two sections whose members
contribute with copies of the proxy cookie, with no multicast, after one, or
after one before every round, several reductions in a row, while the members
migrate, and with one PE that starts with no element (`-skip`, the home PE or
another), in 1, 2 and 3 processes; it checks every result, that the warning
is printed once per section, that no multicast after a copy reduction goes
without the tree (`SimpleSend`; `rebuilt` 0 above), and that a late copy and
a contribution in fragments abort.
`tests/charm++/xarray_section_reduction -proxycookie` checks the abort for a
cross-array section. The cell ids are P63-P68 in
[feature-combinations.md](feature-combinations.md).

### Order of what a PE forwards

Reconverse does not order two messages from one PE to another, and
`recvFromRemote` and `recvSectionClient` are different entry methods. Each
`CkMulticastMgr` branch therefore numbers what it forwards to each home PE
(`seqTo[home]`), multicasts and reduction clients of all sections homed
there in one sequence. A branch runs only on its own PE, which the
forwarding paths assert, so the counter is that PE's. A forwarded multicast carries the sending PE and the
number in its cookie while in transit (`pe` and `redNo`; `val` is the
record); `recvSectionClient` takes them as parameters. The home PE handles
a forwarded operation only when its number is the next one from that sender
(`seqFrom[src]`, `inOrder`); one that arrives early waits in `early` as a
closure. CkDyn orders its section operations the same way (`ckdyn.md`,
"Order of section operations"). The counters are not pupped, like the
entries and the records.

Guaranteed:

- Multicasts sent on one PE to sections with one home PE enter their trees
  (`sendFromHome`) in the order sent.
- A reduction client set on a PE is in place before a multicast sent later
  on the same PE enters the tree, so the reduction the members contribute
  in answer to that multicast goes to that client, or to one set after it.

Not guaranteed:

- Any order between operations issued on different PEs, the home PE
  included: an operation on the home PE takes effect inside the call, ahead
  of forwarded ones still on their way. A chare that migrates between two
  sends issues them on different PEs.
- The order in which a member receives two multicasts. Below `sendFromHome`
  each multicast is its own message to each child (`recvMsg`), one of
  `split_threshold` bytes or more goes through `recvPacket` messages even on
  the root's PE, and one sent while `needRebuild` is 1 goes to each member
  directly.
- A client and a contribution already on its way. Contributions travel
  through the tree, not through the numbered path, so a client set while a
  reduction is in progress may or may not receive that reduction.

Test: `tests/charm++/section_offhome` sets a new client and then multicasts,
from PEs other than the home PE, for an array section, a cross-array
section, a group section and a section whose proxy is a readonly used by
every PE, and checks which client receives each result. Its
`+randomized_msgq` lines fail when the home PE does not keep a sender's
order (a result at the previous client, "Did you forget to register a
reduction client?"). With two processes the cross-process round trip
usually hides a lost order; the `-near` line, with the members in the home
PE's process and 400 rounds, is the one that detects it there (20 of 20
seeds with the order switched off; with 40 rounds, 10 of 20). The same test covers the cross-array client set
while sub-section results are arriving, a client set from inside an inline
client, and the load balancer's record of a multicast sent off home.

## Rescale

A proxy's cookie, whose copies are anywhere in the program's data, names the
section by a pair that never changes: the address of its record on its first
home PE, and the number that PE's process had at the start of the run
(`_ckRescaleStartNode`; a process that joined has the next number no process
had before). `sectionHomes`, the same on every PE, gives for each such number
the PE that has its sections now; it is empty, and the number is the PE,
until a rescale changes the PEs. On that PE the record is at the address in
the cookie if the PE made the section, else in `inherited`.

A rescale (`rescale.md`) in which every PE stays leaves the sections as they
are. One that adds PEs only adds them to `sectionHomes`; they get the table
from PE 0.

A PE that leaves hands its sections over. At the end of a step that carries a
request to remove PEs, every unavailable PE sends the records of its array
sections (name, members, branching factor, reduction number, client; the
records of a cross-array section together, with its final client) to one
of the available PEs, `heirOf`, which every PE computes from the step's
availability vector (`CkSectionsSend`). It contributes its values for the
step (`CentralLB::RescaleSectionsArrived`) after the answer, so the rescale
point is ordered when every record has arrived. The receiver keeps them
packed, and unpacks them only in a rescale in which the sender leaves and it
is the sender's heir: a request can be refused after its step has sent the
records, and at the next request the heir of the same PE can be another one.
At the rescale point a PE that leaves packs its records once more; if the
bytes differ from those it sent (a section was made, given another client or
used for a reduction), the point is postponed (vote entry 8), and the next
step sends them again.

A record lives as long as the program, also when its array is destroyed. Such a
section refuses no removal, whatever its client, and `buildTrees` empties its
member list, so its new tree has no member (test: `shrink -deadsection`).

The sub-sections of a cross-array section have the same home, so they get the
same next home, which makes a new final reducer and shared callback for them
(`pupSection`). The result of one sub-section can wait in the reducer
for the others. Each result counts there as a section contribution until the
last one arrives, so the vote postpones the point while one waits.

After a rescale that removes PEs, `rescaleReset` runs on every PE that stays.
Nothing is in flight then: the vote at the rescale point has found no section contribution open
and no entry method message (entries 2 and 6). It

- unpacks the records from PEs that left into `homes` and `inherited`;
- replaces each section's root entry by a new one, as a rebuild does, with
  the old one's member list, branching factor, reduction number and client,
  whose PE is renumbered;
- frees every other tree entry;
- clears `seqTo` and `seqFrom`, which are keyed by PE number;
- adds 1 to `_ckSectionEpoch`, the number of rescales that removed PEs. A PE
  that joins gets the number from PE 0.

`sectionsRefusingRemoval` counts the sections that cannot be kept, and the
request is refused at its step ([combo P49],
[feature-combinations.md](feature-combinations.md)): group sections, whose
member list is PE numbers, and sections whose client runs on a PE that is
unavailable at the step (a C function there, or an entry
method of one group branch, nodegroup branch or chare there; `clientStays`).
It is refused too on any PE that has made a CkDyn section ([ckdyn.md](ckdyn.md),
"Sections"): `CkDynMgr`'s table and its section ids hold PE numbers.

Then the trees are built again, before the program goes on, in a second stage
of the end of the rescale (`_ckRescaleStageDone` in `ckrescale.C`). It follows
the first, in which the homes of the array elements learn where these are. The
home PE of each section asks the elements' homes for the members' PEs
(`buildTrees`, `locateMembers`) and sets the tree up over these
(`initCookie`), without a message to any member. The rescale is complete when
every root is ready.

A member's cookie, a variable of the program, names a tree entry that is gone,
but also holds the section's name (`home`, `name`) and the epoch it was made
in. The setup records the new entry of each PE under the section's name in
`treeEntries`. `contribute`, which has the cookie by reference, replaces the
entry in a cookie of an older epoch by the one of its PE
(`CkSectionRefreshCookie`) and keeps the reduction number. So does
`CkSectionInfo::pup` when it packs a cookie: a member that moves takes along
the entry of the PE it was on at the rescale, which counts its contributions.
So a cookie of an older epoch is always on the PE where its member was at the
last rescale that removed PEs. Copies of a cookie get the same entry. The
trees must be complete before a member contributes, because a reduction with
contributions through two trees can stall (issue #4670).

A member's copy of the proxy's cookie (above) has no `home`; it names the
section and not an entry. `contribute` sends to the PE that has the section now
(`homePe`), and `recvRedMsg` finds the record there (`findRecord`).

A cookie that the program packs as bytes, or takes from a multicast message
that was buffered while its element moved after the rescale, is not replaced
when it leaves the PE. `contribute` aborts if the section has no entry on the
new PE ([combo P49]); if it has one, the reduction does not complete.

The proxy itself holds the manager's group id, not a pointer to a branch
(`CProxy::ckDelegatedTo` in `charm++.h` looks the calling PE's branch up at
each send). So a proxy unpacked before the manager's branch exists, such as
a readonly proxy in the processes that did not set it, sends through the
manager once the branch is there, and the PEs of a process that share one
readonly proxy each use their own branch; no send writes the manager
pointer.

The manager does not checkpoint its entries. A restart from disk
(`_inrestart`) therefore empties every cookie it unpacks (`CkSectionInfo::pup`
clears the pointer and the reduction number), in section proxies and in the
copies members keep. The calls a program makes with a cookie (`sendToSection`
on any PE, `rebuild`, `setReductionClient`, `contribute`) abort on an empty
one (`checkCookie`); the program delegates the section again, which makes a
new record, root entry and cookie, and the members take the new cookie from
the next multicast. An in-memory checkpoint does not empty cookies.
One holder is not covered: a multicast message buffered across the
checkpoint (an SDAG or coroutine buffer packs it as bytes) still carries a
cookie of the old run, and must not be given to `CkGetSectionInfo` after the
restart.

## The load balancer's record of a multicast

While communication statistics are being collected, `sendToSection` records
each multicast for the load balancer on the PE that sends it, root or not,
with the ids of the section's members, looked up from their indices (`_elems`
of the section ID) when it sends, in the form the elements registered with the
balancer (`CkLocMgr::lbObjID`). A process knows an
element's id only if it created or holds the element, is its home, or has
addressed it by index ([object-ids.md](object-ids.md)), so the list leaves out
members the sending process has not heard of yet, for example when the section
is built before they exist. A send with no known member is not recorded
(`LBDatabase::MulticastSend`). A multicast sent while no array element is
running is recorded as sent by the PE.

## Replacing a tree

A rebuild replaces a tree (`sendFromHome`, for an array section, when
`needRebuild` says members moved: the first multicast after that is sent to
each member directly, `SimpleSend`, from the root's member list, which
refreshes the home PE's knowledge of where they are; the next one rebuilds).
`rebuild` allocates a new root entry, links it behind the old one
(`oldc`/`newc`), makes it the record's `cur`, marks the old one obsolete and
tears it down (`teardown` to each child, recursively), and builds the new
tree (`initCookie`, `setup`). Only a root whose tree is built is replaced:
`needRebuild` is set on a ready root, by a completed reduction or by the
public `rebuild`, and a new root starts with it clear. A child gets its
teardown only after it has registered with its parent (`recvCookie`, sent
from its own `childrenReady`). So no entry is obsolete before
`childrenReady` has run on it, which `childrenReady` and `rebuild` assert.
Reductions arriving at an old root are passed to the newest (`recvRedMsg`,
obsolete branch).

An obsolete entry still delivers the multicasts that were already inside the
old tree: `recvMsg` on an obsolete entry forwards to the old children and to
the local members exactly as on a live one. Reconverse does not order
messages between a pair of PEs, so a multicast can arrive at a child after
the teardown that made it obsolete.

## Freeing the old tree

The old tree is freed after the first reduction completes over the new tree
(`recvRedMsg`, `currentTreeUp`): the root sends `freeup` to the old root
entry on its own PE (`oldc` chain). Freeing is
by count, not by that message alone, because messages may still be in flight
inside the old tree, and nothing orders them with `freeup`:

- Every message a parent sends to a child entry, other than `freeup`, is
  counted: when sent, in the parent's `sentToChild` (same order as
  `children`), and when handled, in the child's `received` (`delivered`).
  These are the multicasts (a split multicast counts once, at packet 0), the
  `teardown` (`obsoleteTree`), and the `updateRedNo`
  (`sendRedNoToChildren`). A root tears itself down by a direct call (`resetCookie`),
  never by a message. A root also counts the multicasts handed to it
  (`injected`, in `sendFromRoot`), whichever PE sent them. Only the record's
  `cur` is handed multicasts, so a replaced root gets no further one.
- `freeup(cookie, expected)` records `expected`, the number of counted
  messages the parent sent to this entry, or the root's own `injected` when
  the argument is -1, and sets `freeRequested`.
- `tryFree` deletes the entry when `received == expected`. Only then are
  its own `sentToChild` counts final, so only then does it send `freeup`
  with those counts to its children. `tryFree` runs from `freeup` and from
  `delivered`, whichever comes last.

Invariant: an entry is deleted only after the last counted message its
parent sent to it has been handled, and its tree was built before it was
replaced, so no multicast, teardown, reduction number or child's
`recvCookie` reaches a freed entry. `sendToLocal` asserts that an entry with no local members has no
parent: only a root, current or replaced, is in that state.

Not covered by the count:

- Reduction messages. A member that contributes with the cookie of its last
  multicast through the old tree sends the contribution to that old entry.
