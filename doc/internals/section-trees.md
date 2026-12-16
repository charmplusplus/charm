# Section multicast trees: build, rebuild, retire, free

How `CkMulticastMgr` (`src/ck-core/ckmulticast.C`, `.h`, `.ci`) keeps the
spanning tree of an array or group section alive across element migration,
and when it frees a tree it has replaced. The user-facing side (section
proxies, `resetSection`, delegation) is in the manual.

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

A section proxy's cookie (`CkSectionInfo`) names the root entry by PE and
pointer. A multicast is handed to the root (`sendToSection`), which copies it
to each child (`recvMsg`, or `recvPacket` for a message above
`split_threshold`) and delivers it to the local members (`sendToLocal`).

The proxy itself holds the manager's group id, not a pointer to a branch
(`CProxy::ckDelegatedTo` in `charm++.h` looks the calling PE's branch up at
each send). So a proxy unpacked before the manager's branch exists, such as
a readonly proxy in the processes that did not set it, sends through the
manager once the branch is there, and the PEs of a process that share one
readonly proxy each use their own branch; no send writes the manager
pointer. (The root's PE still updates the cookie in the proxy it sends
through when the tree has been rebuilt.)

The manager does not checkpoint its entries. A restart from disk
(`_inrestart`) therefore empties every cookie it unpacks (`CkSectionInfo::pup`
clears the pointer and the reduction number), in section proxies and in the
copies members keep. The calls a program makes with a cookie (`sendToSection`
on any PE, `rebuild`, `setReductionClient`, `contribute`) abort on an empty
one (`entryOf`); the program delegates the section again, which makes a new
root entry and cookie, and the members take the new cookie from the next
multicast. An in-memory checkpoint does not empty cookies.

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

Two events replace a tree:

- **Rebuild** (`rebuild`, from `sendToSection` when `needRebuild` says
  enough members moved): the root PE allocates a new entry, links it behind
  the old one (`oldc`/`newc`), marks the old one obsolete and tears it down
  (`teardown` to each child, recursively), and builds the new tree
  (`initCookie`, `setup`).
- **Root migration** (`resetSection` on the new PE): the new PE allocates a
  new root entry, remembers the old root (`oldtree`), asks the old PE for the
  reduction number and retires the old root in one message
  (`retrieveCookie`, `retire`). `retire` is `teardown` plus setting the old
  root's `rootSid` to the new root, so reductions arriving at the old tree
  are forwarded to the new root (`recvRedMsg`, obsolete branch). A root
  retired while its own tree was still being built keeps that `rootSid`
  (`setup`) and tears its children down when they report (`childrenReady`).

An obsolete entry still delivers the multicasts that were already inside the
old tree: `recvMsg` on an obsolete entry forwards to the old children and to
the local members exactly as on a live one. Reconverse does not order
messages between a pair of PEs, so a multicast can arrive at a child after
the teardown that made it obsolete.

## Freeing the old tree

The old tree is freed after the first reduction completes over the new tree
(`recvRedMsg`, `currentTreeUp`): the root sends `freeup` to the old root
entry on its own PE (`oldc` chain) or on the old PE (`oldtree`). Freeing is
by count, not by that message alone, because messages may still be in flight
inside the old tree, and nothing orders them with `freeup`:

- Every message a parent sends to a child entry, other than `freeup`, is
  counted: when sent, in the parent's `sentToChild` (same order as
  `children`), and when handled, in the child's `received` (`delivered`).
  These are the multicasts (a split multicast counts once, at packet 0), the
  `teardown` (`obsoleteTree`), and the `updateRedNo`
  (`sendRedNoToChildren`). A child can get two teardowns, from a `retire`
  that found only some children registered and from `childrenReady`; both
  are counted. A root tears itself down by a direct call (`resetCookie`,
  `retire`), never by a message. A root also counts the multicasts handed to it
  (`injected`): in `sendToSection` for a send on the root's PE, and in
  `recvFromRemote` for a send through a copy of the section proxy on another
  PE, which `sendToSection` forwards whole to the root ("Multicast not
  optimized" warning).
- `freeup(cookie, expected)` records `expected`, the number of counted
  messages the parent sent to this entry, or the root's own `injected` when
  the argument is -1, and sets `freeRequested`.
- `tryFree` deletes the entry when its tree is built (`built`, set in
  `childrenReady`) and `received == expected`. Only then are its own
  `sentToChild` counts final, so only then does it send `freeup` with those
  counts to its children. `tryFree` runs from `freeup`, from `delivered` and
  from `childrenReady`, whichever comes last. The `built` test is for a root
  retired before its tree was built (the root moved twice in a row): with no
  multicast, its count is complete at once, while its own `setup` and its
  children's `recvCookie` may still be queued.

Invariant: an entry is deleted only after its tree is built and the last
counted message its parent sent to it has been handled, so no multicast,
teardown or reduction number reaches a freed entry. `sendToLocal` asserts that an entry with no local members has no
parent: only a root, current or retired, is in that state.

Not covered by the count:

- Reduction messages. A member that contributes with the cookie of its last
  multicast through the old tree sends the contribution to that old entry.
- A multicast from a section proxy copy on another PE that is still on its
  way to the root when the root is freed, such as one sent to a root that has
  since retired: the root counts it only when it arrives (`recvFromRemote`).
  Such a proxy must be reset after the root migrates.
- An old tree left behind by a root that retires before it completes a
  reduction over its own tree. Only `reduceFragment` sends `freeup` to a
  root's `oldtree`, and a retired root never reaches it, so that old tree
  is never freed. This is a leak, not a use after free.
