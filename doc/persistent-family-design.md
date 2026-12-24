# The persistent family: regions, counters and put (design)

Status (2026-12-12). Implemented: the Converse regions and counters (phases 1-3: reconverse#342, #343
and #351, with reconverse#361), `CkChannel` for device memory (#4312), and in Charm++ the API for owners
that do not migrate (milestone M1, charm#4391), migration at load-balancing steps (milestone M2a,
charm#4437), work in progress delaying such a migration instead of aborting it, with the owner's count
check and `CkTarget::ready()` (charm#4448, merged 2026-12-11; 10.3), and the order of the migration hooks
(charm#4454; 10.3, step 3). Converse device regions within one process (phase 6, milestone G1;
reconverse#378, merged 2026-12-11, in charm's reconverse pin since #4478) are described in 8.6. The
zero-copy post API's rules (charm#4467 and #4469, merged 2026-12-12) are summarized in section 13; two
reduction defects found while testing them were fixed (#4476, #4479). The work proceeds in two
spirals (Q75, defined in 10.4): the supercomputer spiral, which this document describes, first, then
the cloud spiral. The rest follows the phases of section 15. Where this document and the Charm++ manual's
section "Regions, Counters and Targets", doc/internals/persistent-family.md or
doc/internals/zerocopy-post.md differ in detail, those describe what is built.

This document states the current design once. The reasons for the choices, with their dates and pull
requests, are in the decisions log (Appendix E); earlier versions are in the history of PR #4323.
Operations (*put*, *get*, *decrement*, *re-arm*, *fire*) are in italics.

## In brief: the calls added, kept and removed

The receiver, called the **owner**, registers a buffer once (a **region**) and an atomic count with an
action (a **counter**), and gives each sender, called an **origin**, a **target**: the part of the buffer
its data goes to, and the counter its data counts toward. An origin's *put* lands in the owner's buffer
with no copy, no handshake and no message, and *decrements* the counter; when the count reaches zero, the
owner's callback runs, once. The code is the same whether origin and owner share a PE, a process, a host,
or nothing. The Converse calls below are implemented for contiguous host memory, except variable-size
pieces (phases 1-3, section 15). The Charm++ calls are implemented for host memory by phase 4's
milestone M1 (charm#4391), with migration at load-balancing steps in milestone M2a (charm#4437; 10.3),
and `CkChannel` for device memory by #4312. Converse device regions within one process are implemented
(G1, 8.6); the rest of device memory comes with phase 6.

**Added, Charm++** (sections 3.3, 4 and 7). An origin writes through a *target*: a piece of a region (or the
whole region) together with the counter that each *put* into it *decrements*. The owner makes the region,
adds its pieces, makes the counters, and then makes one target per origin from a piece and a counter:

| call | what it does |
|---|---|
| `CkRegion r(buf, bytes, cb)` | the simple form: one buffer, and `cb` runs once per *put*. Shorthand for a region, a counter of 1 that *re-arms* itself, and the target of the whole region (3.3) |
| `CkRegion r(buf, bytes [, CkMem::Device, dev])`, `CkRegion::alloc(bytes, kind, dev)` | registers memory once: the application's own, or memory the runtime allocates |
| `int piece = r.addPiece(offset, bytes)` | a piece: a contiguous part of the region (an offset and a length in it) that one origin *puts* into (Q84). The returned `int` is the piece's number in the region (0, 1, ... in the order declared), used only to make targets; the target copies the piece's offset and length |
| `CkCounter c(n, cb [, CkCounter::AutoRearm [, &opts]])`, `c.rearm(n)` | counts the contributions still expected; `cb` runs when the count reaches 0, ahead of queued entry methods unless `opts` (`CkEntryOptions`) gives it a priority (5.3); `rearm` allows the next round |
| `CkTarget t = r.target(piece, c, origin)`; also `r.target(c, origin)`, `r.target(piece, origin)`, `c.target(origin)`, `r.target(origin)` | a target, a PUP-able value made for one origin object, which alone may use it (3.3): the piece with counter `c`; the whole region with `c` (separate buffers sharing one counter, or one buffer with explicit *re-arm*); a piece whose *puts* are not counted; a counter alone, for `CkSignal`; the simple form's own |
| `CkPut(t, src, bytes [, CkPutOpts().offset(o).srcLayout(l).local(&c).stream(s)])` | writes `src` into the target's piece and *decrements* its counter; the first use *attaches* the origin's process (3.3); the options give an offset within the piece, a strided source, a local counter that says when `src` may be reused, and a device stream |
| `CkGet(dst, bytes, t [, CkPutOpts()...])` | reads the target's piece into `dst`, with the same options |
| `CkSignal(t)` | *decrements* the target's counter with no data |
| `r.destroy(cb)`, `c.destroy(cb)` | teardown: the runtime asks each origin object to *detach* and waits for the transfers it reports; `cb` runs when the application may free the memory (10.2) |
| `t.ready()`, `t.whenReady(cb)` | for an origin that does not call `AtSync`: whether the target may be used now, while its owner may be migrating, and a callback when it may (10.3) |
| `CkChannel` | a one-buffer target plus a release credit, for an origin that may run ahead of its owner (4.9); implemented for device memory (#4312), on its own transport; its move onto the family's code and its rebuild on device regions and counters come after both spirals (13, Q75) |

**Added, Converse** (3.2): the same objects in C: `CmiRegionCreate`, `CmiRegionAlloc`, `CmiRegionAddPiece`,
`CmiRegionDestroy`; `CmiCounterCreate`, `CmiCounterRearm`, `CmiCounterValue`, `CmiCounterDestroy`;
`CmiTargetMake`; `CmiAttachTarget(s)`, `CmiDetachTarget(s)`; `CmiPut`, `CmiGet`, `CmiSignal`; the flags
`CMI_COUNTER_AUTO_REARM` and `CMI_PIECE_VARSIZE` (with `CmiRegionPieceLength`, 4.6); the option
`+counter_table N` (5.1).

**Changed, without new calls** (proposed, section 12):
- a `nocopy` send below the eager limit is copied by the runtime, which removes its 3-4x penalty for small
  data (12.1);
- within one process, a `nocopy` array is handed to a receiver that takes it as a pointer to const, with
  no copy (12.1).

**Kept, removed and deprecated** (section 13):

| today | becomes |
|---|---|
| marshalled parameters, messages | unchanged |
| `nocopy`, `nocopydevice` (Zero Copy Send API) | unchanged, with the two changes above |
| `nocopypost` (Zero Copy Post API) | kept, point to point only, with the rules of 13 (Q78) |
| Zero Copy Direct API (`CkNcpyBuffer` get and put) | kept, as the layer for programs that manage their own handles, for objects that do not migrate while a handle is outstanding (13, Q77) |
| `CkDevicePersistent` | removed by #4312; `CkChannel` replaces it |
| the reconverse persistent API | removed, once NAMD's PME moves to regions (phase 8) |
| `CkDeviceChannel` (the branches' name) | merged as `CkChannel` (#4312) |
| `+ipc`, `+gpushm` | kept, as tuning options |

Postponed to a later pull request: lending an array for update, the boomerang array (12.4).

## Reading this document

Facts carry file references. Working assumptions are marked W (section 2). Points that are proposed but
not settled say so where they appear, and are listed in section 16. Decisions are cited by their id in
the decisions log (Appendix E), for example Q53.

A first-time reader should start with Appendix C. Two appendices serve as a guide:
- Appendix C walks through each way of sending, simplest first, with a diagram of every step on the
  origin's and the owner's side, and a table of what each costs;
- Appendix D is a glossary of the terms this document uses in a special sense, with the section that
  defines each.

Two appendices hold the evidence, to read only to check a claim:
- Appendix A (behind sections 8 and 10): the device channels as built on branch rate-aware-gpu-lb,
  and their measurements; they merged as `CkChannel` (#4312);
- Appendix B (behind section 17): the communication calls of ChaNGa, SpECTRE, Quinoa and Enzo-E, with
  file:line references, in the companion file doc/persistent-family-app-surveys.md.

FINDINGS.md, cited in section 12.2 and elsewhere, is the commperf project's measurement log. It is not in
this repository; the numbers this document uses are quoted where they are cited.

Contents: 1 goals; 2 working assumptions; 3 objects and API; 4 semantics (4.9 readiness patterns, 4.10 other
runtime services); 5 the counter (atomicity
across shared memory and network); 6 host data paths by locality; 7 strided layouts; 8 device memory;
9 origin side and batched notifications; 10 lifetime, teardown, migration; 11 error checking;
12 messages (the zero-copy keywords, eager, per-pair ring, rendezvous, lend for update); 13 what happens to today's APIs; 14 tests and
measurements; 15 implementation phases; 16 open questions; 17 existing applications (G6); 18 draft
manual section, which call to use when; Appendix A, device channels on branch rate-aware-gpu-lb; Appendix B, application surveys;
Appendix C, a walk-through with diagrams; Appendix D, glossary; Appendix E, decisions log.

---------------------------------------------------------------------------------------------------

## 1. Goals and non-goals

Goals:

- **G1 put and notify.** A repeated transfer into a buffer the owner named once costs one *put* and one
  notification, with no handshake, no copy and no runtime readiness protocol. The exception is a large
  *put* across hosts on machines where the runtime reads instead of writing (8.2), which costs an
  announce, a read and a release.
- **G2 put and decrement.** Contributions from many origins into one or more of an owner's buffers
  produce one scheduler entry on the owner when all have arrived. The
  owner's **counter** holds the number of contributions still expected; each contribution *decrements*
  it, and the one that takes it to zero queues the owner's action (section 4.2).
- **G3 one mechanism in every locality.** The origin and owner can be on the same PE, on two PEs of
  one process, in two processes on one host, or on two different hosts. The application code is the
  same; the runtime picks the data path per pair.
- **G4 host and device memory** with the same regions, counters, and *put* and *get* calls. Whether a region
  is in host or device memory is set when the region is created (its memory kind, section 3.2); every
  call that uses the region is the same for both.
- **G5 a smaller API surface.** Replace the user-facing reconverse persistent API and CkDirect with one
  set of objects (section 13). `CkDevicePersistent` is already replaced, by `CkChannel` (#4312). The
  direct API stays, as a thin layer for programs that manage their own handles (Q77).
- **G6 no source change in existing applications**. ChaNGa, SpECTRE, Quinoa, Enzo-E
  and the other production codes keep compiling and running unchanged. They change code only to adopt
  the persistent family deliberately. The exception is NAMD, which uses the reconverse persistent API;
  we will port it ourselves (12.3). The survey of what those codes call is in Appendix B (section 17).

Non-goals: device-initiated communication (puts issued from GPU kernels, as in NVSHMEM);
collective operations; fault tolerance; pointer-based data (it stays with messages and PUP).

## 2. Working assumptions

- **W1 the owner's readiness is the application's responsibility.** An origin *puts* into a region only when the application's
  logic guarantees the owner no longer needs the region's previous contents.
  The runtime does not check this in production builds; error-checking builds detect the violations
  that are detectable (section 11).
- **W2 iteration.** Regions, counters and targets are set up once and used for many rounds. Setup
  may cost round trips; a round may not.
- **W3 targets travel in ordinary messages.** A target is a small value that can be PUP'd into any entry
  method. Setup needs no special protocol beyond that.
- **W4 regions, counters and targets migrate at load-balancing steps.** An element's load-balancing
  step is the interval from its `AtSync()` call to the `ResumeFromSync()` that the runtime calls on it.
  An owner or origin element migrates with its regions, counters and targets only in a load-balancing
  step that it joined with a blocking `AtSync()`. Work it began before `AtSync` delays its migration
  until the work has completed, a round partly filled migrates with the owner, and the runtime sends
  each origin the owner's new access, so the application exchanges nothing again (10.3). Any other
  migration requires the application to tear down first; migration at any time (`migrateMe`,
  `+LBAsync`) and rescale belong to the cloud spiral (10.4). A restart after a disk checkpoint and a
  change of partners remain the application's to handle (10.3, 10.5).
- **W5 strided arrays use layout descriptors; PUP-style packing is for pointer-based data**. A layout
  describes the origin's source; the owner's pieces are contiguous (Q84, section 7). Variable-size
  contributions are a special case to support (section 4.6).
- **W6 the counter of G2 is one atomic 32-bit word** that origins in every locality update (section
  5 shows that shared-memory and network contributions work together on it; 5.1 gives the reason for the
  width).
- **W7 only the counter's bookkeeping runs at network poll time.** Bookkeeping means the *decrement* and,
  when that *decrement* *fires*, the push of the action message onto the owner PE's queue (5.3). Completion handlers run inside `lci::progress_x` while the PE holds that device's trylock, with
  `g_in_progress_callback` set (comm_backend_lci.cpp:592-611). So a copy at poll time would stop every
  other PE from polling the device, and sends from that context are restricted. Copies run
  on the owner PE instead, which also puts the data in the owner's cache and NUMA domain.
  The application's action always runs on the owner PE through its scheduler.
- **W8 reconverse facts** (survey of bbb92e1; the line numbers rechecked at 09725a5):
  - no comm thread; each PE polls the network from its scheduler loop, and a completion handler runs on
    whichever PE thread of that LCI device won the device trylock, not necessarily the owner
    (scheduler_registered.cpp:97-119, comm_backend_lci.cpp:399-408, 592-611);
  - `CmiPushPE` onto another PE's queue is safe from any thread (moodycamel MPSC, queue.h:66-70);
  - every process on a host maps every peer's IPC segment (shm or xpmem), at different addresses, so
    links are offsets (doc/internals/shared-memory-ipc.md:10-18); each PE drains its own lock-free
    receive stack `rq[rank]` in the owner's segment once per scheduler iteration (scheduler.cpp:74-80);
  - xpmem mode exports each process's whole address space (cmixpmem.cpp:114) but attaches only the
    pool today; CMA is compiled out (conv-rdma.cpp under `CMK_USE_CMA`, never defined for reconverse);
  - zerocopy get/put between two processes on one host goes through LCI RDMA, i.e. the NIC
    (conv-rdma.cpp:403-413);
  - at 09725a5 no backend call carries a remote-completion signal on a put (comm_backend.h:72-80);
    phase 1 adds `issueRputSignal` (LCI `post_put_x(...).remote_comp(rcomp).tag(signal)`: ibv RDMA
    write with immediate, ofi `fi_writedata`, or LCI's emulation, 5.4), with a 16-bit signal
    (`max_imm_tag` 65535) and one `rcomp` per signal kind and local rank.
- **W9 machines.** Anvil (HDR100 InfiniBand, LCI ibv; GPU partition A100 with CUDA 11.4, whose missing
  dmabuf API breaks LCI's CUDA backend, anvil.md:810-816), Delta (Slingshot-11 cxi, A100 and A40),
  Frontier (Slingshot-11 cxi, MI250X). The Mac (ofi over TCP) is for development only.
- **W10 no NIC atomics.** Network contributions *decrement* the counter with a CPU atomic in the owner's
  process, triggered by the *put*'s immediate data. NIC atomic operations are not atomic with respect to
  CPU atomics on the same word on most HCAs, so they cannot be mixed with shared-memory contributions.

## 3. Objects and API

Naming: regions, counters and *put*/*get* form the **persistent family**. Everything in it is
set up once, used for many rounds and torn down (W2), which is what "persistent" means here, close to
MPI's persistent requests. Family 1 (section 12) is the **message family**. Consequences: the existing
reconverse persistent API is replaced, not kept (12.3), so the word keeps one meaning; `CkChannel`,
which replaced `CkDevicePersistent` (#4312), is the family's device case so far.

### 3.1 Objects

| object | what it is | owned by | travels as |
|---|---|---|---|
| region | memory registered once: base, bytes, memory kind, optional contiguous pieces | one PE, its owner | inside targets |
| counter | an atomic count, an action, a *re-arm* mode | one PE, its owner | inside targets |
| layout | a strided description of an origin's own memory: the source of a *put* or the destination of a *get* (section 7) | the origin | not sent: pieces are contiguous (Q84) |
| target | one piece of a region paired with one counter: where an origin's data goes and which counter it *decrements* | a value made by the owner, with no state of its own | itself (`CkTarget`, a PUP-able value) |
| attachment | an origin process's prepared access to a region and a counter: remote keys, xpmem attachment or IPC mapping, registration with the owner | the origin's process, shared by its PEs | not sent |

The **owner** of a region or a counter is the PE (in Charm++, the object on that PE) that creates them
and runs the counter's action: MPI's target process. An **origin** is a PE that calls *put*, *get* or
*signal* with a target: MPI's origin process. For a *put* the owner receives the data; for a *get* it
supplies them. **Source** and **destination** name only data buffers: a *put* copies the origin's source
into the owner's piece, and a *get* copies the owner's piece into the origin's destination.

The words against MPI's one-sided communication:

| this design | MPI | note |
|---|---|---|
| origin | origin process | calls *put*, *get* or *signal* |
| owner | target process | its region and counter are named; its program takes no part in a transfer |
| region | window | created by one PE, not by all processes together |
| target | a window, a target rank and a displacement | one piece and one counter, sent to one origin |
| counter | none in MPI's one-sided communication (OpenSHMEM: the signal of put-with-signal) | counts contributions and runs an action |
| *attach*, *detach* | none: all processes create a window together | the origin process's setup and teardown. `MPI_Win_attach` means something else: there the memory's owner adds memory to a dynamic window |
| source, destination | origin buffer, target buffer | named by the direction the data moves |

A **piece** is a part of a region that *puts* write into, numbered from 0 in the order the owner declares
the pieces. Each piece is an offset in the region plus a byte length: one contiguous range (Q84; only
an origin's source may be strided, section 7). Pieces let one region, registered once, receive several
contributions at different places. For example, a block's ghost buffer is one
region and each of its 6 ghost faces is a piece.

A **target** is one piece of a region paired with one counter. It is what an origin holds: where its
data goes, and which counter its contribution *decrements*. The owner makes a target for each origin
and sends it the target; the origin names the target in every *put*, which writes into the target's
piece (at an offset within the piece, 0 by default) and *decrements* the target's counter (example in
3.3). The first use of a target in a process *attaches* that process (3.3, 10.1). In Charm++ the owner
names the origin object when it makes a target, and only that object may use it (3.3). A counter is
independent of regions, and targets allow every combination:
- one counter in targets of several regions;
- the same piece in two targets with two different counters;
- double buffering by parity: two regions, two counters, and two targets per origin, used
  alternately.

A target may have no counter (its *puts* are not counted, and *gets* ignore the counter anyway), or no region
(a counter alone, for `CmiSignal`, a contribution with no data; 4.9, pattern 3). A target has no state of
its own: it is valid while its region and its counter exist (section 10).

### 3.2 Converse API (C, reconverse)

```c
typedef enum { CMI_MEM_HOST, CMI_MEM_DEVICE } CmiMemKind;

/* Regions */
CmiRegion  CmiRegionCreate(void *base, size_t bytes, CmiMemKind kind, int devId, int flags);
void      *CmiRegionAlloc(size_t bytes, CmiMemKind kind, int devId, int flags, CmiRegion *out);
int        CmiRegionAddPiece(CmiRegion r, size_t offset, size_t bytes,
                             int flags);              /* CMI_PIECE_VARSIZE (4.6) */
void       CmiRegionDestroy(CmiRegion r, int flags, CmiDoneFn done, void *arg);
                     /* flags: 0, or CMI_DESTROY_DETACH_ALL, which also sends each attached
                        process a detach request; done(arg) runs on the owner PE once
                        the memory may be freed (10.2) */

/* Counters */
CmiCounter CmiCounterCreate(int32_t n, CmiCounterAction action, int flags);
                     /* flags 0: this counter is re-armed explicitly; CMI_COUNTER_AUTO_REARM:
                        this counter re-arms itself before its action runs (4.2) */
void       CmiCounterRearm(CmiCounter c, int32_t n);  /* where the round's data is no longer used */
int32_t    CmiCounterValue(CmiCounter c);
void       CmiCounterDestroy(CmiCounter c, int flags, CmiDoneFn done, void *arg);

/* Targets, made by the owner: one piece of a region and one counter */
CmiTarget  CmiTargetMake(CmiRegion r, int piece, CmiCounter c);
                     /* a POD of fixed size; piece may be CMI_PIECE_ALL (the whole region);
                        r may be NULL (a counter alone, for CmiSignal),
                        c may be NULL (puts into this target are not counted);
                        r and c have the same owner PE */

/* Origins */
CmiAttachment CmiAttachTarget(const CmiTarget *t);  /* a handle for this target, holding a counted
                                                       reference to the process's attachment; registers
                                                       with the owner once per region per process (10.1) */
void       CmiDetachTarget(CmiAttachment a,         /* the last reference detaches (10.2); done, */
                           CmiDoneFn done, void *arg);  /* if not NULL, runs once the owner has
                                                       applied the detach notice */
void       CmiAttachTargets(const CmiTarget *t, int n, CmiAttachment *out);  /* batch forms: one  */
void       CmiDetachTargets(CmiAttachment *a, int n,                         /* message per owner */
                            CmiDoneFn done, void *arg);                     /* process */
int        CmiPut(CmiAttachment t, size_t offset,   /* offset within the target's piece */
                  const void *src, size_t bytes, const CmiLayout *srcLayout,
                  CmiCounter local,                     /* may be NULL */
                  void *stream);                        /* device: the producer's stream, else NULL */
                     /* decrements the target's counter, if it has one */
int        CmiGet(void *dst, size_t bytes, const CmiLayout *dstLayout,
                  CmiAttachment t, size_t offset,     /* the target's counter is not touched */
                  CmiCounter local, void *stream);
int        CmiSignal(CmiAttachment t);                /* a contribution with no data: decrements
                                                     the target's counter only (4.9, pattern 3) */
```

Converse keeps the attachment explicit, for runtime and library code that manages its own setup. Each
`CmiAttachTarget` returns a handle for one target, since `CmiPut` needs that target's piece and counter.
The handles for the targets of one region in a process share one counted attachment, which registers
with the owner once, and the last `CmiDetachTarget` in the process *detaches* it. Charm++ hides the
attachment (3.3). The destroy calls take a callback because a Converse owner, like a Charm++ one,
may free its memory only after every attached process has *detached* (10.2).

A target pairs a region and a counter of the same owner PE: a signal lands in the process that owns
the region, and registration and destroy are simpler with one owner.

`CmiCounterAction` is one of: a Converse handler index; a C function and argument run on the owner PE
from the scheduler; or none (the owner tests `CmiCounterValue`). The runtime allocates one message per
counter when the counter is created, so *firing* never allocates; that message carries the *firing* to
the owner PE and never reaches user code. A handler action receives a message allocated on the owner PE
when the action runs (5.3).

A `CmiSignal` to another process carries no data and so needs no remote key: it is a small active
message whose handler *decrements* the counter at poll time (5.5).

`CmiRegionAlloc` lets the runtime choose memory that every locality can reach without per-pair work:
host regions come from the owner's region arena when IPC is on and the process has host peers (so host
peers can write them in shm mode), and are NIC-registered like any region; device regions come from the
registered device arena (CkDeviceMalloc's pool, ckrdmadevice.C:204-270). `CmiRegionCreate` accepts any user memory (section 6 says what that
costs in each locality).

Ghost layers and pencil buffers live inside application arrays (17.4), so in practice regions are user
memory, and the same-host direct path for user memory is xpmem (6). The region arena is a shared-memory
object of its own (`/cmi<pid>n<node>r`, conv-region-shm.cpp), not the 8 MiB IPC segment (D8), with
`+region_arena_bytes` of address space, 256 MiB by default; pages take memory only when first written.
Allocation is first fit from a free list, with freed neighbours merged, and memory returns when the
region's destroy completes. An allocation that does not fit is ordinary memory, which host peers reach
through the network. A peer maps the arena the first time it *attaches* to a target in it, and finds a
piece at the same offset from the arena's start as in the owner.

A target is a fixed-size POD: the region's identity, owner and remote keys, the one piece (its
offset and length), and the counter's owner and table index. It carries only its own piece, so a region may
have any number of pieces, and an origin never receives the descriptions of other origins'
pieces. `CmiTarget` is 256 bytes (reconverse#361): it includes a 64-byte field for the device handle
that phase 6 needs (a CUDA or HIP IPC handle is 64 bytes), an 8-byte offset of the region within the
allocation that handle maps, and 24 reserved bytes. A target travels once per origin at setup and
once per migration of its owner, so the size costs nothing per *put*. In Charm++, `CkTarget` also
names its owner object and its origin object (40 bytes each), the region, piece and counter ids, the
owner's epoch and flags, and holds a pointer to the origin object's record of the target, which holds
its Converse attachment (3.3); PUP does not pack the pointer. It is 368 bytes in memory and packs to
356 on a 64-bit build.

### 3.3 Charm++ API (C++)

The simplest case, one buffer and one notification per *put*:

```c++
// Owner: the callback runs once per put, with the data in buf.
CkRegion in(buf, bytes, CkCallback(CkIndex_Block::arrived(), thisProxy[thisIndex]));
peer.take(in.target(peer));    // peer, an element proxy: the one object that may use the target

// Origin, in take(CkTarget t): keep t.
// Origin, each round, once the program's logic says the owner is done with buf (W1):
CkPut(t, src, bytes);
```

The constructor that takes a callback is shorthand for the general objects: a region, a counter of 1
that *re-arms* itself and runs the callback, and the target of the whole region with that counter.

```c++
CkRegion in(buf, bytes);
CkCounter got(1, cb, CkCounter::AutoRearm);
peer.take(in.target(got, peer));   // no piece: the whole region
```

The constructors are told apart by the type of the third argument (`CkMem` or `CkCallback`); a device
buffer is `CkRegion(buf, bytes, CkMem::Device, dev, cb)`.

This form *re-arms* automatically by design, although 4.2 does not make automatic *re-arm* the default.
A persistent *put*, in either form, requires the origin to know from the program's logic that the
owner's buffer may be overwritten (W1); the runtime does not check it in production builds. What
automatic *re-arm* gives up is one check of error-checking builds: a *put* that lands while the callback
still reads the buffer passes. (A *put* that lands while the previous notification is still queued is
still caught.) Code that wants the check uses the general form with explicit *re-arm*. Several origins
or pieces also use the general form.

A block that receives its 6 ghost faces from 6 neighbors:

```c++
// Owner (the receiving block): one ghost region with a piece per face, and one counter for 6 faces.
CkRegion ghosts(ghostBuf, ghostBytes, CkMem::Host);  // or CkRegion::alloc(bytes, CkMem::Device, dev)
CkCounter halos(6, CkCallback(CkIndex_Block::halosDone(), thisProxy[thisIndex]));
                // a third argument CkCounter::AutoRearm makes this counter re-arm itself (4.2)
// Give the neighbor on each face a target made for it: its face's piece and the counter.
// A target is a PUP-able value.
for (int f = 0; f < 6; f++) {
  int piece = ghosts.addPiece(faceOffset[f], faceBytes[f]);   // contiguous (7.1)
  neighborProxy[f].takeTarget(ghosts.target(piece, halos, neighborProxy[f]));
}
// ... in the code that last reads the ghost data, or where it contributes (4.9): halos.rearm(6);

// Origin (a neighbor), once, in takeTarget(CkTarget t): keep t.
// Origin, every iteration: put its face into the owner's piece and decrement the owner's counter.
CkPut(t, src, bytes, CkPutOpts().local(&localCounter).stream(stream));
```

`CkPutOpts` carries what `CmiPut` takes beyond the target, source and size: `.offset(o)` within the piece,
`.srcLayout(l)` for a strided source (7.1), `.local(&c)` for source completion (4.5) and `.stream(s)` for
device data. `CkChannel` (#4312) has `.stream(s)` and two of its own: `.done(cb)`, a callback when the
source may be reused (the one-*put* form of `.local(&c)`), and `.tag(n)`, a value its event carries;
milestone M1 accepts `.done(cb)` for targets too. It is a chain of setters rather than designated
initializers, which need C++20 (user code is compiled as C++17 since #4306). `CkGet` takes the same
options. `CkMem` and `CkPutOpts` are declared in `ckpersistent.h`, which every build includes and
`ckdevicechannel.h` includes (M1). `CkPut`, `CkGet` and `CkSignal` return nothing and abort on misuse
(11).

**Origins.** Phase 4 makes each target for one origin object (M1). The owner names it when it makes the
target, and only that object may use the target; copies of it inside that object are fine:
- `r.target(piece, c, origin)`: a piece, counted by `c`;
- `r.target(c, origin)`: the whole region, counted by `c`;
- `r.target(piece, origin)`: a piece whose *puts* are not counted;
- `c.target(origin)`: a counter with no region, for `CkSignal`;
- `r.target(origin)`: the simple form's whole region and its own counter.

`origin` is a `CkOrigin`, made from a proxy that names one object: an array element proxy, a group
element proxy (`proxy[pe]`, one branch), or a singleton chare's proxy. Phase 4 has no nodegroup
origins, and `target()` aborts for one: a nodegroup branch's entry methods can run on several PEs
at once, so its detach or access update (10.2, 10.3) could run while a *put* into the region runs on another PE.
A nodegroup may still own regions and counters. Using a target from another object is a program error,
checked once per copy of the target, at its first use, in every build; later transfers compare nothing.
Because a target cannot be handed on, the owner knows its origin objects without any message. It
keeps a list of them (object ids, not processes) and reaches each through the location manager,
wherever the object is, as `CkChannel` reaches its sender.

**Attaching.** The first *put*, *get* or *signal* through a copy of a target checks the origin, then
finds the origin object's record of that target, which the object's copies of it share. If the object
holds no attachment for it yet, it *attaches* with Converse's `CmiAttachTarget` (10.1), which today
records the remote keys, maps the owner's memory when the owner is on the same host, and sends the
process's one-way registration to the owner when the process has none for that region or counter. The
*put* is issued at once; nothing waits for the owner, and setup costs no message beyond that
registration. PUP does not pack the pointer to the record, so a copy unpacked from a message or after a
migration runs the first use again and finds the record.

There is no detach call in Charm++. When the owner destroys the region with `r.destroy(cb)`, the runtime
sends each of its origin objects a detach, and each detaches its attachments (10.2). The process's
registration and mapping are shared by its objects that use the region, and Converse ends them when the
process's last attachment to it goes. So a process stays attached while one of its objects holds an
attachment: until the owner destroys the region, or those objects migrate away or their array is
destroyed whole. Deleting a single element that holds targets of live regions or counters aborts
(10.2; OQ13).

Six separate regions, one per face, work the same way: each neighbor gets a target of its own region,
with the same counter. The action may be an entry method, so an SDAG `when halosDone()` waits for a
round. `CkChannel` bundles a target of a one-piece region with a release credit (4.9, pattern 3;
section 13). `CkSignal(t)` is the C++ form of `CmiSignal`.

## 4. Semantics

### 4.1 Visibility

When a counter's action starts on the owner PE, every byte of every contribution counted toward that
round is visible to the owner PE's thread; for device regions, also to device work the action launches
afterwards (section 8.4).

### 4.2 Counting, firing and re-arming

The counter word holds the number of contributions still expected in the current round. A contribution
has a weight k: 1 for a *put*, k for a batch of k same-host device *puts* (8.2).

- A contribution does `old = fetch_sub(k, acq_rel)`. If `old == k`, it completed the round and it
  **fires**: it queues the counter's action on the owner PE (section 5.3 says how, per locality).
  Error-checking builds abort if `old < k` (section 11).
- **Re-arm is explicit by default.**
  - The owner calls `CmiCounterRearm(c, n)` (C++ `c.rearm(n)`) at the point where it has finished using
    the round's data. That point can be:
    - after the last read, in the action or in a later entry method;
    - after the device work that reads the data has been ordered (8);
    - where the owner contributes to the reduction that separates iterations (4.9).
  - *Re-arm* does `fetch_add(n, acq_rel)`. If the result is 0, the next round already arrived in full and
    the counter *fires* again.
  - Manual *re-arm* allows a different N per round, for adaptive codes whose neighbor counts change.
    In production builds it is the same single atomic as automatic *re-arm*, and no message is added.
- **Re-arm is legal only after that round's action has started** (the counter's handler has run, 5.3). Before
  that, a second *firing* would push the counter's one preallocated message while it is still queued. In
  case (b) that corrupts the owner's intrusive IPC receive stack. Error-checking builds check it.
- **A destroy drops a round whose action has not started.** Once `CmiCounterDestroy` has been called
  (C++ `c.destroy(cb)`), the counter's handler runs neither the action nor an automatic *re-arm*. A round
  that *fired* before the call and whose handler had not started is counted as processed (4.8) and its
  action is dropped, whether the destroy completes before the handler runs or after. Otherwise which of
  the two came first would decide whether the action ran, and an action that ran could *re-arm* a
  counter being destroyed or read a region whose destroy had completed. So the destroy rules of 10.2 wait
  for the last round's action to have started, not only for its *firing*. In Charm++ the action is the
  callback's entry method, and for the application it has started when that entry method has begun.
  The counter's handler queues the action's message for a counter with a priority, or for an object on
  another PE. A queued action for an object on the owner's PE is dropped at its delivery if its counter
  has been destroyed, by one local check of the counter id and round that the message carries (Q25).
  An action queued for an object on another PE is not dropped: it can run after the destroy's callback,
  and for the application it has started when its entry method has begun.
- **Automatic re-arm** is opt-in for each counter: the flag `CMI_COUNTER_AUTO_REARM` in
  `CmiCounterCreate` (C++ `CkCounter::AutoRearm`). It is not a build option; counters with and without
  it coexist. The runtime *re-arms* the counter just before running its action. It is safe only when both hold:
  - the action is the last use of the data, i.e. it copies or consumes the data before returning;
  - no origin can issue the next round's *put* before the action has run.

  It is not the default because a *put* that lands after an automatic *re-arm*, while the owner still uses
  the data, passes every check of section 11.
- A contribution that arrives between *firing* and *re-arm* takes the word below zero. It does not *fire*,
  and after the *re-arm* it counts toward the next round, so counting stays correct even then. Such an
  arrival means the origin did not wait for readiness (W1), so error-checking builds abort on it.

The rule that whoever moves the word to exactly zero *fires* covers both the last contribution and an
early round. A round *fires* exactly once.

### 4.3 Ordering

None between contributions. A contribution is whole when counted: its bytes are all visible.

### 4.4 Several regions or several counters

Allowed in any combination, through targets (3.1). A *put* names one target: one destination piece and at
most one counter.

### 4.5 Source completion

The local counter given to `CmiPut` is *decremented* when the source buffer may be reused. Local
completion sends no message (section 9), except under announce-then-read (8.2), where the owner's release
tells the origin. A *put* with no local counter must not have its source
modified until something else tells the application it is safe (for example the next round's data
from the same neighbor, the double-buffering argument in charm-notes, charm_best_practices.md:2198).

When the source may be reused depends on the machine. A write completes locally when the
NIC has read the source. Where the runtime carries a cross-host *put* out as announce-then-read (8.2), the
source stays in use until the owner's get completes, at least a round trip later. A code that reuses
its source "when the next round arrives" relies on the timing; give `CmiPut` a local counter instead.

### 4.6 Variable-size contributions

A piece has a capacity. A *put* of fewer bytes is allowed; its length must reach the owner. The signal
has no room for it (16 bits name the counter), so the length travels with the data: each piece declared
`CMI_PIECE_VARSIZE` reserves an 8-byte length word just before its data. The 8 bytes must belong to the
region: a piece allocated by `CmiRegionAlloc`, or a user piece declared with its own header space. They
cannot be taken from inside a user array, and attach checks refuse it. The runtime writes
`[length | data]` as one transfer, so the length is visible whenever the data is. Within a host the
origin copies the data, then writes the length word, then *decrements*, so both are visible when
the counter *fires* (5.4). Across hosts the length word and the data go in one write with a two-entry
gather list on the source side (the length word, then the data); where LCI or the provider cannot take a
gather list (to be checked, as in 7.3), the runtime first copies both into a registered staging buffer. The action reads
`CmiRegionPieceLength(r, piece)`. A *put* larger than the capacity is refused at the origin (it knows
the capacity from the target): `CmiPut` returns an error, and Charm++'s `CkPut` will abort (11). Growing
a piece is a teardown and rebuild (section 10).

### 4.7 Get

`CmiGet` reads a piece of a remote region into local memory and *decrements* a local counter when the
bytes are in place. The owner is not told unless it asks (section 9.2). *Gets* serve data that stays valid
while readers fetch on demand; *puts* serve everything iterative. A *get* also serves a PE that can
take data only when it is ready (its buffer is in use, or memory is short): the PE that has the data
exposes it as a region, as its owner, and the other *gets* it when it has room, as the origin. That is
what the Post API's delayed post does for messages (13).

### 4.8 Quiescence detection

- **Created count.** A *put*, or a signal (`CmiSignal`), increments it on the origin's PE when it is
  issued.
- **Processed count.** It is raised in bulk on the owner PE when the round's action runs from the
  scheduler, or when the counter's handler drops the action after a destroy (4.2). The amount is the
  round's N: with manual *re-arm*, the N that round was armed with. The other-process origins of case
  (b) never touch QD counters. The poll-time handler touches only
  the QD counters of the PE it runs on, for *puts* without a counter (below); that is safe because the
  handler runs on that PE's own thread, and QD sums the counts over all PEs.
- **The action message** is not counted separately; the bulk step stands for it. Between the *firing* and
  the action, the created count exceeds the processed count, so QD waits for the action, as it should.
- **A partly filled round** holds quiescence off, because work is outstanding. A counter destroyed in
  mid-round adds the contributions it has received (N minus the remaining count) to the processed
  count; otherwise QD would never complete.
- **No remote counter.** A *put* without one is counted processed when its data is visible at the
  owner, not at its local completion: on cxi's emulated path local completion comes before the bytes are
  visible (5.4), and QD could finish before they land. Within a host the origin counts it after its
  copy. Across hosts the *put* carries a signal anyway, with a QD-only `rcomp` (5.5), and the poll-time
  handler counts it on its PE.
- **Local counters.** A *put* that names a local counter with an action also counts one created on the
  origin's PE when it is issued, and the local counter's action raises the processed count in bulk
  by its N when it runs, as a remote counter's does. Counting the action only when the local counter
  *fires* would be too late: the remote side can be processed before the local completion arrives, and
  QD could finish in between, before an action that may start new work. A local counter without an
  action adds nothing.
- **Gets.** A *get* is created at issue and processed at its completion, both on the reader.
- **Charm++'s own messages** (phase 4). The detaches, replies, count requests, access updates and
  acknowledgements of 10.2-10.3 are counted as any message, and a migration hold from its raise to its
  release (10.3). A detach
  callback pending at an origin is counted from the detach call until it has sent its reply, since
  Converse does not count it. A counter's migration carries no contribution (10.3), so it
  adds nothing.

SpECTRE, Enzo-E and ChaNGa start phases with `CkStartQD` or `CkWaitQD` (section 17), so this is required
before any of them adopts *puts*.

### 4.9 Readiness patterns

W1 leaves readiness to the application. The design serves three patterns, and the argument for each is
written out so that users can check their own code against it. In each, remember that a *put* is not a
message: it lands when it arrives, whatever the owner is executing.

1. **A reduction between iterations.**
   - Conditions: no object starts iteration i+1 until the reduction of iteration i has completed, and
     every object contributes to that reduction only after it has finished using the data it received
     in iteration i.
   - Result: no *put* of iteration i+1 can land while an owner still reads iteration i's data, so one
     buffer is enough.
   - The order inside an object matters. With `contribute(); compute();` a neighbor's next *put* can land
     while `compute()` still reads.
   - Rule for users: *re-arm* where you contribute.
2. **Two buffers by parity**, for codes without a reduction every iteration.
   - Setup: each owner has two regions per neighbor (and two counters), and iteration i lands in region
     i mod 2.
   - Argument: A *puts* its iteration i+2 data into the region that held iteration i only after computing
     iteration i+2's boundary. That boundary needs B's iteration i+1 data, and B sends it only after its
     last read of the iteration i data that A *put*. So the region is free when the *put* lands.
   - Rule for users: send your next round only after your last read of the round before, and *re-arm*
     that round's counter before you send. *Re-arming* after the send lets a correct *put* of round i+2
     arrive before the *re-arm*; counting stays right (4.2), but error-checking builds report it.
3. **A release credit**, opt-in, for producer-consumer streams whose logic gives no such guarantee (a
   producer may run ahead of its consumer, as in a stream of MoE tokens). It is the credit of
   `CkChannel` (#4312; Appendix A.1), built from the objects of this design.
   - Setup: the consumer gives the producer a target for its region, as for any *put*. The producer creates
     a credit counter with N = 1 and gives the consumer a target with that counter and no region.
   - When the consumer has finished with a round's data, it *re-arms* its own counter and calls
     `CmiSignal` on the producer's credit target. `CmiSignal` is a contribution with no data.
   - The producer issues its next *put* only after its credit counter *fires*. Until then it keeps the data
     itself. `CkChannel` (section 13) does this queuing for the application.
   - In `CkChannel`, which allows migration at any time, a *put* made while the consumer migrates is
     staged without waiting for the credit, and the credit is debited when the staged *put* has been
     read (`onStagedDone`; C.8.4). For regions no *put* is made while the owner migrates (10.3).
   - The application still decides when the buffer is free, so W1 holds. The runtime only carries the
     signal and holds no *put* of its own accord.
   - Cost: one small transfer per round. The release credit of the device channels measured 0.5 us to
     another host and 2.2 us within a host, with the libfabric registration cache on (Appendix A.4.5).
   - Rule for users: release when you are done with the data, and use this pattern when neither of the
     first two patterns applies.

Applied to the two uses the design claims:

- **Halo exchange** (the example of 7.1).
  - Pattern 1 applies if the code reduces every iteration (Jacobi with a convergence test); pattern 2
    otherwise.
  - With neither, *putting* faces straight into the ghost layer of the live array is the jacobi3d bug
    fixed in #3980.
- **FFT transpose** (NAMD's PME, G2).
  - An origin sends its step s+1 data to a pencil only after it has received that pencil's step s
    result in the backward transpose.
  - The pencil sends that result only after its last read of its step s buffer, because its forward FFT
    and onward send come first.
  - This is pattern 2's argument, with the backward transpose in the role of the partner's next round.
    One buffer per direction is enough.

### 4.10 Other runtime services

- **Load-balancer communication records.**
  - A *put* records its bytes on the origin's edge to the owner object when it is issued, as a
    message send does, so comm-aware balancers see the traffic.
  - The edge must be keyed by the owner's own array manager. Aditya's channels first recorded the edge
    under the origin's manager with the owner's element id, which pointed it at the wrong object
    (Appendix A; PERSISTENT_COMM_PLAN.md, 2026-10-18 10:25).
- **Projections.** Two events: *put* issued (origin) and round *fired* (owner, when the action runs).
- **Record-replay.** Out of scope for the first version. Which contribution completes a round varies
  between runs, and region contents are not recorded. A `+record` run that creates a region prints a
  warning.
- **`CkExit` with puts in flight.** Treated like messages in flight at exit. The runtime does not wait for
  them, skips release notices, and deregisters memory only after the network is shut down, so a late
  completion cannot touch freed memory.
- **Attribution of copies.** Same-host copies run in the origin's entry method and are charged to
  it. Copies the owner makes (host to device, 8.2) run on the owner PE (W7), charged to the owner. Poll-time work is only that bookkeeping (W7).

## 5. The counter: one atomic word for every locality

### 5.1 Where the word lives

Each process has a counter table of fixed-size entries (one 64-byte line each, to avoid false sharing
between counters): the atomic word, the owner PE, the *re-arm* count, the action, a generation number and
the preallocated action message reference. The table has one slice per PE of the process, and a PE's
slice holds up to 65536 entries, the limit the 16-bit signal sets per PE (5.5). A target carries its
counter's slice and index, so an origin needs no fixed formula to find the entry.

- With IPC on, the table is a shared-memory area of its own, not part of the IPC message segment: that
  segment defaults to 8 MiB and already fills (3.2). Host peers map the area when they first *attach* to
  a target of that process. The area reserves address space for every slice at its limit (4 MiB per PE) but uses
  memory only for the entries touched: on Linux a tmpfs-backed shared mapping allocates a page when it is
  first written, so a PE with 100 counters uses two pages. In phase 3 the area is the POSIX
  shared-memory object `/cmi<pid>n<node>c`, made at the process's first `CmiCounterCreate` or `CmiRegionCreate`
  when it has host peers; it also holds each PE's fired list (5.3).
- With IPC off, the table is ordinary process memory, and host peers in other processes contribute
  over the network path (5.2 c), so no other process ever touches the word.

`+counter_table N` lowers the per-PE limit, for machines where reserving 4 MiB of address space per PE
matters.

**Width.** The word is a signed 32-bit integer. A round usually counts a handful of contributions (6 or
26 for a halo exchange), but two things need more than 8 or 16 bits:
- the word goes below zero when the next round's contributions arrive before the *re-arm* (4.2), down to
  -N if the whole next round arrives first, so it must hold -N to N;
- transposes and gathers count every PE of a row or of the job: a pencil FFT row can have thousands of
  origins, and a gather to one PE on Frontier about 527,000 (about 9,400 nodes of 56 PEs).

A narrower word would save nothing: each entry already takes a 64-byte line, an atomic add costs one
instruction at every width on x86-64 and aarch64, and the network signal carries the counter's index,
not its value (5.5).

### 5.2 Who updates the word

| origin | who executes the *decrement* | how it reaches the word |
|---|---|---|
| (a) same process (same or other PE) | the origin's thread, after its copy | process address |
| (b) other process, same host | the origin's thread, after its copy | its mapping of the owner's counter area (5.1) |
| (c) other host (or same host without IPC) | the LCI remote-completion handler in the owner process, on whichever PE thread is polling that device | process address |

All three are CPU atomic read-modify-write operations on the same 32-bit word, from cache-coherent cores
of one host. They are therefore linearizable with respect to each other, whatever mix of origins a
round has. This answers whether shared-memory and network contributions can be combined on one counter:
they can, because both end in a CPU atomic on the owner's host; what cannot be combined is a CPU atomic
with a NIC atomic, which this design never uses (W10).

Requirements to make (b) correct and checked:

- `std::atomic<int32_t>` must be lock-free (then it is address-free, so two mappings of the same page
  work). Add `static_assert(std::atomic<int32_t>::is_always_lock_free)` (true on x86-64 and aarch64);
  reconverse's IPC queue already relies on the same property without asserting it (survey, item 5).
- The word must not be shared with any process-local lock or non-atomic data.

### 5.3 Firing in each case

The contribution that took the word to zero *fires*:

- (a) and (c): `CmiPushPE(owner, actionMsg)`. In (c) this runs at poll time, on the polling PE: the step 1
  prototype already pushes from the same place.
- (b): the *firing* thread is in another process, so it cannot use `CmiPushPE`. It pushes the counter's
  index onto the owner PE's *fired list*: a lock-free stack in the counter area (5.1), whose head is one
  cache line in the area's header and whose links are a field of each counter's line. The owner PE takes
  its whole list with one exchange once per scheduler iteration, where it already takes its IPC receive
  queue (`CmiSchedulerPollIpc`), and pushes each counter's preallocated message with `CmiPushPE`. An
  empty list costs that iteration one load. The list is pushed one element at a time and only taken
  whole, the rule that makes the IPC pool's lists safe without a lock. A counter is on the list at most
  once, since it *fires* again only after a *re-arm*, which is legal only once its handler has started.
  - An earlier version of this design pushed the preallocated message itself onto the owner's IPC
    receive stack `rq[ownerRank]`, as an IPC block in the owner's own segment. Phase 3 does not: one
    block per counter would take space from the owner's 8 MiB message pool for the whole run (blocks never
    return to the pool's heap), and it would need variants of `CmiAllocIpcBlock` and `CmiPushIpcBlock`.
  - A destroy can complete between a peer's *firing* *decrement* and its push. It must not return the
    index to the free list (10.2) while the push is pending, so it keeps the index of any counter that
    has *fired* and whose handler has not started, and the handler returns the index when it finds the
    counter gone. The same rule covers a message already queued.
- On the same PE the *firing* contribution also queues (never calls the action inline), so an action never
  runs inside a *put* call.
- **The preallocated message never reaches user code.** It is a small Converse message owned by the
  runtime, which carries the counter's index. `CmiPushPE` puts it on the owner PE's first-in-first-out
  thread queue, which the scheduler drains before `CsdSchedQueue`, so the action runs ahead of every
  queued entry method, whatever its priority. Phase 4 will keep that as the default. A Charm++ counter
  created with `CkEntryOptions` will instead send its action's message into `CsdSchedQueue` with that
  priority, at the cost of a second scheduler entry.
  Its handler, a runtime function (the counter's handler), runs on the owner PE when the scheduler
  takes the message off the queue: it reads the counter index; if the counter's destroy has been
  called, it stops there (4.2); otherwise it *re-arms* the counter if the counter is automatic, then
  runs the action.
  - An entry method on the owner PE is invoked directly from the handler, with a message allocated there
    (an empty one for a method without parameters), as an inline callback is. That costs one scheduler
    entry; queueing a second Charm++ message would cost two (charm #4022), which only a counter with a
    priority pays (above).
  - Any other callback (an entry method on another PE, a main chare, a function) is sent from the handler
    as usual.
  - The entry method's message is then an ordinary message: Charm++ frees it when the method returns,
    and SDAG keeps it until a `when` uses it. Neither touches the counter's message.
- So one preallocated message per counter is enough: the counter cannot *fire* again until its handler
  has started, because *re-arm* is legal only from then on (4.2), and from then on the message is off the
  queue. *Firing*, at poll time or in an origin's thread, never allocates; the action's message is
  allocated on the owner PE, in the scheduler.
- An earlier version of this design delivered the preallocated message itself to the entry method. Then
  Charm++ freed it when the method returned while a later round could already have queued it again
  (a *re-arm* inside the method followed by a full round), and a callback to another PE took it away
  altogether (review of #4284).

### 5.4 Why the owner sees the data (memory ordering)

- Shared memory, (a) and (b): each origin copies, then `fetch_sub` with release. All *decrements* are
  read-modify-write operations on one atomic, so each later *decrement* continues the release sequence of
  every earlier one; the *firing* *decrement* is acq_rel, so it synchronizes with every earlier
  origin. The push onto the owner's queue or fired list (release) and the owner's take (acquire) carry
  that to the owner PE. Cross-process, this holds because the atomics are address-free (5.2).
- Network, (c). This is the one place the design states the argument for each provider.
  - **InfiniBand RC (ibv, Anvil).** RDMA write with immediate is one operation. Its completion at the
    target is generated only after the write's data is placed in memory, and the CQ poll has the needed
    read barrier. The handler then *decrements* with release as above.
  - **Slingshot (cxi, Delta and Frontier).** CXI 2.3.1 has no RMA write with immediate: it refuses
    `FI_REMOTE_CQ_DATA` (Appendix A.4.2). The LCI that reconverse pins (a8127fa) uses native
    `fi_writedata` on cxi when `FI_CXI_ENABLE_WRITEDATA=1` and libfabric is 2.5 or later
    (backend_ofi.cpp:75-79, 220-227); then the signal is one operation, as on ibv, untested so far.
    Otherwise LCI emulates the signal as the write, followed,
    after the write's completion, by a zero-length message carrying the signal. Local completion
    of a write does not by itself mean the bytes are visible at the target (8.1;
    charm_best_practices.md, "A notification after a one-sided put must take the same channel as the
    put"). So the *decrement* in that message's handler is correct only if the write's completion is
    delivery-complete (`FI_DELIVERY_COMPLETE`), or if the provider orders the send after the write
    (`FI_ORDER_SAW`) and the signal goes on the same LCI device as the write.

    Phase 1 established on Delta (libfabric 2.3.1, so the emulation; jobs of 2026-11-25):
    - cxi does not offer send-after-write ordering (`fi_info` lists no `FI_ORDER_SAW`), so the signal is
      correct only after delivery completion. LCI's emulated write requests it
      (backend_ofi_inline.hpp:307), and cxi honours it.
    - LCI sends a write of up to 64 bytes inline and reports its completion at once, before the data
      has reached the target, and then sends the signal. A stress test of 20,000 *puts* per pair with
      `+lci_ndevices 2`, in which each handler checks a sequence number at both ends of the payload,
      caught signals that arrived before their data, on one node and on two. The 2,000-*put* runs
      passed, as Aditya's checksums had.
    - So reconverse asks LCI for network completion (`comp_semantic(network)`) on every emulated put with
      signal (reconverse main since #342, merged as 50612f1; charm's reconverse pin, 09725a5, does not
      include it yet). LCI then does not send the write inline, and sends the signal only after the write's
      delivery completion, at every size. The same stress tests pass.
  - On cxi without native `fi_writedata`, G1's "one *put* and one notification" is two network
    operations. Median one-way latency on Delta, two nodes, Release build:

    | size | put with signal (emulated) | message |
    |---|---|---|
    | 8 B | 8.8 us | 3.5 us |
    | 1 KiB | 9.1 us | 3.9 us |
    | 8 KiB | 9.6 us | 9.7 us |
    | 64 KiB | 10.9 us | 11.2 us |

    A message wins by about 5 us up to 1 KiB; from 8 KiB, where the message leaves LCI's eager protocol, the
    two are level. So a *put* of at most `+put_message_max_bytes` travels as one message that carries its
    data and its signal, and the owner's handler copies the data into the piece. The default is LCI's eager
    limit (about 8 KiB) where LCI emulates the signal, and 0 where the network writes with immediate data.
    For those sizes a round costs one handler on the owner PE per contribution, which copies and
    *decrements* (W7), not the one scheduler entry per round of G2: the owner PE pays that work to save each
    origin about 5 us. On Anvil's ibv the native put with signal was level with a message at 8 bytes and
    faster above (4.75 against 4.62 us at 8 B, 5.67 against 7.82 us at 8 KiB, Debug build).
  - For device memory, see 8.4.

### 5.5 Signal encoding

On the network the 16-bit signal is the counter's table index. The remote-completion id (`rcomp`,
15 bits) chooses what the index means. LCI's fast-path immediate data is the 16-bit tag plus the 15-bit
`rcomp` (lci src/core/progress.cpp:21-22). One `rcomp` per owner PE and per kind makes the 65536 limit a
per-PE limit, not a per-process one. Per process it would be tight: 64 PEs with
over-decomposition and several counters per object. Proposed `rcomp`s: counter *decrement*; per-pair message ring (section 12.2); a *put* without a counter, counted only for QD (4.8). Reconverse registers one `rcomp` today, for active
messages (comm_backend_lci.cpp:57-61, 307-309). LCI gives a handler completion no context pointer, so
the backend keeps one completion object, with its own callback, per owner PE and kind (phase 1). A
`CmiSignal` with no data is an active message instead (3.2). Generation numbers do not fit in the
signal; the destroy accounting of 10.2 makes reuse of an index safe without them.

## 6. Host data paths by locality

| locality | region from `CmiRegionAlloc` | region from `CmiRegionCreate` (user memory) | *decrement* |
|---|---|---|---|
| same PE | memcpy by the caller | same | (a) |
| same process, other PE | memcpy by the origin's thread | same | (a) |
| same host, other process, xpmem | memcpy through the origin's mapping of the region arena (3.2) | memcpy through an xpmem attachment made when the origin's process *attaches* (the address space is already exported) | (b) |
| same host, other process, shm mode | memcpy through the origin's mapping of the region arena (3.2) | *put* through the NIC (loopback RDMA; the region is NIC-registered) | (b) / (c) |
| same host, IPC off | *put* through the NIC | *put* through the NIC | (c) |
| other host | RDMA write with immediate data into the region | same | (c) |

Notes:

- Within a process there is no message at all: one memcpy and one atomic. Today's zerocopy APIs memcpy
  and also send messages in this case.
- Across processes on a host, the copy is done once, by the origin, straight into the destination.
  Today `+ipc` copies a message into the receiver's pool and the application then copies it again.
- CMA (`process_vm_writev`) would serve user memory in shm mode, but it is compiled out of reconverse
  and depends on ptrace permissions; not assumed (W8).
- **xpmem is the requirement** for direct same-host writes into user memory. Without it, same-host
  *puts* into user memory go through the NIC. Phase 3 found `/dev/xpmem` on Anvil's compute nodes, where
  its xpmem paths pass. Delta's compute nodes have no device (an `/opt/xpmem` install exists), so there
  user memory takes the NIC. Frontier is still to check.
- **Measured in phase 3**: round trip in us, two processes with one PE each, bound to their own cores,
  Release build. Same-host rows are on one node.

  | path | Anvil 8 B | Anvil 64 KiB | Delta 8 B | Delta 64 KiB |
  |---|---|---|---|---|
  | `CmiPut` into an arena region | 1.3-1.45 | 4.3 | 1.2-1.3 | 4.1-4.3 |
  | `CmiPut` into user memory through xpmem | 1.9-2.0 | 5.2-5.3 | - | - |
  | message through the `+ipc` pool | 2.4 | 30.8 | 2.3-2.5 | 40-41 |
  | `CmiPut` across nodes | 3.8 | 18.1 | 7.1-7.2 | 24.4 |

  A 64 KiB message through the pool is no faster than one through the network, even with
  `++ipccutoff` raised past it: the benchmark's message mode copies the data three times (`CmiSyncSend`,
  into the pool block, and in the handler into the destination buffer).
- **Not verified, to check in phase 2**:
  - on ibv, an RDMA write with immediate consumes a pre-posted receive that is shared with eager
    traffic, which matters when there are many *puts*;
  - one memory registration per user region runs against cxi registration limits and the kdreg2 cost
    seen on Frontier. One registration of the whole arena could serve `CmiRegionAlloc`; phases 2 and 3
    register each region on its own, as for user memory.
- **Source buffers are not registered in advance (measured in phase 2, Delta, cxi).** `CmiPut` takes
  any source memory, and LCI registers a source larger than its copy limit for that one *put*;
  reconverse turns LCI's own registration cache off on OFI and relies on libfabric's. With that cache
  on (the default; cxi caps it at 4096 entries), a source reused every round, and sources rotated among
  64 or 1024 buffers of up to 4 MiB, cost the same. With the cache off, every *put* pays a registration,
  about 30 us at 16 KiB and 200 us at 4 MiB. Memory mapped afresh for each *put* pays the registration
  each time, since the unmap drops the cached entry; from 256 KiB, writing the new pages costs more than
  that. So phase 4 adds no source-region option to `CkPut`, unless an application with more distinct
  source buffers than the cache holds shows the cost. Anvil (ibv) was not measured.
- Large contributions within a host: a single-thread memcpy of 16 MB took 501 us on Anvil (33 GB/s), more
  than the NIC's 12.5 GB/s; the direct copy stays the default at every size until measured otherwise.

## 7. Strided layouts

A piece of a region is always contiguous (Q84). Only the origin's source may be strided:
`CkPutOpts().srcLayout(l)`, or the `srcLayout` argument of `CmiPut`. The origin copies or gathers its
source into the contiguous piece and makes one *put*. The owner's entry method copies each face from its
piece into its own array, the same copy applications write today when they unpack a message.

### 7.1 Descriptor

`CmiLayout` describes up to three nested levels: element block bytes `b`, and for each level a count and
a byte stride. Example, an origin's 64^3 array of doubles with one ghost layer stored in a 66^3 array, C
order; the faces it sends to its neighbors are its source:
- the two i-faces are contiguous (one block of 66*66*8 bytes);
- the two j-faces are 64 runs of 64 doubles (b = 512 B, stride 66*66*8);
- the two k-faces are 64*64 single doubles (b = 8 B, strides 66*8 and 66*66*8).

Each face lands in a contiguous piece of the owner's ghost region, and the owner copies it from there into
the ghost layer of its own array. The reader of a *get* may give a layout for its own destination (7.4).

Why the owner's pieces are contiguous (Q84):
- Across hosts, a strided destination needs a gather at the origin, a *put* into a contiguous buffer at the
  owner, and a scatter from it by the owner: the same two copies as a message's pack and unpack.
- Within a host, a strided destination saves one copy, but *putting* faces straight into the ghost layer of
  the live array is safe only under one of the readiness patterns of 4.9. With neither, it is the jacobi3d
  bug fixed in #3980.
- A program does not know whether its origins share its host, so the rule cannot differ by locality.

### 7.2 Within a host

The origin copies from its source layout into the contiguous piece directly (a strided copy; device
regions use `cudaMemcpy3DPeerAsync` / `hipMemcpy3DPeerAsync`, section 8), then *decrements* once for the
piece. No staging, no packing by the application.

### 7.3 Across hosts

An RDMA write targets one contiguous remote range, and a piece is one. The runtime gathers the source into
a registered contiguous buffer at the origin, or posts the write with a scatter-gather list on the source
side when the block count is at most the device's limit, removing the origin's copy (whether LCI exposes
this is to be checked). It then makes one *put* into the piece, which *decrements* the counter as a
contiguous *put* does. Nothing is staged at the owner, and the owner PE runs nothing for the transfer
beyond the counter's bookkeeping (W7). The gather is driven by the layout, in the runtime, not by
application pack code (W5).

No gate. With the owner's copy out of its piece, a strided face costs the two copies of a message's pack
and unpack, and the *put* saves what it saves for contiguous data (the message's allocation, header and
protocol), which M3 measured with the contiguous faces of commbench `halo3d`. What `halo3d` with strided
faces still measures is the runtime's gather against an application's own pack loop, and how much a
source-side scatter-gather list saves.

### 7.4 Gets into strided memory (Q84)

A piece is contiguous, so a *get* reads one contiguous range of the owner's region. `CmiGet` takes the
reader's own layout for its destination, and applying it is a copy in the reader's memory:
- **Within a host** (one process, or xpmem): the reader copies from its mapping of the owner's region into
  its strided destination, as in 7.2, and *decrements* its local counter. Device regions use
  `cudaMemcpy3DPeerAsync` through the IPC mapping.
- **Across hosts**: one RDMA read into a registered contiguous buffer of the reader, or a read with a
  scatter-gather list on the reader's side where the device allows it (as in 7.3); the reader's PE then
  copies the data into its destination by the layout.

Use: reading stable data on demand, where the reader decides when and what (a patch of a distributed
array, as in Global Arrays; an analysis chare pulling a slice; AMR reading a coarse parent's patch). Not
for iterative halo exchange: a *get* needs two synchronizations per round (the data is ready; the reader
is done), a *put* one. None of the applications surveyed uses a zero-copy *get* today (section 17).
Proposed: the reader's layout in phase 5, with source layouts (the same copy code).

## 8. Device memory

### 8.1 Today (survey)

- nocopydevice: same process D2D copy; same host D2D through a staging comm buffer only with `+gpushm`
  (two copies, two events; measured 13-46% slower than RDMA get at 2-16 KB, #3960), otherwise silently
  through the NIC; other hosts GPUDirect RDMA get. Completion through hapi event polling or an ack.
- `CkChannel` (#4312, which removed `CkDevicePersistent`): one fixed device buffer per channel, one
  sender, and a release credit. Same process: a D2D copy on the sender's stream, a PE's copies on one
  stream within one entry method batched into one copy operation. Same host: a copy through a CUDA/HIP
  IPC mapping opened once per process, with credits and arrival notes in shared memory. Other hosts, or
  where the IPC handle does not open: the sender announces the *put* and the receiver reads it with RDMA.
  Migration of either side, at any time, needs no new exchange (C.9.1). The *put* waits for the producing stream without
  blocking the PE.
- HAPI reports completions per stream (#4315): a callback runs once its own stream's work completes, and
  a completion is detected by a pinned flag (the default on CUDA) or an event query (the default on
  HIP).
- No remote-completion signal anywhere on recharm; no GPUDirect flush anywhere; LCI forces zero-copy for
  device memory registrations and turns a put with remote completion into `post_putImm`
  (communicate.cpp:171-176, 488-505), untested on device memory over ibv. On cxi, LCI has no hardware
  put-with-immediate and emulates it as the write plus a zero-length message (next item).
- The channels as first built on charm branch rate-aware-gpu-lb (Appendix A):
  - Against `nocopydevice` they were 3-10 us faster per message (27.1 to 17.5 us one way between two processes on one A40 node).
    jacobi3d at 128 KB faces is 38% faster per iteration (1162 to 704-720 us, 8 A40s); the gain is 1-5% at 512 KB and 2 MB, and nothing in leanmd.
  - The measured gain is the removed per-message host work: descriptor, lookup, landing decision, ack. It is not bandwidth.

### 8.2 Proposed paths

The counter is always the host word of section 5; the action always runs on the owner PE's host thread.
Open question 16 asks whether a *firing* may instead write a word that a GPU stream waits on, and
open question 17 whether CUDA and HIP graphs should carry the owner's device work.

| locality | data movement | when the *decrement* happens |
|---|---|---|
| same process (same or other GPU) | D2D copy (3D variant for a strided source) on the producer's stream, issued at the call; completions batched per PE, stream and device (8.6) | when the batch's completion runs, by the origin's PE: (a) |
| same host, other process | CUDA/HIP IPC handle of the destination opened once when the origin's process *attaches* (ref-counted per process, as `persistIpcPtr` does, ckrdmadevice.C:676-715); D2D copy straight into the mapped region | when the copy's event completes, by the origin's PE, on the shared word: (b) |
| other host, GPUDirect available | RDMA write with immediate data from device memory to device memory | in the remote-completion handler: (c) |
| other host, no GPUDirect | device to pinned host staging, host *put* with signal into a pinned staging slot at the owner, host to device copy issued by the owner PE (W7), *decrement* after that copy's event | (c), deferred to the event |

The source side never blocks: the *put* waits for the producer's stream through a completion that the
poller checks, as `CkChannel` does (#4312).

Three rules from Aditya's channel measurements (Appendix A.4.1, A.4.2, A.4.6):

- **The cross-host verb is chosen per machine.** `CmiPut` across hosts is carried out either as a
  write with signal or as announce-then-read:
  1. the origin sends a small announce message carrying its source registration;
  2. the owner's poller issues a get into the region;
  3. the *decrement* happens at the get's local completion on the owner's side.

  The write into device memory measured 10.9 GB/s (3.7 GB/s per direction with both hosts writing) against
  16.1 and 12.5 GB/s for a read on A100 nodes over Slingshot; Frontier runs every verb at 24 GB/s. On Delta's
  A40 nodes, through the whole channel path with both hosts sending, the owner's read reached 14.2 GB/s
  between hosts against 4.9 GB/s for the write with a signal; within a host both reached 24.1 GB/s (#4312).
  Both paths are kept. Where reads and writes have the same bandwidth (Frontier), the origin writes with a
  signal. Where reads are faster (Delta's A100 and A40 nodes), the owner reads above the size the startup
  probe measures. The choice comes from that probe or a machine table, and the API does not change.
  `CkChannel` reads across hosts at every size, which suits Delta; the write with a signal comes with phase 6.
  With announce-then-read the source stays in use until the owner's get completes, so the local counter
  *fires* later.
- **Announce-then-read costs messages both ways.** A read's completion is reported only to the reader,
  the owner; the origin learns that its source may be reused only from a release the owner sends
  back. So a *put* carried out this way is an announce, a read and a release, not G1's one *put* and one
  notification, and the release is the one message that goes back to an origin (9.1, 9.2). The release
  delays only the origin's reuse of its buffer, not the owner's notification. `CkChannel` sends a DONE
  when its read completes instead, so its origin's source is free before the release, and the credit
  that its release sends is dropped in this mode (C.8.3).
  - It is used only above a size where the read's bandwidth repays the announce, which adds about one
    small-message latency before the read starts (3.8 us one way for 8 B on Delta). Below that size the
    runtime writes, even on those machines.
  - The size depends on the traffic. With one host sending, a read saves 1/10.9 - 1/16.1 GB/s, about
    0.03 ns per byte, which repays 4 us at about 130 KiB. With both hosts sending at once, as in a halo
    exchange, it saves 1/3.7 - 1/12.5 GB/s, about 0.19 ns per byte, which repays 4 us at about 20 KiB.
    Both figures are estimates. The startup probe measures the threshold for one-way and two-way traffic
    separately, and the runtime uses the one that matches.
  - The estimates also assume the owner issues the read promptly. If the read has to wait for the owner
    PE's scheduler (W7 limits poll-time work to bookkeeping), a busy owner delays it further.
  - **First, find out why the write is slow.** 3.7 GB/s for GPUDirect writes is far below the link rate,
    while reads into the same memory reach 12.5. A gap like that can come from the node's PCIe
    configuration (for example, whether the GPU accepts the NIC's writes with relaxed ordering), not from
    the hardware. On the A40 nodes, relaxed ordering is off in the NVIDIA driver
    (`EnablePCIERelaxedOrderingMode` 0) and in the cxi driver's settings (`acxt_*_ro` all N); whether the
    NIC's writes use it is not known. If configuring the nodes fixes the write, announce-then-read is not
    needed on them. This is checked in phase 6.
- **On cxi a put with signal is two network operations, unless native `fi_writedata` is enabled (5.4).** LCI emulates it as the write, then after the
  write's local completion a zero-length message carrying the 16-bit signal. Whether the data is visible
  when that message's handler *decrements* depends on the conditions of 5.4, which are not yet established.
- **Same-host device puts are batched.** An origin's *puts* on one producing stream go into one
  `cudaMemcpyBatchAsync` with one completion event. The batch is flushed when the stream changes, at 256
  *puts*, when the entry method returns, and at idle. The origin then *decrements* each counter once by
  the number of its *puts* in the batch. With one event per *put*, leanmd's copy engine ran 41 ms per step
  longer than with the batched zero-copy path.

### 8.3 Strided device data

Within a host, a 3D peer copy from the origin's strided source into the contiguous piece. Across hosts,
a gather kernel on the origin's stream into a registered contiguous device buffer, then one *put* into the
piece. The owner runs nothing for the transfer beyond the counter (Q84); its own kernel reads each face
from its piece, as an unpack kernel does today.

### 8.4 Visibility of GPUDirect writes

The CPU seeing the completion does not by itself guarantee that later GPU work sees data the NIC wrote
into GPU memory. CUDA reports per device whether it orders such writes (device attribute
`cudaDevAttrGPUDirectRDMAWritesOrdering`) and provides `cudaDeviceFlushGPUDirectRDMAWrites` (CUDA 11.3 and
later) for devices that do not. The runtime queries the attribute once and, where needed, flushes once per
*firing*, on the owner PE, before running the action, not once per contribution.
For ROCm an equivalent has not been identified; open question. Nothing in charm, reconverse or LCI calls
a flush today (survey).

### 8.5 Device risks to retire first

1. A device-to-device put with immediate data on Delta (cxi, A100) and Frontier (cxi, MI250X); on Anvil
   the CUDA 11.4 dmabuf gap must be checked first.
   - Aditya ran it on Delta A40s over cxi (2026-10-19), using LCI's emulation.
   - LCI passed the zero-length signal message to `CmiAlloc(0)`, which returns NULL. He patched this
     locally; phase 1 fixes it in reconverse's allocator for LCI (Appendix A.4.3), and its host-memory
     puts with signal pass on Delta's cxi. Device memory on cxi has not been run with it.
2. Cost of the flush per *firing*.
3. CUDA IPC handles on Delta with one GPU visible per task fail (`+gpushm` abort in `hapiInit`,
   #4228's one failing step); *attaching* must fall back to the NIC path, not abort.

The phase 6 plan (commperf PHASE6-GPU-PLAN.md, not in this repository) turns these into experiments
E1-E6, run first as its milestone G0.

**A device region's owner stays on PEs with a device (Q103).** At every migration the path is decided again
from the new locality (10.3): an origin's next put attaches to the new target and finds the same process, the same
host through IPC (G2) or another host through the network (G3), so any change of locality among PEs with devices is
handled. A device region does not change its memory kind: an object that owns a device region migrates only to a
PE with a device, and a migration to a PE without one aborts with a message naming the region (added with device
region migration in G5). Heterogeneous clusters with hosts without GPUs are not supported for such objects, in the
first cloud spiral either; `reopen` with host memory would be added only for an application that needs it.

### 8.6 Device regions within one process (G1, reconverse#378)

Phase 6 proceeds by milestones G1-G8 (15). G1 (reconverse#378, merged 2026-12-11) gives Converse
regions device memory within the owner's process:
- **A device operations table.** Reconverse does not include HAPI, so the layer above installs a table
  of device operations once per process with `CmiRegionSetDeviceOps(const CmiDeviceOps *)` (the same
  table again is allowed, another one aborts): `pointerDevice` (the device of a pointer, or
  `CMI_DEVICE_NONE` or `CMI_DEVICE_MANAGED`), `copyAsync` (a copy on a stream, after its queued work,
  which returns the stream's device), `onComplete(stream, dev, fn, arg)` (runs `fn` on the calling PE,
  from its scheduler, once the work queued on the stream before the call has completed),
  `allocDevice`, `freeDevice`, and an optional `poll` that runs ready completions, left NULL where
  `onComplete`'s own polling runs them, as HAPI's does (Q64). Charm++ will fill the table from HAPI (P1,
  milestone G5); reconverse ships a native table (`CmiDeviceOpsNative`, on the CUDA or HIP runtime) for
  Converse programs, and a mock table (`CmiDeviceOpsMock`) in which device memory is host memory on two
  devices and a copy lands one scheduler iteration after it is issued, so that CI tests the logic
  without a GPU.
- **Device regions.** `CMI_MEM_DEVICE` in `CmiRegionCreate` and `CmiRegionAlloc`. In every build the
  first and last byte of the memory are checked with `pointerDevice`: memory of another device than
  the one named, host memory given as device memory, device memory given as host memory, and managed
  memory for either kind abort (P12).
- **Device transfers.** A *put* or *get* is a device transfer when its region is a device region or it
  names a stream (for a device region, NULL is the default stream). Its source (*put*) or destination
  (*get*) may be host or device memory. `CmiPut` and `CmiGet` count the contribution on the attachment,
  report the copy to quiescence detection, raise the attachment's in-flight count and issue the copy
  on the caller's stream, the producer's (P2), before they return. Work the caller queues on the stream
  afterwards runs after the copy.
- **Completions are batched, copies are not.** Each PE has at most one open batch, for one stream of
  one device. A copy on another stream or device closes it, so does its 256th entry, and the scheduler
  closes it at every iteration. Closing records one completion on the batch's stream and device
  (`onComplete`). The completion runs on the issuing PE: it checks each entry's region and counter
  against the target's generations (in every build), *decrements* each counter once by the number of
  the batch's *puts* it received (4.2), then the local counters, ends each copy on its attachment (so
  that a detach notice and `CmiAttachmentInFlight` wait for it), and reports the copies processed to
  quiescence detection. A PE with no device copy outstanding pays one thread-local load per scheduler
  iteration.
- **One completion per batch (Q71).** Since the completion is recorded when the batch closes, it also
  waits for work the program queued on that stream after its *puts*. A program that wants the
  *decrements* while it computes issues its *puts* on a stream used only for copies, ordered after the
  producer with an event. The stream must exist until the PE's next scheduler iteration.
- **Checks and devices (Q65, Q66).** Error-checking builds check that the source of a host *put* and the
  destination of a host *get* are not device memory; production builds do not. An event must be
  recorded on its stream's device, so `copyAsync` returns that device and `onComplete` makes it current
  around the record. The native table finds the device with `cudaStreamGetDevice` (CUDA 12.8 and later)
  or `hipStreamGetDevice`; for the NULL stream, and with CUDA before 12.8, it is the device current at
  the `CmiPut` or `CmiGet` call, which the program must have made the stream's device. Events per device
  for transfers between processes come with G2.
- Tested under the mock table in CI and the native table on Anvil (two A100s); the HIP branch has not
  been compiled.
- To another process a device *put* or *get* returns `CMI_REGION_EUNSUPPORTED` until G2 (same host) and
  G3-G4 (across hosts). Charm++'s device regions are G5: there `CkPut` must count a device *put* as
  landed at its completion, not when the call returns. `CkChannel` on the family is G6.

## 9. Origin side and batched notifications

### 9.1 Puts need no acknowledgements

Source completion of a *put* is local: LCI reports it to the origin, the runtime *decrements* the local
counter. A neighbor that *puts* 6 faces uses one local counter with N = 6 and gets one notification,
which also gives #3966's one-callback-per-send result for free. No message goes back to the origin in
any locality, with one exception: a large *put* across hosts on a machine that uses announce-then-read
(8.2), where the owner's release goes back for every *put*.

### 9.2 Where a message must go back, batch it with the #3961 rule

The September work (charm #3960, #3961; charm_best_practices.md:2198) settled: notices whose only effect
is to release something (a registration, a staging block) are deferred, carried in a block of ids on the
next message going back to that PE, and sent alone only when the block fills (8 ids) or the PE goes idle;
notices that start application work (a source callback) are never deferred. Measured on Frontier at
2-16 KB: a standalone release cost about 4 us per message, a carried one about 0.3 us, within 1% of no
release at all.

In this design the cases that need a message back are:

1. a *get* whose source owner asked to be told (release-only: deferred; with a callback: immediate);
2. per-pair ring credits (section 12.2), which are release-only and need not be messages at all;
3. teardown acknowledgements (section 10);
4. the release of an announce-then-read *put* (8.2): release-only, and deferred, when the origin gave
   no local counter or one without an action; sent at once when the local counter has an action.

The host zerocopy path's per-buffer acknowledgement messages (#3964, open) are outside this design but
the same id-block code would serve them.

## 10. Lifetime: setup, teardown, migration

### 10.1 Setup

- The owner creates regions and counters, makes targets of them, and sends the targets in entry
  methods (W3).
- **Attaching registers with the owner.** *Attaching* a process to a target does three things:
  - records the remote keys;
  - attaches with xpmem, or opens the CUDA/HIP IPC handle, when the owner is on the same host;
  - sends one registration message to the owner process, the first time this process *attaches* to a
    target of that region (or of that counter, for a target with no region).

  In Converse the origin calls `CmiAttachTarget`. The registration is one-way: the origin may *put* at
  once, before the owner has received it. So the owner's process does not always know every process
  that can *put* into its region, since a registration can still be on its way (the last bullet below).
  In Charm++ the origin object's first `CkPut`, `CkGet` or `CkSignal` through a target does it (3.3).
  There the owner object knows its origin objects, because it made each target for one of them, and
  teardown and migration address those objects, not processes (10.2, 10.3). That is one
  registration per attached process per region at setup, which W2 allows.
- **No reliance on message order** (Appendix A.4.4). Registration and detach notice are separate messages
  and may arrive in either order. The owner keeps, per region and per attached process, a balance:
  registrations minus detach notices. Both messages carry the region's generation.
  - A detach notice that arrives before its registration leaves the balance at -1 until the registration
    arrives.
  - `CmiRegionDestroy` completes when every balance it knows of is zero (10.2).
  - A detach notice for a generation already destroyed is dropped. A registration for one is answered
    with a detach request, so a process that *attached* late does not keep its mapping (reconverse
    src/conv-region.cpp:573-575). In Charm++ such a late message can also come from a process that an
    origin object has left, after the owner's destroy or after a migration has ended the old region;
    reconverse#361 (R) tests that a late registration is dropped.
  - An attached process the owner had not heard of at destroy time can be ignored only if nothing of
    it is in flight. That holds when the destroy follows the *firing* of a round that every origin's
    *puts* counted toward (10.2, step 1): every contribution to that round has landed, registered or
    not. It does not hold for *puts* without a counter, or for a counter destroyed before its last round
    *fired*. There a registration can still be on its way when the destroy completes, since no message
    order is guaranteed, and a *put* can land after the memory is freed (review of reconverse#343),
    unless the origins tell the owner they are done from the detach's completion callback (10.2). In
    Charm++ the runtime does that for every origin object (10.2), so the gap does not arise there.
- **Sharing.** Attachments are kept per process, keyed by (owner process, region id, generation), so the
  targets of one region used in one process share one registration and one mapping. In Converse each
  `CmiAttachTarget` returns a counted reference, and the last `CmiDetachTarget` in the process *detaches*
  it. In Charm++ each origin object holds its own reference per target, shared by its copies of the
  target, until the owner destroys the region or the object migrates away or its array is destroyed
  whole (10.2).
- **Batch forms.** `CmiAttachTargets` and `CmiDetachTargets` take a whole neighbor set and send one
  message per owner process. A rebuild after AMR touches every neighbor at once. Charm++ needs no
  batch form: an origin object *attaches* at its first use, and Converse sends one registration per
  process and region.

### 10.2 Teardown

1. **When to destroy.** In Charm++ the application calls destroy once no origin will transfer again
   through the region's targets, which its logic knows, with or without a counter; the runtime makes
   the round trip to every origin object itself (step 2), so *gets* and uncounted *puts* in flight are
   covered. If the last round's action must run, destroy after it has started, since a destroy drops a
   round that has *fired* and whose action has not started (4.2). The shared-counter rule (step 3)
   still applies. In Converse the owner destroys after the last round's action has started (for a
   counter without an action, once its value is at most 0); for *puts* without a counter, or a counter
   destroyed before its last round *fired*, each origin detaches with a completion callback, which runs
   once the owner has applied its detach notice, and sends the owner its message from there (an
   application message alone can overtake the origin's registration, D6).
2. Every attached process *detaches*. *Detaching* waits for that process's own *puts* into the region to
   complete locally, removes its mappings, and sends one detach notice to the owner. The notice needs no
   reply unless the origin passed a completion callback (step 1), so it is carried per 9.2 when
   possible.
   - In Converse each origin calls `CmiDetachTarget` (or the batch form) for each of its references; the
     last one in the process *detaches* it.
   - In Charm++ the owner calls `r.destroy(cb)`, and `c.destroy(cb)` for a counter. The runtime sends
     a detach to each origin object of the region's targets (for a counter, of its counter-only
     targets), through the location manager wherever the object is. The object stops using those
     targets, detaches its attachments with `CmiDetachTargets(a, n, done, arg)`, and from `done` (which
     runs once the owner has applied its process's detach notice) replies to the owner with the number
     of transfers it has issued through each target.
     The object counts its transfers itself, with one non-atomic increment per transfer in its record of
     the target. The count migrates with the object, so it covers transfers made from a process the
     object has since left, whose registration may still be on its way to the owner. Once every reply
     has arrived, the owner waits until what they report has landed (step 3) and calls
     `CmiRegionDestroy`. That is one detach and one reply per origin object, plus Converse's notice per
     process; teardown is rare (W2). The reply is an urgent Converse message to the owner's PE named in
     the detach; the owner does not migrate while a destroy waits for replies (10.3).
   - **Deleting an owner** is legal. Its destructor destroys its regions and counters, which starts the
     same teardown, with no callback. A message for a deleted owner, such as an acknowledgement of an
     access update (10.3, step 4), does not abort.
   - **Deleting an origin element** (Kale, 2026-12-08). Deleting a single array element that holds
     targets of live regions or counters is a program error, and aborts with a message naming the
     element and the owner. For a target the element has used, it aborts at the deletion. The owner
     records a target when it makes it, but the origin learns of it only at its first use, so for a
     target the element never used it aborts when the owner's detach or access update finds the
     element deleted at its home. An element in migration, or just inserted on another PE, is never
     aborted on: its messages are held or forwarded as usual. The origin sends its owners no message at
     its deletion. Rule for applications: before deleting an element, destroy every region or counter
     whose targets went to it, or wait for their destroy callbacks.
     - The abort happens only where the deletion can be seen. The home cannot know of the deletion of
       an element of bound arrays whose partner lives on (the location record stays, and no death
       reaches the home), and an owner whose process has no id for an element of an array without
       bounds holds its message while the home holds the request for the location. In both cases
       nothing aborts, and the owner's destroy, or its arrival at a load-balancing step, waits for that element
       forever (error-checking builds report a destroy that waits more than 10 seconds).
     - The home cannot tell a deleted element from one inserted again at its index on another PE
       whose location has not reached the home yet: a detach or access update that reaches the home in
       that window aborts as for the deleted element, even for a target made for the new one.
   - **A group branch or chare origin** sends nothing at its deletion either, and does not abort: the
     runtime keeps its record of its targets in the PE's table after the object is deleted, as long as
     the record holds targets, and a detach for it finds the record by the object's id and is answered
     as if the object were alive, with its counts.
   - **Destroying a whole array** detaches all of its elements' targets. On each PE, as the array's
     destruction reaches it, the runtime detaches the Converse handles of the array's elements there,
     which waits for their transfers in flight and sends Converse's detach notices as any detach does,
     and sends the owners no reply. An owner anywhere whose destroy waits for replies from origins in
     that array, or whose arrival at a load-balancing step waits for their acknowledgements of its access update,
     stops waiting for them once the array is gone on the owner's PE. Converse's
     own destroy still waits for every attached process it knows of to detach (10.1), so no transfer
     from such a process lands in freed memory. The exception is a process that an element left before
     its registration reached the owner: no reply counts its transfers any more, so the owner can know
     that they have landed only from the *firing* of a round they counted toward (step 1). Owners and
     origins in the same array, the common case, are covered by this.
     The rule for programs (Q67): an array whose elements hold targets is destroyed only when none of
     its elements will use them again and their transfers have completed, normally at the end of a
     phase, after the reduction that ends it; otherwise destroy those regions and counters first. The
     runtime aborts where it can see a breach: an element of the array that an owner's count request
     still waits for (10.3).
3. `CmiRegionDestroy` and `CmiCounterDestroy` complete when every attached process's balance is zero
   (10.1), whatever order its registration and detach notice arrived in, **and every contribution
   those processes made has landed**.
   - Each detach notice carries, per counter, the number of contributions the process made through
     targets of the region, since the notice can overtake the process's last signal (D6). The owner
     derives the landed count from the counter itself (the sum of N over the rounds armed, minus the
     word), so no contribution pays for it; *puts* without a counter are counted per region through
     their QD-kind signal (5.5). In Charm++ the owner waits until the landed counts
     (`CmiCounterLanded`, `CmiRegionLandedUncounted`) reach what its origin objects' replies report
     (step 2), and a process's registration serves only for access. The owner's count check before a
     migration uses the same accounting (10.3).
   - **Transfers that named the counter in `.local`** (source completion, 4.5) are counted in the
     counter's landed count as contributions are, but no notice or reply reports them. So the destroy
     of a counter named in `.local` also waits until those transfers have completed: the counter's owner,
     the object that issues them, counts the transfers that name the counter in `.local`, and the wait compares the landed count with
     the replies' sum plus that number. Without it the Converse destroy would run at once, and a
     completion after it would write to the freed counter.
   - A counter used only in targets of regions has no attachments of its own, so its destroy
     completes after the destroys of the regions it was paired with.
   - **A counter shared with another region.** The landed count is exact when the counter is paired
     with the one region being destroyed: every contribution to it came through that region. When the
     counter also serves another region still in use, or a target with no region (a signal without
     data), their contributions land in the same count and can make up for a *put* of this region
     that is still in flight. So the **shared-counter rule**: **destroy such a region only after the
     action of the last round that a *put* into the region counted toward has started.** That round's
     *firing* means every contribution to it, this region's among them, has landed, and its action, which
     runs as long as the counter lives, then no longer reads the region after the region is freed.
     - A stencil whose 6 ghost faces are pieces of one allocation has one region and is not affected.
       With 6 separately allocated faces sharing a counter of N = 6, an owner that replaces one face's
       region at a refinement destroys it after the iteration's 6 faces have arrived, not right after
       sending its own faces: the other 5 contributions could otherwise bring the landed count past
       what the old neighbor reported, and its last face land in freed memory.
     - Exact accounting per region would need each signal to name its region; it is not done until an
       application needs to destroy a region in mid-round.

   The runtime then deregisters the memory, frees runtime-allocated memory, and returns the counter
   index to the free list. Indices are reused least recently freed first. A late signal can then hit a
   reused index only if step 1 was broken.
   In Converse, `done(arg)` runs after this. In Charm++, `cb` runs after this, and the application may then free its own memory. It must not free
   it earlier: CUDA leaves freeing an allocation that another process still has mapped undefined.

Two rules from Aditya's channels (Appendix A.4.4, A.4.8):
- **No message order.** No step of setup or teardown may rely on two messages arriving in order. His
  migration protocol had six such holes, and each one hung leanmd.
- **Urgent queue.** Setup, teardown, registration, detach request and detach notice messages go through
  reconverse's urgent queue (`CmiSyncSendAndFreeUrgent`, reconverse#339), and so do the migration messages
  of 10.3. In leanmd, ordinary messages waited 50-400 ms per hop behind deep scheduler queues. A message for
  an entry method avoids that queue only if the entry method is `[expedited]`. An ordinary entry method's
  message passes through `_skipCldHandler` into `CsdSchedQueue`, behind the entry methods already waiting
  there, even when it was taken from the urgent queue. An expedited one keeps Charm++'s message handler
  (`_charmHandlerIdx`) instead of being given `_skipCldHandler`, and reconverse's default scheduler drains
  its thread queue at every iteration before it takes the next message from `CsdSchedQueue`, so the message
  waits only for the entry method that is running. The envelope keeps the option when the location
  manager forwards or re-sends the message (OQ14). The location manager's own messages
  (`requestLocation`, `updateLocation`, `immigrate`) are expedited for this reason. The detaches, count
  requests and access updates of 10.2 and 10.3 go to an array element's `[expedited]` control entry
  method; to other objects they are urgent Converse messages, and so are the replies and
  acknowledgements, to the owner's PE. `CkChannel`'s control messages are urgent since #4393.

### 10.3 Migration at load-balancing steps

An element's **load-balancing step** is the interval from its `AtSync()` call to the `ResumeFromSync()`
that the runtime calls on it. The balancer migrates elements only in this interval.

**The rule.** An array element that owns regions or counters not yet destroyed, or holds attachments
(targets it has used since its last migration), migrates only in a load-balancing step that it joined
with a blocking `AtSync()` (`AtSyncStart(1)` followed by `AtSyncWait()` counts too), with `+LBAsync` off,
and only by the migration the balancer ordered. Every element of its location record (bound arrays)
joins the load-balancing step the same way, or the migration aborts naming that element (Q38). Any other migration of
such an element aborts, naming it: `migrateMe`, `ckMigrate`, a load-balancing step joined with `AtSync(0)` or
`AtSyncStart(0)`, and any step under `+LBAsync` (10.5). An element with none of these migrates as any
other, and an element that holds targets it has never used may migrate at any time.

**What the program promises at an element's `AtSync`:**
- no destroy of the element's regions or counters is in progress;
- no object uses targets of the element's regions or counters, and the element uses none of its own
  targets, until its `ResumeFromSync`. Transfers issued before the `AtSync` may still be in flight. An
  array element origin that calls `AtSync` meets this by construction; an origin that does not checks
  `ready()` (below);
- an element that owns regions or counters whose targets other objects hold does not call
  `ReadyMigrate(false)` between its `AtSync` and its `ResumeFromSync` (Q63). Its migration window stays
  open for the whole interval; to keep it on its PE, the program calls `setMigratable(false)`, which the
  balancer respects, or destroys its regions and counters before `AtSync`.

**Work in progress delays the migration.** The element need not wait, before calling `AtSync`, for its
own transfers, for its counters' actions or for a round to complete. When the balancer orders its
migration, each of these holds it until the work has completed:
- the element's own transfers in flight as an origin (`CmiAttachmentInFlight`), whose sources and
  destinations stay valid until then, and a transfer that named one of its counters in `.local` and has
  not completed (the check compares the counter's landed count with what is owed, so it can miss such a
  transfer when another contribution to the counter has landed early; the program keeps the rule that
  no `.local` transfer is in flight when the counter's owner migrates);
- an action of one of its counters that has *fired* and not started (`CmiCounterActionPending`), or that
  is queued at the counter's priority (5.3);
- **transfers that other objects issued into its regions and counters before their own `AtSync`**,
  counted or not, also when none of a round has landed yet (a neighbour *puts* its halo and calls
  `AtSync` at once). This is the **owner's count check** (Q54): the owner sends each origin object of
  its targets a count request, and each answers with the transfers it has issued through each target,
  from the counts it keeps for teardown (10.2, step 2). The owner migrates once as many have landed. An
  origin answers only once its own transfers through the owner's targets have completed, so a *get*
  that reads the owner's memory also delays the migration. The request goes only to the origins of an
  owner the balancer migrates (one message each way per origin object, also in a job of one process),
  costs nothing per transfer, and covers every put path. Its count is final: an origin that calls
  `AtSync` has arrived before the balancer decides and uses no target until `ResumeFromSync`, and one
  that does not stops at the request (`ready()`, below).

The hold is the generic migration hold of `CkChannel` (Appendix D). The balancer treats the element's
arrival as late, so the load-balancing step does not end until the held migrations are made. The runtime
looks again after a queued action runs, after a counter *fires*, after a count reply, and by a poll
while any hold exists, which starts at 0.05 ms and doubles to 1 ms. Each hold is counted for quiescence
detection. A hold that persists prints a warning 5 s after the migration was delayed and every 10 s
after that, naming the element and what it waits for. Under `DistributedLB`, which decides only once
quiescence is detected, work in progress delays that decision instead, and no migration is held. An
action queued for an object on another PE is not seen.

**A round partly filled migrates with the owner** (Q62). Once the count check has passed, the counter's
remaining count, its N and its round number travel with the owner, and contributions made at the new
PE (for example from an origin's `ResumeFromSync`) complete the round.

**Origins that do not call `AtSync`.** A group branch, a chare, or an element of an array whose elements
do not call `AtSync` keeps running during the owner's load-balancing step. It must not use the owner's
targets until the program tells it the interval is over (for example from the owner's
`ResumeFromSync`), or it checks the target before each use (Q60, Q68):
- `t.ready()` is false from the moment the origin has answered the count request of an owner that the
  balancer is migrating until the owner's new access reaches the origin, and true at any other time;
- `t.whenReady(cb)` sends `cb` once `t.ready()` is true, at once if it is. The callback arrives as a
  message, and the owner may call `AtSync` again meanwhile, so the origin checks `ready()` where it runs.
  A callback waiting in an array element origin travels with its migration; one waiting for a target
  whose region or counter is destroyed is sent then.

Both work in an origin of any kind. Transfers issued before the origin's answer are counted in it, and
the owner's migration waits for them. A transfer through a target that is not ready aborts in builds
with error checking, naming the origin and the owner; in production builds it can write or read the
owner's old memory, or be lost.

**Where to issue the next iteration's *puts*** (Q59). After `ResumeFromSync` is the recommended place:
a *put* issued before `AtSync` makes the owner's migration wait for it (the count check), and its data
are then packed and copied with the owner, while a *put* issued after `ResumeFromSync` goes directly to
the owner's new location. Issuing the *puts* before `AtSync`, to overlap the halo exchange with the
load-balancing step, is supported. The overlap pays when few owners migrate: under MetaLB, which decides
at each `AtSync` whether to balance, most `AtSync` calls migrate nothing, and a refinement strategy run
every N iterations migrates few elements; the cost falls only on the owners that migrate.

**Aborts.** Each of these aborts with a message naming the element:
- a migration outside a load-balancing step joined with a blocking `AtSync` (the rule above), and a
  bound partner that did not join that way (Q38);
- a destroy of the element's regions or counters in progress at its `AtSync`;
- work that arises in `ckAboutToMigrate`, which runs after the holds were checked: a destroy, a
  transfer still in flight when the element is packed, or a transfer that completes a round;
- `ReadyMigrate(false)` between `AtSync` and `ResumeFromSync` by an owner whose targets other objects
  hold (Q63);
- for an owner whose targets other objects hold: a target made for another object between its `AtSync`
  and its migration (also in `ckAboutToMigrate`) at a load-balancing step not resumed together, and a
  load-balancing step whose balancer does not gather the resume bit (step 5 of the protocol) without
  `+LBSyncResume`. *Superseded by synchronized resume (Q243, charm#4609): every load-balancing step now
  resumes on every PE together, so neither abort exists; regions and counters refuse
  `+LBNoSyncResume` (P60).*;
- a destroy of an owner's region or counter, or the deletion of the owner element alone, between its
  arrival at the new PE and its `ResumeFromSync`, `ckJustMigrated` included (Q36, Q41). A destroy or
  deletion that another object asks for in that interval is deferred by the owner, for example to its
  `ResumeFromSync`;
- the destruction of an array whose elements hold targets while one of their owners has a count
  request outstanding (Q67; 10.2, step 2);
- by program rule, checked only in Q67's case: the destruction of an array whose elements hold other
  objects' targets while any of their owners is between its `AtSync` and its `ResumeFromSync` (Q79). An
  array that holds no other object's targets may be destroyed then;
- a region or counter of the element that its `pup` does not carry, and a region of the element's own
  memory not reopened in `pup`.

**The protocol.**

1. **The holds and the checks** (above), at the old PE, before the element is packed.
2. **The owner's pack.** Each region's contents are found live or dead (Dead contents, below). The live
   contents of a `CkRegion::alloc` region are copied for the pack. The old Converse region is
   destroyed (`CmiRegionDestroy`; it completes once the origins' access updates have detached them,
   step 4), and each counter's state is written and the counter ended (`CmiCounterMove`,
   reconverse#361): its count, its N and its round number. `CmiCounterCreate` cannot express a round
   in progress (it needs n >= 1 and starts the round at n), hence the separate calls. After the count
   check every reported contribution has landed, so no landed count travels. The owner's epoch, the
   count of its migrations, is incremented. Its records travel with it: its incarnation, its origin
   objects, and its region and counter ids. A target's region and counter belong to one owner object,
   and `target()` aborts otherwise, since a counter shared with another object's region would not
   migrate with it.
3. **At the new PE.** Each counter is made in its state (`CmiCounterCreateFrom`); a `CkRegion::alloc`
   region is allocated again, with its contents if they travelled. For a region of user memory the
   application calls `r.reopen(buf)` in the owner's `pup`, after unpacking the buffer: one call per
   region, as `CkChannel`'s users call `reopen(new_dst)`. Owner calls other than `destroy` may continue
   in `ckJustMigrated` and `ResumeFromSync`. The array's listeners learn of the arrival before
   `ckJustMigrated` runs, and missed broadcasts are delivered after it (Q69, charm#4454).
4. **The access update.** The owner sends each of its origin objects an access update with the new
   epoch and, per target, a new `CmiTarget` made from the new region and counter. To an array element it
   is an `[expedited]` array message, which the location manager delivers wherever the element is and
   which stays expedited when forwarded (the envelope keeps the option); to a group branch or a chare, an
   urgent Converse message to its PE. The origin object takes the new access when the update's epoch is
   newer than its record's: an attached record detaches its old handle (which lets the old region's
   destroy complete), its count of transfers restarts at 0, and it *attaches* again at its next use. It
   then answers with an acknowledgement, an urgent Converse message to the owner's PE. A target the owner
   makes after its migration carries the new epoch, so a copy that reaches its origin before the update
   gives the record the new access, and the update then finds it current.
5. **The resume.** The owner's arrival is reported to the load balancer only once every origin object
   has acknowledged its update. A load-balancing step at which such an owner exists on any PE resumes on
   every PE together, from one global reduction after every arrival has been counted, so that no
   object's `ResumeFromSync` runs before every origin holds the new access (Q34). Each PE sets one bit
   when it has an element that owns live regions or counters whose targets other objects hold; the bit
   travels on the balancer's gathered data (CentralLB's statistics message, the reductions of TreeLB and
   the distributed balancers), is ORed and returned with the decisions. Other load-balancing steps resume as they
   otherwise would. Two kinds of step do not gather the bit, a TreeLB step that balances only within
   subtrees and a balancer derived from HybridBaseLB; there such an owner needs `+LBSyncResume`.
   *Superseded by synchronized resume (Q243, charm#4609): every load-balancing step, TreeLB's subtree
   steps included, resumes on every PE together unless `+LBNoSyncResume` is given, which regions and
   counters refuse (P60); the per-PE bit and its gathering are gone.* A
   target made for an array element that is never inserted is never acknowledged, so the load-balancing step does not
   end; the owner's new PE prints a warning after 5 s and every 10 s after that.

No step depends on the order in which two messages arrive (Appendix A.4.4): a target copy and an access
update carry epochs; the next migration's update follows the resume of this load-balancing step, which follows every
acknowledgement of this one; and a destroy's detach, sent after the resume, finds the record with the
new access.

**Dead contents** (opt-in, Q27). By default a `CkRegion::alloc` region's contents travel at every owner
migration. With `CkRegion::SkipDeadContents`, given at the region's creation, the program declares that
the region only receives transfers whose data the round's action uses before the counter is *re-armed*.
The migration then leaves the contents out while they are dead, that is when all of these hold:
- every target made for the region names a counter, and at least one target was made;
- each of those counters has been *re-armed* at least once (an `AutoRearm` counter at each round), and
  nothing has landed since its last *re-arm* (no *put*, *signal* or `.local` completion): its value
  is still the N it was armed with. A round that *fired* and was not *re-armed* keeps the contents.

The new PE's memory is then unspecified (error-checking builds fill it with 0xdb). The runtime never
carries a region of user memory; the owner's `pup` asks `r.contentsLive()`, which applies the same rule,
and leaves the buffer out when it returns false. The flag is opt-in because a region that the owner
writes itself, for origins to read with `CkGet`, breaks the rule's assumption that the origins'
transfers are the region's contents. `CkChannel::unseenBytes()` does the same job for a channel's one
buffer.

**An origin that migrates** has no transfer in flight when it is packed, since the pack frees its sources
and destinations: a transfer in flight holds its migration (above), as `CkChannel` holds a sending
element's migration while a *put* is in flight. Before the object leaves, its attachments in the old
process are detached without a callback; Converse sends the process's notice when its last attachment to
that region or counter goes. The object's records of its targets (state, `CmiTarget`, epoch, transfer
counts) travel with it, and it *attaches* again at its first use in the new process. A detach on its way
follows the object through the location manager, and the reply covers the transfers it made from the
process it left (10.2, step 2). A local counter migrates with the object: its value and action are
PUP'd.

**Cost.**
- *With nothing migrating.* `CkPut` adds to `CmiPut` a few loads, a test and an add, with no message, no
  scheduler entry and no comparison of the running object, plus Converse's two atomic operations for a
  transfer that completes after the call (`CmiAttachmentInFlight`). Measured with `putcost`: `CkPut`
  minus `CmiPut` was about 2 ns per *put* within a process and under 13 ns between processes on Anvil.
- *Per owner migration.* Per origin object, the count request and its reply, and the access update and
  its acknowledgement, which the resume waits for; per origin process, Converse's detach notice
  for the old region and a one-way registration at the next use; for a `CkRegion::alloc` region whose
  contents are live, a copy of them at the old PE besides the pack's. A teardown and setup by hand cost
  about the same. Measured in M2a on a laptop (one process, 4 PEs, three origin objects,
  `region_migrate -measure`, before the count check): the wait for acknowledgements was 8-23 us (mean
  12) and the re-attach 14-63 us from the owner's arrival; a round with a load-balancing step took about 70 us
  against 5 us without. Not yet measured on clusters.
- *Per origin migration.* No message at the old PE; at the new PE, the first transfer through each target sets
  up access again, as at setup.
- *Break-even.* If a round saves s per contribution and a migration costs S, the persistent family pays
  when objects stay in place for more than S/s rounds. For s, Aditya measured 3-10 us for device *puts*
  against `nocopydevice`; with S in the tens of microseconds, S/s is a few rounds to a few tens, against
  load-balancing periods that are usually longer.

**Other events that invalidate targets.**
- **A change of partners is not a migration.** At AMR (Enzo-E at every adapt phase, SpECTRE, Quinoa's
  `resizePostAMR`) and at ChaNGa's domain decomposition, the application destroys the regions and
  counters it no longer needs (10.2), creates new ones and sends new targets. Each new origin object
  *attaches* at its first use.
- **Disk checkpoint and restart.** The protocol cannot run after a restart. The program tears down
  before checkpointing; regions, counters and targets are written into a checkpoint as torn down, a
  program that continues after the checkpoint keeps them, and in a restarted one a target, region or
  counter restored from the checkpoint aborts when used, so the program runs setup again.
- **Shrink and expand (rescale).** PE and process numbers change, also for elements that do not
  migrate, and targets and attachments name the owner's process and PE, so every target is stale
  (Q35). In the supercomputer spiral a rescale requires all regions, counters and targets torn down
  before the load-balancing step that evacuates the leaving PEs. That step's migrations are ordinary
  ones, so they wait for migration holds as any step does (post transfers, `CkChannel`). Rescale
  with live regions is the cloud spiral's (10.4), whose message mode names owners by object, not by
  PE; a zero-copy form would rewrite every origin's access with the access update of step 4, under a
  new epoch, and on expand new processes and their host peers must map each other's IPC segments
  before same-host *puts* work.

### 10.4 Two spirals: migration at any time and rescale come second (Q75)

The work is done in two passes, which Kale calls spirals: each completes a set of capabilities in a
minimal form before the next set is started.
- **The supercomputer spiral**, first and current: regions, counters and zero-copy posts in programs
  that migrate at blocking `AtSync` steps with a chosen balancer and checkpoint to disk. Sections 3-10
  describe it; phase 6 (G2-G4) completes it.
- **The cloud spiral**, second: shrink and expand, `+LBAsync` and `migrateMe`. Its first form gives
  regions and counters a message mode: `CkPut` sends a message to the owner element, named by its
  object id and the region id, whose handler copies the data and *decrements* the counter; `CkGet` is a
  request and a reply; the location manager forwards messages to a migrating owner as it does any
  message, so no hold or access update is needed. The mode is chosen per run: on whenever `+LBAsync`,
  a rescale is enabled, or by an option. MetaLB does not turn it on: under MetaLB most `AtSync` calls
  migrate nothing, so programs start transfers before `AtSync` that complete before or after
  `ResumeFromSync`, and the holds of 10.3 (#4448, tested by `region_holds` with `+MetaLB`) already make
  that safe. For MetaLB the message mode is a fallback, used only if asynchrony problems appear that the
  holds do not cover (Kale, 2026-12-13). Every region test runs in both modes in CI, and the manual
  documents where the modes differ.

The message mode is the fallback, not the end state (Kale, 2026-12-12). Elastic does not mean slow:
cloud providers offer RDMA-class networks (EFA, InfiniBand), and some applications need *get* and *put*
performance together with asynchronous migration. Zero-copy regions under asynchronous migration
therefore remain a goal of the cloud spiral, to be built when measurements show the need. A candidate
exists: milestone M2b implements migration at any time for host regions, on branch `persistent-m2b`,
with the protocol in section 10.3.1 of this document at commit 4f92ecfbe2 of PR
#4323. It adapts `CkChannel`'s protocol (Appendix A.4.9): before an owner leaves, the runtime closes
each of its origin objects, which from then on stages its transfers to the owner, detaches and replies
with its counts; the owner migrates once those have landed, and the access update of 10.3 ends the
staging. It costs three messages per origin object and one per staged transfer; the owner's wait for
replies measured 20-109 us on Anvil and 28-148 us on Delta for 1 to 16 origin processes.

Zero-copy posts need no message mode: since #4467 every migration, under `+LBAsync` and `migrateMe`
too, waits for the post transfers in flight to the element (13), and ordinary messages remain the
fallback for a program that does not post. Until the cloud spiral, an element with live regions,
counters or attachments tears down before such a migration (10.5).

### 10.5 What remains with the application

The design automates the common case first and gives the rarer ones a rule, with an abort where the
runtime can see a breach, before any automation (Q70). What the application handles:
- **any migration outside a load-balancing step joined with a blocking `AtSync`**: destroy the element's
  regions and counters, wait for the destroy callbacks of those whose targets it holds (their owners'
  destroys end its attachments, 10.2), migrate, and set up again, until the cloud spiral's message
  mode serves these migrations (10.4);
- **group branch and chare origins**: they are not stopped by an owner's load-balancing step, so the
  program keeps them from using the owner's targets, or has them check `ready()` (10.3); their teardown
  is the program's to order;
- **a rescale (until the cloud spiral), a change of partners, a restart** (10.3, "Other events"). A helper for a change of
  partners comes after one or two applications have done it by hand. Proposed for the remaining cases:
  a generation number per object that increases whenever its targets become invalid, by which the
  runtime tells the application which objects must run setup again.

The user-facing statement of these rules is the Charm++ manual's section "Regions, Counters and Targets"
(doc/charm++/manual.rst); section 18 gives the choice between calls.

## 11. Error checking

Readiness stays the user's responsibility (W1). The runtime's job is to detect violations
in checking builds and print an error that tells the user to use a message send there.

Production builds check only what is free:
- a *put* beyond a piece's capacity is refused at the origin, which knows the capacity from the target:
  `CmiPut` returns an error and does nothing. In Charm++, `CkPut`, `CkGet` and `CkSignal` return
  nothing and abort on such misuse;
- in Charm++, a target used by an object other than its origin aborts, checked once per copy of the
  target, at its first use (3.3); so does a target whose region and counter belong to different objects
  (10.3, step 2);
- in Charm++, the migration aborts of 10.3 ("Aborts"): a migration of an element that owns live
  regions or counters, or holds attachments, outside a load-balancing step joined with a blocking
  `AtSync`, and the breaches of the program's promises that the runtime can see. Work in progress does
  not abort: it delays the migration, with a warning if the delay persists (10.3);
- in Charm++, deleting a single array element that holds targets of live regions or counters aborts,
  naming the element and the owner: at the deletion for a target it has used, and at its home, when
  the owner's detach or access update finds it deleted, for one it never used (10.2, step 2);
- a *put* through a target restored from a disk checkpoint (10.3, "Other events") aborts;
- **re-arm legality**: *re-arm* before the round's action has started aborts (4.2). It compares two
  integers that only the owner touches, and a premature *re-arm* would push the counter's one message
  while it is still queued, which corrupts the owner's queue;
- within a process, a *put* through a target whose counter has been destroyed aborts: the generation
  is on the line the *decrement* writes next;
- a device region's memory, at its creation: memory of another device, of the wrong kind, or managed
  memory aborts (8.6).

Error-checking builds add the following:
- **Count check.** Abort when a *decrement* finds `old < k` (4.2). It catches a *put* that arrives after its
  round *fired* and before the owner *re-armed*.
- **Round check**, opt-in per counter (`CMI_COUNTER_CHECK_ROUNDS`), within a process.
  - Each origin numbers its own *puts* per counter and, before it copies, compares the number with the
    rounds the owner has armed.
  - It catches a *put* from a later iteration counted in place of a missing one from the current
    iteration (the count stays positive, so the count check misses it).
  - Opt-in, because numbering per origin equals the round only if each target is used once per round;
    an origin that *puts* twice through one target per round, or a round with a smaller N, would abort.
  - **Across processes it is deferred.** A check message per contribution cannot be made reliable: the
    check messages and the *puts* are not ordered (A.4.4), and the signal does not name its origin, so
    the owner cannot tell in which round a *put* was counted. *Puts* through stale targets after
    teardown are therefore detected within a process (above) but not across processes. A migration
    does not make targets stale (10.3). After the owner migrates, an origin *attaches* again while the
    armed rounds continue, so the check is weaker for it (it can run ahead undetected) but never wrong.
- **Ready check.** In Charm++, a transfer through a target that is not ready (10.3) aborts, naming the
  origin and the owner.
- **Host transfers given device memory.** The source of a host *put* or the destination of a host *get*
  in device memory aborts (Q65, 8.6).
- **Not caught by either check:** a *put* that lands after an automatic *re-arm* while the owner still uses
  the data. That is why *re-arm* is explicit by default (4.2).
- **Attach checks**, at a target's first use.
  - The source's memory kind matches the declared kind.
  - `CMI_PIECE_VARSIZE` is accepted only on pieces with their own header space (4.6).

Every abort names the counter, the owner PE and the round. The message reads: "if the application's
logic cannot guarantee this transfer's readiness, use a message send here".

Reconverse does not see Charm++'s `CMK_ERROR_CHECKING`. Its checks are compiled when `CMI_REGION_CHECKS`
is set, from a reconverse build option that is on by default when `CMK_OPTIMIZE` is 0. Since M1, Charm++'s
build sets the option from its own error-checking flag (`RECONVERSE_ERROR_CHECKING` follows
`CMK_ERROR_CHECKING`), so a build `--with-production --enable-error-checking`
gets the checks.

## 12. Messages: runtime-owned destination

### 12.1 API

The message family is today's entry-method invocation: marshalled parameters, messages, and the zero
copy entry-method APIs. Variable-size and pointer-based data stay here (W5).

Two keywords with similar names act at opposite ends of a send:
- **`nocopy` is about the sender's buffer.** It marks an array parameter in the .ci file,
  `entry void foo(int n, nocopy double a[n]);`, and every caller then passes the array as
  `CkSendBuffer(ptr, callback)`; the generated proxy accepts nothing else, so the choice is made once per
  entry method. The runtime does not copy the array into a message at the call. It reads the source
  directly, possibly after the call returns, and runs the callback when the sender may modify the buffer
  again. This is the Zero Copy Entry Method Send API; `nocopydevice` is the same for device buffers. For
  MPI programmers: a plain send behaves like `MPI_Bsend` (copied at the call, the buffer free on
  return), a `nocopy` send like `MPI_Isend`, with the callback in place of `MPI_Wait`.
- **`nokeep` is about the receiving entry method.** The method does not own its message: the runtime
  frees the message when the method returns, and the method may not keep a pointer into it, modify it
  or free it. Every entry with marshalled parameters is `nokeep` automatically, except threaded, inbox
  and coroutine entries (src/xlat-i/xi-Entry.C:214-218). 12.2 uses this to deliver in place.

A receiver of a `nocopy` parameter gets a pointer to a runtime buffer, valid until the method returns.
The manual says the buffer is read-only, but only in a code comment, and the generated code passes a
non-const pointer, so nothing enforces it.

Proposed:
- **Small `nocopy` sends are copied.** Below the eager limit a `nocopy` send is 3-4 times slower than a
  plain send (10.2 against 3.4 us at 8 B on Anvil; section 18). The runtime copies a `CkSendBuffer`
  array smaller than the eager limit into the message, as it does a marshalled parameter, and runs the
  callback at once. Application code does not change.
- **In-process hand-off.** Within one process a `nocopy` send copies once today, where a message send
  passes a pointer (FINDINGS.md). The runtime can instead hand the receiver the sender's buffer itself
  and run the sender's callback after the receiving entry returns (for a broadcast, after every receiver
  in the process has run). A write by the receiver would then change the sender's data, so the
  read-only rule is enforced rather than left in a comment:
  - the hand-off happens only when the receiving method takes the parameter as a pointer to const, for
    example `void foo(int n, const double *a)`; the generated code tests this at compile time, and the
    compiler then rejects writes to the buffer;
  - a method that takes `double *` gets a copy, as today;
  - an entry that keeps its message past its return (SDAG buffering for a later `when`, threaded
    entries) gets a copy;
  - error-checking builds may compare a checksum of the buffer before and after the entry.

A receiver that is meant to modify the sender's array and give it back is a different contract; 12.4
proposes it.

### 12.2 Three transport protocols, chosen by the runtime

| protocol | receiver memory | network crossings | receiver copies | range |
|---|---|---|---|---|
| eager | receive packets shared by all senders, per process | 1 | 1, out of the packet | up to the eager limit |
| per-pair ring | a ring per active pair of processes, registered once | 1 (write with immediate into the ring) | 1, out of the ring | mid sizes, pairs that repeat |
| rendezvous | a fresh `CmiAlloc` buffer per message | 3 | 0 | large |

Measured on Anvil (job 22247447, FINDINGS.md): raising the LCI packet size moves the eager limit exactly
to the packet size; at 64 KiB packets (pool bytes unchanged) a 32 KiB message drops from 10.87 to 7.92 us
and 48 KiB from 12.28 to 9.89 us, with 8 B latency and memory unchanged. Eager stays faster than
rendezvous up to about 115-120 KiB by extrapolation.

**Eager limit (proposed).** Make 32 or 64 KiB packets the reconverse default, after a many-to-one and
message-rate test (each small message occupies a whole packet; 64 KiB packets leave 8192 packets in
the same pool).

The same sweep on Delta (Slingshot, cxi; job 24045055, 2026-11-16) gives three results:
- **Where the jump falls.** The eager limit is again the packet size minus 76 B.
- **Rendezvous costs far more on cxi.** The step from eager to rendezvous is 10.0 / 9.7 / 7.1 / 6.8 us at
  8 / 16 / 32 / 64 KiB packets, against 3.9 / 3.6 / 3.0 / 1.9 us on Anvil. So raising the limit gains more
  there: 16 KiB goes from 15.1 to 5.5 us one way, 32 KiB from 15.8 to 9.1 us.
- **64 KiB packets have a cost on cxi.** They are 0.4 us slower at small sizes (8 B: 3.50 against
  3.10 us) and 1.1 us slower at rendezvous sizes, which Anvil does not show. On Delta, 32 KiB packets give
  most of the gain without that cost.

So the default may need to differ by fabric. A second step inside eager, between 16 and 24 KiB on Delta,
is libfabric's own cxi rendezvous threshold, confirmed on Delta (job 24046124):
- With `FI_CXI_RDZV_THRESHOLD=131072` the step disappears, and every eager size above 16 KiB is
  2.6-2.7 us faster. For example, 32512 B goes from 10.04 to 7.35 us.
- So reconverse should raise that threshold, at least to the LCI packet size, whenever it raises the eager
  limit on cxi, as it already sets the cxi receive-matching mode itself (reconverse #281). Filed as
  reconverse #334: set it to max(16384, packet size), with overwrite off so that a user's value wins.

**Per-pair ring** (MPI's middle protocol), for network pairs only (host pairs
already use the IPC pool).

**Deferred (proposed; open question 7).** On cxi, rendezvous costs about 10 us more than eager (above), so the
ring would gain more there than on Anvil; the deferral should be decided per fabric. On Anvil, with 64 KiB packets and eager faster than rendezvous up to about 115-120 KiB,
the ring's range would be 64-120 KiB. Rule M1 (17.2) also forces the ring to copy out, so it saves only
the rendezvous round trips in that range. It is built only if the eager change has been measured and a
gap remains. The design as it would be built:

- One ring per (sender process, receiver process, LCI device), in receiver memory registered once,
  created after a pair has sent a threshold number of mid-size messages (working value 16 within a
  window), within a per-process memory budget, and revocable.
- Contiguous byte ring: messages are written back to back with a length header, delivered in arrival
  order of their signals, copied out into `CmiAlloc` buffers, and the space is freed in order, so the
  credit is just the receiver's head position.

  The copy-out is required, not just chosen: applications keep received messages for an iteration or a
  phase, write into them, add references to them, re-send them, and in places never free them
  (section 17, rule M1). So ring slots are never handed to the application, which rules out design (b)
  of the earlier proposal.
- Credits return lazily: the receiver writes its head position into a word in the sender's memory with
  a plain RDMA write when half the ring has been consumed; the sender reads that word only when its
  cached head says the ring is full, and if still full sends this message by rendezvous instead of
  waiting. No credit message is ever sent.
- Signal: the ring's `rcomp` with the pair's ring index.

**Receiving in place for `nokeep` entries (proposed; open question 8).** An entry method marked `nokeep`
does not own its message. The runtime frees the message when the method returns, and the method may not
keep a pointer into it, modify it or free it (manual, section "Entry Method Attributes"). Every entry
method with marshalled parameters is `nokeep` automatically, except threaded, inbox and coroutine entries
(src/xlat-i/xi-Entry.C:214-218). So `nokeep` covers most of the traffic of the applications in section
17.

For these deliveries, rule M1 (17.2) does not apply, and the runtime may deliver straight from the memory
the data arrived in, then reclaim it when the entry returns. That memory can be an eager packet, a ring
slot, an IPC pool block or a rendezvous landing buffer, and in each case the receive-side copy is saved.
- **Saving.** A message of 64 KiB, copied out of a packet at about 33 GB/s, costs about 2 us, the same
  order as the network time saved by raising the eager limit.
- **Ring slots.** The ring may hand its slots to `nokeep` entries without copying, and copy out only
  for entries that own their message.
- **References.** Code that keeps a reference past the return (SDAG buffering a message for a later
  `when`, or an explicit `CmiReference`) leaves the reference count above one when the entry returns. The
  runtime then copies the message into a `CmiAlloc` block and releases the transport memory, so a kept
  message never holds a packet or a slot.
- **Cost.** A delivery held in transport memory occupies it until the entry runs, which includes the
  wait in the scheduler queue. With fewer, larger packets (12.2, eager limit), the runtime falls back to
  copying out when free packets run low.

### 12.3 The reconverse persistent API

Replaced, with no compatibility layer. It is recent (reconverse #192, 2026-07-30;
extended for NAMD in #205, 2026-08-24, with constants and compression-header variants), no one depends on
it beyond NAMD, and NAMD will be changed to use the persistent family directly; its PME transposes are the
put-and-decrement case (G2), the use CkDirect was built for. Its mechanism (fixed runtime-owned slots per
PE pair, written with a put) is design (b) of the per-pair ring in 12.2, so whatever of it survives does
so inside that ring, chosen by measurement. Consequence for the step 1 prototype: only its network part
(put with signal in the backend) is worth a PR; its changes to persist-comm.cpp speed up an API that is
going away. That network part also exists on Aditya's reconverse branch rate-aware-gpu-lb (b7b5139,
2026-10-19: `issueRputSignal`, a signal handler given rank, tag and size, `CmiRdmaPutRaw`). The PR should be
one version reconciled with his, and it needs the LCI zero-length-message fix to work on cxi (8.5).

### 12.4 Lend for update (the boomerang array)

Charm++ once had a way to pass an array apparently by reference, with the receiver allowed to modify
it: the boomerang array, designed by Kale and Orion Lawlor when shared-memory machines (the Sequent
Symmetry) were as much a target as distributed-memory hypercubes. The motivating application was
quicksort: partition in place, hand the two halves to two children, and get them back sorted. On a
shared-memory machine the halves are passed by reference and nothing is copied; on a hypercube each
half is copied out and, when it returns, copied back into the parent's array.

The code is still in the tree: `src/libs/ck-libs/boomarray/BoomArray.h` (63 lines, added to the main
tree on 2011-03-04 in 066152b93). `Boomarray<T>` derives from `CkConditional` (charm++.h:1385) and
travels as a `conditional` marshalled parameter (`entry void take(Boomarray<double> a conditional);`,
added to charmxi in 2008, 53daf4ed8). The message keeps a pointer to the object and packs the object
only if the message leaves the process.
- Same process: the receiver gets the sender's object and works on the sender's array in place.
- Other process: the receiver works on a copy. When it passes the array back to an entry method in the
  origin process, unpacking copies the data into the original array.

**Tried on recharm (2026-11-18)** with a parallel quicksort written for this test: each Sorter
partitions its range, lends the halves to two new Sorters on the next two PEs, and returns its range
to its parent when both halves are back.
- **It no longer compiles.** charmxi crashes on any `conditional` parameter, and has since 2015:
  `Chare::preprocess` preprocesses the entries before setting their chare (xi-Chare.C:227-228). The
  generated call has not compiled since 2017: every non-array parameter is passed as `std::move(x.t)`
  (xi-Parameter.C:1067), but a conditional parameter is a raw pointer. The header also uses an undefined
  `DebugPrintf`, and its `operator[]` returns `double&` whatever `T` is. Classic's charmxi crashes the
  same way. Nothing in the tree declares a `conditional` parameter, so no test noticed.
- **With those fixed** (two charmxi changes of about 30 lines, and the header), every run sorted main's
  own buffer, element for element equal to `std::sort`: on reconverse and on classic, in one process
  and in two or four.

  16M doubles (128 MB), ranges of up to 64K elements sorted with `std::sort`, on this laptop under load
  (rough times; `std::sort` of the whole array in one thread took about 1.4 s):

  | run | copied out / copied back | time |
  |---|---|---|
  | one process, `+pe 4` | 0 / 0 | 0.45 s |
  | two processes, `+pe 4` | 922.5 MB / 922.5 MB | 0.75-0.82 s |
  | four processes, `+pe 4` | 1305 MB / 1305 MB | 0.89-0.99 s |

- **Defects found:**
  - Every cross-process lend leaks. The generated `pack()` frees the message but never drops the
    conditional object's reference (xi-Message.C:318); only `dealloc()` does (xi-Message.C:253-259).
    After a two-process 16M sort, all 922.5 MB of copies were still allocated.
  - The header decides ownership by `ptr != srcptr`, but `srcptr` is an address in the origin process.
    In another process `malloc` returned the same number in 2 of 4 four-process runs, and that copy was
    never freed.
  - `CkConditional`'s reference count is a plain `int` (charm++.h:1379-1390), dropped by whichever PE
    releases the object: a data race when two PEs of a process release at once.
  - Each cross-process round trip copies the data four times (pack and unpack out, pack and unpack
    back), and a range lent onward from a copy is copied again at every level: 922.5 MB each way for a
    128 MB array.

**Proposed (open question 10):** keep the idea and rebuild it from the parts of this design, not from
the header.
- Out: a `nocopy` send of a parameter declared for update. Within a process the receiver gets the
  sender's pointer, writable; across processes it gets the data as for any `nocopy` send.
- Back: the receiver returns the array explicitly. Across processes the runtime *puts* the changed data
  straight into the sender's buffer with one notification, so nothing is copied out of a reply message
  at the origin. Within a process nothing moves; the return is only the notification.
- A range lent onward remembers its origin, so a grandchild's range goes back in one *put* to the
  buffer it came from, not through every level.
- The sender's callback means "the array is back, with the receiver's changes", in every locality. The
  sender must not touch the array while it is lent, as for `nocopy`.
- Returning is mandatory, so the meaning does not depend on locality (today an unreturned array keeps
  the receiver's changes in one process and loses them across processes). Error-checking builds report
  an array lent and never returned.
- Placement decides the cost more than the mechanism does: children placed in their parent's process
  copy nothing.

Until then the header and the `conditional` keyword either get the two charmxi fixes and the leak fix,
or are removed; as they stand they do not compile.

## 13. What happens to today's APIs

| today | becomes |
|---|---|
| plain send, marshalled params | unchanged |
| `nocopy`, `nocopydevice` | unchanged (the Send API, 12.1). The users in charm: AMPI sends every contiguous message of 100 KiB or more (`AMPI_RDMA_THRESHOLD_DEFAULT`, ampiimpl.h) through `genericRdma(nocopy ...)` (ampi.ci:56, ampi.C:3459-3461), so every AMPI program with large messages uses it; the device half of a migration uses `nocopydevice` (cklocation.ci:25). None of the surveyed applications (section 17) uses either. |
| `nocopypost` | kept, point to point only (Q78), for receivers that can choose a buffer only after seeing the message, or that can take the data only later (the buffer is in use, or memory is short). Since #4285 (merged 2026-11-18) the runtime registers the posted buffer for each message and releases it after, so `deregMode` has no effect there, and the registration modes become hints (Q78); one registration kept across messages is a region. Rules below. |
| direct API (`CkNcpyBuffer` get/put) | kept as it is (Q77): a thin layer over reconverse's get and put for programs that manage their own handles, under a rule the manual states: neither object migrates while a handle that names its memory is outstanding. Not reimplemented over regions; regions serve repeated transfers |
| `CkDevicePersistent` | removed by #4312, with no compatibility layer; `CkChannel` replaces it, and CkDyn's persistent device buffers run on the channels' transport |
| reconverse persistent | removed; NAMD moves to the persistent family (12.3) |
| CkDirect (removed 2018) | region + `CkPut` + N = 1 counter |
| `+ipc`, `+gpushm` | transport choices made by the runtime; options stay for tuning |
| `CkChannel` (#4312, device memory) | kept, with no change for its users; moved onto code shared with regions (M4) and rebuilt on a device region, a counter and a release credit, after both spirals (Q75); see below |

G5 holds after phase 8, which removes the reconverse persistent API once NAMD moves. The persistent
family is added beside the zero-copy APIs (send, post and direct), each kept for what the others do
not do (Q77, and the commperf report ZC-POST-UTILITY.md, not in this
repository): regions for repeated transfers, in every context; the direct API for one-off transfers
between objects that do not migrate while a handle is outstanding; post for a one-off transfer into a
buffer the receiver chooses after seeing the message; post is the one-off zero-copy form that is
safe under migration (below). Converting CkIO from post to the direct API is planned as evidence of how thin the
direct path is.

**The Post API.** It stays a message API, outside the persistent family, and is point to point. Its
rules were reviewed separately (the commperf studies ZC-POST-REVIEW.md and ZC-POST-UTILITY.md, not in
this repository) and are described for implementers in doc/internals/zerocopy-post.md. As merged
(charm#4467, 2026-12-12; #4469 fixed defects of the post broadcasts that Q78 then removes):
- tags are keyed by the receiving object, with an abort when there is none (Z4, closing #4304's
  collisions between chares on one PE); a post that waits too long prints a warning (Z5);
- every migration of an element, by a balancer (`+LBAsync` included) or by `migrateMe`, waits for the
  post transfers to it in flight (Q57); a message whose match waits for its buffer travels with the
  element, and the element's re-post in `ckJustMigrated` matches it (Q55); a buffer posted in
  `ckAboutToMigrate` that meets a waiting match aborts at the pack (Q72);
- a message with several `nocopypost` buffers: an element does not call `AtSync` or `migrateMe` while
  some of the message's buffers are posted and others not, and between `AtSync` and `ResumeFromSync`
  it posts all of them or none; a message held this way gets a warning that names the rule (Q74);
- a disk checkpoint waits for waiting and in-flight post messages (Z14); destroying an element or a
  chare with a transfer in flight aborts (Q58).

Under review (#4471): a `[threaded]` entry method with a `nocopypost` parameter runs its post entry
method inline and only the regular one in a thread, point to point only; a broadcast to such an
entry method aborts at the sender (Q76). Decided for the next pull request (Q78): post broadcasts to
arrays, groups and nodegroups are removed (charmxi reports an error on the broadcast proxy, and the
code goes to an archive branch); a `nocopy` or `nocopypost` call through a section proxy aborts (#4445);
the registration modes become hints; the manual presents the reference form (the post entry method
assigns its pointer parameter, `char *&d`) first, with tags for posting later; the posted size is
passed to the regular entry method; and device post transfers take the migration hold as host ones do
(#4459). Whether the node-level calls `CkMatchNodeBuffer` and `CkPostNodeBuffer` stay is open (N3): a
nodegroup cannot otherwise post later, since its entry methods run on any PE of the node; one option
keeps the capability in `CkMatchBuffer` and `CkPostBuffer`, keyed by nodegroup and tag, and makes the
node-level calls deprecated aliases. Large broadcasts are the subject of the commperf report
BCAST-UTILITY.md (not in this repository): a get-based tree broadcast in Converse, not a post
broadcast, serves them. Nothing further is added to the tag forms (Q78), so the earlier proposal of
tickets in place of tags (open question 11) is dropped.

**The device channels** (Appendix A) merged first, as `CkChannel` (#4312, 2026-11-25), with this
design's names: `CkChannel`, `CkPut` with `CkPutOpts`, `CkMem`, `attach()` and `destroy(cb)`. They have a
transport of their own for now. A channel is a region with one piece plus a counter with N = 1 and a
release credit, and its measured gains come from removing per-message host work, which the persistent
family removes as well. Two transports for device put and notify would undo G5, so `CkChannel` will be
rebuilt on a device region, a counter and a release credit, with no change for its users. That waits
for phase 6: Converse regions hold host memory only until then, and a channel's event carries each
*put*'s length and tag, which a counter's *firing* does not (lengths need variable-size pieces, 4.6, and
a tag needs another word). Milestone M4, after both spirals (Q75), moves `CkChannel` onto the code it
shares with regions, as an experimental feature with restrictions as needed, and leaves
its public API, transport and protocol messages as they are:
- its migration hold, compiled in every build (today only in CUDA and HIP builds);
- a per-object record that lists an element's channels, in place of the scans of every channel on the
  PE before a migration;
- its control entry method `ckDeviceChannelControl` declared `[expedited]`;
- one helper for load-balancer records, shared with `CkPut` on targets.

What carries over to the family:
- **The class itself**, as the convenience form of readiness pattern 3 (4.9). The examples (chantest,
  jacobi3d `-k`, the channel benchmark) keep working.
- **The release credit**, as readiness pattern 3 (4.9).
- **The migration hold and the access update with epochs** (10.3); its full migration protocol, adapted,
  is M2b, the candidate for zero-copy regions in the cloud spiral (10.4).
- **Its mechanisms**, already part of this design:
  - the cross-host verb chosen per machine (8.2);
  - same-host device *puts* batched with one completion flag (8.2);
  - control messages through the urgent queue (10.2);
  - same-host credits through shared memory (5.3, case b);
  - load-balancer edges keyed by the owner's manager (4.10);
  - the hardware-queue preset (Appendix A.4.10);
  - its IPC mapping table, which becomes *attach* for device regions;
  - its read path, which becomes announce-then-read (8.2).


## 14. Tests and measurements

Reconverse tests (CTest, 1 and 2 processes, `+ipc` on and off):

- `region_counter_local`: same PE and same process; explicit *re-arm* with varying N, automatic *re-arm*,
  *re-arm* before the action started (must abort in checking builds).
- `region_counter_mixed`: one counter receiving contributions from the same PE, another PE, another
  process on the host and (on clusters) another host in the same round; thousands of rounds; checks
  every byte and that each round *fires* exactly once.
- `region_counter_early`: an error-checking build must abort on an early contribution, and on a
  later-round *put* counted in place of a missing one (round check, 11).
- `region_qd`: `CkStartQD` with *puts* in flight, a partly filled round, and a counter destroyed mid-round
  (4.8).
- `region_strided`: the three face kinds of 7.1 as source layouts, each into a contiguous piece, in every
  locality; and a *get* into a strided destination.
- device variants of the first two on Delta.

Charm++, in `tests/charm++/persistent` (host memory, since chantest needs CUDA and no CI job runs CUDA
programs): `region_basic`, `region_sdag`, `region_teardown`, `region_qd` and `region_ckpt` for the API
without migration; for migration (10.3):
- `region_migrate`: owners and origins in several processes migrating at every load-balancing step
  (`RotateLB`), every byte checked; `-measure` gives the owner's acknowledgement wait and the origins'
  re-attach (10.3, Cost);
- `region_holds`: modes `queued`, `inflight` and `halo` (a neighbour's *put* in flight when both call
  `AtSync`, with `-nocounter` and `-get` variants) under RotateLB, GreedyRefineCentralLB, a three-level
  TreeLB, MetaLB and DistributedLB; each checks that the migration happened after its cause cleared, that
  the bytes and rounds are correct, and that the hold counts balance;
- `region_ready`: group and chare origins that use `ready()` and `whenReady()` while their owner
  migrates, with a round partly filled (`-split`);
- `region_contents` (the dead-contents rule), `region_bound` (bound arrays), `region_arraygone` (arrays
  destroyed whole, with destroys under way) and `region_errors` (each abort of 10.3);
- the cost with nothing migrating: `putcost` (`benchmarks/charm++/persistent`), `CkPut` against `CmiPut`
  on the same path, interleaved (10.3, Cost).

commbench additions (patterns, with JSON output as today):

- `halo3d`: 6 faces (2 contiguous, 2 row-strided, 2 element-strided in the origin's array, each into a
  contiguous piece), host and device, sizes from 16^3
  to 256^3 per block; compares *put*+counter against marshalled messages and against today's direct API.
- `transpose`: P origins into one pencil buffer (NAMD's FFT case), P from 4 to 256.
- `manytoone` and `rate`: for the eager-limit decision.

Metrics: time from the first origin's *put* to the owner's action, per round (median of at least 5
interleaved repeats); scheduler entries per round on the owner; bytes copied (recorded, as commbench
already does for copies).

## 15. Implementation phases

Each phase is a PR with tests; measurements gate the next phase.

1. **reconverse: put with signal in the backend.** The network part of the prototype branch persist-put-signal:
   `issueRputSignal`, the signal handler registry, `isPutSignalCapable`. It is reconciled with Aditya's
   b7b5139 (12.3). Test on Anvil (ibv) and Delta (cxi). Exit conditions:
   - the ordering condition of 5.4 is established for cxi, or LCI is made to request it;
   - LCI's zero-length signal message no longer goes through `CmiAlloc(0)` (8.5);
   - a test that detects a signal arriving before its data, not just payload checks: under many
     concurrent puts and `+lci_ndevices 2`, each payload ends in a sequence number that the handler
     checks when the signal arrives;
   - put-and-notify latency measured on cxi, both emulated (two network operations) and with
     `FI_CXI_ENABLE_WRITEDATA=1` where libfabric is 2.5 or later, before phases 2-3 rely on the Anvil
     numbers.

   Status (2026-11-25): implemented in reconverse#342, merged as 50612f1. On Delta the first three
   conditions are met, and the emulated latency is measured (5.4). The native `fi_writedata` path could
   not be measured, since Delta's libfabric is 2.3.1.
2. **reconverse: counters and contiguous host regions, network and same-process paths.** Counter table,
   *firing*, *re-arm*, error checks, `CmiPut`/`CmiGet`, *attach* without IPC, the destroy accounting of
   10.2. First within a process, then across processes on phase 1's put with signal, or a message that
   carries the data where the network has no put with signal. Variable-size pieces (4.6) come after.

   Status: merged as reconverse#343 (9fecf5b), which charm's reconverse pin has included since
   charm#4354.
3. **reconverse: same-host paths.** Counter table in its own shared area (5.1), `CmiRegionAlloc` from a
   region arena of its own (3.2), a fired list per owner PE for *firing* from host peers (5.3), xpmem
   *attach* of user regions; xpmem confirmed on Anvil, Delta and Frontier. The mixed-locality test.

   Status: merged 2026-12-01 as reconverse#351 (41e5962); in charm's reconverse pin since #4367. On
   2026-11-26 every test passed on Anvil (155 runs, xpmem included) and Delta (133; its compute nodes have
   no xpmem), with each PE bound to its own core. In the four-process runs one counter takes contributions
   from its own PE, another PE of its process, the other process on its node and the other node in the
   same round. Frontier was not checked then.
4. **charm: `CkRegion`, `CkCounter`, targets made for one origin object, `CkPut`, `CkGet`, `CkSignal`,
   `destroy`** (3.3, 10.2), PUP of handles, SDAG use, QD (4.8), LB records (4.10), tests in TEST_DIRS;
   commbench `halo3d` (contiguous faces) and `transpose`; the migration protocol of 10.3 for regions and
   counters, and the cost S of a migration; `CkChannel` moved onto the code it shares with regions (13).
   Milestones, in order:
   - **Before phase 4:** `CkChannel`'s control messages sent urgent (#4393, merged).
   - **M1 (charm#4391, merged):** the whole API for owners that do not migrate, within and across
     processes; SDAG, groups and nodegroups; `destroy(cb)`; quiescence detection; error checks;
     Projections events; checkpoint handling (10.3); the manual.
   - **R (reconverse#361, merged; in charm's pin since #4406):** `CmiCounterMove`,
     `CmiCounterCreateFrom`, `CmiCounterContribute`, `CmiAttachmentInFlight`, the landed counts
     (`CmiCounterLanded`, `CmiRegionLandedUncounted`), `CmiTarget` at 256 bytes (3.2), and late
     registrations and notices dropped (10.1).
   - **M2a (charm#4437, merged 2026-12-09):** migration of owners and origins at load-balancing steps
     joined with a blocking `AtSync` (10.3), the automatic synchronized resume (Q34), and the drop of a
     queued action whose counter was destroyed (Q25).
   - **Holds (charm#4448, merged 2026-12-11):** work in progress delays a migration instead of aborting
     it (Q53), the owner's count check (Q54), partly filled rounds that migrate (Q62), `ready()` and
     `whenReady()` (Q60, Q68), and the rules of Q63 and Q67 (10.3).
   - **Hooks (charm#4454, merged 2026-12-10):** the runtime notifies an array's listeners outside
     `ckAboutToMigrate` and `ckJustMigrated`, in the arrival order of Q69.
   - **M3 (charm#4444, merged 2026-12-10):** the regions version of commbench `halo3d` and `transpose`,
     measured on Anvil and Delta.
   - **M4 (charm):** `CkChannel` on the shared code (13), after both spirals (Q75).
   - Migration at any time and rescale are the cloud spiral's (10.4), after phase 6's G2-G4.
5. **source layouts:** the origin's strided copy within a host, and its gather or source-side
   scatter-gather list across hosts, then one *put* into a contiguous piece (7, Q84); the reader's layout
   for *gets* (7.4); commbench `halo3d` with all faces.
6. **device memory** (milestones G0-G8 of the phase 6 plan; G1 merged as reconverse#378, 8.6) after the three
   checks of 8.5, and after finding out whether the slow GPUDirect write on A100 and A40 nodes is a node
   configuration problem (8.2). G2-G4 (device transfers between processes and hosts) complete the
   supercomputer spiral. Later, after both spirals (Q75), `CkChannel`'s device paths become the
   family's, and its transport and protocol messages are replaced by a device region, a counter and a
   release credit (13); the cross-host write with a signal is added beside its read. The *firing* through
   a stream wait (open question 16) and graphs (open question 17) are explored here.
7. **messages:** eager default change (after the many-to-one and rate tests); per-pair rings only if a
   gap remains (12.2).
8. **NAMD's PME on the persistent family, then remove the reconverse persistent API,** and documentation.
   The direct API stays (13, Q77).

## 16. Open questions

The questions keep their numbers, which other documents cite. Questions 2, 4, 5, 6, 11, 12, 13, 14 and
15 are answered; their answers are in the decisions log (Appendix E, OQ2-OQ15).

- **1.** Counter table: at most 65536 counters per PE (5.1, 5.5). Is that enough for NAMD-scale pencil
   decompositions?
- **3.** The ROCm equivalent of the GPUDirect flush (8.4).
- **7.** Defer the per-pair ring (12.2) until the eager-limit change has been measured? (Its second part, a
   gate on strided cross-host *puts*, was dropped by Q84: 7.3.)
- **8.** Receiving in place for `nokeep` entries (12.2): worth the bookkeeping? Measure the copy saved against
   the packets held while a message waits in the scheduler queue, at the raised eager limit.
- **9.** The in-process `nocopy` hand-off (12.1) is chosen by a pointer-to-const parameter in the receiving
   method. Is that an acceptable way to opt in, or should the .ci declaration say it?
- **10.** Lend for update (12.4, postponed to a later pull request): which applications would use it? Candidates are recursive divide and conquer
    (quicksort, its motivating case), a helper that updates a block for its owner, and offload to another
    PE of the same process.
- **16.** A *firing* that starts GPU work without a host launch (8.2; phase 6). Today the action runs on the
    owner PE's host thread, so a stencil whose counter waits for six faces pays, after the last face
    lands, a scheduler pass and a kernel launch. Proposed for phase 6: a counter action kind that, instead
    of calling a host function, writes the round number into a 32-bit word in pinned host or device
    memory. The owner enqueues each round's kernel ahead of time behind a stream wait on that word
    (`cuStreamWaitValue32` with GEQ on CUDA, `hipStreamWaitValue32` on HIP), and the GPU starts the
    kernel once the word is written.
    - The host still polls the network and *decrements* the counter (5, W10). Reconverse has no
      communication thread, so a PE busy in a long entry method still delays the *firing*. What leaves the
      path is the scheduler pass between *firing* and action, and the kernel launch.
    - On GPUs that do not order GPUDirect writes, the runtime flushes (8.4) before it writes the word.
      Whether that call may run at poll time (W7), and its cost per *firing* (8.5, item 2), are open.
    - To check: whether stream memory operations are enabled on Delta's and Frontier's drivers (a device
      attribute on CUDA; older drivers needed a module option); how QD counts a round whose action is a
      word write (4.8). The round number only grows, so a *re-arm* never resets the word.
    - A hazard Aditya found while choosing how HAPI detects completions (#4315; the comment on the flag
      writer in `src/arch/cuda/hybridAPI/hapi_impl.cpp`): CUDA runs all of a context's stream memory
      operations through one front-end channel. A `cuStreamWriteValue32` queued behind a cross-process
      `cudaStreamWaitEvent` stopped every later one in the process, and two processes waiting on each
      other's IPC events deadlocked. HAPI writes its flags with a memset or a kernel instead. The stream
      wait proposed here is also a stream memory operation. If waits share that channel, one owner's wait
      for a late round holds up every later stream memory operation in its process (the other owners'
      waits, and any cross-process event wait), so every owner on the GPU starts no earlier than the
      slowest, and two processes whose owners wait on each other's rounds can deadlock. To check before
      building anything: whether waits on independent streams of one context block each other, on CUDA
      and on HIP, and on which drivers; and what Aditya observed (driver, GPU, the operations involved).
      The same check applies to the six waits of the further option below and to a graph's mem-op nodes
      (17). If they do block each other, a kernel that spins on the word avoids the front-end channel,
      at the cost of the part of an SM it holds while it waits.
    - Measure first, on jacobi3d with six faces (Delta A40 and A100, Frontier MI250X): the time from the
      last face's completion to the kernel's start, with the host action and with the stream wait.
    - Further, outside this design: each neighbor writes its face and then a round number into its own
      word in the owner's GPU memory, and a kernel or six stream waits watch the six words. The owner's
      host then does nothing. It needs GPUDirect write ordering at the GPU (8.4); six words, not one
      counter (W10); on cxi without native `fi_writedata`, the second write only after the first
      completes (5.4); and the origin's host still issues both writes, unless the GPU does (a non-goal,
      section 1).
- **17.** CUDA graphs and HIP graphs (phase 6). A graph records GPU operations once (kernels, copies, memsets,
    event waits and, on CUDA, stream memory operations as batch mem-op nodes) and runs them with one
    launch. Nothing in charm or reconverse uses graphs today. To explore:
    - One iteration of an owner's device work as a graph: the stream wait of question 16, the unpack and
      stencil kernels, the pack, and the face copies to same-process and same-host neighbors, into their
      regions through the IPC mappings (8.2). That is one launch per iteration instead of several; the host
      keeps only the network *puts* and the *decrements*.
    - A time loop with no host launch where every neighbor is on the same host: CUDA's conditional
      (WHILE) nodes or device-side graph launch repeat the iteration. Each neighbor's copy is followed in
      its stream by a write of the round number into the owner's word for that neighbor: one word per
      neighbor, since a stream write sets a value and does not add. Whether HIP has mem-op nodes,
      conditional nodes and device-side launch is to be checked.
    - What invalidates a graph: it holds fixed addresses, so a migration (10.3), a region created again
      after AMR or a new set of neighbors must rebuild it or update its nodes (`cudaGraphExecUpdate`,
      `hipGraphExecUpdate`) from the migration hooks (10.3, step 3). The stream wait's value changes every round,
      so either the node's value is updated before each launch, or the waits alternate between two words
      by round parity, as the stencil's double buffering already alternates its buffers.
    - HAPI (#4315) sees a graph launch as one operation on its stream, so one completion per iteration.
    - Measure on the channels' jacobi3d at 128 KiB faces, where the measured gain was removed host work
      (8.1).

## 17. Existing applications (G6)

**What was surveyed (2026-11-16).** Four public codes, read at their current default branches. Each per-app
report has counts and file:line references.

| app | branch and commit | report |
|---|---|---|
| ChaNGa | master 8fd8207 (2026-11-13) | Appendix B.1 |
| SpECTRE | develop e734530 (2026-11-13) | Appendix B.2 |
| Quinoa | develop 3b14062 (2026-11-12) | Appendix B.3 |
| Enzo-E | main 4798687 (2025-08-13) | Appendix B.4 |

**What was not surveyed.**
- NAMD is not public (its GitLab needs a login); we port it ourselves (12.3).
- Also not surveyed: OpenAtom, ParaTreeT, Loimos, charm4py programs, and AMPI programs (AMPI itself is inside charm).

### 17.1 What they use, against what the redesign changes

| | ChaNGa | SpECTRE | Quinoa | Enzo-E |
|---|---|---|---|---|
| direct API, `nocopy*`, `CkDevice*` | none on master; the group's unmerged alltoall branch uses `nocopypost`, `CkPostBuffer`, `CkMatchBuffer`, `CkSendBuffer` | none | none | none |
| reconverse persistent API, CkDirect, CmiDirect | none | none | none | none |
| Converse sends, handlers, `CmiAlloc` | none; one `CmiReference` on a received cache fill | none | none | none |
| messages with their own pack/unpack | no | 1 (sent only by tests) | no | 9 classes, all the bulk data |
| received messages kept, written, re-sent | cache fills kept as storage for the iteration, written into, given references, re-sent | tests only | 3 kinds never freed | kept for a phase, freed later |
| priorities, `[expedited]` | used throughout (cache requests and fills) | none | tests only | none |
| relies on message order | no | no (one possible case at startup) | no (tested under randomized queues) | no |
| QD | `CkWaitQD`, `CkStartQD` | `CkStartQD` at every phase | debug option only | `CkStartQD` at adapt phases |
| when partners change | AtSync, domain decomposition | single AtSync indicator after QD, AMR | AtSync (also a nonblocking mode), AMR | AtSync, `migrateMe`, AMR insert and destroy |

So on their main branches none of the four calls an API that the redesign removes or reimplements.
G6 then depends only on the message family staying invisible. The rules below make that precise.

### 17.2 Rules the message family keeps

- **M1. A delivered message is an ordinary `CmiAlloc` block,** with the standard header and reference count,
  and the application owns it. This applies to entry methods that own their message. A `nokeep` entry
  method, which includes every non-threaded entry with marshalled parameters, may be given transport
  memory instead (12.2), as long as anything that is still referenced at return is copied then. It may be:
  - kept indefinitely;
  - written into;
  - given references with `CmiReference`;
  - re-sent;
  - freed with `CkFreeMsg` or `delete`;
  - leaked.

  No transport resource may stay tied to a delivered message. Eager already copies out of the packet,
  the ring copies out of its slots (12.2), and rendezvous lands in a fresh `CmiAlloc` buffer.
- **M2. Nothing above the transport moves.** Marshalling and `pack()` run inside the send call on the
  sender's thread. Enzo-E's messages point at live field arrays until `pack()` copies them.
  Same-PE delivery and local `[inline]` calls are not packed: Enzo-E reads the sender's data directly,
  and SpECTRE's BoundaryMessage test asserts pointer identity. Delivery to another PE in the same process
  is packed; Enzo-E would race on the sender's arrays if it were not. The envelope layout stays: ChaNGa
  calls `UsrToEnv` and `CmiReference`, and Enzo-E's `CkAllocBuffer` copies an envelope.
- **M3. Priorities, queueing modes and `[expedited]`** keep their meaning on every protocol. ChaNGa's
  cache depends on them for performance.
- **M4. No ordering promise is added or removed.** None of the four relies on order between two objects.
  - SpECTRE's two startup broadcasts from Main to its GlobalCache nodegroup are the one unguarded case
    (spectre-survey C9). Its readers are only inside SpECTRE's own Parallel layer, so the risk is low.
  - Reconverse already reorders through the IPC receive stack.
- **M5. QD counts every transfer,** *puts* included (4.8).
- **M6. Eager limit, ring and rendezvous choices are invisible** to the application. Only time changes.

### 17.3 Charm++ 9 build items found on the way (not caused by the redesign)

- **SpECTRE** patches charmxi's generated files with one patch set per Charm++ version, and skips the
  step silently for 9.0.0, which loses its limit of 64 nested `[inline]` calls
  (src/Parallel/MaxInlineMethodsReached.hpp: every 64th local inline call on a thread goes through the
  scheduler queue) and fails to compile a message-typed `receive_data` that only tests use. Plan: remind
  SpECTRE to add a 9.0.0 patch set; a depth limit native to charmxi needs more thought.
- **Quinoa** calls MPI from entry methods (Zoltan2 in an `[exclusive]` nodegroup entry, Omega_h,
  `MPI_Allreduce`), so it needs the `mpi` layer; on reconverse it would move to MPI interoperability, with
  its MPI calls in MPI phases between Charm++ phases, which needs our help. It is pinned to charm
  `374907eb8` (charm-7.0.1), its `collidecharm.C` patch does not apply to recharm, and it writes
  `chareIdx = -1` in 20 files to work around the 8.0.1 `chare_objs` table.
- **Enzo-E**'s CMake requires `charmrun` (workaround: a `-DCHARM_RUN` cache setting) and reads
  `CMK_RANDOMIZED_MSGQ` and `CMK_SMP` from `../tmp/conv-autoconfig.h`, which the reconverse build has.
- **ChaNGa** master handles builds without `charmrun` (#242); it includes headers from the build tree
  (`$CHARM/tmp`, the cache and `threadsafe_hashtable` directories, `hybridAPI`) and internal LB headers,
  and requires `CMK_LB_USER_DATA`.

### 17.4 First adopters of the persistent family

| app | exchange | partners | size | how readiness and counting are done today |
|---|---|---|---|---|
| SpECTRE | DG mortar and ghost data, every step | 6-24 face neighbors | about 40 KB per face (N=10, 50 components) | inboxes keyed by temporal id; the nodegroup path already does an atomic decrement and one message at zero within a node |
| Enzo-E | ghost refresh | 26 neighbors (uniform level), up to 56 | face 320 KB (n=32, g=4, 10 fields), edges 20-40 KB, corners 5 KB; strided across fields | a `Sync` counter, and a neighbor handshake after each refresh (which is W1) |
| Quinoa | shared-node and ghost-cell exchanges; conjugate-gradient iterations | node or face neighbors | per shared node 8 B plus ncomp reals; payloads would have to be flattened, with the id list sent once per rebuild | per-exchange counters and SDAG `when` |
| ChaNGa | remote moments; the particle shuffle per node pair (alltoall branch) is variable-size, bounded only by particle counts, and is better left on messages | SFC neighbors; node pairs | fixed-size records; shuffle bounded by the particles that leave | particle counts or QD |

Three observations:
- **All four count arrivals by hand today.** The counter of G2 replaces code they already have, which is
  the strongest argument that G2 matches practice.
- **Layouts matter.** Enzo-E's faces and Quinoa's shared nodes are not contiguous in the sender's
  arrays. A source layout (section 7) lets the runtime gather them in place of the sender's pack code; the
  receiver still copies each face from its contiguous piece into its arrays, as it unpacks a message
  today (Q84).
- **Partner sets change at AMR and domain decomposition,** not only at load balancing, so rebuilds must be
  cheap (section 10).
- **Migration decides adoption, not just static patterns**. Enzo-E uses `migrateMe`, and SpECTRE,
  Enzo-E and Quinoa change partners at AMR. Their objects migrate with live regions only at
  load-balancing steps, and `migrateMe` requires a teardown first until the cloud spiral (10.3, 10.4);
  the measured cost S of a migration, and the cost of a change of partners, decide whether these codes
  gain from the persistent family. A pattern like NAMD's, with fixed partners, does not test this.

## 18. Draft manual section: which call to use when

The text below is meant for the Charm++ manual, as a section "Choosing how to communicate".
- The advice on today's calls is in the manual PR #4287 (section "Choosing How to Communicate").
- The advice on regions and counters went in with phase 4 (section 15).
- The numbers are one-way latencies between two nodes, one process each, measured on two networks:
  Anvil (HDR100 InfiniBand, 2026-11-15) and Delta (Slingshot-11, 2026-11-16, job 24046124). They apply to
  today's default eager limit of 8 KiB. When the limit is raised (12.2), the thresholds of the first three
  rows move up with it.

### Start from the data and its destination

| your situation | use | why, and what it costs |
|---|---|---|
| Data up to the eager limit (8 KiB today), or sent once, or with changing partners | **marshalled parameters** (plain entry methods) | At 8 B: 3.0 us one way on Anvil, 3.8 us on Delta, and 0.5 us within a process (a pointer is passed, no copy). It is also the right choice for pointer-based or variable data, through PUP. Above the eager limit a plain send pays the network layer's rendezvous: at 16 KiB, 9.9 us on Anvil and 17.6 us on Delta. |
| You want to keep, modify or forward the received data without copying it | **a message** (`CMessage_` class) | You own a received message: keep it, write into it, re-send it, or free it. Marshalled parameters are owned by the runtime (below). |
| A large array, well above the eager limit; or memory pressure; or a buffer you leave untouched anyway until told (you wait for a reply, output data, read-only fields, a large broadcast) | **Zero Copy Entry Method Send API** (`nocopy` parameter, `CkSendBuffer(ptr, callback)`); it works like `MPI_Isend`, with the callback in place of `MPI_Wait` | It saves the sender's copy into a message, at the cost of a callback and a round trip. At 16 MiB on Anvil it took about 1.47 ms, against 2.0-5.5 ms for the same array as a marshalled parameter, which allocates and fills a 16 MiB message every time. While the data is in flight it exists once on the sender, not twice. Below the eager limit it is 3-4 times slower than a plain send (8 B: 10.2 against 3.4 us on Anvil, 13.4 against 3.8 us on Delta). Above it, it is 0.84-0.96x a plain send on Delta (16 KiB to 1 MiB), where rendezvous is costly, and 1.06-1.22x on Anvil. Within one process it copies once where a plain send passes a pointer. |
| The receiver can choose where the data goes only after seeing the message (its size or destination depends on the content), or can take the data only later (the buffer is in use, or memory is short) | **Zero Copy Entry Method Post API** (`nocopypost`, `CkMatchBuffer` in the post entry method, `CkPostBuffer` then or later) | Point to point only. The data lands in the receiver's buffer, at the cost of a round trip for the metadata. It costs about what the Send API costs, and saves the receiver's copy only above the eager limit and between processes. Until the receiver posts, the data waits at the sender, whose buffer stays in use. The simplest form assigns the buffer to the post entry method's reference parameter (`char *&d`); tags, which belong to the receiving object, are for posting later. A migration waits for the receiver's transfers in flight (13). |
| Data that must start and end in your own buffers, repeated with the same partners | **a region with a callback** (`CkRegion(buf, bytes, cb)`) for one sender, **a region with pieces and a counter** for several; the **Zero Copy Direct API** put or get (`CkNcpyBuffer`) if you manage the handles yourself and neither object migrates while a handle is outstanding (13) | Against messages plus your own copies, a put is faster from 16 KiB on Delta (1.45x at 16 KiB, 2.31x at 1 MiB, 3.46x at 16 MiB) and from 64 KiB on Anvil (1.33x, 1.69x at 1 MiB, 2.30x at 16 MiB). At 4 KiB and below, plain messages still win (8 B: put 7.4 against 3.8 us on Delta); put with signal (phase 1) removes the acknowledgement behind that. Get and put cost about the same: a get is 2-6% faster on Delta from 4 KiB to 256 KiB, and a put is up to 7% faster on Anvil. |
| Many senders filling one buffer, with one action when all have arrived (halo faces, FFT transposes) | **one counter with N contributions** (put and decrement), instead of messages counted by hand | One scheduler entry for the whole round instead of one per message, and no copies. Every application surveyed in section 17 counts arrivals by hand today. |
| GPU buffers, one transfer | **`nocopydevice`** (`CkDeviceBuffer`) | Device-to-device without staging through the host where the hardware allows it. |
| GPU buffers, repeated with the same partners | today: **`CkChannel`**, one sender per buffer, with a release credit; after phase 6, for several senders: **a device region and a counter** | The buffer is exported once, and neither side exchanges anything again after a migration. On the branch they came from (Appendix A), the channels measured 3-10 us less per message than `nocopydevice`. |

### Rules that apply whichever call you use

- **Do not modify or keep marshalled parameters.** Entry methods with marshalled parameters are
  `nokeep`: the runtime owns the buffer, frees it when the method returns, and for a broadcast hands
  the same buffer to every receiver in the process. Copy what you need to keep. Use a message if you
  need to own the data.
- **The kind of chare does not matter for speed.** Chares, groups, node groups and arrays differ by
  3% or less; choose by design.
- **Between processes on one host, run with `+ipc`.**
  - Messages up to the IPC cutoff (32 KiB by default) are 3-9 times faster: 8 B goes from 3.08 to 1.00 us
    on Anvil, and 16 KiB from 15.2 to 1.9 us on Delta.
  - Above the cutoff a message goes through the network card: 64 KiB takes 17.4 us on Delta.
  - The zero-copy APIs gain less.
- **For regions, readiness is yours.** A *put* lands whenever it arrives. Use one of the three patterns
  of section 4.9: a reduction between iterations, two buffers by parity, or a release credit.
  Error-checking builds detect most violations (section 11).
- **For regions, a target is for one object.** Name the object that will use a target when you make
  it; only that object may use it.
- **For regions, migration needs one call.** In your PUP routine, after unpacking a buffer that a
  region names, call `r.reopen(buf)`. An object with regions or targets migrates at load-balancing
  steps that it joins with a blocking `AtSync()`, and work in progress delays its migration (10.3);
  for any other migration, tear down first. An owner's migration costs four messages per origin
  object, so objects that migrate at nearly every load-balancing step gain less.

---------------------------------------------------------------------------------------------------

## Appendix A. Device channels on branch rate-aware-gpu-lb (Aditya Bhosale; read 2026-11-16)

### Sources

This appendix describes the branch as read on 2026-11-16. The channels were later rebuilt on recharm and merged
as `CkChannel` (#4312, 2026-11-25), together with per-stream HAPI completions (#4315) and the urgent queue
(reconverse#339); sections 8.1 and 13 say what merged.

- **Charm++ branch** `rate-aware-gpu-lb` in charmplusplus/charm.
  - 358 commits by Aditya that are not on `recharm` or `classic`.
  - Tip 625a6d48f (2026-11-09); merged with recharm at 5e3f7e418 (2026-10-30).
  - The plan and measurement log is `PERSISTENT_COMM_PLAN.md` (1282 lines, 2026-10-17 to 2026-11-07).
  - Also on the branch: `GPU_INITIATED_COMM_IDEAS.md`, `GPU_IPC_PROTOCOL_SWITCH_PLAN.md`, and
    `examples/charm++/cuda/gpudirect/moe/README.md` ("Measured 2026-11-07").
- **Reconverse branch** `rate-aware-gpu-lb` in charmplusplus/reconverse:
  - b7b5139 (2026-10-19): put with remote completion, raw put, signal handler.
  - 488c57e (2026-09-16): urgent queue for expedited sends.
- **Machines.** NCSA Delta: A40 nodes (gpub*), 4 GPUs per node, Slingshot-11 (cxi). Later also A100 nodes and Frontier.
  Most comparisons used two nodes with the control in the same allocation.

### A.1 What was built

"Persistent device communication" was built in two stages.

1. **Make `CkDevicePersistent` work in his branch's configuration** (2026-10-17/18).
   - It now handles pool and vmm memory, using the IPC import cache.
   - It works across hosts through `CmiIssueRput` / `CmiIssueRget`, with a new opMode `CMK_DEVICE_PERSISTENT_OP`.
   - All 7 arms passed.
   - Charm #4228 (merged 2026-11-12) later did the cross-host part independently on recharm.
2. **A new object, `CkDeviceChannel`** (src/ck-core/ckrdmadevice.{h,C} on the branch; merged as `CkChannel`,
   src/ck-core/ckdevicechannel.{h,C}).
   - The receiver owns one fixed destination buffer per channel.
   - The sender calls `put(src, bytes, stream)`.
   - The receiver's entry method gets `{seq, bytes}`, then calls `release()`, which gives the sender a credit for its next put.
   - Double buffering means opening two channels on two buffers.
   - Migration is handled by the runtime, with no re-exchange by the application. The protocol uses resolve,
     closing, ack and credit messages, with generations and epochs.

How a put travels depends on locality:

| locality | data | notification |
|---|---|---|
| same process | `cudaMemcpyAsync` on the sender's stream | stream callback, then a message to the element |
| same host | a peer copy into the IPC-mapped buffer | as above. From 2026-10-19 the credits and arrival notes go through a per-host POSIX shm segment instead of messages. |
| other host | either a write with the note as immediate data (commit 88d4f724d), or announce-and-read: the sender announces, the receiver gets and then sends DONE | the default changed twice; see A.4.1 |

### A.2 The measurements

**jacobi3d** (examples/charm++/cuda/gpudirect/jacobi3d, new `-k` channel mode). 32 blocks on 8 A40s over 2 nodes,
200 iterations after 10 warm-up, average per iteration. Checksums matched the host-staged reference in every mode.

| grid (face size) | zero-copy (`nocopydevice`) | channels | change |
|---|---|---|---|
| 512^3 (128 KB) | 1162.1 us | 703.7-719.9 (three runs) | -38% |
| 1024^3 (512 KB) | 5796.8 | 5480.6 | -5% |
| 2048^3 (2 MB) | 42869 | 42413-42562 | -1% |

- One node (16 blocks, 4 A40s), 512^3: 1633.7 vs 1412.6 us (-13.5%).
- An earlier two-node run using the read path gave 1291.0 vs 702.5 (-46%). Zero-copy itself varied between 1162 and 1291 across runs.

**Microbenchmark** (benchmarks/charm++/cuda/gpudirect/channel), one-way latency in us, zero-copy / channel.
This is the final protocol of 2026-10-18 21:50 (announce-and-read across hosts, libfabric cache monitor fixed, LCI built with -O3).

| layout | 1 KB | 64 KB | 512 KB | 4 MB |
|---|---|---|---|---|
| two nodes | 22.3 / 19.0 | 25.2 / 21.9 | 45.0 / 41.9 | 268 / 260 |
| two processes, one node | 27.1 / 17.5 | 28.7 / 20.7 | 45.0 / 36.6 | 193.0 / 192.7 |

Host time per message:
- Sender: zero-copy 2.3-4.7 us; channel 0.1 us (0.4 us with batching).
- Receiver: zero-copy receive issue averaged about 4.5 us (sph3d step 0).

**Applications:**
- **leanmd** (16x8x8 and 8x4x4, with and without load balancing): a tie, or within noise. Message handling is under 1% of a 1.5 s step.
  The 0.7-2.3% loss without LB disappeared once puts were batched (2571.6 vs 2587.5 ms/step).
- **sph3d:** bound elsewhere. The zero-copy host work a channel could remove was 3-5% of the step.
- **moe:** tokens sent as channel puts. This was not compared against zero-copy in isolation.

So "significantly faster" holds in two places:
- latency at small and mid sizes, 3-10 us per message, with the largest gain between processes on one host (27 to 17.5 us);
- a face exchange that is latency-bound: jacobi3d at 128 KB faces, -38% per iteration.

It does not hold at 512 KB and above, or in codes where communication handling is a small share of the step.

### A.3 Where the gain comes from

**Zero-copy device send**, per payload (plan section 0.3):
- Sender work in `CkRdmaDeviceOnSender`: location lookup, mode choice, registration or IPC export, slot claim.
- An envelope carrying an 80-byte descriptor per buffer.
- Receiver work in `CkRdmaDeviceIssueRgets`: admission, landing, copy issue, completion.
- An ack message back, then the sender's callback.
- Across hosts, an rget issued by the receiver.
- Within a host under `+gpushm`, a two-copy staging path with an event handshake.

**Channel put:** one copy or write, then one notification. The destination is fixed at open, so there is no
per-message descriptor, lookup, landing decision or ack.

This is the case for G1 (section 1), measured on devices.

### A.4 Findings that bear on our design

#### A.4.1 Whether write or read is faster across hosts depends on the machine

Measured with rma_bw, 128 MB transfers:

| machine | write into device memory | read into device memory |
|---|---|---|
| A100 pair, Slingshot | 10.9 GB/s alone; 3.7 GB/s per direction with both hosts writing | 16.1; 12.5 |
| Frontier (MI250X, Cassini) | 24 GB/s for every verb and memory class | 24 GB/s |

His branch therefore made announce-and-read the cross-host default again (2026-11-07). The write path stays
behind `CHARM_CHAN_WRITE=1`.

On the A40 pair, the read also beat the write at every size. At 4 MB the read took 247 us against 345 us for the write.

#### A.4.2 Slingshot (cxi) has no RMA write with immediate data

With CXI 2.3.1:
- forcing `fi_writemsg(FI_REMOTE_CQ_DATA)` returns "Flags not supported";
- putting `FI_REMOTE_CQ_DATA` in the hints returns ENODATA.

By default LCI turns `support_putimm` off for cxi. It emulates a put with remote completion as the write,
followed after its local completion by a zero-length message that carries the immediate data. So on Delta,
Frontier and Perlmutter-class machines, put with signal costs a message after the write completes, not one operation.
The LCI that reconverse pins (a8127fa) turns it on when `FI_CXI_ENABLE_WRITEDATA=1` is set and libfabric
is 2.5 or later (backend_ofi.cpp:75-79, 220-227). Delta has libfabric 2.3.1, so it uses the emulation;
Frontier's version has not been checked, and the native path has not been tested.

The emulation sends a write of up to 64 bytes inline and signals it at once, before the data has landed.
Phase 1 caught this on Delta and asks LCI for network completion on emulated puts with signal (5.4).

#### A.4.3 A defect on that path affects our step 1 prototype

LCI allocates the zero-length message through the user allocator. That is reconverse's `CmiAlloc`, which
refuses 0 bytes and returns NULL ("CmiAlloc: size <= 0"). With several PEs per process, the result was
segfaults and handlers run with the wrong index.

Phase 1 (reconverse#342) fixes it: LCI's allocator returns a shared empty buffer for 0 bytes
(`AllocatorLCI::allocate`, comm_backend_lci.h).

#### A.4.4 Messages between two PEs are not delivered in order

This holds across nodes (adaptive routing on Slingshot, below LCI) and within reconverse (several PEs poll the
device and push what they receive). His control protocol had six ordering holes, and each one hung leanmd after a
migration wave. Examples:
- a credit arrived before the resolution it belonged to;
- resolution 2 arrived after resolution 3;
- a resolve crossed a close ack.

Our design has no control message in the steady state (W1: no credits). Teardown (section 10) must still be written
so that no step relies on the order of two messages.

#### A.4.5 The credit cost 12 us until the libfabric registration cache was turned on

`FI_MR_CACHE_MONITOR=disabled` had been set in his scripts, so every small send mapped and unmapped its buffer
(`cxip_map`). A bare Converse send cost 10.3 us. With `uffd` it cost 1.26 us, and the credit cost 0.5 us across
hosts and 2.2 us within one host.

charm-notes/machines/frontier.md already records the cxi monitor settings. Under W1 our design has no credit at all.

#### A.4.6 Device puts must be batched on the copy engine

At first each put had its own stream callbacks. The callbacks wrote a flag with `cuMemsetD32Async`: 2.26 flag writes
per put, against 0.8 per message for zero-copy. Zero-copy batches its landings with one `cudaMemcpyBatchAsync` and
one flag per batch. On the GPU that set the step, the unbatched puts cost 41 ms per 2.5 s step, which was the size
of leanmd's loss.

Batching closed the gap. A PE's puts on one producing stream go into one `cudaMemcpyBatchAsync` with one flag.
The batch is flushed:
- when the stream changes;
- at 256 puts;
- when the entry method returns (from `CkCallstackPop`, so that the balancer charges the copies to the right object);
- at idle.

For section 8.2: batch same-host device *puts* the same way. An origin whose batch holds k *puts* to one counter then *decrements* it once by k.

#### A.4.7 Same host: a shared-memory word instead of messages

He used one per-host POSIX shm segment, with one area per PE (8192 credit slots and a ring of 8192 arrival notes).
That is case (b) of sections 5.2-5.3, done with a separate segment. Two traps he hit:
- **Leftover segment.** The segment relied on zero pages as its empty state, so a killed job step left a live one
  behind and the next run used it. He now names it per job step.
- **Initialization order.** The channel initialization ran before `CmiInitCPUTopology`, so "same host" silently
  meant "same process", and the shared-memory path never engaged in a whole set of runs.

Reconverse's IPC segment is set up after the topology. Our implementation must check the same ordering.

#### A.4.8 Control messages need the urgent queue

Ordinary messages sat behind scheduler queues 50-400 ms deep (448 objects per PE in leanmd 16x8x8). Each hop of a
migration protocol cost that much: the sender held a put for 305 ms on average, and up to 3.5 s.

Sending closing, ack, resolution and DONE with `CmiSyncSendAndFreeUrgent` fixed this; reconverse serves its urgent
queue first in every scheduler iteration (488c57e on the branch, merged as reconverse#339). Our teardown and
migration messages should not wait behind queued entry methods for the same reason (10.2). In #4312 the channel's
control messages are still ordinary sends. Charm's reconverse pin includes reconverse#339 now, and a small pull
request before phase 4 will send them with `CmiSyncSendAndFreeUrgent` (15).

#### A.4.9 Migration while other objects run

His runtime-managed migration caused most of the bugs and, until fixed, a 1-6% loss in leanmd 16x8x8. The GPU-aware
asynchronous balancer on the same branch (`+LBAsync`) migrates elements while their neighbors keep stepping, with no
`AtSync`, which needs a hold on *puts* that the application cannot provide without runtime help. The family migrates
regions only at load-balancing steps (10.3); the adaptation of his protocol for migration at any time is the later
option M2b (10.4). With *puts* batched (A.4.6), leanmd 16x8x8 without load balancing ran 2571.6 ms per step with
channels against 2587.5 with zero copy (one pair of runs); the earlier gap there came from the unbatched copies, not
from the protocol. Its ordering holes are fixed in the merged `CkChannel` (#4312).

#### A.4.10 Two smaller items

- The runtime sets `CUDA_DEVICE_MAX_CONNECTIONS=32` before `cuInit`, from `charm_main` before `ConverseInit`.
  Zero-copy leanmd gained about 5% from it.
- On cxi, registering 2 GB or more fails without `FI_RMA_EVENT`.

### A.5 Overlap with our work

- Aditya's reconverse b7b5139 and our phase 1 both added a put with signal to the backend, with a 16-bit
  tag; phase 1 (reconverse#342) is the reconciled version.
- The device channel (`CkChannel` since #4312) is the device case of G1 (put and notify, N = 1), with a
  release credit and migration at any time. The persistent family generalizes it to a counter with N
  contributions, host and device memory, and every locality, and leaves the credit to the application
  (W1, 4.9 pattern 3). His measurements are the evidence that G1 pays on devices at small and mid sizes.

---------------------------------------------------------------------------------------------------

## Appendix B. Application surveys (2026-11-16)

The surveys of ChaNGa (B.1), SpECTRE (B.2), Quinoa (B.3) and Enzo-E (B.4), with file:line references,
are in doc/persistent-family-app-surveys.md. Section 17 summarizes them.

---------------------------------------------------------------------------------------------------

## Appendix C. A walk-through with diagrams

This appendix follows the data and the metadata through each way of sending, step by step. It starts
with a standard message and today's zero-copy send, then shows the persistent family's *put* in each
locality, setup and teardown, `CkChannel`, migration and two collective patterns. C.11 sums up the
costs in one table. The words origin, owner, region, piece, counter and target are those of 3.1;
Appendix D defines every term used here.

### C.0 How to read the diagrams

- Each diagram is a sequence diagram. Time runs downward.
- The columns are grouped by colour:
  - blue: the application. Only application calls and callbacks touch these columns;
  - grey: the runtime (Charm++ and Converse), on each side;
  - orange: what carries the data: the NIC and the network, shared memory, or the GPU's copy engine.
- A solid arrow is a call, a message or a data transfer. A dashed arrow is a return or a completion.
- An arrow from a column to itself is a step inside that runtime.
- Notes give header sizes and number the copies of user data.
- Messages have a sender and a receiver. The persistent family and `CkChannel` have an origin and an
  owner (3.1).
- A **scheduler entry** is one message that a PE's scheduler takes from one of its queues and
  handles. On reconverse an ordinary entry method costs its receiver two: the first takes the
  message from the PE's thread queue and puts it into `CsdSchedQueue` (`_skipCldHandler`), and the
  second delivers it (`_processHandler`), as 10.2 describes.
- Each diagram comes after the application code that drives it, and ends with a line that says
  which steps exist in code and which are proposed.

The header sizes were measured on the recharm-tip build (`reconverse-darwin-arm8`, a 64-bit build)
by a small program run on one PE, with `sizeof` and with `envelope::getTotalsize()` of messages
allocated as the generated code allocates them:
- the Converse header (`CmiMessageHeader`) is 24 bytes;
- the Charm++ envelope is 64 bytes, and starts with those 24.

Sizes of structures that this build does not contain (the Converse internals of reconverse main at
52d2abf, and `CkChannel`'s messages, which exist only in CUDA and HIP builds) were computed by
compiling copies of the structures. C.11 marks those.

### C.1 A standard message

The application code, a marshalled array parameter:

```c++
// .ci:  entry void recvFace(int n, double face[n]);
// Sender, every iteration:
neighbor.recvFace(n, faceBuf);                    // faceBuf: the sender's own array
// Receiver:
void Block::recvFace(int n, double* face) {       // face points into the message
  std::copy(face, face + n, ghost + faceOffset);  // the application's own copy
}
```

The sender and the receiver are on two hosts, and the message is below the eager limit:

```mermaid
sequenceDiagram
  box rgba(52,120,246,0.15) Application
    participant S as Sender object
  end
  box rgba(128,128,128,0.15) Runtime
    participant RS as Sender PE
  end
  box rgba(240,160,40,0.18) Network
    participant N as NIC and network
  end
  box rgba(128,128,128,0.15) Runtime
    participant RR as Receiver process
  end
  box rgba(52,120,246,0.15) Application
    participant R as Receiver object
  end
  S->>RS: neighbor.recvFace(n, faceBuf)
  Note over RS: generated code: CkAllocateMarshallMsg,<br/>PUP n, memcpy faceBuf into the message (copy 1)
  Note over RS: header 96 B: envelope 64 B (Converse header 24 B inside),<br/>CkMarshallMsg 16 B, n and the array's offset and length 16 B
  RS->>RS: CkArray::sendMsg, _skipCldEnqueue sets the handler _skipCldHandler
  RS->>N: CmiSyncSendAndFree, LCI sends from the message buffer
  RS-->>S: returns, faceBuf may be reused
  N-->>RS: local completion, the message is freed
  N->>RR: eager packet, taken by whichever PE polls the device
  Note over RR: LCI copies the packet into a CmiAlloc buffer (copy 2)
  RR->>RR: CommRemoteHandler: CmiPushPE onto the receiver PE's thread queue
  RR->>RR: scheduler entry 1: _skipCldHandler puts the message in CsdSchedQueue
  RR->>RR: scheduler entry 2: _processHandler, _processArrayEltMsg
  RR->>R: recvFace(n, face), face points into the message
  R-->>RR: returns, the runtime frees the message (nokeep)
```

- Below the eager limit (8 KiB today) the runtime copies the array twice: the sender's generated
  code copies it into the message, and the receiver's network layer copies the packet into a
  message buffer.
- Above the eager limit LCI's rendezvous lands the message in a fresh `CmiAlloc` buffer, without the
  second copy, at the cost of more network crossings (12.2).
- Within one process there is no network step. The message goes onto the receiving PE's thread
  queue, or straight into `CsdSchedQueue` on the same PE, and only copy 1 remains.
- The receiving method gets a pointer into the message. An application that keeps the data copies
  it once more, as `std::copy` does above.

Implemented: every step (recharm and reconverse main: ck.C `_skipCldEnqueue`, `_skipCldHandler`,
`_processHandler`; convcore.cpp `CmiSyncSendAndFreeNoPersistent`, `CommRemoteHandler`). Proposed:
delivery from the packet to a `nokeep` entry method, which removes copy 2 (12.2, open question 8).

### C.2 Today's zero-copy message (`nocopy`)

The Zero Copy Entry Method Send API is the existing call closest to *put*. The application code:

```c++
// .ci:  entry void recvFace(int n, nocopy double face[n]);
// Sender:
neighbor.recvFace(n, CkSendBuffer(faceBuf, sentCb));  // sentCb runs when faceBuf may be reused
// Receiver:
void Block::recvFace(int n, double* face) { /* ... */ }  // face: a buffer the runtime allocated
```

The sender and the receiver are on two hosts:

```mermaid
sequenceDiagram
  box rgba(52,120,246,0.15) Application
    participant S as Sender object
  end
  box rgba(128,128,128,0.15) Runtime
    participant RS as Sender PE
  end
  box rgba(240,160,40,0.18) Network
    participant N as NIC and network
  end
  box rgba(128,128,128,0.15) Runtime
    participant RR as Receiver process
  end
  box rgba(52,120,246,0.15) Application
    participant R as Receiver object
  end
  S->>RS: neighbor.recvFace(n, CkSendBuffer(faceBuf, sentCb))
  Note over RS: registerMem: faceBuf is registered with the NIC.<br/>Metadata message 240 B: envelope, n, and one CkNcpyBuffer<br/>(133 B packed: address, size, remote key, sentCb). No user data.
  RS->>N: metadata message
  RS-->>S: returns, faceBuf stays in use
  N->>RR: metadata message
  RR->>RR: scheduler entry 1: _skipCldHandler
  RR->>RR: scheduler entry 2: _processHandler finds a CMK_ZC_P2P_SEND_MSG
  RR->>RR: CkRdmaIssueRgets: CmiAlloc a new message with room for the array
  RR->>N: RDMA get from faceBuf into the new message
  N-->>RR: the get completes at poll time: CkRdmaDirectAckHandler
  RR->>N: acknowledgement: a deregistration message of 304 B to the sender PE
  RR->>RR: every array is in: CmiPushPE of the new message
  RR->>RR: scheduler entry 3: _processHandler
  RR->>R: recvFace(n, face)
  N->>RS: scheduler entry: remoteDeregHandler deregisters faceBuf
  RS->>RS: the callback goes through _ckcallbackgroup, one more scheduler entry
  RS->>S: sentCb: faceBuf may be reused
```

- A message costs three network operations: the metadata message, the receiver's get, and the
  acknowledgement back to the sender.
- Across hosts the runtime copies no user data: the get writes the array into the message that the
  entry method receives. Within one process the receiver copies it with `memcpy` (one copy) and
  sends the sender's callback without a deregistration message.
- The receiver pays three scheduler entries. The sender pays at least two more before `sentCb`
  runs: one for the acknowledgement, and one for the callback group's message.
- The sender learns that `faceBuf` is free only from the acknowledgement, a round trip after the
  send.

Implemented: every step (recharm: ck.C `_processHandler`; ckrdma.C `CkRdmaIssueRgets`,
`handleEntryMethodApiCompletion`, `CkRdmaEMAckHandler`; reconverse conv-rdma.cpp `CmiIssueRget`,
`CmiInvokeRemoteDeregAckHandler`). Proposed: an array below the eager limit is copied into the
message, with no get and no acknowledgement (12.1).

### C.3 `CkPut` within a process

The application code, a block that receives 6 ghost faces (3.3):

```c++
// Owner (a Block element), once:
CkRegion ghosts(ghostBuf, ghostBytes);
CkCounter halos(6, CkCallback(CkIndex_Block::halosDone(), thisProxy[thisIndex]));
for (int f = 0; f < 6; f++) {
  int piece = ghosts.addPiece(faceOffset[f], faceBytes);
  neighborProxy[f].takeTarget(ghosts.target(piece, halos, neighborProxy[f]));
}
// Origin (a neighbor), every iteration, with the target t that it kept:
CkPut(t, faceBuf, faceBytes);
// Owner, in halosDone(), after the last read of the ghost data:
halos.rearm(6);
```

The origin runs on another PE of the owner's process:

```mermaid
sequenceDiagram
  box rgba(52,120,246,0.15) Application
    participant O as Origin object
  end
  box rgba(128,128,128,0.15) Runtime
    participant RO as Origin PE
  end
  box rgba(240,160,40,0.18) Memory
    participant M as Memory of the process
  end
  box rgba(128,128,128,0.15) Runtime
    participant RW as Owner PE
  end
  box rgba(52,120,246,0.15) Application
    participant W as Owner object
  end
  O->>RO: CkPut(t, faceBuf, faceBytes)
  Note over RO: first use of this copy of t only:<br/>check the origin and attach (C.7)
  RO->>RO: CmiPut: check the region's generation and the counter's line
  RO->>M: memcpy faceBuf into the piece (copy 1)
  RO->>M: fetch_sub(1) on the counter word
  RO-->>O: returns, faceBuf may be reused
  Note over O,W: the other 5 origins do the same, in any order
  RO->>RW: the contribution that takes the word to 0: CmiPushPE of the counter's message
  Note over RO,RW: FireMsg, 36 B, allocated when the counter was created
  RW->>RW: scheduler entry: fireHandler starts the round
  RW->>RW: ckCounterFired builds the action's message (a 64 B system message)
  RW->>W: halosDone(), called within the same scheduler entry
  W->>RW: halos.rearm(6), after the last read of the round's data
```

- A *put* within a process is one `memcpy` and one atomic *decrement*. It sends no message.
- Only the contribution that completes the round sends anything: the counter's own message, which
  goes onto the owner PE's queue.
- The owner pays one scheduler entry per round, however many origins contributed.
- With the origin on the owner's own PE the steps are the same. The action still runs from the
  scheduler, never inside `CkPut` (5.3).

Implemented: the Converse steps, phase 2 (reconverse#343: conv-region.cpp `CmiPut`, `contribute`,
`fireHandler`). The Charm++ calls and the delivery of the action within the counter's scheduler
entry are milestone M1 of phase 4 (charm#4391: ckpersistent.C `CkTargetPath::put`,
`ckCounterFired`). Proposed: none.

### C.4 `CkPut` to a host peer

The code is that of C.3, except that the owner lets the runtime allocate the region, from its region
arena (3.2), so that host peers can copy into it:

```c++
CkRegion ghosts = CkRegion::alloc(ghostBytes);   // the ghost data is at ghosts.data()
```

The origin runs in another process on the owner's host, with `+ipc`:

```mermaid
sequenceDiagram
  box rgba(52,120,246,0.15) Application
    participant O as Origin object
  end
  box rgba(128,128,128,0.15) Runtime
    participant RO as Origin PE
  end
  box rgba(240,160,40,0.18) Shared memory
    participant SM as Region arena and counter area
  end
  box rgba(128,128,128,0.15) Runtime
    participant RW as Owner PE
  end
  box rgba(52,120,246,0.15) Application
    participant W as Owner object
  end
  O->>RO: CkPut(t, faceBuf, faceBytes)
  RO->>SM: memcpy into the piece, through this process's mapping of the arena (copy 1)
  RO->>SM: fetch_sub(1) on the counter word, in the owner's counter area
  RO-->>O: returns, faceBuf may be reused
  Note over RO,SM: the contribution that takes the word to 0 also does:
  RO->>SM: push the counter's index onto the owner PE's fired list
  RW->>SM: every scheduler loop, CmiSchedulerPollIpc reads the list's head
  SM-->>RW: one exchange takes the whole list
  RW->>RW: CmiPushPE of each listed counter's message
  RW->>RW: scheduler entry: fireHandler, ckCounterFired
  RW->>W: halosDone()
```

- The origin's own thread copies and *decrements*, through mappings made when its process
  *attached* (C.7).
- The origin cannot push the counter's message, which is a pointer of the owner's process. It
  pushes the counter's index onto a list in shared memory, and the owner PE takes the whole list
  once per scheduler loop (5.3).
- User memory given to `CkRegion(buf, bytes)` takes the same path through xpmem
  (`+ipcmode xpmem`). Without xpmem it goes through the NIC, as in C.5 (section 6).

Implemented: phase 3 (reconverse#351: conv-region.cpp `putSameHost`, `contributePeer`,
`CmiRegionTakeFired`; scheduler.cpp `CmiSchedulerPollIpc`). Charm++ layer: M1 (charm#4391).
Proposed: none.

### C.5 `CkPut` across hosts

The code is that of C.3. The origin runs on another host:

```mermaid
sequenceDiagram
  box rgba(52,120,246,0.15) Application
    participant O as Origin object
  end
  box rgba(128,128,128,0.15) Runtime
    participant RO as Origin PE
  end
  box rgba(240,160,40,0.18) Network
    participant N as NIC and network
  end
  box rgba(128,128,128,0.15) Runtime
    participant RW as Owner process
  end
  box rgba(52,120,246,0.15) Application
    participant W as Owner object
  end
  O->>RO: CkPut(t, faceBuf, faceBytes)
  RO->>N: issueRputSignal: RDMA write into the piece, with immediate data
  Note over RO,N: no header: the immediate data are the 16-bit signal<br/>(the counter's index) and the 15-bit rcomp
  RO-->>O: returns, faceBuf stays in use until the local completion
  N-->>RO: local completion: putLocalDone, which decrements a local counter if one was given
  N->>RW: remote completion, at poll time, on whichever PE of the process polls
  RW->>RW: counterSignalHandler: fetch_sub(1) on the counter word
  Note over RW: the contribution that takes the word to 0:<br/>CmiPushPE of the FireMsg onto the owner PE
  RW->>RW: scheduler entry on the owner PE: fireHandler, ckCounterFired
  RW->>W: halosDone()
```

- On InfiniBand the *put* is one network operation. The NIC places the data before it reports the
  completion that carries the signal (5.4).
- The *decrement* runs at poll time, on any PE of the owner's process. No copy of data runs at poll
  time; here the NIC wrote the data (W7).
- Up to LCI's buffer-copy size (about 8 KiB) LCI copies the source into one of its registered
  packets, and the source is free when `CkPut` returns. Larger sources are read in place.
- On Slingshot without native `fi_writedata`, LCI sends the signal as a zero-length message after
  the write's delivery completion: two network operations (5.4).
- There a *put* of at most `+put_message_max_bytes` (8044 bytes by default there) travels instead as
  one message, with a 72-byte header before the data. The owner PE's handler copies the data into
  the piece. That path copies the data three times (into the message, out of the eager packet, into
  the piece) and costs the owner PE one scheduler entry per contribution.

Implemented: phases 1 and 2 (reconverse#342 and #343: conv-region.cpp `putRemote`,
`counterSignalHandler`, `putDataHandler`); `CkPut` in M1 (charm#4391). Proposed: none for host
memory.

### C.6 Many puts, one action

One counter can take contributions from every locality in the same round (G2, 5.2). The application
code:

```c++
// Owner: one counter for three faces, each from an origin in a different place
CkCounter halos(3, CkCallback(CkIndex_Block::halosDone(), thisProxy[thisIndex]));
// Origins A (same process), B (host peer) and C (another host), each round:
CkPut(t, faceBuf, faceBytes);
```

```mermaid
sequenceDiagram
  box rgba(52,120,246,0.15) Application
    participant A as Origin A
    participant B as Origin B
    participant C as Origin C
  end
  box rgba(128,128,128,0.15) Runtime
    participant RO as Origin PEs
  end
  box rgba(240,160,40,0.18) Memory and network
    participant X as Memory, shared memory, NIC
  end
  box rgba(128,128,128,0.15) Runtime
    participant RW as Owner PE
  end
  box rgba(52,120,246,0.15) Application
    participant W as Owner object
  end
  A->>RO: CkPut, same process
  RO->>X: memcpy, then fetch_sub: the word goes from 3 to 2
  B->>RO: CkPut, host peer
  RO->>X: memcpy through the arena mapping, then fetch_sub: 2 to 1
  C->>RO: CkPut, another host
  RO->>X: RDMA write with signal
  X->>RW: the signal handler at poll time: fetch_sub, 1 to 0, the round fires
  RW->>RW: CmiPushPE of the FireMsg, one scheduler entry
  RW->>W: halosDone(): all three faces are in place
  W->>RW: halos.rearm(3)
```

- Any of the three may be last. Whichever takes the word to 0 queues the action: within the
  owner's process with `CmiPushPE`, from a host peer through the fired list (C.4).
- All three *decrements* are CPU atomic operations on one 32-bit word on the owner's host, so they
  combine in any order (5.2).
- The owner PE pays one scheduler entry for the round. Three messages would cost it six (C.1).

Implemented: phases 1-3 (reconverse#342, #343, #351); region_counter_mixed tests this mix on Anvil
and Delta (15). Charm++ layer: M1 (charm#4391). Proposed: none.

### C.7 Setup and teardown

#### C.7.1 Setup, and the first `CkPut`

The application code:

```c++
// Owner (a Block element), once:
CkRegion ghosts(ghostBuf, ghostBytes);
CkCounter halos(6, CkCallback(CkIndex_Block::halosDone(), thisProxy[thisIndex]));
int piece = ghosts.addPiece(faceOffset[f], faceBytes);
neighborProxy[f].takeTarget(ghosts.target(piece, halos, neighborProxy[f]));  // made for that object
// Origin:
void Block::takeTarget(CkTarget t) { myTarget = t; }      // keep it
// later, in an entry method of the same origin object:
CkPut(myTarget, faceBuf, faceBytes);                       // the first use attaches
```

The origin runs in another process:

```mermaid
sequenceDiagram
  box rgba(52,120,246,0.15) Application
    participant O as Origin object
  end
  box rgba(128,128,128,0.15) Runtime
    participant RO as Origin PE
  end
  box rgba(240,160,40,0.18) Network
    participant N as Network
  end
  box rgba(128,128,128,0.15) Runtime
    participant RW as Owner PE
  end
  box rgba(52,120,246,0.15) Application
    participant W as Owner object
  end
  W->>RW: CkRegion(ghostBuf, ghostBytes): CmiRegionCreate registers the memory with the NIC
  W->>RW: CkCounter(6, cb): CmiCounterCreate, a counter line and its FireMsg
  W->>RW: addPiece, then target(piece, halos, neighbor): CmiTargetMake
  RW->>RW: the owner records the origin object, for teardown and migration
  W->>RW: neighbor.takeTarget(t)
  RW->>N: an ordinary entry method message that carries the target
  Note over RW,N: CkTarget 368 B in memory, 356 B packed: a 256 B CmiTarget,<br/>the owner's and the origin's ids, and the region, piece and counter ids
  N->>RO: delivered as in C.1
  RO->>O: takeTarget(t): unpacking registers the copy with the origin object
  O->>RO: the first CkPut(myTarget, faceBuf, faceBytes)
  RO->>RO: CkTargetFirstUse: the running object must be the target's origin
  RO->>RO: CmiAttachTarget: keeps the remote key, maps the owner's memory on the same host
  RO->>N: registration (72 B, urgent), once per process and region
  RO->>N: the put itself, at once (C.3 to C.5)
  N->>RW: the registration is applied: that process's balance becomes 1
```

- Setup costs the target's message per origin object, and one registration per origin process and
  region (W2).
- The registration is one-way: the origin *puts* at once, and the registration and the *put* may
  arrive in either order (10.1).
- The first use sends the registration even when the origin is in the owner's process. Later *puts*
  send nothing.
- A copy of the target used by any object other than the one named in `target()` aborts (3.3, 11).

Implemented: target making, unpacking and first use in M1 (charm#4391: ckpersistent.C
`CkRegion::makeTarget`, `CkTargetUnpacked`, `CkTargetFirstUse`); `CmiAttachTarget` and the
registration in phases 2 and 3 (reconverse#343, #351). Proposed: none. `CkTarget` is 368 bytes in
memory and packs to 356, with the 256-byte `CmiTarget` of reconverse#361 (in charm's pin since #4406);
with the earlier 160-byte `CmiTarget` it was 272.

#### C.7.2 Teardown: `destroy(cb)`

The application code:

```c++
// Owner, once no origin will put again, after the last round's action has started:
ghosts.destroy(CkCallback(CkIndex_Block::ghostsFreed(), thisProxy[thisIndex]));
halos.destroy();
void Block::ghostsFreed() { delete[] ghostBuf; }    // not before
```

One origin object, in another process:

```mermaid
sequenceDiagram
  box rgba(128,128,128,0.15) Runtime
    participant RO as Origin PE
  end
  box rgba(240,160,40,0.18) Network
    participant N as Network
  end
  box rgba(128,128,128,0.15) Runtime
    participant RW as Owner PE
  end
  box rgba(52,120,246,0.15) Application
    participant W as Owner object
  end
  W->>RW: ghosts.destroy(cb)
  RW->>RW: regionStartDestroy: the region is being destroyed, with a token for this destroy
  RW->>N: detach, to each origin object that a target was made for
  Note over RW,N: expedited, to the object's control entry method:<br/>a 72 B control header and 40 B per target
  N->>RO: the location manager delivers it wherever the origin object is
  RO->>RO: handleDetach: ends its entries for these targets, takes their transfer counts
  RO->>RO: CmiDetachTargets(handles, done): waits for its transfers to complete locally
  RO->>N: Converse detach notice (88 B, urgent) when its process's last attachment to the region goes
  N->>RW: the notice is applied: that process's balance returns to 0
  RW->>N: Converse detach reply (32 B), because a done callback waits
  N->>RO: done runs on the origin PE
  RO->>N: reply to the owner (72 B and 64 B per target, urgent): transfers issued
  N->>RW: handleReply: every origin object has answered
  RW->>RW: CmiRegionDestroy, CmiCounterDestroy: wait until every contribution the notices report has landed
  RW->>RW: deregister the memory, free the region slot and the counter index
  RW->>W: ghostsFreed(): the application may free ghostBuf
```

- Teardown costs one detach and one reply per origin object, and a Converse notice and reply per
  origin process (10.2).
- The owner waits for counts, not for an order of messages. A notice may arrive before its
  registration, or before the last signal that it counts (10.1, 10.2).
- `halos.destroy()` completes after the region's destroy, because origins attached to the region
  can still *decrement* the counter until then.
- `ghostsFreed` runs once no transfer can land in `ghostBuf`; only then may the application free it.

Implemented: milestone M1 (charm#4391: ckpersistent.C `regionStartDestroy`, `sendDetaches`,
`handleDetach`, `detachDone`, `handleReply`), on the Converse destroy of phases 2-3
(conv-region-attach.cpp `CmiDetachTargets`; conv-region.cpp `applyAttach`, `tryCompleteRegion`).
Since M2a the owner also waits until the counts in the origin objects' replies
have landed, and a counter's destroy until the transfers that named it in `.local` have completed
(`CmiCounterLanded`, `CmiRegionLandedUncounted`, from reconverse#361; ckpersistent.C `regionDetached`,
`counterDetached`, `landWaitPoll`).

### C.8 `CkChannel` and its modes

A `CkChannel` is one device buffer of an owner, written by one origin, with a release credit (4.9,
pattern 3). It merged in #4312 for device memory, with a transport of its own until phase 6 (13).
Its code calls the origin the sender. The application code (manual, "GPU Channels"):

```c++
// Owner (the receiving element), once:
recv_ch = CkChannel(d_recv, bytes, CkMem::Device, dev,
                    CkCallback(CkIndex_Block::arrived(nullptr), thisProxy[thisIndex]));
thisProxy[peer].takeChannel(recv_ch);
// Origin: void Block::takeChannel(CkChannel ch) { send_ch = ch; }
// Origin, every iteration:
CkPut(send_ch, d_send, bytes, CkPutOpts().stream(stream).tag(iter));
// Owner:
void Block::arrived(CkDataMsg* m) {
  const CkChannelEvent* e = recv_ch.event(m);
  delete m;
  if (e == nullptr) return;          // an event the runtime handled itself
  // ... the kernels that read d_recv; once they have completed:
  recv_ch.release();
}
```

#### C.8.1 Within a process

```mermaid
sequenceDiagram
  box rgba(52,120,246,0.15) Application
    participant O as Origin object
  end
  box rgba(128,128,128,0.15) Runtime
    participant RO as Origin PE
  end
  box rgba(240,160,40,0.18) GPU
    participant G as GPU copy engine
  end
  box rgba(128,128,128,0.15) Runtime
    participant RW as Owner PE
  end
  box rgba(52,120,246,0.15) Application
    participant W as Owner object
  end
  O->>RO: CkPut(send_ch, d_send, bytes, opts)
  RO->>RO: a credit is held: issue() numbers the put and adds it to this PE's batch
  RO-->>O: returns
  O-->>RO: the entry method returns: CkCallstackPop flushes the batch
  RO->>G: one cudaMemcpyBatchAsync on the producing stream (copy 1, device to device)
  G-->>RO: HAPI reports that the stream's work completed
  RO->>O: the done callback, if given: d_send may be reused
  RO->>RW: DATA note to arrived: a CkDataMsg of 160 B (a 72 B CkChannelEvent)
  RW->>W: arrived(m): event(m) returns the put's description
  W->>RW: release(), once the kernels that read d_recv have completed
  RW->>RO: credit message (64 B)
  RO->>RO: onCredit: the next put may go
```

- The copy runs on the producing stream, so the PE never waits for the GPU (8.1).
- The *puts* a PE makes on one stream within one entry method share one batched copy and one
  completion (A.4.6).
- Each round costs a note to the owner and a credit back to the origin, both messages within the
  process.

Implemented: #4312 (ckdevicechannel.C `CkChannel::put`, `issue`, `deviceChannelBatchFlush`,
`deviceChannelBatchDoneFn`, `release`, `onCredit`). Proposed: phase 6 rebuilds `CkChannel` on a
device region, a counter and a release credit (13).

#### C.8.2 Same host

```mermaid
sequenceDiagram
  box rgba(52,120,246,0.15) Application
    participant O as Origin object
  end
  box rgba(128,128,128,0.15) Runtime
    participant RO as Origin PE
  end
  box rgba(240,160,40,0.18) GPU and shared memory
    participant G as GPU copy engine
    participant SM as Shared segment of the host
  end
  box rgba(128,128,128,0.15) Runtime
    participant RW as Owner PE
  end
  box rgba(52,120,246,0.15) Application
    participant W as Owner object
  end
  O->>RO: CkPut(send_ch, d_send, bytes, opts)
  RO->>SM: with no credit held, reads its credit slot
  O-->>RO: the entry method returns, the batch is flushed
  RO->>G: batched copy into d_recv through the CUDA IPC mapping (copy 1)
  G-->>RO: HAPI completion
  RO->>SM: the arrival note goes into the owner PE's note ring, not a message
  RW->>SM: every scheduler loop, deviceChannelShmPoll takes the note
  RW->>W: arrived(m), a CkDataMsg built on the owner PE
  W->>RW: release()
  RW->>SM: the credit slot's count plus 1, not a message
  RO->>SM: its next put, or its PE's poll, reads the slot
```

- Neither the note nor the credit is a message. Both are words in one shared-memory segment per host
  (A.4.7).
- The origin's process opens the IPC mapping of the owner's buffer once and shares it among its
  copies of the channel (8.1).

Implemented: #4312 (ckdevicechannel.C `deviceChannelShmNoteFn`, `deviceChannelShmPoll`, `release`,
`pollShmCredit`). Proposed: as in C.8.1.

#### C.8.3 Across hosts

```mermaid
sequenceDiagram
  box rgba(52,120,246,0.15) Application
    participant O as Origin object
  end
  box rgba(128,128,128,0.15) Runtime
    participant RO as Origin PE
  end
  box rgba(240,160,40,0.18) GPU and network
    participant G as Producing stream
    participant N as NIC and network
  end
  box rgba(128,128,128,0.15) Runtime
    participant RW as Owner PE
  end
  box rgba(52,120,246,0.15) Application
    participant W as Owner object
  end
  O->>RO: CkPut(send_ch, d_send, bytes, opts)
  RO->>RO: issue(): opens and registers d_send once per buffer, builds the ANNOUNCE
  RO-->>O: returns, d_send stays in use
  G-->>RO: the producing stream reaches the announce
  RO->>N: ANNOUNCE to the owner element's control entry method
  Note over RO,N: a CkDataMsg: the 72 B event and the source's<br/>endpoint, about 350 B in all
  N->>RW: onAnnounce: the read starts when d_recv is free and the put is next in order
  RW->>N: RDMA get from d_send into d_recv
  N-->>RW: the get completes: onPulled
  RW->>N: DONE (48 B) to the origin PE
  RW->>W: DATA note to arrived
  N->>RO: DONE: onDone
  RO->>O: the done callback: d_send may be reused
  W->>RW: release()
  RW->>N: credit (64 B)
  N->>RO: onCredit drops it: in this mode the owner reads when it is ready
```

- Across hosts the owner reads, rather than the origin writing, because reads into device memory
  measured faster on Delta (8.2, A.4.1).
- A round costs an announce, a read, and a DONE back to the origin. The release still sends a
  credit, which the origin drops in this mode.
- The origin needs no credit to *put*: the owner queues the announces, and reads them in the order
  of the *puts* when its buffer is free.

Implemented: #4312 (ckdevicechannel.C `issue`, `CkDeviceChannelControl`, `onAnnounce`, `startPull`,
`chanRead`, `onPulled`, `onDone`, `onCredit`). Proposed: a write with a signal across hosts, beside
the read, in phase 6 (8.2).

#### C.8.4 A staged put while the owner migrates

The origin *puts* while the owner's element is migrating (C.9.1 shows the protocol around it):

```mermaid
sequenceDiagram
  box rgba(52,120,246,0.15) Application
    participant O as Origin object
  end
  box rgba(128,128,128,0.15) Runtime
    participant RO as Origin PE
  end
  box rgba(240,160,40,0.18) GPU and network
    participant G as Producing stream
    participant N as NIC and network
  end
  box rgba(128,128,128,0.15) Runtime
    participant RW as Owner, new PE
  end
  box rgba(52,120,246,0.15) Application
    participant W as Owner object
  end
  O->>RO: CkPut while the channel is closed
  RO->>G: CkDeviceMalloc a staging buffer, copy d_send into it on the stream (copy 1)
  G-->>RO: the copy has read d_send
  RO->>O: the done callback: d_send may be reused now
  RO->>N: ANNOUNCE of the staging buffer, an element message
  N->>RW: the location manager forwards it to the owner's new PE
  Note over RW: kept until reopen(d_recv) on the new PE,<br/>then read in the order of the puts
  RW->>N: a registration request to the origin's process, when the read needs RDMA
  N->>RO: the staging buffer is registered, and the reply goes back
  RW->>N: RDMA get into the new d_recv
  N-->>RW: the get completes
  RW->>N: DONE
  N->>RO: DONE: the staging buffer is freed, onStagedDone takes back one credit
  RW->>W: DATA note to arrived
```

- A staged *put* waits for no credit. Its source is free as soon as the copy into the staging buffer
  has read it (4.9, pattern 3).
- The origin element does not migrate until the DONE frees the staging buffer.
- The read takes the owner's buffer as a direct *put* would. The origin takes back a credit at the
  DONE, and the owner's next release returns it, so the balance stays one buffer.

Implemented: #4312 (ckdevicechannel.C `issueStaged`, `device_channel_done_bridge`, `onStagedDone`)
and #4373 (a staged put is registered only when its reader needs RDMA). Proposed: phase 6 keeps
`CkChannel`'s migration at any time when it rebuilds the channel on the family (13).

### C.9 Migration

#### C.9.1 `CkChannel`: the owner migrates

The owner's application calls one thing, `reopen`, in its `pup`:

```c++
void Block::pup(PUP::er& p) {
  // ... pup the device state, including what d_recv holds ...
  p | recv_ch;
  p | send_ch;
  if (p.isUnpacking()) recv_ch.reopen(d_recv);
}
```

```mermaid
sequenceDiagram
  box rgba(52,120,246,0.15) Application
    participant O as Origin object
  end
  box rgba(128,128,128,0.15) Runtime
    participant RO as Origin PE
  end
  box rgba(240,160,40,0.18) Network
    participant N as Network
  end
  box rgba(128,128,128,0.15) Runtime
    participant RA as Owner, old PE
    participant RB as Owner, new PE
  end
  box rgba(52,120,246,0.15) Application
    participant W as Owner object
  end
  RA->>RA: the balancer migrates the owner: CkLocMgr::emigrate
  RA->>RA: closingForMigration: the element is held in place
  RA->>N: closing (64 B), with its epoch
  N->>RO: onClosing: the copy is no longer resolved
  RO->>N: close ack (64 B) once none of its puts is in flight, naming the last put written
  N->>RA: onCloseAck: the hold returns to 0, emigrate runs again
  RA->>RA: packForMigration: the export closes, the channel is packed with the element
  RA->>RB: the element, with its channel
  RB->>W: the element's pup, unpacking
  W->>RB: recv_ch.reopen(d_recv): a new endpoint, generation plus 1
  O->>RO: CkPut: the copy is closed, so the put is staged (C.8.4)
  RO->>N: resolve, an element message to the owner's control entry method
  N->>RB: forwarded by the location manager
  RB->>N: resolution (96 B and the new endpoint, about 110 B), epoch plus 1
  N->>RO: onResolved: the credit is reconciled by sequence numbers
  RO->>RO: puts go directly once the staged ones have been read
```

- The protocol's messages per channel are the closing, its acknowledgement, the resolve and the
  resolution (C.11).
- Each names an epoch or a sequence number, so no step depends on the order in which two messages
  arrive (A.4.4).
- The closing, the acknowledgement, the resolution, the credit and the DONE are urgent Converse
  messages since #4393, ahead of the entry methods already queued (10.2).

Implemented: #4312 (ckdevicechannel.C `closingForMigration`, `onClosing`, `sendCloseAck`,
`onCloseAck`, `packForMigration`, `reopen`, `requestResolve`, `replyResolve`, `onResolved`).
Since M2a (charm#4437) `ckDeviceChannelControl` is `[expedited]`, `CkChannel` sends the resolve and
the staged announces to it with `CK_MSG_EXPEDITED`, and the envelope keeps the option when the
location manager forwards them (OQ14).

#### C.9.2 Regions: the owner migrates at a load-balancing step

The application code, one call per region (10.3, step 3), and a load-balancing step joined with a
blocking `AtSync`:

```c++
void Block::pup(PUP::er& p) {
  // ... pup ghostBuf's contents and the other members ...
  p | ghosts;
  p | halos;
  if (p.isUnpacking()) ghosts.reopen(ghostBuf);
}
// Each iteration that balances: AtSync(); the next puts go out in ResumeFromSync() (recommended),
// or before AtSync() for overlap, in which case the owner's migration waits for them.
```

```mermaid
sequenceDiagram
  box rgba(52,120,246,0.15) Application
    participant O as Origin object
  end
  box rgba(128,128,128,0.15) Runtime
    participant RO as Origin PE
  end
  box rgba(240,160,40,0.18) Network
    participant N as Network
  end
  box rgba(128,128,128,0.15) Runtime
    participant RA as Owner, old PE
    participant RB as Owner, new PE
  end
  box rgba(52,120,246,0.15) Application
    participant W as Owner object
  end
  O->>RO: AtSync(): no target use until ResumeFromSync, its puts may be in flight
  W->>RA: AtSync()
  RA->>RA: the balancer orders the owner's migration
  RA->>RA: checks (no destroy in progress, or abort), holds for its own work in progress
  RA->>N: count request, to each origin object
  N->>RO: the origin answers once its transfers through these targets have completed
  RO->>N: count reply: transfers issued per target
  N->>RA: the hold is released once as many have landed
  RA->>RA: CmiRegionDestroy of the old region, then CmiCounterMove writes the counter's state
  RA->>RB: the element, its ghost data (unless dead and skipped) and the counter's state
  RB->>W: the element's pup, unpacking
  W->>RB: p | halos: the runtime makes the counter with CmiCounterCreateFrom
  W->>RB: ghosts.reopen(ghostBuf): a new Converse region on the buffer
  RB->>N: access update with the new CmiTarget, to each origin object
  N->>RO: the origin detaches its old handle and takes the new access
  RO->>N: Converse detach notice for the old region, once its process's last handle goes
  RO->>N: acknowledgement (urgent, to the owner's new PE)
  N->>RB: every origin has acknowledged: the arrival is reported to the balancer
  RB->>RB: the load-balancing step resumes on every PE together (Q34)
  RB->>W: ResumeFromSync()
  RO->>O: ResumeFromSync(): the next CkPut attaches again and puts directly
```

- Work in progress delays the owner's migration until it completes: its own, and, through the count
  request, the transfers its origins issued before their `AtSync` (10.3). A round partly filled
  travels with the owner. No transfer is staged.
- The resume waits for every origin's acknowledgement, so no origin uses its target before it has the
  new access (10.3, step 5). A group or chare origin, which does not call `AtSync`, checks
  `t.ready()` or waits with `t.whenReady(cb)`.
- An owner's migration costs four messages per origin object: the count request and reply, and the
  access update and its acknowledgement (10.3, Cost).

Implemented: M2a (charm#4437: ckpersistent.C `CkPersistentBeforeMigrate`, `CkPersistentPack`,
`packOwner`, `sendUpdates`, `handleUpdate`, `CkPersistentArrived`; cklocation.C
`CkLocMgr::migratesAtSyncStep`, `CkLocRec::reportHeldArrival`), on reconverse#361 (`CmiCounterMove`,
`CmiCounterCreateFrom`, `CmiCounterActionPending`). The holds, the count request and `ready()`:
charm#4448.

#### C.9.3 Regions: an origin migrates at a load-balancing step

The origin's application does nothing for its targets: they travel in its `pup`, like any member.

```c++
void Block::pup(PUP::er& p) {
  p | myTarget;          // the target; the runtime carries its record (state, counts) itself
  // ... the other members ...
}
```

```mermaid
sequenceDiagram
  box rgba(52,120,246,0.15) Application
    participant O as Origin object
  end
  box rgba(128,128,128,0.15) Runtime
    participant RA as Origin, old PE
    participant RB as Origin, new PE
  end
  box rgba(240,160,40,0.18) Network
    participant N as Network
  end
  box rgba(128,128,128,0.15) Runtime
    participant RW as Owner PE
  end
  O->>RA: AtSync(), its puts may still be in flight
  RA->>RA: the balancer orders the origin's migration
  RA->>RA: CmiAttachmentInFlight over its attachments, and detach callbacks pending: hold until 0
  RA->>RA: detach its attachments, with no callback
  RA->>N: Converse detach notice, once its process's last attachment to the region goes
  RA->>RB: the object, with its records of its targets (state, counts)
  RB->>O: ResumeFromSync()
  O->>RB: the first CkPut on the new PE attaches again
  RB->>N: a registration from the new process, and the put
  N->>RW: the notice and the registration, in either order
```

- An origin with a transfer in flight is held until the transfer completes, since the pack frees its
  source (10.3).
- The counts it reports in a later reply cover the transfers it made from the process it left (10.2,
  step 2).

Implemented: M2a (ckpersistent.C `CkPersistentPack`, `heldBy`, `CkPersistentPupElement`), on
`CmiAttachmentInFlight` (reconverse#361); the hold in place of an abort: charm#4448.

### C.10 Collective patterns

#### C.10.1 A halo exchange with a reduction per round

Readiness pattern 1 (4.9): no block starts round i+1 before the reduction of round i completes. The
application code:

```c++
// Every block, at the start of round i:
for (int f = 0; f < 6; f++) CkPut(t[f], face[f], faceBytes);   // its faces to its neighbors
// halosDone(), the counter's action:
compute();                                    // the last read of the ghost data
halos.rearm(6);                               // re-arm where you contribute (4.9)
contribute(sizeof(double), &resid, CkReduction::max_double,
           CkCallback(CkReductionTarget(Block, nextRound), thisProxy));
```

One block as the owner, and its 6 neighbors as origins:

```mermaid
sequenceDiagram
  box rgba(52,120,246,0.15) Application
    participant O as 6 neighbors, origins
  end
  box rgba(128,128,128,0.15) Runtime
    participant RO as Neighbors' PEs
  end
  box rgba(240,160,40,0.18) Network
    participant N as Memory and network
  end
  box rgba(128,128,128,0.15) Runtime
    participant RW as Block's PE
  end
  box rgba(52,120,246,0.15) Application
    participant W as Block, owner
  end
  O->>RO: CkPut(t[f], face[f], faceBytes), from each neighbor
  RO->>N: 6 puts, in any locality (C.3 to C.5)
  N->>RW: the 6th contribution fires the round
  RW->>W: halosDone()
  W->>RW: halos.rearm(6), then contribute(resid)
  RW->>N: the reduction's messages, up the spanning tree to its root
  N->>RO: once the reduction completes, its broadcast of nextRound reaches every block
  RO->>O: nextRound(): the neighbors may put round i+1 now
```

- Each block contributes only after its last read of round i's data, and no neighbor *puts* round
  i+1 before the reduction completes. So one ghost buffer is enough (4.9, pattern 1).
- The *puts* add no message to the round. The reduction's messages are those the code sends anyway.
- `contribute(); compute();` in the other order would let a neighbor's next *put* land while
  `compute()` still reads.

Implemented: the *puts* and the counter as in C.3-C.6; reductions as today. Proposed: none.

#### C.10.2 A gather of many origins into one region

The application code:

```c++
// Owner (a singleton chare Root), once: one piece per origin, one counter of P
CkRegion all = CkRegion::alloc(P * bytes);
CkCounter got(P, CkCallback(CkIndex_Root::allArrived(), thisProxy));
for (int i = 0; i < P; i++)
  workers[i].takeTarget(all.target(all.addPiece(i * bytes, bytes), got, workers[i]));
// Worker i, each round:
CkPut(t, myPart, bytes);
```

```mermaid
sequenceDiagram
  box rgba(52,120,246,0.15) Application
    participant O as P workers, origins
  end
  box rgba(128,128,128,0.15) Runtime
    participant RO as Workers' PEs
  end
  box rgba(240,160,40,0.18) Network
    participant N as Memory and network
  end
  box rgba(128,128,128,0.15) Runtime
    participant RW as Root's PE
  end
  box rgba(52,120,246,0.15) Application
    participant W as Root, owner
  end
  O->>RO: worker 1: CkPut(t, myPart, bytes)
  RO->>N: put into piece 0
  O->>RO: worker 2: CkPut
  RO->>N: put into piece 1
  Note over O,N: up to worker P, in any order
  O->>RO: worker P: CkPut
  RO->>N: put into piece P-1
  N->>RW: the P-th contribution fires the round
  RW->>W: allArrived(): every piece is in all.data()
  W->>RW: got.rearm(P)
```

- The owner pays one scheduler entry for the whole gather. P messages would cost it 2P (C.1).
- The counter is a signed 32-bit word, so P may be the number of PEs of a large job (5.1).
- Setup sends P targets and receives one registration per origin process. A destroy sends P
  detaches and receives P replies (C.7).
- NAMD's PME transposes are this pattern, with one gather per pencil (12.3, phase 8).

Implemented: as C.3-C.6. Proposed: none.

### C.11 Summary

Per transfer, unless the row says otherwise. Sizes are measured, except those marked "c" (computed
from copies of the structures; C.0). "Entries at the receiver" counts scheduler entries on the
receiving or owner PE.

| path | control messages | network data operations | header or metadata bytes | copies of user data | entries at the receiver | acknowledgements |
|---|---|---|---|---|---|---|
| message, across hosts, up to the eager limit (C.1) | none | 1 active message | 96 B in the message (envelope 64 B, Converse header 24 B inside it) | 2 | 2 | none |
| message, across hosts, above the eager limit | none | 1 rendezvous (3 crossings, 12.2) | 96 B | 1 | 2 | none |
| message, another PE of the process | none | none | 96 B | 1 | 2 (1 on the same PE) | none |
| `nocopy`, across hosts (C.2) | the metadata message, the acknowledgement | 1 RDMA get | 240 B and 304 B | 0 | 3, and at least 2 at the sender | 1 |
| `nocopy`, within a process | the metadata message, the callback | none | 240 B | 1 | 2 | the callback |
| `CkPut`, within a process (C.3) | none | none | none; the 36 B FireMsg (c) once per round, allocated with the counter | 1 | 1 per round | none |
| `CkPut`, host peer through shared memory (C.4) | none | none | none; the counter's index on the fired list once per round | 1 | 1 per round | none |
| `CkPut`, across hosts, put with signal (C.5) | none | 1 (2 on cxi without native `fi_writedata`) | 16-bit signal and 15-bit rcomp, in the immediate data | 0 (1 up to LCI's buffer-copy size) | 1 per round | none |
| `CkPut`, across hosts, as a message (at most `+put_message_max_bytes`) | none | 1 active message | 72 B (c) | 3 | 1 per contribution, 1 per round | none |
| `CkSignal`, across hosts | none | 1 active message, no data | 36 B (c) | none | 1 per round | none |
| setup, per origin object (C.7.1) | the target's message; a registration per origin process and region | none | `CkTarget` 368 B in memory, 356 B packed; registration 72 B (c) | none | 2 for the target's message at the origin, 1 for the registration at the owner | none |
| `destroy(cb)`, per origin object (C.7.2) | detach, reply; per origin process a Converse notice and reply | none | detach 72 B and 40 B per target; reply 72 B and 64 B per target; notice 88 B (c); Converse reply 32 B (c) | none | 1 for each message | the replies |
| `CkChannel`, within a process (C.8.1) | DATA note, credit | 1 batched device copy | 160 B, 64 B (c) | 1 | 2 (1 on the same PE) | the credit |
| `CkChannel`, same host (C.8.2) | none: the note and the credit are shared-memory words | 1 copy through the IPC mapping | a ring slot: the 72 B event and the 64 B callback (c) | 1 | 1 | the credit word |
| `CkChannel`, across hosts (C.8.3) | ANNOUNCE, DONE, credit (dropped) | 1 RDMA get | about 350 B, 48 B, 64 B (c) | 0 | 3 | DONE, credit |
| `CkChannel`, staged put (C.8.4) | ANNOUNCE, DONE; a registration request and reply when read with RDMA | 1 RDMA get or copy | about 270 B, 48 B (c) | 1 (into the staging buffer) | 3 | DONE |
| `CkChannel`, owner migration, per channel (C.9.1) | closing, close ack, resolve, resolution | none | 64 B, 64 B, 160 B, about 210 B (c) | none | 1 to 2 each | the close ack |
| regions, owner migration at a load-balancing step, per origin object (C.9.2) | count request and reply, access update, acknowledgement; per origin process a notice and a new registration | none | not measured | none (an alloc region's live contents: 1 at the old PE besides the pack) | 1 each | the acknowledgement |

**No negative acknowledgement.** Eric's review names a "nak". None of these protocols has one: no
message tells an origin that a transfer was refused and must be sent again. A transfer is never
refused and retried. What happens instead:
- A *put* through a target whose region or counter has been destroyed aborts the program, in every
  build. Within the owner's process, and from a host peer, the check runs before the copy; from
  another host it runs where the transfer lands. Two cases escape the checks: a destroy that
  completes during a copy within the host, and a put with signal whose counter index has been used
  again, which *decrements* the new counter. The destroy rules of 10.2 exclude both (conv-region.h,
  "Checks"; `CmiCounterMove`).
- In M1, a `CkPut` through a target whose owner has destroyed the region aborts at the origin, from
  the origin object's record of the target.
- An origin makes no *put* through a target whose owner is migrating, by the rule of 10.3; a group or
  chare origin learns it from `t.ready()`. In `CkChannel` such a *put* is staged, not refused (C.8.4).
- A registration that reaches an owner after the region's destroy is answered with a detach
  request, which ends that process's attachment. A detach notice for a destroyed object is dropped,
  and answered with a detach reply if a callback waits for it (10.1).
- `CkChannel` answers a resolve that arrives after its destroy with a closing marked "destroyed,
  no acknowledgement"; the origin's next *put* then aborts. An announce that arrives after the
  destroy is answered with a DONE, which hands the source back unread.

The detach request and the "destroyed" closing are the nearest things to a negative
acknowledgement. Neither asks the origin to send again.

---------------------------------------------------------------------------------------------------

## Appendix D. Glossary

The terms this document uses in a special sense, with the section that defines each. Operations are
in italics, as in the text. Where the code and the text differ, the entry follows the code and says
so.

- **access update**: the message the owner sends each origin object after its migration, with the
  new epoch and `CmiTarget`s. The origin detaches its old handle, *attaches* again at its next use, and
  acknowledges; the resume of the load-balancing step waits for every acknowledgement (10.3, steps
  4-5).
- **action**: what a counter runs on the owner PE when a round *fires*: a Converse handler, a C
  function, or none. In Charm++ it is a `CkCallback`. An entry method of an object on the owner's
  PE runs within the counter's scheduler entry, unless the counter has a priority (3.2, 3.3, 5.3).
- **ANNOUNCE**: `CkChannel`'s event that tells the owner that a *put*'s source is ready to be read,
  with the source's endpoint. The owner reads it and answers with a DONE (8.2, A.1;
  ckdevicechannel.C `issue`, `issueStaged`).
- **announce-then-read**: the cross-host form of a *put* in which the origin announces, the owner
  reads, and a release goes back to the origin. `CkChannel` uses it across hosts at every size, with a
  DONE in place of the release (8.2, C.8.3).
- **attach**: the first use of a target in a process. It records the remote key, maps the owner's
  memory when the owner is on the same host, and sends one registration per process and region. In
  Charm++ the first `CkPut`, `CkGet` or `CkSignal` of each copy of a target does it; in Converse,
  `CmiAttachTarget` (3.1, 3.3, 10.1).
- **attachment**: an origin process's prepared access to a region and a counter: remote keys,
  mappings, and its registration with the owner. Converse returns one `CmiAttachment` handle per
  target; the handles of one region in one process share one registration (3.1, 3.2).
- **automatic re-arm**: a counter created with `CMI_COUNTER_AUTO_REARM` (`CkCounter::AutoRearm`)
  *re-arms* itself with the same N just before its action runs. It is safe only when the action is
  the last use of the data and no origin can *put* the next round first (4.2).
- **boomerang array**: the `Boomarray` class, which lends an array to an entry method that may change
  it and passes it back. It no longer compiles; 12.4 proposes rebuilding the idea from `nocopy` and
  *put* (12.4, open question 10).
- **closing**: `CkChannel`'s message from the owner to its origin before the owner migrates or is
  destroyed. The origin acknowledges it once none of its *puts* is in flight (10.3, A.1).
- **dead contents**: a region's contents that no later reader needs: every target of the region names
  a counter, and each counter has been *re-armed* with nothing landed since. With
  `CkRegion::SkipDeadContents` an owner's migration leaves them out (10.3, "Dead contents").
- **count request**: the message an owner that the balancer migrates sends each of its origin objects;
  the reply gives the transfers the origin has issued through each target, and the owner migrates once
  as many have landed (the owner's count check, 10.3).
- **contribution**: one *put* or *signal* counted toward a counter. Its weight is 1; a batch of k
  same-host device *puts* has weight k (4.2).
- **counter**: an atomic count of the contributions still expected in a round, with an action and a
  *re-arm* mode, owned by one PE (3.1, 5).
- **counter area**: the shared-memory object that holds a process's counter table and each PE's
  fired list. Host peers map it when they first *attach* to a target of that process (5.1). Its name
  is `/cmi<pid>n<node>c`.
- **counter table**: a process's table of counters, one 64-byte line each, with a slice of up to
  65,536 counters per PE (5.1).
- **credit**: see release credit.
- ***decrement***: a contribution's atomic `fetch_sub` on the counter word (4.2, 5.2).
- **destination**: the buffer that data are written into: the owner's piece for a *put*, the
  origin's buffer for a *get* (3.1).
- **destroy**: `r.destroy(cb)` and `c.destroy(cb)`, the owner's teardown. The runtime *detaches*
  every origin object, waits until every transfer they report has landed, and then runs `cb` (10.2).
- ***detach***: the end of an attachment. Converse sends one detach notice per process and region,
  when the process's last attachment to the region goes. In Charm++ the owner's destroy sends each
  origin object a detach (3.1, 10.2).
- **detach notice**: the Converse message that an origin process sends the owner when it *detaches*,
  with the number of contributions it made per counter (10.1, 10.2, step 3).
- **detach request**: the owner's Converse message asking an origin process to *detach*: sent by a
  destroy with `CMI_DESTROY_DETACH_ALL`, and in answer to a registration for a destroyed region (3.2,
  10.1).
- **direct API**: the Zero Copy Direct API, `CkNcpyBuffer` get and put between handles the program
  exchanges itself; kept for objects that do not migrate while a handle is outstanding (13).
- **DONE**: `CkChannel`'s message from the owner to the origin saying that the owner has read an
  announced or staged *put*, so its source or staging buffer is free (A.1, A.4.8;
  ckdevicechannel.C `onPulled`).
- **eager limit**: the largest message the network layer sends without a rendezvous: LCI's packet
  size less its header, about 8 KiB today (12.2).
- **epoch**: a number that orders the messages of a protocol, so that no step depends on the order
  in which messages arrive. `CkChannel` numbers each resolution, and its credits and closings carry
  that number; phase 4 numbers an owner's migrations, and targets and access updates carry the
  owner's epoch (10.3, step 4).
- ***fire***: the contribution that takes the counter word to 0 *fires* the round: it queues the
  counter's message on the owner PE. A round *fires* exactly once (4.2, 5.3).
- **fired list**: a lock-free stack per owner PE in the counter area. A host peer that *fires* a
  counter pushes the counter's index onto it, and the owner PE takes the whole list once per
  scheduler loop (5.3).
- **generation**: a number that changes when a counter index or a region slot is used again, so
  that a stale target is detected. `CkChannel` increments its own generation at each `reopen` (5.1,
  10.1, 10.3).
- ***get***: `CkGet` or `CmiGet`: reads the target's piece into the origin's destination. The
  target's counter is not touched (4.7).
- **host peer**: a process on the same host as the owner. With `+ipc` it copies and *decrements*
  through shared memory (3.2, 5.2 case b, 6).
- **incarnation**: in the code of milestones M1 and M2a, an owner record's number, unique in the job, carried
  in every target key so that an owner set up again never matches the targets of an earlier one
  (ckpersistent.h `CkObjId::inc`). The design text does not use the word.
- **landed**: a contribution has landed when its data are in the owner's memory and it has reached
  the counter. A counter's landed count is the sum of N over the rounds armed, minus the word (10.2,
  step 3).
- **layout**: a strided description of an origin's own memory, the source of a *put* or the
  destination of a *get*: a block size, and a count and a stride for each of up to three levels. Pieces
  are contiguous (7.1, Q84).
- **local counter**: a counter of the origin, given with `CkPutOpts().local(&c)`, that is
  *decremented* when the source may be used again (4.5).
- **message family**: today's entry-method invocation: marshalled parameters, messages, and the
  zero-copy entry-method APIs (3, 12).
- **load-balancing step**: the interval from an element's `AtSync()` call to the `ResumeFromSync()`
  that the runtime calls on it. An element that owns live regions or counters, or holds attachments,
  migrates only in one that it joined with a blocking `AtSync()` (10.3).
- **migration hold**: a count of work in flight on an element's location record; while it is above 0
  the element does not migrate, and the deferred migration starts when it returns to 0. `CkChannel`
  raises it per *put*; regions raise it when the balancer orders a migration and work is in progress
  (10.3); a zero-copy post transfer raises it from its start to its completion (13).
- **nocopy**: an entry-method parameter attribute about the sender's buffer. The runtime reads the
  array in place and runs the sender's callback when the buffer may be modified again: the Zero
  Copy Entry Method Send API (12.1).
- **nocopypost**: the Zero Copy Entry Method Post API, point to point, in which the receiver supplies
  the buffer in its post entry method or with `CkPostBuffer`, then or later (13).
- **nokeep**: an entry-method attribute about the receiver. The method does not own its message,
  which the runtime frees when the method returns. Every entry method with marshalled parameters is
  `nokeep`, except threaded, inbox and coroutine entries (12.1).
- **notice**: see detach notice.
- **origin**: the PE, or in Charm++ the object, that calls *put*, *get* or *signal* with a target:
  MPI's origin process (3.1).
- **owner**: the PE, or in Charm++ the object, that creates a region and a counter and runs the
  counter's action: MPI's target process (3.1).
- **persistent family**: regions, counters, targets, *put*, *get* and *signal*: objects set up once,
  used for many rounds, and torn down (3).
- **piece**: a part of a region that *puts* write into: an offset and a length (one contiguous range, Q84), numbered
  from 0 in the order the owner declares them (3.1).
- ***put***: `CkPut` or `CmiPut`: writes the origin's source into the target's piece and
  *decrements* the target's counter, if it has one (3.1, 3.3).
- **put with signal**: a network write whose arrival runs a handler at the target with a 16-bit
  value: an RDMA write with immediate data, or LCI's emulation of one (W8, 5.4).
- **rcomp**: LCI's remote-completion id, 15 bits of the immediate data. With the 16-bit signal it
  names one counter of one PE (5.5).
- **ready**: `t.ready()`, true unless the origin has answered the count request of an owner that is
  migrating and has not yet received its access update; `t.whenReady(cb)` sends `cb` when it is
  (10.3).
- **readiness**: the guarantee that the owner no longer needs a piece's previous contents when a
  *put* lands. It is the application's responsibility (W1, 4.9).
- ***re-arm***: `c.rearm(n)`: arms the counter's next round with n contributions. It is legal only
  once the current round's action has started (4.2).
- **region**: memory that its owner registers once: base, size, memory kind and optional pieces
  (3.1).
- **region arena**: a shared-memory object per process, from which `CmiRegionAlloc`
  (`CkRegion::alloc`) allocates, so that host peers can copy into the region directly (3.2). Its name
  is `/cmi<pid>n<node>r`.
- **registration**: the one-way Converse message that an origin process sends the owner the first
  time it *attaches* to a target of a region, or of a counter alone (10.1).
- **release credit**: readiness pattern 3. The owner *signals* the origin when it has finished with a
  round's data, and the origin *puts* again only after that. `CkChannel` builds it in (4.9).
- **reopen**: `r.reopen(buf)` or `CkChannel::reopen(buf)`, called in the owner's `pup` after a
  migration, to name the buffer at its new address (10.3, step 3).
- **reply**: an origin object's answer to a detach, with the transfers it issued through each target,
  sent once the owner has applied its process's detach notice (10.2, step 2); also its answer to a
  count request (10.3).
- **resolve, resolution**: `CkChannel`'s pair of messages by which an origin learns where the
  owner's buffer is. The origin's resolve goes to the owner's element, which answers with a
  resolution carrying the buffer's endpoint, an epoch, and whether the buffer is free (C.9.1, A.1).
- **round**: the contributions counted between one *re-arm* and the *firing* they complete. N is
  the number expected (4.2).
- **scheduler entry**: one message that a PE's scheduler takes from one of its queues and handles
  (G2, 5.3; C.0).
- **shared-counter rule**: destroy a region whose counter also serves other regions, or a target
  with no region, only after the action of the last round that a *put* into the region counted
  toward has started (10.2, step 3).
- ***signal***: two meanings. `CkSignal` and `CmiSignal` make a contribution with no data (3.2, 4.9,
  pattern 3). The signal of a put with signal is the 16-bit value it carries, the counter's index
  (5.5).
- **spiral**: one pass of the work that completes a set of capabilities in a minimal form; the
  supercomputer spiral comes first, the cloud spiral second (10.4).
- **source**: the buffer that data are read from: the origin's buffer for a *put*, the owner's piece
  for a *get* (3.1).
- **staged put**: in `CkChannel`, a *put* made while its owner migrates: the origin copies the source
  into a staging buffer and announces it, and the owner reads it at its new home (C.8.4). Regions stage
  nothing: no *put* is made while an owner migrates (10.3).
- **target**: a value that the owner makes for one origin object: one piece of a region and one
  counter, either of which may be absent (3.1, 3.3).
- **token**: a code term, in three places; the design text does not use it in this sense. A
  Converse detach notice's reply token is the address of the callbacks waiting for it
  (conv-region-attach.cpp); M1 gives each destroy a token, which its detaches and replies carry
  (ckpersistent.C); `CkChannel`'s sender token names one origin's copy of a channel
  (ckdevicechannel.C).
- **urgent queue**: reconverse's queue per PE, served before every other queue, for messages sent
  with `CmiSyncSendAndFreeUrgent` (10.2; reconverse#339).
- **xpmem**: a Linux kernel module through which a host peer maps another process's memory. It is
  the requirement for direct same-host *puts* into user memory (6).

---------------------------------------------------------------------------------------------------

## Appendix E. Decisions log

One line per decision that shaped the current design: an id (Q, Z and N numbers are those of the
commperf project's question list, D numbers are this log's own, OQ numbers the open questions of section 16 that
are answered), the date, the decision, the reason in one sentence, and the pull request that carries it.

| id | date | decision | reason | PR |
|---|---|---|---|---|
| D1 | 2026-11-18 | An origin holds one target (a piece and a counter), not three handles (3.1) | one value per origin is all a *put* needs, and an origin never sees other origins' pieces | #4323 |
| D2 | 2026-11-18 | The counter is one atomic 32-bit word for every locality (W6, 5.1) | shared-memory and network contributions must combine on one CPU atomic, and 16 bits of signal name it | reconverse#343 |
| D3 | 2026-11-19 | The counter's message is preallocated and never reaches user code (5.3) | *firing* must not allocate, and a handler can run the action on the owner PE | reconverse#343 |
| D4 | 2026-11-19 | Setup and teardown rely on no message order; the owner keeps a balance per process (10.1) | messages between two PEs are not delivered in order (A.4.4) | reconverse#343 |
| D5 | 2026-11-21 | The words follow MPI's: origin, owner, source, destination, *attach*, *detach* (3.1) | readers know MPI's one-sided terms | #4323 |
| OQ4 | 2026-11-25, 11-30 | Names: `destroy(cb)`; `CkRegion`, `CkCounter`, `CkTarget` with the Ck prefix; `r.reopen(buf)`; `c.target(origin)`, `r.target(piece, origin)` | consistent with `CkChannel`, `CkPut`, `CkPutOpts` and `CkMem` as merged | #4312, #4391 |
| D6 | 2026-11-25 | A destroy waits until every contribution reported in detach notices has landed (10.2, step 3) | a detach notice can overtake the process's last signal | reconverse#343 |
| D7 | 2026-11-25 | The round check runs within a process; across processes it is deferred (11) | check messages and *puts* are not ordered and a signal does not name its origin | reconverse#343 |
| D8 | 2026-11-26 | `CmiRegionAlloc` uses a region arena of its own, not the IPC segment (3.2) | the 8 MiB IPC segment does not hold application data | reconverse#351 |
| D9 | 2026-11-28 | Once a counter's destroy is called its handler runs no action; destroy rules wait for the last action to have started (4.2) | otherwise whether the action ran would depend on a race with the destroy | reconverse#343 |
| D10 | 2026-11-30, 12-01 | The owner makes each target for one origin object, which alone may use it; no attach call in Charm++ (3.3) | the owner then knows its origin objects, and teardown and migration address them, not processes | #4391 |
| OQ15 | 2026-12-01 | The Charm++ runtime makes teardown's round trip: detach to each origin object, reply with its counts (10.2) | registrations can still be on their way, so only the owner object knows every origin | #4391 |
| D11 | 2026-11-30 | `CkChannel` is kept for its users and rebuilt on a device region, a counter and a release credit, after both spirals (13, Q75) | two transports for device put and notify would undo G5 | #4312 |
| Q27 | 2026-12-04 | Dead contents of an alloc region are left out of a migration only with `CkRegion::SkipDeadContents` (10.3) | a region the owner writes itself breaks the rule's assumption | #4437 |
| OQ13 | 2026-12-08 | Deleting a single array element that holds targets of live regions or counters aborts; destroying the whole array detaches them (10.2) | an origin element is then never deleted while it holds attachments | #4437 |
| Q25 | 2026-12-08 | A queued action for an object on the owner's PE is dropped at delivery if its counter was destroyed (4.2) | one local check removes an action that would read freed memory | #4437 |
| OQ5, D12 | 2026-12-08 | Elements with regions, counters or attachments migrate only in a load-balancing step joined with a blocking `AtSync` (M2a); migration at any time (M2b) is a later option (10.4) | a migration the system starts can ask the element to tear down first, so M2b adds little now | #4437 |
| Q34 | 2026-12-08 | The synchronized resume of a load-balancing step is chosen automatically, from one bit per PE in the balancer's gathered data (10.3, step 5) | every origin must hold the owner's new access before any `ResumeFromSync`, and other steps should not pay | #4437 |
| Q35, OQ6 | 2026-12-08 | A rescale makes every target stale; the supercomputer spiral requires a teardown before it, and the cloud spiral's message mode serves it (10.3, 10.4, Q75) | PE and process numbers change at a rescale | (rescale work) |
| Q36, Q41 | 2026-12-08 | No destroy, and no deletion of the owner element alone, between its arrival at the new PE and its `ResumeFromSync` (10.3) | an origin may not have the new access yet | #4437 |
| Q37 | 2026-12-08 | Targets and access updates keep the owner's epoch (10.3, step 4) | copies of a target that were not refreshed must be told apart | #4437 |
| Q38 | 2026-12-08 | Every element of the location record joins the load-balancing step; the abort names a partner that did not (10.3) | bound elements migrate together | #4437 |
| OQ14 | 2026-12-08 | The envelope keeps `CK_MSG_EXPEDITED` on forwarded hops; control entry methods are `[expedited]` (10.2) | a forwarded control message otherwise waits behind deep queues | #4437 |
| Q53 | 2026-12-09 | Work in progress at a load-balancing step holds the migration instead of aborting it (10.3) | MetaLB cannot say in advance which `AtSync` migrates, so programs could not wait before every `AtSync` | #4448 |
| Q54 | 2026-12-10 | Option (5): the owner's count check at its pack (10.3); rejected: a drain at every load-balancing step (global, every step), an acknowledgement per *put* (traffic on every *put*), deferring an origin's arrival (does not see cross-process *puts* sent as messages) | local to the migrating owner, exact, and covers every put path | #4448 |
| Q59 | 2026-12-10 | The manual recommends *puts* after `ResumeFromSync` and supports *puts* before `AtSync` for overlap (10.3) | under MetaLB most `AtSync` calls migrate nothing, so overlap is cheap where it matters | #4448 |
| Q60, Q61 | 2026-12-10 | `CkTarget::ready()` and `whenReady(cb)`; the name `CkTarget` stays (10.3) | an origin that does not call `AtSync` needs a test it can make before each use | #4448 |
| Q62 | 2026-12-10 | A partly filled round migrates with the owner after the count check (10.3) | a round completed only by contributions sent after `AtSync` would otherwise hold the step forever (Kale would rather disallow it, in the spirit of preferring teardowns); confirmed 2026-12-13, to be disallowed later only if issues appear | #4448 |
| Q63 | 2026-12-10 | `ReadyMigrate(false)` between `AtSync` and `ResumeFromSync` by an owner whose targets others hold aborts (10.3) | a migration left to the element's next safe point would come after `ResumeFromSync`, with its count request outstanding and its origins' targets not ready | #4448 |
| Q67 | 2026-12-10 | An array whose elements hold targets is destroyed only when none will use them again and their transfers have completed; abort where visible (10.2) | elements that are gone cannot answer an owner's count request, so the owner could migrate before their transfers land | #4448 |
| Q68 | 2026-12-10 | `ready()`/`whenReady()` work for every origin kind; callbacks travel with a migrating element; error-checking builds abort a transfer through a target that is not ready (10.3) | one test for every origin, and a breach shows where it happens | #4448 |
| Q69 | 2026-12-10 | At arrival: reduction count and user listeners, then `ckJustMigrated`, then missed broadcasts; listeners notified by the runtime, not inside the hooks (10.3, step 3) | an override that did not call the base class skipped the listeners and hung a later reduction | #4454 |
| Q70 | 2026-12-10 | Keep the automation; rule out complicating cases with simpler rules first, automate them in later rounds (10.5) | the common case is almost done, and rare cases cost more than they return now | #4323 |
| P1, P2, P12 | 2026-12-10 | Device operations table in reconverse filled from HAPI, plus native and mock tables; device copies on the producer's stream; managed memory refused for device regions (8.6) | one completion detector, CI without a GPU, and the stream `CkChannel` measured | reconverse (G1) |
| Q64-Q66 | 2026-12-10 | `CmiDeviceOps` has an optional `poll`, and `pointerDevice` reports `CMI_DEVICE_MANAGED`; the device-pointer check for host *puts* only in error-checking builds; G1 documents the current-device event, G2 adds per-device events (8.6) | defaults Kale accepted for G1 | reconverse (G1) |
| Z1-Z15, Q55-Q58 | 2026-12-09, 12-10 | Zero-copy post API rules (13); Z3 (drop array and group post broadcasts) is widened by Q78, and Z6 (deprecate the node-level calls) is reopened as N3 | see section 13 and doc/internals/zerocopy-post.md | #4467, #4469; Q78's pull request |
| Q71 | 2026-12-11 | One completion event per batch of device copies; it also covers work queued later on the stream, so overlap uses a copies-only stream, and the stream lives until the next scheduler iteration (8.6) | one event per batch keeps completions cheap; documenting its effect on later stream work costs less than recording an event per copy | reconverse#378 |
| Q72 | 2026-12-11 | A buffer posted in `ckAboutToMigrate` that meets a waiting match aborts at the pack (13) | no reasonable program posts there; the manual says to post in `ckJustMigrated` | #4467 |
| Q73 | 2026-12-11 | Device post transfers that take no migration hold, and a bound-array crash after the other bound array is destroyed, filed as issues (#4459, #4460) | outside the post rules' pull request; #4459 is fixed by Q78 | (issues) |
| Q74 | 2026-12-11 | A message with several `nocopypost` buffers: no `AtSync` or `migrateMe` with some buffers posted and others not; between `AtSync` and `ResumeFromSync` post all or none; a warning names the rule (13) | a message whose transfer has started holds the migration until all its buffers are filled, so a buffer held back until after the migration would never be posted | #4467 |
| Q75 | 2026-12-11, 12-12 | Two spirals: the supercomputer spiral (blocking `AtSync` with a chosen balancer, disk checkpoint) first; the cloud spiral (rescale, `+LBAsync`, `migrateMe`) second, with message-mode regions and counters chosen per run and tested in both modes; refined 12-12: zero-copy regions under asynchronous migration stay a goal, the message mode is the fallback (10.4) | finish one set of capabilities before the next; clouds also offer RDMA-class networks, so elastic does not mean slow | #4323 |
| Q76 | 2026-12-12 | A `[threaded]` entry method with `nocopypost` is supported point to point only; a broadcast to it aborts at the sender (13) | the broadcast case needed extra re-posting machinery and has no user | #4471 |
| Q77 | 2026-12-12 | Regions for repeated transfers everywhere; the direct API kept as a thin layer for objects that do not migrate while a handle is outstanding, not rebuilt over regions; post kept in its point-to-point form, deprecation less likely (13); reverses the earlier plan to deprecate the direct API | post is the migration-safe one-off get, of value also in RDMA-capable clouds (ZC-POST-UTILITY.md) | Q78's pull request (manual) |
| Q78, OQ11 | 2026-12-12 | Post narrowed: no post broadcasts to arrays, groups or nodegroups; registration modes as hints; the reference form first in the manual and nothing added to the tag forms, so no tickets; the posted size passed to the regular entry method; a section-proxy abort; device post transfers take the migration hold (13). The node-level calls are left for a later decision (N3) | the broadcasts carried most of the defects and have no user outside tests (BCAST-UTILITY.md); post is point to point | next post pull request |
| Q79 | 2026-12-13 | No destruction of an array whose elements hold other objects' targets during its owners' load-balancing step, from `AtSync` to `ResumeFromSync`; arrays holding no other object's targets may be destroyed then (10.3) | a rule the program can follow by reading its own code, instead of one tied to the owner's pack, which the program cannot see; the runtime still aborts only in Q67's case, and the in-step deferral of Q41 could later go for arrays with targets | manual edit |
| Q84, OQ2, OQ12 | 2026-12-14 | Pieces are contiguous, with no destination layouts; only the origin's source may be strided, and the origin copies or gathers it into the piece and makes one *put*, while the owner's entry method copies each face from its piece into its own array (7). This removes the staging slots, the owner's scatter, the per-block *puts* with their threshold `B_put` (OQ2), the owner-side gather for strided *gets* across hosts (OQ12) and the gate of phase 5 (open question 7) | across hosts a destination layout costs the same two copies as a message's pack and unpack, within a host it saves one copy but writing the live ghost layer needs a readiness pattern of 4.9 (#3980), and a program does not know whether its origins share its host | #4323 |
| Q103 | 2026-12-15 | An object owning a device region migrates only to PEs with a device; a migration to a PE without one aborts (G5), including in the first cloud spiral; no change of memory kind at `reopen` until an application needs it | a change of memory kind adds paths for every locality, and GPU applications need a GPU at the new PE anyway (8.5) |
