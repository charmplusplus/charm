# The persistent family: regions, counters and put (design, 2026-11-16)

Status: a design for discussion. Implemented: the Converse regions and counters of phases 1-3
(reconverse#342, #343 and #351; section 15), `CkChannel` for device memory (#4312), whose migration
protocol 10.3.1 adapts, and, of phase 4, the Charm++ API for owners that do not migrate (milestone M1,
charm#4391) and migration at load-balancing steps (milestone M2a, merged as charm#4437 on 2026-12-09;
10.3), with step holds in place of aborts for work in progress at the step (charm#4448, open; 10.3).
The rest would follow the later phases of section 15.

Revised 2026-11-18, after a first read: an origin now holds one target (a piece and a counter,
3.1) instead of three handles; the counter is a 32-bit word (5.1); 12.1 separates `nocopy` (the
sender's buffer) from `nokeep` (the receiving method) and proposes an in-process hand-off; 12.4 proposes
lending an array for update (the boomerang array). Operations (*put*, *get*, *decrement*, *re-arm*,
*fire*) are in italics.

Revised 2026-11-19: the brief summary below; a one-line form for one buffer and one notification
(`CkRegion(buf, bytes, callback)`, 3.3); the Post API's delayed posting and its tags (13); later the same day, `CkTarget`
in place of `CkTargetHandle`, and gets from a strided piece (7.4).

Revised 2026-11-19 after review on #4284: the counter's preallocated message is a runtime message whose
handler runs the action, and it never reaches user code (5.3); announce-then-read is used only for large *puts* and costs a release
back (8.2, 9); quiescence detection counts *puts* without a counter when the data is visible, and local
counters' actions (4.8); the counter table is its own shared area with per-PE slices (5.1); setup and
teardown no longer depend on message order (10.1); and smaller fixes in 3.3, 4.6, 4.9 and 10.3.

Revised 2026-11-21: the words follow MPI's (3.1). The PE that calls *put*, *get* or *signal* is the
**origin** (was "contributor" or "sender"), the PE whose region and counter a target names is the
**owner**, and *source* and *destination* name only data buffers. In Charm++ an origin names the target
itself in `CkPut`, `CkGet` and `CkSignal`: its first use *attaches* the origin's process (was an explicit
import), and the owner's `destroy` *detaches* every attached process (3.3, 10.1-10.3). Converse keeps an
explicit, counted `CmiAttachment` (3.2).

Revised 2026-11-25, after the device channels merged as `CkChannel` (#4312): an owner that migrates,
at load balancing or at any other time, holds its origins' *puts* with the channels' protocol, so the
application no longer tears down and sets up for a migration, and the abort guard is dropped (W4,
10.3-10.5, 11). The owner's teardown call is `destroy(cb)` (16, question 4). Both cross-host paths are
kept, with the A40 measurements of #4312 (8.2). Sections 8.1, 13, 15, 17.4, 18 and Appendix A say what
merged: `CkChannel`, per-stream HAPI completions (#4315) and reconverse's urgent queue (reconverse#339).
Later the same day, from planning phase 2's code: a destroy also waits until every contribution has
landed, since a detach notice can overtake the last signal (10.2); the round check is kept within a
process and deferred across processes, and two cheap checks run in production builds (11); the Converse
destroy calls take a callback and `CmiAttachTarget` returns a handle per target (3.2).

Revised 2026-11-26, from phase 3's code and runs: `CmiRegionAlloc` takes memory from a region arena of
its own, not from the IPC segment (3.2, 6); a host peer that *fires* a counter pushes the counter's
index onto the owner PE's fired list in the counter area, not an IPC block onto its receive queue (5.3);
same-host measurements and where xpmem exists (6); phase 2's measurement of source buffers whose
addresses change, which finds no need for a source-region option (6); phase 3's status (15).

Revised 2026-11-27, after review of reconverse#343: a destroy is safe once a round that every
origin's *puts* counted toward has *fired*; for *puts* without a counter, origins detach with a completion
callback and send the owner their message from it (3.2, 10.1, 10.2).

Revised 2026-11-27, after Aditya's review of #4323: the migration protocol (10.3) closes every process
that can contribute to the migrating object's counters, counts per counter as 10.2 does, holds a
migration while a fired round's message waits, reads a staged *put* wherever its announcement finds the
owner, and has rules for *gets* and signals during a migration; a staged *put* needs no credit (4.9); a
migration costs four messages per attached process; migration needs one call in the owner's PUP (10.5);
open question 14 is answered: a forwarded hop is not expedited on recharm.

Revised 2026-11-28, after Ritvik's review of reconverse#343: once a counter's destroy has been called,
its handler runs no action, and the destroy rules wait for the last round's action to have started, not
only for its *firing* (4.2, 4.8, 5.3, 10.2); `CmiAttachTargets` returns nothing (3.2); open question 15
asks how the Charm++ runtime makes the round trip that *puts* without a counter need at teardown.

Revised 2026-11-29: open questions 16 (a *firing* that starts GPU work through a stream wait, without a
host launch) and 17 (CUDA and HIP graphs for an owner's device work), both for phase 6 (8.2, 15).

Revised 2026-11-30: open question 16 records a hazard of stream memory operations that Aditya found in
#4315 (waits and writes may share one front-end channel per context, which blocked and deadlocked
HAPI's flag writes), and the check it calls for before a stream-wait action is built.

Revised 2026-12-02, from the phase 4 plan (Kale's decisions of 2026-11-30 and 2026-12-01): in Charm++
the owner makes each target for one origin object, which alone may use it; `t.attach()` and `CkAttach`
are gone (3.3). The owner object thus knows its origin objects, so the runtime sends teardown's detaches
and a migration's closes to them, not to processes, and each replies with the count of transfers it has
issued (10.1-10.3; open question 15 answered). Staged host *puts* travel as messages carrying the data
(10.3, step 4); a counter's action skips the prioritized queue unless the counter has a priority (5.3);
`CkPut` aborts on misuse (11); `CkChannel` moves onto shared code in phase 4 and onto device regions in
phase 6 (13); phase 4's milestones (15). Also: phases 1-3 have merged (15), and "migration" replaces
"move" where an object migrates.

Revised 2026-12-05, after Eric's review of #4323: Appendix C walks through each way of sending with
sequence diagrams, from a standard message and today's zero-copy send to *put* in each locality,
setup and teardown, `CkChannel`, migration and two collective patterns, with the measured header
sizes, the copies and the scheduler entries of each, and a summary table; Appendix D is a glossary
of the terms the document uses in a special sense. Also: R merged as reconverse#361 (3.2, 10.1-10.3,
15); the shared-memory objects carry their code names (3.2, 5.1); 4.2 says when a Charm++ action has
started; 8.2 says that `CkChannel` frees an announced source with a DONE.

Revised 2026-12-08, after milestone 2's implementation: a *get* made while its owner migrates is a
request that the owner answers wherever the request finds it, instead of waiting at the origin for the
access update, which deadlocked two elements that read each other's regions and migrated together
(10.3, step 4; C.9.2, C.11). A staged host *put* stays a message that carries the data, which the
owner copies in without being held for a read; announce-then-read for host memory would be a later
optimization, to be adopted only if measurement shows that staged *puts* matter, and M2's measured
migration costs are given (10.3, step 4). Deleting a single array element that holds targets of live
regions or counters aborts, destroying a whole array detaches its elements' targets with no reply to
their owners, and the origin's final reply at its deletion is removed (3.3, 10.1, 10.2, 10.5, 11; open
question 13 answered).

Revised 2026-12-08 (second), to match milestone M2a and the decisions since: in phase 4 an element that
owns regions or counters, or holds targets, migrates only at a load-balancing step joined with a
blocking `AtSync`, quiet there, which the runtime checks; any other migration requires a teardown
first; origins get the owner's access update before the step's `ResumeFromSync`, which is synchronized
automatically for a step that involves such an owner (Q34). Migration at any time, the close, staging
and wait protocol, is kept as a later option, milestone M2b (W4, 10.3, new 10.3.1; open question 5
answered). After a rescale every target is stale: the first deliverable requires a teardown, and later
the access-update machinery rewrites the origins' access (10.3; open question 6 answered, Q35). Also: a
queued action on the owner's PE is dropped if its counter was destroyed (4.2, Q25); the opt-in
dead-contents rule, `CkRegion::SkipDeadContents` (10.3, Q27); a `.local` counter's destroy waits for its
transfers (10.2); the deletion rule's limits and group and chare origins (10.2); the `CkTarget` size
(3.2, C.7.1, C.11); measured migration and *put* costs (10.3); and the status of phases, milestones and
open question 14 (3.2, 3.3, 10.2, 11, 14, 15, 16, Appendices C and D).

Revised 2026-12-10, after M2a merged (charm#4437) and the decision to hold instead of abort (Q53, Kale,
2026-12-09; charm#4448): at a blocking `AtSync` step, an element's own transfers in flight (a `.local`
transfer included), a counter's action pending or queued, and an owner's partly filled round no longer
abort its migration. They hold it, and the migration goes ahead once the work completes; a hold that
persists prints a warning per PE. A destroy in progress, work that begins in `ckAboutToMigrate`, a
migration outside a blocking step, a destroy or single-element deletion between an owner's arrival and
its `ResumeFromSync` (Q36, Q41), a step not resumed together, and a bound partner that did not join
(Q38) still abort. An owner's round with nothing landed and a *put* in flight cannot be seen; for now
the program must avoid it (a rule), and a drain at the step that would remove the rule is planned work
(Q54) (W4, 10.3, 10.5, 11, 14, 15, Appendices C and D).

## In brief: the calls added, kept and removed

The receiver, called the **owner**, registers a buffer once (a **region**) and an atomic count with an
action (a **counter**), and gives each sender, called an **origin**, a **target**: the part of the buffer
its data goes to, and the counter its data counts toward. An origin's *put* lands in the owner's buffer
with no copy, no handshake and no message, and *decrements* the counter; when the count reaches zero, the
owner's callback runs, once. The code is the same whether origin and owner share a PE, a process, a host,
or nothing. The Converse calls below are implemented for contiguous host memory, except variable-size
pieces (phases 1-3, section 15). The Charm++ calls are implemented for host memory by phase 4's
milestone M1 (charm#4391), with migration at load-balancing steps in milestone M2a (charm#4437; 10.3),
and `CkChannel` for device memory by #4312; device regions come with phase 6.

**Added, Charm++** (sections 3.3, 4 and 7):

| call | what it does |
|---|---|
| `CkRegion r(buf, bytes, cb)` | the simple form: one buffer, and `cb` runs once per *put*. Shorthand for a region, a counter of 1 that *re-arms* itself, and the target of the whole region (3.3) |
| `CkRegion r(buf, bytes [, CkMem::Device, dev])`, `CkRegion::alloc(bytes, kind, dev)` | registers memory once: the application's own, or memory the runtime allocates |
| `int p = r.addPiece(offset, bytes)` or `r.addPiece(offset, CkLayout::box3d(...))` | a part of the region that one origin *puts* into, contiguous or strided |
| `CkCounter c(n, cb [, CkCounter::AutoRearm [, &opts]])`, `c.rearm(n)` | counts the contributions still expected; `cb` runs when the count reaches 0, ahead of queued entry methods unless `opts` (`CkEntryOptions`) gives it a priority (5.3); `rearm` allows the next round |
| `CkTarget t = r.target(p, c, origin)`; also `r.target(c, origin)`, `r.target(p, origin)`, `c.target(origin)`, `r.target(origin)` | a target, a PUP-able value made for one origin object, which alone may use it (3.3): piece `p` with counter `c`; the whole region with `c` (separate buffers sharing one counter, or one buffer with explicit *re-arm*); a piece whose *puts* are not counted; a counter alone, for `CkSignal`; the simple form's own |
| `CkPut(t, src, bytes [, CkPutOpts().offset(o).srcLayout(l).local(&c).stream(s)])` | writes `src` into the target's piece and *decrements* its counter; the first use *attaches* the origin's process (3.3); the options give an offset within the piece, a strided source, a local counter that says when `src` may be reused, and a device stream |
| `CkGet(dst, bytes, t [, CkPutOpts()...])` | reads the target's piece into `dst`, with the same options |
| `CkSignal(t)` | *decrements* the target's counter with no data |
| `r.destroy(cb)`, `c.destroy(cb)` | teardown: the runtime asks each origin object to *detach* and waits for the transfers it reports; `cb` runs when the application may free the memory (10.2) |
| `CkChannel` | a one-buffer target plus a release credit, for an origin that may run ahead of its owner (4.9); implemented for device memory (#4312), on its own transport until phase 6 rebuilds it on device regions and counters; phase 4 moves it onto the code it shares with regions (13) |

**Added, Converse** (3.2): the same objects in C: `CmiRegionCreate`, `CmiRegionAlloc`, `CmiRegionAddPiece`,
`CmiRegionDestroy`; `CmiCounterCreate`, `CmiCounterRearm`, `CmiCounterValue`, `CmiCounterDestroy`;
`CmiTargetMake`; `CmiAttachTarget(s)`, `CmiDetachTarget(s)`; `CmiPut`, `CmiGet`, `CmiSignal`; the flags
`CMI_COUNTER_AUTO_REARM` and `CMI_PIECE_VARSIZE` (with `CmiRegionPieceLength`, 4.6); the option
`+counter_table N` (5.1).

**Changed, without new calls** (proposed, section 12):
- a `nocopy` send below the eager limit is copied by the runtime, which removes its 3-4x penalty for small
  data (12.1);
- within one process, a `nocopy` array is handed to a receiver that takes it as a pointer to const, with
  no copy (12.1);
- the Post API's `CkMatchBuffer` returns a ticket that `CkPostBuffer` takes, so posting a buffer later
  needs no tag (13).

**Kept, removed and deprecated** (section 13):

| today | becomes |
|---|---|
| marshalled parameters, messages | unchanged |
| `nocopy`, `nocopydevice` (Zero Copy Send API) | unchanged, with the two changes above |
| `nocopypost` (Zero Copy Post API) | kept, with tickets |
| Zero Copy Direct API (`CkNcpyBuffer` get and put) | deprecated: a thin layer over regions, removed one release after that layer passes its tests |
| `CkDevicePersistent` | removed by #4312; `CkChannel` replaces it |
| the reconverse persistent API | removed, once NAMD's PME moves to regions (phase 8) |
| `CkDeviceChannel` (the branches' name) | merged as `CkChannel` (#4312) |
| `+ipc`, `+gpushm` | kept, as tuning options |

Postponed to a later pull request: lending an array for update, the boomerang array (12.4).

## Reading this document

Facts carry file references. Working assumptions are marked W (section 2). Points that are proposed but
not settled say so where they appear, and are listed in section 16.

A first-time reader should start with Appendix C. Two appendices serve as a guide:
- Appendix C walks through each way of sending, simplest first, with a diagram of every step on the
  origin's and the owner's side, and a table of what each costs;
- Appendix D is a glossary of the terms this document uses in a special sense, with the section that
  defines each.

Two appendices hold the evidence, to read only to check a claim:
- Appendix A (behind sections 8 and 10): the device channels as built on branch rate-aware-gpu-lb,
  and their measurements; they merged as `CkChannel` (#4312);
- Appendix B (behind section 17): the communication calls of ChaNGa, SpECTRE, Quinoa and Enzo-E, with
  file:line references.

FINDINGS.md, cited in section 12.2 and elsewhere, is the commperf project's measurement log. It is not in
this repository; the numbers this document uses are quoted where they are cited.

Contents: 1 goals; 2 working assumptions; 3 objects and API; 4 semantics (4.9 readiness patterns, 4.10 other
runtime services); 5 the counter (atomicity
across shared memory and network); 6 host data paths by locality; 7 strided layouts; 8 device memory;
9 origin side and batched notifications; 10 lifetime, teardown, migration; 11 error checking;
12 messages (the zero-copy keywords, eager, per-pair ring, rendezvous, lend for update); 13 what happens to today's APIs; 14 tests and
measurements; 15 implementation phases; 16 open questions; 17 existing applications (G6); 18 draft
manual section, which call to use when; Appendix A, device channels on branch rate-aware-gpu-lb; Appendix B, application surveys;
Appendix C, a walk-through with diagrams; Appendix D, glossary.

---------------------------------------------------------------------------------------------------

## 1. Goals and non-goals

Goals:

- **G1 put and notify.** A repeated transfer into a buffer the owner named once costs one *put* and one
  notification, with no handshake, no copy and no runtime readiness protocol. The exception is a large
  *put* across hosts on machines where the runtime reads instead of writing (8.2), which costs an
  announce, a read and a release.
- **G2 put and decrement.** Contributions from many origins into one or more of an owner's buffers
  (contiguous or strided) produce one scheduler entry on the owner when all have arrived. The
  owner's **counter** holds the number of contributions still expected; each contribution *decrements*
  it, and the one that takes it to zero queues the owner's action (section 4.2).
- **G3 one mechanism in every locality.** The origin and owner can be on the same PE, on two PEs of
  one process, in two processes on one host, or on two different hosts. The application code is the
  same; the runtime picks the data path per pair.
- **G4 host and device memory** with the same regions, counters, and *put* and *get* calls. Whether a region
  is in host or device memory is set when the region is created (its memory kind, section 3.2); every
  call that uses the region is the same for both.
- **G5 a smaller API surface.** Replace the direct API, the user-facing reconverse persistent API and
  CkDirect with one set of objects (section 13). `CkDevicePersistent` is already replaced, by `CkChannel`
  (#4312).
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
- **W4 regions, counters and targets migrate at load-balancing steps.** An owner or origin element
  migrates with them at a load-balancing step joined with a blocking `AtSync`. There its work in
  progress (its transfers in flight, a counter's action not yet run, a partly filled round) holds the
  migration until it completes, and no object uses its targets until `ResumeFromSync`; the runtime
  sends each origin the owner's new access, and the application exchanges nothing again (10.3). Any other migration requires the application to tear down first. Holding
  *puts* to an owner that migrates at any time, by closing and staging, is a later option (milestone
  M2b, 10.3.1). Restart after a disk checkpoint, a rescale, and a change of partners remain the
  application's to handle (10.3).
- **W5 strided arrays use layout descriptors; PUP-style packing is for pointer-based data**.
  Variable-size contributions are a special case to support (section 4.6).
- **W6 the counter of G2 is one atomic 32-bit word** that origins in every locality update (section
  5 shows that shared-memory and network contributions work together on it; 5.1 gives the reason for the
  width).
- **W7 only the counter's bookkeeping runs at network poll time.** Bookkeeping means the *decrement* and,
  when that *decrement* *fires*, the push of the action message onto the owner PE's queue (5.3). Completion handlers run inside `lci::progress_x` while the PE holds that device's trylock, with
  `g_in_progress_callback` set (comm_backend_lci.cpp:592-611). So a copy at poll time would stop every
  other PE from polling the device, and sends from that context are restricted. Copies and scatters run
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
| region | memory registered once: base, bytes, memory kind, optional pieces with layouts | one PE, its owner | inside targets |
| counter | an atomic count, an action, a *re-arm* mode | one PE, its owner | inside targets |
| layout | a strided description of a piece of a region (section 7) | inside a region | inside the target of that piece |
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
the pieces. Each piece is an offset in the region plus either a byte length (one contiguous range) or a
layout (a strided set of ranges, section 7). Pieces let one region, registered once, receive several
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
int        CmiRegionAddPiece(CmiRegion r, size_t offset, size_t bytes, const CmiLayout *layout,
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

The IPC segment does not scale to application data. It defaults to 8 MiB
(`kDefaultSegmentSize`, cmi-shmem-common.h:24), and FINDINGS.md already records it filling. Ghost layers
and pencil buffers live inside application arrays, and the first adopters' faces are parts of their own
arrays (17.4). So in practice regions are user memory. The same-host direct path for user memory is
xpmem, which becomes a requirement for that path (6).

For the same reason the region arena is not the IPC segment but a shared-memory object of its own
(phase 3: `/cmi<pid>n<node>r`, conv-region-shm.cpp), of `+region_arena_bytes` of address space, 256 MiB by default. As with the
counter area (5.1), pages take memory only when first written. Allocation is first fit from a free list,
with freed neighbours merged, and memory returns when the region's destroy completes. An allocation that
does not fit is ordinary memory, which host peers reach through the network. A peer maps the arena the
first time it *attaches* to a target in it, and finds a piece at the same offset from the arena's start
as in the owner. An earlier version of this design allocated these regions from the IPC segment, which
limited them to small ones.

A target is a fixed-size POD: the region's identity, owner and remote keys, the one piece with
its layout, and the counter's owner and table index. It carries only its own piece, so a region may
have any number of pieces, and an origin never receives the descriptions of other origins'
pieces. Phase 3's `CmiTarget` was 160 bytes, and phase 3 took its last spare word (`reserved0`, now
`ownerPid`). Reconverse#361 (R, 15) grew it to 256 bytes (in charm's reconverse pin since #4406): a
64-byte field for the device
handle that phase 6 needs (a CUDA or HIP IPC handle is 64 bytes), an 8-byte offset of the region within
the allocation that handle maps, and 24 reserved bytes. A target travels once per origin at setup and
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
still caught.) Code that wants the check uses the general form with explicit *re-arm*. Several origins,
pieces or strides also use the general form.

A block that receives its 6 ghost faces from 6 neighbors:

```c++
// Owner (the receiving block): one ghost region with a piece per face, and one counter for 6 faces.
CkRegion ghosts(ghostBuf, ghostBytes, CkMem::Host);  // or CkRegion::alloc(bytes, CkMem::Device, dev)
CkCounter halos(6, CkCallback(CkIndex_Block::halosDone(), thisProxy[thisIndex]));
                // a third argument CkCounter::AutoRearm makes this counter re-arm itself (4.2)
// Give the neighbor on each face a target made for it: its face's piece and the counter.
// A target is a PUP-able value.
for (int f = 0; f < 6; f++) {
  int piece = ghosts.addPiece(faceOffset[f], CkLayout::box3d(...));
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
(10.2; open question 13).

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
  another PE. A destroy called while that message is queued does not cancel it in milestone M1, so the
  action can run after the destroy's callback. Decided (Kale, 2026-12-08, Q25; not built yet): a queued
  action for an object on the owner's PE is dropped at its delivery if its counter has been destroyed,
  by one local check of the counter id and round that the message carries. An action queued for an
  object on another PE keeps the rule above: it can run after the destroy's callback, and for the
  application it has started when its entry method has begun.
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
- **Charm++'s own messages** (phase 4). The detaches, replies, access updates and acknowledgements of
  10.2-10.3 (and M2b's closes and staged transfers, 10.3.1) are counted as any message. A detach
  callback pending at an origin is counted from the detach call until it has sent its reply, since
  Converse does not count it. A counter's migration at a step carries no contribution (10.3), so it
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
   - While the consumer migrates, the producer does not wait for the credit: a *put* through a target
     whose owner is migrating is staged without a credit (`CkChannel`, and for regions the later option
     of 10.3.1, step 4; at an M2a step no *put* is made while the consumer migrates, 10.3). Applying it at the owner (for
     device memory, the owner's read of it) takes the buffer as a direct *put* would, and the credit is
     debited when that completes, so the two pair off. `CkChannel` does this (`onStagedDone`), and it
     keeps the credit and the migration off the producer's critical path.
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
  it. Scatters run on the owner PE (W7), charged to the owner. Poll-time work is only that bookkeeping (W7).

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
over-decomposition and several counters per object. Proposed `rcomp`s: counter *decrement*; strided staging slot
(section 7.3); per-pair message ring (section 12.2); a *put* without a counter, counted only for QD (4.8). Reconverse registers one `rcomp` today, for active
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

### 7.1 Descriptor

`CmiLayout` describes up to three nested levels: element block bytes `b`, and for each level a count and
a byte stride. Example, a 64^3 array of doubles with one ghost layer stored in a 66^3 array, C order:
- the two i-faces are contiguous (one block of 66*66*8 bytes);
- the two j-faces are 64 runs of 64 doubles (b = 512 B, stride 66*66*8);
- the two k-faces are 64*64 single doubles (b = 8 B, strides 66*8 and 66*66*8).

An origin may also pass a source layout, so neither side packs by hand.

*Putting* faces straight into the ghost layer of the live array, with one counter, is safe only under one
of the readiness patterns of 4.9. With neither, it is the jacobi3d bug fixed in #3980.

### 7.2 Within a host

The origin copies source layout to destination layout directly (a strided copy; device regions use
`cudaMemcpy3DPeerAsync` / `hipMemcpy3DPeerAsync`, section 8), then *decrements* once for the piece. No
staging, no packing.

### 7.3 Across hosts

An RDMA write targets one contiguous remote range, so a strided destination needs either one write per
block or a contiguous staging area at the owner plus a scatter. Proposal:

- **Default: gather, one put, scatter** (the staging slot doubles the owner's memory for strided pieces
  that have remote origins). The runtime gathers the source into a registered contiguous
  buffer (or posts the write with a scatter-gather list on the source side when the block count is at
  most the device's limit, removing the origin's copy; whether LCI exposes this is to be checked), *puts*
  it into a per-piece staging slot at the owner (allocated when the piece is declared, registered
  once) with the staging `rcomp` and the slot index as signal. The handler only queues a scatter task on
  the owner PE (W7). The owner scatters from the slot into the piece using the layout, then *decrements*
  the counter once. This is layout-driven by the runtime, not application pack/unpack (W5).
- **Large blocks: one write per block, straight into the region**, when the block size is at least a
  threshold `B_put` (working value 4 KiB, to be measured with commbench halo3d). Each block write carries
  a signal for the piece's hidden sub-counter (count = number of blocks), and the sub-counter reaching
  zero *decrements* the user's counter once. Relying instead on in-order completion of writes (signal on
  the last write only) holds for InfiniBand RC on one queue pair but not with several LCI devices or on
  cxi without requested ordering, so it is not assumed.
- **No scatter at poll time.** It would run the copy under the device trylock (W7). Scattering on the owner
  costs one extra scheduler entry per strided piece with remote origins.
- **Gate (proposed; open question 7).** Gather, *put* and scatter make the same two copies as a message's pack and
  unpack. So phase 5 goes ahead only if commbench `halo3d` shows strided *puts* beating messages, with the
  eager limit raised (12.2).

### 7.4 Gets from a strided piece (proposed; open question 12)

The API already allows one: `CmiGet` takes the reader's own layout, and the target's piece has its
layout. How it is carried out depends on the locality.
- **Within a host** (one process, or xpmem): the reader copies from its mapping of the owner's region,
  layout to layout, as in 7.2, and *decrements* its local counter. It is one-sided and needs no staging;
  device regions use `cudaMemcpy3DPeerAsync` through the IPC mapping.
- **Across hosts** it is harder than a strided *put*. For a *put* the strided side is the origin's own
  memory, which the origin can gather locally (7.3). For a *get* the strided side is remote, and an RDMA
  read covers one contiguous remote range. Two ways:
  - one RDMA read per block, counted at the reader, when blocks are at least a threshold (the mirror of
    `B_put`). In the 66^3 example of 7.1 an i-face is one read and a j-face 64 reads of 512 B, but a
    k-face would be 4096 reads of 8 B;
  - otherwise a gather by the owner: the *get* becomes a request to the owner PE, which gathers the
    piece into a staging slot from its scheduler (not at poll time, W7) and *puts* it to the reader. That
    is a request and a reply plus the wait for the owner PE, no better than an entry-method message. It
    does read data between two of the owner's entry methods, never half-updated, which raw RDMA reads do
    not guarantee.

  NIC strided memory keys (one read for a strided range) exist as vendor extensions on Mellanox, but
  neither LCI nor libfabric exposes them and cxi has none. MPI implementations face the same choice for
  `MPI_Get` with a strided target datatype: one RDMA operation per segment, or packing at the target
  through active messages.

Use: reading stable data on demand, where the reader decides when and what (a patch of a distributed
array, as in Global Arrays; an analysis chare pulling a slice; AMR reading a coarse parent's patch). Not
for iterative halo exchange: a *get* needs two synchronizations per round (the data is ready; the reader
is done), a *put* one. None of the applications surveyed uses a zero-copy *get* today (section 17).
Proposed: strided *gets* within a host in phase 5, with the strided *puts* (the same copy code);
across hosts, only when an application needs them.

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
  Migration of either side needs no new exchange (10.3.1). The *put* waits for the producing stream without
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
| same process (same or other GPU) | `hapiMemcpyAsync` D2D (3D variant for strided) on a runtime stream of the origin, ordered after the producer's stream with an event | when the copy's event completes (hapi event polling), by the origin's PE: (a) |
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

Within a host, 3D peer copies handle the layout. Across hosts, a gather kernel on the origin's stream
into a registered device staging buffer, one *put*, and a scatter kernel launched by the owner PE
(W7); the *decrement* waits for the scatter kernel's event.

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

1. The application stops *putting* into the region; its logic knows the last round. The owner calls
   destroy only after that round's action has started (for a counter without an action, once its value
   is at most 0). The *firing* means every origin's contributions have landed; the action has to have
   started as well, because the round *fires* when its action is queued, and an action that runs after
   the region's destroy has completed reads freed memory (4.2).
   *Puts* without a counter have no *firing* to wait for. For them the application needs a sign that
   every origin's *puts* have landed, and an application message from the origin is not one, since
   it can overtake the origin's registration. The sign is the detach's completion callback: it runs on
   the origin once the owner has applied the detach notice, and from then on the owner's destroy waits
   for every *put* that notice reports. An origin sends its message from the callback, and the owner
   destroys once it has every origin's message. The same holds for a counter destroyed before its last
   round *fired*. The callback costs one reply message per origin process at teardown, and nothing when
   it is not used; no *put* pays for it.
   In Charm++ the runtime makes that round trip itself, for every origin object (step 2), so the
   program sends no message for it. The application calls destroy once no origin will transfer again
   through the region's targets, which its logic knows, with or without a counter; *gets* in flight are
   covered. Waiting for the last round's action then serves only the action: call destroy after it has
   started if the action must run, since a destroy drops a round that has *fired* and whose action has
   not started (4.2). The shared-counter rule (step 3) still applies.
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
     of transfers it has issued through each target (and, under M2b, the staged transfers it sent,
     10.3.1, step 4).
     The object counts its transfers itself, with one non-atomic increment per transfer in its record of
     the target. The count migrates with the object, so it covers transfers made from a process the
     object has since left, whose registration may still be on its way to the owner. Once every reply
     has arrived, the owner waits until what they report has landed (step 3) and calls
     `CmiRegionDestroy`. That is one detach and one reply per origin object, plus Converse's notice per
     process; teardown is rare (W2). The reply is an urgent Converse message to the owner's PE named in
     the detach; the owner does not migrate while a destroy waits for replies (10.3).
   - **Deleting an owner** is legal. Its destructor destroys its regions and counters, which starts the
     same teardown, with no callback. A message for a deleted owner, such as an acknowledgement of an
     access update (10.3, step 4) or, under M2b, a staged transfer (10.3.1, step 4), does not abort.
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
       nothing aborts, and the owner's destroy, or its arrival at a step, waits for that element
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
     that array, or whose arrival at a step waits for their acknowledgements of its access update,
     stops waiting for them once the array is gone on the owner's PE. Converse's
     own destroy still waits for every attached process it knows of to detach (10.1), so no transfer
     from such a process lands in freed memory. The exception is a process that an element left before
     its registration reached the owner: no reply counts its transfers any more, so the owner can know
     that they have landed only from the *firing* of a round they counted toward (step 1). Owners and
     origins in the same array, the common case, are covered by this.
3. `CmiRegionDestroy` and `CmiCounterDestroy` complete when every attached process's balance is zero
   (10.1), whatever order its registration and detach notice arrived in, **and every contribution
   those processes made has landed**.
   - Balances alone are not enough. *Detaching* waits only for local completion, and the detach notice
     travels on another channel than the process's last signal (an urgent message, the IPC pool,
     another LCI device), so it can arrive first. Freeing the index then would let that signal
     *decrement* the index's next counter, and the program could free the memory under a *put*.
   - So each detach notice carries, per counter, the number of contributions the process made
     through targets of the region, and the owner waits until that many have reached the counter.
     The owner derives the landed count from the counter itself: the sum of N over the rounds armed,
     minus the word. No contribution pays for it. *Puts* without a counter are counted per region
     through their QD-kind signal (5.5). This is also the accounting of M2b's migration protocol (10.3.1,
     steps 2-3).
   - In Charm++ the owner also waits until the landed counts reach what its origin objects' replies
     report (step 2), per counter in contributions and per region in *puts* without a counter (under
     M2b also until the staged transfers they report have been applied). Converse keeps both landed
     counts, and reconverse#361 (R) added `CmiCounterLanded` and `CmiRegionLandedUncounted` to read
     them. The owner's waits then do not depend on process notices, and a process's registration serves
     only for access: the network key and the shared-memory mapping.
   - **Transfers that named the counter in `.local`** (source completion, 4.5) are counted in the
     counter's landed count as contributions are, but no notice or reply reports them. So the destroy
     of a counter named in `.local` also waits until those transfers have completed: the counter's owner,
     the object that issues them, counts the transfers that name the counter in `.local`, and the wait compares the landed count with
     the replies' sum plus that number. Without it the Converse destroy would run at once, and a
     completion after it would write to the freed counter (milestone M2a; plan item (c), from Ritvik's
     review of #4391; M1's rule that the application waits for them is removed).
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
     - A stencil whose 6 ghost faces are pieces of one allocation (3.3) has one region and is not
       affected; its destroy may be called at any time after step 1.
     - A stencil whose 6 ghost faces are separately allocated buffers has 6 regions sharing one
       counter with N = 6. When one neighbor changes at a refinement, the owner destroys that face's
       region in the code that runs after the step's 6 faces have arrived. Destroying it right after
       sending its own faces, while that step's counter has not fired, breaks the rule: the other 5
       faces' contributions bring the landed count past what the old neighbor reported, the destroy
       completes, and the old neighbor's last face can land in memory the application has freed.
     - The same holds for per-neighbor buffers in adaptive codes (one buffer per neighbor at each
       level, one counter per step) and per-partner receive buffers that change at domain
       decomposition.
     - Exact accounting per region and counter would need each signal to name its region, and holding
       a region's destroy until its shared counters are destroyed would keep its memory as long as the
       counter lives. Neither is done until an application needs to destroy a region in mid-round.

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
  waits only for the entry method that is running. On recharm this holds only for the first hop: a message
  the location manager forwards or re-sends goes without the option (open question 14). The location
  manager's own messages (`requestLocation`, `updateLocation`, `immigrate`) are expedited for this reason.
  Phase 4 sends the detaches and access updates of 10.2 and 10.3 to an array element's `[expedited]`
  control entry method, and an expedited message stays expedited when forwarded (M2a; open question
  14); to other objects they are urgent Converse messages, and so are the replies and acknowledgements,
  to the owner's PE. `CkChannel`'s control messages are urgent since #4393.

### 10.3 Migration and other events that invalidate targets

Phase 4 migrates an owner with its regions and counters, and an origin with its targets, at one kind
of point only: a load-balancing step that the element joined with a blocking `AtSync` (milestone M2a;
Kale, 2026-12-08). At such a step the element is stopped. Work it began before the step, a transfer
in flight or a round partly filled, holds its migration until the work completes (Q53, Kale,
2026-12-09), so the runtime holds no *puts* to it and stages nothing. Any other migration of an
element that owns live regions or counters, or holds attachments, requires the application to tear
them down first (10.2). Migration at any time, with the protocol adapted from `CkChannel`'s (#4312;
Appendix A.4.9) that closes the origins' direct access and stages their transfers, was built in
milestone M2 and is kept as a possible later step, milestone M2b (10.3.1), not part of phase 4. Kale
(2026-12-08): M2b would add little, since a migration that the system starts can ask the element to
tear down and migrate it after its callback.

Status: M2a merged as charm#4437 (2026-12-09), with the automatic synchronized resume of step 5
(Q34). As merged, M2a aborted at the step for work in progress; the holds below replace those aborts
in charm#4448 (open). The anytime protocol is on branch `persistent-m2b`.

**The rule.** An array element that owns regions or counters not yet destroyed, or holds attachments
(targets it has used since its last migration), migrates only at a load-balancing step that it joined
with a blocking `AtSync()` (not `AtSync(0)` or `AtSyncStart(0)`, and with `+LBAsync` off), and only
by the migration the balancer ordered for that step. Every element of its location record (bound
arrays) must be in the step. At its `AtSync` the program promises:
- no destroy of the element's regions or counters is in progress;
- no object uses its targets, or targets of its regions, and the element uses none of its own
  targets, from the step until the step's `ResumeFromSync`; transfers issued before the `AtSync` may
  still be in flight;
- for an owner, each round that its counters receive from other objects is complete, or has at least
  one contribution landed (one the owner made itself before `AtSync` counts). This is limit O5 of the
  internals chapter (Q54): a round with nothing landed and a transfer into it in flight is not seen
  (Not seen, below).

**Holds.** When the balancer orders the element's migration, the runtime looks for work in progress.
Each of these holds the migration, with one hold per location record:
- the element's transfers in flight as an origin (`CmiAttachmentInFlight`, reconverse#361), including
  a `.local` transfer not yet complete;
- a round that has *fired* and whose action has not started (`CmiCounterActionPending`);
- an action of one of its counters queued at the counter's priority (5.3) and not yet run;
- a partly filled round: a counter whose value is neither the N it was last armed with nor 0.

The hold is the generic migration hold that `CkChannel` uses (10.3.1; Appendix D, migration hold):
the migration is deferred, and the balancer treats the element's arrival as late, so a step resumed
together waits for it. The runtime looks again after a queued action runs, after a counter *fires*,
and by a poll while any hold exists, which starts at 0.05 ms and doubles to 1 ms, for causes with no
event (a transfer's completion, a round of a counter without an action). Each hold is counted for
quiescence detection. A hold that persists prints one warning line per PE, first after 5 s and then
every 10 s: the count of held elements and the first three with their causes. A partly filled round
completes only with contributions issued before the step. One that an object sends after its own
`AtSync`, for example from its `ResumeFromSync`, can never arrive, so the step then waits forever, and
the warning says so.

**Aborts.** Each of these aborts with a message naming the element:
- a migration outside such a step;
- a destroy of its regions or counters in progress at the step;
- work that arises in `ckAboutToMigrate`, which runs after the holds were checked: a destroy, a
  transfer still in flight when the element is packed, or a transfer that completes a round or leaves
  one partly filled;
- a destroy of an owner's region or counter, or the deletion of a single owner element, between its
  arrival at the step and its `ResumeFromSync` (Q36, Q41); a destroy that another object requests
  waits in the owner until then, and destroying the whole array is allowed;
- a target that arrives late, or a step that involves such an owner and is not resumed together
  (step 5);
- an element of the location record (a bound partner) that did not join the step with a blocking
  `AtSync()`; the abort names it (Q38).

**Not seen.** The runtime cannot see an owner's round with nothing landed and a counted *put* already
in flight (the halo shape: a neighbour *puts*, then both call `AtSync`; a counter of 1 fed by one
remote origin). The counter's value is still N, as if the round had not begun, so nothing holds, the
owner migrates, and the transfer reaches the old PE after the pack: it writes freed memory for a
region of the element's own memory, it aborts when it finds the counter ended, or the round at the new
PE never completes, with no message. Nor can the runtime see a *put* without a counter in flight from
another process to the owner (it lands in the old region, whose memory stays until the origins'
access updates detach them, and is lost), or an action queued for an object on another PE. The
program must avoid these, by the owner rule above. Planned (Q54): a drain at the step, before the
decision's migrations are packed, that waits until every counted transfer issued before `AtSync` has
landed. Converse already counts each transfer at issue and at landing for quiescence detection, so
the drain costs one more reduction per step when the family is in use. It changes the load-balancing
step, so it is to be designed with the load-balancing work. It would remove the owner rule.

**The protocol at a step.**

1. **The holds and the checks** (above), at the old PE, before the element is packed.
2. **The owner's pack.** Each region's contents are found live or dead (Dead contents, below). The live
   contents of a `CkRegion::alloc` region are copied for the pack. The old Converse region is
   destroyed (`CmiRegionDestroy`; it completes once the origins' access updates have detached them,
   step 4), and each counter's state is written and the counter ended (`CmiCounterMove`,
   reconverse#361): its count, its N and its round number. `CmiCounterCreate` cannot express a round
   in progress (it needs n >= 1 and starts the round at n), hence the separate calls. By the holds, no
   contribution that the runtime can see is pending, so no landed count travels. The owner's epoch, the count of its migrations,
   is incremented. Its records travel with it: its incarnation, its origin objects, and its region and
   counter ids. A target's region and counter belong to one owner object, and `target()` aborts
   otherwise, since a counter shared with another object's region would not migrate with it.
3. **At the new home.** Each counter is made in its state (`CmiCounterCreateFrom`); a `CkRegion::alloc`
   region is allocated again, with its contents if they travelled. For a region of user memory the
   application calls `r.reopen(buf)` in the owner's PUP routine, after unpacking the buffer: one call
   per region, named after `CkChannel`'s `reopen(new_dst)`, which its users call in their `pup`. A region
   not reopened, or a region or counter whose handle was not PUP'd, aborts.
4. **The access update.** The owner sends each of its origin objects an access update with the new
   epoch and, per target, a new `CmiTarget` made from the new region and counter. To an array element it
   is an `[expedited]` array message, which the location manager delivers wherever the element is and
   which stays expedited when forwarded (open question 14); to a group branch or a chare, an urgent
   Converse message to its PE. The origin object takes the new access when the update's epoch is newer
   than its record's: an attached record detaches its old handle (which lets the old region's destroy
   complete), its count of transfers restarts at 0, and it *attaches* again at its next use. It then
   answers with an acknowledgement, an urgent Converse message to the owner's PE. A target the owner
   makes after its migration carries the new epoch, so a copy that reaches its origin before the update
   gives the record the new access, as the update would, and the update then finds it current.
5. **The step's resume.** The owner's arrival is reported to the load balancer only once every origin
   object has acknowledged its update. With a resume that waits for every PE's arrivals, no object's
   `ResumeFromSync` runs before every origin holds the new access. That synchronized resume is turned on
   automatically for a step that involves such an owner (Kale, 2026-12-08, Q34): each PE sets one bit
   when it has an element that owns live regions or counters whose targets other objects hold; the bit
   travels on the balancer's existing gathered data (CentralLB's statistics message, the reductions of
   TreeLB and the distributed balancers), is ORed at the central or root PE and returned with the
   decisions, and a step with the bit set resumes every PE together; other steps are unchanged. Without
   it each PE resumes when its own share of the step is done, which an origin's PE can reach before the
   owner's update. As built so far, a balancer that does not gather the bit (a TreeLB step that balances
   only within subtrees, HybridBaseLB) aborts such an owner's migration unless `+LBSyncResume` is given.
   A group branch or chare origin is not stopped by the step; the program keeps it from using the
   targets until the step is over.

No step depends on the order in which two messages arrive (Appendix A.4.4): a target copy and an access
update carry epochs; the next migration's update follows the step's resume, which follows every
acknowledgement of this one; and a destroy's detach, sent after the resume, finds the record with the
new access.

**Dead contents** (Kale, 2026-12-04; opt-in, Q27). By default a `CkRegion::alloc` region's contents
travel at every owner migration. With `CkRegion::SkipDeadContents`, given at the region's creation (the
name is open), the program declares that the region only receives transfers whose data the round's
action uses before the counter is *re-armed*. The migration then leaves the contents out while they are
dead, that is when all of these hold:
- every target made for the region names a counter, and at least one target was made;
- each of those counters has been *re-armed* at least once (an `AutoRearm` counter at each round), and
  nothing has landed since its last *re-arm* (no *put*, *signal* or `.local` completion): its value
  is still the N it was armed with. A round that *fired* and was not *re-armed* keeps the contents.

The new PE's memory is then unspecified (error-checking builds fill it with 0xdb, so that a program that
reads it shows). The runtime never carries a region of user memory; the owner's PUP routine asks
`r.contentsLive()`, which applies the same rule, and leaves the buffer out when it returns false. The
flag is opt-in because a region that the owner writes itself, for origins to read with `CkGet` through a
counted target, breaks the rule's assumption that the origins' transfers are the region's contents.
`CkChannel::unseenBytes()` does the same job for a channel's one buffer.

**An origin that migrates** does so at a step with none of its transfers in flight, since the pack frees
its sources and destinations: a transfer in flight holds its migration until it completes (Holds,
above), as `CkChannel`, which allows migration at any time, holds the sending element's migration while
a *put* is in flight (10.3.1). Before the
object leaves, its attachments in the old process are detached without a callback; Converse sends the
process's notice when its last attachment to that region or counter goes. The object's records of its
targets (state, `CmiTarget`, epoch, transfer counts) travel with it, and it *attaches* again at its first
use in the new process. A detach on its way follows the object through the location manager, and the
reply covers the transfers it made from the process it left (10.2, step 2). A local counter migrates
with the object: its value and action are PUP'd, and since no transfer is in flight, none of its
contributions is pending.

**Every other migration.** `migrateMe`, `ckMigrate` and an asynchronous step (`+LBAsync`, `AtSync(0)`,
`AtSyncStart(0)`) of an element that owns live regions or counters or holds attachments abort, saying to
tear down first: destroy its regions and counters, wait for the destroy callbacks of those whose targets
it holds (their owners' destroys end its attachments, 10.2), migrate, and set up again. An element whose
records hold no attachment (targets never used, or not used since the migration that detached them)
migrates as before. A migration that the system starts outside a blocking step, such as evacuation or an
asynchronous balancer, can ask the element to tear down and migrate it after its callback (not built).

**Cost.**
- *With nothing migrating.* `CkPut` adds to `CmiPut` a few loads, a test and an add, with no message, no
  scheduler entry and no comparison of the running object, plus Converse's two atomic operations for a
  transfer that completes after the call (`CmiAttachmentInFlight`). Measured with `putcost` in M2, whose
  data path M2a keeps: `CkPut` minus `CmiPut` was about 2 ns per *put* within a process and under 13 ns
  between processes on Anvil. For comparison, `CkChannel`'s *put* tests the channel's state twice, raises
  and lowers the sending object's migration hold and records a sequence number: tens of nanoseconds
  against a *put* of 1-3 us (leanmd 16x8x8 without load balancing ran 2571.6 ms per step with channels
  against 2587.5 with zero copy, one pair of runs, 2026-10-20).
- *Per migration.* Two messages per origin object, the access update and its acknowledgement, which the
  step's resume waits for; per origin process, Converse's detach notice for the old region and a
  one-way registration at the next use; for a `CkRegion::alloc` region whose contents are live, a copy of
  them at the old PE besides the pack's. A teardown and setup by hand cost about the same. Measured in
  M2a on a laptop (one process, 4 PEs, three origin objects, `region_migrate -measure`): the wait for
  acknowledgements was 8-23 us (mean 12) and the re-attach 14-63 us from the owner's arrival; a round
  with a step took about 70 us against 5 us without. M2a has not yet been measured on clusters. M2's
  anytime protocol (10.3.1), on two CPU nodes (production build, 2026-12-07), measured the owner's wait
  for its origins' replies at 20-109 us on Anvil and 28-148 us on Delta for 1 to 16 origin processes,
  and the re-attach after the access update at 17-60 us on Anvil and 20-80 us on Delta.
- *Break-even.* If a round saves s per contribution and a migration costs S, the persistent family pays
  when objects stay in place for more than S/s rounds. For s, Aditya measured 3-10 us for device *puts*
  against `nocopydevice`; with S in the tens of microseconds measured above, S/s is a few rounds to a
  few tens, against load-balancing periods that are usually longer.

**The cases.**

1. **Migration at a collective point** (`AtSync` with a blocking resume): the protocol above.
2. **Migration at any time** (`migrateMe`, which Enzo-E uses; balancers without a blocking `AtSync`,
   such as Aditya's `+LBAsync`; Quinoa's non-blocking load-balancing mode; evacuation): the application
   tears down first, or, later, M2b (10.3.1).
   - **A change of partners is not a migration.** At AMR (Enzo-E at every adapt phase, SpECTRE, Quinoa's
     `resizePostAMR`) and at ChaNGa's domain decomposition, the application destroys the regions and
     counters it no longer needs (10.2), creates new ones and sends new targets. Each new origin object
     *attaches* at its first use, and Converse sends one registration per process and region.
3. **Events that invalidate every target**, i.e. disk checkpoint followed by restart.
   - The protocol cannot run after a restart.
   - The user tears down before checkpointing. Whether a restart on the same number of nodes could
     keep targets is deferred.
   - Phase 4 writes regions, counters and targets into a disk checkpoint as torn down (M1). A program
     that continues after the checkpoint keeps its regions; in a restarted one, a target, region or
     counter restored from the checkpoint aborts when used, and the program must run setup again.

Two further items:
- **Shrink and expand (rescale).** A new implementation (Aditya's) readjusts runtime structures in
  memory without checkpoint and restart. After a shrink or an expand, PE and process numbers change, and
  targets and attachments name the owner's process and PE, so every target is stale (Kale, 2026-12-08,
  Q35; open question 6).
  - In the first deliverable, a rescale requires all regions, counters and targets torn down, and the
    rescale refuses to start otherwise.
  - Later, once M2a is in, a rescale rewrites every origin's access with M2a's access-update machinery
    (step 4): each owner, after the rescale, sends each of its origin objects new `CmiTarget`s under a
    new epoch, and each origin *attaches* again at its next use, as after an owner's migration.
  - On expand, new processes and their host peers must map each other's IPC segments before same-host
    *puts* work.
- **One hook for the remaining cases** (proposed). Each object has a generation number that increases
  whenever its targets become invalid. The runtime tells the application which objects are affected:
  all of them after a restart. The application then re-runs setup for those objects.

#### 10.3.1 Later option (milestone M2b): migration at any time

Not part of phase 4. This protocol was implemented in milestone M2 (2026-12-07) and measured (10.3,
Cost), and is kept on branch `persistent-m2b` as a possible later step; phase 4 ships M2a (10.3). It
lets an owner or an origin migrate at any time while its regions, counters and targets are live, so the
application never tears down for a migration.

The runtime holds the *puts* to an owner that migrates, with the protocol of the device channels
(`CkChannel`, #4312; Appendix A.4.9), adapted. The protocol was built for one origin per channel with
a release credit. A region has no credit (W1) and a counter may have many origins, so parts of it change
for the family: who is closed (step 1), what the reply carries and what the owner counts (steps 2 and
3), how a staged *put* travels and what happens to *gets* and signals during a migration (step 4), and
how messages reach the owner and its origins (step 5). M2 built it in Charm++ for host memory.

**The protocol.**

1. **Close.** Before an owner object leaves, the runtime sends a close to each of its origin
   objects: those of the targets of each region the object owns, and of its counters' counter-only
   targets (a `CkSignal` in flight would otherwise *decrement* the old process's slot after the counter
   left). The owner knows them from its list of origin objects (3.3), and each close reaches its object
   through the location manager wherever the object is. A list of processes built from Converse's
   registrations would not do: it misses processes whose registration is still on its way (10.1), so a
   migration could free a buffer that a *put* from such a process then lands in.
   - Origins in the owner's own process are closed too. Converse counts no in-process transfer in
     flight: it checks the region before it copies, so a destroy that completes during the copy is not
     caught (reconverse include/conv-region.h:30-32). The close runs as an entry method on the
     origin's PE, so once it has run, no copy into the region is running there. Origins in other
     processes of the host are counted in flight since phase 3, as network origins are. Device *puts*
     land on a stream and can be in flight from any origin (phase 6).
2. **Reply.** Each origin object stages its later transfers to this owner (step 4), detaches its
   attachments with `CmiDetachTargets(a, n, done, arg)`, and replies from `done` with what a detach reply
   carries (10.2, step 2): per target, the transfers it has issued through it (a batch of k same-host
   device *puts* has weight k), and the staged transfers it sent. `CkChannel`'s acknowledgement names
   the sender's last *put* by its sequence number instead, which works only because the credit allows
   one *put* in flight per channel. Converse's existing detach does what a separate close call would
   do, so Converse needs none.
3. **The migration.** The owner waits for every reply, then until the landed counts reach the sums
   the replies report, as a destroy does (10.2, step 3): per counter in contributions (the sum of N over
   the rounds armed, minus the counter's value), and per region in *puts* without a counter; until
   the staged transfers they report have been applied; and until every transfer that named one of its
   counters in `.local` has completed (10.2, step 3). It also waits for a destroy of one of its regions
   or counters that is in progress to complete. A *put* with signal names only its counter
   (5.5), so a count of *puts* per region is not available. For those sums to be complete, a target's
   region and counter must have the same owner **object**, and `target()` aborts otherwise (in every
   milestone); 3.2's "same owner PE" is not enough, since a counter shared with another object's region
   would not migrate with it. The shared-counter rule of 10.2 cannot help here: the application chooses
   when to destroy, but a migration can come at any time. Then the object is packed, and the old
   Converse region and counter are destroyed.
   - The owner also does not migrate while a round has *fired* and its counter's message has not been
     handled. That message waits in the old PE's queue, for example behind the entry method that packs
     the object, and its handler calls the owner's entry method directly (5.3). The migration waits for
     that handler, as `CkChannel` holds a migration for a read in flight.
   - Data that landed in a round that has not *fired* yet is in the region's memory, and the counter's
     state travels with the object's PUP: its count, its N and its round number (`CmiCounterMove`,
     `CmiCounterCreateFrom`, as in 10.3, steps 2-3). The dead-contents rule of 10.3 decides whether a
     region's contents travel, with two more conditions while origins stage: no staged contribution has
     been applied since the last *re-arm*, and for an `AutoRearm` counter the last action ran in the
     round's own scheduler entry (its message not queued).
4. **Transfers during the migration.** A transfer through a target whose origin object has replied
   does not go to the owner's memory directly.
   - **Host memory.** A *put* travels as a message that carries the data, to the owner
     object through the location manager, wherever it finds the owner: at its old home before the pack,
     or at its new home. The owner copies the data into the region and counts it with
     `CmiCounterContribute`, a contribution made on the owner PE without a transfer, which
     reconverse#361 (R) added. The origin's source is free when
     `CkPut` returns, so a staged *put* never delays the origin's migration, and two objects that *put*
     to each other and migrate together do not wait for each other. The owner is not held for a read.
     Announce-then-read (`CkChannel`'s protocol, 8.2) would be a later optimization for host memory, to
     be adopted only if measurement shows that staged *puts* matter. In M2's runs (10.3, Cost) each
     origin staged about 1 to 2 *puts* per migration.
   - No order is kept between staged *puts* and later direct ones. By W1 an origin *puts* into a
     piece again only after the program's logic says the owner is done with it. For a counted *put*,
     that logic follows the round's action, which runs only after the staged *put* has been applied.
     For a *put* without a counter, the owner learns that it landed only from quiescence detection or
     from the destroy, and both count a staged *put* until it is applied. (`CkChannel` needs the order
     because it tells a sender that attaches again whether the buffer is free, and that reply can
     overtake an older staged *put*.)
   - **Device memory (phase 6).** A message would need a device-to-host copy, so the staged *put* would
     keep `CkChannel`'s staging buffer, announcement and read. The origin's process copies the source
     into a staging buffer on the producing stream, releases the source once that copy has read it, and
     announces the staged *put* to the owner object at once, with no release credit (4.9, pattern 3).
     The owner reads it where the announcement finds it, at its old home or its new one, and the read
     holds the owner in place until it completes, as `CkChannel`'s does (`onAnnounce` starts the read
     without checking for a closing). Staged *puts* are read in order (announce-then-read, 8.2). A *put*
     is held at its origin, with its source in use, only when staging cannot allocate.
   - A `CkSignal` made while staging is a contribution with no data: it travels as a staged message
     with no data, which the owner applies as a contribution.
   - A `CkGet` made while staging travels as a request to the owner object, through the location
     manager, and the owner answers with the piece's bytes wherever the request finds it: at its old
     home before the pack, or at its new home after its arrival. A `.local` counter or `.done` callback
     completes when the answer has been copied into the destination. Until then the *get* holds the
     origin's own migration, since its destination is in the object, but the owner answers without
     waiting for its own migration, so no wait spans two migrations. A *get* that waited at the origin
     for the access update (step 6) instead would hold the origin's migration on the owner's: two
     elements that read each other's regions and migrated together deadlocked that way, in 2 of 10 runs
     under `+randomized_msgq` in M2's tests. `CkChannel` has no *get*, so its protocol had no rule for
     this.
   - **Targets made while the owner closes** (in an action that the wait lets run, or in
     `ckAboutToMigrate`) are flagged, so that an origin that has no record of the target yet stages
     too; the owner records them as any other, so the access update reaches them. A target copy made
     after the migration carries the newer epoch and acts as the access update would (10.3, step 4).
   - **A migration that ends without its pack.** A migration dropped after its closes (a balancer's
     migration that cannot be admitted) or deferred to the element's next safe point leaves its origins
     staging until the element migrates: their *puts* and signals travel as messages and their *gets*
     as requests, which the owner answers with the data.
5. **Reaching the objects.** A target names its owner by process rank and counter index, which a
   migration makes stale. So a `CkTarget` also names the owner object and the origin object (3.2), and
   the messages that must find an object that may migrate (close, staged transfer, a *get*'s request,
   access update, detach) are sent to it through the location manager: for an array element, to an
   `[expedited]` control entry method; for another object, as an urgent Converse message to its PE
   (10.2). The answers (an origin's reply to a close or a detach, the acknowledgement of an access
   update) are urgent Converse messages to the owner's PE named in the message they answer: the owner
   does not migrate while it waits for them. In `CkChannel` the resolve and the staged announcements go
   to the element's entry method `ckDeviceChannelControl`; the closing, its acknowledgement, the
   resolution, the credit and the read's completion are Converse messages to a known PE.
6. **At the new home.** As in M2a (10.3, steps 3-4): the owner's PUP routine calls `r.reopen(buf)`, and
   the owner sends each origin object an access update with the new `CmiTarget`. Each origin object
   stages until the update arrives, then *attaches* again at its next use and *puts* directly.

No step may depend on the order in which two messages arrive (Appendix A.4.4). `CkChannel` numbers its
closings and resolutions with epochs and generations for this. M2b numbers an owner's migrations with
an epoch: a close for the next migration, or a detach, can overtake an access update, and the origin
then ignores the update. A detach and a close of one target are each answered, and the counts restart
at each reply, so no transfer is counted twice. The control messages must not wait behind queued entry
methods (10.2, Appendix A.4.8): the closes and updates go to the `[expedited]` control entry method, the
envelope keeps the option on forwarded hops (open question 14), and `CkChannel`'s control messages are
urgent since #4393.

**An origin that migrates at any time** does not migrate while one of its own transfers is in flight,
since the pack frees its source. `CkChannel` raises the sending element's migration hold on every *put*
and restarts the deferred migration with a message when the hold returns to zero. Converse lowers its
counts in its own completion code, which has no record of the Charm++ object, so M2b instead has
Converse count the transfers in flight per attachment (`CmiAttachmentInFlight`, added in
reconverse#361; two atomic operations per transfer that completes after the call returns), and the
origin's migration checks that count, the *gets* still waiting for their answers and the detach and
close callbacks pending, and looks again every 50 us until all are zero. The rest is as at a step
(10.3, "An origin that migrates").

**Cost of M2b per migration.** Three messages per origin object: a close, a reply and an access update;
the *attach* at the origin's next use is Converse's one-way registration, one per process. `CkChannel`
sends four per channel: closing, ack, resolve, resolution. They run in parallel across neighbors, plus
one message for each host *put* or signal staged during the migration (for a device *put*, a copy and a
read), and a request and an answer for each *get* made during it. The measured waits are in 10.3, Cost.

### 10.4 Automation, later

The runtime handles migration at load-balancing steps (10.3). What is left to the application:
- any other migration: tear down first (10.3, "Every other migration"), unless M2b is built later
  (10.3.1);
- a rescale, in the first deliverable: tear down first (10.3, "Shrink and expand");
- a change of partners: destroy, create and send new targets. A helper comes after one or two
  applications have done it by hand;
- restart (10.3, case 3). Re-creating regions and counters through PUP of `CkRegion` and `CkCounter` is
  clean only for runtime-allocated memory; user memory must be bound again.

### 10.5 Advice for the manual

"Use the persistent family when an object exchanges data with the same partners for many rounds. Make each
target for the object that will use it; only that object may use it. Migration needs one call from you: in
your PUP routine, after unpacking a buffer that a region names, call `r.reopen(buf)`; regions the runtime
allocated need nothing. An object that owns regions or counters, or has used targets, migrates only at a
load-balancing step that it joins with a blocking `AtSync()`. You need not wait for your transfers or
your rounds before `AtSync`: work in progress delays the migration until it completes. Do not use
targets until `ResumeFromSync`, and have no destroy in progress. As an owner, at your `AtSync` each round
that other objects feed must be complete or have at least one contribution landed. A round that
completes only with a contribution sent after its sender's `AtSync` never completes. For `migrateMe`, `ckMigrate` or
asynchronous load balancing, destroy them first and set them up again after the migration. A migration
costs two messages per origin object, so objects that migrate at nearly every step gain less. Give
`CkRegion::SkipDeadContents` to a runtime-allocated region that only receives transfers, so that its
contents do not travel between rounds. When partners change, as after mesh refinement, destroy the old regions and send new
targets. Before deleting an array element, destroy every region and counter whose targets you gave it,
or wait for their destroy callbacks; deleting it earlier aborts. Destroying a whole array needs none of
this. Readiness is your responsibility: follow one of the patterns in 4.9."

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
- in Charm++, a migration of an element that owns live regions or counters, or holds attachments,
  aborts outside a load-balancing step joined with a blocking `AtSync`, and at such a step for a
  destroy in progress, for work that arises in `ckAboutToMigrate`, for a destroy or single-element
  deletion between an owner's arrival and its `ResumeFromSync`, for a step not resumed together, and
  for a bound partner that did not join; also a region of user memory not reopened in the owner's PUP
  routine (10.3). At such a step, a transfer of its own in flight, a *fired* round whose action has not
  started, a queued action, a round partly filled and a `.local` transfer not complete do not abort:
  they hold the migration, with a warning if the hold persists (10.3, Holds);
- in Charm++, deleting a single array element that holds targets of live regions or counters aborts,
  naming the element and the owner: at the deletion for a target it has used, and at its home, when
  the owner's detach or access update finds it deleted, for one it never used (10.2, step 2);
- a *put* through a target restored from a disk checkpoint (10.3, case 3) aborts;
- **re-arm legality**: *re-arm* before the round's action has started aborts (4.2). It compares two
  integers that only the owner touches, and a premature *re-arm* would push the counter's one message
  while it is still queued, which corrupts the owner's queue;
- within a process, a *put* through a target whose counter has been destroyed aborts: the generation
  is on the line the *decrement* writes next.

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
- **Not caught by either check:** a *put* that lands after an automatic *re-arm* while the owner still uses
  the data. That is why *re-arm* is explicit by default (4.2).
- **Attach checks**, at a target's first use.
  - The source's memory kind matches the declared kind.
  - The layout fits inside the region.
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
| `nocopypost` | kept, for receivers that can choose a buffer only after seeing the message, or that can take the data only later (the buffer is in use, or memory is short). Since #4285 (merged 2026-11-18) the runtime registers the posted buffer for each message and releases it after, so `deregMode` has no effect there; one registration kept across messages is a region. Tickets are proposed below. |
| direct API (`CkNcpyBuffer` get/put) | region + `CkPut`/`CkGet` with N = 1 counters; kept as a thin compatibility layer |
| `CkDevicePersistent` | removed by #4312, with no compatibility layer; `CkChannel` replaces it, and CkDyn's persistent device buffers run on the channels' transport |
| reconverse persistent | removed; NAMD moves to the persistent family (12.3) |
| CkDirect (removed 2018) | region + `CkPut` + N = 1 counter |
| `+ipc`, `+gpushm` | transport choices made by the runtime; options stay for tuning |
| `CkChannel` (#4312, device memory) | kept, with no change for its users; moved onto code shared with regions in phase 4, and rebuilt on a device region, a counter and a release credit in phase 6; see below |

G5 holds only after phase 8. Until then the API surface grows: the persistent family is added,
while `nocopypost` and the direct API remain. The intended deprecation order is:
1. the reconverse persistent API, removed once NAMD moves (phase 8);
2. the direct API, deprecated once its compatibility layer over regions passes its tests, and removed a
   release later.

**The Post API's tags.** The post entry method names an incoming array with `CkMatchBuffer(post, i,
tag)`, and the receiver supplies the buffer with `CkPostBuffer(buf, size, tag)`, then or later, from
anywhere on the same PE (tested on reconverse by tests/charm++/zerocopy/zc_post_async, which posts both
from a later entry method and before the data arrives). Meanwhile the data waits at the sender: its
buffer stays in use, and its completion callback waits too.
- The runtime keeps the matched requests and the posted buffers in two tables per PE, keyed by the
  integer tag alone (ckrdma.C:2059-2150). A tag must therefore be unique among all Post API users on the
  PE with a transfer in flight: every chare there, and libraries.
- A second match or a second post with a tag already in its table aborts. A match by one chare and a post
  by another with the same tag pair up silently, and the data lands in the other chare's buffer.
- Existing code picks tags in ways that collide: the tests use `k * NUM_ARR_ELEMENTS + thisIndex`.
  Until #4304 the manual's examples used constants (22, 60, 61) and CkIO counted its tags from 0 on
  each PE; both now take their tags from `CkNewPostTag()` (below).
- When the receiver posts later, the tag never leaves it: it is chosen in the post entry method and used
  again in `CkPostBuffer`. So, proposed: `CkMatchBuffer(post, i)` returns a ticket and
  `CkPostBuffer(buf, size, ticket)` takes it; no tag is needed. Tags remain only for posting before the data
  arrives (CkIO's pattern: the receiver puts the tag in its request, and the data message brings it
  back). Those tags come from a per-PE allocator, `CkNewPostTag()`, which CkIO uses too. The allocator
  exists since #4304 (ckrdma.C): it hands out the negative tags in turn and leaves 0 and up to
  applications that pick their own.
  Error-checking builds record which chare matched or posted each tag, and abort on a pairing across
  chares.

**The device channels** (Appendix A) merged first, as `CkChannel` (#4312, 2026-11-25), with this
design's names: `CkChannel`, `CkPut` with `CkPutOpts`, `CkMem`, `attach()` and `destroy(cb)`. They have a
transport of their own for now. A channel is a region with one piece plus a counter with N = 1 and a
release credit, and its measured gains come from removing per-message host work, which the persistent
family removes as well. Two transports for device put and notify would undo G5, so `CkChannel` will be
rebuilt on a device region, a counter and a release credit, with no change for its users. That waits
for phase 6: Converse regions hold host memory only until then, and a channel's event carries each
*put*'s length and tag, which a counter's *firing* does not (lengths need variable-size pieces, 4.6, and
a tag needs another word). Phase 4 will move `CkChannel` onto the code it shares with regions, and leave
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
- **The migration protocol**, adapted for regions as the later option M2b (10.3.1); phase 4 migrates
  regions only at load-balancing steps, with an access update and no close (10.3).
- **Its mechanisms**, already part of this design:
  - the cross-host verb chosen per machine (8.2);
  - same-host device *puts* batched with one completion flag (8.2);
  - control messages through the urgent queue (10.2);
  - same-host credits through shared memory (5.3, case b);
  - load-balancer edges keyed by the owner's manager (4.10);
  - the hardware-queue preset (Appendix A.4.10);
  - its IPC mapping table, which becomes *attach* for device regions;
  - its read path, which becomes announce-then-read (8.2).

The rebuild is ours to write and Aditya's to review.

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
- `region_strided`: the three face kinds of 7.1 in every locality.
- device variants of the first two on Delta.

Migration (10.3), in Charm++: host-memory test programs in `tests/charm++/persistent`, since chantest
needs CUDA and no CI job runs CUDA programs (M2a):
- `region_migrate`: owners and origins in several processes migrating at load-balancing steps
  (`AtSync`, `RotateLB`), every byte checked after each step, the aborts of a migration outside a step;
  `-measure` gives the owner's acknowledgement wait and the origins' re-attach (10.3, Cost);
- `region_contents`: each condition of the dead-contents rule with `CkRegion::SkipDeadContents`, and,
  without it, contents that travel;
- `region_errors`: each abort of 10.3, and (charm#4448) `partly_filled`, a round that never completes,
  with its warning; as merged in M2a it also tested an origin with a transfer in flight at its step,
  which then aborted;
- `region_holds` (charm#4448): modes `queued`, `partial` and `inflight` under RotateLB,
  GreedyRefineCentralLB, a three-level TreeLB, +MetaLB and DistributedLB; each checks that the
  migration happened after the cause cleared, that the bytes and rounds are correct, and that the hold
  counts balance. `partial` and `inflight` depend on timing, so `make test` accepts zero holds for them
  and `make test-holds-timing` runs them strictly with 2 processes;
- the cost with nothing migrating: `putcost` (`benchmarks/charm++/persistent`), `CkPut` against `CmiPut`
  on the same path, interleaved (10.3, Cost); and leanmd 16x8x8 without load balancing, channels against
  zero copy, repeated in several interleaved pairs (one pair so far, 10.3).
- For M2b (10.3.1), on its branch: several origins *putting* to one owner while it migrates at any time,
  with staged *puts*, and an owner that migrates while a round is partly filled.

commbench additions (patterns, with JSON output as today):

- `halo3d`: 6 faces (2 contiguous, 2 row-strided, 2 element-strided), host and device, sizes from 16^3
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
   Planned in this order (decided 2026-11-30 and 2026-12-01; M2 split into M2a and M2b 2026-12-08).
   Status (2026-12-10): the step before phase 4, M1, R and M2a are merged; the step holds
   (charm#4448) and M3 (charm#4444) are open PRs; the step drain (Q54) is planned; M4 is not started.
   - **Before phase 4:** `CkChannel`'s control messages sent as urgent messages
     (`CmiSyncSendAndFreeUrgent`; charm's reconverse pin includes reconverse#339), in a small PR
     (#4393, merged).
   - **Milestone M1 (charm#4391, merged 2026-12-06):** the whole API for owners that do not migrate, within and across
     processes; SDAG, groups and nodegroups; `destroy(cb)`; quiescence detection; error checks;
     Projections events; checkpoint handling (10.3, case 3); the manual. It needs no reconverse change.
     In M1, migrating an element that owns live regions or counters, or holds an attachment, aborts.
   - **R (reconverse#361, merged 2026-12-04; in charm's reconverse pin since #4406),** written on top of phase 3: moving a
     counter's state (`CmiCounterMove`, `CmiCounterCreateFrom`), `CmiCounterContribute`, the count of
     transfers in flight per attachment (`CmiAttachmentInFlight`), the landed counts
     (`CmiCounterLanded`, `CmiRegionLandedUncounted`), `CmiTarget` at 256 bytes (3.2), and a check that
     a registration or detach notice reaching an owner after its region or counter was destroyed or
     ended by a migration is dropped (10.1).
   - **Milestone M2a (charm#4437, merged 2026-12-09):** migration of owners and origins at
     load-balancing steps joined with a blocking `AtSync` (10.3); M1's abort is kept for every other
     migration. The synchronized resume of a step that involves such an owner is automatic (Q34), and a
     queued action on the owner's PE is dropped if its counter was destroyed (Q25, 4.2). As merged,
     work in progress at the step aborted the migration. M1 and M2a ship in the same release. Measured
     so far: a laptop; Anvil and Delta measured M2 (10.3, Cost).
   - **Step holds (charm#4448, open; Q53):** work in progress at the step holds the migration instead
     of aborting it (10.3, Holds), with a warning for a hold that persists; the owner rule for rounds
     with nothing landed is documented (limit O5).
   - **Step drain (planned; Q54):** before a step's migrations are packed, wait until every counted
     transfer issued before `AtSync` has landed; this removes the owner rule. It changes the
     load-balancing step and is to be designed with the load-balancing work.
   - **Milestone M2b (later option, not in phase 4; branch `persistent-m2b`):** migration at any time
     (10.3.1). Implemented as milestone M2 and measured on Anvil and Delta (2026-12-07), then split off,
     since a migration the system starts can ask the element to tear down first.
   - **Milestone M3 (commbench; charm#4444, open):** the regions version of `halo3d` and `transpose`,
     measured on Anvil and Delta.
   - **Milestone M4 (charm):** `CkChannel` on the shared code (13).
5. **strided layouts** (both sides), staging slots, scatter on the owner PE, per-block *puts*; commbench
   `halo3d` with all faces. Gated on `halo3d` beating messages with the raised eager limit (7.3).
6. **device memory** after the three checks of 8.5, and after finding out whether the slow GPUDirect
   write on A100 and A40 nodes is a node configuration problem (8.2). `CkChannel`'s device paths become
   the family's, and its transport and protocol messages are replaced by a device region, a counter and
   a release credit (13); the cross-host write with a signal is added beside its read. The *firing* through
   a stream wait (open question 16) and graphs (open question 17) are explored here.
7. **messages:** eager default change (after the many-to-one and rate tests); per-pair rings only if a
   gap remains (12.2).
8. **NAMD's PME on the persistent family, then remove the reconverse persistent API;** compatibility
   layers for the direct API and documentation.

## 16. Open questions

1. Counter table: at most 65536 counters per PE (5.1, 5.5). Is that enough for NAMD-scale pencil
   decompositions?
2. The per-block *put* threshold `B_put` (working value 4 KiB, 7.3) is to be measured. Is it a reasonable
   default until then?
3. The ROCm equivalent of the GPUDirect flush (8.4).
4. Names inside the persistent family. Settled: region, counter, target, origin, owner, *attach*, *put*,
   and `destroy(cb)` for the owner's teardown call (3.1, 10.2). `CkChannel`, `CkPut`, `CkPutOpts` and
   `CkMem` merged with the `Ck` prefix (#4312). Settled 2026-11-30: the rest take the prefix too
   (`CkRegion`, `CkCounter`, `CkTarget`); `r.reopen(buf)` after a migration, as `CkChannel` names it;
   `c.target(origin)` for a counter-only target and `r.target(piece, origin)` for a piece whose *puts*
   are not counted (3.3).
5. Migration at any time (10.3, case 2). Settled 2026-11-25: the runtime holds *puts* to an owner that
   migrates, at any time, with the protocol now in 10.3.1, and there is no guard.
   - Answered again (Kale, 2026-12-08): phase 4 migrates an element with live regions, counters or
     attachments only at a load-balancing step joined with a blocking `AtSync`, quiet there and checked
     (milestone M2a, 10.3); any other migration requires a teardown first. The anytime protocol, built
     as M2 and measured, is kept as a later option (milestone M2b, 10.3.1), since a migration that the
     system starts can ask the element to tear down and migrate it after its callback.
   - Changed (Kale, 2026-12-09, Q53; charm#4448): at that step, work in progress holds the migration
     instead of aborting it (10.3, Holds). Open (Q54): a drain at the step for an owner's round with
     nothing landed and a *put* in flight; until then a program rule (10.3, Not seen).
6. Shrink and expand (10.3): are process ranks renumbered?
   - Answered (Kale, 2026-12-08, Q35): PE and process numbers change at a rescale, so every target is
     stale. In the first deliverable a rescale requires all regions, counters and targets torn down;
     later, once M2a is in, a rescale rewrites every origin's access with M2a's access-update machinery
     (10.3, "Shrink and expand").
7. Defer the per-pair ring (12.2) until the eager-limit change has been measured, and build strided
   cross-host *puts* only if commbench `halo3d` shows a gain over messages (7.3)?
8. Receiving in place for `nokeep` entries (12.2): worth the bookkeeping? Measure the copy saved against
   the packets held while a message waits in the scheduler queue, at the raised eager limit.
9. The in-process `nocopy` hand-off (12.1) is chosen by a pointer-to-const parameter in the receiving
   method. Is that an acceptable way to opt in, or should the .ci declaration say it?
10. Lend for update (12.4, postponed to a later pull request): which applications would use it? Candidates are recursive divide and conquer
    (quicksort, its motivating case), a helper that updates a block for its owner, and offload to another
    PE of the same process.
11. Post API tickets (13): replace tags for posting later, and keep tags, from a per-PE allocator, only for
    posting before the data arrives? The current calls would stay for existing code.
12. Strided *gets* across hosts (7.4): per-block reads above a threshold and an owner-side gather below
    it, or none until an application needs them?
13. Charm++ has no detach call (3.3): a process stays attached to a region while one of its objects
    holds an attachment to it, that is until the owner destroys the region, or those objects migrate
    away or are deleted. Is that acceptable where origins change while regions live on, as after AMR?
    Each stale attachment keeps a mapping and a registration until then.
    - Answered (Kale, 2026-12-08) by the deletion rule of 10.2. Deleting a single array element that
      holds targets of live regions or counters aborts, so an origin element is not deleted while it
      holds attachments; only the destruction of its whole array detaches them without the owner's
      destroy. AMR coarsening therefore destroys the regions and counters whose targets went to a block
      before deleting the block, and those destroys detach the block's attachments. An origin object
      that lives on and stops using a target keeps its attachment until the owner destroys the region,
      or the object migrates.
14. Messages that must find an object that migrates (10.3, step 4; 10.3.1, step 5): the staged transfers go to the owner,
    and the closes, detaches and access updates to origin objects, through an entry method of the object
    so that the location manager can forward them. Proposed: make that entry method `[expedited]` and
    send with `CK_MSG_EXPEDITED` (10.2).
    - Checked (Aditya, review of #4323): on recharm a forwarded hop does not stay expedited.
      `CkArray::deliver` calls `recvMsg` with the default options 0 (ckarray.h), `recvMsg` forwards with
      those options, and what the location manager buffered while the element was in transit is re-sent
      with none (`sendBufferedMsgs`, `releaseRetiredMsgs`). A staged transfer is sent while the owner
      migrates, so it would lose the option on exactly the hop that counts.
    - So the option must travel with the message: record it in the envelope (its attributes have one
      spare bit) when the array message is first sent, and put it back into the options wherever the
      location manager forwards or re-sends the message. A re-send by the application starts again from
      its own options. Then `[expedited]` on phase 4's control entry method and on
      `ckDeviceChannelControl`, and, for `CkChannel`, `CK_MSG_EXPEDITED` on the resolve and the
      announcements only when control goes to that entry method, not when it falls back to the
      application's `arrived` callback. Phase 4 plans this for its milestone M2 (15).
    - Implemented in milestone M2a: `msg_prepareSend` records `CK_MSG_EXPEDITED` in the envelope's
      attribute bit `isExpedited`, and `CkArray::sendToPe`, through which every forward and re-send of an
      element message leaves, puts the option back; the persistent family's control entry method
      (`ckPersistentControl`) and `ckDeviceChannelControl` are `[expedited]`.
    - Measure with the deep-queue test (chantest `-d 100` and `-d 400`, `CHARM_CHANNEL_STATS`): how long
      resolves and staged *puts* wait, before and after.
15. *Puts* without a counter at teardown in Charm++ (10.2, step 1). In Converse each origin detaches with
    a completion callback and sends the owner its message from it: one round trip per origin, made by
    the application. Ritvik (review of reconverse#343) suggests that the Charm++ layer make that round
    trip itself, so that applications never see the rule. The owner's process cannot do it alone:
    `r.destroy(cb)` reaches only the processes whose registrations have arrived, and a registration can
    still be on its way. Who knows the origins?
    - Answered (2026-12-01): the owner object. Each target is made for one origin object and cannot be
      handed on, so the owner records its origin objects as it makes targets (3.3). `r.destroy(cb)`
      sends each a detach; each replies from its detach callback with the count of transfers it has
      issued, and the owner waits until that many have landed (10.2). The application sends nothing.
16. A *firing* that starts GPU work without a host launch (8.2; phase 6). Today the action runs on the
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
17. CUDA graphs and HIP graphs (phase 6). A graph records GPU operations once (kernels, copies, memsets,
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
      `hipGraphExecUpdate`) from the migration hooks (10.5). The stream wait's value changes every round,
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

1. **SpECTRE.** It patches charmxi's generated `.def.h`/`.decl.h` files, with one patch set per Charm++
   version (7.0.0, 7.0.1, 8.0.0). `tools/patch_charm_modules.sh` skips the step silently when no set exists
   for the version, and recharm reports 9.0.0. A build against it therefore:
   - loses SpECTRE's limit of 64 nested `[inline]` calls, which guards against stack overflow;
   - fails to compile the message-typed `receive_data`, which only tests use.

   Either charmxi offers an inline depth limit itself, or SpECTRE adds a 9.0.0 patch set.

   **What the limit does** (src/Parallel/MaxInlineMethodsReached.hpp). It is not a depth counter. A
   `thread_local` count goes up on every local inline `receive_data` and is never decremented on return.
   At 64 the call returns true and the count is reset to 0. The patched proxy then takes the non-inline
   branch: the arguments are marshalled into a message and enqueued for the local element through the
   scheduler. So every 64th local inline call on a thread goes through the queue, nested or not. That
   bounds any nesting chain at 64 frames, at the price of an occasional deferral of a call that was not
   nested. Under `SPECTRE_PROFILING` the function always returns true, so every call goes through the
   queue and Projections sees it. Nothing aborts when the limit is reached.

   **Plan.** Adding a 9.0.0 patch set is a simple change for SpECTRE, so we remind
   them. A limit native to charmxi needs more thought. One option is a real depth count: increment before
   the direct call, decrement after it, and enqueue only when the depth exceeds a limit set at run time.
2. **Quinoa.**
   - **MPI.** It needs the `mpi` machine layer: it calls MPI from entry methods (Zoltan2 inside an `[exclusive]`
     nodegroup entry, Omega_h, `MPI_Allreduce`). To run on reconverse, MPI would have to be usable from entry
     methods in a reconverse run (reconverse #318 added interop at startup and exit only).
   - **Plan.** Quinoa will move through MPI interoperability: MPI phases alternate with
     Charm++ phases, and control returns to MPI between them. So its MPI calls have to move out of entry methods
     into the MPI phases. Moving it will need hands-on help from us.
   - **Pinned Charm++.** It is pinned to charm `374907eb8` on branch charm-7.0.1, and its `collidecharm.C`
     patch does not apply to recharm.
   - **Runtime internals.** It writes `chareIdx = -1` in 20 files to work around the 8.0.1 `chare_objs` table.
3. **Enzo-E.**
   - Its CMake requires `charmrun`, which a reconverse build does not have; the workaround is a
     `-DCHARM_RUN` cache setting.
   - It reads `CMK_RANDOMIZED_MSGQ` and `CMK_SMP` from `../tmp/conv-autoconfig.h`; the reconverse build has both.
4. **ChaNGa.**
   - Master already handles builds without `charmrun` (#242).
   - It includes headers from the charm build tree: `$CHARM/tmp`, the cache and `threadsafe_hashtable` directories, and `hybridAPI`.
   - It includes internal LB headers, and requires `CMK_LB_USER_DATA` (the `ChaNGa` charm target supplies it).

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
- **Layouts matter.** Enzo-E's faces and Quinoa's shared nodes are not contiguous, so the layout
  descriptors of section 7 decide whether those codes gain a copy-free path.
- **Partner sets change at AMR and domain decomposition,** not only at load balancing, so rebuilds must be
  cheap (section 10).
- **Migration decides adoption, not just static patterns**. Enzo-E uses `migrateMe`, and SpECTRE,
  Enzo-E and Quinoa change partners at AMR. In phase 4 their objects migrate with live regions only at
  load-balancing steps, and `migrateMe` requires a teardown first (10.3; M2b, 10.3.1, would lift that);
  the measured cost S of a migration, and the cost of a change of partners, decide whether these codes
  gain from the persistent family. A pattern like NAMD's, with fixed partners, does not test this.

## 18. Draft manual section: which call to use when

The text below is meant for the Charm++ manual, as a section "Choosing how to communicate".
- The advice on today's calls is in the manual PR #4287 (section "Choosing How to Communicate").
- The advice on regions and counters goes in with phase 4 (section 15).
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
| The receiver can choose where the data goes only after seeing the message (its size or destination depends on the content), or can take the data only later (the buffer is in use, or memory is short) | **Zero Copy Entry Method Post API** (`nocopypost`, `CkMatchBuffer` in the post entry method, `CkPostBuffer` then or later) | The data lands in the receiver's buffer, at the cost of a round trip for the metadata. It costs about what the Send API costs. Until the receiver posts, the data waits at the sender, whose buffer stays in use. Choose tags no other chare on the PE can use (13). |
| Data that must start and end in your own buffers, repeated with the same partners | today: **Zero Copy Direct API** put or get (`CkNcpyBuffer`), with the handles exchanged once; after phase 4: **a region with a callback** (`CkRegion(buf, bytes, cb)`) for one sender, **a region with pieces and a counter** for several | Against messages plus your own copies, a put is faster from 16 KiB on Delta (1.45x at 16 KiB, 2.31x at 1 MiB, 3.46x at 16 MiB) and from 64 KiB on Anvil (1.33x, 1.69x at 1 MiB, 2.30x at 16 MiB). At 4 KiB and below, plain messages still win (8 B: put 7.4 against 3.8 us on Delta); put with signal (phase 1) removes the acknowledgement behind that. Get and put cost about the same: a get is 2-6% faster on Delta from 4 KiB to 256 KiB, and a put is up to 7% faster on Anvil. |
| Many senders filling one buffer, with one action when all have arrived (halo faces, FFT transposes) | after phase 4: **one counter with N contributions** (put and decrement); today: messages, counted by hand | One scheduler entry for the whole round instead of one per message, and no copies. Every application surveyed in section 17 counts arrivals by hand today. |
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
  region names, call `r.reopen(buf)`. The runtime holds *puts* while the object migrates, at load
  balancing or at any other time (section 10.5). A migration costs three messages per origin object, so
  objects that migrate at nearly every step gain less.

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

Aditya patched LCI on Delta. The patched build is under his home directory there; the branch shows no upstream LCI change.

Phase 1 (reconverse#342, merged into reconverse main as 50612f1; in charm's reconverse pin since
charm#4354) fixes it: LCI's allocator returns a shared empty buffer for 0 bytes
(`AllocatorLCI::allocate`, comm_backend_lci.h). No "CmiAlloc: size <= 0" appeared in its Delta runs.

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

His runtime-managed migration caused most of the bugs and, until fixed, a 1-6% loss in leanmd 16x8x8. The design's
first W4 (tear down and rebuild at AtSync) avoided that protocol. However, the GPU-aware asynchronous balancer on the
same branch (`+LBAsync`) migrates elements while their neighbors keep stepping, with no AtSync, and regions owned by
those elements need a hold on *puts* that the application cannot provide without runtime help.

The family adapted his protocol, with the changes 10.3.1 lists, for migration at any time; phase 4 keeps that as a later
option (M2b) and migrates regions only at load-balancing steps (10.3, W4). In a program with nothing
migrating it costs tens of nanoseconds per *put*. With *puts* batched (A.4.6), leanmd 16x8x8 without load balancing ran
2571.6 ms per step with channels against 2587.5 with zero copy (one pair of runs); the earlier gap there came from the
unbatched copies, not from the protocol. Its ordering holes are fixed in the merged `CkChannel` (#4312).

#### A.4.10 Two smaller items

- The runtime sets `CUDA_DEVICE_MAX_CONNECTIONS=32` before `cuInit`, from `charm_main` before `ConverseInit`.
  Zero-copy leanmd gained about 5% from it.
- On cxi, registering 2 GB or more fails without `FI_RMA_EVENT`.

### A.5 Overlap with our work

- **The same reconverse backend primitive exists twice.**
  - Aditya's b7b5139 (2026-10-19, unmerged) adds:
    - `comm_backend::issueRputSignal` and `setSignalHandler`, whose handler receives (rank, tag, size);
    - `CmiIssueRputSignal` and `CmiSetRputSignalHandler`;
    - `CmiRdmaPutRaw`, a put with no operation record or ack.
  - Ours, 2d674d3 (2026-11-15), adds `issueRputSignal`, a handler receiving (src_rank, signal),
    `isPutSignalCapable` and `getMaxPutSignal`.
  - Both use a 16-bit tag.
  - The step 1 reconverse PR should be one PR that reconciles the two, made with Aditya. His version reports the
    size; ours lets a caller find out whether the backend supports the signal.
- **The device channel (`CkChannel` since #4312) is the device case of G1** (put and notify, N = 1), with credit
  flow control and runtime-managed migration added. The persistent family generalizes it to a counter with N contributions, host
  and device memory, and every locality, and drops the credit by W1. His measurements are the evidence that G1
  pays on devices at small and mid sizes.

---------------------------------------------------------------------------------------------------

## Appendix B. Application surveys (2026-11-16)

Each survey inventories one application's Charm++ and Converse communication calls, read from a clone of its
default branch; nothing was built or run. Section 17 is the synthesis. Within a survey, "B.k.n" refers to
its own numbered categories.

### B.1 ChaNGa

- **App:** ChaNGa. **Repo:** https://github.com/N-BodyShop/changa, master, commit `8fd8207654667b086c368b73a4002ba1fc437fd4` (2026-11-13 10:20 -0800, "Makefile: handle charm builds without charmrun (reconverse) (#242)"). Shallow clone: a shallow clone.
- **Utility:** https://github.com/N-BodyShop/utility, master, `a97fe5d2e32bab23de89069fa66830ef799eb5e8` (2025-09-17), shallow clone. Its only Charm++ use is `PUP::er` operator| overloads, `charm++.h` includes, and CmiFopen/CmiFclose (structures/TipsyReader.h:275-308). It does no messaging.
- **Scanned:** 256 files (173 ChaNGa, 83 utility): .ci/.cpp/.h/.c/.cu/.hu, configure.ac, cuda.ac, Makefile.in, cuda.mk.in, CI yml, READMEs. Read and grep only, 2026-11-16.
- **Excluded:** `.git/`, `utility/xdr/` (vendored XDR library), `data/` (tables). `changa/OLD/` (5 files, not built) was scanned, but its hits are left out of the counts. `cuda/intrinsics/*.hu` (CUDA shuffle wrappers) has no Charm++ use. The generated `configure` was not scanned.

#### Summary
- **Main loop:** Main is a threaded mainchare. It broadcasts to the TreePiece 1D array, `treeProxy.X(..., CkCallbackResumeThread())` (about 183 broadcast sites, 327 ResumeThread uses). Results come back through `contribute` (134 calls) and 12 custom reducers.
- **Gravity and SPH remote data:** all of it goes through CkCache. A high-priority CkCacheRequestMsg goes to the owning TreePiece. A CkCacheFillMsg comes back to the requester's CkCacheManager group, which calls [local] entries on the requesting TreePiece. A received fill message stays in the cache, as its storage, until the end of the iteration. The default node cache is charm's process-shared CkTreeCacheManager.
- **Walk chunking:** the walks are split by prioritized self-messages (ComputeChunkMsg, dummyMsg). The same message object is re-sent each time.
- **Domain decomposition:** a Sorter chare runs histogram reductions. Particles then move in varsize ParticleShuffleMsg sends. The ORB variant uses marshalled arrays.
- **Tree build:** fixed-size marshalled `requestRemoteMoments` / `receiveRemoteMoments` messages to SFC-neighbor pieces.
- **Node level:** the DataManager nodegroup and PE-level merges work through shared memory (ckLocalBranch, CmiLock). The CUDA path uses HAPI.
- **LB and checkpoint:** AtSync with ChaNGa's own CentralLB subclasses, which use LB user data. Checkpoints go to disk.
- **Master has no zerocopy, no Converse sends, no handlers and no CmiAlloc.**

#### B.1.1 Interface files
- **11 .ci files:** ParallelGravity.ci (642 lines), Reductions.ci, 7 LB modules (HierarchOrbLB, MultistepLB, MultistepLB_SFC, MultistepLB_notopo, MultistepNodeLB_notopo, Orb3dLB, Orb3dLB_notopo), and testonestar/testimf.ci and testsnia.ci (PUPables only).
- **Chare kinds:**
  - mainchare 1 (Main); chare 1 (Sorter).
  - groups: 7 app groups (ProjectionsControl, ReductionHelper, Writer, PETreeMerger, DumpFrameData, IntraNodeLBManager, PEList [CUDA]) and 7 LB groups.
  - charm templated groups the app instantiates: `group CkTreeCacheManager<KeyType, GravityNodeTraits>` (ParallelGravity.ci:8) and 3 `CkCacheManager<KeyType>` instances.
  - nodegroup 1 (DataManager).
  - arrays: 2, both `[1D]`: TreePiece, and LvArray (3 instances bound to TreePiece, used only for reductions). No custom index.
- **Messages (6):** dummyMsg, ComputeChunkMsg, fillGPUMsg [CUDA], `ORBSplittersMsg{pos[],dim[]}`, `ParticleShuffleMsg{loads[],parts_per_phase[],particles[],pGas[],pStar[]}`, `BucketMsg{buckets[],particles[]}` [PUSH_GRAVITY, off by default]. No `[packed]` or `[varsize]`.
- **Entry attributes:**
  - threaded 7 (Main 6, Sorter::startSorting); notrace 6.
  - local 5: receiveNodeCallback, receiveParticlesCallback, receiveParticlesFullCallback (ParallelGravity.ci:519, 527, 528), registerTP, finishedTPWork.
  - expedited 3: fillRequestNode, fillRequestParticles, fillRequestSmoothParticles (:518, 524, 525).
  - nokeep 3: evaluateBoundaries on ReductionHelper :242 and on TreePiece :342, newOrder :416.
  - inline 1: requestRemoteMoments :499. It applies only without MERGE_REMOTE_REQUESTS, so the default build has none.
  - immediate, sync, exclusive, reductiontarget, createhere, createhome, aggregate, whenidle, python, accel: **none**.
- **nocopy, nocopypost, nocopydevice: none. SDAG: none.**
- **Templates:** no templated entry methods; the only templated chares are the charm CkCache groups above. 74 `PUPable` declarations.

#### B.1.2 Messages in C++
- **CMessage_ subclasses: 6** (ParallelGravity.h:225-347). The app also uses charm's `CkCacheRequestMsg<KeyType>` and `CkCacheFillMsg<KeyType>`.
- **CkFreeMsg 4:**
  - CacheInterface.cpp:46 frees a kept particle fill when the cache evicts it.
  - CacheInterface.cpp:140 frees a smooth fill after copying it.
  - CacheInterface.cpp:444 frees a node fill once per node.
  - ParallelGravity.cpp:1693 `CkFreeMsg(cb.thread_delay())`.
- **CkCopyMsg 1:** CacheInterface.cpp:239 copies an outgoing fill once per buffered requester. **CkAllocMsg and CkReferenceMsg: none.**
- **Received messages stored instead of deleted:**
  - Fill messages become cache storage until the end of the iteration (CacheInterface.cpp:37-41).
  - Node fills (CacheInterface.cpp:357-445): the nodes live inside the message buffer. The message pointer is stored in the 8 bytes before each node, the vtable pointer is overwritten, and offsets are turned into pointers.
  - `std::vector<ParticleShuffleMsg*> incomingParticlesMsg` holds shuffle messages until all particles arrive (TreePiece.cpp:1210, freed at 1266).
  - `savedLiveVizMsg` (TreePiece.cpp:6485).
- **Received messages re-sent:**
  - To self: ComputeChunkMsg (TreePiece.cpp:4522); dummyMsg in nextBucket :4132, calculateEwald :4219, and smooth.cpp:440, 957, 1189.
  - To another TreePiece: a received CkCacheRequestMsg is forwarded when the node is not local (TreePiece.cpp:3331, 3355, 3362).
- **Static pack(), unpack() or alloc(): none.** CkSetRefNum and CkGetRefNum: **none.** Envelope: UsrToEnv 1 (CacheInterface.cpp:399).
- **Priority:**
  - CkPriorityPtr 17 lines (15 sets, 2 debug prints) and CkSetQueueing(CK_QUEUEING_IFIFO) 15, in CacheInterface.cpp, TreePiece.cpp, smooth.cpp, DataManager.cpp.
  - Values: node requests -110000000, particle requests -100000000, fills -10000000, positive per-piece values for self-messages.
  - CkEntryOptions::setPriority 7 sites (TreePiece.cpp:2857-3528, Compute.cpp:2119) for the moments exchange.

#### B.1.3 Zerocopy and RDMA
- **None on master.** None of CkNcpyBuffer, CkSendBuffer, CkDeviceBuffer, CkDevicePersistent, CkNcpyMode, CK_BUFFER_, CkPostBuffer, CkMatchBuffer, CkRdma*, CkDirect or CmiDirect, and none of the words ncpy, zerocopy or zero-copy. The only matches are `strncpy`. The alltoall branch adds zerocopy (see the end).

#### B.1.4 Converse-level calls
- **Messaging:** no Cmi*Send, CmiSync*Broadcast, CmiPushPE or CmiPushNode: **none.**
- **Handlers and memory:** CmiRegisterHandler, CmiSetHandler, CmiAlloc, CmiFree: **none.** CmiReference **1**: CacheInterface.cpp:399 `if (!isRoot) CmiReference(UsrToEnv(msg))` adds one reference to a received fill per non-root node. This happens only when CHANGA_SMPCACHE=0.
- **Scheduler** (CsdEnqueue, CqsEnqueue, CmiDeliverMsgs, CsdScheduler, CsdSchedulePoll): **none.** **Persistent API: none.**
- **Locks:**
  - CmiCreateLock 7, CmiLock 31, CmiUnlock 37, CmiDestroyLock 3.
  - The nodegroup `__nodelock`: 12 live uses (DataManager.cpp:171-1409).
  - They protect the star and memory logs, the pinned-host pool (MemoryPool.cpp) and the DataManager tree merge.
- **Barriers and fences: none.**
- **Topology:**
  - CkMyNode 29, CkNumNodes 12, CkNodeFirst 5, CkNodeSize 5, CkMyRank 4, CmiMyNode 3.
  - TopoManager in 6 LB files.
  - IntraNodeLBManager.cpp:55 reads another PE's Cpv with `CpvAccessOther(tpGravDone, i)`.

#### B.1.5 Aggregation, multicast and delegation
- **TRAM and comlib: none.**
- **Multicast, PUSH_GRAVITY only (off by default):**
  - TreePiece.cpp:4796-4798: `CProxySection_TreePiece::ckNew` and `ckSectionDelegate(CkMulticastMgr)`.
  - TreePiece.cpp:4886, 4898: CkGetSectionInfo and section `mgr->contribute`. BucketMsg derives from CkMcastBaseMsg.
- **Other delegation: none.** CkMulticast is still linked as a module.

#### B.1.6 Collectives
- **contribute(: 134.** TreePiece.cpp 66, InOutput 14, Sph 13, collision 11, DataManager 9, others.
- **Custom reducers:**
  - `addReducer` 14: 12 in Reductions.cpp:182-194 and 2 under COSMO_STATS at ParallelGravity.cpp:4501-4502.
  - `CkReductionMsg::buildNew` 8. No tupleElement or setElement.
  - Built-in reducers: sum_double, sum_int, sum_long, max_int, max_long, concat, random, nop, logical_or.
- **CkCallback forms:**
  - CkCallbackResumeThread 327; entry-method `CkCallback(CkIndex_X::m(), proxy)` 38; `CkCallback::resumeThread` 3 plus `thread_delay` 1.
  - Function pointer 1 (DataManager.cpp:1309, HAPI completion); `CkCallback::ignore` 1; liveViz function index 1.
  - No reductiontarget. CkExit 18.
- **Broadcasts:**
  - About 183 `treeProxy.<entry>(` sites, 83 of them in ParallelGravity.cpp.
  - About 19 `dMProxy.<entry>(` nodegroup broadcasts.
  - Also writeProxy, prjgrp and the cache groups (collectStatistics).
  - Sorter broadcasts ORBSplittersMsg and the evaluateBoundaries key arrays to the ReductionHelper group (always built, Makefile.in:130).

#### B.1.7 Local access and node-level parallelism
- **ckLocal( 23.** Main reads `treeProxy[0].ckLocal()` at ParallelGravity.cpp:1499, 1567, 2575-2578, which assumes element 0 is on PE 0. The bound LvArrays are reached through ckLocal to contribute.
- **ckLocalBranch( 56, CkLocalBranch( 1, CkLocalNodeBranch( 19.**
- **CkLoop (SMP only):** CkLoop_Init 1 (ParallelGravity.cpp:1455), CkLoop_Parallelize 2 (TreePiece.cpp:4281, 4687).
- **`#pragma omp`, std::thread, Kokkos: none.**

#### B.1.8 Migration, LB, checkpoint, QD, futures
- **Load balancing:**
  - AtSync: 2 calls (TreePiece.cpp:5517, 6613; 6 grep matches with comments).
  - ResumeFromSync is an entry (ParallelGravity.ci:532). usesAtSync=true (ParallelGravity.h:1377, 1451). No migrateMe.
  - LB internals: about 40 lines use `CkpvAccess(_lb_obj_index)` with getObjUserData and LBRegisterObjUserData. Also setObjTime and LBTurnInstrumentOn/Off.
- **PUP:** `pup(` 228; PUPable: 74 in .ci, 77 PUPable_decl/abstract.
- **Checkpoint:** `CkStartCheckpoint(file, Main::restart, true)` after CkWaitQD (ParallelGravity.cpp:3283-3285). No memory checkpoint or CkRestart.
- **Quiescence detection:**
  - CkStartQD 2 live (TreePiece.cpp:732, 741: `shuffleAfterQD` when the splitters are reused).
  - CkWaitQD 4 live (InOutput.cpp:1457; ParallelGravity.cpp:1689, 2085, 3283).
- **Futures and threads:** CkFuture, CthSuspend, CthAwaken: **none.**
- **Load balancers:**
  - Default: `MultistepLB_notopo` (configure.ac:351, testcosmo/runscript `+balancer MultistepLB_notopo`).
  - Also built: MultistepLB, MultistepLB_SFC, MultistepNodeLB_notopo, Orb3dLB, Orb3dLB_notopo, HierarchOrbLB.
  - Linked from charm: RefineLB, GreedyLB, RotateLB.

#### B.1.9 GPU (`--with-cuda`; -DCUDA -DSPCUDA -DPINNED_HOST_MEMORY)
- **HAPI:** `hapiAddCallback(stream, CkCallback*)` 11 live sites (HostCUDA.cu:132-1372). HAPI_TRACE_BEGIN/END 13 each, HAPI_MEMPOOL ifdef. hapiWorkRequest and hapiEnqueue appear only in commented-out code (HostCUDA.cu:555-564).
- **CUDA calls:** cudaMemcpyAsync 11 (host to device except HostCUDA.cu:548), cudaMallocHost 7 (the MemoryPool.cpp pinned pool), cudaStreamCreate 4. Device choice: `cudaSetDevice(CmiMyNode() % numGpus)` (DataManager.h:427, 445).
- **Device memory and messaging:** no CUDA-aware messaging, cudaIpc, cudaMemcpyPeer, hip, Kokkos/RAJA, CK_DEVICE, CMK_CUDA or nocopydevice. The device path is node-local: the DataManager gathers TreePiece data into pinned buffers, and HAPI callbacks re-enter DataManager or PEList.
- **Raw pointers through entry methods:** `updateParticles(intptr_t)` (DataManager.cpp:1345) and `flushInteractionsToGpu(intptr_t, intptr_t)` (Compute.cpp:386, 955; TreePiece.cpp:4149, 4537, 4569).

#### B.1.10 Internals
- **Charm++ headers:** charm++.h, charm.h, converse.h (keytype.h:1), pup.h, pup_stl.h, cklists.h, ckio.h, liveViz.h, ckmulticast.h, CkLoopAPI.h, CkCache.h, CkTreeCache.h, TopoManager.h, BaseLB.h, CentralLB.h, HybridBaseLB.h, Refiner.h, ckBIconfig.h, ck128bitHash.h, hapi.h.
- **Build-tree paths:**
  - Makefile.in:107-109: `-I$CHARM/tmp`, `-I$CHARM/tmp/libs/ck-libs/cache` and `.../threadsafe_hashtable`.
  - cuda.mk.in: `-I$CHARM/tmp/hybridAPI`.
  - configure.ac:44 sources `$CHARM/tmp/conv-config.sh`.
- **CMK_ tests:**
  - CMK_LB_USER_DATA: `#error` if missing (TreePiece.cpp:39).
  - CMK_SMP: ParallelGravity.cpp:1030, DataManager.cpp:477, TreePiece.cpp:4280, Makefile.in:79.
  - CMK_LBDB_ON in 5 LB files; CMK_BALANCED_INJECTION_API (DataManager.h:23, 399); CMK_HAS_INT16 (keytype.h:4); CMK_VERSION_BLUEGENE (gravity.h); CMK_TRACE_ENABLED (configure.ac:355).
  - CMK_ERROR_CHECKING, CMK_WITH_STATS, CMK_CHARMDEBUG are only printed (ParallelGravity.cpp:2704-2714).
  - CMK_SSE, CMK_USE_SSE2 and CMK_USE_AVX are ChaNGa's own flags.
- **Runtime internals used:**
  - `CkpvAccess(_lb_obj_index)`; CpvDeclare, CpvAccess and CpvAccessOther (IntraNodeLBManager.cpp); `__nodelock`.
  - CkLocMgr::iterate with CkLocIterator subclasses (IntraNodeLBManager.cpp:32, PETreeMerger.cpp:13, PEList.cpp:16, TreePiece.cpp:6712).
  - None of `_entryTable`, `_chareTable`, CksvAccess or `_register*`.
- **Maps:** CkArrayOptions with DefaultArrayMap (RRMap under ROUND_ROBIN_WITH_OCT_DECOMP) and `bindTo` (ParallelGravity.cpp:1386-1408). No custom CkArrayMap and no CkArrayIndex subclass.
- **CkCache internals read directly:** DataManager.cpp:915-921 iterates the cache's internal maps (`getCache()`, CkTreeCacheView) for the GPU.

#### B.1.11 Build and version
- **Charm build:** the charm target `ChaNGa` (README; it supplies `--enable-lbuserdata`). CI (.github/workflows/changa.yml, changa-smp.yml) runs `./build ChaNGa netlrts-linux-x86_64 [smp] --with-production --enable-error-checking` on v7.0.1.
- **Version checks:** MINIMUM_CHARM_VERSION=60800 (configure.ac:38). `CHARM_VERSION > 61002` in 5 LB files, `> 60401` in DataManager.h, `LB_MANAGER_VERSION`.
- **Modules:** `-module CkCache CkIO CkMulticast RefineLB GreedyLB RotateLB liveViz CkLoop`, the 7 ChaNGa LB modules, and `-balancer MultistepLB_notopo`. **Patches to Charm++: none.**
- **CkTreeCache:** `--enable-smpcache` defaults to yes when `$CHARM/include/CkTreeCache.h` exists (configure.ac:170-191). The header is present in charm's `src/libs/ck-libs/cache`.
- **Reconverse:** Makefile.in:251 handles charm builds without charmrun ("e.g. reconverse"). No other reconverse or LCI mention.

#### B.1.12 Ordering assumptions
- **No code says it relies on message order between two objects. No sequence numbers.**
- **How the code copes with arrival order instead:**
  - Requests that arrive early are buffered: `smPartRequests` when `sSmooth==NULL` (CacheInterface.cpp:253-263), and `momentRequests` (TreePiece.cpp:3425-3432).
  - Shuffle completion is counted against `dm->particleCounts` (TreePiece.cpp:1224) or found by QD.
  - The keys broadcast is separated from the shuffle by a DataManager reduction (DataManager.cpp:147-149).
- **Priority:** the code depends on IFIFO priorities and expedited dispatch for performance, not for correctness.

#### Compatibility points
1. **CacheInterface.cpp:357-445 (:388, :399, :444): node fills kept as storage when `--enable-smpcache=no`.**
   - What the code does: it keeps each received CkCacheFillMsg for the iteration. It writes into the buffer (offsets to pointers, vtable restore), takes one CmiReference(UsrToEnv) per node, and calls CkFreeMsg once per node.
   - Requirement: the receive buffer must be a CmiAlloc block with a reference count that the app may keep and write.
   - What breaks it: ring-buffer slots or reused rendezvous buffers. The envelope layout also matters.
   - In SMP-cache mode the per-node reference goes away, but CkTreeCacheManager still keeps the message and frees it once per line.
2. **CacheInterface.cpp:37-46: particle fills kept until cache eviction.** Same exposure as item 1, without reference counting. These are mid-size messages, the range the new ring buffer targets.
3. **TreePiece.cpp:1210-1266: received ParticleShuffleMsg (varsize, can be large) held until all of a piece's particles arrive.**
4. **Received messages re-sent:** TreePiece.cpp:4132, 4219, 4522; smooth.cpp:440, 957, 1189 (to self); TreePiece.cpp:3331, 3355, 3362 (CkCacheRequestMsg forwarded to another PE). Each one needs the runtime to accept a re-send of a message from its receive memory.
5. **[nokeep] entries** (ParallelGravity.ci:242, 342, 416): marshalled broadcasts shared among the local elements.
6. **Priority and expedited dispatch:** CkPriorityPtr/CkSetQueueing on 15 messages, CkEntryOptions on 7, [expedited] fillRequest* entries. A new eager or rendezvous path must keep both.
7. **Build-tree includes** (`$CHARM/tmp`, `tmp/libs/ck-libs/cache`, `threadsafe_hashtable`, `tmp/hybridAPI`, `tmp/conv-config.sh`) and the internal LB headers (Refiner.h, BaseLB.h, CentralLB.h, HybridBaseLB.h).
8. **CMK_ macros and runtime internals:** CMK_LB_USER_DATA is required; CMK_BALANCED_INJECTION_API and ckBIconfig.h (GNI); `CkpvAccess(_lb_obj_index)`, `CpvAccessOther`, `__nodelock`.
9. **Migration:** AtSync and ResumeFromSync at load balancing, plus a particle re-shuffle at every domain decomposition. A persistent region on a TreePiece's particle or tree arrays must be rebuilt after each tree build, not only at load balancing.
10. **Same-process pointers through entry methods:** `updateParticles(intptr_t)`, `flushInteractionsToGpu(intptr_t, intptr_t)`, and the [local] callbacks with `void *source`. They depend on intra-process delivery of entry methods.
11. **CkCache contract (a library we control):** ChaNGa's EntryType `unpack`/`free` take ownership of the fill message, and DataManager reads the cache's internal maps. A CkCache rewrite on the persistent family must keep these or change them together with ChaNGa.

#### Candidates for the persistent family
1. **Node and particle cache fills (gravity), every step.**
   - Pattern: request then reply to the TreePieces the walk opens: a mostly stable spatial neighborhood plus the top of the tree.
   - Node fill size: up to 2^(d+1)-1 = 31 nodes at nCacheDepth d=4, each `ALIGN_DEFAULT(sizeof(BinaryTreeNode)+8)`. Estimated from the fields, not measured: about 0.4-0.5 KB each with hexadecapole moments, so about 15 KB or less.
   - Particle fill size: one bucket of up to nBucket=12 ExternalGravityParticle (40 B each), plus 16 B, about 0.5 KB.
   - Fit: a one-sided get from an owner-exposed region. The owner's arrays are rebuilt every step, so the region needs re-registration each step.
2. **SPH cache with writeback.** The fills are as in item 1. `flushSmoothParticles` sends bucket data back to the owner, which combines it there: a put-with-combine. One bucket of particles per message.
3. **Remote moments at every tree build.** Fixed-size records (MultipoleMoments, 2 OrientedBox<double>, ints) to the few SFC neighbors that share boundary nodes. The partners stay the same across substeps until the next domain decomposition.
4. **Boundary keys:** `recvBoundary(Key, dir)` to exactly the ±1 SFC neighbors (TreePiece.cpp:2696-2749). Tiny, fixed size.
5. **Domain decomposition shuffle (ParticleShuffleMsg).** Many-to-few, mostly to SFC neighbors. Sizes are bounded by the particles that leave a piece. The alltoall branch already makes it one nocopypost transfer per node pair. Moving it to per-node-pair regions with put plus a counter would need each region sized for the largest shuffle and set up again after each decomposition, so section 17.4 leaves it on messages.
6. **Output gathers** (Writer `receive`, `oneNode*` to rank 0). Infrequent; low priority.

#### Unmerged branches
Read-only git was used. Local origin/master is `39fc62a7` (2026-09-29). Neither local clone has the cloned master `8fd8207`, so merge bases are against the local origin/master. "Not in master" means the branch adds the line (absent from its merge base) and the cloned master does not have it.

##### Branch alltoall-aggregation (the research group's clone)
- **HEAD:** `4e9d0811` (2026-10-08). Merge base `39fc62a7`.
- **Branch commits (log -30, top 7):** 4e9d0811 "zero-copy only; require Charm++ 7.0.1"; 9abeed18 "probe for the zero-copy post API at configure time"; 0e93dc3c "report the bin count"; 44f0185c "hand intra-process particles over by pointer"; c1bab8e8 "zero-copy post API transfer (bShuffleZeroCopy)"; 843f21cf "Aggregate the domain decomposition particle exchange per node"; 39fc62a7 (base). The other 23 entries are master history.
- **35 hits not in master:**
  - ParallelGravity.ci:259-264: DataManager entries `startNodeShuffle(CkReductionMsg*)`, `acceptNodeShuffle(..., ShuffleBin bins[nBins], double loads[], unsigned parts[], ..., nocopypost char data[nBytes])` and `nodeShuffleSent(CkDataMsg*)`. TreePiece entries `fillNodeShuffle()` and `acceptNodeShuffleBin(intptr_t bufAddr, int iBin)` (:330).
  - DataManager.cpp:281-284: `dMProxy[n].acceptNodeShuffle(..., CkSendBuffer(b->data, cb))`, one message per node pair.
  - DataManager.cpp:294-295: the completion entry reads a `CkNcpyBuffer*` from `CkDataMsg::data`.
  - DataManager.cpp:343-344: `CkMatchBuffer(ncpyPost, 0, srcNode); CkPostBuffer(b->data, nBytes, srcNode)` into the app's own NodeShuffleBuf.
  - DataManager.cpp:371: passes a node-local pointer as `intptr_t`.
  - `lockShuffle` CmiCreateLock/CmiLock (:51 and others); CkMyNode and CkNumNodes bins.
  - configure.ac: `MINIMUM_CHARM_VERSION=70001` for the zero-copy post API.
  - New parameter `bNodeShuffle` (default 1) and NodeShuffle.h (`PUPbytes(ShuffleBin)`).
- **Exposure:** nocopypost with CkPostBuffer and CkMatchBuffer (the Post API, kept unchanged, section 13), and a CkSendBuffer completion callback that reads the `CkNcpyBuffer` from `CkDataMsg::data` (the Send API's sender side; section 13 does not yet say whether that callback keeps its form when `nocopy` becomes `send(..., hold)`). The branch needs no change under the redesign.

##### Branch treecache-nodecache (the research group's clone)
- **HEAD:** `b59fb571` (2026-09-26). Merge base `2b45e2f0`.
- **Branch commits (top 4):** b59fb571 "registerStatistics: register the reducers once per process"; 1d54138c "Walkers hand the node cache the slot they missed at"; 87517857 "Node cache: use charm's process-shared CkTreeCacheManager"; c0560a2b "Restore the vtable pointer of received cache nodes". The other 26 entries are master history.
- **Hits not in master: none.** 4 lines differ from master, but they are in the merge base and master removed them later (EwaldMsg and three Ewald/DataManager priority lines).
- **Status:** the branch's change (CkTreeCacheManager node cache, `requestDataAt`, no per-node CmiReference) is on master behind `CHANGA_SMPCACHE` / `--enable-smpcache`. On the branch it is unconditional.

### B.2 SpECTRE

| | |
|---|---|
| App | SpECTRE (numerical relativity, DG + finite-difference subcell) |
| Repo / branch | https://github.com/sxs-collaboration/spectre, `develop` (shallow clone) |
| Commit | `e734530bcd051e257eb9c9a579e877e954ba3aea`, 2026-11-13 11:47:41 -0500 (merge of PR #7242) |
| Files scanned | 7,484 files outside `.git` and `external/`: 5,614 C++ (`.hpp/.cpp/.tpp`), 11 `.ci`, 0 `.ci.in`, 878 CMake files, plus docs, CI workflows, containers, support scripts. `src/Parallel` (113 files, 14,453 lines) and `cmake/` (104 files) grepped in full; their core files read. |
| Excluded | `external/` (148 vendored files: brigand, libsharp, SPHEREPACK, slatec, EffectiveSource, GravitationalEffectiveSource, Licenses); `.git` |

#### Summary
- All Charm++ use sits in SpECTRE's own layer in `src/Parallel`. There are four templated chare kinds: `AlgorithmArray`, `AlgorithmGroup`, `AlgorithmNodegroup`, and `AlgorithmSingleton` (a one-element array). They share generic templated entry methods: `simple_action`, `threaded_action` (nodegroup only), `receive_data`, `reduction_action`, `perform_algorithm` and `start_phase`. Code outside `src/Parallel` calls the `Parallel::` wrappers. It almost never calls Charm++ directly.
- Data is sent as marshalled, PUP-serialized C++ objects (`std::tuple`, `DataVector`, `BoundaryData`). `receive_data` unpacks into new heap objects. It moves them into a per-object "inbox" keyed by a temporal id (`TimeStepId`, iteration id). The runtime frees the message when the entry method returns, and no message pointer is kept.
- `receive_data` is `[inline]`. For a local receiver, the generated proxy code calls the C++ method directly with the sender's forwarded objects, so no message is built. SpECTRE patches the generated `.def.h`/`.decl.h` files, per Charm++ version, to stop after 64 nested inline calls.
- The dominant traffic is a nearest-neighbour exchange every time step. DG elements send mortar and ghost data to each face neighbour. The elements are either array elements or are packed into a nodegroup ("DgElementCollection"). The nodegroup path uses lock-free SPSC inboxes and sends one runtime message per receiver per step.
- Collectives: custom-reducer reductions (PUP bytes in a `CkReductionMsg`); section reductions (sections are used only for reductions); Main to all-element broadcasts; phase changes driven by `CkStartQD`; load balancing triggered through a one-element `AtSync` indicator array; disk checkpoints via `CkStartCheckpoint`.
- Absent: zerocopy, Converse-level calls, `CMK_` tests in source, TRAM, delegation and GPU messaging. One custom message type (`BoundaryMessage`, with its own `pack`/`unpack`) exists, but only tests send it.

#### B.2.1 Interface files
- **11 `.ci` files**: 9 in `src`, 2 in `tests`. No `.ci.in`, and no CMake generation of `.ci` files.
  - `add_charm_module` (`cmake/SetupCharmModuleFunctions.cmake:19-21`) copies the `.ci`, runs `charmc`, then runs `tools/patch_charm_modules.sh` on the output.
  - 77 executables write `CkRegisterMainModule()` by hand, calling `Parallel::charmxx::register_main_module` (`src/Elliptic/Executables/Poisson/SolvePoisson.cpp:18`).
- **Chare kinds**: mainchare 4 (`Main` [migratable, templated] `Main.ci:14`, `ParallelInfo`, `TestMainCharm`, `Test_GlobalCache`); chare 0; group 2 (`AlgorithmGroup` [migratable] `AlgorithmGroup.ci:11`, `PeGroupReporter`); nodegroup 3 (`GlobalCache` [migratable] `GlobalCache.ci:16`, `AlgorithmNodegroup` [migratable], `NodeGroupReporter`); array [1D] 3 (`AtSyncIndicator`, `PrinterChare`, `TestArrayChare`); readonly 2 (`Printf.ci:17-18`).
  - Array with custom index 2: `AlgorithmArray` and `AlgorithmSingleton`, indexed by `[SpectreIndex_detail::ArrayIndex<SpectreArrayIndex>]` (`AlgorithmArray.ci:25`). This is a deliberate charmxi workaround, documented at `AlgorithmArray.ci:14-23`.
- **Messages**: 1, `template <size_t Dim> message BoundaryMessage;` (`BoundaryMessage.ci:9`). It has no varsize arrays and no `[packed]`/`[varsize]` attribute, but defines its own static `pack`/`unpack` (see B.2.2).
- **Entry attributes** (85 entry lines):
  - nonzero: inline 4 (all `receive_data(temporal_id&, ReceiveData_t&, bool)`, e.g. `AlgorithmArray.ci:78`); reductiontarget 6 (`reduction_action` x4, `Main.ci:19,25`); local 1 (`AlgorithmArray.ci:85` `invoke_iterable_action`, called only when `SPECTRE_CHARM_PROJECTIONS` is defined).
  - zero: expedited, immediate, nokeep, threaded, sync, exclusive, createhere, createhome, aggregate, whenidle, notrace, python, accel.
  - SpECTRE's "threaded_action" is an ordinary nodegroup entry method, not Charm++ `[threaded]`.
- **Parameter keywords**: nocopy 0, nocopypost 0, nocopydevice 0.
- **SDAG** (when, serial, overlap, forall, case): 0.
- **Templates**: 22 templated entry methods, 9 templated chares and 1 templated message. One message-typed entry exists: `template <ReceiveTag, MessageType> entry void receive_data(MessageType*)` (`AlgorithmArray.ci:75`).

#### B.2.2 Messages in C++
- **Classes deriving from `CMessage_`**: 1, `evolution::dg::BoundaryMessage<Dim>` (`src/Evolution/DiscontinuousGalerkin/Messages/BoundaryMessage.hpp:31`). Production code never sends it. Only `tests/Unit/Parallel/Test_AlgorithmMessages.cpp:249` and `Test_AlgorithmCore.cpp:483` send it, and its inbox tag `BoundaryMessageInbox` (`InboxTags.hpp:160`) has no users in `src`.
- **CkAllocMsg / CkFreeMsg / CkCopyMsg / CkReferenceMsg**: 0 / 0 / 0 / 0. Related: `CkAllocBuffer` 1 (`BoundaryMessage.cpp:73`, inside `pack()`); `delete in_msg` 1 (`BoundaryMessage.cpp:108`, frees the original sender-side message after `pack()` copies it into the new buffer).
- **Stored received messages**: `BoundaryMessageInbox::insert_into_inbox` takes ownership in a `std::unique_ptr<BoundaryMessage>` (`InboxTags.hpp:181`), keeps it until the time step consumes it, then frees it with `delete` (tests only). `CkArgMsg` in `Main::Main` (`Main.hpp:280`) is never deleted. Re-sent received messages: none.
- **Static pack()/unpack()/alloc()**: `BoundaryMessage::pack` (`.cpp:53`) and `unpack` (`.cpp:113`); no `alloc()`.
  - When `owning == false`, the message holds raw pointers into the sender's `DataVector`. `pack()` then copies that data into a new `CkAllocBuffer` and sets `owning = true`.
  - `unpack()` points the pointers back into the received buffer.
  - The design depends on the runtime calling `pack()` only when a message leaves the process. `Test_AlgorithmMessages.cpp:306-358` asserts that a same-node message has `owning == false` and the identical data address.
  - The message is registered by hand: `MessageType::base::__register(name, sizeof, pack, unpack)` (`src/Parallel/CharmRegistration.hpp:137-140`).
- **Envelope access** (UsrToEnv, EnvToUsr, `envelope`): 0 in app source. Of the 37 `envelope` hits, the source hits are physics terms and one is a doc sentence (`Concepts.md:260`). `envelope env; env.setMsgtype(ForArrayEltMsg); env.setTotalsize(0)` appears only as context lines in the generated-code patches (B.2.10).
- **CkSetRefNum / CkGetRefNum**: 0.
- **Priority and queueing**: 0 calls to CkSetQueueing, CkPriorityPtr, setPriority, setQueueing, CK_QUEUEING_ or CkSetMsgPriority. `CkEntryOptions` 2, used only for `setGroupDepID` so that groups are created after the GlobalCache nodegroup (`Main.hpp:533-534`; test `Test_GlobalCache.cpp:602`).

#### B.2.3 Zerocopy and RDMA
- **Calls**: 0 for CkNcpyBuffer, CkSendBuffer, CkDeviceBuffer, CkDevicePersistent, CkNcpyMode, CK_BUFFER_, CkPostBuffer, CkMatchBuffer, CkRdmaWrapper, CkRdma, CkDirect and CmiDirect.
- **Words** ncpy / zerocopy / zero-copy: 0 relevant. The 11 hits are `NoCopy<>` test structs and a `strncpy`.
- **Intent to avoid copies** shows up in three places instead: the BoundaryMessage "same node, no copy" design (`InboxTags.hpp:150-152`); `[inline]` receive_data; the shared-memory inbox insertion in DgElementCollection (B.2.7).

#### B.2.4 Converse-level calls
- **Messaging, scheduler, handlers**: 0 for CmiSyncSend, CmiAsyncSend, CmiSyncSendAndFree, CmiFreeSend, CmiSyncBroadcast, CmiSyncNode*, CmiPushPE, CmiPushNode, CmiRegisterHandler, CmiSetHandler, CmiAlloc, CmiFree, CmiReference, CsdEnqueue, CqsEnqueue, CmiDeliverMsgs, CsdScheduler and CsdSchedulePoll.
- **Persistent API** (CmiPersistent, CmiCreatePersistent, CmiUsePersistentHandle, CmiDestroyPersistent, CmiDestoryPersistent, CmiCreateCompressPersistent): 0.
- **Locks and barriers** (CmiLock, CmiCreateLock, CmiNodeBarrier, CmiNodeAllBarrier): 0. `Parallel::NodeLock` wraps SpECTRE's own `std::atomic` Spinlock (`src/Parallel/NodeLock.hpp`). `.claude/rules/Cxx.md:10` bans `lrtslock.h`.
- **Fences** (CmiMemory*): 0. The app uses `std::atomic` memory orders (`AtomicInboxBoundaryData.cpp`, `StaticSpscQueue.hpp`, `MultiReaderSpinlock.hpp`).
- **Topology**: Charm++-level only, in one wrapper file, `src/Utilities/System/ParallelInfo.cpp:11-37`. It calls CkNumPes, CkMyPe, CkNumNodes, CkMyNode, CkNodeSize, CkMyRank, CkNodeFirst, CkNodeOf, CkRankOf and CkWallTimer. Everything else uses `sys::`/`Parallel::my_node()`.
- `converse.h` is included in 4 places (`DistributedObject.hpp:7`, `IO/Observer/Tags.hpp:7`, 2 test helpers), but no Cmi calls follow. The only Cmi text is a doc comment (`DistributedObject.hpp:137`).
- **Converse in the generated-code patches**: `CpvAccess(curPeEvent)` and `CpvInitialized(curPeEvent)`.

#### B.2.5 Aggregation, multicast, delegation
- **TRAM** (MeshStreamer and variants): 0. **Delegation** (ckDelegate, CkDelegateMgr): 0. **Comlib**: 0.
- **Sections**:
  - `CProxySection_` appears 3 times, only as type aliases (`Algorithm{Array,Group,Nodegroup}Declarations.hpp:56`). `CkSectionInfo` is stored as a cookie in `Parallel::Section` (`Section.hpp:94`). CkGetSectionInfo, ckSectionDelegate and CkSectionID: 0 calls (CkGetSectionInfo appears in comments only).
  - Section proxies are created with `cproxy_section::ckNew(arrayID, indices)` in 3 places: `ParallelAlgorithms/Amr/Actions/ElementsRegistration.hpp:219,227` (multigrid grid-index sections) and `Evolution/DiscontinuousGalerkin/Initialization/SetupEqualRateRegions.hpp:165` (local-time-stepping regions).
  - Sections are used only for reductions, through `SectionProxy::contribute(..., cookie, cb)` (`Reduction.hpp:315`). In Charm++ that call goes through `CkMulticastMgr`.
  - `SetupEqualRateRegions.hpp:167-177` explains why: "Charm sections are buggy ... we avoid doing anything other than reductions". The code uses an array broadcast instead of a section broadcast.
  - `Reduction.hpp:304-314`: the section cookie is never refreshed, so section reductions may break after migration.

#### B.2.6 Collectives
- **`contribute(`**: 11 hits, all in `src/Parallel` plus `ParallelInfo.cpp`: `Reduction.hpp:286,291,315` (generic); `ContributeToPhaseChangeReduction.hpp:51,79,89`; `DistributedObject.hpp:1233` (`logical_and_bool` termination check); `GlobalCache.hpp:479` (an empty contribute used as a barrier).
- **Wrapper call sites**: `Parallel::contribute_to_reduction` is called 21 times in 15 files outside `src/Parallel` (per-iteration solver reductions, observers, control system, memory monitor).
- **Custom reducers**: `CkReduction::addReducer` on every node at init (`CharmMain.tpp:102`, registered through `_registerInitCall`), kept in a `CkReduction::reducerType` map (`CharmMain.tpp:35`). `ReductionData::combine(int, CkReductionMsg**)` reads `msg->getData()` with `PUP::fromMem` and builds the result with `CkReductionMsg::buildNew` (`Reduction.hpp:35,166-178`). The reductiontarget wrapper (`redn_wrapper_reduction_action`) unmarshals the PUP bytes of one `ReductionData` argument. tupleElement / setElement: 0.
- **CkCallback forms**:
  - entry method plus proxy: `CkIndex_Main::execute_next_phase()` and others (`Main.hpp:588,709,835,840,854,878,947,1030`);
  - reductiontarget: `CkReductionTarget(Main, did_all_elements_terminate)` (`DistributedObject.hpp:1231`) and `redn_wrapper_*` (`Reduction.hpp:275`, `ContributeToPhaseChangeReduction.hpp:44,70`);
  - ckExit 0 (`CkExit` is called directly in `Utilities/System/{Exit,Abort}.cpp`); resumeThread 0; function pointer 0.
  - `Parallel::Callback` is SpECTRE's own `PUP::able` class, not CkCallback (`Callback.hpp:51`).
- **Broadcasts**: about 30 of 87 `simple_action`/`threaded_action`/`receive_data` sites target a whole-component proxy. Some of those targets are singletons, so the count is an upper bound for broadcasts. Recurring broadcasts:
  - linear/nonlinear-solver residual monitors to all elements every iteration (9 sites, e.g. `LinearSolver/Gmres/ResidualMonitorActions.hpp:91,149,243`);
  - `Parallel::mutate` to the GlobalCache nodegroup (11 sites; control-system function-of-time updates, e.g. `ControlSystem/UpdateFunctionOfTime.hpp:238`);
  - `start_phase`/`set_terminate` from Main at each phase.

#### B.2.7 Local access and node-level parallelism
- **`ckLocal(` / `ckLocalBranch(`**: only in `src/Parallel/Local.hpp:36,38,52` (plus mocks). `.ckLocal()` is banned elsewhere by a rule. The wrappers are used 13 times (`Parallel::local`) and 60 times (`Parallel::local_branch`) outside `src/Parallel`.
- **`local_synchronous_action`**: a direct C++ call on the local group/nodegroup branch, with no message (`Invoke.hpp:104`). 14 sites.
- **CkLocalBranch, CkLocalNodeBranch, CkLoop, std::thread in src**: 0. `std::thread` appears only in 3 test files.
- **`#pragma omp`**: 6, all in `IO/Exporter/PointwiseInterpolator.cpp` (a standalone exporter).
- **Kokkos**: 251 hits, optional (`SPECTRE_KOKKOS`). It is used for on-node math (`DataStructures`, `Hydro`) and `Kokkos::initialize` in `Main.hpp:282`. No Kokkos data goes through messages.
- **Node-level DG**: `src/Parallel/ArrayCollection/*` keeps many elements in one nodegroup. In `SendDataToElement.hpp:51-101`, a same-node sender inserts into the receiver's inbox in shared memory. The inbox is lock-free: an SPSC queue (capacity 20) per direction plus an atomic `missing_messages` counter (`AtomicInboxBoundaryData.hpp`). A runtime message (`threaded_action<ReceiveDataForElement>` to the node's branch) is sent only when that counter reaches zero. Cross-node data goes as a `threaded_action` with the data marshalled.

#### B.2.8 Migration, load balancing, checkpoint, QD, futures
- **AtSync and migration**:
  - `AtSync(` 1 call (`Main.hpp:268`), from the one-element `AtSyncIndicator` array (`usesAtSync = true`, not migratable; `Main.hpp:262-263`). `ResumeFromSync` returns control to Main (`Main.hpp:272`). migrateMe / CkMigrate: 0.
  - Every SpECTRE array element sets `usesAtSync = false; setMigratable(true)` (`DistributedObject.hpp:528-529,559-560`). The design relies on Charm++ migrating those elements when the single indicator calls AtSync. Main runs `CkStartQD` before load balancing (`Main.hpp:835`) and before checkpoints (`Main.hpp:840`).
  - Element pup deregisters and re-registers with observers when the phase is LoadBalancing (`DistributedObject.hpp:715-723`). The nodegroup DgElementCollection refuses load balancing (`:698-703`).
- **PUP**: 1,409 `pup(` hits in `src` (971 files), 1,076 `pup(PUP::er` definitions. `PUP::able` appears 679 times in 554 files; `WRAPPED_PUPable_decl` 359 times.
- **Checkpoint**: `CkStartCheckpoint` 1 call (`Main.hpp:877`). Restart uses `+restart <dir>` (`docs/Tutorials/CheckpointRestart.md:36`). CkStartMemCheckpoint and CkRestart: 0.
- **Quiescence detection**: `CkStartQD` 6 calls (`Main.hpp:709,835,840,854,947,1030`); every phase transition is QD-driven. CkWaitQD: 0.
- **Futures and threads** (CkFuture, CthSuspend, CthAwaken, CkCallbackResumeThread): 0.
- **Dynamic insertion and deletion**: `insert` in AMR (`Amr/Actions/CreateChild.hpp:58,66`, `CreateParent.hpp:54`), `ckDestroy` in 4 places, `doneInserting`. Charm++ versions below 8.0.0 disable h-refinement (`cmake/SetupCharm.cmake:41`).
- **Load balancers named**: RecBipartLB (recommended), ScotchLB (optional `-DUSE_SCOTCH_LB`), MetisLB, RefineLB, GreedyLB, NullLB (`docs/DevGuide/LoadBalancingNotes.md`). The notes say comm-unaware balancers drop efficiency to 20-30%.

#### B.2.9 GPU
- 0 hits for: hapi/HAPI (the 80 hits are the string "BaumgarteShapiro"), hapiAddCallback, hapiMalloc, cudaMemcpy, cudaIpc, hipMemcpy, CK_DEVICE, CMK_CUDA, nocopydevice, RAJA and CUDA-aware messaging.
- Kokkos is used for compute only (B.2.7).

#### B.2.10 Internals
- **Charm++ headers included**: `pup.h` (757), `pup_stl.h` (109), `charm++.h` (31), `converse.h` (4), `ckarrayindex.h` (2: `Parallel/ArrayComponentId.hpp:7`, 1 test), `charm.h` (`Informer/Informer.cpp:7`), `ckcallback.h` (`ParallelInfo.cpp:7`), plus the generated `*.decl.h`/`*.def.h` (the def.h files are included with `CK_TEMPLATES_ONLY`, e.g. `AlgorithmArray.hpp`). `envelope.h` and other internal headers: 0.
- **`CMK_` macros tested in source**: 0. Patch context lines contain `CMK_LBDB_ON` and `CMK_CHARMDEBUG`. The macOS build line passes `-DCMK_NO_ISO_MALLOC=1` (`.github/workflows/Tests.yaml:1058`; `docs/Installation/Installation.md:530`).
- **Runtime internals used**: generated registration functions called by hand (`CkIndex_X::__register` at `CharmRegistration.hpp:174,220`; `ckindex::idx_*` and `redn_wrapper_*`; `CMessage_X::__register` at `:137`); `_registerInitCall` (`CharmMain.tpp:127-140`); a hand-written `CkRegisterMainModule`. `_entryTable`, `_chareTable`, CkpvAccess, CpvAccess, CksvAccess: 0 in source (`CpvAccess` appears only in the patches).
- **Custom index and options**: CkArrayIndex subclass `Parallel::ArrayIndex<Index>` (`src/Parallel/ArrayIndex.hpp`) placement-news a 12-byte POD (ElementId) into `CkArrayIndex::index`, sets `nInts`, and `static_assert`s `CK_ARRAYINDEX_MAXLEN == 3`. CkArrayMap and CkLocMgr: 0. `CkArrayOptions` 1, `opts.bindTo(...)` for bound arrays (`Main.hpp:567-568`).
- **App-maintained patches of charmxi output**: `tools/CharmModulePatches/src/...`, 12 unified diffs keyed `_v7.0.0`, `_v7.0.1` and `_v8.0.0`, applied by `tools/patch_charm_modules.sh`.
  - `AlgorithmArray`/`AlgorithmSingleton` `.def.h`: the local branch of the `[inline]` receive_data becomes `if (obj != nullptr and not Parallel::detail::max_inline_entry_methods_reached())`. The depth limit is 64, kept in a thread_local counter (`MaxInlineMethodsReached.hpp`).
  - Template parameters are reordered; `_TRACE_*` arguments are wrapped in parentheses; `CpvAccess(curPeEvent)` is guarded with `CpvInitialized`; `CMessage_MessageType::__idx` becomes `MessageType::base::__idx`; `BoundaryMessage.decl.h` gets a fix to the constructor name.

#### B.2.11 Build and version
- **Build lines**: `./build charm++ <arch> --with-production --build-shared --disable-tls`, Charm++ v8.0.0 (`docs/Installation/Installation.md:113-118`). CI and containers use:
  - `multicore-linux-<arch> gcc -g -O2 --build-shared --with-production --disable-tls` (`containers/Dockerfile.buildenv:486-492`);
  - `mpi-linux-x86_64-smp clang ... --build-shared --with-production --disable-tls` (`Tests.yaml:636`);
  - `multicore-darwin-arm8 ... -DCMK_NO_ISO_MALLOC=1` (`Tests.yaml:1056`).
- **Cluster setups** use `./build LIBS mpi-linux-x86_64-smp --with-production` with Charm++ 7.0.0 (`support/Environments/setup/{anvil,expanse,frontera}_gcc.sh`, `mbot_install.sh:2399`; Ocean2 uses Charm++ 8.0.0). Runs use `++ppn` with `+setcpuaffinity` or `+pemap/+commap`; `+no_isomalloc_sync` appears on CaltechHpc. Profiling builds add `--enable-tracing`. Spack: `charmpp@7.0.0: backend=multicore`. CUDA options: none.
- **Version checks**: `SPECTRE_REQUIRED_CHARM_VERSION 7.0.0` (`cmake/SetupCharm.cmake:4`); below 8.0.0, h-refinement is disabled (`:41`); the docs say "7.0.0, or later (8 preferred)"; the version is parsed from `charm-version.h` (`cmake/FindCharm.cmake`).
- **Patches to Charm++ itself** (`support/Charm/v6.7.patch`, `v6.8.patch`, `v7.0.0.patch`, `v7.0.1.patch`; none for 8.x): 7.0.x removes `-ftls-model=initial-exec` (checked by `SetupCharm.cmake:97-110` for Python bindings), fixes `ckhashtable.h` for C++20, and improves a PUP::able error in `pup_util.C`; 6.x changes pup.h/pup_stl.h. The charmxi-output patches are listed in B.2.10.
- **Modules**: `-modules EveryLB`, plus `ScotchLB` when `USE_SCOTCH_LB` (`SetupCharm.cmake:36-40`, `FindCharm.cmake:96-98`). Options `-nomain -nomain-module`, optional `-tracemode projections|summary`. The moduleinit file is generated from `charmc -save`.
- **Reconverse / LCI**: no mention. UCX/OFI appear only in a FindCharm comment (`:270`).

#### B.2.12 Ordering assumptions
- **Stated policy** (no ordering assumed): `docs/DevGuide/ParallelExecutable/Concepts.md:124-133` (actions run nondeterministically, and B must check that A completed); `docs/DevGuide/Amr.md:89-95` (AMR actions handle out-of-order execution).
- **Coping mechanisms**:
  - all inboxes are keyed by temporal id (`InboxInserters.hpp`, `AtomicInboxBoundaryData` `messages` map);
  - `LinkedMessageId {id, previous}` lets sequences be rebuilt "even when elements are received out-of-order" (`DataStructures/LinkedMessageId.hpp:16-19`). It is used by the control system, the apparent-horizon finder, Cce and the time tags (about 40 files).
  - `PiecewisePolynomial` keeps an `update_backlog_` for function-of-time updates that "come out of order" (`Domain/FunctionsOfTime/PiecewisePolynomial.cpp:155-163`);
  - the interpolation target tolerates late duplicate requests (`InterpolationTargetDetail.hpp:415-425`).
- **Tolerated race**: `ApparentHorizonFinder/CurrentTime.cpp:52`, "technically prone to async issues where times arrive out of order", for observation-only horizon finds.
- **Possible implicit order** (no guard in code): Main sends two broadcasts to the GlobalCache nodegroup from its constructor, `set_resource_info` (`Main.hpp:491`) and then `set_parallel_components` (`:592`). Nothing checks that the first has arrived before the cache's resource info is read through `Tags::ResourceInfoReference`; no users of that tag were found outside `src/Parallel`. Group creation uses `setGroupDepID`, not message order.
- **Phase transitions** use `CkStartQD`, not message order.

#### Compatibility points

| # | Site | What it does | Change that could affect it |
|---|---|---|---|
| C1 | `tools/CharmModulePatches/**` (12 files), `tools/patch_charm_modules.sh`, `cmake/SetupCharmModuleFunctions.cmake:21` | Line-based diffs of charmxi output. Context lines include `envelope env; env.setMsgtype(...)`, `_TRACE_*`, `CpvAccess`, `CMK_LBDB_ON`, `CkRegisterEp`. | Any change to charmxi output for `[inline]` marshalled entries or message-typed entries makes the patches fail (build error). recharm reports **9.0.0** (recharm's `charm-version.h`, a recharm build), and no `_v9.0.0` patch exists, so a recharm build silently applies none of them: the inline-depth guard is lost, and `receive_data(MessageType*)` fails to compile (`CMessage_MessageType::__idx` is still emitted by `xi-Entry.C:2503`; only tests instantiate it). In recharm `_TRACE_CREATION_DETAILED` is an inline function (`ck-perf/trace.h:409`), so the parentheses fix is not needed there. |
| C2 | `AlgorithmArray.ci:78` and 3 siblings; `Invoke.hpp:24-46` | `[inline]` receive_data: a direct call with forwarded C++ objects when `ckLocal()` is non-null; otherwise a marshalled PUP message. | Transport changes do not reach the inline path. A change to `[inline]` code generation or `ckLocal` semantics interacts with C1. |
| C3 | `BoundaryMessage.cpp:53-145`, `CharmRegistration.hpp:137`, `InboxTags.hpp:170-187`, `Test_AlgorithmMessages.cpp` | Custom `pack`/`unpack`. A same-node message carries raw pointers to the sender's data (`owning == false`). The receiver keeps the message in a `unique_ptr` until the step is consumed, then `delete`s it. `CkAllocBuffer` is called in `pack`. | It requires that `pack()` runs before any copy of message bytes and that same-process delivery passes the pointer unchanged (the test asserts this). An intra-process ring buffer or copy would break the test and the no-copy design. Rendezvous/ring receive buffers must survive long retention and `delete` (CkFreeMsg). Only tests use this path today. |
| C4 | `Reduction.hpp:35,101-104,166-178`; `CharmMain.tpp:102` | Custom reducer reads `CkReductionMsg::getData()` and builds the result with `buildNew`. The reductiontarget wrapper unmarshals one PUP argument from the reduction payload. | The marshalling format of a single-argument reductiontarget must stay "plain PUP bytes". A change to the reduction message layout would affect it. |
| C5 | `Reduction.hpp:301-316`; `SetupEqualRateRegions.hpp:165-178`; `Amr/.../ElementsRegistration.hpp:219,227` | Section reductions through `CkMulticastMgr`, with a cookie that is never refreshed. | Migration and load balancing, if section internals change. |
| C6 | `Main.hpp:228-273,835-878`; `DistributedObject.hpp:528,559,656-740` | Load balancing through a one-element AtSync indicator while all elements have `usesAtSync=false`. A QD precedes LB and checkpoints. Element pup re-registers with observers. | Persistent regions torn down and rebuilt at LB. Because QD runs first, no messages are in flight at LB or checkpoint time. |
| C7 | `ArrayIndex.hpp` (custom `CkArrayIndex`, `CK_ARRAYINDEX_MAXLEN == 3` assert); `ArrayComponentId.hpp` (`CkArrayIndex::hash()`) | Index layout dependence. | Not a comm-layer item, but any change to the CkArrayIndex layout (e.g. the objid work) affects it. |
| C8 | `Main.hpp:533-534` | `CkEntryOptions::setGroupDepID` orders group creation after the GlobalCache nodegroup. | Must keep its semantics. |
| C9 | `Main.hpp:491,592` | Possible implicit FIFO between two startup broadcasts to the same nodegroup (B.2.12). | The redesign must not reorder them, or SpECTRE needs a guard. Low impact: no readers found outside `src/Parallel`. |
| C10 | `support/Charm/v7.0.*.patch` | Patches Charm++'s configure, `ckhashtable.h` and `pup_util.C`. | Only relevant if those files change; none touch messaging. |

Not present, recorded as absent: zerocopy and RDMA APIs, `nocopy*`, `CkDevice*`, Converse sends/handlers/CmiAlloc/CmiFree, the reconverse persistent API, CkDirect, `[nokeep]`, envelope access in source, CkCopyMsg/CkReferenceMsg, message re-send, `CMK_` tests in source, and reliance on message order between two objects.

#### Candidates for the persistent family

Sizes are given as formulas because the code computes them from meshes. Numbers marked "e.g." are illustrations, not values from the code.

1. **DG boundary/mortar plus ghost exchange (evolution, every step or substep).**
   - Code: `Evolution/DiscontinuousGalerkin/Actions/ComputeTimeDerivative.hpp:954` (array) or `:945` (nodegroup collection); subcell ghosts at `DgSubcell/Actions/ReconstructionCommunication.hpp:302,629`.
   - Partners: 2·Dim face neighbours (6 in 3D), up to `maximum_number_of_neighbors(3) = 24` with h-nonconforming faces (`Domain/Structure/MaxNumberOfNeighbors.hpp:15-26`). They are fixed between AMR and LB phases.
   - Payload: `BoundaryData<Dim>` (`BoundaryData.hpp:43-51`) = meshes + `TimeStepId` + mortar `DataVector` (mortar points × boundary-correction components × 8 B) + optional ghost `DataVector` (ghost-zone width × face points × variables, plus 2×variables of RDMP data).
   - Sizes are bounded and change only on p-refinement or a DG/FD switch. E.g. N=10 per dimension and about 50 components gives about 40 KB per face.
   - The nodegroup path already does put + atomic decrement + notify on zero inside a node (`SendDataToElement.hpp`, `AtomicInboxBoundaryData`). This is the put-decrement pattern the persistent API targets.
2. **Elliptic DG operator mortar exchange, every linear-solver iteration.** `Elliptic/DiscontinuousGalerkin/Actions/ApplyOperator.hpp:278`. Partners: face neighbours. Size: mortar points × fields × 8 B. Partners and sizes are fixed for a given grid.
3. **Schwarz subdomain overlap exchange, every Schwarz iteration.** `LinearSolver/Schwarz/Actions/CommunicateOverlapFields.hpp:150` and `Schwarz/ElementActions.hpp:506`. Partners: face neighbours. Size: overlap extent × face points × fields.
4. **Multigrid restriction and prolongation, every cycle.** `LinearSolver/Multigrid/Actions/RestrictFields.hpp:154` (children to parent) and `Multigrid/ElementActions.hpp:430` (parent to children). Up to 2^Dim children per parent, with volume field sizes.
5. **Limiter neighbour data, every step.** `ParallelAlgorithms/Actions/LimiterActions.hpp:186`. Partners: face neighbours. Size: limiter `PackagedData`, which is small (means and extents).
6. **Worldtube coupling, every step.** `CurvedScalarWave/Worldtube/ElementActions/SendToWorldtube.hpp:164` sends spherical-harmonic coefficients from elements to the worldtube singleton (many-to-one). `SingletonActions/SendToElements.hpp:82` sends 1 or 4 coefficients × 2 fields back (one-to-few). The partner set is the fixed set of elements next to the worldtube.
7. **Cce worldtube boundary data, every step or interpolation time.** `Cce/Actions/BoundaryComputeAndSendToEvolution.hpp:123,224,231,291,391`. The singleton receives a fixed size determined by l_max.
8. **Scalar reductions and broadcasts every solver iteration.**
   - Elements send inner products to a ResidualMonitor singleton through `contribute_to_reduction` (`Gmres/ElementActions.hpp:116,375,456`; `ConjugateGradient/ElementActions.hpp:84,159,217`; `NewtonRaphson/ElementActions.hpp:208,470`).
   - The monitor broadcasts a few doubles back to all elements through `receive_data` (`ResidualMonitorActions.hpp` sites).
   - Partners are fixed and sizes are a few bytes. This is a counter/notify candidate rather than a bulk one.
9. **Many-to-one gathers at observation or horizon-find intervals.**
   - observers: element → group → node writer → writer on node 0 (`IO/Observer/VolumeActions.hpp:149,675`; `ReductionActions.hpp:219,475`);
   - apparent-horizon finder: element volume data → singleton (`ApparentHorizonFinder/Events/FindApparentHorizon.hpp:195`);
   - interpolation: elements → interpolation target (`Interpolation/Events/InterpolateWithoutInterpComponent.hpp:441`).
   - Partners are fixed between AMR/LB phases. Sizes vary with the observed fields.

### B.3 Quinoa

- **App:** Quinoa (executables `inciter`, `meshconv`, `unittest`). **Repo:** https://github.com/quinoacomputing/quinoa, branch `develop`.
- **Commit:** `3b14062ba321ae3ee1689337ac6f871f60579c6f`, 2026-11-12 16:43:03 -0700 ("testing the overset restart"). Clone: a shallow clone.
- **TPL repo:** quinoa-tpl `master` `5a34b5a47f38c42823faae53e02ef584a361e00d`, 2026-11-12 ("update charm to fix overset/collide restart capability"). Clone: a shallow clone, no submodules.
- **Scanned:** 601 source files (.ci, .cpp, .hpp, .h, .in): 568 under `src/` and 33 under `tests/unit/`. Also scanned: the 22 CMakeLists.txt in src/ and tests/unit, `cmake/*.cmake`, `tests/regression/**/CMakeLists.txt`, `doc/pages/*.dox`, `tools/docker`, and quinoa-tpl `CMakeLists.txt`.
- **Excluded:** no third-party code is vendored in the Quinoa repo; TPLs are git submodules of quinoa-tpl and were not cloned. Regression data (meshes, baselines), `doc/images` and `.git` were not scanned.
- **Method:** grep only. Nothing was built or run.

#### Summary
- **Charm++ features used.** All communication uses marshalled entry methods (parameters are STL containers serialized with PUP), SDAG `when` joins, and reductions. None of the following appear: CMessage_ classes, zerocopy, Converse calls, TRAM, sections, delegation, CkLoop, GPU messaging, CMK_ macros in C++.
- **Array layout.** There are 14 1D chare arrays. Per mesh, the solver array (ALECG, DG, FV or OversetFE) and the ALE, ConjugateGradients, BiCG, Ghosts, Refiner, Sorter and TransferDetails arrays are bound to Discretization (`bindTo`). Elements call each other through `ckLocal()`. Arrays are filled by dynamic `insert`/`doneInserting`.
- **Main time-step traffic** is halo exchange with the neighboring chares:
  - Node-based schemes (ALECG, OversetFE) send shared-node partial sums to node-sharing neighbors (`NodeCommMap`), twice per Runge-Kutta stage, 3 stages per step.
  - Cell-based schemes (DG, FV) send ghost-element data to face neighbors (`Ghosts::m_sendGhost`), 2-5 exchanges per stage.
  - Each payload is a `std::vector<size_t>` of node or element ids plus a `std::vector<std::vector<real>>`. The id list is re-sent on every exchange.
- **Collectives.** Each step does a min-dt allreduce whose result is broadcast to the whole array. Every diagnostics interval there is a custom PUP-serialized reduction to a singleton chare (Transporter), followed by a broadcast. The CG and BiCG linear solvers use per-iteration allreduces.
- **Overset meshes** (OversetFE) transfer the solution every step through the Charm++ `collidecharm` library. Collisions are funnelled to PE 0 by `CollideSerialClient`.
- **Field output** goes many-to-one inside each node, to the MeshWriter group branch on `CkNodeFirst(CkMyNode())`.
- **Runtime services:**
  - AtSync load balancing every `lbfreq` steps, with an optional non-blocking mode;
  - disk checkpoint/restart (`CkStartCheckpoint`);
  - AMR, which rebuilds the communication maps.
- **Build:** Charm++ must use the **MPI machine layer**, because Zoltan2/Trilinos, Omega_h and `MPI_Allreduce` in exception handling call MPI directly from inside entry methods. Charm++ is pinned to a charm-7.0.1-based branch plus a patch to the collide library.

#### B.3.1 Interface files
- **.ci files:** 37, all under `src/`. 13 are unit-test only (`src/UnitTest`) and 2 are unit-test mainmodules (`src/Main`).
- **Chare kinds:**
  - mainchare: 5 (Main ×4, `m2mtransfer.ci:12` LibMain).
  - chare: 13. Transporter (`transporter.ci:21`), execute ×4, and the rest are unit tests.
  - group: 6. MeshWriter, M2MTransfer, LBSwitch, ChareStateCollector, and the two `CkArrayMap`s (LinearMap, UnsMeshMap).
  - nodegroup: 4. Partitioner (`partitioner.ci:28`), QuietCerr, and `MPIRunner<Proxy>` ×2.
  - array [1D]: 14. Discretization, ALECG, DG, FV, OversetFE, ALE, Ghosts, Refiner, Sorter, ConjugateGradients, BiCG, TransferDetails, plus CGReceiver and TestArray in unit tests.
  - No 2D/3D arrays and no custom index. 9 declarations are `[migratable]`.
- **Messages:** no `message` declarations; `[packed]`/`[varsize]`: none.
- **Message-pointer entries:** CkReductionMsg* in 7 entries; CkDataMsg* in 5 (`ale.ci:39-41`, `cgreceiver.ci:25-26`); CkArgMsg* in 5.
- **Marshalled array parameters (3):**
  - `transporter.ci:68` `boxvol(tk::real meshdata[n], int n)`;
  - `transferdetails.ci:35` `Collision colls[nColls]`;
  - `transferdetails.ci:39` `PotentialCollision colls[nColls]`.
- **Entry attributes:** reductiontarget 50, exclusive 5 (`partitioner.ci` partition/addMesh/recvMesh, `mpirunner*.ci` rungroup), expedited 2 (`tutsuite.ci:57`, `tutsuiteinciter.ci:59`; unit-test output). inline, immediate, nokeep, threaded, sync, local, createhere, createhome, aggregate, whenidle, notrace, python, accel: **0**.
- **Other declarations:** initnode 7 (six `registerReducers`, one `quiet`); initproc 1 (`lbswitch.ci:19`); readonly 27.
- **Parameter keywords:** nocopy, nocopypost, nocopydevice: **none**.
- **SDAG:**
  - 40 SDAG entries (`wait4*`), 40 `when`, 40 `serial`, 1 `forall` (`transporter.ci:94`, which matches on reference number `[meshid]`); overlap and case: 0.
  - 94 `*_complete` trigger entries; each exchange is joined by `when own*_complete(), com*_complete()`.
- **Templates:** templated chares `TUTTest<Proxy>` (chare) and `MPIRunner<Proxy>` (nodegroup), unit-test harness only. Templated entry methods: none.

#### B.3.2 Messages in C++
- **CMessage_ subclasses, CkAllocMsg, CkReferenceMsg:** none.
- **CkCopyMsg 2, CkFreeMsg 2.** `LoadBalance/LinearMap.cpp:85,88` and `UnsMeshMap.cpp:190,193`. `populateInitial` copies the array-creation message for each local element, then frees it. Both maps are used only in unit tests (`tests/unit/LoadBalance`).
- **`delete msg`: 7 sites.** CkArgMsg in the 4 Main constructors and LibMain (`M2MTransfer.cpp:53`). CkReductionMsg in `Transporter.cpp:1334` (pdfstat), `:1547` (diagnostics) and `Main/Init.hpp:151` (dumpstate). Each is deleted after `PUP::fromMem(msg->getData())`.
- **Received messages never freed** (none are stored in containers; none are re-sent):
  - `Transporter.cpp:1442` `collectDtAndForces(CkReductionMsg*)`: a tuple reduction, once per OversetFE step;
  - `ALE.cpp:604,638,716` `applied/helmholtz/solved(CkDataMsg*)`: once per ALE linear solve;
  - `tests/unit/LinearSolver/TestConjugateGradients.cpp:64,72`.
- **Messages built by the app:**
  - `CkDataMsg::buildNew(sizeof(real), &x)` ×5: `ConjugateGradients.cpp:241,575`, `BiCG.cpp:267,615,793`, sent through a stored CkCallback;
  - `CkReductionMsg::buildNew` ×4 in custom reducers;
  - `CkReductionMsg::buildFromTuple` ×1 (`OversetFE.cpp:1119`, then `contribute(advMsg)`).
- **`reinterpret_cast<CkArgMsg*>(CkMigrateMessage*)` ×4** at `Main/Inciter.cpp:248-254`. The Main restart constructor reads argc/argv from the migrate message.
- **Static pack/unpack/alloc, envelope access (UsrToEnv/EnvToUsr/envelope), CkSetRefNum/CkGetRefNum, priorities and queueing (CkEntryOptions, setPriority, CK_QUEUEING_):** none.

#### B.3.3 Zerocopy and RDMA
- **Calls:** CkNcpyBuffer, CkSendBuffer, CkDeviceBuffer, CkDevicePersistent, CkNcpyMode, CK_BUFFER_, CkPostBuffer, CkMatchBuffer, CkRdmaWrapper, CkRdma, CkDirect, CmiDirect: **none**.
- **Words:** ncpy, zerocopy, zero-copy: **none**, including comments. "persistent", "RDMA" and "one-sided": none.

#### B.3.4 Converse-level calls
- **Messaging:** sends (CmiSyncSend etc., CmiPushPE/Node), handlers and message memory (CmiRegisterHandler, CmiSetHandler, CmiAlloc, CmiFree, CmiReference): **none**.
- **Scheduler:** CsdEnqueue, CqsEnqueue, CmiDeliverMsgs, CsdScheduler, CsdSchedulePoll: **none**.
- **Persistent API:** CmiPersistent, CmiCreatePersistent, CmiUsePersistentHandle, CmiDestroyPersistent, CmiDestoryPersistent, CmiCreateCompressPersistent: **none**.
- **Locks, barriers, fences:** CmiLock, CmiCreateLock, CmiNodeBarrier, CmiNodeAllBarrier, CmiMemory*: **none**.
- **Topology:** no Cmi-level calls. The Ck-level node calls CkMyNode, CkNumNodes and CkNodeFirst have 15 hits in 5 files. Examples:
  - `Discretization.cpp:990` and `Refiner.cpp:1058` send field output to `m_meshwriter[CkNodeFirst(CkMyNode())]`;
  - `Partitioner.cpp:318,655` map chares to nodes and send mesh chunks to the target node.

#### B.3.5 Aggregation, multicast and delegation
- **TRAM, sections (CProxySection_, CkMulticast, CkSectionInfo), delegation (ckDelegate, CkDelegateMgr), comlib:** **none**.
- **Charm++ collide library** (`-module collidecharm`). 6 calls:
  - `M2MTransfer.cpp:58` `CollideCreate` + `CollideSerialClient`;
  - `TransferDetails.cpp:47` `CollideRegister`;
  - `TransferDetails.cpp:131,160` `CollideBoxesPrio`;
  - `Discretization.cpp:218` `CollideSerialClientRestart`.
- **How collide is used:**
  - Internally the library aggregates voxel messages and reduces the collision list with `concat` to PE 0.
  - `collisionHandler` then runs on PE 0 and sends `processCollisions` to every destination chare (`M2MTransfer.cpp:137`).
  - Each destination chare sends `determineActualCollisions` to the source chares (`TransferDetails.cpp:221`), and the source chares reply with `transferSolution` (`:279`).

#### B.3.6 Collectives
- **`contribute(`:** 56 calls in 16 files.
- **Reduction operators:** nop 27, sum_double 13, sum_ulong 7, min_double 5, max_double 2, max_ulong 2, tuple 1 site (7 elements). Several sites contribute a `std::vector` directly, e.g. `Refiner.cpp:661`, `Discretization.cpp:268`.
- **Custom reducers:** 4 `addReducer` calls.
  - `Discretization.cpp:594` (PDF merge), `ElemDiagnostics.cpp:50` and `NodeDiagnostics.cpp:45` (diagnostics), `ChareStateCollector.cpp:39` (hash map).
  - Each reducer deserializes with `PUP::fromMem` and reserializes with `PUP::sizer`/`PUP::toMem` into `CkReductionMsg::buildNew`, e.g. `DiagReducer.cpp:63-142`.
  - Tuple reduction: `OversetFE.cpp:1110-1123`; read back with `toTuple` at `Transporter.cpp:1453`.
- **CkCallback forms:**
  - reductiontarget `CkCallback(CkReductionTarget(X,m), proxy)`: 56;
  - entry method `CkCallback(CkIndex_X::m(), proxy[i])`: 46;
  - ckExit, resumeThread, function pointer: 0;
  - callbacks stored in members and later invoked with `.send(...)`: 20 sites.
- **Broadcasts:**
  - Transporter calls `m_scheme[meshid].bcast<...>()` at 13 sites and makes whole-proxy calls on Refiner, Sorter, Partitioner and MeshWriter at about 12 sites (mostly setup).
  - Per step: the min-dt result is broadcast to the whole array (`ALECG.cpp:1001`, `FV.cpp:594`), and `bcast<refine>` follows each diagnostics reduction (`Transporter.cpp:1647`).
  - CG and BiCG broadcast reduction results every iteration (`ConjugateGradients.cpp:227,464`).
  - In setup, `Sorter.cpp:357` `thisProxy.offset(...)` is a broadcast from every element, nchare² deliveries.

#### B.3.7 Local access and node-level parallelism
- **ckLocal(): 45 hits in 12 files.** Calls go between bound arrays: Discretization to ALE (`Discretization.cpp:291-336`), ALE to ConjugateGradients (`ALE.cpp:297-731`), solver to Discretization (`OversetFE.hpp:428`), and in TransferDetails (`M2MTransfer.cpp:98,105`).
- **ckLocalBranch(): 13 hits in 5 files.** stateProxy (Ghosts), m2mtransferProxy (M2MTransfer, TransferDetails).
- **Not used:** CkLocalBranch, CkLocalNodeBranch, CkLoop, std::thread.
- **`#pragma omp`:** only `declare simd`, 4 sites in `Base/Vector.hpp` and `Mesh/DerivedData.hpp`.
- **Kokkos:** `Kokkos::initialize()`/`finalize()` in the Partitioner nodegroup (`Partitioner.cpp:99,688`), for Trilinos. A build-level Kokkos CUDA option exists (`src/CMakeLists.txt:115`), but the source contains no Kokkos kernels.

#### B.3.8 Migration, load balancing, checkpoint, quiescence detection and futures
- **Load balancing:**
  - `usesAtSync=true` ×4 and `AtSync()` ×4 (`ALECG.cpp:1675`, `DG.cpp:2185`, `FV.cpp:1052`, `OversetFE.cpp:1718`). AtSync is called when `It % lbfreq == 0` or `It == 2`.
  - With the `nonblocking` flag, `next()` is called right after `AtSync()`.
  - ResumeFromSync is defined 4 times and calls `next()` unless nonblocking (`ALECG.cpp:507-516`).
  - migrateMe and CkMigrate (other than CkMigrateMessage constructors): 0.
  - LB is turned off at startup: `TurnManualLBOn` in initproc `LBSwitch.cpp:39`. It is turned back on after setup by creating the LBSwitch group (`Transporter.cpp:1230`).
- **CkMigrateMessage constructors:** 23 hits in 20 files.
- **PUP:** `pup(` 192 times in 71 files. PUP::able: none (comment only, `Scheme.hpp:31`). Proxies are kept in a `std::variant` inside Scheme, which is pupped.
- **Checkpoint:** `CkStartCheckpoint` at `Transporter.cpp:1683`, every `rsfreq` steps, to disk. CkStartMemCheckpoint: 0. Restart goes through `Main(CkMigrateMessage*)`.
- **Quiescence detection:** `CkStartQD` at `Main/Init.hpp:125`, only under the `-q` debug option; quiescence is reported as a logic error. CkWaitQD: 0.
- **Futures and threads (CkFuture, CthSuspend, CthAwaken, CkCallbackResumeThread):** none.
- **Load balancers:** CMake links `-module CommonLBs`. Regression tests use `+balancer RandCentLB` (10) and `GreedyRefineLB` (1), with `+LBDebug 1 +cs`.

#### B.3.9 GPU
- hapi, cudaMemcpy, cudaIpc, hipMemcpy, CK_DEVICE, CMK_CUDA, nocopydevice, RAJA: **none**.
- Kokkos CUDA appears only as a compile and link wrapper (`src/CMakeLists.txt:115-140`, `Main/Inciter.cmake:50`). There is no device-memory messaging.

#### B.3.10 Internals
- **Headers:**
  - `charm++.h`, `charm.h`, `pup.h` and `pup_stl.h`, each included through a wrapper in `src/NoWarning/`;
  - `collidecharm.h` (`M2MTransfer.hpp:7`, `TransferDetails.cpp:18`);
  - generated `*.decl.h`/`*.def.h` files, through NoWarning wrappers;
  - `mpi.h` (`NoWarning/mpi.hpp`).
- **CMK_ macros:** none in C++. CMake tests two:
  - `CMK_SMP` (`cmake/FindCharm.cmake:150`, from conv-mach-opt.h), which sets `EXCEPTIONS_WRITE_TO_CERR`;
  - `CMK_RANDOMIZED_MSGQ` (`FindCharm.cmake:41-49`, from conv-autoconfig.h), which is detected and reported only.
- **_entryTable, _chareTable, Cpv/Ckpv/Cksv, _register\*:** none.
- **Runtime internals the app touches:**
  - `chareIdx = -1` in 20 files (22 hits). It writes Chare's internal member in every array element's constructor and migrate constructor. Per the comment at `Refiner.cpp:163-170`, this works around the charm 8.0.1 `chare_objs` table.
  - `CkGroupID(p).idx` is used as a map key at `M2MTransfer.cpp:76,93,97,104`.
  - The CkArgMsg cast described in B.3.2.
- **Custom array maps:** `tk::LinearMap` and `tk::UnsMeshMap` (CkArrayMap with procNum and populateInitial). They are used only in unit tests.
- **CkArrayIndex subclasses, CkLocMgr:** none.
- **CkArrayOptions:** `Scheme.hpp:132` `bindTo(discproxy)`; `M2MTransfer.cpp:78-80` `bindTo` + `setNumInitial`.

#### B.3.11 Build and version
- **Build line** (`quinoa-tpl/CMakeLists.txt:604-631`):
  - `buildold LIBS mpi-linux-x86_64 [CHARM_EXTRA_ARGS] [compiler] --build-shared --with-production -jN`. `--with-production` is used for Release builds; `--disable-charmdebug` is added on Alpine.
  - The machine layer is `mpi` (`:219,241`), or `multicore` when AMPI is enabled.
- **Options from the docs:**
  - SMP: `CHARM_EXTRA_ARGS="smp"` (`doc/pages/build.dox:193`), run with `+ppn`.
  - Randomized-queue debug build: `--enable-error-checking;--with-prio-type=int;--enable-randomized-msgq` (`build.dox:185`).
  - Projections: `--enable-tracing;--enable-commthread-tracing`.
- **Version:** submodule `src/charm` points to UIUC-PPL/charm `374907eb8` ("Migratable collidev701 (#3922)", 2026-06-03), on branch `charm-7.0.1` (v7.0.0 + 3 commits). There is no minimum-version check in CMake.
- **MPI requirement:** an MPI machine layer is required (`doc/pages/build_system.dox:61`).
- **Patch:** `cmake/charm-suppress-debugout.patch`, applied with `patch -p1` (quinoa-tpl `:617`). It comments out 17 `std::cout` lines in `src/libs/ck-libs/collide/collidecharm.C`; communication is unchanged. It does not apply to the recharm tip, whose collidecharm.C has no `std::cout`.
- **Modules:** `-module CommonLBs -module collidecharm` (`src/Main/CMakeLists.txt:13`; `src/CMakeLists.txt:301`).
- **reconverse, LCI:** no mention.

#### B.3.12 Ordering assumptions
- No comment or code relies on message order between two objects, and no exchange uses sequence numbers.
- **Synchronization method.** Exchanges use per-exchange counters (`if (++m_nrhs == NodeCommMap().size())`, `ALECG.cpp:1150`) and SDAG `when` joins. Stage separation comes from the dependency chain: a neighbor cannot send stage s+1 data until it has our stage s data. FIFO delivery is not used.
- **`fromstage` in DG.** `DG::comsol` carries `fromstage` (`DG.cpp:537`), but only to decide whether p-adaptive ndof/interface data is present at stage 0.
- **Randomized-queue testing.** The project tests explicitly under randomized message queues (`build.dox:177-185`, `contributing.dox:187`, `tests/regression/.../asynclogic/CMakeLists.txt:9`), plus RandCentLB migration tests.
- **Restart ordering.** `Discretization.cpp:211-221` adds a reduction barrier because collision messages could reach a PE before its collideMgr branch was restored.

#### Compatibility points
1. **CkCopyMsg/CkFreeMsg on the array-creation message** (`LinearMap.cpp:85-88`, `UnsMeshMap.cpp:190-193`). Change that could affect it: received-message allocation. The message comes out of the locally held CkMarshalledMessage, and the maps are used in unit tests only.
2. **Received messages never freed:**
   - `Transporter.cpp:1442` (CkReductionMsg, per OversetFE step);
   - `ALE.cpp:604,638,716` (CkDataMsg, per ALE CG solve);
   - `TestConjugateGradients.cpp:64,72`.
   - If received buffers come from a per-pair ring and are released on free, these hold ring slots indefinitely. The messages are small and usually same-PE (ALE is bound to CG, so its CkDataMsg is a local send), so whether they use the ring depends on the design.
3. **`reinterpret_cast<CkArgMsg*>` of the CkMigrateMessage** in the Main restart constructor (`Main/Inciter.cpp:248-254`). It depends on how restart builds the mainchare's migrate message.
4. **Runtime internals:** `chareIdx = -1` (20 files) and `CkGroupID(p).idx` (`M2MTransfer.cpp:76-104`). Neither is messaging, but both break if Chare or CkGroupID internals change.
5. **Collide library** (`-module collidecharm`; `TransferDetails.cpp`, `M2MTransfer.cpp`, `Discretization.cpp:218`).
   - It is Charm++-internal messaging: aggregator, voxel array, `concat` reduction to PE 0.
   - It must keep working, including across migration and restart. The app pins a custom collide-fix branch and patches it.
6. **MPI interop.** Zoltan2 is called inside the `[exclusive]` `Partitioner::partition` on all nodes (`Partitioner.cpp:225`, `ZoltanInterOp.cpp:150`). Omega_h uses `MPI_COMM_WORLD` (`Omega_h_MeshReader.cpp:66`), and `MPI_Allreduce` runs in ExceptionMPI. The new transport must coexist with direct MPI calls from entry methods on the mpi layer. Quinoa cannot run on reconverse or another non-MPI layer as built today.
7. **Migration.**
   - AtSync/ResumeFromSync on the 4 solver arrays, with 8 bound arrays migrating together.
   - Nonblocking mode keeps the halo exchanges running during LB: `AtSync(); if (nonblocking) next();` at the 4 sites listed in B.3.8.
   - Any adoption of persistent regions must handle teardown and rebuild while sends are in flight. AMR (`resizePostAMR`, `Discretization.cpp:506-529`) also replaces `NodeCommMap`, so it is a second rebuild point.
8. **`[exclusive]` nodegroup entries** (5) and **`[expedited]`** (2, unit-test only). Their semantics must survive the transport change, since an SMP build is supported.
9. **Ordering:** no assumptions (B.3.12). The app is a good randomized-order test case.
10. **Not touched by Quinoa:** zerocopy, nocopy*, CkDevice*, the reconverse persistent API, CkDirect, Converse sends, handlers, CmiAlloc and envelope access. None of the APIs that will be reimplemented or removed are used.

#### Candidates for the persistent family
All of these send to the same partners every iteration, with sizes fixed between AMR and LB events. Payloads today are `vector<size_t> gid` (re-sent every time) plus `vector<vector<real>>`, so they would need flattening into a contiguous region; the gid list could be exchanged once per rebuild.

| Pattern | Code | Partners | Per-message payload | Frequency |
|---|---|---|---|---|
| ALECG/OversetFE node partial sums: gradients `comChBndGrad`, rhs `comrhs` | `ALECG.cpp:1042-1046, 1119-1123`; OversetFE same | node-sharing chares, `NodeCommMap().size()` | shared nodes × (8 B gid + 3·ncomp reals) and × (8 B + ncomp reals); ncomp=5 for CompFlow | 2 exchanges × 3 RK stages per step |
| DG/FV ghost-cell exchange `comsol`, `comreco`, `comlim` (DG also `comale`, `comrefine`, `comsmooth`) | `DG.cpp:518-537, 869-882, 970-984`; FV same | face-neighbor chares, `m_sendGhost.size()` | ghost elements × (8 B tetid + ncomp·rdof reals for u + nprim·rdof for prim [+2 size_t]); rdof 4 (P1) or 10 (P2) | 2-3 per RK stage, 2-3 stages per step |
| CG solver q=A·p halo `comq` (+ `comres`/`comx` at start/end) + 2 allreduces/iter | `ConjugateGradients.cpp:409-418, 464, 227` | `NodeCommMap` neighbors | shared nodes × (8 B + ncomp reals) | every CG iteration (ALE mesh smoothing) |
| BiCG halo `comq`, `comt` (+ `comres`, `comx`, `comx2`) + 4-5 allreduces/iter | `BiCG.cpp:449, 643, 759` | `NodeCommMap` neighbors | as CG | every iteration (implicit/IMEX DG) |
| ALE node exchanges `comvort`/`comdiv`/`compot`/`comfor` | `ALE.cpp:413, 428, 666, 828` | `NodeCommMap` neighbors | shared nodes × (8 B + 1-3 reals) | per ALE mesh-velocity update |
| Min-dt allreduce + broadcast; diagnostics many-to-one (custom reducer → Transporter) | `ALECG.cpp:1000`, `NodeDiagnostics.cpp:167` | all elements | 8 B; NUMDIAG × ncomp reals | every step; every diag interval |
| Field output many-to-one per node (chares → MeshWriter on node's first PE); DG/FV `comnodeout` halo first | `Discretization.cpp:990`, `DG.cpp:668` | chares on node → 1 PE | whole chare mesh + all fields (large, variable) | output interval; poor fit (sizes change with AMR) |
| Overset transfer through collide | `TransferDetails.cpp:221, 279` | geometry-dependent, changes as the mesh moves | `vector<SolutionData>` (index + ncomp reals each) | every OversetFE step; poor fit (partners vary) |

### B.4 Enzo-E

| | |
|---|---|
| App | Enzo-E (framework Cello in `src/Cello`, application Enzo in `src/Enzo`) |
| Repo, branch | https://github.com/enzo-project/enzo-e, `main` (shallow clone) |
| Commit | `4798687a1c0e46489af679a555e22ad3f992fede`, 2025-08-13 16:54:54 -0400 ("Merge pull request #428 from gregbryan/double-fix") |
| Files scanned | 645 source files in `src/` (7 `.ci`, 271 `.cpp`, 312 `.hpp`, 5 `.h`, 46 `.F`, 2 `.c`, 1 `.y`, 1 `.l`) plus CMake, `config/`, `.circleci/`, `test/`, `tools/` (704 files in all); 96 `doc/**/*.rst` for build instructions and keywords |
| Excluded | `src/External/` (vendored pngwriter: `pngwriter.cpp/.h`, `pngconf.h`) |
| Other branches | only `main` and `pre-commit-ci-update-config`; none suggest communication work |

#### Summary

- All data movement is ordinary entry-method invocation on chare-array elements (`Block`/`EnzoBlock`, one element per AMR octree block, custom index `Index`). There is no Converse-level messaging, no zerocopy API, no TRAM, no sections and no GPU code.
- Bulk data (ghost zones, particles, fluxes, refine/coarsen payloads, output, checkpoint) travels in 8 custom-packed message classes (`MsgRefresh`, `MsgRefine`, `MsgCoarsen`, `MsgAdapt`, `MsgOutput`, `MsgInitial`, `MsgState`, `EnzoMsgCheck`). Each holds a `DataMsg` that points at the sender's live `FieldData`. The static `pack()` serializes that live data into a buffer from `CkAllocBuffer`. The static `unpack()` allocates a new message with `CkAllocBuffer` and keeps the raw received buffer (`buffer_`) so that ghost arrays can be read directly from it. The app frees that buffer later with `CkFreeMsg`.
- The app tells same-PE delivery from remote delivery by whether `unpack()` ran (`is_local_`). For a same-PE send it reads the sender's field arrays through raw pointers at receive time.
- Synchronization uses counters (class `Sync`, plus `sync_count_`/`sync_max_` in `Block`), early-arrival lists, reductions (`contribute`, 33 sites), and `CkStartQD` for the adapt phases. One varsize message, `FieldMsg`, serves the multigrid solvers.
- Ghost refresh works like this. Each block sends one `MsgRefresh` per neighbor face, edge and corner (26 neighbors in 3D at uniform resolution, up to 56 next to finer blocks). It sets its expected count to the number of messages it sent. It processes arrivals and then does a zero-payload neighbor handshake (`p_control_sync_count`) before it continues.
- Load balancing: Charm++ `AtSync` (TreeLB by default) and an app-driven `migrateMe` space-filling-curve balancer. AMR inserts blocks with `insert()` and destroys them with `ckDestroy()`.

#### B.4.1 Interface files

- **.ci files: 7.** `Cello/{main,main_enzo,main_mesh,main_simulation,mesh,simulation}.ci`, `Enzo/enzo.ci`. The mainchare declaration is in `Cello/main_include.h`, which four `.ci` files `#include`.
- **Chare kinds.**
  - mainchare: 1 (`Main [migratable]`, main_include.h:9).
  - chare: none.
  - group: 5. `Simulation`, `EnzoSimulation : Simulation`, and `MappingArray`/`MappingTree`/`MappingIo : CkArrayMap`. All are `[migratable]`.
  - nodegroup: none.
  - array: 7.
    - `Block` and `EnzoBlock : Block` use `array[Index]`.
    - `EnzoLevelArray` uses `array[Index3]`.
    - `IoReader`, `IoWriter`, `IoEnzoReader` and `IoEnzoWriter` use `array[1D]`.
- About 184 entry methods: 48 take `CkReductionMsg*`, 1 takes `CkArgMsg*`, and 16 take app messages. The rest are marshalled. The marshalled ones include arrays: `char a[n]` in `p_refresh_child`, `p_output_write`, `p_method_infer_*`; `long double dot[n]` plus `std::vector<int>` in `p_dot_recv_*`; `enzo_float field_data[nf]` in `p_transfer_data`.
- **Messages: 9 declared** (mesh.ci:85-94, enzo.ci:123).
  - `FieldMsg { char a[]; }` is the only varsize message.
  - The other 8 are plain `message X;` declarations whose C++ classes define static `pack`/`unpack`. The charmxi registration `X::pack` picks those up, so they act as packed messages.
  - The keywords `[packed]` and `[varsize]` occur 0 times.
- **Entry attributes** (`entry *[`): 0 hits. inline, expedited, immediate, nokeep, threaded, sync, local, exclusive, reductiontarget, createhere, createhome, aggregate, whenidle, notrace, python and accel are each 0.
- **Parameter keywords:** nocopy 0, nocopypost 0, nocopydevice 0.
- **SDAG:** when, serial, overlap, forall and case are each 0.
- **Templates:** no templated entry methods or chares.
- **Other declarations:** 13 `initnode` functions (6 register custom reducers, 6 create node locks, 1 registers the turbulence reducer) and 22 `readonly` declarations.

#### B.4.2 Messages in C++

- **`CMessage_` subclasses: 9.** `Cello/charm_FieldMsg.hpp:11`, `charm_Msg{Adapt,Coarsen,Initial,Output,Refine,Refresh,State}.hpp`, `Enzo/enzo-core/EnzoMsgCheck.hpp:19`.
- **Allocation and free calls.**
  - CkAllocMsg 0, CkCopyMsg 0, CkReferenceMsg 0.
  - **CkFreeMsg 13**: 7 in destructors and 6 in `update()` methods, all on `buffer_`, the raw received buffer.
  - **CkAllocBuffer 16**: one in every `pack` and one in every `unpack`.
  - Representative call sites:
    - `charm_MsgRefresh.cpp:66`: `CkAllocBuffer(msg,size)` allocates the packed buffer. The buffer carries a copy of `msg`'s envelope. `delete msg` follows at :77.
    - `charm_MsgRefresh.cpp:97-113`: `unpack` calls `CkAllocBuffer(buffer,sizeof(MsgRefresh))`, does a placement `new`, and saves `buffer_ = buffer`. `data_DataMsg.cpp:279` sets `field_array_u_` to a pointer *into the received buffer*.
    - `charm_MsgRefresh.cpp:127`: `CkFreeMsg(buffer_)` after the ghost data has been copied into the field (in `update`).
- **Static pack and unpack:** 8 classes, 16 functions. No static `alloc`. `FieldMsg` uses the generated `new (narray) FieldMsg` (EnzoSolverMg0.cpp:949, :1029; EnzoSolverDd.cpp:468).
- **Unusual details.**
  - Every `pack` except `MsgState::pack` begins with `if (msg->buffer_ != nullptr) return msg->buffer_;` (for example charm_MsgRefine.cpp:126). If a received message were re-sent, this would return the old received buffer with its old envelope.
  - The app avoids re-sending received messages. `problem_MethodOutput.cpp:366` says "copy incoming message and delete old (cannot reuse!)": the copy constructor resets `buffer_`.
  - `MsgState::unpack` (charm_MsgState.cpp:87-107) never frees the received buffer. That buffer leaks once per PE per restart.
- **Received messages stored instead of deleted.**
  - `Block::refresh_msg_list_` (mesh_Block.hpp:1045). `MsgRefresh` messages that arrive before the block enters that refresh wait here (control_refresh.cpp:221) until `refresh_wait` (:133-148).
  - `Block::adapt_msg_list_` (control_adapt.cpp:607-608) holds `MsgAdapt` until `adapt_ready_`.
  - `EnzoSimulation::msg_refine_map_` (EnzoSimulation.cpp:113) holds `MsgRefine` until the inserted block's constructor fetches it (EnzoBlock.cpp:44 → `get_msg_refine`).
  - Mg0 and Dd solvers store `FieldMsg*` in block scalar data (EnzoSolverMg0.cpp:648, :756; EnzoSolverDd.cpp:204, :318) until the `Sync` count completes.
  - Each of the 7 classes that keep `buffer_` holds the raw received buffer from `unpack` until `update()` or the destructor.
  - Neither list is PUPed. `Block::pup` (mesh_Block.cpp:339-345) clears `refresh_msg_list_` on unpacking, so the code assumes the lists are empty at migration.
- **Re-sent messages:** none. Output forwarding copies the message first (problem_MethodOutput.cpp:367, :409).
- **Envelope access** (UsrToEnv, EnvToUsr, `envelope`): 0 direct uses. `CkAllocBuffer` reads and copies the envelope internally.
- **CkSetRefNum and CkGetRefNum:** 0.
- **Priority and queueing** (CkSetQueueing, CkPriorityPtr, CkEntryOptions, setPriority, CK_QUEUEING_, CkSetMsgPriority): 0.

#### B.4.3 Zerocopy and RDMA

- **Calls:** CkNcpyBuffer, CkSendBuffer, CkDeviceBuffer, CkDevicePersistent, CkNcpyMode, CK_BUFFER_, CkPostBuffer, CkMatchBuffer, CkRdmaWrapper, CkRdma, CkDirect and CmiDirect each have 0 hits, in source, docs and comments.
- **Words** `ncpy`, `zerocopy`, `zero-copy`, `rdma`, `persistent`: 0 hits (the only `ncpy` matches are `strncpy`).
- **Related intent:** comments "WARNING: double copy" at EnzoSolverMg0.cpp:951 and :1031 (field data → temporary array → `FieldMsg`).

#### B.4.4 Converse-level calls

- **Messaging and handlers.** CmiSyncSend and its variants, CmiPushPE/CmiPushNode, CmiRegisterHandler, CmiSetHandler, CmiAlloc, CmiFree and CmiReference: all 0.
- **Scheduler.** CsdEnqueue, CqsEnqueue, CmiDeliverMsgs, CsdScheduler, CsdSchedulePoll: 0.
- **Persistent API.** CmiPersistent, CmiCreatePersistent, CmiUsePersistentHandle, CmiDestroyPersistent, CmiDestoryPersistent, CmiCreateCompressPersistent: 0.
- **Locks and barriers.** CmiCreateLock 6, CmiLock 8, CmiUnlock 8 (`CmiNodeLock`), in 6 files: problem_MethodCloseFiles.cpp, mesh_Hierarchy.cpp, problem_InitialValue.cpp, data_FieldFace.cpp, EnzoSolverBiCgStab.cpp, EnzoInitialMusic.cpp.
  - data_FieldFace.cpp:23 forces `#define CONFIG_SMP_MODE`, and :446 takes a node-wide lock around `face_to_face`, the same-PE ghost copy.
  - mesh_Hierarchy.cpp:221 locks around node-wide block counters.
  - CmiNodeBarrier and CmiNodeAllBarrier: 0.
- **Fences.** CmiMemory*Fence: 0.
- **Topology.** Cmi* topology calls: 0. Ck-level calls: CkNumNodes 6, CkMyRank 1 (monitor_Monitor.hpp:114), and `CkNumPes()/CkNumNodes()` as node size (problem_MethodCloseFiles.cpp:75, EnzoInitialMusic.cpp:560).
  - The I/O throttle assumes PEs are numbered contiguously per node (`CkMyPe()/node_size`).
  - `cello::index_static()` = `CkMyPe() % CONFIG_NODE_SIZE` (cello.hpp:743) indexes per-PE static arrays.
- **Blocking inside entry methods.** `std::this_thread::sleep_for` throttles I/O inside entry methods (problem_MethodCloseFiles.cpp:85, EnzoInitialMusic.cpp:570), with a node lock held around file closes.

#### B.4.5 Aggregation, multicast and delegation

- TRAM (MeshStreamer and variants, tram): none.
- Sections (CProxySection_, CkSectionInfo, CkMulticast, CkSectionID, ...): none.
- Delegation (ckDelegate, CkDelegateMgr): none.
- Comlib: none.
- Enzo-E builds its own tree collectives over the block array with point-to-point sends. Examples: the BiCgStab dot product (EnzoSolverBiCgStab.cpp:1700, :1757) and the Morton/Hilbert weight and index passes (problem_MethodOrderMorton.cpp:107, :172).

#### B.4.6 Collectives

- **`contribute(`: 33 sites in 19 files.** Most are in EnzoSolverCg (5), MethodOrderMorton and MethodOrderHilbert (3 each), and control_initialize (3). `control_sync_barrier` (control_charm.cpp:201) is the generic phase barrier.
- **Custom reducers: 7 `CkReduction::addReducer`** (charm_reductions.cpp:8, 58, 108, 131, 159, 187; EnzoMethodTurbulence.cpp:187). There are 7 `CkReductionMsg::buildNew`, 14 `reducerType`, 0 `tupleElement`/`setElement`. Built-ins used: concat, sum_int, sum_double, min_double, max_int.
- **CkCallback forms.**
  - Entry method plus whole array (`thisProxy`). This is the common case, so most reduction results are broadcast to all blocks.
  - Entry method plus array element: `CkCallback(int ep, CkArrayIndexIndex(index_), thisProxy).send(NULL)` (control_charm.cpp:217, :319; compute_Solver.cpp:164). Blocks send these to themselves to continue after a sync.
  - Entry method plus group element on PE 0 (control_restart.cpp:187, EnzoMethodCheck.cpp:100, EnzoMethodBalance.cpp:75).
  - Entry method plus mainchare, as the `CkStartQD` target.
  - Entry-point ints from `CkIndex_X::y()` are stored in `Refresh` objects and PUPed.
  - No reductiontarget, ckExit, resumeThread or function-pointer callbacks.
- **Broadcasts: about 35 explicit sites.**
  - `Main` broadcasts phase transitions to `block_array()` (main.cpp:127-306, 14 sites).
  - Others: `p_method_balance_migrate`/`_done`, `p_check_done`, `p_restart_done`, `p_method_infer_exit`.
  - Group broadcasts: `proxy_enzo_simulation.p_initialize_state(MsgState*)` (control_restart.cpp:619) is a broadcast of a custom-packed message.
  - In addition, about 40 reduction callbacks broadcast their result to the whole array.

#### B.4.7 Local access and node-level parallelism

- `ckLocalBranch(`: 2 hits (cello.cpp:199, enzo.cpp:9). They return the local `Simulation` group branch, which the app uses everywhere, including to pass stored `MsgRefine`/`EnzoMsgCheck` pointers to new blocks.
- `ckLocal(`, CkLocalBranch, CkLocalNodeBranch, CkLoop: 0.
- `#pragma omp`: 2, both `simd` (EnzoRiemannUtils.hpp:300, EnzoRiemannImpl.hpp:332).
- std::thread: none created (only `this_thread::sleep_for`).
- Kokkos: 1 comment (view_ViewCollec.hpp:252).

#### B.4.8 Migration, load balancing, checkpoint, QD and futures

- **Load balancing and migration.**
  - `usesAtSync = true` (mesh_Block.cpp:80), `setMigratable(!is_root)` (:257).
  - `AtSync()` (control_stopping.cpp:231) and `ResumeFromSync()` (:237).
  - App balancer: `migrateMe(ip_next)` (EnzoMethodBalance.cpp:118). Each migrated block's migration constructor sends `p_method_balance_check` to `EnzoSimulation[0]` (EnzoBlock.cpp:26). That group element counts to `count_total+1` (EnzoMethodBalance.cpp:91, :131), then calls `doneInserting` and broadcasts `p_method_balance_done`.
  - Dynamic insertion: `block_array()[index].insert(ip, MsgType::msg_refine, ip)` (EnzoSimulation.cpp:116). Deletion: `ckDestroy()` (control_adapt.cpp:1004). `doneInserting` is called 5 times.
- **PUP:** 558 `pup(` hits. 132 `PUPable` declarations in `.ci` (48 mesh, 84 enzo) and 439 `PUPable_decl`/`PUP::able` lines in C++.
- **Checkpoint:** `CkStartCheckpoint(dir, cb, false, 1)` (main.cpp:112, the 4-argument form). CkStartMemCheckpoint 0, CkRestart 0. There is also an app-level HDF5 checkpoint (`EnzoMethodCheck`, `IoEnzoWriter`, `EnzoMsgCheck`).
- **Quiescence detection:** `CkStartQD` 1 site (control_charm.cpp:194). It is reached from 6 adapt-phase transitions per adapt cycle (control_adapt.cpp:166, :243, :245; mesh_Block.cpp:252; control_charm.cpp:83). CkWaitQD 0.
- **Futures and threads:** CkFuture, CthSuspend, CthAwaken, CkCallbackResumeThread: 0.
- **Load balancers named:** build defaults `-module CommonLBs -balancer TreeLB` (CMakeLists.txt:150-161). Docs mention `+balancer GreedyLB` (getting_started_frontera.rst:50). Inputs use the app's own "balance" method.

#### B.4.9 GPU

hapi, HAPI, cudaMemcpy, cudaIpc, hipMemcpy, CK_DEVICE, CMK_CUDA, nocopydevice, Kokkos and RAJA: no code. Docs mention GPUs only as a future direction. config/msu_hpcc_gcc.cmake loads a CUDA module but does not use it.

#### B.4.10 Internals

- **Charm++ headers included:** `charm++.h` and `pup_stl.h` only, plus the generated `*.decl.h`/`*.def.h`. No internal headers (`envelope.h`, `ck.h`, `register.h` and so on). `charm.hpp` is the app's own header.
- **`CMK_` macros tested in C++:** none. CMake reads two macros at configure time:
  - `CMK_RANDOMIZED_MSGQ`, read from `<include>/../tmp/conv-autoconfig.h` (FindCharm.cmake:130-150, called at :306). A missing file is a fatal error.
  - `CMK_SMP`, by compiling a probe against `conv-mach-opt.h`/`conv-autoconfig.h` (FindCharm.cmake:330-370).
  - A reconverse build satisfies both: `tmp` links to `include`, and `CMK_SMP` is 1.
- **Runtime internals** (`_entryTable`, `_chareTable`, CkpvAccess, CpvAccess, CksvAccess, `_register*`): 0.
- **Custom array index:** `CkArrayIndexIndex : CkArrayIndex` (mesh_Index.hpp:249-256) does a placement `new` of a 3-int `Index` into `CkArrayIndex::index` and sets `nInts=3`. `Index` is `PUPbytes`. `CkArrayIndexIndex3` is the same for `Index3`.
- **Custom array maps:** 3 `CkArrayMap` groups with `procNum` (charm_MappingArray.cpp:22, charm_MappingTree.cpp:22, charm_MappingIo.cpp:20). `CkArrayOptions.setMap` at mesh_Factory.cpp:71, control_restart.cpp:143, EnzoMethodCheck.cpp:60. CkLocMgr: 0.

#### B.4.11 Build and version

- **How Charm++ is built:**
  - CI (`.circleci/config.yml:10, 46`): Charm++ 7.0.0 with `./build charm++ netlrts-linux-x86_64 -j4 --with-production`.
  - Docs (getting_started.rst:39-75) recommend v7.0.0 built with CMake, `-DNETWORK=mpi` (clusters) or `netlrts` (laptops), `-DSMP=OFF`. Frontera, Pleiades and Expanse use mpi with `SMP=OFF`.
  - The app's `-Dsmp=ON` (default OFF) adds `CONFIG_SMP_MODE`. CUDA is not used.
- **Minimum version:** none checked in code. main.cpp:113-114 says the 2-argument `CkStartCheckpoint` was for "version < 7.0.0", so 7.0.0 is the de facto minimum.
- **Patches to Charm++:** none. CMakeLists.txt:83-92 has a workaround flag `bypass_charm_mem_leak` (ON, defines `BYPASS_CHARM_MEM_LEAK`) for a Charm++ memory leak when a message is passed to an array-element constructor through `insert(msg)`. The code now always uses the bypass (EnzoBlock.cpp:308-313 keeps the old form as a comment), so the macro is unused.
- **Modules:** `-module CommonLBs` and `-balancer TreeLB` (if `balance=ON`), `-tracemode projections` (if `use_projections`).
- **Reconverse and LCI:** not mentioned.
- **Build hazard:** `FindCharm.cmake` requires `charmrun` (`FIND_PACKAGE_HANDLE_STANDARD_ARGS(... CHARM_RUN ...)`), and tests launch through charmrun. A reconverse build has no `charmrun` in `bin/`, so configuring against it needs `-DCHARM_RUN=...`. That is a cache override, not a source change.

#### B.4.12 Ordering assumptions

- No comment or code claims to rely on FIFO order between two objects, and no message carries a per-sender sequence number.
- Mechanisms that guard against early arrival:
  - **Refresh:** `MsgRefresh` carries `id_refresh`. Arrivals before the block reaches READY are buffered (control_refresh.cpp:206-222). A neighbor cannot send round k+1 of the same refresh id before this block finishes round k, because every Method refresh ends in a `sync_neighbor` handshake (problem_Method.cpp:52-54; control_charm.cpp:206-262).
  - **Adapt:** `MsgAdapt` carries `adapt_step_`, and the receiver asserts it equals its own step (control_adapt.cpp:678-682). The commented-out early `return` at :677 shows that arrivals from other steps were once dropped. Phases are separated by QD.
  - **Morton order:** uses a reduction "to ensure counters initialized before first entry method can arrive" (problem_MethodOrderMorton.cpp:51-52).
- problem_MethodFluxCorrect.cpp:82 says "neighbor_flux causes synchronization errors; using neighbor_leaf". That is a count mismatch, not an ordering problem.

#### Compatibility points

Each item gives the site, what it does, and the planned change that could affect it.

1. **Raw received buffers kept after `unpack()` and freed later with `CkFreeMsg`.** All custom packed messages except `MsgState` do this: charm_MsgRefresh.cpp:113/:127/:35, charm_MsgRefine.cpp:309/:369/:93, and the same in MsgCoarsen, MsgAdapt, MsgOutput, MsgInitial and EnzoMsgCheck.
   - Ghost arrays are read in place from the received buffer (data_DataMsg.cpp:279, :372).
   - If the buffer is waiting in `refresh_msg_list_`, it is held for a whole compute phase.
   - **Affected change:** message family. A mid-size ring-buffer slot would stay occupied for that time. `CkFreeMsg` must accept a buffer whose message the runtime already replaced through `unpack`, and it must accept `nullptr`.
2. **`CkAllocBuffer(msg,size)` in `pack` and `CkAllocBuffer(buffer,sizeof(X))` in `unpack`** (16 sites). These rely on `CkAllocBuffer` copying the envelope of an existing message, and on `pack`/`unpack` being allowed to return a different pointer.
   - **Affected change:** message family internals and the envelope layout.
3. **The local versus remote decision depends on whether pack/unpack ran** (`is_local_`, charm_MsgRefresh.cpp:101; data_DataMsg.cpp:360-373; charm_MsgRefine.cpp:352-366).
   - For a same-PE send, the receiver reads the sender's `FieldData*`, `FieldFace*` and `Adapt*` directly (control_refresh.cpp:351; control_adapt.cpp:377, :934). The local child-creation path is `proxy_enzo_simulation[CkMyPe()].p_refine_create_block` (EnzoFactory.cpp:242).
   - `MsgOutput` carries raw `MethodOutput*` and `FileHdf5*` pointers across processes and back (charm_MsgOutput.cpp:138-139).
   - **Required by the message family:** a delivery to a different PE, including one in the same process, must call `pack`/`unpack`. A same-PE delivery must not.
4. **`pack()` reads the sender's live block data through pointers held in the message.** For example `DataMsg::save_data` → `face_to_array` (data_DataMsg.cpp:197).
   - **Affected change:** rendezvous. If the send path delayed calling `pack()` until after the send call returned, the message would carry data from a later state.
5. **Received messages stored for later.** `refresh_msg_list_`, `adapt_msg_list_`, `msg_refine_map_`, and the Mg0 and Dd `FieldMsg` slots (B.4.2).
   - **Affected change:** message family, for messages held a long time.
6. **`if (buffer_) return buffer_;` in pack** (charm_MsgRefine.cpp:126 and 6 others). This path is unused today because forwarding copies the message. If it ran, it would send a stale envelope.
   - **Affected change:** message family, for re-sent received messages.
7. **`MsgState::unpack` leaks the received buffer** (charm_MsgState.cpp:87-107). A leaked buffer in a ring-buffer slot would never be released.
   - **Affected change:** message family.
8. **`CkStartQD` drives the adapt phases** (control_charm.cpp:194). Any rendezvous or put traffic must be counted by QD.
   - **Affected change:** message family and persistent family.
9. **Migration and dynamic membership.**
   - `AtSync`/`ResumeFromSync` (control_stopping.cpp:231/:237) and `migrateMe` (EnzoMethodBalance.cpp:118).
   - `insert`/`ckDestroy` every adapt phase (EnzoSimulation.cpp:116, control_adapt.cpp:1004).
   - `Block::pup` drops buffered message lists (mesh_Block.cpp:339-345).
   - **Affected change:** migration. Regions must be rebuilt at all three kinds of event.
10. **Converse locks.** `CmiCreateLock`/`CmiLock`/`CmiUnlock` (6 files). These are not messaging, but they are Converse API. data_FieldFace.cpp:446 takes the lock on the same-PE ghost copy.
    - **Affected change:** Converse-level calls.
11. **Build-time probes and launcher.** `CMK_RANDOMIZED_MSGQ`, `CMK_SMP`, `../tmp/conv-autoconfig.h` and the `charmrun` requirement (FindCharm.cmake). LB modules (`CommonLBs`, `TreeLB`).
    - **Affected change:** none in the comm layer. This is a build compatibility point for reconverse.
12. **Entry methods that sleep.** Entry methods sleep with `sleep_for` (problem_MethodCloseFiles.cpp:85, EnzoInitialMusic.cpp:570). On reconverse, which has no comm thread, a sleeping PE makes no network progress.
    - **Affected change:** progress assumptions only.
- **Not present:** zerocopy APIs, nocopy keywords, [nokeep], CkReferenceMsg/CkCopyMsg, envelope access, internal headers, `CMK_` macros in C++, Charm++ patches, and pairwise-order dependence.

#### Candidates for the persistent family

Sizes assume double precision, a block of n³ cells, ghost depth g (inputs use 4 in 55 files and 3 in 14), and nf fields in the refresh's field list. The partner set is fixed between adapt phases. Adapt (and the `p_refresh_child`/`MsgCoarsen` traffic) rebuilds it. Migration changes where partners run, not which partners a block has.

1. **Ghost refresh** (`refresh_load_field_face_`, control_refresh.cpp:337-357 → `p_refresh_recv`).
   - **Pattern:** every Method refreshes at least once per cycle (`ir_post_`, control_compute.cpp:57). The CG, BiCgStab and Jacobi solvers refresh every iteration (EnzoSolverCg.cpp:306, :340; EnzoSolverJacobi.cpp:276).
   - **Partners:** with `min_face_rank=0` there are 26 at uniform level in 3D. With finer neighbors there are up to 56 (4 per face, 2 per edge, 1 per corner). Several messages can go to the same coarser block. When `coarse_padding>0`, extra "coarse array" messages go to third blocks (control_refresh.cpp:363-622).
   - **Sizes:** about g·n²·nf·8 B per face (n=16, g=4, nf=10: 80 KB; n=32: 320 KB). About g²·n·nf·8 B per edge (20 to 40 KB). About g³·nf·8 B per corner (5 KB). Data to a coarser neighbor is restricted before sending (data_FieldFace.cpp:283). Data from a coarser neighbor is prolonged by the receiver (:376).
   - **Counting today:** `Sync::set_stop(count)`, where count is the number of messages this block *sent* (control_refresh.cpp:80-89). Asymmetric padded cases count receives explicitly ("only count receives", :442).
     - `p_refresh_recv` increments with `advance()` if the state is READY, or else buffers the message.
     - Completion means `stop==0 || (is_done && READY)` (:169-170). It runs `refresh_coarse_apply_` and then the callback through `control_sync`.
   - **Fit with the counter API:** this maps to a counter with N set at refresh start. Arrivals before the block started must not fire the action. The app already solves this elsewhere by adding 1 to N for its own call.
   - **Landing buffers:** the ghost zones are strided across several fields, so a put would land in a per-(neighbor, face) buffer, and the receiver would still run `array_to_face`.
2. **Neighbor handshake after each refresh** (`p_control_sync_count`, control_charm.cpp:252/:285).
   - **Pattern:** zero-payload messages to the same 26 to 56 neighbors, counted against `num_neighbors+1` (:260, :294-321). The action is a self-send through `CkCallback(ep, idx, proxy)`.
   - **Fit:** this is a pure remote counter increment. It is also exactly the app-level "receiver buffer is free" guarantee that a put-with-notify into a persistent landing buffer needs before the next round.
3. **Flux correction** (`MethodFluxCorrect`, problem_MethodFluxCorrect.cpp:120; `refresh_load_flux_face_`, control_refresh.cpp:1414-1505).
   - **Pattern:** once per cycle. Each block sends to its face neighbors only (6 in 3D at uniform level).
   - **Payload:** only toward a coarser neighbor, as coarsened `FaceFluxes`: nf·(n/2)²·8 B (n=32, nf=5: 10 KB). Same-level and finer neighbors get empty messages that only count. The refresh also carries the conserved fields.
4. **Multigrid restrict and prolong** (EnzoSolverMg0.cpp:584-588, :714-719, :909-1060; EnzoSolverDd.cpp:186, :294).
   - **Restrict:** children send to their parent, a many-to-one gather. There are 2^rank = 8 contributions plus 1 for the parent itself (`set_stop(1+num_children)`, :228). Each is about (n/2)³·8 B (n=32: 32 KB).
   - **Prolong:** the parent sends to its 8 children, about (n/2+2g)³·8 B each.
   - **Frequency:** every V-cycle.
   - **Copies:** each `FieldMsg` is a double copy (:951), so this is a direct put candidate.
5. **BiCgStab tree dot product** (EnzoSolverBiCgStab.cpp:1700, :1757).
   - **Pattern:** a gather from 8 children up the octree (count `num_children`, :388), then a scatter back down. Several times per iteration.
   - **Size:** n `long double` (tens of bytes) plus a `vector<int>`.
   - **Fit:** a counter-with-small-payload candidate.
6. **Lower-frequency exchanges** (per load-balance or adapt step):
   - The Morton/Hilbert weight gather and index scatter (8 children).
   - The migration count on `EnzoSimulation[0]` (N = number of migrating blocks).
   - The `MsgAdapt` level exchange with neighbors, which is repeated over adapt steps and buffered when the block is not ready.
   - These are counters, not data regions.
7. **Not good region candidates:**
   - Particle refresh (`particle_send_`, control_refresh.cpp:942-984) sends to every neighbor slot, but the size depends on how many particles leave the block. Empty messages are still sent for counting, so it needs a counter plus variable-size messages.
   - Output, checkpoint and restart traffic is not repeated with the same partners.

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
  int p = ghosts.addPiece(faceOffset[f], faceBytes);
  neighborProxy[f].takeTarget(ghosts.target(p, halos, neighborProxy[f]));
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
entry are milestone M1 of phase 4 (charm#4391, open: ckpersistent.C `CkTargetPath::put`,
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
int p = ghosts.addPiece(faceOffset[f], faceBytes);
neighborProxy[f].takeTarget(ghosts.target(p, halos, neighborProxy[f]));  // made for that object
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
  W->>RW: addPiece, then target(p, halos, neighbor): CmiTargetMake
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
  RO->>N: reply to the owner (72 B and 64 B per target, urgent): transfers issued and staged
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
Implemented in milestone M2a: the owner also waits until the counts in the origin objects' replies
have landed, and a counter's destroy until the transfers that named it in `.local` have completed
(`CmiCounterLanded`, `CmiRegionLandedUncounted`, from reconverse#361; ckpersistent.C `regionDetached`,
`counterDetached`, `landWaitPoll`). M1 adds the counts up but does not wait on them.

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
and #4373 (a staged put is registered only when its reader needs RDMA). Proposed: the family's
staged device *puts* would keep this mechanism (10.3.1, step 4; phase 6).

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
  resolution (10.3.1, "Cost of M2b").
- Each names an epoch or a sequence number, so no step depends on the order in which two messages
  arrive (A.4.4).
- In #4312 the closing, the acknowledgement, the resolution, the credit and the DONE are ordinary
  Converse messages. #4393 (open) sends them urgent, ahead of the entry methods already queued
  (10.2).

Implemented: #4312 (ckdevicechannel.C `closingForMigration`, `onClosing`, `sendCloseAck`,
`onCloseAck`, `packForMigration`, `reopen`, `requestResolve`, `replyResolve`, `onResolved`).
Implemented in milestone M2a (charm#4437): `ckDeviceChannelControl` is `[expedited]`, `CkChannel`
sends the resolve and the staged announces to it with `CK_MSG_EXPEDITED`, and the envelope keeps the
option when the location manager forwards them (open question 14).

#### C.9.2 Regions: the owner migrates at a load-balancing step

The application code, one call per region (10.3, step 3), and the step joined with a blocking
`AtSync`:

```c++
void Block::pup(PUP::er& p) {
  // ... pup ghostBuf's contents and the other members ...
  p | ghosts;
  p | halos;
  if (p.isUnpacking()) ghosts.reopen(ghostBuf);
}
// Each iteration that balances: AtSync(), with each round that others feed complete or with a
// contribution landed (puts of its own may be in flight); the next puts go out in ResumeFromSync().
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
  O->>RO: AtSync(): no target use until ResumeFromSync
  W->>RA: AtSync(): each round fed by others complete or with a contribution landed
  RA->>RA: the balancer orders the owner's migration for this step
  RA->>RA: holds: a fired round waiting, a queued action, a partial round or a .local pending delays the pack
  RA->>RA: the check: no destroy in progress, or abort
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
  RB->>RB: the step resumes on every PE together (Q34)
  RB->>W: ResumeFromSync()
  RO->>O: ResumeFromSync(): the next CkPut attaches again and puts directly
```

- Work in progress at the step holds the owner's migration until it completes (10.3, Holds), so no
  transfer is staged and the owner waits for no count of transfers. A round with nothing landed and a
  *put* in flight is not seen; the program must avoid it until the step drain (Q54; 10.3, Not seen).
- The step's resume waits for every origin's acknowledgement, so no origin uses its target before it
  has the new access (10.3, step 5).
- A migration costs two messages per origin object: the access update and its acknowledgement (10.3,
  Cost). Under the later option M2b, an owner migrating at any time closes its origins first, which
  stage their transfers (10.3.1).

Implemented: milestone M2a (charm#4437: ckpersistent.C
`CkPersistentBeforeMigrate`, `CkPersistentPack`, `packOwner`, `sendUpdates`, `handleUpdate`,
`CkPersistentArrived`; cklocation.C `CkLocMgr::migratesAtSyncStep`, `CkLocRec::reportHeldArrival`), on
the Converse calls of reconverse#361 (`CmiCounterMove`, `CmiCounterCreateFrom`,
`CmiCounterActionPending`), with the automatic synchronized resume (Q34). The holds: charm#4448.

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
  O->>RA: AtSync(); its puts may still be in flight
  RA->>RA: the balancer orders the origin's migration for this step
  RA->>RA: CmiAttachmentInFlight over its attachments, and detach callbacks pending: hold until 0
  RA->>RA: detach its attachments, with no callback
  RA->>N: Converse detach notice, once its process's last attachment to the region goes
  RA->>RB: the object, with its records of its targets (state, counts)
  RB->>O: ResumeFromSync()
  O->>RB: the first CkPut on the new PE attaches again
  RB->>N: a registration from the new process, and the put
  N->>RW: the notice and the registration, in either order
```

- An origin with a transfer in flight at its step is held until the transfer completes, since the
  pack frees its source (10.3, Holds and "An origin that migrates"). As merged in M2a it aborted.
- The counts it reports in a later reply cover the transfers it made from the process it left (10.2,
  step 2).
- `CkChannel`, which allows migration at any time, holds the sending element's migration the same
  way while a *put* is in flight; M2b holds regions' origins at any time (10.3.1).

Implemented: milestone M2a (ckpersistent.C `CkPersistentPack`, `heldBy`, `CkPersistentPupElement`),
on `CmiAttachmentInFlight` (reconverse#361). In M1 an origin that holds an attachment aborts its
migration, and one that holds none migrates; in M2a the same holds for a migration outside a step.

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
| regions, owner migration at a step, per origin object (C.9.2, M2a) | access update, acknowledgement; per origin process a notice and a new registration | none | not measured | none (an alloc region's live contents: 1 at the old PE besides the pack) | 1 each | the acknowledgement |
| regions, owner migration at any time, per origin object (10.3.1, M2b, later option) | close, reply, access update; per origin process a notice and a new registration; per `CkGet` made during the migration, a request and an answer that carries the data | none | not measured | 3 per staged host *put* (as a message) | 1 to 2 each | the reply |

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
- An origin makes no *put* through a target whose owner migrates at a step, by the step's rule (10.3).
  Under the later option M2b, and in `CkChannel`, such a *put* is staged, not refused (10.3.1, step 4;
  C.8.4).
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
  acknowledges; the step's resume waits for every acknowledgement (10.3, steps 4-5). Implemented in
  milestone M2a. Under M2b the origin stages its transfers until it arrives (10.3.1, step 6).
- **AtSync step**: a load-balancing step that an element joins with a blocking `AtSync()`. In phase 4
  it is the only point where an element that owns live regions or counters, or holds attachments,
  migrates; work in progress there holds the migration (10.3).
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
- **close**: under the later option M2b, the message the runtime sends each origin object before an
  owner migrates at any time. The origin object stages its later transfers, *detaches* and replies with
  its counts (10.3.1, step 1). Phase 4 (M2a) has no close.
  `CkChannel`'s message for the same purpose is the closing.
- **closing**: `CkChannel`'s message from the owner to its origin before the owner migrates or is
  destroyed. The origin acknowledges it once none of its *puts* is in flight (10.3, A.1).
- **dead contents**: a region's contents that no later reader needs: every target of the region names
  a counter, and each counter has been *re-armed* with nothing landed since. With
  `CkRegion::SkipDeadContents` an owner's migration leaves them out (10.3, "Dead contents").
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
- **layout**: a strided description of a piece: a block size, and a count and a stride for each of
  up to three levels (7.1).
- **local counter**: a counter of the origin, given with `CkPutOpts().local(&c)`, that is
  *decremented* when the source may be used again (4.5).
- **message family**: today's entry-method invocation: marshalled parameters, messages, and the
  zero-copy entry-method APIs (3, 12).
- **migration hold**: `CkChannel`'s count of work in flight on an element; while it is above 0 the
  element does not migrate, and the deferred migration starts when it returns to 0 (10.3.1, 13).
  Regions use it at a step for work in progress (charm#4448; 10.3, Holds); M2b holds origins and
  owners with it at any time (10.3.1).
- **nocopy**: an entry-method parameter attribute about the sender's buffer. The runtime reads the
  array in place and runs the sender's callback when the buffer may be modified again: the Zero
  Copy Entry Method Send API (12.1).
- **nocopypost**: the Zero Copy Entry Method Post API, in which the receiver supplies the buffer
  with `CkPostBuffer`, then or later (13).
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
- **piece**: a part of a region that *puts* write into: an offset and a length, or a layout, numbered
  from 0 in the order the owner declares them (3.1).
- ***put***: `CkPut` or `CmiPut`: writes the origin's source into the target's piece and
  *decrements* the target's counter, if it has one (3.1, 3.3).
- **put with signal**: a network write whose arrival runs a handler at the target with a 16-bit
  value: an RDMA write with immediate data, or LCI's emulation of one (W8, 5.4).
- **quiet**: the state in which an element with live regions, counters or attachments is packed at a
  load-balancing step: no transfer of its own in flight, every *fired* round's action run, no round
  partly filled, no destroy in progress, no `.local` transfer pending, and no use of its targets until
  `ResumeFromSync` (10.3). In M2a as merged, an element not quiet at the step aborted; since charm#4448
  the runtime holds its migration until it is quiet; a destroy in progress, or work that begins in
  `ckAboutToMigrate`, still aborts.
- **rcomp**: LCI's remote-completion id, 15 bits of the immediate data. With the 16-bit signal it
  names one counter of one PE (5.5).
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
- **reply**: an origin object's answer to a detach or a close, with the transfers it issued and
  staged through each target. It is sent once the owner has applied its process's detach notice
  (10.2, step 2; 10.3.1, step 2).
- **resolve, resolution**: `CkChannel`'s pair of messages by which an origin learns where the
  owner's buffer is. The origin's resolve goes to the owner's element, which answers with a
  resolution carrying the buffer's endpoint, an epoch, and whether the buffer is free (10.3.1, step 5;
  A.1).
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
- **source**: the buffer that data are read from: the origin's buffer for a *put*, the owner's piece
  for a *get* (3.1).
- **staged put**: a *put* made while its owner migrates, in `CkChannel` and under the later option
  M2b. For host memory it travels as a message that carries the data, which the owner copies in; for
  device memory the owner reads it from a staging buffer at its new home (10.3.1, step 4). Phase 4
  (M2a) stages nothing: no *put* is made during a step (10.3).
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
