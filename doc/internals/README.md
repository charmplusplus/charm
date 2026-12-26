# Charm++ internals

How the runtime works inside, one chapter per subsystem, written as a
description of the code as it stands. This is the place to start when you
join the group and will work on the runtime rather than on an application.

What belongs here and what does not:

- Each chapter describes the current design: the data structures, the
  protocols between PEs and processes, the invariants, and where in
  `src/` each piece lives. A reader should be able to open the named files
  and recognize what the chapter describes.
- Alternatives considered, measurements, and the history of decisions do
  not belong here. They live in the design documents under `doc/` (for
  example `doc/objid64-design.md` and its companions), which each chapter
  links to. When a design document and a chapter disagree, the chapter is
  wrong or stale: fix the chapter.
- User-facing behavior (what an application programmer calls, what the
  options mean) belongs in the manuals under `doc/charm++/` and
  `doc/converse/`, not here.

Chapters are markdown files in this directory, rendered by GitHub. They are
not yet in the Sphinx tree that builds charm.readthedocs.io; adding them
there needs the `myst-parser` extension in `doc/conf.py` and a toctree
entry, and is planned once there is more than one chapter.

## Chapters

| chapter | status |
|---|---|
| [Object ids and element location](object-ids.md) | written 2026-10-17 (64-bit id redesign, charm #3994) |
| [Routing a send to an array element](array-send-order.md) | written 2026-10-24 (send before the array manager exists, charm #4088) |
| [Array broadcasts and migrating elements](array-broadcast-migration.md) | written 2026-10-25 (broadcast epochs, stored broadcasts, when `stableLocations` applies; AMPI collective hang, charm #4072) |
| [The process-level location table](process-location-cache.md) | one lock-free location table and one index table per process, shared by all PEs and arrays; one location request per process; what the first version leaves out (objid PR 3) |
| [CkChannel: device channels](ckchannel.md) | written 2026-12-03: the tier per pair (copy, CUDA/HIP IPC, RDMA read), push and pull mode, credits, resolution and announces, staged puts while a receiver migrates, `destroy(cb)`, the migration protocol, what CkDyn shares with it, tests |
| [Zero-copy post API: tags per object, migration and checkpoint rules](zerocopy-post.md) | written 2026-12-10, revised 2026-12-11 and 2026-12-13 (point to point only): tables keyed by (object, tag), every migration held by each transfer in flight, messages kept while a migration is pending, posts dropped at the pack and waiting matches carried with the element, messages with several buffers, destruction, the checkpoint's wait, warnings, known limits |
| [CkDyn: dynamic chares for language bindings](ckdyn.md) | written 2026-11-07, updated 2026-11-08: registration, messages, delivery, callbacks and futures, reductions, sections, zero-copy (host and device slots, posts, HAPI callbacks), pup, start-up; the Python binding (charm4py 2, branch `thin`) is described in the charm4py repository |
| Message path: envelope, scheduler, entry method dispatch | not yet written |
| Chare arrays: creation, insertion, migration, sections | not yet written |
| [Section multicast trees: build, rebuild, free](section-trees.md) | written 2026-11-09 (counted free of a replaced tree, charm #4132 item 2) |
| [Nodegroup lookup](nodegroup-lookup.md) | written 2026-11-25: the lock-free table of ready nodegroups read by `CkLocalNodeBranch` and nodegroup message delivery |
| Groups and nodegroups: creation, dependencies, delivery | not yet written |
| Load balancing: the LB framework and TreeLB | not yet written |
| [DiffusionLB: diffusion between processes, placement within them](diffusion-lb.md) | written 2026-12-18 with the port to recharm: the process as the unit, a step's messages from statistics to orders, the neighbour graph and its handshake, the rounds, the selection between processes, the placement within a process, and where each decision function lives |
| [Load measurement for load balancing](lb-measurement.md) | written 2026-12-18: object time and background, the load in the statistics (`stepObj`), elements that set their load; where `predictLBLoad` is called and why, per balancer path; LB user data records, the position and key slots claimed on demand, dump format 5 (after 9.0) |
| [Asynchronous load balancing](async-lb.md) | written 2026-11-27: AtSyncStart/AtSyncWait and `+LBAsync`, the move ledger, `+LBPeerDecision`, the availability vector, MetaBalancer's GPU trigger, measuring while elements run, the helper thread |
| [SFCLB: load balancing along a space-filling curve](sfc-lb.md) | written 2026-12-19 with SFCLB: keys (application key, position, array index), the shares and the midpoint split, the relabel, the protocol of a step over a tree of process roots, the histogram rounds (histogram sort with sampling), the cut within a process, limits, tests, the relation to the simulator |
| [Checkpoint, restart, shrink/expand](memckpt.md) | first section written 2026-11-06: the double in-memory checkpoint and its rollback (syncft option); of the disk checkpoint, how it waits for migrations; the rest of the disk checkpoint and shrink/expand not yet written |
| [No-restart rescale: the Charm++ side](rescale.md) | written 2026-12-11 with the no-op rescale (C2a-1): `+rescalable`, the rescale point's order and handler, the rules it checks (startup finished, no nested scheduler), the survivor pass of `_initCharm` that keeps every handler registration, exit against the rescale point |
| The reconverse layer: what Charm++ asks of the machine layer | not yet written |
| [Coroutine entry methods (ckcoro)](coroutine-sdag.md) | written 2026-11-09 with the prototype: entry methods as C++20 coroutines, the inbox, the restart protocol (design in `doc/coroutine-sdag-design.md`) |
| [Regions, counters and targets: the Charm++ layer](persistent-family.md) | written 2026-12-02 with milestone 1 of phase 4: records and incarnations, target entries and their registration, rounds, control messages, teardown and deletion, the migration of origins and owners at load-balancing steps (milestone 2a: the step check, access updates and the held arrival), quiescence counts, what remains; the Converse layer has its own chapter in reconverse (`contrib/reconverse/doc/internals/persistent-family.md`) |
| [Feature combinations: policy and matrix](feature-combinations.md) | written 2026-12-11: the rules (F1-F6) for runtime-core pull requests that add or change an API, option, hold or refusal; the status words; the matrix of feature pairs for merged code, with notes by cell id; planned work that would change cells |
| [CI tiers](ci-tiers.md) | written 2026-12-15: the pull request tier and the full tier of `reconverse-ci.yaml`, what a pull request's changed files leave out, the per-directory results and the issues the report job files |

## Models

`tla/` holds TLA+ models of protocols described in the chapters, with the TLC
configurations that were run and the counterexamples they produced:
[`tla/process-location/`](tla/process-location/README.md) for the
process-level location table (chapter above; checked for PR #4123). A model
is kept when it found something or when the protocol is likely to change
again; its README says what is modeled, what is not, and how to rerun it.

To add a chapter, copy the shape of an existing one: a one-paragraph
summary, a diagram where the structure has one, the data structures, the
protocols, the limits and their diagnostics, and a closing "where in the
source" list. Keep it to the current state, and link the design document
that holds the reasons.
