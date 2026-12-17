# Feature combinations: policy and matrix

Each Charm++ feature works alone; the work is in the pairs (a transfer in flight at a load-balancing step, a step that does not stop elements, a checkpoint during either). A pair that is not supported must be refused with a message at the point of use. It must not hang or lose data. This file states the rules for runtime-core pull requests (`src/ck-core`, `src/ck-ldb`, `src/conv-*`, runtime `src/util`, reconverse `src/`) that add or change an API, an option, a build flag, a hold or a refusal, and it holds the matrix of pairs. Background and history: [`reviews/feature-combinations/RATIONALE.md`](https://github.com/charmplusplus/charm-notes/blob/main/reviews/feature-combinations/RATIONALE.md) in charm-notes.

## 1. Status words

| Word | Meaning |
|---|---|
| **supported** | Works, is documented, and has a test that CI runs (or a named substitute run, F5). |
| **rule-checked** | The program must follow a stated rule; a breach aborts with a message. |
| **rule-warned** | A stated rule that the runtime cannot enforce by aborting; it prints a warning that names the rule once the state persists. |
| **rule-unchecked** | A rule stated in the manual; nothing checks it. |
| **refused** | The runtime refuses with a message that names both features, the remedy and the cell id: an abort, or, when the call has a reply channel (for example a rescale request's callback), a reply that carries the message. |
| **not considered, unchecked** | No decision and no check in code: the pair runs unguarded. An empty cell has this status. |

There is no other status. A pair that is expected to work from the design but has no test is "not considered, unchecked", and its note names the mechanism. Planned work is not a status; it goes in section 5.

## 2. Rules

Five rules a reviewer applies to a pull request, and one measured rule.

**F1. Declare the combinations.** The PR description has a section "Combinations" that gives the status of every cell in the feature's row and column (a cell left out is "not considered, unchecked"), a line for disk checkpoint, and the execution contexts below. The section is posted before code review starts (draft PR or issue) and the reviewer reads it first. The PR changes the matrix (section 4) in the same diff, and the reviewer compares the two. Each "not considered, unchecked" line names an issue; when both features are command-line or build options, the PR adds the startup refusal.

Execution contexts, for a PR that adds a handler or an API call; each gets a status word:

- before `_initDone`;
- a scheduler nested in an entry method;
- a Ccd callback;
- a threaded entry method;
- during `CkExit`;
- an inline callback;
- after `+restart`.

**F2. Classify each review finding, then handle it.** The PR carries a table: finding; inside or outside the supported set; action. A PR with no review findings writes "none"; with up to 3 findings, a short list with the same three parts is enough.

- Inside a supported cell: fix it in the PR, with a test that fails without the fix. A fix without a test names the line no test reaches and says why.
- Outside: add one refusal (one check, one message) and file an issue; no fix in this PR.
- A refusal is an abort with a message, or a reply that carries the message when the call has a reply channel. It is never a silent drop or skip. A postponement is a hold (F4), not a refusal.
- A refusal goes at the earliest point where both features are known: at startup when both are options, otherwise at the first use.
- When a breach cannot be detected cheaply, state the rule in the manual and record "rule-unchecked" (or "rule-warned"); do not add code to detect it.
- A defect that predates the PR is filed as an issue. Its priority is judged on three things, each recorded as L/M/H: how likely the case is in real programs, how easy the fix is, and orthogonality, meaning how strongly users expect A with B to work because each works alone. Likely, easy or commonly expected cases get their own PR soon; the others wait.

**F3. Every added hold, hook, buffer or state split names the supported cell that needs it and a test that fails when it is removed.** Code that fails this is removed, or moved to the PR whose cell needs it. The PR states "feature, turn N, step k of m; cells added". To choose between a rule and a mechanism, ask: can the object that makes the call see the state the rule is about? If yes, state the rule and abort on a breach. If no (an owner cannot see a put on its way to it; the runtime, not the program, starts the migration), use a hold through the shared mechanism when it covers the case, otherwise a refusal.

**F4. Holds and checks go in the shared mechanism, and every hold has a bound.**

- Protection against migration uses the location manager's migration hold (`CkLocRec::noteMigrationHold` / `noteMigrationRelease`). A PR does not add a test of a feature's own state to `emigrate`, `ReadyMigrate`, pup, checkpoint or rescale-point code, or says why it must.
- A set of refusal reasons is one function that every site calls (reconverse: `refusal()` in `src/rescale/rescale.cpp`).
- For each hold the PR lists where it is raised, each event that releases it, and the warning text. The bound is one transfer or one step. It does not depend on a later action of the program unless that action is a stated rule (status "rule-warned").
- A hold that persists prints a warning: first after 5 s, then every 10 s.
- No timer decides protocol state or orders a test. A timer may print, or start cleanup of unused state. A message that refers to a step, epoch or broadcast number carries the number, and the receiver checks it.
- Merged code that differs from this rule gets an issue.

**F5. Tests follow the supported set.**

- A supported cell has at least one test that CI runs. Where CI cannot run it (GPU: the CUDA job only builds), the cell names the substitute run: machine and command, in the PR template's site field. The PR names the code whose removal makes the test fail.
- Required shapes for a supported cell's test: a PE with no elements and, in a multi-process run, a process with none; uneven element counts across PEs; 1 process, and 3 or more processes.
- Each refusal check and each rule-checked rule has one test that greps the message: an expected-abort test (the `expect_abort` macro in [`tests/charm++/persistent/Makefile`](../../tests/charm++/persistent/Makefile); in reconverse, `tests/rescale_noop/expect_refusal.cmake`), or a test that checks the refused reply's message. One test per check, not per cell.
- Tests order events by messages (a handshake), never by a delay.
- A corner case outside the supported set gets an issue, not a test.

**F6 (measured). The simple mode does not get slower.** The simple mode is AtSync at a period the program chooses, with a chosen balancer, plus disk checkpoint and restart. The per-message and per-step files are `ck.C`, `cklocation.C`, `ckarray*`, `ckreduction*`, `ckrdma*`, `src/ck-ldb`, reconverse `convcore.cpp` and the scheduler. A PR that changes a function on the per-message or per-step path in them reports, on a production build, before and after, the median of 5 runs on an exclusive node with one PE per core:

- pingpong (`benchmarks/charm++/pingpong`) at small sizes, 8 B to 4 KiB;
- AtSync step time with E elements per PE, for E = 1, 16 and 256; 16 is the normal case. With GPUs, E = 1, 16 and 256 elements per GPU, spread over the PEs that share that GPU.

A difference above about 2%, or above the run-to-run spread, whichever is larger, is explained or removed. A PR that touches a listed file but no function on those paths gives a one-line argument instead: "no function on the delivery or step path changed", or an objdump comparison of the listed functions before and after. Any other PR writes "no listed file". CI does not measure this: its runners are shared and not pinned.

**Tie-breaks.**

- **F2 with itself: a defect that predates the PR, in a supported cell.** Fix it in the PR if the PR's own tests fail without the fix, or if the PR changes that code. Otherwise file it.
- **F3 with F4: building a hold that no application needs yet.** When the shared mechanism already exists and adding the feature to it costs less than writing and testing its refusal, use the mechanism. Otherwise refuse.

## 3. Cell ids

Every cell with a status has an id (M4, P3). One id names one check or rule and can cover several cells. Each refusal and rule-checked message contains its id as `[combo M24]`, and its test greps for that id. A script (`doc/internals/check-feature-combinations.sh`, to be written) reads sections 4.1 and 4.2 and fails when a "refused" or "rule-checked" id has no message in `src/`, or when a cell's test is not in a Makefile or CMakeLists.txt that a CI job runs. No merged message carries an id yet; a PR adds the id when it touches the message.

## 4. Matrix

Merged code only: charm `recharm` at fe2cce7019 and reconverse `main` at 01ca201, 2026-12-11. A PR that changes a cell changes this section in the same diff.

Rows are the ways a migration starts. **P:** the program starts it, so a rule about the element's state at migration can be followed. **R:** the runtime starts it, so the feature needs a hold or a refusal. In "MetaLB picks the step" the program calls AtSync at every iteration and cannot tell which call migrates. In "AtSync by 1 element" the balancer moves elements that did not call AtSync (SpECTRE). In "AtSync, not stopped" elements call AtSync and keep computing (quinoa `-n`). Columns: the post API has four (point-to-point, broadcast, node buffers, device) and insertion three (static; from an element between steps; demand creation). Rescale has no row or column: charm has no rescale request in `recharm` (section 5). Sections are outside this matrix ([section-trees.md](section-trees.md)).

| | regions | post p2p | post bcast | post node | post device | CkChannel | pers. channels | disk ckpt | mem ckpt | GPU pup | timer LB | ins. static | ins. element | ins. demand |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **P: AtSync, all stop** | supported M4 | rule-unchecked M5 | rule-unchecked M45 | not cons., unchecked M53 | supported M43 | supported M6 | rule-unchecked M7 | supported M8 | supported M9 | supported M10 | refused M11 | supported M54 | rule-unchecked M13 | |
| **P: migrateMe** | refused P3 | rule-unchecked M44 | rule-unchecked M45 | not cons., unchecked M53 | supported M43 | | rule-unchecked M7 | | | | | supported M54 | | |
| **R: MetaLB picks the step** | supported M16 | rule-unchecked M17 | not cons., unchecked M52 | not cons., unchecked M53 | not cons., unchecked M55 | not cons., unchecked M18 | rule-unchecked M7 | not cons., unchecked M19 | supported M20 | not cons., unchecked M21 | not cons., unchecked M22 | supported M54 | supported M49 | not cons., unchecked M50 |
| **R: +LBAsync** | refused M24 | not cons., unchecked M25 | not cons., unchecked M52 | not cons., unchecked M53 | not cons., unchecked M55 | supported M26 | rule-unchecked M7 | supported M27 | not cons., unchecked M28 | supported M29 | not cons., unchecked M22 | supported M54 | | |
| **R: AtSync by 1 element** | refused M40 | rule-unchecked M41 | | | | | | | | | | | | |
| **R: AtSync, not stopped** | not cons., unchecked M42 | not cons., unchecked M42 | | | | | | | | | | | | |

### 4.1 Notes by cell id

"CI" says whether a CI job runs the test: yes (`TEST_DIRS` or the examples step of `reconverse-ci.yaml`), syncft (the syncft job), no. Test names are directories under `tests/charm++` and their mode strings unless a path is given.

| Id | Check or rule, and where | Test | CI |
|---|---|---|---|
| M4 | Work in progress holds the migration (`ckpersistent.C`, through the `CkLocRec` hold, #4448). Aborts: `ReadyMigrate(false)` in the step; a bound partner that did not call AtSync; a late target; a step not resumed together. Manual: "Migration, Load Balancing and Checkpoints". | `persistent`: region_holds, region_ready, region_errors | yes |
| P3 | Abort in `ckpersistent.C`: "For migrateMe, ckMigrate or an asynchronous step, destroy them first". | `persistent`: region_errors migrate_owner, migrate_origin | yes |
| M16 | M4's hold. The aborts for bound elements are not tested under MetaLB. | `persistent`: region_migrate owner_sync `+MetaLB`, region_holds queued `+MetaLB` | yes |
| M24 | P3's abort; the message names `+LBAsync`. | `persistent`: region_errors atsync_async (the `AtSyncStart(0)` form; the `+LBAsync` flag has no test) | yes |
| M40 | P3's abort: the element is moved outside its own AtSync step. | none in this shape | no |
| M42 | None. Not examined since #4448 replaced the regions abort with a hold. | none | no |
| M5 | Manual, "Zero Copy Entry Method Post API": no transfer pending when an element migrates; send again only after a reduction that follows ResumeFromSync. Nothing in `ckrdma.C` checks it. | `examples/charm++/zerocopy`; atsync_reduction `-z` | yes |
| M44 | M5's rule. | none | no |
| M45 | M5's rule, for a broadcast post and a migration the program starts. | none with a migration | no |
| M17 | M5's rule; following it costs one reduction per iteration. | none | no |
| M25 | None, and M5's rule cannot be followed: there is no stop and no barrier. A posted buffer can be freed while the get is in flight. | none | no |
| M41 | M5's rule, which such a program can follow only through quiescence detection. | none | no |
| M52 | None. Issues #4383, #4413, #4398. | none | no |
| M53 | None. Issue #4414. | none | no |
| M43 | Migration hold from the start of the transfers (`CkRdmaDeviceIssueRgets`) to the regular entry method (`CkRdmaPostDelivered`, also from CkDyn's `zcArrive` and a generated `[exclusive]` nodegroup wrapper whose lock is taken), the host post's hold; a device message to an element whose migration is pending is not kept back (Q87). Supported for a migration within a process, and for one to another process when no sender has the element's old location; a device message sent after a migration to another process from a third process that has the old location aborts ("Destination process does not match", pre-existing; section 5). Workaround: a build with `-DCMK_GLOBAL_LOCATION_UPDATE=1`, which the manual already requires for migrating GPU applications; migrations must then happen at AtSync (no `migrateMe`, no `+LBAsync`), and AtSync migration across 3+ processes works with it (not run here). [zerocopy-post.md](zerocopy-post.md), Device posts, Known limits. Issue #4459. Substitute run: Delta A40 (jobs 25269176, 25269652), 1 process, 2 processes on 1 node, 2 nodes; 3 processes abort in round 4 (expected). | cuda/d2dtest `-m +balancer RotateLB`; ckdyn `device/migrate`, `device/future`, `migration_counts`; zerocopy/zc_post_exclusive | no (GPU) |
| M55 | Expected from M43's hold, which does not depend on what started the migration. The element keeps running while its migration waits, so a stream of device messages delays the migration until its senders stop. | none | no |
| M6 | Migration hold (`ckdevicechannel.C`; [ckchannel.md](ckchannel.md)). | cuda/migmanifest `-chan 1` | no (GPU) |
| M18 | Expected from M6's hold, which does not depend on what started the step. | none | no |
| M26 | M6's hold; `nocopydevice` sends in flight from the element are not held, transfers into it are (M43, M55; [async-lb.md](async-lb.md)). | cuda/migmanifest `-dropmove -chan 1` | no (GPU) |
| M7 | Rule, not yet in the manual: create a handle to the PE of an object that does not migrate, or destroy and re-create it after the move. A message for an element that moved away is forwarded. | none with a load-balancing step | no |
| M8 | The checkpoint write waits for the step (`ckcheckpoint.C`). | ckpt_restart, restart_manual_lb, jacobi3d-coro | yes |
| M19 | Expected: elements stopped by MetaLB are counted ([async-lb.md](async-lb.md)). | none | no |
| M27 | The checkpoint waits for the step. | load_balancing/ckpt_async | yes |
| M9 | Supported; a rollback after a migration since the checkpoint is refused (P9). | memckpt_rollback | syncft |
| M20 | As M9. | memckpt_rollback `-meta` | syncft |
| M28 | None (AMPI refuses it in `campi.C`). | none | no |
| M10 | Manual, GPU pup; device pointers migrate through the pup. | cuda/gpumigrate, cuda/migmanifest | no (GPU) |
| M21 | Expected: `+MetaLB` measures the pup's device bytes. | none | no |
| M29 | Under `+gpupool` a move whose staging memory was taken aborts. | cuda/migmanifest `-dropmove` | no (GPU) |
| M11 | Abort in `cklocation.C`: "You must use AtSync or Periodic LB separately!" (names no remedy). | none | no |
| M22 | None. | load_balancing/periodic_lb_broadcast_test | no |
| M54 | Static insertion is the common case of every load-balancing test. | load_balancing: lbsweep, meta_lb_test, async_arrival, migrate_then_atsync | yes |
| M13 | Manual, "Load Balancing Chare Arrays" and "Dynamic Insertion": no insertion and no migrateMe between AtSync and ResumeFromSync; `doneInserting()` before AtSync. | dynamic_insertion; meta_lb_test `-insert` | yes |
| M49 | An element's MetaLB sample count travels with it; PEs with no elements keep contributing (#4425, #4434). Open: an insert that crosses a step start. | meta_lb_test `-insert`, `-move` | yes |
| M50 | None. | none | no |

### 4.2 Other pairs

| Pair | Status, id | Check or rule, and where | Test | CI |
|---|---|---|---|---|
| blocking AtSync x MetaLB | supported M1 | manual, "Load Balancing Chare Arrays" | meta_lb_test, async_arrival | yes |
| blocking AtSync under +LBAsync | supported M2 | the call joins the step and waits; TreeLB refuses asynchronous arrivals (`TreeLB.C`) | lbsweep, async_arrival | yes |
| MetaLB x +LBAsync | not cons., unchecked M14 | GPU trigger only by design; the test starts no step without a GPU | async_arrival `+MetaLBGpuTrigger` | yes |
| MetaLB x migrateMe | supported M51 | the sample count travels with the element (#4434) | async_arrival shuffle 3 `+MetaLB` | yes |
| regions x device memory, origin in the owner's process | supported P1 | `ckpersistent.C` passes the memory kind, the device and `CkPutOpts::stream` to reconverse, whose device operations Charm++ installs in a CUDA or HIP build (`CkPersistentInit`); manual, "Device Memory" | `persistent`: region_device (mock device operations); `cuda/persistent`: region_device `+p1`, `-twogpus`, `-xdev`, `-ckmalloc` | yes (mock); GPU: `cuda/persistent` on Delta A100 or A40 (`g5-native` job) |
| regions x device memory, origin on the owner's host through IPC (`+ipc`) | supported P18 | reconverse's IPC mapping of the owner's allocation; `+region_device_ipc` | `persistent`: region_device `expect=ipc` (mock); `cuda/persistent`: region_device `expect=ipc`, with `-ckmalloc +gpupool` | yes (mock); GPU: `cuda/persistent` on Delta A100 or A40 (`g5-native` job) |
| regions x device memory, origin through the network | supported P19 | a put with signal or a one-sided get into device memory; `+region_device_reg_cache` | `persistent`: region_device `expect=network` (mock); `cuda/persistent`: region_device `expect=network`, one host and two | yes (mock); GPU: `cuda/persistent` on Delta A100 or A40 (`g5-native` job) |
| regions x device memory, staged (no one-sided transfers or no put with signal) | supported P20 | reconverse's staging through pinned memory (at most 64 MiB idle per process) | `persistent`: region_device `expect=staged` (mock); `cuda/persistent`: region_device `expect=staged` | yes (mock); GPU: `cuda/persistent` on Delta A100 or A40 (`g5-native` job) |
| regions x device memory x AtSync migration, `CkRegion::alloc` contents | supported P21 | a copy from the device at the pack and one to the new PE's device at the unpack, each waited for (`deviceCopyWait` in `ckpersistent.C`; [persistent-family.md](persistent-family.md), Device contents); the contents are there before `ckJustMigrated`; Kale's decisions Q116 (a) and Q131, 2026-12-16 | `persistent`: region_device `-live` (checks in `ckJustMigrated` and `ResumeFromSync`), `-step` (mock); `cuda/persistent`: region_device_migrate (a 256 MiB region whose owner is its only origin and puts from `ResumeFromSync`) | yes (mock); GPU: `cuda/persistent` on Delta A100 or A40 (`g5-native` job) |
| regions x device memory x AtSync migration, the program's memory | supported P22 | `pup_buffer_device` and `reopen`, which takes the device from the buffer (Q118) | `persistent`: region_device `-step` (mock); `cuda/persistent`: region_device_migrate, with `-ckmalloc +gpupool` | yes (mock); GPU: `cuda/persistent` on Delta A100 or A40 (`g5-native` job) |
| regions x device memory, the program's device work at `AtSync` | rule-unchecked P23 | manual, "Device Memory": the program's device work on a device region is complete when the element calls `AtSync`, and an entry method or action that runs between the `AtSync` and the migration finishes its device work on the region before it returns; the runtime system's copies run on its own stream and do not wait for the program's streams | `persistent`: region_device `-live` (an entry method after `AtSync` that follows the rule: its bytes reach the new PE) | yes (mock) |
| regions x device memory, puts without a counter after quiescence, a get without `.local` or `.done` | rule-unchecked P24 | manual, "Device Memory": quiescence makes no network write visible to device work; give such puts a counter, and gets into device memory `.local` or `.done` | none | no |
| regions x device memory in a build without CUDA or HIP | refused P25 | `ckpersistent.C`: "device regions need a CUDA or HIP build" | `persistent`: region_errors device | yes |
| regions x a stream into a host region of another process | refused P26 | `ckpersistent.C`: "a stream into a host region of another process ... cannot be carried" | `persistent`: region_errors stream_host_remote | yes |
| owner of a device region x migration to a PE whose process sees no device | refused P27 | `ckpersistent.C` (Kale's decision Q103): "an owner of a device region migrates only to PEs with a device" | `persistent`: region_errors device_no_device | yes |
| regions x device memory the network cannot register | refused P28 | reconverse's notice, then `ckpersistent.C`: "the device transfer cannot be carried; see the notice above" | none | no |
| regions x managed (unified) memory | refused P29 | reconverse aborts at the region's creation (`CmiRegionCreate`) | none in charm | no |
| regions x device memory, HIP | not cons., unchecked P30 | the CUDA code through reconverse's HIP table; the HIP CI job compiles `cuda/persistent`; no GPU run yet | none | no |
| regions x device memory x `+gpupoolalloc vmm` | not cons., unchecked P31 | expected: a VMM block has no IPC handle, so transfers from the owner's host go through the network | none | no |
| regions x device memory (alloc) x `+gpupool` | not cons., unchecked P32 | `CkRegion::alloc` device memory comes from `cudaMalloc` or `hipMalloc` through reconverse (`CmiRegionAlloc`), not from HAPI's pool, so `+gpupool`'s admission of arrivals (`needsReservation`, `hapiObjectBlocks`) does not count it; a new PE without the memory aborts in `CmiRegionAlloc` where admission would have held the arrival. The manual tells the program to use a region of `CkDeviceMalloc` memory under `+gpupool` (review finding SS-F1) | none | no |
| regions x device memory x disk ckpt, mem ckpt | rule-checked P2 (disk ckpt); not cons., unchecked P17 (mem ckpt) | a restored region aborts on use; device contents are not checkpointed | none with device memory | no |
| regions x disk ckpt | rule-checked P2 | a restored region, counter or target aborts on use; set it up again | `persistent`: region_ckpt | yes |
| regions x mem ckpt | not cons., unchecked P17 | none | none | no |
| regions x TreeLB subtree step | refused P4 | `ckpersistent.C`; the message names `+LBSyncResume` | `persistent`: region_migrate owner_sync, `tree3-cutoff.json` | yes |
| CkChannel x disk ckpt | rule-unchecked P5 | manual, "GPU Channels": set up endpoints again after a restart | none | no |
| GPU pup x disk ckpt | supported P6 | device pointers come back null; the chare rebuilds | none found | no |
| post API x disk ckpt | not cons., unchecked P7 | general rule: checkpoint when no message is in flight | ckdyn (sequential phases) | yes |
| mem ckpt x migration since ckpt | refused P9 | `ckmemcheckpoint.C` | memckpt_rollback testrestriction | syncft |
| pers. channels x CkLoop | not cons., unchecked P15 | a handle used on a helper PE that did not create it sends an ordinary message and prints nothing | none | no |
| own balancer x `+balancer` | not cons., unchecked P16 | both run, at alternate steps | none | no |
| reconverse no-op rescale x `+ipc`, `+randomized_msgq`, LCW, shmem pool | refused P14 | reconverse `refusal()`, checked at the rescale request (`CmiSetRescalePending`) | reconverse ctest rescale_noop-refuse-* | yes |

Left out on purpose: balancing through an application's own object manager (NAMD; former row "LB by object manager", M46-M48). It is NAMD's own older abstraction, and charm needs no tests for it (Kale, 2026-12-11).

## 5. Planned (not merged; not in the cells)

| Work | PR | Cells it would change |
|---|---|---|
| Post API rules ("PR B": a pending get is a migration hold) | not opened; issue #4382 | M5, M44, M17, M25 to supported; M45 to rule-checked; P7 to supported; new: post x mem ckpt refused (P10), post in `ckAboutToMigrate` rule-checked (P11), partly posted message at a migration rule-warned (P12) |
| No-op rescale in Charm++ (`+rescalable`, step C2a-1) | charm#4458 | new rescale row and column: blocking AtSync with a CentralLB balancer (M3), disk ckpt (M34), a rescale order during startup or in a nested scheduler rule-checked (P13) |
| Rescale refusals at startup, `CmiRescaleRefusal` | reconverse#382 | P14: from the request to startup |
| Rescale that changes the PEs (turn 1) | none yet | refusals for MetaLB (M15), +LBAsync (M23), regions (M30), CkChannel (M32), mem ckpt (M35), timer LB (M37); proposed for live persistent handles (M33); demand creation is to work with rescale |
| MetaLB insertion contract ("PR 2") | none yet | M50 to refused: demand creation, and an insert not made by an element |
| Broadcast post to elements that migrate in | charm#4402 (paused) | M52; with Kale's restriction R1 (no migration while a post or get is pending), M45 and M52 to rule-checked |
| Device post to an element that migrated to another process, sent from a process with its old location (workaround today: a `-DCMK_GLOBAL_LOCATION_UPDATE=1` build, AtSync migrations only) | none yet (follow-up of #4459) | M43: every cross-process migration; d2dtest `-m` round 4 at 3 processes from expected abort to pass |
| Regions in message mode (elastic runs) | none yet | M24, P3, M40 to supported in a second column "regions, message mode" |
