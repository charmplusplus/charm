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

Every cell with a status has an id (M4, P3). One id names one check or rule and can cover several cells. Each refusal and rule-checked message contains its id as `[combo M24]`, and its test greps for that id. A script (`doc/internals/check-feature-combinations.sh`, to be written) reads sections 4.1 and 4.2 and fails when a "refused" or "rule-checked" id has no message in `src/`, or when a cell's test is not in a Makefile or CMakeLists.txt that a CI job runs. The rescale request's refusals (#4491) carry their ids; a PR adds the id to an older message when it touches the message.

## 4. Matrix

Merged code only: charm `recharm` with the no-op rescale steps C2a-1 to C2a-3 (#4458, #4482, #4491) and device regions (phase 6, G5), and reconverse `main` at f336a26, 2026-12-18. A PR that changes a cell changes this section in the same diff.

Rows are the ways a migration starts. **P:** the program starts it, so a rule about the element's state at migration can be followed. **R:** the runtime starts it, so the feature needs a hold or a refusal. In "MetaLB picks the step" the program calls AtSync at every iteration and cannot tell which call migrates. In "AtSync by 1 element" the balancer moves elements that did not call AtSync (SpECTRE). In "AtSync, not stopped" elements call AtSync and keep computing (quinoa `-n`). Columns: regions have two (host memory, and device memory, whose contents and device change at a migration: P30, P31), the post API four (point-to-point, broadcast, node buffers, device) and insertion three (static; from an element between steps; demand creation). **Rescale** is the no-op rescale of turn 1 (same PEs, no element moves; `+rescalable`, a `--enable-shrinkexpand` build): a rescale point the program orders with `CkRescaleOrderPoint`, or a request with `CkRescaleRequest` that PE 0 carries out at the end of a `CentralLB` step. Its row gives the features in the columns at a rescale point; its column gives the step modes a request meets. A rescale request is refused by a reply (`CK_RESCALE_REFUSED`) whose text names both features, the remedy and the id, not by an abort. Sections are outside this matrix ([section-trees.md](section-trees.md)).

| | regions | regions device | post p2p | post bcast | post node | post device | CkChannel | pers. channels | disk ckpt | mem ckpt | GPU pup | timer LB | ins. static | ins. element | ins. demand | rescale |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **P: AtSync, all stop** | supported M4 | supported P30, P31 | supported M5 | rule-unchecked M45 | not cons., unchecked M53 | supported M43 | supported M6 | rule-unchecked M7 | supported M8 | supported M9 | supported M10 | refused M11 | supported M54 | rule-unchecked M13 | | supported M3 |
| **P: migrateMe** | refused P3 | refused P3 | supported M44 | rule-unchecked M45 | not cons., unchecked M53 | supported M43 | | rule-unchecked M7 | | | | | supported M54 | | | supported M58 |
| **R: MetaLB picks the step** | supported M16 | not cons., unchecked M61 | supported M17 | not cons., unchecked M52 | not cons., unchecked M53 | not cons., unchecked M60 | not cons., unchecked M18 | rule-unchecked M7 | not cons., unchecked M19 | supported M20 | not cons., unchecked M21 | not cons., unchecked M22 | supported M54 | supported M49 | not cons., unchecked M50 | refused M15 |
| **R: +LBAsync** | refused M24 | refused M24 | supported M25 | not cons., unchecked M52 | not cons., unchecked M53 | not cons., unchecked M60 | supported M26 | rule-unchecked M7 | supported M27 | not cons., unchecked M28 | supported M29 | not cons., unchecked M22 | supported M54 | | | refused M23 |
| **R: AtSync by 1 element** | refused M40 | refused M40 | rule-unchecked M41 | | | | | | | | | | | | | rule-warned M56 |
| **R: AtSync, not stopped** | not cons., unchecked M42 | not cons., unchecked M42 | not cons., unchecked M42 | | | | | | | | | | | | | |
| **R: rescale (no-op)** | refused M30 | refused M30 | supported M31 | | | | refused M32 | refused M33 | supported M34 | refused by request M35 | | refused by request M37 | supported M39 | | | |

### 4.1 Notes by cell id

"CI" says whether a CI job runs the test: yes (`TEST_DIRS` or the examples step of `reconverse-ci.yaml`), syncft (the syncft job), shrinkexpand (the shrinkexpand job, on a `--enable-shrinkexpand` build: `tests/charm++/rescale` on every pull request, and `TEST_DIRS` in the full tier, [ci-tiers.md](ci-tiers.md)), no. Test names are directories under `tests/charm++` and their mode strings unless a path is given.

| Id | Check or rule, and where | Test | CI |
|---|---|---|---|
| M4 | Work in progress holds the migration (`ckpersistent.C`, through the `CkLocRec` hold, #4448). Aborts: `ReadyMigrate(false)` in the step; a bound partner that did not call AtSync; a late target; a step not resumed together. Manual: "Migration, Load Balancing and Checkpoints". | `persistent`: region_holds, region_ready, region_errors | yes |
| P3 | Abort in `ckpersistent.C`: "For migrateMe, ckMigrate or an asynchronous step, destroy them first". | `persistent`: region_errors migrate_owner, migrate_origin | yes |
| M16 | M4's hold. The aborts for bound elements are not tested under MetaLB. | `persistent`: region_migrate owner_sync `+MetaLB`, region_holds queued `+MetaLB` | yes |
| M24 | P3's abort; the message names `+LBAsync`. | `persistent`: region_errors atsync_async (the `AtSyncStart(0)` form; the `+LBAsync` flag has no test) | yes |
| M40 | P3's abort: the element is moved outside its own AtSync step. | none in this shape | no |
| M42 | None. Not examined since #4448 replaced the regions abort with a hold. Issue #4537 (the regions device column). | none | no |
| P30 | The live contents of a `CkRegion::alloc` region of device memory: a copy from the device into the migration message at the pack (`packOwner`) and one to the new PE's device at the unpack (`CkRegion::pup`), each waited for (`deviceCopyWait` in `ckpersistent.C`; [persistent-family.md](persistent-family.md), Device contents). The contents are on the new device before `ckJustMigrated`; dead contents (`SkipDeadContents`) are not copied; M4's hold has waited for the transfers before the pack. Kale's decisions Q116 (a) and Q131, 2026-12-16. Rule P32 (the program's device work) and refusal P36 (a PE whose process sees no device) belong to this cell. The column's other cells use the regions column's checks, which count regions of either memory kind: P3, M24 and M40 (`CkPersistentBeforeMigrate`), M30 (`CkPersistentLiveCount`). Substitute run: the Frontier run (MI250X, HIP, ROCm 6.2.4; jobs 6191437, 6191504, 6191567, 2026-12-17; charm 0492fef0a, whose tree differs from this matrix's only in the reconverse pin, a commit of the same tree), region_device_migrate in 1 process, 2 processes on 1 node (IPC, network, staged), 2 nodes, with 64 and 256 MiB regions; CUDA in one process only (P39). | `persistent`: region_device `-live` (checks in `ckJustMigrated` and `ResumeFromSync`, and the copy counts; `+p4` in both tiers, `+p2`, `+p4 +randomized_msgq` and 2 processes in the full tier; F5's shapes in the full tier: `+p4 -elems 4` (two elements on PE 0, none on PE 3) and 3 processes of one PE with `-elems 3` (the third process starts with none); every element moves one PE onward at each step, so the empty PE or process changes), `-step` (dead contents not copied; also 3 processes, `-elems 5`); `cuda/persistent`: region_device_migrate (a 256 MiB region whose owner is its only origin and puts from `ResumeFromSync`; `-elems 3` in 1 and 3 processes, added to `test` and `test-mock`, not yet run on a GPU) | yes (mock); GPU: substitute run |
| P31 | A region of the program's own device memory: `pup` carries the buffer (`pup_buffer_device`) and calls `reopen`, which takes the device from the new buffer (`pointerDevice`; Q118); the region's kind and device travel in its pup. The `CkRdmaDevice> WARNING: ack for unknown id` lines that Frontier showed with 2 PEs per process were duplicate acks, fixed by #4540; `cuda/persistent` migration runs fail on that warning. | `persistent`: region_device `-step` (mock); `cuda/persistent`: region_device_migrate, with and without `-ckmalloc +gpupool` | yes (mock); GPU: as P30 |
| M61 | None for device regions. Expected from M16 (M4's hold) and P30's copies, which do not depend on what started the step. Under MetaLB the program cannot tell which `AtSync` migrates, so P32's rule applies at every `AtSync`. Issue #4537. | none | no |
| M5 | A point-to-point transfer in flight holds the element's migration from its start until its regular entry method (`postTransferStarts` in `ckrdma.C`, through the `CkLocRec` hold); a post message that arrives meanwhile is kept and delivered after the migration, and a waiting match goes with the element (#4467). Manual, "Zero Copy Entry Method Post API". | `zerocopy/zc_post_rules`: hold_lb `+balancer RotateLB` (1, 2 processes) | yes |
| M44 | M5's hold, for `migrateMe`. | `zerocopy/zc_post_rules`: hold_me (`-start pre`, `post`, `obj`, `-near`), held_back, stay, two_ops, pair_pending, carry (1, 2 processes) | yes |
| M45 | The rule M5 had before #4467 (no transfer pending when an element migrates), for a broadcast post and a migration the program starts. Not re-examined since #4467, whose hold is point to point. | none with a migration | no |
| M17 | M5's hold, at the steps MetaLB balances. | `zerocopy/zc_post_rules`: hold_lb `+MetaLB` (1, 2 processes) | yes |
| M25 | M5's hold: the asynchronous step's migration waits for the transfer too. | `zerocopy/zc_post_rules`: hold_lb `+LBAsync` (1, 2 processes) | yes |
| M41 | The rule M5 had before #4467, which such a program could follow only through quiescence detection. Not re-examined since #4467's hold, which does not depend on what started the migration. | none | no |
| M52 | None. Issues #4383, #4413, #4398. | none | no |
| M53 | None. Issue #4414. | none | no |
| M43 | Migration hold from the start of the transfers (`CkRdmaDeviceIssueRgets`) to the regular entry method (`CkRdmaPostDelivered`, also from CkDyn's `zcArrive` and a generated `[exclusive]` nodegroup wrapper whose lock is taken), the host post's hold; a device message to an element whose migration is pending is not kept back (Q87). Supported for a migration within a process, and for one to another process when no sender has the element's old location; a device message sent after a migration to another process from a third process that has the old location aborts ("Destination process does not match", pre-existing; section 5). Workaround: a build with `-DCMK_GLOBAL_LOCATION_UPDATE=1`, which the manual already requires for migrating GPU applications; migrations must then happen at AtSync (no `migrateMe`, no `+LBAsync`), and AtSync migration across 3+ processes works with it (not run here). [zerocopy-post.md](zerocopy-post.md), Device posts, Known limits. Issue #4459. Substitute run: Delta A40 (jobs 25269176, 25269652), 1 process, 2 processes on 1 node, 2 nodes; 3 processes abort in round 4 (expected). | cuda/d2dtest `-m +balancer RotateLB`; ckdyn `device/migrate`, `device/future`, `migration_counts`; zerocopy/zc_post_exclusive | no (GPU) |
| M60 | Expected from M43's hold, which does not depend on what started the migration. The element keeps running while its migration waits, so a stream of device messages delays the migration until its senders stop. | none | no |
| M6 | Migration hold (`ckdevicechannel.C`; [ckchannel.md](ckchannel.md)). | cuda/migmanifest `-chan 1` | no (GPU) |
| M18 | Expected from M6's hold, which does not depend on what started the step. | none | no |
| M26 | M6's hold; `nocopydevice` sends in flight from the element are not held, transfers into it are (M43, M60; [async-lb.md](async-lb.md)). | cuda/migmanifest `-dropmove -chan 1` | no (GPU) |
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
| M3 | A request is carried out at the end of a `CentralLB` step, after its migrations, while the elements that called AtSync are held (`LBManager::rescaleAtStep`, `CentralLB::RescaleStepDone`). A program's own point at quiescence after a step also works. Manual, "No-restart rescale". The step's open-round count leaves out the balancer's own group (`CkReductionOpenRounds(except)`, `ckreduction.C`), whose round can already be open on an interior PE of the tree: no deterministic test; accepted by Kale 12-14 to limit CI. | `rescale`: lbrescale default, `-gap`, `-withhold`, `-sameentry`, `-supersede`, `-supersedestep`, `-supersederefused`, `-inlineretry` (1, 2, 3 processes); rescale `-lb` | shrinkexpand |
| M58 | A `migrateMe` in flight at the rescale point postpones it (vote entry 4, `ckrescale.C`). A `migrateMe` between a request and its step proceeds and is counted the same way. | `rescale`: rescale `-migratemeearly` | shrinkexpand |
| M15 | Refused at the request (`LBManager::rescaleRefusal`). | `rescale`: lbrescale `-refuse +MetaLB` | shrinkexpand |
| M23 | Refused at the request (PE 0's `+LBAsync`) and at the step (every PE's bit, which `CkLBSetAsync` sets). | `rescale`: lbrescale `-refuse +LBAsync`, `-asyncelsewhere` | shrinkexpand |
| M56 | Manual rule: the step holds only the elements that wait at `AtSync()`; elements with `usesAtSync` false, and a step started with `TurnManualLBOn` + `CkStartLB`, must be quiet at the step (no reduction round, migration or migration hold open). Otherwise each step postpones the request, with the cause printed, and the K-th postponement (`+rescale_max_postponements`, default 10) refuses it. | `rescale`: lbrescale `-oneatsync` (the elements are quiet; 2, 3 processes) | shrinkexpand |
| M30 | Refused at the step: the job-wide count of regions, counters, targets and destroys of the persistent family, summed in the step's reduction (`rescaleRefusal`). Vote entry 5 (`ckrescale.C`) postpones a program's own point while the count is nonzero. | `rescale`: lbrescale `-refuseregion` (1, 2 processes); rescale `-region` | shrinkexpand |
| M31 | A post p2p transfer in flight raises a migration hold; vote entry 3 postpones the point. | `rescale`: rescale `-hold`, `-holddestroy` | shrinkexpand |
| M32 | As M30, for device channel ends (`ckdevicechannel.C`). | none in CI (GPU builds only); substitute run on DeltaAI, pending (#4491) | no (GPU) |
| M33 | As M30, for Converse persistent channel ends (`CmiPersistentHandleCount`). | `rescale`: lbrescale `-refusepersistent` (1, 3 processes) | shrinkexpand |
| M34 | A disk checkpoint written after a rescale restarts with `+rescalable` on the same number of processes and rescales again. `CkRescaleOnRequest` registrations are not saved: the program registers again after `+restart`, for a group in its `pup` when unpacking (manual). A request pending at the checkpoint: P24. | `rescale`: rescale `-raw -ckpt`, then `+restart`, which requests and checks every PE's callback (1, 2 processes) | shrinkexpand |
| M35 | Refused at the request in a build with `CMK_MEM_CHECKPOINT` (`--enable-syncft`). A point ordered with `CkRescaleOrderPoint` is not checked: not considered, unchecked. | none: needs a syncft build with `--enable-shrinkexpand`, which no CI job makes | no |
| M37 | Refused at the request (PE 0's `+LBPeriod`) and at the step (every PE's bit: `SetLBPeriod` is per process). A point ordered with `CkRescaleOrderPoint` is not checked: not considered, unchecked. | `rescale`: lbrescale `-refuse +LBPeriod 100` (the per-PE bit has no test) | shrinkexpand |
| M39 | Arrays inserted at startup, unevenly, keep their state across a no-op rescale. Insertion from an element or on demand around a rescale: not considered. | `rescale`: rescale `-raw`; lbrescale (3 + 2p Cells on PE p, none on the last) | shrinkexpand |

### 4.2 Other pairs

| Pair | Status, id | Check or rule, and where | Test | CI |
|---|---|---|---|---|
| blocking AtSync x MetaLB | supported M1 | manual, "Load Balancing Chare Arrays" | meta_lb_test, async_arrival | yes |
| blocking AtSync under +LBAsync | supported M2 | the call joins the step and waits; TreeLB refuses asynchronous arrivals (`TreeLB.C`) | lbsweep, async_arrival | yes |
| MetaLB x +LBAsync | not cons., unchecked M14 | GPU trigger only by design; the test starts no step without a GPU | async_arrival `+MetaLBGpuTrigger` | yes |
| MetaLB x migrateMe | supported M51 | the sample count travels with the element (#4434) | async_arrival shuffle 3 `+MetaLB` | yes |
| regions x device memory, origin in the owner's process | supported P1 | `ckpersistent.C` passes the memory kind, the device and `CkPutOpts::stream` to reconverse, whose device operations Charm++ installs in a CUDA or HIP build (`CkPersistentInit`); manual, "Device Memory" | `persistent`: region_device (mock device operations; one process of 4 PEs, origins on the owner's PE and on the other PEs of its process; `-elems 4 -live`: two elements on PE 0 and none on PE 3, F5's uneven counts and empty PE); `cuda/persistent`: region_device `+p1`, `-twogpus`, `-xdev`, `-ckmalloc`, `-ckmalloc +gpupool` | yes (mock: `+p4` in both tiers, `+p1`, `+p4 +randomized_msgq` and `+p4 -elems 4 -live` in the full tier); GPU: P30's Frontier run (rd-1pe, rd-2gpus, rd-2gpus-xdev, rd-ckmalloc, rd-ckmalloc-pool); CUDA: P39 |
| regions x device memory, origin on the owner's host through IPC (`+ipc`) | supported P27 | reconverse's IPC mapping of the owner's allocation; `+region_device_ipc` | `persistent`: region_device `expect=ipc` (mock, 2 processes); `cuda/persistent`: region_device `expect=ipc`, with `-ckmalloc +gpupool` | yes (mock, full tier); GPU: P30's Frontier run (rd-ipc, rd-ipc-pool, rd-ipc-xdev); CUDA: none (P39) |
| regions x device memory, origin through the network | supported P28 | a put with signal or a one-sided get into device memory; `+region_device_reg_cache` | `persistent`: region_device `expect=network` (mock, 2 processes; and 3 processes of 2 PEs with `-elems 5 -step`, whose third process starts with no element); `cuda/persistent`: region_device `expect=network`, one host and two | yes (mock, full tier); GPU: P30's Frontier run (rd-network, rd-network-xdev, rd-2nodes-network, rd-2nodes-network-pe4, rd-2nodes-network-xdev); CUDA: none (P39) |
| regions x device memory, staged (no one-sided transfers or no put with signal, `+nordma`) | supported P29 | reconverse's staging through pinned memory (at most 64 MiB idle per process) | `persistent`: region_device `expect=staged` (mock, 2 processes); `cuda/persistent`: region_device `expect=staged`, one host and two | yes (mock, full tier); GPU: P30's Frontier run (rd-staged, rd-2nodes-staged); CUDA: none (P39) |
| regions x device memory, the program's device work at `AtSync` | rule-unchecked P32 | manual, "Device Memory": the program's device work on a device region is complete when the element calls `AtSync`, an entry method or action that runs between the `AtSync` and the migration finishes its device work on the region before it returns, and the element's `ckAboutToMigrate` and packing `pup` start none and leave none pending (the pack's copy follows `ckAboutToMigrate` at once, and the region's memory may be freed before the `pup`); the runtime system's copies run on its own stream and do not wait for the program's streams | `persistent`: region_device `-live` (an entry method after `AtSync` that follows the rule: its bytes reach the new PE) | yes (mock) |
| regions x device memory, puts without a counter after quiescence, a get without `.local` or `.done` | rule-unchecked P33 | manual, "Device Memory": quiescence makes no network write visible to device work; give such puts a counter, and gets into device memory `.local` or `.done` | none | no |
| regions x device memory x quiescence detection | supported P42 | device transfers in flight are counted for quiescence detection through the hook Charm++ already installs (`CmiRegionSetQdHook(qdHook)` in `CkPersistentInit`); the copies at a migration's pack and unpack (P30) complete before the call returns and are not counted. What quiescence makes visible to device work: P33 | reconverse ctest `region_device_mixed_qd_1proc`, `_ipc_2proc`, `_net_2proc` (mock); `persistent`: region_device, every mode ends at `CkStartQD` after the destroys | reconverse CI; yes (mock); GPU: P30's Frontier run (b-s2p-qd, b-n2p-qd and every rd-* run) |
| regions x device memory x zero-copy device post (M43) or a device channel (M6) on the same element at a step | not cons., unchecked P43 | expected: each holds the migration through the `CkLocRec` hold (M4, M43, M6), and the pack runs after every hold is released. Issue #4537 | none | no |
| regions x device memory in a build without CUDA or HIP | refused P34 | `ckpersistent.C` (`needDeviceOps`): "device regions need a CUDA or HIP build" | `persistent`: region_errors device | yes (full tier; skipped in a CUDA or HIP build) |
| regions x a stream with a host region of another process | refused P35 | `ckpersistent.C` (`CkTargetPath::failed`): "a stream with a host region of another process ... cannot be carried; give no stream, or make the region device memory" | `persistent`: region_errors stream_host_remote (2 processes, mock) | yes (full tier; skipped in a CUDA or HIP build) |
| owner of a device region x migration to a PE whose process sees no device | refused P36 | `ckpersistent.C` (`arrivalDevice`; Kale's decision Q103): "an owner of a device region migrates only to PEs with a device", at the unpack on the new PE | `persistent`: region_errors device_no_device (mock, `CkPersistentSetPeDeviceForTest`) | yes (full tier; skipped in a CUDA or HIP build) |
| regions x device memory whose allocation cannot be identified (base or id) | refused P37 | reconverse's notice, then `ckpersistent.C` (`CkTargetPath::failed`): "the device transfer cannot be carried; see the notice above" | reconverse ctest `region_device_mixed_noreg_notice_2proc` (the notice, mock); `persistent`: region_errors device_noreg (the abort; 2 processes, the mock device operations with `allocationId` failing in the origin's process, installed through `CkPersistentUseDeviceOpsForTest`) | reconverse CI (LCI builds); yes (full tier; skipped in a CUDA or HIP build) |
| regions x managed (unified) memory | refused P38 | reconverse aborts at the region's creation (`CmiRegionCreate`) | reconverse ctest `region_device_local` managed, managed_host; none in charm | reconverse CI |
| regions x device memory, CUDA, between processes or between two GPUs of one process | not cons., unchecked P39 | the code that runs on HIP (P30's Frontier run), through reconverse's CUDA table; the CUDA CI job compiles `cuda/persistent`. One process on one T4 passed (AWS g4dn.12xlarge, CUDA 13.0, charm 0492fef0a, 2026-12-16, `FI_PROVIDER=shm`): region_device `+p1`, `+p2 -ckmalloc`, `+p2 -ckmalloc +gpupool`, region_device_migrate `+p2`, `+p2 -ckmalloc +gpupool`. `-twogpus` and `expect=ipc` printed skipped (no peer access between the T4s); the network, staged and 2-process migration lines ended in a SIGSEGV inside LCI's progress on the shm provider, not examined further; Delta job 25414046 (G5 at 74dd2e1f7, before Q131's change) has not run. Issue #4537 | `cuda/persistent`: test | no |
| regions x device memory x `+gpupoolalloc vmm` | not cons., unchecked P40 | expected: a VMM block has no IPC handle, so transfers from the owner's host go through the network. Issue #4537 | none | no |
| regions x device memory (alloc) x `+gpupool` | refused P41 | `ckpersistent.C` (`newRegion`, at `CkRegion::alloc` by an array element; Kale's decision Q140): "device memory from CkRegion::alloc under +gpupool ... [combo P41]; give the region memory from CkDeviceMalloc instead ..., or run without +gpupool". Every array element is refused, also one that called `setMigratable(false)`, since a later `setMigratable(true)` lets the balancer migrate it; a group, nodegroup or chare owner, which never arrives at another PE, is allowed. `CkRegion::alloc` device memory comes from `cudaMalloc` or `hipMalloc` through reconverse (`CmiRegionAlloc`), not from HAPI's pool, so `+gpupool`'s admission of arrivals (`needsReservation`, `hapiObjectBlocks`) would not count it, and a new PE without the memory would abort in `CmiRegionAlloc` where admission would have held the arrival (review finding SS-F1). Manual, "Device Memory": under `+gpupool`, give a device region memory from `CkDeviceMalloc` (P31) | `cuda/persistent`: region_device alloc-pool (`+p1 +gpupool`, the `expect_abort` line of `test`); region_device and region_device_migrate `-ckmalloc +gpupool` make no `CkRegion::alloc` region; none for the allowed group, nodegroup and chare owners | no (GPU builds only); checked by reading and `make -n` |
| regions x device memory x disk ckpt, mem ckpt | rule-checked P2 (disk ckpt); not cons., unchecked P17 (mem ckpt) | a restored region aborts on use, whatever its memory kind (`checkLiveRegion`); device contents are not checkpointed. Mem ckpt: issue #4537 | `persistent`: region_ckpt (host memory; P2's check is the same for device memory) | yes |
| regions x disk ckpt | rule-checked P2 | a restored region, counter or target aborts on use; set it up again | `persistent`: region_ckpt | yes |
| regions x mem ckpt | not cons., unchecked P17 | none | none | no |
| regions (host or device memory) x TreeLB subtree step | refused P4 | `ckpersistent.C`; the message names `+LBSyncResume` | `persistent`: region_migrate owner_sync, `tree3-cutoff.json` | yes |
| CkChannel x disk ckpt | rule-unchecked P5 | manual, "GPU Channels": set up endpoints again after a restart | none | no |
| GPU pup x disk ckpt | supported P6 | device pointers come back null; the chare rebuilds | none found | no |
| post API x disk ckpt | not cons., unchecked P7 | general rule: checkpoint when no message is in flight | ckdyn (sequential phases) | yes |
| mem ckpt x migration since ckpt | refused P9 | `ckmemcheckpoint.C` | memckpt_rollback testrestriction | syncft |
| pers. channels x CkLoop | not cons., unchecked P15 | a handle used on a helper PE that did not create it sends an ordinary message and prints nothing | none | no |
| own balancer x `+balancer` | not cons., unchecked P16 | both run, at alternate steps | none | no |
| reconverse no-op rescale x several PEs per process, `+ipc`, `+randomized_msgq`, `+partitions`, LCW, shmem pool | refused P14 | reconverse `CmiRescaleRefusal()`, at startup (exit status 1), and again at a request or an order | reconverse ctest rescale_noop-refuse-*; `rescale`: two PEs in one process, `+randomized_msgq` | yes, shrinkexpand |
| rescale order during startup, or in a scheduler nested in an entry method | rule-checked P13 | aborts in `CkRescaleOrderPoint` and the rescale point handler (`ckrescale.C`). In a run that makes requests, a scheduler run inside an entry method that the step does not hold meets the point at the step's end (manual) | `rescale`: rescale `-orderinmain` (1, 2 processes), `-pollnested` | shrinkexpand |
| rescale x array, group and nodegroup reductions and group barriers in progress | supported P18 | vote entries 0 and 1 postpone the point (`ckrescale.C`); a manager message dropped at a destroyed array counts as handled | `rescale`: rescale `-withhold`, `-withholdgroup`, `-withholdnode`, `-withholdbarrier`, `-delaymsg`, `-destroyarray` | shrinkexpand |
| rescale x section reductions in progress | supported M38 | vote entry 2 postpones the point | `rescale`: rescale `-section` | shrinkexpand |
| rescale x an array destroyed during its section reduction | rule-warned P19 | every later point is postponed by entry 2; manual | none | no |
| rescale x a reduction round that waits for a contribution made after the rescale | rule-warned P20 | every point is postponed, and reconverse's warning names the entry; a request is refused at the K-th postponement; manual | `rescale`: lbrescale `-withhold -holdsteps 3 +rescale_max_postponements 3 -expectrefused` | shrinkexpand |
| rescale request x a balancer that is not a `CentralLB`, or none | refused M55 | `LBManager::rescaleRefusal`, at the request | `rescale`: lbrescale `-refuse +balancer TreeLB`, `-refuse` with no `+balancer` | shrinkexpand |
| rescale request x elements that join with `AtSync(0)` or `AtSyncStart(0)` | rule-warned M57 | the step's pre-check (`CentralLB.C`) postpones the request and names the cause; refused at the K-th postponement; manual | `rescale`: lbrescale `-asyncjoin +rescale_max_postponements 4` (2, 3 processes) | shrinkexpand |
| rescale request x the program's own `CkRescaleOrderPoint` | rule-warned P21 | a request's step that meets a program's point in progress is postponed (counted toward K); a program's order during a request's point gets `CK_RESCALE_POSTPONED` after that point ends, not inside the call (`ckrescale.C`, `finishOrder`; `g_forRequest` tells the request's point from the program's: `-orderretry` fails if the request's is taken for the program's, and the reverse has no deterministic test, accepted by Kale 12-14 to limit CI); manual | `rescale`: lbrescale `-orderretry` (1, 2 processes; the order during the request's point). A step that meets a program's point: none, no deterministic order | shrinkexpand |
| rescale request x exit started | refused P22 | `rescaleRefusal`, at the request and at the step | none: no deterministic order of the exit and the request | no |
| rescale request before startup, or off PE 0 | rule-checked P23 | aborts in `CkRescaleRequest` (`LBManager.C`) | `rescale`: lbrescale `-requestinmain` (1, 2 processes), `-requestoffpe0` | shrinkexpand |
| rescale request that names PE 0 as leaving | refused P25 | `rescaleRefusal`, at the request: PE 0 stays in every rescale | `rescale`: lbrescale `-refuse -keep0` | shrinkexpand |
| rescale request that is not the no-op (another PE count, or a keep list that drops a PE) | refused P26 | `rescaleRefusal`, at the request: this version carries out the no-op rescale only | `rescale`: lbrescale `-refuse -target 2`, `-refuse -keeplast` (2 processes), `-supersederefused` | shrinkexpand |
| rescale request pending x disk ckpt | not cons., unchecked P24 | the request is not saved; a restarted run has none and requests again (manual). Issue #4493 | none | no |

Left out on purpose: balancing through an application's own object manager (NAMD; former row "LB by object manager", M46-M48). It is NAMD's own older abstraction, and charm needs no tests for it (Kale, 2026-12-11).

## 5. Planned (not merged; not in the cells)

| Work | PR | Cells it would change |
|---|---|---|
| Rescale requests from a CCS client (step C2a-4) | none yet | P21 and P23 for a request the program did not make |
| `migrateMe` deferred from the start of a request's step to its rescale point (step C2a-5) | none yet | M58 |
| Rescale that changes the PEs (turn 1, C2b on) | none yet | every cell of the rescale row and column again, for a rescale that moves elements; P26 to supported; GPU pup (M36); demand creation is to work with rescale |
| MetaLB insertion contract ("PR 2") | none yet | M50 to refused: demand creation, and an insert not made by an element |
| Broadcast post to elements that migrate in | charm#4402 (paused) | M52; with Kale's restriction R1 (no migration while a post or get is pending), M45 and M52 to rule-checked |
| Device post to an element that migrated to another process, sent from a process with its old location (workaround today: a `-DCMK_GLOBAL_LOCATION_UPDATE=1` build, AtSync migrations only) | none yet (follow-up of #4459) | M43: every cross-process migration; d2dtest `-m` round 4 at 3 processes from expected abort to pass |
| Regions in message mode (elastic runs) | none yet | M24, P3, M40 to supported in a second column "regions, message mode" |
