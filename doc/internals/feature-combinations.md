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

Every cell with a status has an id (M4, P3). One id names one check or rule and can cover several cells. Each refusal and rule-checked message contains its id as `[combo M24]`, and its test greps for that id. A script (`doc/internals/check-feature-combinations.sh`, to be written) reads sections 4.1 and 4.2 and fails when a "refused" or "rule-checked" id has no message in `src/`, or when a cell's test is not in a Makefile or CMakeLists.txt that a CI job runs. The rescale request's refusals (#4491) carry their ids; a PR adds the id to an older message when it touches the message. Every id also has a short camelCase name, listed in section 4.3, which goes with the id wherever the id is mentioned (PR descriptions, reviews, messages to people), as `M24 asyncRegions`; a PR that adds an id adds its name to section 4.3.

## 4. Matrix

Merged code only: charm `recharm` with the no-op rescale steps C2a-1 to C2a-4 (#4458, #4482, #4491, and the CCS requests of C2a-4) and device regions (phase 6, G5), and reconverse `main` at f336a26, 2026-12-18. A PR that changes a cell changes this section in the same diff.

Rows are the ways a migration starts. **P:** the program starts it, so a rule about the element's state at migration can be followed. **R:** the runtime starts it, so the feature needs a hold or a refusal. In "MetaLB picks the step" the program calls AtSync at every iteration and cannot tell which call migrates. In "AtSync by 1 element" the balancer moves elements that did not call AtSync (SpECTRE). In "AtSync, not stopped" elements call AtSync and keep computing (quinoa `-n`). Columns: regions have two (host memory, and device memory, whose contents and device change at a migration: P30, P31), the post API four (point-to-point, broadcast, node buffers, device) and insertion three (static; from an element between steps; demand creation). **Load hook** is `CkMigratable::predictLBLoad`, the element's load for a step from its measured load, called when its PE's statistics are read ([lb-measurement.md](lb-measurement.md)); it starts no migration, so it has a column and no row. **Rescale** is the no-op rescale of turn 1 (same PEs, no element moves; `+rescalable`, a `--enable-shrinkexpand` build): a rescale point the program orders with `CkRescaleOrderPoint`, or a request with `CkRescaleRequest` that PE 0 carries out at the end of a `CentralLB` step. Its row gives the features in the columns at a rescale point; its column gives the step modes a request meets. A rescale request is refused by a reply (`CK_RESCALE_REFUSED`) whose text names both features, the remedy and the id, not by an abort. Sections are outside this matrix ([section-trees.md](section-trees.md)); their pairs with disk checkpoint and rescale are in section 4.2 (M38, P19, P44-P49), and so are reductions made with copies of a section proxy's cookie (P63-P68).

| | regions | regions device | post p2p | post bcast | post node | post device | CkChannel | pers. channels | disk ckpt | mem ckpt | GPU pup | timer LB | ins. static | ins. element | ins. demand | rescale | load hook |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **P: AtSync, all stop** | supported M4 | supported P30, P31 | supported M5 | rule-unchecked M45 | not cons., unchecked M53 | supported M43 | supported M6 | rule-unchecked M7 | supported M8 | supported M9 | supported M10 | refused M11 | supported M54 | rule-unchecked M13 | | supported M3 | supported M67 |
| **P: migrateMe** | refused P3 | refused P3 | supported M44 | rule-unchecked M45 | not cons., unchecked M53 | supported M43 | | rule-unchecked M7 | | | | | supported M54 | | | supported M58 | not cons., unchecked M68 |
| **R: MetaLB picks the step** | supported M16 | not cons., unchecked M61 | supported M17 | not cons., unchecked M52 | not cons., unchecked M53 | not cons., unchecked M60 | not cons., unchecked M18 | rule-unchecked M7 | not cons., unchecked M19 | supported M20 | not cons., unchecked M21 | not cons., unchecked M22 | supported M54 | supported M49 | not cons., unchecked M50 | refused M15 | supported M69 |
| **R: +LBAsync** | refused M24 | refused M24 | supported M25 | not cons., unchecked M52 | not cons., unchecked M53 | not cons., unchecked M60 | supported M26 | rule-unchecked M7 | supported M27 | not cons., unchecked M28 | supported M29 | not cons., unchecked M22 | supported M54 | | | refused M23 | supported M70 |
| **R: AtSync by 1 element** | refused M40 | refused M40 | rule-unchecked M41 | | | | | | | | | | supported M54 | | | rule-warned M56 | not cons., unchecked M71 |
| **R: AtSync, not stopped** | not cons., unchecked M42 | not cons., unchecked M42 | not cons., unchecked M42 | | | | | | | | | | | | | | not cons., unchecked M71 |
| **R: rescale (no-op)** | refused M30 | refused M30 | supported M31 | | | | refused M32 | refused M33 | supported M34 | refused by request M35 | | refused by request M37 | supported M39 | | | | not cons., unchecked M72 |

### 4.1 Notes by cell id

"CI" says whether a CI job runs the test: yes (`TEST_DIRS` or the examples step of `reconverse-ci.yaml`), syncft (the syncft job), shrinkexpand (the shrinkexpand job, on a `--enable-shrinkexpand` build: `tests/charm++/rescale` on every pull request, and `TEST_DIRS` in the full tier, [ci-tiers.md](ci-tiers.md)), no. Test names are directories under `tests/charm++` and their mode strings unless a path is given.

| Id | Check or rule, and where | Test | CI |
|---|---|---|---|
| M4 | Work in progress holds the migration (`ckpersistent.C`, through the `CkLocRec` hold, #4448). Aborts: `ReadyMigrate(false)` in the step; a bound partner that did not call AtSync; creating a region or counter under `+LBNoSyncResume` (P62). Manual: "Migration, Load Balancing and Checkpoints". | `persistent`: region_holds, region_ready, region_errors, region_migrate (`owner_sync` incl. `tree3-cutoff.json`) | yes |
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
| M6 | Migration hold (`ckdevicechannel.C`; [ckchannel.md](ckchannel.md)). Under synchronized resume (the default) no PE resumes before a held move lands; under `+LBNoSyncResume` the source PE can resume while the move waits, and the element gets the step back where it lands. | cuda/migmanifest `-chan 1` (one default row; the RotateLB `+randomized_msgq` rows with `+LBNoSyncResume`) | no (GPU) |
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
| M54 | Static insertion is the common case of every load-balancing test. Synchronized resume is the default (`LBManager.C`), so "AtSync by 1 element" and un-pinned non-`AtSync` helpers resume every PE together automatically without `+LBSyncResume` ([async-lb.md](async-lb.md)). `+LBNoSyncResume` opts out to per-PE resume; it is unsupported for a single `AtSync` trigger or migratable non-`AtSync` elements, because the program must be correct when elements on one PE run after `ResumeFromSync` while elements elsewhere are still stopped or in transit. | load_balancing: lbsweep (incl. `-trigger 1` and `sync_resume_check`), meta_lb_test, async_arrival, migrate_then_atsync | yes |
| M13 | Manual, "Load Balancing Chare Arrays" and "Dynamic Insertion": no insertion and no migrateMe between AtSync and ResumeFromSync; `doneInserting()` before AtSync; from `ResumeFromSync`, insertion onto the element's own PE, or onto another PE after the program's own synchronization (another PE may still be in the step). An element inserted during its PE's resume is not resumed by it: the `CkMigratable` constructor sets `lbResumedEpoch` to the PE's resume epoch, in every mode ([async-lb.md](async-lb.md)). | dynamic_insertion; meta_lb_test `-insert`; load_balancing/resume_once `insert` (an inline insert from each PE's `ResumeFromSync`, and `doneInserting()` before the new elements' first AtSync; `CentralLB` and `DistBaseLB` test balancers; 1 process on 2, 3, 4 PEs; 2 and 3 processes) | yes |
| M49 | An element's MetaLB sample count travels with it; PEs with no elements keep contributing (#4425, #4434). Open: an insert that crosses a step start. | meta_lb_test `-insert`, `-move` | yes |
| M50 | None. | none | no |
| M3 | A request is carried out at the end of a `CentralLB` step, after its migrations, while the elements that called AtSync are held (`LBManager::rescaleAtStep`, `CentralLB::RescaleStepDone`). A program's own point at quiescence after a step also works. A request from a CCS client (the CCS handler `CkRescaleRequest`, registered on PE 0) calls `CkRescaleRequest` and takes the same path, with the same refusals. Manual, "No-restart rescale". The step's open-round count leaves out the balancer's own group (`CkReductionOpenRounds(except)`, `ckreduction.C`), whose round can already be open on an interior PE of the tree: no deterministic test; accepted by Kale 12-14 to limit CI. | `rescale`: lbrescale default, `-gap`, `-withhold`, `-sameentry`, `-supersede`, `-supersedestep`, `-supersederefused`, `-inlineretry` (1, 2, 3 processes); rescale `-lb`; `examples/charm++/shrink_expand` (CCS requests: 1 process; with `TEST_TIER=full`, 2 processes and two clients, one superseded) | shrinkexpand |
| M67 | `LBDatabase::GetObjData` calls the hook once per element, through `LDCallbacks::stepObj` and `CkMigratable::lbStepObj`, after the entry method that called AtSync was billed ([lb-measurement.md](lb-measurement.md)). Manual, "Predicting an Element's Load". | `load_balancing/model_load`: `-predict` under GreedyCentralLB, GreedyRefineCentralLB, GreedyLB (TreeLB), DistributedLB, ModelLoadProbeLB (1, 2, 3 processes; every element starts on PE 0) | yes |
| M68 | Expected: the hook runs where the element is when its PE's statistics are read. After a `migrateMe` between steps the measured load runs from the element's arrival: its new `LBObj` starts at 0 (manual). | none | no |
| M69 | The chosen balancer's read, at the steps MetaBalancer starts; MetaBalancer's samples use `getObjTime` (the measured load, or the set value). | `load_balancing/model_load`: `-predict -meta +MetaLB` (every iteration's hook count is 0 for every element or 1 for every element, at least one step; 1, 2, 3 processes) | yes |
| M70 | The load passed is frozen at the element's join and scaled (`sampleScale`) before the call; a set value is not scaled. An element that moves between two PEs' reads of one step, here or under the barrier, is read on both or on neither ([lb-measurement.md](lb-measurement.md)): not examined further. | `load_balancing/model_load`: `-predict -nu 4 +LBAsync` (GreedyCentralLB; ModelLoadProbeLB, which checks the set values arrive unscaled) | yes |
| M71 | None. In both modes the balancer moves elements that are not stopped; the hook may run while the element computes on. | none | no |
| M72 | Expected: a request's step is a `CentralLB` step, whose statistics are read as in any step. | none | no |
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
| blocking AtSync x PEs that resume each on their own (no `+LBSyncResume`), an element handed the step back on one PE and moved to a PE still in that step, where it joins the next step before that PE's resume (a balancer's move held by `ReadyMigrate(false)` past `ResumeFromSync`, TCharm's `async_migrate`; through `migrateMe` outside M13's rule) | supported M119 | at the join `lbWaitEpoch` is the larger of the PE's resume epoch and the element's `lbResumedEpoch` (`CkMigratable::lbJoinStep`, `metaLBCallLB`), so that PE's resume of the earlier step skips it and it is resumed once, at the resume of the step it joined, or on arrival at a PE that has resumed that step (`lbCheckWaitRelease`). It waits no longer: for a move a balancer ordered, or one made outside a step after the program's own synchronization, a client's barrier epoch is at least its `lbResumedEpoch`, and the PE's resume attempts the next fire even when every client joined early (the last release of the PE's registrations calls `CkSyncBarrier::turnOn`; [async-lb.md](async-lb.md)) | load_balancing/resume_once: `twice` (test balancers on `CentralLB` and `DistBaseLB`; the second step moves the element on to a PE that has resumed only the first); `twicesolo` (the element the destination's only AtSync client; `CentralLB`, `DistBaseLB`, and TreeLB's RotateLB); `twiceasync` (`ReadyMigrate(false)` then `AtSync(0)`, TCharm's route; `CentralLB`, `DistBaseLB`). 1 process on 2, 3, 4 PEs, `+randomized_msgq`; 2 processes on 2 and 4 PEs; 3 processes. async_arrival prints how often the case happened | yes |
| MetaLB x +LBAsync | not cons., unchecked M14 | GPU trigger only by design; the test starts no step without a GPU | async_arrival `+MetaLBGpuTrigger` | yes |
| MetaLB x migrateMe | supported M51 | the sample count travels with the element (#4434) | async_arrival shuffle 3 `+MetaLB` | yes |
| TreeLB x a move it ordered and that is not made (the element destroyed, or moved elsewhere with `migrateMe`, at any point of the step after its PE's statistics, before or after its order; under `+gpupool`, no device memory at its safe point) | supported M62 | `BaseLB::MoveDropped` sends `MissMigrate`, which the destination counts as the arrival (`TreeLB::Migrated`, `objMovedIn`); for an element gone before its order (`LBDatabase::Migrate` returns 0) `PELevel` calls it through `LBManager::OrderedMoveDropped`, in `processDecision` and, for a move sent back by the level above, in `migrateObjects`. A dropped move of an element that joined with `AtSync(0)` aborts at the destination with the message of an asynchronous arrival ([async-lb.md](async-lb.md)). At a blocking step the destroy or `migrateMe` breaks M13's rule; the step still completes. The `+gpupool` drop has no TreeLB test (GPU) | migrate_then_atsync `3`, `4` (`GreedyLB`, `RotateLB` with the drop last at the destination, `3level.json`, `+LBAsync`; `4level.json` with the dropped move between processes, 2 processes), `5` (the abort), `6`, `7` (gone before the order: `6` and `7` with `RotateLB`, `6` with `+LBAsync` and with `4level.json`, whose move is sent back by the level above, 2 processes); async_arrival kill `2`, `-2` with `GreedyLB` and `RotateLB` | yes |
| DiffusionLB x `+LBAsync` (elements that keep running, asynchronous arrivals) | supported M84 | the step ends on the move ledger (`DistBaseLB::ProcessMigrationDecision`); no phase of the strategy waits for quiescence, so elements may keep polling; [diffusion-lb.md](diffusion-lb.md) | async_arrival `4 0 1`, `4 1 1`, `6 0 0` (`+randomized_msgq`), kill `-2`, each `+LBAsync` (1, 2 processes; `4 1 1` also 3) | yes |
| DiffusionLB x synchronized resume (default) and `+LBNoSyncResume` | supported M85 | the move ledger ends the step by default (and under `+LBAsync`), while under `+LBNoSyncResume` the arrival counts each root sends its PEs (`ReceiveOrders`) do ([async-lb.md](async-lb.md), [diffusion-lb.md](diffusion-lb.md)) | lbsweep `DiffusionLB`, `DiffusionLB,+LBNoSyncResume`, `DiffusionLB` `-trigger 1`, `sync_resume_check`; async_arrival `4 0 1` and `+LBNoSyncResume` (1, 2 processes); persistent: region_migrate owner_sync `-anylb +balancer DiffusionLB` | yes |
| `+LBAsync` (or `CkLBSetAsync(true)`) x `+LBNoSyncResume` | refused M93 | `LBManager.C`: at startup, in `lbApplyAsync` (`CkLBSetAsync`), and in `LBManager::pup` for a restart from a checkpoint taken in asynchronous mode; the message names both options and `[combo M93]` (`+LBSyncResume` with `+LBNoSyncResume` also aborts at startup) | lbsweep: `aborts` lines for `+LBAsync +LBNoSyncResume` and `+LBSyncResume +LBNoSyncResume`; sync_resume_check `-setasync 1 +LBNoSyncResume` (`src_aborts`); ckpt_async `restart_aborts` (the `+LBAsync` checkpoint restarted with `+LBNoSyncResume`) | yes |
| DiffusionLB x MetaLB picks the step | supported M86 | MetaLB starts the step; the strategy is the same | async_arrival `60 0 1 0 1 +MetaLB` (1, 2, 3 processes) | yes |
| DiffusionLB x a move it ordered and that is not made (the element destroyed, or moved elsewhere with `migrateMe`) | supported M87 | Under `+LBNoSyncResume` (arrival counts) `DistBaseLB::ProcessMigrationDecision` sends `MissMigrate` for an element gone before its move, and `BaseLB::MoveDropped` for one gone after it, which DiffusionLB does not override; under synchronized resume (the default, and `+LBAsync`) the move ledger retires the move on the source (`CkLocRec::dropOrderedMove`, `LBManager::ledgerRetireLocal`) | async_arrival kill `1`, `-1` with `+LBNoSyncResume` (the source resumed before the drop), `-2` under `+LBAsync` (the ledger) (1, 2 processes; kill `1` also 3) | yes |
| DiffusionLB x PE availability (`set_avail_vector`) | refused M88 | `DiffusionLB::Strategy` aborts on PE 0 when any PE is unavailable; the message names `GreedyRefineCentralLB` and `GreedyCentralLB` | lbsweep: the `aborts` line with `-leave 1 +balancer DiffusionLB` | yes |
| DistBaseLB balancers (DistributedLB, DiffusionLB) x manual load balancing (`TurnManualLBOn`, `CkStartLB`) | rule-unchecked M89 | manual, "Load Balancing Chare Arrays": every PE must call `CkStartLB`, since `DistBaseLB` registers `barrierDone` as its start function and starts the step only on the calling PE (TreeLB and CentralLB broadcast); a call on one PE hangs the step without a message. Issue #4561 | lbsweep `-manual 2` (every PE calls it) with DistributedLB and DiffusionLB; the call on one PE: none | yes |
| DistBaseLB balancers (DistributedLB, DiffusionLB) x disk checkpoint and restart | supported M90 | the unpack sets what the constructors set (`DistBaseLB::pup`, `DistributedLB::pup`, `DiffusionLB::pup`): the start function registered again, the step's flag and arrival counts, the strategies' constants, DiffusionLB's process layout; the checkpoint waits for the step (M8), so no step state is saved. A restart starts the `+balancer` list again at its first entry: `LBManager::pup` does not save `currentLBIndex` (all balancer families; [async-lb.md](async-lb.md), Checkpoints). Issue #4565. Not tested: 3 or more processes; `+LBAsync` with these balancers at a checkpoint; `+MetaLB +MetaLBModelDir` at a restart | ckpt_async: DistributedLB and DiffusionLB, `+p2` and `+p4`, a checkpoint at iteration 4 and a restart whose step at iteration 8 must be the named balancer's step 1 (`+LBDebug 1`) and move an element (`-move8`); `+balancer DistributedLB +balancer DiffusionLB`, whose restarted step hands over (1 process; 2 processes in the `2p` tier). ckpt_restart: the same two balancers, checkpoint in 1 process on 2 PEs, restart in 2 processes on 6 (PEs with no AtSync element; the restored DiffusionLB, seqno 1, balances steps 2 and 3). restart_manual_lb `-manual`: `CkStartLB` on every PE after the restart, DistributedLB and DiffusionLB, and both as a `+balancer` list, where each `CkStartLB` must run only the entry that is on | yes |
| HybridBaseLB, or a balancer derived from it, x a move it ordered and that is not made | refused M63 | `HybridBaseLB::MoveDropped`; the message names the balancers that support it | none: HybridBaseLB itself orders no moves (its `work` only prints) and no balancer in charm derives from it | no |
| load hook x an element whose load the program sets (`usesAutoMeasure = false`) | supported M73 | called with the value `UserSetLBLoad` set (0 if none), like any element (`CkMigratable::lbStepObj`); manual | `load_balancing/model_load` `-nu 4` with `-predict` (each model-loaded element's hook runs once per step and is given exactly its set value): ModelLoadProbeLB, GreedyRefineCentralLB, `+LBAsync` | yes |
| load hook x a returned value that is negative, infinite or NaN | rule-checked M74 | abort in `CkMigratable::lbStepObj` (`cklocation.C`); manual | `load_balancing/model_load` `-negative` (expected abort) | yes |
| load hook x the balancer families `CentralLB`, TreeLB, `DistBaseLB` | supported M75 | each calls `GetObjData` once per PE per step ([lb-measurement.md](lb-measurement.md)); `+LBPredictor` fits its model to the returned values (manual) | `load_balancing/model_load` (the M67 lines) | yes |
| load hook x `HybridBaseLB` | not cons., unchecked M81 | expected: `HybridBaseLB::AssembleStats` reads `GetObjData` once per step; `HybridBaseLB` is not built as a balancer module and no balancer derives from it (M63) | none | no |
| load hook x `+LBPeriod`, and a `CkStartLB` step | not cons., unchecked M76 | expected: the same read, from the periodic callback or the broadcast `ProcessAtSync`; elements are not stopped. Under a `DistBaseLB` balancer `CkStartLB` reads the caller's PE's statistics in the call, so the hooks of that PE's elements run inside the caller's entry method, the caller's own hook included, and a caller element's measured load misses that entry (manual) | none | no |
| load hook x device load | not cons., unchecked M77 | the hook covers the host load only; the device load comes from CUPTI or `setObjGPUTime` before the join (manual) | none | no |
| load hook x `+LBDump`, `+LBSim` | not cons., unchecked M78 | expected: the dump records PE 0's statistics, which hold the returned values; `+LBSim` has no elements | none | no |
| load hook x bound arrays | not cons., unchecked M79 | each bound element's `lbStepObj` in turn, each getting the previous one's value, in the order of the location manager's `unordered_map` (unspecified); a model-loaded element replaces the value with its set value, so a mixed set, or several model-loaded elements, gets the last one's in that order (manual). The position and key hooks (`lbPosition`, `lbSfcKey`, while their slot is claimed) of each bound element are called in turn too; the last that returns `true` gives the value (manual, "Giving Balancers a Position or a Key") | none | no |
| bound arrays x destroying one of them (the array by `CkArray::ckDestroy`, or its elements by a broadcast of `ckDestroy` or in their constructors), then using and migrating the others | supported M91 | `CkLocMgr::deleteManager` takes the array out of the manager's list, which is what location updates notify; `CkLocRec::invokeEntry` reports an element deleted alone (#4460) | `bound_destroy` | yes |
| bound arrays x destroying one of them while an element of another is migrating | not cons., unchecked M92 | manual, "Bound Arrays": wait (for quiescence, for example) after the destruction before migrating elements of the others. Issue #4661 | none | no |
| load hook x a hook that creates, destroys or migrates elements | rule-checked M82 | `LBDatabase::readingObjs` is set around each `stepObj` callback, which also runs the position and key hooks while a slot is claimed; `RegisterObj` and `UnregisterObj` abort while it is set. A migration deferred by a migration hold is not caught (it happens after the read). Waiting for a message in the hook: rule-unchecked (manual) | `load_balancing/model_load` `-misuse destroy` (expected abort); `load_balancing/lb_userdata_test` `destroy` (`lbPosition` destroys its element; expected abort) | yes |
| position and key slots (`LBRegisterObjPosition`, `LBRegisterObjSfcKey`; filled by `lbPosition`, `lbSfcKey`, or written directly into the record at the claimed offset), and user data records, x `CentralLB` strategies, with migration at every step | supported M103 | `GetObjData` copies each object's record into the statistics message's buffer and runs the slot hooks on the copy, so a hook's value lasts one step; the message carries the records once ([lb-measurement.md](lb-measurement.md)); manual, "Giving Balancers a Position or a Key", "Object User Data" | `load_balancing/lb_userdata_test` (TestUserDataLB checks every object's record and slots on PE 0 and moves every object at every step; 1, 2, 3 processes; uneven counts; a PE, and in 3 processes a process, with no element); `flip` (hook values at even steps only, objects kept on their PEs: absent at odd steps); `record` (the record only claimed: no slots); nothing claimed (TestNoSlotsLB: record size 0, no record, the hooks never called; 1 and 3 processes); the moves asserted (each record's PE equals its statistics PE; moved since the previous step); a `HybridBaseLB` balancer (TestHybridUserDataLB, 8 PEs, three levels: records and slots checked at every level, objects from another domain at level 1); the syncft job (CentralLB::buildStats, statistics without the counts reduction) | yes |
| slots and records x disk checkpoint and restart | supported M108 | a restart builds the groups through their migration constructors and runs `_loadbalancerInit` again; claims are made in both constructors (or an initproc); records start empty and are written again (manual) | `load_balancing/lb_userdata_test` `ckpt` then `+restart udckpt` (TestUserDataLB claims in `init()` from both constructors; the steps after the restart checked) | yes |
| position, key and user data x `+LBDump`, `+LBSim` | supported M104 | format 5: the records once after the objects; `+LBDump` and `+LBSim` claim both slots at startup (`_loadbalancerInit`); formats 1 to 4 read without records; a GPU format 4 dump (inline records) refused with a message, and a GPU build refuses `+LBVersion` 3 or 4 with `+LBDump` at startup | `load_balancing/lb_userdata_test`: `+LBDump` then `+LBSim`, the records and slots checked after the read; the same with `record`, where only the dump's claim gives the slots; a hand-written GPU format 4 header (`gpu4`) read with `+LBSim` (expected abort) | yes |
| position and key slots x TreeLB strategies, and x `DistBaseLB` strategies | not cons., unchecked M105 | TreeLB's `PELevel::getStats` passes no buffer, so its strategies get no records and no slot hook runs; `DistBaseLB::AssembleStats` passes `myStats.userData`, with no test here | none | no |
| user data records x migration | rule-unchecked M106 | manual: a record written by the program stays in the PE's `LBObj` and starts empty on the new PE; write it again after a move (for example before each `AtSync`), or use the hooks | none | no |
| position x a coordinate that is infinite or NaN, from `lbPosition` | rule-checked M102 | abort in `CkMigratable::lbStepObj` (`cklocation.C`); manual | `load_balancing/lb_userdata_test` `badpos` (expected abort) | yes |
| user data records or slots claimed after a PE's first statistics collection or first unpacked statistics message, or claimed differently on two PEs | rule-checked M107 | `LBUserDataLayout::claim` aborts once the layout is frozen (`GetObjData`, `LBUserDataBuffer::pup` on unpacking); `LBUserDataBuffer::pup` aborts when a message's (or a dump's) record size or slot offsets differ from the receiving PE's, and `adopt` (HybridBaseLB transfers) when the total size does; a checkpoint restore neither freezes nor checks; manual, "Object User Data" | `load_balancing/lb_userdata_test` `late`, `mismatch` (a size differs) and `order` (the same size, slots at other offsets); expected aborts, each grepping its own text | yes |
| load hook x a hook that sends under `+LBCommOn` | supported M83 | the send adds a record to the communication table while the statistics are built; `CentralLB::BuildStatsMsg` and `HybridBaseLB::AssembleStats` size the communication data after `GetObjData` (DistBaseLB did already; TreeLB reads none) | `load_balancing/model_load` `-send +LBCommOn` (GreedyCentralLB, 1, 2, 3 processes) | yes |
| load hook x time charged to an element from a group entry method (`LBManager::ObjectStart`/`ObjectStop`) | supported M80 | the charge is in the element's measured load at the read | `load_balancing/model_load` `-charge` (GreedyLB) | yes |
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
| regions x device memory, CUDA, between processes or between two GPUs of one process | supported P39 (between processes); not cons., unchecked (two GPUs of one process) | the code that runs on HIP (P30's Frontier run), through reconverse's CUDA table; the CUDA CI job compiles `cuda/persistent`. Substitute runs between processes: Anvil A100 over InfiniBand, 2 nodes x 1 process, 2026-12-18, charm 56f8f319f (reconverse f336a26), job 22854320: the network path with no remedy (put with signal into device memory, RDMA get), staged with `+lci_no_put_signal` and with `+nordma`, region_device_migrate with `+lci_no_put_signal` and with no remedy; Delta A100 over Slingshot, 2 nodes x 1 process and 1 node x 2 processes, 2026-12-18, charm 736cd266c (reconverse 99c4b59, the code of d007d38), job 25479683: region_device_migrate `-big 0/64/256 +nordma`, `+lci_no_put_signal`, region_device `expect=staged +nordma`. Two GPUs of one process: not run on CUDA (Anvil job 22854319 queued). Earlier: one process on one T4 passed (AWS g4dn.12xlarge, CUDA 13.0, charm 0492fef0a, 2026-12-16); the T4's 2-process lines ended in a SIGSEGV inside LCI's progress on the shm provider (#4537) | `cuda/persistent`: test | no (GPU) |
| regions x device memory x `+gpupoolalloc vmm` | not cons., unchecked P40 | expected: a VMM block has no IPC handle, so transfers from the owner's host go through the network. Issue #4537 | none | no |
| regions x device memory (alloc) x `+gpupool` | refused P41 | `ckpersistent.C` (`newRegion`, at `CkRegion::alloc` by an array element; Kale's decision Q140): "device memory from CkRegion::alloc under +gpupool ... [combo P41]; give the region memory from CkDeviceMalloc instead ..., or run without +gpupool". Every array element is refused, also one that called `setMigratable(false)`, since a later `setMigratable(true)` lets the balancer migrate it; a group, nodegroup or chare owner, which never arrives at another PE, is allowed. `CkRegion::alloc` device memory comes from `cudaMalloc` or `hipMalloc` through reconverse (`CmiRegionAlloc`), not from HAPI's pool, so `+gpupool`'s admission of arrivals (`needsReservation`, `hapiObjectBlocks`) would not count it, and a new PE without the memory would abort in `CmiRegionAlloc` where admission would have held the arrival (review finding SS-F1). Manual, "Device Memory": under `+gpupool`, give a device region memory from `CkDeviceMalloc` (P31) | `cuda/persistent`: region_device alloc-pool (`+p1 +gpupool`, the `expect_abort` line of `test`); region_device and region_device_migrate `-ckmalloc +gpupool` make no `CkRegion::alloc` region; none for the allowed group, nodegroup and chare owners | no (GPU builds only); checked by reading and `make -n` |
| regions (host or device memory) x a NIC that refuses to register the region's memory (LCI throws; for example InfiniBand without the peermem module where DMA-BUF cannot be used: LCI's ibv backend stops using DMA-BUF in a process after one failed DMA-BUF registration, so later device registrations are refused too) | supported P53 | reconverse (device-registration fallback, reconverse #421, with the LCI pin past lci#251): a region refused at `CmiRegionCreate` is reached by every other process through messages (host memory) or staging (device memory); a device source or get destination refused at a transfer stages that transfer and later ones from or into its allocation; one notice per process. The staged path is P29's | reconverse ctest `region_device_mixed_*refuse*` and `region_counter_mixed_*_refuse_region_2proc` (the test hook `+region_test_refuse_device_reg`, mock device memory; 2 and 3 processes, one device or two), `region_device_mixed_refused_real_2proc` (a real refusal where the provider pins memory) | reconverse CI (mock); real refusal: Anvil ibv, Debug and Release, and the full Debug ctest over ibv (job 22855402, 2026-12-18) |
| zero-copy buffers (Direct API, `CkDeviceChannel`, a persistent channel: `CmiSetRdmaBufferInfo`) x a NIC that refuses to register them | refused P52 | reconverse aborts at the issue on the requesting PE (`transferMR`): "... the network refused to register <buffer> on network device <d>: <LCI's message>. A zero-copy buffer has no path through host memory here [combo P52]; run with +nordma, which carries zero-copy transfers in messages" | reconverse ctest `region_device_mixed_refused_rdma_2proc` (test hook), `region_device_mixed_refused_real_2proc` (real refusal; skipped where the provider registers the page) | reconverse CI; real refusal: Anvil ibv (job 22856557, 2026-12-18) |
| regions x device memory x disk ckpt, mem ckpt | rule-checked P2 (disk ckpt); not cons., unchecked P17 (mem ckpt) | a restored region aborts on use, whatever its memory kind (`checkLiveRegion`); device contents are not checkpointed. Mem ckpt: issue #4537 | `persistent`: region_ckpt (host memory; P2's check is the same for device memory) | yes |
| regions x disk ckpt | rule-checked P2 | a restored region, counter or target aborts on use; set it up again | `persistent`: region_ckpt | yes |
| regions x mem ckpt | not cons., unchecked P17 | none | none | no |
| regions or counters (host or device memory) x `+LBNoSyncResume` | refused P62 | `ckpersistent.C` (`runningRecord`, which every region and counter creation calls); the message names `+LBNoSyncResume` and `[combo P62]` (TreeLB subtree steps now resume every PE together by default and are supported under M4). The refusal covers every owner, groups, nodegroups and chares included, although they never migrate: one rule, and no application needs per-PE resume with regions (Kale, 2026-12-27) | `persistent`: region_migrate owner_sync `+LBNoSyncResume` (a region; `expect_abort`) and region_migrate `-flip 2 +LBNoSyncResume` (a counter-only owner) | yes |
| CkChannel x disk ckpt | rule-unchecked P5 | manual, "GPU Channels": set up endpoints again after a restart | none | no |
| GPU pup x disk ckpt | supported P6 | device pointers come back null; the chare rebuilds | none found | no |
| disk ckpt x singleton chares (chares created with `ckNew`), restart on the checkpoint's PE count | supported P50 | `CkRestartMain` (`ckcheckpoint.C`) restores each PE's singleton chares before PE 0's mainchares, and each restored chare and virtual id keeps its index (a chare deleted before the checkpoint as an empty entry). A mainchare's migration constructor may create singleton chares: their virtual ids take the indices after the restored ones, so on the checkpoint's PE count they are distinct from the restored ids (ChaNGa's `Main` creates its `Sorter` there). It must not create groups, nodegroups or arrays; create those in the restart callback (manual, "Checkpoint/Restart"). On a different PE count singleton chares are not restored, and a message to one aborts. Behaviour change (#4593): a singleton chare on PE 0 no longer sees, in its migration constructor or pup, state set by the mainchare's migration constructor or pup | `ckpt_restart`: ckpt_singleton `+p2` checkpoint and restart (the restarted Main's migration constructor creates one more singleton chare and waits for its reply; chare 0 survives, deleted chares keep empty entries; 1 process, and 2 processes in CI's `TESTRUN_PROCS=2` pass); expected aborts `-send-deleted`, `-send-deleted-vid`, `-relay-deleted-vid` (a deleted chare), `+p3` and `+p3 -own-ids` (a different PE count) | yes |
| disk ckpt x a chare created while singleton chares are restored (by a singleton chare's migration constructor or pup, or on the PE before the restore) | rule-checked P51 | aborts in `CkPupChareData` (the virtual id check and the chare slot check: a restored entry must land at its own index) and in `CkRestartMain` before the restore (both tables must be empty), `ckcheckpoint.C`; remedy: create the chare after the restart callback (manual, "Checkpoint/Restart"). A `ckNew` there reaches only the virtual id check: it appends the virtual id at once, and the chare itself comes from a queued message. No test reaches the other two checks | `ckpt_restart`: ckpt_singleton `+p2 +restart singleton.log -nested` (a restored chare's migration constructor calls `ckNew`; expected abort, the grep names the virtual id check and `[combo P51]`) | yes |
| device memory in a zero-copy transfer between processes (a `CkDeviceBuffer`; a `pup_buffer_device` buffer at a migration) x `+nordma` | supported M65 | reconverse's copy-based path carries the data in a message and copies device memory at both ends with `memcpyAnyPtr` (`conv-rdma.cpp`: `CmiIssueRputCopyBased`, `putDataHandler`), complete before the acknowledgement; before reconverse#405 the owner died in `memcpy` (reconverse#404) | reconverse ctest `rdma_pingpong_device_nordma` (CUDA or HIP build, 2 processes; checks every get's data). Substitute run: Delta A100, 2 nodes x 1 process and 1 node x 2 processes, 2026-12-18, charm 736cd266c (reconverse 99c4b59, the code of d007d38), job 25479683: region_device_migrate `-big 64 +balancer RotateLB +nordma` (a `pup_buffer_device` buffer at a migration through these copies) passes 3 of 3, crashes 3 of 3 at f336a26; the ctest entry itself is queued on Anvil | no (GPU) |
| device memory in a zero-copy transfer between processes x the LCW backend | not cons., unchecked M66 | expected: an LCW build always takes the copy-based path of M65, so the same code and test apply; not run on a GPU with LCW. Issue reconverse#407 | none | no |
| a migration hold x a second migration request while the first is pending (`migrateMe`, a balancer's move, a request for the element's own PE) | supported M59 | the later request replaces the first, whether the first waits for holds, has its resume message queued or is left for the safe point (`nextPe`); a request to stay is a request, and the element stays; a stay drops a balancer's move it replaces, or that the request it replaces had replaced (`deferMigration`, `replacePendingMigration`, `requestStay`, `resumeDeferredMigration`, `_migrateResumeHandler`, `cklocation.C`; ckchannel.md, "The receiving element"); a balancer's move posted under `+LBAsync` and run after the later request, a request to stay included, is not covered. A request made between `AtSync()` and `ResumeFromSync()` over the step's move (`-lb_here`, `-lb_user_here`) is outside the manual's rule (M13): the runtime keeps its counts consistent there, and the tests check only that consistency | `zerocopy/zc_post_rules`: stale_resume, `-stay`, `-early`, `-buffered` (`nextPe`), `-here` (stay), `-lb_here` and `-lb_user_here` (a stay over a balancer's move, directly and through a user request; `-lb_here` default synchronized resume: the PE resumes the step after the drop; `-lb_here +LBNoSyncResume`: before; each under GreedyCentralLB and under RotateLB, a TreeLB strategy), 1 process and, in CI's lcrun step, 2; a balancer's move buffered in `nextPe` while a request is pending: none | yes |
| a request to stay (`migrateMe(CkMyPe())`, `ckMigrate(CkMyPe())`) over a balancer's move left for the safe point (`nextPe`), with no migration hold | supported M64 | the request cancels the move: `requestStay` clears `nextPe` and drops the move (`dropOrderedMove`), so its destination stops waiting for it (`cklocation.C`); manual, "Migrating objects"; ckchannel.md, "The receiving element" | `zerocopy/zc_post_rules`: stale_resume `-lb_buffered_here` (`AtSync(0)` under `ReadyMigrate(false)`, the request after `ResumeFromSync` and a reduction; a second step must complete; GreedyCentralLB, as TreeLB refuses an element that joined with `AtSync(0)`), 1 process and, in CI's lcrun step, 2 | yes |
| post API x disk ckpt | not cons., unchecked P7 | general rule: checkpoint when no message is in flight | ckdyn (sequential phases) | yes |
| mem ckpt x migration since ckpt | refused P9 | `ckmemcheckpoint.C` | memckpt_rollback testrestriction | syncft |
| pers. channels x CkLoop | not cons., unchecked P15 | a handle used on a helper PE that did not create it sends an ordinary message and prints nothing | none | no |
| own balancer x `+balancer` | not cons., unchecked P16 | both run, at alternate steps | none | no |
| reconverse no-op rescale x several PEs per process, `+ipc`, `+randomized_msgq`, `+partitions`, LCW, shmem pool | refused P14 | reconverse `CmiRescaleRefusal()`, at startup (exit status 1), and again at a request or an order | reconverse ctest rescale_noop-refuse-*; `rescale`: two PEs in one process, `+randomized_msgq` | yes, shrinkexpand |
| rescale order during startup, or in a scheduler nested in an entry method | rule-checked P13 | aborts in `CkRescaleOrderPoint` and the rescale point handler (`ckrescale.C`). In a run that makes requests, a scheduler run inside an entry method that the step does not hold meets the point at the step's end (manual) | `rescale`: rescale `-orderinmain` (1, 2 processes), `-pollnested` | shrinkexpand |
| rescale x array, group and nodegroup reductions and group barriers in progress | supported P18 | vote entries 0 and 1 postpone the point (`ckrescale.C`); a manager message dropped at a destroyed array counts as handled | `rescale`: rescale `-withhold`, `-withholdgroup`, `-withholdnode`, `-withholdbarrier`, `-delaymsg`, `-destroyarray` | shrinkexpand |
| rescale x section reductions in progress | supported M38 | vote entry 2 postpones the point | `rescale`: rescale `-section` | shrinkexpand |
| rescale x an array destroyed during its section reduction | rule-warned P19 | every later point is postponed by entry 2; manual | none | no |
| sections (CkMulticast) x disk ckpt, each section delegated again after the restart | supported P44 | a restart from disk empties every section cookie it unpacks, in proxies and in members' copies (`CkSectionInfo::pup`, `ck.C`); delegating again (`ckSectionDelegate`, or `ckAutoDelegate()` for a section its array delegated) makes a new home record, root entry and cookie, and the members take the new cookie from the next multicast ([section-trees.md](section-trees.md)). Manual, "Manual Delegation": delegate each section again once, on one PE, from the restart callback or later, and set its client again. In a section that only reduces, each member takes a new copy of the delegated-again proxy's cookie instead, and contributes through the home PE (P63). An in-memory checkpoint does not empty cookies: issue #4525 | `section_restart`: `+p4` and `+p3` restart, `-auto` restart, `-copy` restart (the members contribute with a new copy of the delegated-again proxy's cookie, with no multicast); a delegated readonly section proxy and members that pup their cookie (1 process; 2 processes without the `+p3` line) | yes |
| sections x disk ckpt, an emptied cookie used (a proxy not delegated again, a restored copy or readonly copy, a member's restored cookie) | rule-checked P45 | abort in `CkMulticastMgr::checkCookie` (`ckmulticast.C`), called first by `sendToSection` on any PE, `rebuild`, the `setReductionClient` overloads, `contribute` and the generated `CProxySection_X::contribute`; the message names the call and the remedies: delegate the section again, and a member takes its cookie from a multicast (`CkGetSectionInfo`) or, in a section that only reduces, a new copy of the delegated-again proxy's cookie (P63). A member's restored copy of the proxy's cookie is empty and aborts here too. The same check refuses a section proxy that was never delegated | `section_restart`: `-stale`, `-stale -root` (multicast), `-member` (contribute); expected aborts | yes |
| sections x disk ckpt, `ckAutoDelegate` while a chare is restored (its pup or migration constructor) | rule-checked P46 | abort in `sectionArray` (`ckarray.C`), from `ckAutoDelegate` and `ckNeedsAutoDelegate`: the section's array has no branch on the PE yet | `section_restart`: `-autoinpup` (Main's pup, after an `-auto` checkpoint); expected abort | yes |
| sections x disk ckpt, a section delegated again by two holders, or a restored copy delegated besides the new proxy | rule-unchecked P47 | manual: once, on one PE; two delegations make two sections, and the reductions of members that have seen both do not complete | none | no |
| sections x disk ckpt, a multicast message buffered across the checkpoint (an SDAG `when`, a coroutine) | rule-unchecked P48 | manual and [section-trees.md](section-trees.md): the message carries a cookie of the old run; do not pass it to `CkGetSectionInfo` after the restart | none | no |
| sections x rescale: home records and the per-PE forwarding order (`seqTo`, `seqFrom`, `early`, [section-trees.md](section-trees.md)) | not cons., unchecked P49 (no-op rescale); refused P26 (a rescale that changes the PEs) | no-op: expected to work, since PE numbers and memory survive and the point's flush leaves no forwarded operation in flight; section reductions in progress postpone the point (M38). The order state is keyed by PE number and never reset, so a rescale that changes the PEs would break it three ways: a departing home PE takes its records, which every proxy copy names; after renumbering a survivor's `seqTo` no longer matches the home's `seqFrom` for its new number, and its forwards wait in `early`; a newcomer that reuses a PE number starts below the home's `seqFrom` and fails the assertion in `inOrder`. Such a rescale is refused at the request (P26); it needs home PEs kept and the three maps reset (section 5). Issue #4527 | none: `rescale -section` multicasts only from the home PE | no |
| array sections (CkMulticast): contributions made with each member's own copy of the section proxy's cookie (`proxy.ckGetSectionInfo()`, as SpECTRE's `Parallel::Section` does; #3351), in a section that only reduces or after a multicast whose cookie the members do not take, x migration, every P and R row | supported P63 | `contribute` sends the contribution to the cookie's PE, the home PE. There `recvRedMsg` (`ckmulticast.C`) sees the record's tag (`MCAST_ROOT_TAG`, in every build), hands the message to the current root (`rec->cur`) as a contribution sent on from an old tree (`sourceFlag` 0, counted only in `gcount`), and `mixTreeUp` completes the reduction; it sets `rebuilt` 0, so such reductions do not mark the tree for a rebuild and a later multicast still goes down the tree. The proxy cookie's `redNo` starts at 0, and each copy counts the contributions made with it. Nothing is combined in the tree: the home PE receives one message per member per reduction, and prints a warning once per section (`mCastRoot::warned`) that names the remedy (a section multicast and `CkGetSectionInfo` give tree reductions). The home PE does not depend on where the member is or what moved it; the test migrates with `migrateMe`. Manual, "Section Reductions"; [section-trees.md](section-trees.md), "Contributions with a copy of the proxy cookie". After a restart from disk: P44 | `section_proxycookie`: `-mode 0` (no multicast) and `-mode 1` (one multicast first), `-migrate`, `-burst`, `-rounds`, `-mcastevery` (fails if `rebuilt` 0 is removed), `+randomized_msgq`; `-skip 3 -migrate` and `-mode 1 -skip 0 -mcastevery` (one PE starts with no element: a PE that is not the home, then the home PE; uneven counts on the others); each checks every result's identity and the warning count (1 process and 2). In 3 processes: `+p6 -mode 0 -burst 2 -migrate`, and `+p3 -mode 0 -skip 2 -migrate`, whose third process starts with no element | yes |
| sections: a copy of the proxy's cookie that counts fewer reductions than the section has completed (taken after a reduction completed) | rule-checked P64 | abort in `recvRedMsg` on the home PE, when the copy's `redNo` is below the root's. Rule (manual, "Section Reductions"): each member takes its copy before the section's first reduction. A copy taken again before that reduction completes is not caught (P67) | `section_proxycookie`: `+p4 -mode 1 -late` (expected abort; greps `[combo P64]`) | yes |
| sections: a contribution split into fragments (`fragSize`) x a copy of the proxy's cookie | refused P65 | abort in `recvRedMsg` on the home PE: such a reduction completes only through `mixTreeUp`, which reduces only the fragment of the last message. Remedy: `CkGetSectionInfo` in an entry method that receives a section multicast, or no `fragSize` | `section_proxycookie`: `+p4 -mode 0 -frag` (expected abort; greps `[combo P65]`) | yes |
| cross-array or multi-group sections x a copy of the proxy's cookie | refused P66 | abort in `recvRedMsg` on the home PE (the record has `xred`): `ckGetSectionInfo()` names only the first sub-section. Remedy: `CkGetSectionInfo` from a section multicast | `xarray_section_reduction`: `+p4 -proxycookie` (expected abort; greps `[combo P66]`) | yes |
| sections: one copy of the proxy's cookie shared by several members (a readonly section proxy, a proxy held by a group, or `ckGetSectionInfo()` of a shared proxy passed to `contribute`), or a copy taken again before the section's first reduction completes | rule-unchecked P67 | manual, "Section Reductions": each member stores its own copy, taken once before the first reduction, and contributes only with it. `contribute` advances the `redNo` of the cookie it is given, so a shared copy gives one reduction's contributions different numbers and the root never completes it; a copy taken again counts its member twice in one reduction. A contribution does not name its member, so the home PE cannot tell these cases from correct ones | none | no |
| sections: one reduction whose members use different kinds of cookie (some a copy of the proxy's cookie, some a cookie from `CkGetSectionInfo`) | rule-unchecked P68 | manual, "Section Reductions": all members of one reduction use the same kind of cookie. A tree entry sends its partial result up only when all its local members and children have contributed through the tree (`currentTreeUp`); a member that contributes through the proxy cookie is not counted there, so its entry holds its subtree's contributions and the reduction stalls ([section-trees.md](section-trees.md)). Issue #4670 | none | no |
| rescale x a reduction round that waits for a contribution made after the rescale | rule-warned P20 | every point is postponed, and reconverse's warning names the entry; a request is refused at the K-th postponement; manual | `rescale`: lbrescale `-withhold -holdsteps 3 +rescale_max_postponements 3 -expectrefused` | shrinkexpand |
| rescale request x a balancer that is not a `CentralLB`, or none | refused M55 | `LBManager::rescaleRefusal`, at the request | `rescale`: lbrescale `-refuse +balancer TreeLB`, `-refuse` with no `+balancer` | shrinkexpand |
| rescale request x elements that join with `AtSync(0)` or `AtSyncStart(0)` | rule-warned M57 | the step's pre-check (`CentralLB.C`) postpones the request and names the cause; refused at the K-th postponement; manual | `rescale`: lbrescale `-asyncjoin +rescale_max_postponements 4` (2, 3 processes) | shrinkexpand |
| rescale request x the program's own `CkRescaleOrderPoint` | rule-warned P21 | a request's step that meets a program's point in progress is postponed (counted toward K); a program's order during a request's point gets `CK_RESCALE_POSTPONED` after that point ends, not inside the call (`ckrescale.C`, `finishOrder`; `g_forRequest` tells the request's point from the program's: `-orderretry` fails if the request's is taken for the program's, and the reverse has no deterministic test, accepted by Kale 12-14 to limit CI); manual. A request from a CCS client is not made by the program, which learns of it from `CkRescaleOnRequest` or `CkRescaleArmed()`; the same handling applies | `rescale`: lbrescale `-orderretry` (1, 2 processes; the order during the request's point). A step that meets a program's point: none, no deterministic order | shrinkexpand |
| rescale request x exit started | refused P22 | `rescaleRefusal`, at the request and at the step | none: no deterministic order of the exit and the request | no |
| rescale request before startup, or off PE 0 | rule-checked P23 | aborts in `CkRescaleRequest` (`LBManager.C`) | `rescale`: lbrescale `-requestinmain` (1, 2 processes), `-requestoffpe0` | shrinkexpand |
| rescale request that names PE 0 as leaving | refused P25 | `rescaleRefusal`, at the request: PE 0 stays in every rescale | `rescale`: lbrescale `-refuse -keep0`; `examples/charm++/shrink_expand` with `TEST_TIER=full` (a CCS keep list that drops PE 0) | shrinkexpand |
| rescale request that is not the no-op (another PE count, or a keep list that drops a PE) | refused P26 | `rescaleRefusal`, at the request: this version carries out the no-op rescale only | `rescale`: lbrescale `-refuse -target 2`, `-refuse -keeplast` (2 processes), `-supersederefused`; `examples/charm++/shrink_expand` (CCS requests for one more PE; with `TEST_TIER=full`, 0 and -1 PEs and a keep list that drops a PE) | shrinkexpand |
| rescale request pending x disk ckpt | not cons., unchecked P24 | the request is not saved; a restarted run has none and requests again (manual). Issue #4493 | none | no |
| an SDAG `when`-buffered message (arrived, waiting in the element's `Dependency` buffer for its `when`) x migration, every P and R row | supported P56 | `SDAG::Dependency::pup` (`sdag.h`) gives the unpacked copy of a buffered message its three references (its closure's, the one the end of the `when` frees, and the one the `when` body's `delete` drops); `~Dependency` drops the two extra references of the messages still buffered, on the old PE after the pack and when the element is destroyed. A `[packed]` message, whose pack replaces the message, has its two extra references moved to the replacement. No reference count is read. The pup does not depend on what started the migration; the test migrates with `migrateMe` (#4619) | `sdag`: sdag_tests `+p4` (64 elements; a plain and a `[packed]` message buffered across a migration started at quiescence, and plain messages across migrations while the element runs; each `when` body compares the reference counts of a message that migrated in the buffer and one that did not, then deletes both; 1 process, and 2 in CI's lcrun step) | yes |
| an SDAG `when` that waits for a `[nokeep]` entry method that takes a message | refused P57 | charmxi (`CEntry::check`, `src/xlat-i/sdag/CEntry.C`) rejects the `.ci` file: SDAG keeps the message until the `when` ends, and the `when` body deletes it, which a `[nokeep]` message, shared by the runtime, must not be. Remedy: drop `[nokeep]` and delete the message in the `when` body | `sdag`: xi-errors (`xi_errors/nokeep_when.ci`; greps the message and `[combo P57]`) | yes |
| a message in scope in an SDAG `when` (held by a continuation after the `when` body ran) x migration | not cons., unchecked P58 | `SDAG::MsgClosure::pup` gives the unpacked copy two references, as before #4619; the count after a migration is exact only if the program's own reference was not carried along (by the element's `pup`) as well. Issue #4623 | `sdag`: sdag_tests `+p4` keeps one such message in a member across the migration (checks the message, not the count) | yes |
| SDAG closures shared by several continuations (`overlap`, `forall` counters) x migration | not cons., unchecked P59 | the pup copies a shared closure once per continuation, so after a migration the branches no longer share it, and an `overlap` or `forall` with two waiting branches can stall. Issue #4624 | none | no |
| an SDAG `when`-buffered `[reductiontarget]` call with array parameters (one array, alone or with one other parameter; or any other list of plain parameters, whose reduced data is in the marshalled layout) x migration, every P and R row | supported P60 | the arrays point into the `CkReductionMsg`, not into a marshalled message; the closure owns that message (`_impl_redn`, `Entry::closureOwnsRednMsg`, `xi-Entry.C`), pups it and frees it. Without an array parameter the values are copied and the reduction wrapper frees the message. A disk checkpoint packs the closure with the same pup; a restart was run by hand and has no CI test (#4635) | `sdag`: sdag_tests `+p4` (results of reductions to each form, and one to a `CkReductionMsg*` target, buffered across a migration started at quiescence; the memory test checks that the messages are freed; 1 process, and 2 in CI's lcrun step) | yes |
| `[reductiontarget]` x `nocopy`, `nocopypost` or `nocopydevice` parameters | refused P61 | charmxi (`Entry::check`, `xi-Entry.C`) rejects the `.ci` file: the reduction wrapper would read the buffer descriptors out of the reduced data, where no reducer puts them. Remedy: a plain parameter, and another entry method for zero-copy sends | `sdag`: xi-errors (`xi_errors/nocopy_reductiontarget.ci`; greps the message and `[combo P61]`) | yes |

Left out on purpose: balancing through an application's own object manager (NAMD; former row "LB by object manager", M46-M48). It is NAMD's own older abstraction, and charm needs no tests for it (Kale, 2026-12-11).

### 4.3 Short names

One name per id (section 3), sorted by id. M36 is a planned cell (section 5); M46-M48 are the ids of the row left out above.

| Id | Short name |
|---|---|
| M1 | blockingAtSyncMetaLb |
| M2 | blockingAtSyncAsync |
| M3 | atSyncRescale |
| M4 | atSyncRegions |
| M5 | atSyncPostP2p |
| M6 | atSyncCkChannel |
| M7 | persChannelMigrate |
| M8 | atSyncDiskCkpt |
| M9 | atSyncMemCkpt |
| M10 | atSyncGpuPup |
| M11 | atSyncPeriodicLb |
| M13 | atSyncElemInsert |
| M14 | metaLbUnderAsync |
| M15 | metaLbRescale |
| M16 | metaLbRegions |
| M17 | metaLbPostP2p |
| M18 | metaLbCkChannel |
| M19 | metaLbDiskCkpt |
| M20 | metaLbMemCkpt |
| M21 | metaLbGpuPup |
| M22 | periodicLbMetaAsync |
| M23 | asyncRescale |
| M24 | asyncRegions |
| M25 | asyncPostP2p |
| M26 | asyncCkChannel |
| M27 | asyncDiskCkpt |
| M28 | asyncMemCkpt |
| M29 | asyncGpuPup |
| M30 | rescaleRegions |
| M31 | rescalePostP2p |
| M32 | rescaleCkChannel |
| M33 | rescalePersChannel |
| M34 | rescaleDiskCkpt |
| M35 | rescaleMemCkpt |
| M36 | rescaleGpuPup |
| M37 | rescalePeriodicLb |
| M38 | rescaleSectionReduce |
| M39 | rescaleStaticInsert |
| M40 | oneElemRegions |
| M41 | oneElemPostP2p |
| M42 | noStopRegionsPost |
| M43 | postDeviceMigrate |
| M44 | migrateMePostP2p |
| M45 | postBcastMigrate |
| M46 | objMgrMetaLb |
| M47 | objMgrLbAsync |
| M48 | objMgrRescale |
| M49 | metaLbElemInsert |
| M50 | metaLbDemandCreate |
| M51 | metaLbMigrateMe |
| M52 | postBcastRuntimeLb |
| M53 | postNodeMigrate |
| M54 | staticInsertLb |
| M55 | rescaleNotCentralLb |
| M56 | oneElemRescale |
| M57 | rescaleAsyncJoin |
| M58 | migrateMeRescale |
| M59 | secondMigrateRequest |
| M60 | postDeviceRuntimeLb |
| M61 | metaLbDeviceRegions |
| M62 | treeLbMoveNotMade |
| M63 | hybridLbMoveNotMade |
| M64 | stayCancelsLbMove |
| M65 | deviceZcNoRdma |
| M66 | deviceZcLcwBackend |
| M67 | atSyncLoadHook |
| M68 | migrateMeLoadHook |
| M69 | metaLbLoadHook |
| M70 | asyncLoadHook |
| M71 | unstoppedLoadHook |
| M72 | rescaleLoadHook |
| M73 | loadHookUserLoad |
| M74 | loadHookNotFinite |
| M75 | loadHookLbFamilies |
| M76 | loadHookPeriodicLb |
| M77 | loadHookDeviceLoad |
| M78 | loadHookDumpSim |
| M79 | loadHookBoundArrays |
| M80 | loadHookGroupCharge |
| M81 | loadHookHybridLb |
| M82 | loadHookChangesElems |
| M83 | loadHookCommSend |
| M84 | diffusionAsync |
| M85 | diffusionSyncResume |
| M86 | diffusionMetaLb |
| M87 | diffusionMoveNotMade |
| M88 | diffusionAvailVector |
| M89 | distLbManualStart |
| M90 | distLbDiskCkpt |
| M91 | boundArrayDestroy |
| M92 | boundDestroyMigrating |
| M93 | asyncNoSyncResume |
| M102 | positionNotFinite |
| M103 | positionKeySlots |
| M104 | slotsDumpSim |
| M105 | slotsTreeLB |
| M106 | userDataMigration |
| M107 | lateSlotClaim |
| M108 | slotsCheckpoint |
| M119 | resumedEpochJoin |
| P1 | deviceRegionLocal |
| P2 | regionsDiskCkpt |
| P3 | migrateMeRegions |
| P4 | regionsTreeLbSubtree |
| P5 | ckChannelDiskCkpt |
| P6 | gpuPupDiskCkpt |
| P7 | postDiskCkpt |
| P9 | memCkptRollbackMoved |
| P13 | rescaleOrderContext |
| P14 | rescaleStartupOptions |
| P15 | persChannelCkLoop |
| P16 | ownLbPlusBalancer |
| P17 | regionsMemCkpt |
| P18 | rescaleReduceInFlight |
| P19 | rescaleSectionDestroyed |
| P20 | rescaleWaitingRound |
| P21 | rescaleRequestVsOrder |
| P22 | rescaleDuringExit |
| P23 | rescaleRequestContext |
| P24 | rescalePendingCkpt |
| P25 | rescalePe0Leaves |
| P26 | rescaleNotNoop |
| P27 | deviceRegionIpc |
| P28 | deviceRegionNetwork |
| P29 | deviceRegionStaged |
| P30 | deviceRegionMigrate |
| P31 | deviceRegionOwnMemory |
| P32 | deviceWorkAtSync |
| P33 | deviceQdVisibility |
| P34 | deviceRegionNoGpuBuild |
| P35 | streamRemoteHostRegion |
| P36 | deviceOwnerNoDevice |
| P37 | deviceAllocUnknown |
| P38 | regionsManagedMemory |
| P39 | deviceRegionCuda |
| P40 | deviceRegionVmmPool |
| P41 | regionAllocGpuPool |
| P42 | deviceRegionQd |
| P43 | deviceRegionPostChannel |
| P44 | sectionRestartRedelegate |
| P45 | sectionStaleCookie |
| P46 | sectionAutoDelegatePup |
| P47 | sectionDoubleDelegate |
| P48 | sectionBufferedMcast |
| P49 | sectionsRescale |
| P50 | ckptSingletonChares |
| P51 | ckptChareDuringRestore |
| P52 | zcBufferRegRefused |
| P53 | regionRegRefused |
| P56 | sdagBufferedMigrate |
| P57 | sdagWhenNokeep |
| P58 | sdagScopedMsgMigrate |
| P59 | sdagSharedClosure |
| P60 | sdagRednTargetArrays |
| P61 | rednTargetNocopy |
| P62 | regionsNoSyncResume |
| P63 | proxyCookieReduce |
| P64 | proxyCookieLate |
| P65 | proxyCookieFrag |
| P66 | proxyCookieXarray |
| P67 | proxyCookieShared |
| P68 | cookieKindMix |

## 5. Planned (not merged; not in the cells)

| Work | PR | Cells it would change |
|---|---|---|
| `migrateMe` deferred from the start of a request's step to its rescale point (step C2a-5) | none yet | M58 |
| Rescale that changes the PEs (turn 1, C2b on) | none yet | every cell of the rescale row and column again, for a rescale that moves elements; P26 to supported; GPU pup (M36); demand creation is to work with rescale; sections (P49): keep or move the records homed on a departing PE, and reset `seqTo`, `seqFrom` and `early` |
| MetaLB insertion contract ("PR 2"): the manual's rule ("Dynamic Insertion") that after the initial population only elements of the same array insert, a new element inheriting its creator's position; stated, rule-unchecked until this work, after 9.0 | none yet | enforcement: M50 to refused (demand creation), and an insert not made by an element refused; stamps taken from the creating element instead of the inserting PE's state |
| Broadcast post to elements that migrate in | charm#4402 (paused) | M52; with Kale's restriction R1 (no migration while a post or get is pending), M45 and M52 to rule-checked |
| Device post to an element that migrated to another process, sent from a process with its old location (workaround today: a `-DCMK_GLOBAL_LOCATION_UPDATE=1` build, AtSync migrations only) | none yet (follow-up of #4459) | M43: every cross-process migration; d2dtest `-m` round 4 at 3 processes from expected abort to pass |
| Regions in message mode (elastic runs) | none yet | M24, P3, M40 to supported in a second column "regions, message mode" |
