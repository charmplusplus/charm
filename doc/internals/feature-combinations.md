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

Merged code only: charm `recharm` with the no-op rescale steps C2a-1 to C2a-3 (#4458, #4482, #4491), and reconverse `main` at 5b01f5d, 2026-12-16. A PR that changes a cell changes this section in the same diff.

Rows are the ways a migration starts. **P:** the program starts it, so a rule about the element's state at migration can be followed. **R:** the runtime starts it, so the feature needs a hold or a refusal. In "MetaLB picks the step" the program calls AtSync at every iteration and cannot tell which call migrates. In "AtSync by 1 element" the balancer moves elements that did not call AtSync (SpECTRE). In "AtSync, not stopped" elements call AtSync and keep computing (quinoa `-n`). Columns: the post API has four (point-to-point, broadcast, node buffers, device) and insertion three (static; from an element between steps; demand creation). **Load hook** is `CkMigratable::predictLBLoad`, the element's load for a step from its measured load, called when its PE's statistics are read ([lb-measurement.md](lb-measurement.md)); it starts no migration, so it has a column and no row. **Rescale** is the no-op rescale of turn 1 (same PEs, no element moves; `+rescalable`, a `--enable-shrinkexpand` build): a rescale point the program orders with `CkRescaleOrderPoint`, or a request with `CkRescaleRequest` that PE 0 carries out at the end of a `CentralLB` step. Its row gives the features in the columns at a rescale point; its column gives the step modes a request meets. A rescale request is refused by a reply (`CK_RESCALE_REFUSED`) whose text names both features, the remedy and the id, not by an abort. Sections are outside this matrix ([section-trees.md](section-trees.md)).

| | regions | post p2p | post bcast | post node | post device | CkChannel | pers. channels | disk ckpt | mem ckpt | GPU pup | timer LB | ins. static | ins. element | ins. demand | rescale | load hook |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **P: AtSync, all stop** | supported M4 | supported M5 | rule-unchecked M45 | not cons., unchecked M53 | supported M43 | supported M6 | rule-unchecked M7 | supported M8 | supported M9 | supported M10 | refused M11 | supported M54 | rule-unchecked M13 | | supported M3 | supported M67 |
| **P: migrateMe** | refused P3 | supported M44 | rule-unchecked M45 | not cons., unchecked M53 | supported M43 | | rule-unchecked M7 | | | | | supported M54 | | | supported M58 | not cons., unchecked M68 |
| **R: MetaLB picks the step** | supported M16 | supported M17 | not cons., unchecked M52 | not cons., unchecked M53 | not cons., unchecked M60 | not cons., unchecked M18 | rule-unchecked M7 | not cons., unchecked M19 | supported M20 | not cons., unchecked M21 | not cons., unchecked M22 | supported M54 | supported M49 | not cons., unchecked M50 | refused M15 | supported M69 |
| **R: +LBAsync** | refused M24 | supported M25 | not cons., unchecked M52 | not cons., unchecked M53 | not cons., unchecked M60 | supported M26 | rule-unchecked M7 | supported M27 | not cons., unchecked M28 | supported M29 | not cons., unchecked M22 | supported M54 | | | refused M23 | supported M70 |
| **R: AtSync by 1 element** | refused M40 | rule-unchecked M41 | | | | | | | | | | | | | rule-warned M56 | not cons., unchecked M71 |
| **R: AtSync, not stopped** | not cons., unchecked M42 | not cons., unchecked M42 | | | | | | | | | | | | | | not cons., unchecked M71 |
| **R: rescale (no-op)** | refused M30 | supported M31 | | | | refused M32 | refused M33 | supported M34 | refused by request M35 | | refused by request M37 | supported M39 | | | | not cons., unchecked M72 |

### 4.1 Notes by cell id

"CI" says whether a CI job runs the test: yes (`TEST_DIRS` or the examples step of `reconverse-ci.yaml`), syncft (the syncft job), shrinkexpand (the shrinkexpand job, on a `--enable-shrinkexpand` build: `tests/charm++/rescale` on every pull request, and `TEST_DIRS` in the full tier, [ci-tiers.md](ci-tiers.md)), no. Test names are directories under `tests/charm++` and their mode strings unless a path is given.

| Id | Check or rule, and where | Test | CI |
|---|---|---|---|
| M4 | Work in progress holds the migration (`ckpersistent.C`, through the `CkLocRec` hold, #4448). Aborts: `ReadyMigrate(false)` in the step; a bound partner that did not call AtSync; a late target; a step not resumed together. Manual: "Migration, Load Balancing and Checkpoints". | `persistent`: region_holds, region_ready, region_errors | yes |
| P3 | Abort in `ckpersistent.C`: "For migrateMe, ckMigrate or an asynchronous step, destroy them first". | `persistent`: region_errors migrate_owner, migrate_origin | yes |
| M16 | M4's hold. The aborts for bound elements are not tested under MetaLB. | `persistent`: region_migrate owner_sync `+MetaLB`, region_holds queued `+MetaLB` | yes |
| M24 | P3's abort; the message names `+LBAsync`. | `persistent`: region_errors atsync_async (the `AtSyncStart(0)` form; the `+LBAsync` flag has no test) | yes |
| M40 | P3's abort: the element is moved outside its own AtSync step. | none in this shape | no |
| M42 | None. Not examined since #4448 replaced the regions abort with a hold. | none | no |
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
| M67 | `LBDatabase::GetObjData` calls the hook once per element, through `LDCallbacks::stepLoad` and `CkMigratable::lbStepLoad`, after the entry method that called AtSync was billed ([lb-measurement.md](lb-measurement.md)). Manual, "Predicting an Element's Load". | `load_balancing/model_load`: `-predict` under GreedyCentralLB, GreedyRefineCentralLB, GreedyLB (TreeLB), DistributedLB, ModelLoadProbeLB (1, 2, 3 processes; every element starts on PE 0) | yes |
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
| MetaLB x +LBAsync | not cons., unchecked M14 | GPU trigger only by design; the test starts no step without a GPU | async_arrival `+MetaLBGpuTrigger` | yes |
| MetaLB x migrateMe | supported M51 | the sample count travels with the element (#4434) | async_arrival shuffle 3 `+MetaLB` | yes |
| TreeLB x a move it ordered and that is not made (the element destroyed, or moved elsewhere with `migrateMe`, at any point of the step after its PE's statistics, before or after its order; under `+gpupool`, no device memory at its safe point) | supported M62 | `BaseLB::MoveDropped` sends `MissMigrate`, which the destination counts as the arrival (`TreeLB::Migrated`, `objMovedIn`); for an element gone before its order (`LBDatabase::Migrate` returns 0) `PELevel` calls it through `LBManager::OrderedMoveDropped`, in `processDecision` and, for a move sent back by the level above, in `migrateObjects`. A dropped move of an element that joined with `AtSync(0)` aborts at the destination with the message of an asynchronous arrival ([async-lb.md](async-lb.md)). At a blocking step the destroy or `migrateMe` breaks M13's rule; the step still completes. The `+gpupool` drop has no TreeLB test (GPU) | migrate_then_atsync `3`, `4` (`GreedyLB`, `RotateLB` with the drop last at the destination, `3level.json`, `+LBAsync`; `4level.json` with the dropped move between processes, 2 processes), `5` (the abort), `6`, `7` (gone before the order: `6` and `7` with `RotateLB`, `6` with `+LBAsync` and with `4level.json`, whose move is sent back by the level above, 2 processes); async_arrival kill `2`, `-2` with `GreedyLB` and `RotateLB` | yes |
| HybridBaseLB, or a balancer derived from it, x a move it ordered and that is not made | refused M63 | `HybridBaseLB::MoveDropped`; the message names the balancers that support it | none: HybridBaseLB itself orders no moves (its `work` only prints) and no balancer in charm derives from it | no |
| load hook x an element whose load the program sets (`usesAutoMeasure = false`) | supported M73 | called with the value `UserSetLBLoad` set (0 if none), like any element (`CkMigratable::lbStepLoad`); manual | `load_balancing/model_load` `-nu 4` with `-predict` (each model-loaded element's hook runs once per step and is given exactly its set value): ModelLoadProbeLB, GreedyRefineCentralLB, `+LBAsync` | yes |
| load hook x a returned value that is negative, infinite or NaN | rule-checked M74 | abort in `CkMigratable::lbStepLoad` (`cklocation.C`); manual | `load_balancing/model_load` `-negative` (expected abort) | yes |
| load hook x the balancer families `CentralLB`, TreeLB, `DistBaseLB` | supported M75 | each calls `GetObjData` once per PE per step ([lb-measurement.md](lb-measurement.md)); `+LBPredictor` fits its model to the returned values (manual) | `load_balancing/model_load` (the M67 lines) | yes |
| load hook x `HybridBaseLB` | not cons., unchecked M81 | expected: `HybridBaseLB::AssembleStats` reads `GetObjData` once per step; `HybridBaseLB` is not built as a balancer module and no balancer derives from it (M63) | none | no |
| load hook x `+LBPeriod`, and a `CkStartLB` step | not cons., unchecked M76 | expected: the same read, from the periodic callback or the broadcast `ProcessAtSync`; elements are not stopped. Under a `DistBaseLB` balancer `CkStartLB` reads the caller's PE's statistics in the call, so the hooks of that PE's elements run inside the caller's entry method, the caller's own hook included, and a caller element's measured load misses that entry (manual) | none | no |
| load hook x device load | not cons., unchecked M77 | the hook covers the host load only; the device load comes from CUPTI or `setObjGPUTime` before the join (manual) | none | no |
| load hook x `+LBDump`, `+LBSim` | not cons., unchecked M78 | expected: the dump records PE 0's statistics, which hold the returned values; `+LBSim` has no elements | none | no |
| load hook x bound arrays | not cons., unchecked M79 | each bound element's `lbStepLoad` in turn, each getting the previous one's value, in the order of the location manager's `unordered_map` (unspecified); a model-loaded element replaces the value with its set value, so a mixed set, or several model-loaded elements, gets the last one's in that order (manual) | none | no |
| load hook x a hook that creates, destroys or migrates elements | rule-checked M82 | `LBDatabase::readingObjs` is set around each `stepLoad` callback; `RegisterObj` and `UnregisterObj` abort while it is set. A migration deferred by a migration hold is not caught (it happens after the read). Waiting for a message in the hook: rule-unchecked (manual) | `load_balancing/model_load` `-misuse destroy` (expected abort) | yes |
| load hook x a hook that sends under `+LBCommOn` | supported M83 | the send adds a record to the communication table while the statistics are built; `CentralLB::BuildStatsMsg` and `HybridBaseLB::AssembleStats` size the communication data after `GetObjData` (DistBaseLB did already; TreeLB reads none) | `load_balancing/model_load` `-send +LBCommOn` (GreedyCentralLB, 1, 2, 3 processes) | yes |
| load hook x time charged to an element from a group entry method (`LBManager::ObjectStart`/`ObjectStop`) | supported M80 | the charge is in the element's measured load at the read | `load_balancing/model_load` `-charge` (GreedyLB) | yes |
| regions x device memory | refused P1 | `ckpersistent.C`: "device regions come with phase 6; use CkChannel" | `persistent`: region_errors device | yes |
| regions x disk ckpt | rule-checked P2 | a restored region, counter or target aborts on use; set it up again | `persistent`: region_ckpt | yes |
| regions x mem ckpt | not cons., unchecked P17 | none | none | no |
| regions x TreeLB subtree step | refused P4 | `ckpersistent.C`; the message names `+LBSyncResume` | `persistent`: region_migrate owner_sync, `tree3-cutoff.json` | yes |
| CkChannel x disk ckpt | rule-unchecked P5 | manual, "GPU Channels": set up endpoints again after a restart | none | no |
| GPU pup x disk ckpt | supported P6 | device pointers come back null; the chare rebuilds | none found | no |
| a migration hold x a second migration request while the first is pending (`migrateMe`, a balancer's move, a request for the element's own PE) | supported M59 | the later request replaces the first, whether the first waits for holds, has its resume message queued or is left for the safe point (`nextPe`); a request to stay is a request, and the element stays; a stay drops a balancer's move it replaces, or that the request it replaces had replaced (`deferMigration`, `replacePendingMigration`, `requestStay`, `resumeDeferredMigration`, `_migrateResumeHandler`, `cklocation.C`; ckchannel.md, "The receiving element"); a balancer's move posted under `+LBAsync` and run after the later request, a request to stay included, is not covered. A request made between `AtSync()` and `ResumeFromSync()` over the step's move (`-lb_here`, `-lb_user_here`) is outside the manual's rule (M13): the runtime keeps its counts consistent there, and the tests check only that consistency | `zerocopy/zc_post_rules`: stale_resume, `-stay`, `-early`, `-buffered` (`nextPe`), `-here` (stay), `-lb_here` and `-lb_user_here` (a stay over a balancer's move, directly and through a user request; `-lb_here +LBSyncResume`: the PE resumes the step after the drop; each under GreedyCentralLB and under RotateLB, a TreeLB strategy), 1 process and, in CI's lcrun step, 2; a balancer's move buffered in `nextPe` while a request is pending: none | yes |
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
| Device regions | reconverse#378 merged; charm side not opened | P1 |
| Device post to an element that migrated to another process, sent from a process with its old location (workaround today: a `-DCMK_GLOBAL_LOCATION_UPDATE=1` build, AtSync migrations only) | none yet (follow-up of #4459) | M43: every cross-process migration; d2dtest `-m` round 4 at 3 processes from expected abort to pass |
| Regions in message mode (elastic runs) | none yet | M24, P3, M40 to supported in a second column "regions, message mode" |
