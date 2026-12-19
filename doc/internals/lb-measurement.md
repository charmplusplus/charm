# Load measurement for load balancing

How a PE's load database gets an element's load and the PE's background
load, which every balancer reads at a step, and where an element replaces its
load for the step (`predictLBLoad`). The user-facing side is in the
manual, sections "Control CPU Load Statistics" and "Model-based Load
Balancing". How loads are measured while elements keep running under
`+LBAsync` is in [async-lb.md](async-lb.md), "Measuring while elements run".

## Object time and background

Each PE has one `LBDatabase` (src/ck-ldb/LBDatabase.{h,C}) with one `LBObj`
per location (per `CkLocRec`; bound elements share one). Every entry method
of an element is bracketed by `CkLocRec::startTiming` and `stopTiming`
(`CkCallstackPush`/`Pop` in ck.C; AMPI and TCharm also stop and start them
around a suspend), which call `LBDatabase::ObjectStart`/`ObjectStop`: the
entry's time is added to the element's measured load (`LBObj::data.wallTime`,
`IncrementTime`, unless its window is closed under `+LBAsync`) and to the
PE's object time (`obj_walltime`, `MeasuredObjTime`). Every element is timed
this way, whether it measures itself or not.

The PE's background is what remains of the interval's wall time
(`LBMachineUtil`, since `ClearLoads`): `total - idle - obj_walltime`
(`LBDatabase::GetTime`, `BackgroundLoad`, clamped at 0). Central and
hierarchical balancers add it to the PE's load (CentralLB, TreeLB's
`PELevel`, HybridBaseLB; DistributedLB balances object loads only), so the
time of every entry method of every element must be in `obj_walltime`:
otherwise the balancer counts it twice, once as background on the PE where it
ran and once as the element's load wherever it places the element.

## The load in the statistics

A balancer copies the PE's objects into its statistics in
`LBDatabase::GetObjData`. For each object it takes the measured load, scales
it under `+LBAsync` (`sampleScale`), and then asks the object's manager for
the load to report: `LDCallbacks::stepLoad`, which for array elements is
`CkLocMgr::staticStepLoad`. That calls `CkMigratable::lbStepLoad` on each
element of the location through `CkLocMgr::callMethod` (which also applies
the element's `CkPersistentScope` and, on GPU builds, `CkDeviceChargeScope`),
in the order of the location manager's `managers` map, which is unspecified.
The returned value replaces the load in the copy only: `LBObj::data`, the
CCS snapshot (`LBObjLoads`) and `obj_walltime`, from which the background is
computed, keep the measured time.

A model-loaded element (`usesAutoMeasure` false) sets its load in
`UserSetLBLoad`, which `CkMigratable::recordLBSizes` calls when the element
joins a step. `setObjTime` stores the value in `CkMigratable::modelLoad`
(for a measured element it goes to `LBDatabase::EstObjLoad` as before), and
`getObjTime` returns it, so MetaBalancer's samples (`sampleMetaLBLoad`) read
the set value. `lbStepLoad` replaces the location's load with `modelLoad` and
clears it, so a step at which the element set no load reads 0, as such an
element read before it was timed. The set value is not scaled under
`+LBAsync`; the element's measured time is, like any other element's, and so
are its traffic records (`GetCommData` applies the sender's `sampleScale`),
and the `+LBDebug` line of `GetObjData` counts it among the scaled objects.

With bound arrays the elements of a location share one `LBObj` and one
measured load. Each element's `lbStepLoad` runs in turn; a model-loaded one
replaces the running value with its own. With several model-loaded elements,
or a mix, the result is the value of the last one in the map's order.

## The element's own figure: `predictLBLoad`

`lbStepLoad` then calls the element's `predictLBLoad` (default: returns its
argument) with the running value: the measured load, scaled under
`+LBAsync`, or for a model-loaded element the value it set. The returned
value is the element's load in the statistics; one that is negative,
infinite or NaN aborts (`[combo M74]`). With bound arrays each element's hook
gets the previous one's value, in the map's order.

Why at the read, and not where `UserSetLBLoad` runs (`recordLBSizes`, at the
element's join):

- **The measured value is complete.** The join happens inside the entry
  method that calls `AtSync`, whose time `ObjectStop` bills only when it
  returns; under the barrier a joined element can also run more entry
  methods before the step. The PE's barrier fires inside that entry method
  too (`CkSyncBarrier::checkBarrier` calls `LBManager::InvokeLB` inline), but
  every balancer reads the statistics in a later entry method of its own
  group: `CentralLB::InvokeLB` sends `ProcessAtSync` to its own PE (on CUDA
  builds `gpuLoadsReady` first), `TreeLB::InvokeLB` sends `ProcessAtSync` or
  starts a reduction to it, `DistBaseLB::InvokeLB` starts the reduction to
  `barrierDone`, `HybridBaseLB::InvokeLB` sends `ProcessAtSync`; `CkStartLB`
  broadcasts `ProcessAtSync` (`CentralLB`, TreeLB), and `+LBPeriod`'s
  `CcdCallFnAfterOnPE` callback calls `InvokeLB`, which then sends. So the
  entry that called `AtSync` has been billed. One exception: under a
  `DistBaseLB` balancer `CkStartLB` calls `barrierDone` in the caller, so a
  `CkStartLB` made in an element's entry method reads that PE's statistics,
  and runs the hooks of its elements, the caller's own included, before
  that entry is billed. Under `+LBAsync` the element's window closed at its
  join (`SetObjJoinedStep` bills the entry up to that point), and its load
  is final from then on.
- **Once per step.** Each balancer calls `GetObjData` once per PE per step
  (`CentralLB::BuildStatsMsg`, `DistBaseLB::AssembleStats`,
  `PELevel::getStats`, `HybridBaseLB::AssembleStats`), followed by
  `ClearLoads` at the end of the step. A step that reads no statistics does
  not call the hook: on one PE, `CentralLB::InvokeLB`,
  `DistBaseLB::barrierDone` and `HybridBaseLB::InvokeLB` return before
  reading; TreeLB reads and calls it. Under `+LBObjOnly` (`migObjOnly`)
  `GetObjData` skips non-migratable objects, and their hooks are not called.
- **Before the statistics leave the PE**: `GetObjData` fills the record
  that is sent.
- **One place for every balancer**, including one written outside the tree
  that reads statistics through `GetObjData`.

The hooks of a PE's elements run one after another inside the balancer's
entry method, before its statistics are sent: their time is added to the
step's latency on every PE, and counts as the PE's background in TreeLB,
which reads `GetTime` after `GetObjData` (CentralLB reads it before).

Program code running inside `GetObjData` constrains what it may do:

- A send adds a record to the PE's communication table under `+LBCommOn`.
  `CentralLB::BuildStatsMsg` and `HybridBaseLB::AssembleStats` therefore
  take the table's size after `GetObjData` (DistBaseLB already did; TreeLB
  reads no communication).
- Creating, destroying or migrating an element would change the objects
  `GetObjData` is iterating and writing out. `LBDatabase::readingObjs` is
  set around each callback, and `RegisterObj`/`UnregisterObj` abort while
  it is set (`[combo M82]`). A migration that is deferred (a migration hold)
  is not caught there; it happens after the read.

| path | where `GetObjData` runs | notes |
|---|---|---|
| `CentralLB` and its strategies | `ProcessAtSync` → `BuildStatsMsg` | `+LBDump` writes PE 0's statistics, so it records the returned values; `+LBSim` replays a dump, with no elements and no hook |
| `DistBaseLB` (DistributedLB) | `barrierDone` → `gpuLoadsReady` → `AssembleStats` | `obj_walltime` of `myStats` is the sum of the returned values |
| TreeLB | `ProcessAtSync` → `PELevel::getStats` | a non-migratable object's value is added to the PE's background there |
| `HybridBaseLB` | `ProcessAtSync` → `AssembleStats` | not built as a balancer module |
| `+MetaLB` | the chosen balancer's path, at the steps MetaBalancer starts | MetaBalancer's samples (`sampleMetaLBLoad`) use `getObjTime` |
| `+LBAsync` | the balancer's path | the value passed is frozen at the join and scaled by `sampleScale` |
| `+LBPeriod` | the balancer's path, from the periodic callback | elements are not stopped; nothing tested |

An element is in the statistics of the PE that holds it when that PE reads.
One that moves between two PEs' reads of the same step (a `migrateMe` from an
entry method it runs while waiting at the barrier, or while it computes on
under `+LBAsync`) is read on both PEs, its hook called twice and its load
counted twice, or on neither, depending on the order of the reads. After a
`migrateMe` between steps the measured load runs from the element's arrival:
its new `LBObj` starts at 0, and the time it ran on the PE it left is gone
with the old one (also from that PE's object time). The hook covers the host
load only: a device load comes from CUPTI or from `setObjGPUTime`
(`EstObjGPULoad`) made while the element's window is open.

## Limits

- The idle time of a PE's first interval can be too large by a little over
  one second: when the first `CcdPROCESSOR_END_IDLE` after `StatsOn` comes
  before any `CcdPROCESSOR_BEGIN_IDLE`, `LBMachineUtil::IdleEnd` adds the
  time since `start_idle = -1`. The first step's background then reads 0 on
  that PE. Tests of the background check the steps after the first.
- `CK_RUNTIME_API` (`SystemLoad`) stops and restarts the running element's
  timer; nothing in the tree uses it.

## Where in the source

- src/ck-core/cklocation.C, cklocrec.h: `CkLocRec::startTiming`,
  `stopTiming`; `CkMigratable::recordLBSizes`, `setObjTime`, `getObjTime`,
  `sampleMetaLBLoad`, `lbStepLoad`; `CkLocMgr::staticStepLoad`, registered in
  `CkLocMgr::initLB`.
- src/ck-core/ckmigratable.h: `modelLoad`, `predictLBLoad`.
- src/ck-ldb/lbdb.h: `LDCallbacks::stepLoad`.
- src/ck-ldb/LBObj.{h,C}: the timer, `IncrementTime`, `setTiming`.
- src/ck-ldb/LBDatabase.{h,C}: `ObjectStart`/`ObjectStop`,
  `MeasuredObjTime`, `GetObjData`, `readingObjs`, `GetTime`,
  `BackgroundLoad`, `EstObjLoad`, `ClearLoads`.
- src/ck-ldb/CentralLB.C (`BuildStatsMsg`), HybridBaseLB.C
  (`AssembleStats`): the communication table's size after `GetObjData`.
- src/ck-ldb/LBMachineUtil.C: total and idle time.
- tests/charm++/load_balancing/model_load; lbsweep (`-spin`); async_arrival
  (`checkSetLoad`); examples/charm++/load_balancing/predict_load.
