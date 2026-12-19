# Load measurement for load balancing

How a PE's load database gets an element's load and the PE's background
load, which every balancer reads at a step. The user-facing side is in the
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
- src/ck-core/ckmigratable.h: `modelLoad`.
- src/ck-ldb/lbdb.h: `LDCallbacks::stepLoad`.
- src/ck-ldb/LBObj.{h,C}: the timer, `IncrementTime`, `setTiming`.
- src/ck-ldb/LBDatabase.{h,C}: `ObjectStart`/`ObjectStop`,
  `MeasuredObjTime`, `GetObjData`, `GetTime`, `BackgroundLoad`, `EstObjLoad`,
  `ClearLoads`.
- src/ck-ldb/LBMachineUtil.C: total and idle time.
- tests/charm++/load_balancing/model_load; lbsweep (`-spin`); async_arrival
  (`checkSetLoad`).
