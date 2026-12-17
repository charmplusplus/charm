# lbsim: load-balancing simulator

A plain single-process program that runs a balancing strategy on N virtual
nodes (one PE per node), step by step, and reports what each step does. No
Charm++ runtime is linked; it compiles against a charm build's headers and
links METIS (`libckmetis.a`).

    make CHARMDIR=<charm build dir>     # e.g. .../charm/reconverse-darwin-arm8
    make check CHARMDIR=<...>           # chain, disc and dump-reader cases, about 1 s

The files `DiffusionFlow.h`, `DiffusionSelect.h`, `DiffusionMetric.h`,
`DiffusionMetric.C`, `DiffusionLoad.h`, `LBLoadDim.h`, `DiffusionCostModel.h`
and `DiffusionCostModel.C` are a copy of `src/ck-ldb` on the `lb-strategies`
branch (df494026d5), pending the DiffusionLB port into `src/ck-ldb`. Two
changes, both in `DiffusionMetric.{h,C}` and marked "lbsim copy": object
positions are passed to `MetricCentroid` beside the stats (recharm's
`LDObjData` has no position), and `computeDistance` returns `double`.

## Inputs

Every run says where its loads came from: "generated in program" or "read
from dump file".

- `--grid NX NY --nodes P`: the stencil of `lbdriver`/`lbsim` on the
  `lb-strategies` branch, generated in the program. `--map chain|block` is the
  input map (chain: strips along j, so the node graph is a line), `--load
  uniform|step|disc|ramp --factor F` the load pattern (step: the first half in
  j is F times heavier; disc: a disc of radius 0.22 min(NX,NY) at (0.3, 0.3)).
  Positions are the cells (i, j).
- `--dump F [F ...]`: files written by `+LBDump` (with `+LBDumpSteps K`, K
  consecutive steps). The reader (`lbsim_dump.C`) accepts recharm formats 3 and
  4 (non-GPU builds), with or without CPU times and LB user data, and the
  `pos` and `pos-nnodes` layouts of the diffusionlb branch, by trying each
  layout and keeping the one that consumes the file exactly. Objects are
  matched across files by (array id, object id).
  - Centroids: the `pos` layouts carry them; otherwise `--centroid
    userdata:OFF:DIM:float|double` reads them from LB user data (a
    `CMK_LB_USER_DATA` build). Default when user data is present: bytes 0-11
    as three floats, the layout of ChaNGa's `TaggedVector3D`.
  - Migration size: the dump's `pupSize`; objects that never packed have 0,
    and those take `--obj-bytes` (default 1024).
  - Communication: object-to-object records of the first dump.
- `gen_dump.py` writes synthetic dumps (chain/block/METIS maps, step/disc
  loads, `--userdata-centroid`, `--disc-centre` for a moving hot spot);
  `lbdump.py` summarises and converts dumps.

## Steps

- Start: `--start metis` partitions the object graph (recorded communication,
  or each object's `--knn` nearest centroids when there is none) with METIS as
  MetisLB weighs it; `--start input` keeps the input's map. `--start-loads
  uniform|first` chooses the loads METIS sees (default: uniform for a grid,
  the first dump for dumps).
- A series replays: METIS on dump 1, then step s takes the loads of dump s+1
  and keeps the mapping the previous step produced. The report also shows the
  step's mapping against the next dump's loads, which is the imbalance the
  application would see.
- Strategies (`--strategy`): `diffusion` (the decision code above: the
  neighbour handshake, the pseudo rounds, `MetricComm` or `MetricCentroid`
  selection; `--k` neighbours chosen by centroid distance or by bytes, no ring
  backbone unless `--ring`), `remap` (METIS on the current loads, parts
  relabelled to the current owners they overlap most, in migration bytes),
  `none`.
- Every step also computes a scratch remap from the same state and reports it
  beside the strategy's result (`--no-compare-remap` skips it).

Where `diffusion` differs from the DiffusionLB chare: the ring backbone is off
by default; centroid distances are not truncated to integers when nodes rank
their candidates; node centroids are recomputed every step, while the chare
keeps the first step's with its cached graph. Checked against the
`lb-strategies` lbsim: the same moves on the 512x512 disc (comm metric,
`--ring`) and on the chain (comm metric; centroid metric with the integer
distance restored).

## Reports

Per step: max/avg, the bound max(avg, heaviest object)/avg, objects moved
and their bytes, the cut (edges of the object graph across nodes), the
centroid spread (mean distance of an object from its node's centroid), the
detached pieces, and the step time of the cost model

    T = max node load x --unit + (max over nodes of bytes sent + received) / --bw

`--csv FILE` writes one row per step and strategy.

## Adding a strategy

Derive from `SimStrategy` (`lbsim_model.h`): `decide()` gets the model, this
step's loads and the current mapping, and returns the new mapping and a
one-line note. Add its name to the `--strategy` choice in `lbsim.C`.
