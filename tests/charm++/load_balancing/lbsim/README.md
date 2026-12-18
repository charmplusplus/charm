# lbsim: load-balancing simulator

A plain single-process program that runs a balancing strategy on N virtual
nodes (one PE per node), step by step, and reports what each step does. No
Charm++ runtime is linked; it compiles against a charm build's headers and
links METIS (`libckmetis.a`).

    make CHARMDIR=<charm build dir>     # e.g. .../charm/reconverse-darwin-arm8
    make check CHARMDIR=<...>           # chain, 3-D stencil, SFC and dump-reader cases, about 1 s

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
- `--grid3 X Y Z --nodes P`: a 3-D stencil generated in the program. Object
  (i, j, l) sits at position (i, j, l) and sends one message of
  `--face-bytes` (8192) per iteration to each face neighbour: 6, fewer at the
  domain faces unless `--periodic`. Objects migrate `--obj-bytes` (262144).
  The input map (`--start input`) is a block decomposition px x py x pz = P
  with the least block surface. Loads are the product of the `--pattern`
  terms (repeatable); centres and velocities are fractions of each extent,
  radii fractions of the smallest extent:
  - `uniform`;
  - `half:AXIS:F`: the lower half along AXIS (x, y or z) at F;
  - `grad:AXIS:F`: 1 at the low face to F at the high face, linear;
  - `sphere:CX,CY,CZ:R:F`: F inside the sphere;
  - `move:CX,CY,CZ:R:F:VX,VY,VZ`: a sphere whose centre moves by V per step;
  - `noise:A:SEED`: each object times 1 + A u, u uniform in [-1, 1), fixed;
  - `noisestep:A:SEED`: the same, drawn again every step.
  With a `move` or `noisestep` term every step has its own loads (`--steps`).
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
  MetisLB weighs it; `--start input` keeps the input's map; `--start sfc`
  (`sfc-morton`) is the equal-load split of the Hilbert (Morton) order, chunk
  i on node i. `--start-loads uniform|first` chooses the loads the start sees
  (default: uniform for a grid, the first dump for dumps). A strategy's
  `start=` key gives it its own start.
- A series replays: METIS on dump 1, then step s takes the loads of dump s+1
  and keeps the mapping the previous step produced. The report also shows the
  step's mapping against the next dump's loads, which is the imbalance the
  application would see.
- Strategies (`--strategy SPEC`, repeatable: each runs from the same start,
  and a summary compares them). SPEC is `NAME[:key=val,...]`, the keys
  overriding the global options:
  - `diffusion` (keys `metric`, `floor`, `k`, `ring`, `rebuild`, `beta`,
    `label`): the decision code above: the neighbour handshake, the pseudo
    rounds, `MetricComm` or `MetricCentroid` selection; `k` neighbours chosen
    by centroid distance or by bytes, no ring backbone unless `ring=1`;
  - `plan` (keys `passes`, `target` 1.01, `cap` 0.5, `scale` node, `k` 6,
    `progress` 0.001, `label`): the multi-pass planner of `lbsim_plan.C`.
    Each pass builds the node graph from the k nearest node centroids
    (symmetrised), solves the diffusion fixed point with conjugate gradient,
    caps each node's outflow at `cap` of its load (`scale=node`: each node's
    flows scaled down together; `scale=uniform`: every flow scaled by the one
    factor that keeps all nodes within the cap), chooses boundary objects for
    each edge and moves them in a virtual assignment. Passes repeat until
    max/avg is at most `target`, a pass lowers the sum of squared node excess
    by less than `progress`, or `passes` is reached; the step takes the pass
    with the lowest max/avg, and each object migrates once, from its start
    node to its node after that pass;
  - `remap`: METIS on the current loads, parts relabelled to the current
    owners they overlap most, in migration bytes. METIS partitions are
    cached per load vector, so the remap strategy and every same-state
    comparison share them;
  - `sfc` (keys `curve` hilbert or morton, `relabel`, `samples` 32,
    `label`): from scratch every step, objects ordered by the curve key of
    their position (scaled into a cube of 2^21 cells per axis), the order cut
    into equal-load chunks (an object goes to the chunk holding the midpoint
    of its load interval along the curve). Modelled per node as a
    load-weighted sample sort: local sort, `samples` per node gathered to one
    process, N-1 splitters broadcast, an all-to-all of (key, id, load) to the
    bucket nodes, a scan over the bucket loads, the chunks sent back. Chunk i
    goes to node i, or with `relabel=1` to the current owner it overlaps most,
    from a gathered summary of (node, chunk, bytes) pairs;
  - `sfcinc` (keys `curve`, `tol` 0.02, `label`): the chunks stay on their
    nodes and only the boundaries move: an exclusive scan of the node loads in
    chunk order and an allreduce of the total, after which each node decides
    alone where its objects go. Boundary k stays while the load before it is
    within (tol/2) x mean of k x mean, otherwise it moves to the edge of that
    window. At the first step the chunks are taken from the current map when
    it is N runs along the curve (an `sfc` start); otherwise the first step is
    an `sfc` split, relabelled;
  - `none`.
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
and their bytes, the hop distance of the moves (shortest path from the old
node to the new one in the node graph of the old mapping), the cut (bytes of
comm records across nodes; edges of the object graph without comm), the
centroid spread (mean distance of an object from its node's centroid), the
detached pieces (beyond one per node, and the most on one node), the
surface-to-volume ratio of each node (object-graph edges to other nodes per
object; mean and maximum over the non-empty nodes), the plan's
passes, hops and granularity error, and the step time of the cost model

    T = max node load x --unit + (max over nodes of bytes sent + received) / --bw

With `--comm-iters N` each step also reports the period's time with
communication: the maximum over nodes of load x `--unit` plus N times the
bytes of the node's comm records to other nodes over `--comm-bw` (default
`--bw`); N is how many times the recorded volume is sent per LB period (for
`--grid3`, iterations per period).

`--csv FILE` writes one row per step and strategy, plus one per step for the
same-state remap (`<strategy>/remap-compare`); `t_load_next` is the load term
under the next step's loads, `decide_s` and `decide_cpu_s` the wall and
process CPU time of the strategy call, `start` the strategy's initial map. The `g_` columns count the global
operations of the strategy's step on distributed memory (scans, allreduces,
all-gathers, all-to-alls, gathers to one process, broadcasts) and their bytes:
all-gather bytes are what each node receives, all-to-all bytes the total sent,
gather and broadcast bytes what one process receives or sends. Neighbour
exchanges and object migration are not in them. `remap` counts MetisLB's
central gather of the LB database (40 B per object, 72 B per comm record, the
recharm-tip record sizes) and a 28-byte migration record per moved object;
`plan` counts its allreduces (CG dot products among them) and the all-gather of
the node centroids in every pass; `chunk_hop_*` is how many chunks along the
curve the objects `sfcinc` moves travel.

## Adding a strategy

Derive from `SimStrategy` (`lbsim_model.h`): `decide()` gets the model, this
step's loads and the current mapping, and returns the new mapping, a one-line
note and, in `info`, any plan statistics. Add its name to `makeStrategy` in
`lbsim.C`.
