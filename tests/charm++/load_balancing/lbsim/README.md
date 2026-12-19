# lbsim: load-balancing simulator

A plain single-process program that runs a balancing strategy on N virtual
nodes (one PE per node), step by step, and reports what each step does. No
Charm++ runtime is linked; it compiles against a charm build's headers and
links METIS (`libckmetis.a`).

    make CHARMDIR=<charm build dir>     # e.g. .../charm/reconverse-darwin-arm8
    make check CHARMDIR=<...>           # chain, 2-D block, 3-D stencil, SFC, hash-graph and dump-reader cases, about 2 s

The `diffusion` strategy runs DiffusionLB's decision code from this tree's
`src/ck-ldb` (`DiffusionGraph.h`, `DiffusionFlow.h`, `DiffusionSelect.h`,
`DiffusionMetric.{h,C}`, `DiffusionCostModel.{h,C}`), compiled into the
program; `lbsim_stub.C` supplies the few runtime functions they reference
(printing, PE queries, the pup size codec). `doc/internals/diffusion-lb.md`
describes the decisions.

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
  - `noisestep:A:SEED`: the same, drawn again every step;
  - `blobs:N:A:SIGMA:SPEED:SEED`: slow drift of a smooth field, 1 + A x the
    sum of N Gaussians exp(-d^2 / 2 SIGMA^2) (SIGMA a fraction of the smallest
    extent), centres random in [0.15, 0.85], each moving SPEED (a fraction of
    each extent) per step in a random direction, reflected at the faces;
  - `walk:S:SEED`: per-object random walk, the load times exp(S u) at every
    step, u uniform in [-1, 1) and drawn per object and step;
  - `amr:EVERY:FIRST:R:FMIN:FMAX:KEEP:SEED`: refinement events. At load step
    index FIRST and every EVERY steps after it, a sphere of radius R objects
    at a random centre is multiplied by a factor drawn from [FMIN, FMAX];
    with KEEP > 0, an event that would leave more than KEEP regions refined
    returns the oldest one to 1 (coarsening). The events are printed.
  With a `move`, `noisestep`, `blobs` (SPEED > 0), `walk` or `amr` term every
  step has its own loads (`--steps` + 1 load steps, so that with
  `--start-loads first` the start sees load step 1 and LB step s load step
  s + 1).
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
  - `--positions FILE`: lines `omId objId x y [z]`, a position for every
    object, in place of any the dump carries (for example a 2-D chare
    array's index).
  - `--decide-loads FILE`: lines `K omId objId load`; the strategies decide
    on these loads at input step K (objects not listed keep the measured
    load), while every measure uses the dumps' loads. For example a predicted
    load, or the object load alone when the dumps carry object plus charged
    background time.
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
  - `diffusion` (keys `floor`, `k`, `rebuild`, `beta`, `label`; global
    `--min-imbalance`, `--beta`, `--max-move-frac`, `--cost-config`):
    DiffusionLB's decisions, as the chare makes them with one PE per process.
    The graph is built centrally at the first step (`diffusionBuildGraph`):
    the ring of node ids, then edges by bytes from each node's top-`k`
    partners (`diffusionGraphCandidates`) until both ends have `k`
    neighbours, so `k` 2 or less is the ring (the runtime's default
    `+LBDiffusionNumNbors` is 1); `rebuild=1` builds it again every step.
    Then the rounds (`diffusionRoundFlows`, every node in lockstep, at most
    40, stopping when no node's notional load changed by more than 2% of the
    larger of its load and the mean), and the selection (`MetricComm`,
    `diffusionSelectMoves`) against the step's starting map. Flow goes only
    to a neighbour the node sent bytes to or that holds no objects, unless
    no neighbour is either. Communication only: the port has no centroid
    metric. Without recorded communication the graph is the ring plus edges
    between the lowest node ids, and every neighbour is open to flow;
  - `diffusion-mp` (keys `passes`, `target` 1.01 (1.05 with `cutstop=1`), `cap` 0.5, `scale` node, `k` 6,
    `progress` 0.001, `graph` knn, `solve` cg, `tol` 1e-10, `iters` 30,
    `omega` 0.8, `diag` 1, `lapw` 0, the cut and selection keys below, the hash keys below, `label`):
    multi-pass diffusion, `lbsim_multipass.C`: repeated passes of diffusion
    flow and selection within one balancing step, each pass selecting only
    from the objects a node holds at the pass's start. The strategy was named
    `plan` (the planner) until 2026-12-19; `plan` is still accepted. The
    intended runtime form is a DiffusionLB option, `+LBDiffusionPasses N`,
    with today's DiffusionLB as the case of 1 pass; the option does not exist
    yet. Each pass builds the node graph (`graph=knn`:
    the k nearest node centroids, symmetrised, from an all-gather of the
    centroids; `graph=hash`: spatial hashing, below; `graph=true`: nodes
    joined by an object-graph edge, computed centrally as a reference),
    solves the diffusion fixed point (`solve=cg`: conjugate gradient to
    relative residual `tol`; `solve=jacobi`: `iters` damped Jacobi iterations
    x += `omega` D^-1 (b - L x), first-order diffusion of the excess with
    neighbour exchanges only; `lapw=1` weighs each Laplacian edge, and so
    its flow, by the shared boundary: face edges for `true`, the hash
    weight averaged over the two ends for `hash`, unit for `knn`),
    caps each node's outflow at `cap` of its load (`scale=node`: each node's
    flows scaled down together; `scale=uniform`: every flow scaled by the one
    factor that keeps all nodes within the cap), chooses boundary objects for
    each edge and moves them in a virtual assignment. Passes repeat until
    max/avg is at most `target`, a pass lowers the sum of squared node excess
    by less than `progress`, or `passes` is reached; the step takes the pass
    with the lowest max/avg, and each object migrates once, from its start
    node to its node after that pass.
    - Cut: the strategy keeps the object graph's weight across nodes (the cut)
      up to date by each virtual move's change, (weight to partners on the old
      node) - (weight to partners on the new one), O(degree) per move; on
      distributed memory each node sums its moves' changes after the partner
      notes and one allreduce per pass adds them. `cutcheck=1` recounts the
      cut after every pass and exits 2 when the two differ. Stop rules:
      `cutstop=1` stops when `cutpasses` (1) consecutive passes raise the cut
      and lower max/avg by less than `eps` (0.005) of it, and undoes them;
      `alpha=A` (0: off) stops before a pass that would take the cut above
      (1 + A) times its value at the step's start. The CSV `extra` column has
      `stop` (target, progress, nofit, limit, cut_eps, cut_alpha), `cut0`,
      `cut_end` (the chosen pass), `cut_last` and `low_undone`.
    - Selection: `select=bytes` (default) is the per-edge order above.
      `select=topo` follows TopoLB's estimate and criticality (Agarwal, Sharma
      and Kale, IPDPS 2006): for each of node i's objects and each destination
      j with outflow, the cost is the cut change of moving it to j per unit of
      its load; the score is the best cost minus `regret` (1) times (the mean
      cost over the destinations still open minus the best); one heap per node,
      lowest score first, to the cheapest destination whose remaining flow it
      brings closer to zero (or, failing that, the cheapest one when it brings
      the node's remaining outflow closer to zero); a move rescores only the
      moved object's partners on i. `order=1`: partners where they are now (on
      i, their destination when i has chosen to move them this pass); `order=2`:
      a partner that may still move counts at its expected placement, at d with
      probability (its node's flow to d) / (its node's load), which costs one
      neighbour exchange of the flows per pass. `frontier=1` makes an object a
      candidate only for destinations holding one of its partners, and when
      none is left with flow remaining, places the best-scoring object that
      fits anywhere and continues from it;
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
  - `hybrid` (keys `every`, `rule`, `ratio`, `mig0` 0.5, `ovcap`, and every
    `diffusion-mp` key; `lbsim_hybrid.C`): multi-pass diffusion every step,
    with METIS + relabel before its passes at some steps, each object
    migrating once. `every=K`: at the steps divisible by K.
    `rule=cut,ratio=R`: the cut-drift rule. Each step the nodes value the
    cut growth of the period that just ran under the overlap model at ratio
    R (below): with g the growth of the total cut since the last
    re-partition, max_q T(c_q, m_q, k_q) - max_q T(c_q, m_q / (1 + g), k_q).
    The values are summed since the last re-partition, and the step
    re-partitions when the sum is positive and reaches the migration
    estimate: the most bytes one node sent plus received at the last
    re-partition that moved objects, over `--bw`; before one, `mig0` of each
    node's objects out and as many in.
    Two allreduces per step, two more at a re-partition. The `extra` column
    has `hyb_repart`, `hyb_reason`, `hyb_growth`, `hyb_dT`, `hyb_acc`,
    `hyb_mig_est`, and `metis_cached` / `metis_cpu` (the CPU time METIS took
    when it was computed, also when the partition came from the cache);
  - `none`.
- Every step also computes a scratch remap from the same state and reports it
  beside the strategy's result (`--no-compare-remap` skips it).

Where `diffusion` differs from the DiffusionLB chare: the chare runs the
rounds asynchronously, each root advancing when its neighbours' messages for
the round have arrived, but every round reads only the previous round's
values, so the lockstep order computes the same flows. Every node is on its
own host (`DIFF_TIER_INTER_NODE` between nodes) and has no device time, so
the load dimension is host time and the receiver check never refuses.

## Node graph by spatial hashing

`graph=hash` (`lbsim_nbr.C`) builds the node graph of `diffusion-mp` in
per-node form: a node knows its own objects and what messages bring it. Keys:
`cpn` 1 (cells per node: level L = round(log2(cpn x nodes) / 3), or `level`),
`refine` 8, `rlevels` 2, `homes` scan, `adj` 26, `keep` thresh, `thresh` 0.1,
`top` 6, `reg` xchg.

1. Cells: the cells of octree level L over the bounding box (an allreduce).
   Each node computes the cells its objects occupy, with a count per cell.
2. Homes: a cell's home is given by its Hilbert key; homes are key ranges.
   With `homes=scan` each node sends its cells' keys to the owner of their
   uniform key range (key x nodes / 8^L); owners count registrations per
   cell; an exclusive scan over the owners and an allreduce of the total
   place each cell's count, and the home of a cell is the node whose share
   of the total holds the midpoint of the cell's count. Each owner replies
   with the home split of its range; a node or home that needs the home of a
   cell in another owner's range asks that owner once (a lookup). With
   `homes=uniform` the owner is the home and nothing is exchanged.
3. Registration: each node sends (cell, node, count) to the homes of its
   cells. A home that sees more than `refine` occupant nodes in a cell has
   them register in its 8 children instead (a notice, then the children's
   records), at most `rlevels` times (cells, then children). A node entering
   a split cell registers the whole cell first and is told to split.
4. Adjacent cells (`adj` 26: faces, edges and corners; 6: faces), counted
   both ways in one run: (A) each node also registers each record at the
   homes of the adjacent cells it touches; (B) each home sends the records of
   its cells to the homes of the adjacent cells they touch. No message goes
   to a cell's own home.
5. Answers: each home sends each occupant the other nodes in its cells and
   in adjacent cells with a weight, an estimate of shared boundary: for two
   (sub)cells holding a and b objects of two nodes, m = min(a, b), m^(2/3) in
   the same cell, m^(2/3) times the contact area over the smaller face across
   a face, m^(1/3) times the contact length over the smaller side across an
   edge, 1 at a corner. A node sums its answers and keeps the nodes with
   weight at least `thresh` x its largest (`keep=thresh`) or its `top`
   heaviest (`keep=top`); it sends a message to each node it starts or stops
   keeping, and its neighbours are the nodes it keeps plus those that keep it.
6. Later passes of the same LB step send only what changed: records whose
   count changed (from nodes whose objects moved), the adjacent-cell updates
   of those records, answer entries that changed, keep changes.

Every phase ends with a barrier (4 + `rlevels` per pass, column
`g_barriers`). Message sizes: 16 B per record (key, node, count), 24 B per
adjacent registration, 8 B per answer entry or keep, 8 B per cell key, 12 B
per home-split segment. With `diag=1` (default) every pass also compares the
graph with true adjacency (central, not counted, its time left out of
`decide_s`) and stops with exit status 2 if a truly adjacent pair has no
weight, which cannot happen: face partners share a (sub)cell or touch across
a face.

The messages of `diffusion-mp` itself are counted for every graph (`p2p_msgs`,
`p2p_bytes`): with `hash` and `true` each node's centroid and load to each
neighbour every pass (32 B); one value per neighbour per solver iteration and
one more for the flows (8 B); each virtually moved object to its new node
(64 B: id, load, position, its partners' nodes) and its new node to the nodes
holding its face partners (12 B). `p2p_*` adds the discovery messages of mode
B (`reg=adj`: mode A). The `extra` column holds key=value details: solver
iterations, graph degree, precision and recall against true adjacency
(`prec1`, `rec1` in the first pass; `cov1`: share of the true boundary faces
on kept edges), and for `hash` the messages and bytes of both modes in the
first pass and the later passes, the most and the mean per home, splits,
lookups and the discovery CPU time.

## Reports

Per step: max/avg, the bound max(avg, heaviest object)/avg, objects moved
and their bytes, the hop distance of the moves (shortest path from the old
node to the new one in the node graph of the old mapping), the cut (bytes of
comm records across nodes; edges of the object graph without comm), the
centroid spread (mean distance of an object from its node's centroid), the
detached pieces (beyond one per node, and the most on one node), the
surface-to-volume ratio of each node (object-graph edges to other nodes per
object; mean and maximum over the non-empty nodes), the passes, hops and
granularity error of `diffusion-mp` (CSV columns `plan_passes`,
`plan_hops_mean`, `plan_hops_max`, `gran_err`, names kept from before the
rename), and the step time of the cost model

    T = max node load x --unit + (max over nodes of bytes sent + received) / --bw

With `--comm-iters N` each step also reports the period's time with
communication: the maximum over nodes of load x `--unit` plus N times the
bytes of the node's comm records to other nodes over `--comm-bw` (default
`--bw`); N is how many times the recorded volume is sent per LB period (for
`--grid3`, iterations per period).

With `--ratios R,R,...` each step also reports the period's time at those
computation-to-communication ratios. R is the mean node compute over the
mean node communication of the start map on step 1's loads, so the
communication coefficient at R is (total load x `--unit`) / (R x cut bytes
of the start map), in seconds per cross-node byte per period; compute per
period and migration are unchanged. Two forms, over the nodes q with compute
c_q = load x `--unit`, communication m_q = coefficient x the bytes q sends
to other nodes, and k_q objects:

    additive: max_q (c_q + m_q)
    overlap:  max_q (max(c_q, m_q) + (1 - ov_q) min(c_q, m_q)),  ov_q = min(cap, 1 - 1/k_q)

The overlap form is a two-stage pipeline (communication, computation) over
the node's k objects: with equal items it takes max + min / k. The cap
(`--overlap-caps`, default 0.9; several give several columns) stands for
what does not overlap: message handling on the CPU and ghosts of several
objects that arrive together. The CSV columns `ratio_t` (this step's loads)
and `ratio_t_next` (the next step's loads, the time the application would
see) hold `a<R>=<s>` and `o<R>c<cap>=<s>` entries; migration time is
`t_mig`.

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
`diffusion-mp` counts its allreduces (CG dot products among them) and the all-gather of
the node centroids in every pass; `chunk_hop_*` is how many chunks along the
curve the objects `sfcinc` moves travel.

## Adding a strategy

Derive from `SimStrategy` (`lbsim_model.h`): `decide()` gets the model, this
step's loads and the current mapping, and returns the new mapping, a one-line
note and, in `info`, any statistics of its own. Add its name to
`makeStrategy` in `lbsim.C`.

## Credits

Kavitha Chandrasekar, Maya Taylor, Advait Tahilyani, Sowmya and Aditya
Bhosale contributed to the development of this simulator and of
DiffusionLB. DiffusionLB is described in M. Taylor, K. Chandrasekar and
L. V. Kale, "Communication-Aware Diffusion Load Balancing for Persistently
Interacting Objects", PDSEC 2026 (IEEE IPDPS workshops), arXiv:2603.23329.
