# DiffusionLB: diffusion between processes, placement within them

DiffusionLB is a distributed balancer (a `DistBaseLB`). It balances processes
against their neighbour processes by diffusion, then places the objects of
each process on the PEs of that process. This chapter describes the version
on `recharm`; "History and credits" at the end says where it comes from. The
manual's list of balancers says what an application sees and which options
exist.

Files, all in `src/ck-ldb/`:

| file | what it holds |
|---|---|
| `DiffusionLB.h`, `DiffusionLB.ci`, `DiffusionLB.C` | the chare: statistics, the load dimension and the graph, the rounds, the two placement phases, the orders |
| `DiffusionLBMsg.h` | the token and placement records the roots exchange |
| `DiffusionGraph.h` | the neighbour graph: ring, then edges by communication volume |
| `DiffusionFlow.h` | the decision of a round: one process's flows to its neighbours |
| `DiffusionMetric.h`, `DiffusionMetric.C` | object selection: which object goes to which neighbour next |
| `DiffusionSelect.h` | the selection loop over the metric |
| `DiffusionWithin.h` | the placement of a process's objects on its PEs |
| `DiffusionCostModel.h`, `DiffusionCostModel.C` | the transfer-cost table (`+LBCostConfig`), shared with MetisLB |
| `LBLoadDim.h` | which load dimension binds (host time or device time) |

## The unit is the process

On reconverse a Charm node is a process, and every process has the same
number of PEs. DiffusionLB works with processes: `CkNumNodes()` of them,
process `CkNodeOf(pe)` for a PE, and the process's first PE,
`CkNodeFirst(node)`, as its root. The root holds the process's statistics and
does all of the process's work in the strategy; the other PEs send their
statistics to it and later carry out the moves it orders.

The two levels are kept apart because they differ in cost and in what they
can balance. A move between processes packs the object and sends it over the
network or IPC, and only it changes a process's share of a device. A move
between the PEs of one process is a local copy and changes only host time.
So the diffusion decides how much load each process gives each neighbour,
and the selection decides which objects carry it; only after every process
knows its new set of objects does each process place them on its PEs.

## A step

All messages of the strategy are expedited. PE 0 counts the reports of the
roots at two points, once per step and once per round, and answers each
root; everything else goes between neighbour roots, or from a root to the PEs
of its process.

1. **Statistics.** On every PE `DistBaseLB` calls `Strategy`. On PE 0 it
   aborts if any PE is marked unavailable (cell M88). Every PE sends its
   object records, its communication records (with one process, none) and its
   bit for resuming the step on every PE together (`LBManager::stepSyncBit`)
   to its root (`ReceiveStats`). The root orders them by PE, ORs the bits,
   counts the bytes its objects sent to each process (`countCommToProcs`) and
   resets its state for the step.
2. **Load dimension and graph.** Each root reports its process's host and
   device totals and its bit to PE 0 (`loadDimReport`); at the first step
   it adds its neighbour candidates, the `+LBDiffusionNumNbors` processes its
   objects sent the most bytes to (`diffusionGraphCandidates`). PE 0 adds the
   totals into an `LBCriticality` (one device per process), chooses the
   dimension with `lbResolveDeviceDim`, ORs the bits, at the first step
   builds the graph (`diffusionBuildGraph`), and sends every root the
   dimension, the mean process load in it, the bit and, at the first step, its
   neighbours (`loadDimVerdict`). Each root prices its objects in that
   dimension (`DiffusionObj`) and keeps its neighbours for the rest of the
   run (`graphCached`).
3. **Rounds** (`pseudoRounds`, SDAG). In each round every root sends its
   notional load to each neighbour (`ReceiveLoadInfo`, with its host time per
   PE, device time, PE count and object count), computes the round's flows
   (`diffusionRoundFlows`), sends each neighbour its flow (`PseudoLoad`) and
   adds the flows it receives. It then reports how much its notional load
   changed, as a share of the larger of its load and the mean process load,
   and its notional load over the mean process load, to PE 0
   (`pseudoMetricContribute`), which returns the largest of each to every
   root (`pseudoVerdict`). The rounds stop when every process is within the
   floor (at most the mean times one plus `+LBDiffusionMinImbalance`), when no
   notional load changed by more than 0.1% in the round, or after 40 rounds.
   Messages carry the round number as their SDAG reference, so a neighbour
   one round ahead is buffered.
4. **Across processes** (`acrossProcess`). The root builds the communication
   graph of its objects (`DiffusionCommGraph`: traffic with objects of its own
   process, and with each neighbour's), runs the selection
   (`diffusionSelectMoves` over a `MetricComm`), and sends each neighbour one
   `ReceiveTokens` message with the objects it hands over, empty or not.
5. **Within the process** (`withinProcess`), once the root has sent its tokens
   and received one message from each neighbour. It places the objects that
   stay and the ones that arrived (`diffusionWithinAllocate`), and sends each
   neighbour one `ReceivePlacements` message: the PE each of that
   neighbour's objects goes to.
6. **Orders** (`maybeSendOrders`), once the root has placed its objects and
   received one placement message from each neighbour. Each PE of the process
   gets one `ReceiveOrders` message: the moves of its objects, decided by its
   own root or, for an object that leaves, by the neighbour that took it; the
   number of objects that arrive on it; and the step's bit, which it sets
   (`setStepSyncResume`) before it passes the moves to
   `DistBaseLB::ProcessMigrationDecision`. That ends the step on the move
   ledger (`+LBSyncResume`, `+LBAsync`, or the bit) or on the arrival count.
   A move whose object is gone before it is made is counted at its
   destination through `MissMigrate` (sent by `ProcessMigrationDecision`), and
   one whose object goes after it was ordered through `BaseLB::MoveDropped`.
   The next balancer of a `+balancer` list takes over in
   `DistBaseLB::ResumeClients`, once the step's arrivals have landed.

Why nothing in this needs an acknowledgement or a barrier of its own:

- Every root sends exactly one token message and one placement message to
  each neighbour in a step, so completion is a count of messages; the graph
  is symmetric because PE 0 builds it whole (step 2).
- Nothing of a step reaches a root before its statistics are complete: a
  neighbour's tokens follow the neighbour's rounds, which need this root's
  loads, and its placements follow this root's tokens. The root resets its
  step state when its statistics are complete.
- An object's destination is decided once, by the root of the process it ends
  up in, so each PE's moves and its arrival count are all in the one orders
  message its root sends it.
- With one process there are no neighbours: the root goes from step 2 to
  step 5.

## The decisions

The decision functions take their inputs as arguments and make no runtime
calls, so that a simulator can link them (the plan is that `lbsim`,
`tests/charm++/load_balancing/lbsim` on branch `lbsim-sim`, calls them instead
of keeping copies). The chare gathers the inputs and carries out the result.

**The graph** (`diffusionBuildGraph`, `diffusionGraphCandidates`,
`DiffusionGraph.h`). First the ring: each process and the next one. A
process's candidates are up to `+LBDiffusionNumNbors` processes other than
itself and its ring neighbours: those its objects sent the most bytes to,
then, among equal bytes (none sent, typically), the farthest around the ring,
so that two processes that sent each other nothing list each other. The
candidate edges are added, each when both ends have fewer than
`+LBDiffusionNumNbors` neighbours, by decreasing bytes (an edge both ends
listed counts both directions' bytes, one that one end listed that end's),
then the edges both ends listed first, then the farthest around the ring,
then by process id. The ring's edges count toward the number: with 2 or less
the graph is the ring.

**A round** (`diffusionRoundFlows`, `DiffusionFlow.h`). The rounds are
first-order diffusion of a virtual load (Cybenko 1989; Hu and Blake 1999,
under "History and credits"); objects move only after them. A process above
the job-wide target, the mean process load times one plus
`+LBDiffusionMinImbalance`, sends each neighbour lighter than it the
difference times 1 / (neighbours + 1); a process at or below the target sends
nothing. The target decides when a process stops, not which neighbours
receive, so several neighbouring processes above the target, each within 10%
of the next, still pass load toward the lighter ones. Flow to a neighbour that
sent to this process earlier in the step cancels against that flow in the
plan. A process never plans to send more than it held at the start of the
step, since it can hand over only those objects: the round's flows are scaled
down to what it has not yet planned to send. `+LBDiffusionBeta` adds
second-order momentum (Diekmann, Frommer and Monien). The chare closes a
neighbour to flow (`flowAdjacent`) when the process's objects do not
communicate with it and it holds objects, unless the process communicates
with none of its neighbours, so that a piece of objects does not arrive
detached from the receiver's own objects; and when the neighbour is already
above the step target in the dimension not diffused (`stepTarget`). A closed
neighbour receives nothing however light it is: a process above the target
whose lighter neighbours are all closed keeps its load, and the rounds end
once no notional load changes by more than 0.1%. The weight counts closed
neighbours too.

**Selection** (`MetricComm`, `DiffusionMetric.C`; `diffusionSelectMoves`,
`DiffusionSelect.h`). The loop stays with one neighbour until it takes
nothing more, then moves to the next, until the process has shed its planned
outflow (at most its load), the step cap (`+LBDiffusionMaxMoveFrac` of its
migratable load) is reached, or no neighbour takes anything. For a neighbour,
the first object (the seed) is, when any candidate communicates with that
neighbour, one that does; without a cost table it is chosen among the objects
within half of the heaviest load that fits the neighbour's remaining quota,
by least edge cut (external bytes to the neighbour minus internal bytes).
Later objects for the same neighbour come from the frontier of the piece
sent so far, the partners of its objects, so the piece stays connected. When
the frontier holds no movable object with load, or no object at all, the
piece has ended by structure and the next object may come from anywhere: a
piece of objects that communicate with no other object of the process (or
only through groups, reductions or broadcasts, which the statistics do not
record between objects), or of a small group used up whole, is followed by
another. With a cost table (`+LBCostConfig`) the score is the load shed,
capped at what is still owed (`DiffusionCostModel::loadBenefit`), minus the
migration cost divided by the placement lifetime and the change in
communication time (`DiffusionCostModel::commDelta`, at the tier between the
two processes), and a move that does not pay is not made. Each neighbour may
also take only as much of the dimension not diffused as keeps it under the
step target (`setReceiverCapacity`).

**Within a process** (`diffusionWithinAllocate`, `DiffusionWithin.h`).
Non-migratable objects stay where they are. The migratable ones, staying and
arriving, are taken by decreasing host time: first each one that fits on its
current PE under the cap, the process mean times one plus
`+LBDiffusionWithinTolerance` (default 0.03); then each of the others on the
least loaded PE (fewest objects on a tie, which spreads arriving objects with
no measured load). A process whose PEs are all under the cap moves nothing
inside itself, and the largest PE load is at most the larger of the cap and
the mean plus the heaviest object. When every load is zero (no
instrumentation, no loads set), the cap is zero, every object stays, and
nothing moves; DiffusionLB does not count objects as units as the greedy
CentralLB balancers do. Host time is the
measure because the PEs of a process share its devices: a move inside a
process does not change device time.

The cap has its own tolerance, separate from the threshold between processes
(`+LBDiffusionMinImbalance`, default 0.10), because the two multiply. The
rounds leave a process up to about 1.1 times the mean process load, and a cap
of 1.1 times the process's mean then leaves a PE up to 1.1 times that again.
Later steps do not correct it: every process is within the floor and every PE
under the cap. With both at 0.10, a 2D particle
benchmark on Frontier (4 PEs per process, 512-2048 PEs) stayed at a per-PE
busy max/avg of 1.21-1.27 after each injection of load. A move inside a
process is a local copy, so the tighter default costs little.

## Load dimension

The rounds and the selection use one dimension, the same in every process for
the step: device time when it binds the step, else host time (`LBLoadDim.h`;
`+LBDiffusionGpuDim` and `+LBDiffusionHostDim` force one). A build without a
GPU always diffuses host time. Object loads come from
`LBDatabase::GetObjData`, through `DistBaseLB::AssembleStats`.

## What this version leaves out

- Object positions (`setObjPosition`) and the centroid metric
  (`+LBDiffusionCentroid`), with the interval rules for one-dimensional keys:
  they need a position in `LDObjData`, its migration and a dump format change.
- GPU paths: device memory headroom in the rounds and the selection, several
  devices per process, device time as the measure inside a process.
- The hand-off of a step to a scratch remap (`+LBDiffusionRemapAbove`), the
  step-time mode that diffuses both dimensions at once, the JSON dump, the
  neighbour handshake (replaced by the graph PE 0 builds), and the switches
  `+LBnoMST`, `CHARM_DIFFUSION_NODE_SIZE`, `CHARM_DIFFUSION_GROW_ANY` and
  `CHARM_LB_RAWLOAD` of the development branch.
- PE availability (`set_avail_vector`): refused (M88). Under manual load
  balancing every PE must call `CkStartLB`, as for DistributedLB: a
  `DistBaseLB` balancer starts the step on the calling PE only (M89,
  rule-unchecked; issue #4561).

## History and credits

DiffusionLB was designed and developed by Kavitha Chandrasekar and Monika G.
(from 2018), Maya Taylor (2025-26), Advait Tahilyani and Aditya Bhosale
(2026), with Laxmikant Kale. Its published description is M. Taylor, K.
Chandrasekar and L. V. Kale, "Communication-Aware Diffusion Load Balancing for
Persistently Interacting Objects", PDSEC 2026 (IEEE IPDPS workshops),
arXiv:2603.23329. This version is the one on Aditya Bhosale's `lb-strategies`
branch, ported to recharm in 2026 with the process as the unit and the
placement within a process as a separate step.

Related work: F. C. H. Lin and R. M. Keller, the gradient model (IEEE TSE
13(1), 1987); W. Shu and L. V. Kale, ACWN in the Chare Kernel (1989);
V. A. Saletore, neighborhood averaging (DMCC5, 1990); G. Cybenko (J. Parallel
Distrib. Comput. 7(2), 1989); Y. F. Hu and R. J. Blake (Parallel Computing
25(4), 1999); M. Lieber, K. Gößner and W. E. Nagel, "The Potential of
Diffusive Load Balancing at Large Scale" (EuroMPI 2016).

## Tests

`tests/charm++/load_balancing/lbsweep` (Makefile rows for DiffusionLB in 1 and
2 processes; in the 2-process run also 3, 4 and 6 processes) checks the
balance after each step, the move ledger, objects with no communication
(`-ghosts 0`) or in pairs only (`-ghosts 2`), a cost table that pays, one
whose migration and one whose communication refuse every move between
processes (`-inprocess 1`), processes already even against each other where
only moves inside a process may happen and none after the first step (`-map
process -inprocess 1 -maxmig 0`), processes even against each other whose
first two PEs are 8% above and below the mean (`-map spread -skew 2`: the
default within-process tolerance evens them, 0.10 leaves them), the default
ring with four processes, six processes of one PE in which the heaviest is
above the target and every process within 10% of its neighbours (it must
send, `-blockweights`), the graph (three neighbours each in four processes;
symmetric, two to four each, in six, checked by `nbors.awk`), chains that
start with DiffusionLB (with `+LBSyncResume`, and with `+LBLoop` back to it),
manual load balancing with `CkStartLB` on every PE (`-manual 2`), and the
refusal of an unavailable PE.
`tests/charm++/load_balancing/async_arrival` runs DiffusionLB under
`+LBSyncResume`, `+LBAsync`, asynchronous arrivals, elements destroyed or
moved elsewhere with a move still to be made, and `+MetaLB`.
`tests/charm++/persistent` (`region_migrate owner_sync -anylb`) moves owners
of regions with outside origins without `+LBSyncResume`, which needs the sync
bit.
