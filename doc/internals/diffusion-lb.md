# DiffusionLB: diffusion between processes, placement within them

DiffusionLB is experimental in 9.0: its options, defaults and choice of
neighbours may change. It is a distributed balancer (a `DistBaseLB`). It balances processes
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
| `DiffusionGraph.h` | the neighbour graph: edges by communication volume, then the edges that connect it |
| `DiffusionFlow.h` | the decision of a round: one process's flows to its neighbours |
| `DiffusionMetric.h`, `DiffusionMetric.C` | object selection: which object goes to which neighbour next |
| `DiffusionSelect.h` | the selection loop over the metric |
| `DiffusionWithin.h` | the placement of a process's objects on its PEs |
| `DiffusionPasses.h` | the verdict after each pass: whether the step stops, and whether the pass is undone |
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

All messages of the strategy are expedited. The roots combine values
over a binary tree of the processes, once per step, once per round and
(with more than one pass) once per pass:
process k's root is the parent of the roots of processes 2k+1 and 2k+2, a
root sends its parent the combination of its own values and its children's,
and PE 0, the root of process 0, sends the result back down the same tree.
At the first step only, every root also sends its neighbour candidates to PE
0, which builds the graph and sends each root its neighbours. Everything else
goes between neighbour roots, or from a root to the PEs of its process.

1. **Statistics.** On every PE `DistBaseLB` calls `Strategy`. On PE 0 it
   aborts if any PE is marked unavailable (cell M88). Every PE sends its
   object records, its communication records (with one process, none) and its
   bit for resuming the step on every PE together (`LBManager::stepSyncBit`)
   to its root (`ReceiveStats`). The root orders them by PE, ORs the bits,
   counts the bytes its objects sent to each process (`countCommToProcs`) and
   resets its state for the step.
2. **Load dimension and graph** (`runStep`, SDAG). Each root adds its
   process's host and device totals, its PE count and its bit to those of
   its children in the tree into an `LBCriticality` (one device per
   process; sums and maxima, the bits ORed) and sends them to its parent
   (`stepUp`), with the largest process host total and device total. PE 0
   chooses the dimension with `lbResolveDeviceDim` and sends the dimension,
   the mean process load in it, the bit, the largest process load and
   whether any pass runs down the tree (`stepDown`): none when that load is
   within the floor (`diffusionPassesNeeded`, the test a process applies in
   a round before it sends), and then each root goes to step 5. The step's own counter, `stepNo`, is the reference
   number of both, so a child's report for the next step waits for the next
   step. At the first step each root also sends PE 0 its neighbour
   candidates, the up to `+LBDiffusionNumNbors` processes its objects sent
   the most bytes to (`diffusionGraphCandidates`, `graphCandidates`); PE 0
   builds the graph once it has every root's (`diffusionBuildGraph`) and
   sends each root its neighbours and which of its edges connect the graph
   (`ReceiveGraph`). Each root prices its objects in the chosen dimension
   (`DiffusionObj`, `startRounds`) and keeps its neighbours for the rest of
   the run (`graphCached`).

Steps 3 and 4 form a pass, repeated up to `+LBDiffusionPasses` times on a
plan of the objects that migrates nothing (under "Passes" below).

3. **Rounds** (`pseudoRounds`, SDAG). In each round every root sends its
   notional load to each neighbour (`ReceiveLoadInfo`, with its host time per
   PE, device time, PE count and object count), computes the round's flows
   (`diffusionRoundFlows`), sends each neighbour its flow (`PseudoLoad`) and
   adds the flows it receives. It then computes how much its notional load
   changed, as a share of the larger of its load and the mean process load,
   and its notional load over the mean process load; the largest of each
   over all processes goes up the tree (`roundUp`) and back down to every
   root (`roundDown`). The rounds stop when every process is within the
   floor (at most the mean times one plus `+LBDiffusionMinImbalance`) or when
   no notional load changed by more than 0.1% in the round
   (`diffusionRoundsDone`), or at the round cap (`diffusionRoundCap`, under
   "A round").
   Messages carry the round number as their SDAG reference, so a neighbour
   or a child one round ahead is buffered. Every root takes the same
   decision on the same values, so all stop at the same round. A root sends
   the loads for the next round as soon as the flows of a round are in,
   before the round's change goes up the tree, so when the rounds stop each
   neighbour has already sent its notional load after the last round (the
   reference is the number of rounds run). The root takes those into
   `nborFinalLoad`, for the improvement check of step 4 (under
   "Selection"); `loadNeighbors` keeps the loads from the start of the last
   round, which `stepTarget` reads. The round counter runs on across the
   passes of a step (`roundBase` is its value at the start of a pass), and
   every root sends and takes each reference once from each neighbour, so
   nothing is left for the next pass or step.
4. **Across processes** (`acrossProcess`). The root builds the communication
   graph of its objects (`DiffusionCommGraph`: traffic with objects of its own
   process, and with each neighbour's), concentrates the rounds' quotas
   (`diffusionConcentrateQuotas`), computes the planned loads of the
   improvement check (`diffusionPlannedLoads`), runs the selection
   (`diffusionSelectMoves` over a `MetricComm`), and sends each neighbour one
   `ReceiveTokens` message with the objects it hands over, empty or not, with
   the pass number as its reference. The root takes the neighbours' tokens
   into its plan once it has sent its own (`applyPass`).
5. **Within the process** (`withinProcess`), once the passes have ended (or
   at once, with no pass). It places the objects the plan leaves it, those
   that stay and those that arrived (`diffusionWithinAllocate`), and sends
   each process an arrival started on one `ReceivePlacements` message: the
   PE each of its objects goes to. That process can be several hops away.
6. **Orders** (`maybeSendOrders`), once the root has placed its objects and
   received one placement for each of its objects that left it. Each PE of
   the process gets one `ReceiveOrders` message: the moves of its objects,
   decided by its own root or, for an object that leaves, by the process that
   holds it at the end; the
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

- Every root sends exactly one token message to each neighbour in a pass,
  so the end of a pass is a count of messages; the graph is symmetric
  because PE 0 builds it whole (step 2). A root knows how many of its own
  objects the kept plan has taken from it, and expects one placement for
  each, so the end of a step is a count of placements.
- Nothing of a step reaches a root before its statistics are complete: a
  neighbour's tokens follow the neighbour's rounds, which need this root's
  loads, and a placement follows the passes, which need every root. The root
  resets its step state when its statistics are complete. A placement can
  reach a root before it has ended its own passes; it waits in
  `ordersByRank` until the root has placed its own objects.
- An object's destination is decided once, by the root of the process it ends
  up in, so each PE's moves and its arrival count are all in the one orders
  message its root sends it.
- With one process there are no neighbours: the root goes from step 2 to
  step 5.

## Passes

`+LBDiffusionPasses N` (default 4) repeats steps 3 and 4 up to N times in a
step. They run on a plan: each root holds its own objects that have not left
it (`departing` clear) and the tokens it received in earlier passes
(`received`, `receivedHere`), and nothing migrates until step 6. In pass p
the plan's load is the root's load (`myLoad`, the cap of the rounds'
flows), so a process can hand on more than it held at the start of the
step: an object received in one pass can leave in the next. Load then
crosses a relay process that holds less than must pass through it, which
one pass cannot do. The plan's host and device totals feed `stepTarget`,
the receiver check and `ReceiveLoadInfo`; the bytes each process is sent
(`bytesTo`, for `flowAdjacent`) are counted again from the plan from pass
2 on; the dimension stays the one chosen at `stepDown`.

**Tokens.** With N > 1 a token carries the object's sent records (partner,
bytes, messages, and the process the sender places the partner on), its
migration cost, and its PE at the start of the step (`donorPe`), which a
relay keeps. A root rebuilds the communication graph of its plan each pass
(`acrossProcess`): its own objects' records in the order of the statistics,
then those the received objects carry; a partner in the plan is internal,
and a partner elsewhere is counted at the process the root knows for it
(`knownProc`: where the plan moved it, if this root moved it or received
it; else the statistics' `lastKnown`). Moves between third processes are
not seen, which affects only the choice of objects. The plan is ordered by
own objects, then received ones by neighbour and by position in the token
message, so the plan's order and its sums do not depend on the order in
which tokens arrive. The rounds still add the flows a root receives in a
round in the order they arrive (`PseudoLoad`), as with one pass, so a
notional load can differ in its last bit from run to run. With N = 1 the
tokens carry no records.

**The verdict.** After each pass every root reports its plan's load, the
bytes of the records it holds (those whose sender is in its plan) and of
those whose receiver is in its plan too, and the objects it handed on. The
reports go up the tree (`passUp`), each root adding its own, then child
2k+1's, then child 2k+2's, and the totals come back down (`passDown`).
The cut is the held bytes less the internal bytes: exact, since every
record is held by one root and byte counts add exactly in doubles. PE 0
checks that the plan holds the step's load and the same record bytes after
every pass. Every root then applies `diffusionPassVerdict`
(`DiffusionPasses.h`) to the plan before the pass and after it:

1. no object moved: stop;
2. from pass 2, the largest process load fell by less than 0.1%
   (`diffusionPassMinGain`): stop, undo the pass;
3. the largest load is at or below the target (the floor): stop, keeping
   the pass whatever it did to the cut;
4. from pass 2, the cut rose and the largest load fell by less than 0.5%
   (`diffusionPassCutGain`): stop, undo the pass;
5. the pass was the N-th: stop.

Undoing a pass is local: each root reverses its log of the pass (tokens
sent and received), and both ends of every token logged it; the root then
checks that its plan is the one it held at the start of the pass, and
aborts if not. The passes
kept lower the largest load each time, so the step keeps the last pass or
the one before it; pass 1 is never undone, so N = 1 gives the decisions of
one pass and N > 1 never ends a step with a larger process load than
N = 1. A pattern whose largest load rises for one pass and falls lower in
the next stops at the pass before the rise. With N = 1 no verdict is
reduced.

**Placements.** After the verdict each root places the objects of the kept
plan on its PEs (step 5): its own objects that stay (with their PE, so an
object that left and came back is a staying object) and the arrivals. The
placement of an arrival goes to the root of the process it started on,
which may be several hops away; a root expects one placement for each own
object the kept plan has taken from it (`placementsExpected`), counts them
per object (`placedCount`), and aborts on a placement for an object it does
not hold on the PE the placement names, on a count other than one, and on
a placement after it has sent its orders. Each object migrates once, from
its PE at the start of the step to its final PE.

An object can appear in the statistics of two PEs of one process, when it
migrated between them while the PEs took their statistics (each at its own
barrier). Placements and returns are found by key, so the root keeps only
the later entry selectable; the earlier one stays on its PE and in the
sums, as with one pass.

**`+LBDiffusionMaxMoveFrac`** caps the load of a root's own objects that
leave it in the step (`capped` in `diffusionSelectMoves`); an object
received in an earlier pass and handed on counts at its origin. The
selection checks the cap before each object, so it stops once the cap is
reached (the object that reaches it goes). From pass 2 the cap left is the
cap less the own load away, less a tolerance of 1e-9 of the cap, so that a
remainder that rounding leaves above its true value (the product and the
difference may be fused) lets no further object go. Once the cap is spent,
the root's own objects stay and received ones may still leave. With the
cap, one pass can leave a process at its start load (it
hands on its share and receives as much); the next pass continues from
there, since pass 1 is not judged against the start.

**Cost.** A pass costs its rounds (up to `diffusionRoundCap`), one load
exchange after them, one token message per edge in each direction, and one
tree reduction; tokens carry about 250 bytes per object with 6 partners.
A step that is within the target at the start runs no pass and no round;
one that one pass balances adds one reduction to the single-pass cost.

## The decisions

The decision functions take their inputs as arguments and make no runtime
calls, so that a simulator can link them (the plan is that `lbsim`,
`tests/charm++/load_balancing/lbsim` on branch `lbsim-sim`, calls them instead
of keeping copies). The chare gathers the inputs and carries out the result.

**The graph** (`diffusionBuildGraph`, `diffusionGraphCandidates`,
`DiffusionGraph.h`). A process's candidates are up to `+LBDiffusionNumNbors`
processes its objects sent bytes to, the most bytes first, then the lower
id; a process that sent nothing has none. The candidate edges are added,
each when both ends have fewer than `+LBDiffusionNumNbors` neighbours, by
decreasing bytes (an edge both ends listed counts both directions' bytes,
one that one end listed that end's), then the edges both ends listed first,
then by process id.

A process with no candidates (its objects sent nothing to another process,
or it held no objects at the first step) is then linked, in id order, to
p + 1, p - 1, p + 2, p - 2, ... around the ring of process ids, each edge
added when both ends have fewer than `+LBDiffusionNumNbors` neighbours,
until it has that many. Without these edges such processes would hang off
the rest on a path and load would reach them one or two processes further
each step: on lbsweep's packed start, which leaves half the processes empty,
eight processes of one PE ended step 0 at a max/avg of 3.108 against a bound
of 1.477 with the path, and reach the bound with these edges.

The edges so far can still leave the processes in several components: two
groups of processes whose objects send each other nothing (Barnes-Hut with
a strong density variation, a multi-physics code whose modules sit on
disjoint processes), or a process with no candidates whose neighbours around
it had no room. PE 0 then connects the graph with as many edges as there are
components less one, whatever the degrees: union-find over the edges chosen
so far, then the candidate edges not yet added, by decreasing bytes, each one
whose ends are in different components; then, for the components with no
bytes between them, the edge from p to p + 1 for each p whose component
differs from that of p + 1.

The edges of a process with no candidates and the connecting edges are
marked (`nborBridge` on each root), and `flowAdjacent` never closes them:
without the mark it would close every one whose ends exchange nothing, and
load could not leave a group. Building the graph is near-linear in the
candidate edges (at most k P) on PE 0, once per run. The graph is
symmetric, since PE 0 adds each edge to both ends, and it is built once,
from the first step's communication.

The default is 6. In lbsim, on 19 cases (stencils on 64 to 4,096 processes
under drift and AMR events, static half and gradient loads, Barnes-Hut
traces), k = 6 had the smallest worst-case loss in lagged max/avg against
the best of k = 4, 6 and 8 (0.012 at a 1% floor), and its neighbours carried
75-89% of a process's boundary bytes on the stencils, while the ring left a
METIS map of the stencils unbalanced (report DIFFUSION-K-SWEEP-2026-12-19,
sections 8.4 and 9; the numbers are in #4566). On Frontier (particles2d,
512-2,048 PEs, #4566 at b216af4be on the ring), DiffusionLB kept the process
cut flat but left a per-PE busy max/avg of 1.52-2.04 at 2,048 PEs and
iterations 8-15% longer than DistributedLB's (both on the earlier graph with
the ring). A neighbour costs one load message and one flow message per round
in each direction.

**A round** (`diffusionRoundFlows`, `DiffusionFlow.h`). The rounds are
first-order diffusion of a virtual load (Cybenko 1989; Hu and Blake 1999,
under "History and credits"); objects move only after them. A process above
the job-wide target, the mean process load times one plus
`+LBDiffusionMinImbalance`, sends each neighbour lighter than it the
difference times 1 / (open neighbours + 1), counting the neighbours open to
flow (below); a process at or below the target sends nothing. The target
decides when a process stops, not which neighbours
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
detached from the receiver's own objects (an edge added to connect the
graph is never closed this way); and when the neighbour is already
above the step target in the dimension not diffused (`stepTarget`). A closed
neighbour receives nothing however light it is: a process above the target
whose lighter neighbours are all closed keeps its load, and the rounds end
once no notional load changes by more than 0.1%. A closed neighbour does not
count in the weight, so it does not reduce the share of the open ones.

The rounds of a pass stop at the cap `diffusionRoundCap(P)` on P processes: 40, or
10 x ceil(log2 P) above that (60 at 64 processes, 90 at 512, 120 at 4,096),
never more than `diffusionRoundBudget()`, 200. First-order diffusion moves a
difference about one hop per round, and in lbsim the rounds a step needed
before the stop test fired grew like the square of the graph's diameter (0.4
to 0.8 times it on average; 52 on 512 processes, about 300 on 4,096, at k =
6), so a fixed cap of 40 cut the rounds short from 512 processes up. The
logarithm needs only the process count, which every root has; a cap from the
diameter followed the need more closely in lbsim but would need PE 0 to
compute the diameter and send it with the graph.

Messages per round, on P processes with E edges: 4E between neighbours (a
load and a flow each way on each edge) and 2(P - 1) over the tree, where
earlier versions sent 2P through PE 0 (one report from every root, one
verdict to every root). A root handles at most 6 tree messages per round
(two from its children and one from its parent, three sent), PE 0 at most 4,
against 2P on PE 0 before: 8,192 per round at 4,096 processes. The tree adds
2 ceil(log2 P) hops of latency to each round (24 at 4,096 processes) instead
of 2. Per step the totals take another 2(P - 1) tree messages; per pass the
loads after the last round another 2E between neighbours, the tokens 2E, and
(with more than one pass) the verdict 2(P - 1) over the tree; the placements
are one message per pair of a final holder and an origin with objects
between them. A step within the target at the start sends none of these
after the totals. The first step's candidates and graph are P messages to
and P from PE 0, once per run.

**Quotas** (`diffusionConcentrateQuotas`, `DiffusionSelect.h`). The rounds'
flows to each neighbour, summed over the pass, are the selection's quotas.
Before the selection, a quota below one mean object load of the process
(`diffusionMinQuotaObjects()` objects) is dropped and its load added to the
quotas that reach it, in proportion to their size; when none reaches it, the
largest quota takes the whole outflow. The total outflow is kept. The rounds
send to every lighter open neighbour, so many quotas are smaller than any
object: in lbsim (64 processes, k = 6, 1% floor) 68 of the 121 (process,
neighbour) quotas of a step were below one mean object, and the same objects
went to 2.7 times as many receivers as under an earlier rule that sent only
to neighbours below the local mean by more than the floor (194 detached
pieces against its 26); with the quotas concentrated, 6 of 57 quotas were
below one object and 35 pieces were detached. Over the 19 cases at k = 6 and
a 1% floor, the rule with the open-neighbour weight, the round cap and the
concentrated quotas left the lagged max/avg equal to that of the earlier
rule on average, with 2% more detached pieces and a 1% larger cut; without
the quotas concentrated it had 34% more pieces. The cost is on coarse
objects whose loads change from one period to the next: on Barnes-Hut at 512
PEs (about 20 pieces per PE) the lagged max/avg was 0.02-0.05 higher at a 1%
floor.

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

An object goes to a neighbour only if the neighbour's planned load with it
stays below this process's planned load before the object leaves (the
improvement check, in `MetricComm`): a move that cannot lower the larger of
the two planned loads is not made, so objects do not go back and forth
between two processes from one step to the next. The quota alone does not prevent such a
move. Concentration can give one neighbour more than the rounds sent it, and
an object that fits the quota can then leave a neighbour that was only a
little lighter above the sender; SpECTRE on 16 processes of 8 PEs moved
groups of 2-4 elements whose receiver ended at the sender's former load.

The two loads are those the rounds plan (`diffusionPlannedLoads`,
`DiffusionMetric.h`, a required argument of `MetricComm`):

- this process's: its load at the start of the pass plus the net flow from
  each neighbour that sends to it, less what the selection has given away
  so far, to any neighbour;
- the neighbour's: its notional load after the last round less this
  process's net planned flow to it (`toSendLoad`), plus what the selection
  has given it so far. That is the neighbour's plan with every other process,
  without this one.

The inflow counts because a process in the middle of a chain passes on its
own objects in place of the ones it receives: on four processes in a path
(lbsweep, `+LBDiffusionNumNbors 1`) process 1 receives from process 0 and
hands its own objects to process 2, and measured against its load at the
start alone it could hand over only half of them. The neighbour's notional
load after the last round needs the load exchange after the last round (step
3): a process does not know its neighbour's last-round flows to and from
third processes, and the load the neighbour sent at the start of the last
round leaves them out.
That load less this process's planned flow before the last round would also
count the neighbour's last-round flow back to this process as load the
neighbour still holds. On a valley, process 0 at 4.5 between processes 1 and
2 at 12 that talk only to it, round 0 brings process 0 to 12 and the last
round sends 1.25 back to each side: with the quota at 2.5, that formula lets
one object of 1 go instead of two, and step 0 ends at 1.158 of the bound
instead of 1.053 (lbsweep's valley row). In a model of the rounds and the
selection over 4,000 random graphs of 3-6 processes, that formula was worse
than no check at step 0 in 106 of them (objects of load 1) and 49 (mixed
sizes); the final planned load, in 0 and 1.

In each pass of the selection the largest load a candidate may have is the
smaller of the neighbour's remaining quota and the room, the difference of
the two planned loads less a margin of 1e-9 of this process's load. The
margin refuses a tie: the loads are sums accumulated in message arrival
order, so without it a move that leaves the receiver exactly at the sender's
load could be made or not depending on rounding (a room of 8 - (8.2 - 1.2) =
1.0000000000000009 for an object of 1). `+LBDebug 2` prints, per process,
its planned load and its neighbours' without its flow, and after the
selection the objects that stay although they fit a neighbour's remaining
quota, because they exceed its room.

The check compares planned loads, not the loads that result. It can refuse a
move that would lower the larger of the two actual loads when another sender
to the same neighbour delivers less than its plan (objects are coarser than
the flows), and a move it allows can leave the actual receiver above the
actual sender. lbsweep's second valley row shows the first case: process 2
plans 47.68 for process 0 and delivers 45, so process 1 sees process 0 at
62.68 without its own flow and keeps an object that would have left process
0 at 86.25 and itself at 78.75, below its 87.5.

**Within a process** (`diffusionWithinAllocate`, `DiffusionWithin.h`).
Non-migratable objects stay where they are. The migratable ones, staying and
arriving, are taken by decreasing host time: first each one that fits on its
current PE under the cap, the process mean times one plus
`+LBDiffusionWithinTolerance` (default 0.03); then each of the others on the
least loaded PE, or on its own PE when that PE is among the least loaded. On a
tie in load the PE with fewer objects placed on it or still to be placed
there wins: that spreads arriving objects with no measured load, and keeps an
arriving object off the PE of an object that would stay. A process whose PEs
are all under the cap moves nothing inside itself, and the largest PE load is
at most the larger of the cap and the mean plus the heaviest object (a PE
among the least loaded is at most the mean).

So an object that does not fit on its PE moves only when the move lowers the
larger of the two PEs' loads: when the destination, before the object, is
lighter than the object's own PE. Without this rule, with one object per PE or
fewer, the cap is below the load of an object (or of the heavier ones), none
fits, and each went to the least loaded PE in the order of decreasing load:
the heaviest to the lowest-numbered empty PE. Any change in the measured
loads then permuted the objects although no placement was better. SpECTRE on
Anvil, with 48 or 64 elements on 8 or 16 processes of 8 PEs, moved 18 to 43
elements inside their processes at every step; on lbsweep's rows for this
case (under "Tests") nothing moves after the first step.

The rule covers PEs that hold one object or fewer. With more objects per PE
than that, the cap and the order by measured load still decide, and moves
that follow noise in the measured loads remain: an object that fits nowhere
under the cap goes to a PE that its measured load makes the lightest, and a
small change in the loads changes which one. On lbsweep with 15 or 23
elements of equal load in one process of 8 PEs, reported 5% high on every
fourth PE (`-noise 0.05`), several elements still move at every step, with
this rule and without it (7 per step in the runs measured).

When every load is zero (no instrumentation, no loads set), the cap is zero,
every object stays, and nothing moves; DiffusionLB does not count objects as
units as the greedy CentralLB balancers do. Host time is the measure because
the PEs of a process share its devices: a move inside a process does not
change device time.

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
2 processes; in the 2-process run also 3, 4, 6 and 8 processes) checks the
balance after each step, the move ledger, objects with no communication
(`-ghosts 0`) or in pairs only (`-ghosts 2`), a cost table that pays, one
whose migration and one whose communication refuse every move between
processes (`-inprocess 1`), processes already even against each other where
only moves inside a process may happen and none after the first step (`-map
process -inprocess 1 -maxmig 0`), processes even against each other whose
first two PEs are 8% above and below the mean (`-map spread -skew 2`: the
default within-process tolerance evens them, 0.10 leaves them), fewer
elements than PEs with uniform loads that every fourth PE reports 5% high
(`-n 7 -noise 0.05`, in one process of 8 PEs and in two of 4) and one element
per PE with loads that change at every step (`-n 8 -profile ramp`, in one
process), where nothing may move after the first step, the placement within
a process on fixed inputs (`-withincheck 1`), four
processes with `+LBDiffusionNumNbors 1` whose last two are reached only
through added edges (a path), two groups of processes with no bytes between them and
all the load in one (`-clusters 2`: load must cross the added edge in step
0; it fails if `flowAdjacent` closes that edge), six processes of one PE on
a ring of communication in which the heaviest is above the target and every
process within 10% of its neighbours (it must send, `-blockweights`), the
graph (two neighbours each on a ring of communication with
`+LBDiffusionNumNbors 3` in four processes; four each in six processes with
`+LBDiffusionNumNbors 4`, and four to six, at least one with six, in eight
at the default, half of them empty at the start; checked by `nbors.awk`),
the graph builder on fixed inputs (`-graphcheck 1`: two groups with no
bytes between them, processes that send nothing with and without room
around them, a process whose partner has no room left; connected,
symmetric, at most `+LBDiffusionNumNbors` neighbours by communication, the
added edges marked), the selection on fixed inputs (`-selectcheck 1`: the
room shrinks as objects go, a candidate above the room is not chosen, also
when it is on the boundary with the neighbour, exact and rounded ties are
refused, the valley's planned loads and moves, the inflow), two valleys on
three processes of one PE with `+LBDiffusionNumNbors 1` (graph 1-0-2):
weights 0.375/1/1, where step 0 must end at 1.053 of the bound and process 1
must see process 0 planned at 7 element loads without its flow, and weights
0.125/0.875/1.125, where the check must refuse a move in the balancer (6
migrations in step 0, 7 without it) and process 0 must list its neighbours'
planned loads in its own order; in the six-process run with
`+LBDiffusionNumNbors 4`, process 1's selection at step 0 (4 objects out, 3
kept by the check), chains that start with DiffusionLB (with
`+LBSyncResume`, and with `+LBLoop` back to it), manual load balancing with
`CkStartLB` on every PE (`-manual 2`), and the refusal of an unavailable PE.
The rows that quote one-pass results run with `+LBDiffusionPasses 1`. For the
passes: the verdict on fixed sequences (`-passcheck 1`, in the one-process
tier: the target, a worse pass, a pass with no gain, a rise then a fall that
stops at the pass before the rise, the cut rule, a gain with a smaller or an
equal cut, a pass that reaches the target with a larger cut (kept), the cap,
pass 1 not judged against the start, no move, the start rule); eight
processes of one PE on a path whose heavy end must pass on more than its
relay holds (`-blockweights 1/1/1/3/3/3/3/1`), where one pass ends step 0 at
1.275 (the decisions from before the passes), four end it at 1.125 (each
pass's largest load, cut and objects handed on pinned) with objects handed
on in later passes and placed for origins that are not neighbours, the cap
of 2 stops at 1.200, the same path on two PEs per process (`+p16 -map
spread`) ends at 1.200 on the PEs, `+LBDiffusionMaxMoveFrac 0.5` reaches
1.150 (three passes give the same step 0) and 0.4 reaches 1.125 with relays
handing on received objects after their cap is spent, no process handing on
more of its own load than its cap; eight processes from PackedMap, whose
pass 2 is undone and whose step 0 must equal one pass's, PE by PE; the
four-process path whose relay is empty at the start, at the default number
of passes; the valley rows, which stop at the target after pass 1;
processes even against each other, which run no pass; the refusal of
`+LBDiffusionPasses 0`; and on every step lbsweep checks that no element
migrated twice. The other rows run at the default of 4 passes.
`tests/charm++/load_balancing/async_arrival` runs DiffusionLB under
`+LBSyncResume`, `+LBAsync`, asynchronous arrivals, elements destroyed or
moved elsewhere with a move still to be made, and `+MetaLB`.
`tests/charm++/persistent` (`region_migrate owner_sync -anylb`) moves owners
of regions with outside origins without `+LBSyncResume`, which needs the sync
bit.
