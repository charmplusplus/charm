# SFCLB: load balancing along a space-filling curve

SFCLB orders the migratable objects along a space-filling curve and cuts the
order into one contiguous range per process, of equal migratable load, and
then each process's range into one contiguous range per PE. It is a
distributed balancer built on `DistBaseLB`: no PE gathers the objects of the
job. The splitters between processes come from histogram sort with sampling
(V. Harsh, L. Kale and E. Solomonik, "Histogram Sort with Sampling", SPAA 2019,
arXiv:1803.01237), run among one root per process, and no key moves to find
them. The design follows the SFC strategies of the load-balancing simulator
(`tests/charm++/load_balancing/lbsim`, `lbsim_sfc.C` on the `lbsim-sim` branch), whose
from-scratch split with relabelling SFCLB reproduces (section "The simulator").

Files:

| file | what |
|---|---|
| `src/ck-ldb/SFCLB.ci`, `SFCLB.h`, `SFCLB.C` | the balancer: statistics, the collectives over the roots, the histogram rounds, the relabel, the cut within a process, the orders |
| `src/ck-ldb/SFCLBTypes.h` | the records the PEs and roots send: `SfcPoint` (key, manager, id, load), `SfcBound`, `SfcObj`, `SfcToken`, `SfcMove` |
| `src/ck-ldb/SFCKey.h` | curve keys from positions (Hilbert by Skilling's transform, or Morton), plain C++ so that the simulator can share it |
| `src/ck-ldb/LBManager.{h,C}` | the options `+LBSFCSamples`, `+LBSFCTolerance`, `+LBSFCRounds` |

## The decision

**Keys.** Each migratable object gets a 64-bit key from, in this order: its
application key (`CkMigratable::lbSfcKey`), its position
(`CkMigratable::lbPosition`, 3 floats), or its array index when the index has 1
to 3 integer dimensions, taken as a position. The key and the position are the
two well-known slots of the LB user data record ([lb-measurement.md](lb-measurement.md)):
SFCLB claims both on every PE in both of its constructors (`claimSfcSlots`;
each claim is idempotent per PE, since the record layout is a Ckpv), so a
restart, which builds the group through the migration constructor, claims them
again. The runtime calls the two hooks when `DistBaseLB::AssembleStats` reads
the PE's statistics (`GetObjData`, with `myStats.userData` as the records'
buffer), and `SFCLB::Strategy` reads them from `myStats` with
`LDObjData::getSfcKey` and `getPosition` (`sfcSourceOf`). Only for an object
with neither does it look up the object's `CkLocRec` for the array index. An
object that left its PE between the statistics and the strategy (`DistBaseLB`
reads the statistics in `gpuLoadsReady` and runs the strategy from a later
message) is left out of the curve, whatever its source; its `LBObj` is gone or
belongs to another object. SFCLB keeps no copy of the slots of its own. The
accessors read the slot offsets from a Cpv, so the strategy runs on the PE's
own thread; `DistBaseLB` has no helper-thread path (`strategyOffThreadOk` is a
`CentralLB` member). An object with none of the three
aborts the step, on its PE, with a message that names the three. A step in
which some objects give an application key and others a position aborts on
PE 0: the two kinds cannot be ordered on one curve. Positions become keys in
`sfckey::Frame` (`SFCKey.h`): the bounding box of every migratable object's
position (a collective, below), the axes along which the positions vary (3, 2
or 1), one scale for all of them (the largest extent), 2^21 cells per axis with
three axes and 2^31 with one or two, then the Hilbert index of the cell.
Objects are ordered by (key, manager group id, object id), so equal keys are
allowed and are ordered the same way on every PE. Non-migratable objects have
no key: their load is the fixed load of their PE.

**Shares.** One chunk per process with an available PE (the availability
vector of `set_avail_vector`, read on PE 0 at the step), its share the number
of its available PEs; a process with none gets no chunk. Chunk c covers the
load between the targets T_c = W * (shares before c) / (all shares), W the
total migratable load; with every PE available and the same number of PEs per
process the shares are equal. Fixed load is not compensated between
processes: a process with more non-migratable load gets the same migratable
load as the others. Within a process it is: the PEs' ranges are cut for equal
total load (below).

**Splitters.** An object belongs to the chunk that holds the midpoint of its
load interval along the order: with P the load before it and l its own,
chunk c when T_c <= P + l/2 < T_{c+1}. This is the simulator's rule, and it
keeps every chunk within half an object's load of its target at each end, so
the most loaded chunk is at most the mean plus the heaviest object. A
boundary is stored as a probe point and a side (`SfcBound`: just before the
point, or just after it).

**Relabel.** The chunks are numbered along the curve. PE 0 gives each chunk to
a process greedily, heaviest overlap first: the overlap of process p and
chunk c is the number of p's objects in c (the order of `lbsimRelabel` and
of MetisLB's `relabelByWeight`: count descending, then process, then chunk).
A chunk goes only to a process of its own share. A chunk left over keeps its
own process (the c-th process with a share) when that one is free, else takes
the lowest free process of its share, else the lowest free process. With equal
shares any relabel keeps the balance.

**Within a process.** The root of the process that takes a chunk has, after
the tokens below, every object of the chunk. It sorts them and cuts them into
one range per available PE of the process. Each PE r with fixed load f_r gets a
share max(0, L - f_r), the level L chosen so that the shares add up to the
chunk's load (filling up to a common level); the ranges follow the PEs in rank
order, and an object goes to the range that holds its midpoint. The ranges are
then relabelled to the PEs as at the process level, by the overlap with the
objects the process already holds; two PEs exchange ranges only when their
shares are equal to a relative 1e-6 (`kSameShare`), so a PE with fixed load
keeps the range cut for it.

**All loads zero.** When W is 0, every migratable object weighs 1 and every
non-migratable object 1 of its PE's fixed load, so the objects are spread by
count.

## The protocol of a step

A process's root is its first PE (`CkNodeFirst`). The roots form a binary tree
by process number: the parent of process k is process (k - 1)/2, and PE 0 is
the root of the tree. Every message of a step carries the step's number, and
the roots keep a collective's partial results by (step, sequence number),
since a process can be a step ahead of its parent.

1. **Statistics** (`Strategy`, `ReceiveStats`). Every PE sends its root its
   migratable objects (handle, load, key source: key or position) and its
   fixed load and count, with its bit for resuming the step on every PE
   together (`LBManager::stepSyncBit`).
2. **Box** (collective 1). Each root contributes the bounding box of its
   positions, its load and object count, the number of objects of each key
   kind and the sync bit; PE 0 checks the key kinds and adds the availability
   vector (empty when every PE is available). Each root then computes its
   objects' keys, sorts them, and computes the shares and targets.
3. **Histogram rounds** (two collectives per round, at most `+LBSFCRounds`,
   default 4). Skipped when there is one chunk or no object.
   - Probes: each root contributes probe points; PE 0 sorts them, drops
     duplicates and probes it already knows, and sends the new ones down.
   - Histogram: each root contributes, for every new probe, the load and the
     number of its objects before the probe; the sums are the global prefix
     of each probe. PE 0 keeps every probe with its prefix, settles the
     targets it can (below), and sends the state of every target down: settled
     with its boundary, or open with its bracket.
4. **Overlaps** (collective 4). Each root assigns its objects to chunks by
   binary search on the boundaries and contributes (process, chunk, count) for
   each chunk it holds objects of, usually one to three. PE 0 relabels the
   chunks and sends down the process of each chunk and, per process, how many
   token messages it will receive.
5. **Tokens** (root to root). Each root sends the objects whose chunk belongs
   to another process (point, handle, current PE) to that process's root, one
   message per destination. Keys travel only with objects that change process.
6. **Cut** (each root, once its tokens are in). The cut and relabel within the
   process, above; the destination of each object that came as a token goes
   back to its sender's root as a placement, one message per sender.
7. **Orders** (root to PE). Once a root has cut its chunk and has every
   placement for its outgoing tokens, it sends each of its PEs the moves of
   its objects, the number of objects that arrive on it, the sync bit and the
   availability vector. The PE records the vector (`setDecidedAvail`), so that
   `get_avail_vector` in every process returns the vector of the last step,
   sets the step's sync resume when the bit is set, and hands the moves to
   `DistBaseLB::ProcessMigrationDecision`, which ends the step on the move
   ledger (under `+LBSyncResume` or a sync bit) or on the arrival count.

Messages per step, with N processes and P PEs: P statistics messages, 2(N - 1)
per collective (4 + 2 x rounds collectives), one token and one placement message
per pair of processes that exchange objects, and P order messages. `+LBDebug 1`
prints these counts, the rounds, the probes, the largest boundary error and the
decision time on PE 0; `+LBDebug 2` adds one line per process (objects out, in,
moved within the process, PE ranges relabelled).

## Settling a target

PE 0 keeps every probe with its prefix (the load before it) and its rank (the
objects before it). For target T, the bracket is the last probe whose midpoint
P + l/2 is below T and the first probe whose midpoint is not. A target is
settled by the first of:

1. a probe that is the first object of a process's objects (each root
   contributes its first object in round 1, flagged as a boundary probe),
   whose prefix is within the tolerance of T (`+LBSFCTolerance` x the mean
   chunk load, default 0.005): the boundary goes before it. When the objects
   already lie along the curve, these probes are the current boundaries
   between processes, so a step on unchanged loads keeps them and moves
   nothing;
2. an empty bracket (no object between its two probes) or one of zero load:
   the boundary goes before its upper probe, which is the midpoint rule
   exactly;
3. any probe whose prefix, or prefix plus its own load, is within the
   tolerance of T: the boundary goes before, or after, the closest;
4. at the last round, the side of the bracket closer to T.

Boundaries are then made non-decreasing along the curve (one settled within
the tolerance can fall before the previous target's).

**New probes.** Round 1: each root's first object and `+LBSFCSamples` (default
4) objects at its local load quantiles. Later rounds, for each open target:

- when every object of the bracket is on one root (its count of objects in the
  bracket equals the global count, from the ranks of the bracket's probes),
  that root knows each object's global prefix (the bracket's lower prefix plus
  its local sum) and contributes the exact splitter and the object before it;
  the next histogram settles the target by rule 2. After a first SFC step the
  objects lie along the curve, so every bracket is on one or two roots and a
  step needs at most two rounds;
- otherwise each root samples its objects in the open brackets at one probe
  every lambda of load, lambda = (load in the open brackets) / (samples x
  processes), which samples each bracket in proportion to its load, as the
  paper's sampling phase does, with about `+LBSFCSamples` probes per process per
  round in all.

## Sequences and other balancers

`+balancer SFCLB +balancer B` runs SFCLB at the first step and B after it
(`+LBLoop` alternates). The next balancer takes over in
`DistBaseLB::ResumeClients`, once the step's arrivals have landed, so that the
balancer that ordered a move counts its arrival. A periodic alternation (SFCLB
every K steps between steps of another balancer) does not exist yet.

The step starts the usual way: the `AtSync` barrier of every PE, which a PE
without an `AtSync` client reaches through `CkSyncBarrier::kick`. SFCLB
therefore also moves elements that do not call `AtSync` (`usesAtSync` false),
when one element's `AtSync` starts the step, as SpECTRE does; lbsweep's
`-trigger 1` runs that pattern.

## Limits

- Fixed load is not compensated between processes (shares are equal per
  available PE).
- The load is host time (`LDObjData::wallTime`); a device load dimension is not
  considered.
- The communication graph is not read: locality comes from the curve.
- While SFCLB is one of the program's balancers (`+balancer`, or `-balancer`
  when linking), the position and key slots are claimed from startup, so at every step, also at the steps of the other
  balancers of a list, the runtime calls `lbPosition` and `lbSfcKey` and each
  object's statistics carry the 32 bytes of the two slots.

## Restart

At `+restart` the group is rebuilt by its migration constructor, which claims
the slots, and then its `pup`, which on unpacking sets what the constructor
sets (`initState`: the name, the process layout, the counters), after the base
classes' pups have set `seqno`, `lbmgr` and the start handle (#4612). SFCLB
keeps no proxy of its own: `CBase_SFCLB::thisProxy` is restored by the parent
pup. A checkpoint waits for the step, so no step state is saved; a restart in
another number of processes or PEs works from the new layout. Tested by
ckpt_async (a checkpoint at iteration 4 in 4 PEs, the restart's step at
iteration 8 must be SFCLB's step 1 and move an element).

## Tests

`tests/charm++/load_balancing/lbsweep`, `-expect sfc`: the balance within a
tolerance of the lower bound, every PE's and every process's migratable
elements in one range of the curve (the test recomputes the keys with
`SFCKey.h`), no move on unchanged loads, non-migratable elements never move;
the array index (1-D), the `AtSync`-by-one-element pattern (`-trigger`), few
objects per PE, an unavailable PE (`-leave`), all loads zero, sequences with
DistributedLB and GreedyRefineCentralLB, 1 to 4 processes, and the abort for
a 4-D index (`-nokey`). `-cells 4x4x4` gives 3-D positions through
`lbPosition` (1, 2 and 4 processes) and `-sfckey 1` keys through `lbSfcKey`,
two elements per key (1 and 2 processes); `-sfckey 2` gives keys on the even
elements only, which mixes keys with array indices, and must abort.
`-manual 2` runs it under manual load balancing, with every PE calling
`CkStartLB`. `async_arrival` runs SFCLB under `+LBAsync`, `+LBSyncResume` and
`+MetaLB` and with moves that are not made; `persistent` runs it with a region
owner's sync bit; `ckpt_async` restarts it from a checkpoint.

## The simulator

`lbsim --strategy sfc:relabel=1` computes the same split: the same keys (the
same transform and scale), the midpoint rule on the exact prefix, and the same
greedy relabel. Two differences: the simulator weighs an overlap by the
objects' bytes and SFCLB by their count, and a leftover chunk takes the lowest
free node in the simulator. With `+LBSFCTolerance 0` and enough rounds SFCLB's
boundaries are the simulator's; with a tolerance they may differ by objects
whose load adds up to less than the tolerance. On 3-D stencils of 512 to 1728
cells with a sphere load, started from the simulator's block decomposition, in
2 to 4 processes, SFCLB placed every object on the process the simulator's
`sfc:relabel=1` chose, with the default tolerance and with 0.

## Credits

SFCLB builds on the SFC strategies of the load-balancing simulator, to whose
development Kavitha Chandrasekar, Maya Taylor, Advait Tahilyani, Sowmya and
Aditya Bhosale contributed, and on histogram sort with sampling (V. Harsh,
L. Kale and E. Solomonik, SPAA 2019).
