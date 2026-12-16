d2dtest -- acceptance test for GPU-direct device-to-device messaging
===================================================================
GPU migration plan stage 9.2.

One self-checking program. Every check is a CkEnforce, so a failure aborts with
a file and line; success prints exactly one line:

    d2dtest PASS: <PEs> PEs, <procs> processes, <hosts> physical nodes, <n> doubles verified, <t> s

It is meant to be the thing a reviewer runs on their own GPUs. Per the runtime
validation protocol (#3950) CI for this series is build-only; this test is what
makes "reviewers run on GPU types of their choice until satisfied" concrete,
and it is deliberately backend-neutral so an NVIDIA run and an AMD run are
comparable verdicts on the same source.

What it checks
--------------
  1. All three transfer modes, and that the ones the job layout makes reachable
     were actually taken. findTransferModeDevice() picks MEMCPY (same process),
     IPC (same physical node, different process) or RDMA (different physical
     nodes), and each is a separate path through CkRdmaDeviceIssueRgets and
     CkRdmaDeviceOnSender. Senders tally the mode they used; Main checks the
     tally against CmiNumNodes() and CmiNumPhysicalNodes(), so a run that
     silently collapsed onto one path fails rather than passing.

  2. Payload correctness against the *sender's* pattern. Every buffer is filled
     from the sender's index, the iteration number and which buffer it is, and
     refilled every iteration. A receiver that gets a stale buffer, its own
     buffer, or its neighbour's other buffer sees a mismatch. The values are
     small integers scaled by powers of ten, so the comparison is exact.

  3. Two device buffers in one entry method, so the numops > 1 bookkeeping in
     DeviceRdmaInfo -- the n_ops/counter pair that decides when the real entry
     method finally runs -- is driven rather than the degenerate single-buffer
     case.

  4. Source callbacks: one per CkDeviceBuffer sent, counted and checked exactly.
     This is what tells a sender its buffer is reusable, and it is delivered
     from a different place in each of the three modes.

  5. Quiescence bracketing. Iterations are separated by CkWaitQD(), so the
     QdCreate/QdProcess pairs the D2D path adds -- including the ones around
     loopback_bridge, which bounces an inter-node completion to the destination
     PE -- must balance. Over-count and QD never fires (hang); under-count and
     QD fires before the data lands, which check 2 then catches.

  6. Chare arrays, groups and nodegroups, which reach the device path through
     different proxy machinery. The nodegroup case in particular only says
     anything on a run with more than one PE per process: with one PE per
     process, node and PE numbering coincide and a whole class of confusion
     between the two is invisible.

  7. A dynamically inserted chare array. Its elements are inserted on chosen
     PEs, so the home PE of an index (a hash of it) is not where the element
     lives, and a sender's first message to a neighbour is sent before the
     sending PE has a location for it. The sender must not prepare the buffers
     for the home's process: it registers them for a receiver in any process,
     and a receiver in the sender's own process copies on the device. The
     lines "array     N sends had no location for the destination" and
     "inserted  N sends ..." say how many sends took this route. Only a
     sender's first message may: the sender then asks the home for the
     location, so N is at most the number of senders in either ring.

  8. The posted buffer (-p equal, -p larger, -p smaller; run instead of checks
     1-7). Each group branch sends one buffer to the next PE. With -p equal the
     receiver's post entry method sets only the pointer, to a buffer 64
     doubles longer whose whole length was filled first: the regular entry
     method must receive that pointer and the sender's length, the source's
     values must arrive, and the 64 doubles after them must keep their fill.
     With -p larger and -p smaller the post entry method also writes a length
     64 doubles larger, or one double smaller, and the run must abort with
     "the post entry method changed the length parameter"; `make test` checks
     the message.

  9. The migration hold of a device post (-m with +balancer RotateLB; run
     instead of checks 1-8). Elements of the Hold array receive one device
     buffer per round, from a group branch on their own PE, another PE of
     their process or a PE of the previous process. In rounds 0, 2 and 3 the
     post entry method sends the element a message whose entry method calls
     migrateMe (rounds 0 and 2, to another PE of its process) or AtSync
     (round 3, RotateLB), while the post completions are kept back on every
     PE (CkPostTestParkCompletions): the migration must stay pending until
     the regular entry method has run, on the PE of the post, with the
     sender's values. Round 0's sends to another process have no location
     for the element (registered for any receiver); round 1, without
     migrations, gives the senders the locations, so round 2's are sent by
     IPC or RDMA. In round 2, once every migration is pending, each element
     gets a second message: it is not kept back (as a host post message
     would be), its post entry method runs on the same PE, and both regular
     entry methods must run there before the migration. Round 4 does not
     migrate; each element asks its round-2 sender again (below, 3
     processes). The PEs' post counts must show a hold and a release per
     message and no message kept back, and the PEs' migration counts
     (CkMigrationCounts) must balance, here and after checks 1-7. A watchdog
     aborts with the round's number if the migrations are not all pending
     within 60 s. Needs at least 2 PEs per process. Fails without the hold
     that CkRdmaDeviceIssueRgets takes (charm#4459): the element then
     reaches ckAboutToMigrate before its regular entry method, which aborts.

     With 3 or more processes round 4 is an EXPECTED ABORT until the device
     send path handles a stale location: a sender in the previous process
     still has the location from before RotateLB's step, and an element
     that RotateLB migrated to the next process receives a message the
     sender addressed to the process it left. Run

       srun -n 3 ... ./d2dtest +pe 6 -m +balancer RotateLB

     and expect a nonzero exit with "Destination process does not match the
     one the sender determined" after "hold round 3". `make test` cannot
     launch 3 processes, so this line is not in the Makefile.

Building
--------
  make GPU=hip  CHARM_DIR=<build>          # AMD/ROCm; HIP_ARCH defaults to gfx90a
  make GPU=cuda CHARM_DIR=<build>          # NVIDIA;   CUDA_ARCH defaults to sm_80

CHARM_DIR defaults to ../../../.. , which is right when the directory is
reached through the build tree.

Running
-------
Needs at least 2 PEs. What gets covered depends on the shape of the job:

  1 process                     MEMCPY only
  >1 process, 1 physical node   MEMCPY + IPC
  >1 physical node              MEMCPY + IPC + RDMA

Use more than one PE per process (see check 6). On Frontier, two nodes:

  srun -N2 -n4 -c28 --gpus-per-node=8 ./d2dtest +pe 8

and on a single node add --network=single_node_vni. Flags: -s doubles per
buffer, -i iterations, -e ring elements, -v verbose.

Known coverage gaps
-------------------
  - Migration to another process. CkRdmaDeviceIssueRgets aborts if a device
    buffer arrives at a process other than the one the sender addressed, which
    is what happens when a sender with the element's old location sends after
    a migration to another process (without CMK_GLOBAL_LOCATION_UPDATE).
    Check 9's round 4 reaches it with 3 or more processes (above); with 1 or
    2 processes no sender has a stale location.
  - Device channels (CkChannel) are not covered here; see
    examples/charm++/cuda/gpudirect/chantest.
