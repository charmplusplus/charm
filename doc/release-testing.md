# Testing before a release

What to run before tagging a release (alpha, beta or final), on top of the
pull-request CI in `.github/workflows/reconverse-ci.yaml`. CI runs on hosted
runners: one network (TCP), a few compilers, unoptimized builds without memory
checking. The runs below cover what it does not.

Record each run on the release's tracking issue: machine, compiler, charm and
reconverse commits, the build command, and the script's `RESULT` and `SUMMARY`
lines.

| # | run | where | what it covers |
|---|---|---|---|
| 1 | CI green on the commit to be tagged | GitHub | the test tier on Linux x86_64 and arm64, macOS, Windows |
| 2 | Production site run | one InfiniBand machine and one Slingshot machine | real networks, several nodes, the site launcher |
| 3 | Checking site run | one cluster, x86_64 | out-of-bounds accesses, use after free and double frees |
| 4 | Newest compilers | x86_64, cluster or container | what a new GCC or clang release changes |
| 5 | Build from the release tarball | any machine | the archive a user downloads, without git |
| 6 | GPU channel run | one node with at least two NVIDIA GPUs, and two nodes with one each | device channels across processes and hosts, which no CI runner can run |
| 7 | Zero-copy post run | one node with two NVIDIA GPUs, and two nodes with one each | device posts (`nocopydevice`) across processes and hosts, and host posts across hosts with two LCI devices per process, which spread different messages over the two devices; no CI runner can run these |
| 8 | Zero-byte transfer run | two processes on a network that refuses to register 0 bytes (AWS, libfabric's efa provider) | zero-copy sends and posts of empty buffers, which register 0 bytes; CI's tcp provider accepts such a registration |

## 2. Production site run

Build with `--with-production` and run `tests/reconverse-site-run.sh` in a
batch allocation of at least 2 nodes; its header gives the usage and the site
profiles. Run the multi-process pass with several processes per node as well
as one (`NODES=2 PROCS=4`), since that is how applications are launched.

Also run megatest once with ranks alternating between the two nodes. The PEs
of a node are then not numbered consecutively, a layout CI cannot produce on
one machine and the default block placement never shows:

    SITE=<site> NODES=2 PROCS=4 \
      LAUNCHER_ARGS_MULTI="-N2 --ntasks-per-node=2 -c%c --distribution=cyclic" \
      CHARM_BUILD=<build> tests/reconverse-site-run.sh tests/charm++/megatest

The script supplies the site's launcher; with the wrong `--mpi` plugin each
rank starts as its own one-process job and the run passes without reaching
this layout. Confirm the layout in the same allocation by running
`megatest +pe 4 -only -arraymaps +show_cpu_topology` through that launcher
with the same arguments: PE 0 prints the PEs of each node, which must be
`0 2` and `1 3`. With an ssh launcher, give the host list A, B, A, B and run
in a directory both nodes share (megatest's file-map test writes `./mapfile`
on PE 0 and reads it on every PE).

## 3. Checking site run

A production build runs through many memory errors without a symptom, and so
does CI's unoptimized build. Build once with AddressSanitizer and libstdc++'s
assertions and run the same tier with `CHECK=1`:

    S="-fsanitize=address -fno-omit-frame-pointer -D_GLIBCXX_ASSERTIONS"
    CFLAGS="$S" CXXFLAGS="$S" LDFLAGS=-fsanitize=address ASAN_OPTIONS=detect_leaks=0 \
      env -u LD_PRELOAD ./build charm++ reconverse-linux-x86_64 -j8 -g -O1 $S
    SITE=<site> CHECK=1 CHARM_BUILD=$PWD/reconverse-linux-x86_64 tests/reconverse-site-run.sh

Every sanitizer or assertion report is a defect to fix or to file before the
tag, whether or not the test passes without the sanitizer. Two things differ
from a production run:

- The script unsets `LD_PRELOAD`: a library the site preloads (XALT on Anvil)
  makes a sanitized program abort at startup. Unset it for the build as well,
  because the build runs the sanitized `charmxi`.
- The three tests with a memory-growth limit (`io_sessions`, `zc_send_noleak`,
  `sdag`) skip it when compiled with the sanitizer, which keeps freed blocks for a
  while, so the memory in use grows without a leak. The rest of each test runs.

## 4. Newest compilers

Build and run the tier with the newest released GCC and the newest released
clang on x86_64, unoptimized (`-g`, as CI builds), in 1 and 2 processes. A site
module, Spack, or a container image (`gcc:<version>`) all serve. Compiler
releases change code generation for C++20 coroutines, turn on library
assertions and default to newer language standards; arm64 does not stand in
for x86_64 here.

Record the compiler's exact version: the coroutine tests (`ckcoro`,
`jacobi3d-coro`, `sparse-coro`) behave differently under GCC 14.2, 14.3 and
15.2. GCC 14.2 stops on them with an internal compiler error at `-O0` and
crashes on them at `-O1`.

## 5. Release tarball

Download the release asset, check its `sha256sum`, and build `LIBS` from it
with `--with-production` in a directory that is not a git checkout.

The asset is made with `./package-tarball.sh <tag>` in a clone whose
submodules are initialized: charm at the tag with `contrib/reconverse` and
`miniapps` at their recorded commits, under `charm-<version>/`. The same tag
gives the same bytes on any machine, so the checksum of a second run can be
compared with the asset's (`charm-<version>.tar.gz.sha256`).
The script adds `charm-version.txt` (`v<version>`) at the top of the tree; a
build without git takes its version string from that file. Check it after
the build: `include/charm-version-git.h` in the build directory defines
`CHARM_VERSION_GIT` as `"v9.0.0-rc1"` for the rc1 asset, not `"v90000"`.

## 6. GPU channel run

No CI runner has a GPU: the `reconverse-cuda` workflow only builds with
`cuda`. Build `./build charm++ reconverse-linux-x86_64 cuda -j8
--with-production`, then `make` in
`examples/charm++/cuda/gpudirect/chantest` of the build directory, and run
`chantest -a +pe 2` (array elements migrate while puts are in flight, so some
puts go through a staging buffer) 25 times in each of four layouts, with
`CHARM_CHANNEL_STATS=1`. With Slurm:

| layout | launch | path the puts take |
|---|---|---|
| one process | `srun -N 1 -n 1 --gpus-per-task=2` | a copy within the process |
| two processes, each seeing both GPUs | `srun -N 1 -n 2 --gres=gpu:2` | CUDA IPC |
| two processes, each seeing only its own GPU | `srun -N 1 -n 2 --gpus-per-task=1` | RDMA: every IPC open fails |
| two nodes, one process each | `srun -N 2 -n 2 --ntasks-per-node=1 --gpus-per-task=1` | RDMA between hosts |

The `-N 1` keeps the first three layouts on one node when all four run in one
two-node allocation; without it, Slurm places the two tasks on different nodes.

Also in the one-process layout, run `chantest -a +pe 2 +randomized_msgq` 100
times, each with its own `+randomized_seed <N>` (record the seeds): the random
order reaches interleavings of migrations, closings and resolves that the
plain order seldom does. Before the fix of a migrated sender's untaken direct
put, 3 of 100 such runs failed with `wrong at index` (put 4's buffer holding a
later put's data). In the first two layouts also run `chantest +pe 2` with
`-H`, `-B`, `-Z`, `-Y` and `-K` three times each (in the first, also `-G`,
which needs one process; `-G` has a staged put's DONE reach the sender
before the previous put's credit, with a put queued in between that the credit
must not issue), and in the last two `-Z` and
`-Z -m 2` (a zero-byte put read by the receiver): these order every step and
reach the untaken-put cases without the random order. In the first two
layouts also run `chantest +pe 2 -W` (a sender replaces its idle copy with
another channel and puts through it; it must pass) and `make test-abort` (on
Delta with `TESTRUN_LAUNCHER="srun --mpi=pmix -N 1 --gres=gpu:2"`, and again
with `TESTRUN_PROCS=2` added), whose `-R` (a channel
sent again and assigned over a sender's copy that has put) and `-D` (a
sender's copy assigned over with a put not done) must abort with the messages
of `ABORT_R` and `ABORT_D` in chantest's Makefile; `-n` and `-o` are counted as
skipped with two processes. In all four layouts run `chantest +pe 2 -Q
+balancer RotateLB` and `chantest +pe 2 -L +balancer RotateLB` three times
each (quiet steps with open channels, cell M147 quietCkChannel; both must
pass). In this build `make test-abort` counts its quiet-step rows (`-A` and
the six `-E` rows) as "skipped (no error checking)": the checks they test are
compiled only with error checking, and the error-checking build below runs
them.

Then `make` in `tests/charm++/cuda/chanattach` of the build directory and run
`chanattach +pe 6` with `-variant 0` to `5` three times each in
three processes on one node (`srun -N 1 -n 3 --gres=gpu:2`): a sender attaches
while its request waits on a spinning PE and then calls `migrateMe`, and the
migration must wait for the answer (cell M132 migrateMeCkChannel). Variant 2
attaches from `ckJustMigrated`; in variant 3 the answer is the news of the
receiver's destroy; in variants 4 and 5 the sender's copy is replaced, or its
element deleted, in a staged put's done callback while the put's lookup is
out. Every run must print `[chanattach] PASS`; a run that
prints "did not reach the case" tested nothing: record it and run again.

Then `make` in `tests/charm++/cuda/chanrestart` and, in the first two layouts,
run `chanrestart +pe 2` and then `chanrestart +pe 2 +restart chanrestart.log`
three times each: the second run constructs the channel again after the
restart and the sender assigns it over its restored copy, as the manual says
to do. The second run must print `[chanrestart] PASS`.

Then `make test-quiet` in `tests/charm++/cuda/persistent` of the build
directory, with the launcher of `make test-abort` above (it runs one and two
processes itself): `region_quiet -device`, a halo of device regions across
quiet steps with every cell migrating at each (cell M144 quietDeviceRegions).
Every row must print `region_quiet: PASS`; a row that prints
`region_quiet: skipped:` did not see the GPUs and tested nothing.

The quiet-step checks (cells M146 quietRegionUse and M147 quietCkChannel) are
compiled only with error checking, which `--with-production` turns off. Build
a second tree with error checking, `./build charm++ reconverse-linux-x86_64
cuda -j8 -g --suffix=ec` (a Debug build, directory
`reconverse-linux-x86_64-cuda-ec`), and in the one-process and IPC layouts
(the first two) run against it: `chantest +pe 2 -L +balancer RotateLB` three
times (a lookup handed on inside the step must pass the check), `make
test-abort` in chantest with the launcher above, with and without
`TESTRUN_PROCS=2` (its `-A` and `-E` rows must abort with `ABORT_A` and the
`ABORT_E` messages), and `make -C tests/charm++/cuda/persistent test-quiet`. No row
in this build may print "skipped (no error checking)": a row that does ran
against a build without error checking and tested nothing.

Every run must print `[chantest] PASS`. Record how many runs read a staged put
(the `staged put read` count of the `CHAN-STATS` lines); in the third layout
the reads of staged puts are RDMA reads of a buffer registered on request. The
fourth layout is the only one in which puts cross hosts: a put is announced and
the receiver reads it with RDMA from the sender's source, which the sender
registers at its first put from that buffer; a staged put is read the same way,
after the receiver's PE has asked the sender's PE to register the staging
buffer (`device_endpoint_reg_req_handler`; with `CHARM_DEBUG_CHANNEL` set, each
request prints a `CHAN-REG-ASK` line). Multi-process launches need the site's
PMI option (`--mpi=pmix` on Delta).

On TACC Vista (GH200, LCI over ibverbs), registering some device buffers fails
with EFAULT (errno 14), charm #4347. In the fourth layout a staged put would
show that failure in `device_endpoint_reg_req_bridge`, where the sender's
process registers the staging buffer for the reader (another put would show it
in `CkChannel::issue`, where the sender registers its source): the run aborts
inside LCI with `Failed to register memory.  Errno: 14 (Bad address)`. Record
such a run on #4347.

## 7. Zero-copy post run

No CI job runs a device post (`nocopydevice`), and CI's one host cannot run
host posts between two nodes with two LCI devices per process. With the cuda build of
section 6, `make` in `tests/charm++/cuda/d2dtest` of the build directory and run
it, with two PEs per process, in two layouts:

| layout | launch | path the transfers take |
|---|---|---|
| two processes on one node | `srun -N 1 -n 2 --gpus-per-task=1`, `+pe 4` | CUDA IPC |
| two nodes, one process each | `srun -N 2 -n 2 --ntasks-per-node=1 --gpus-per-task=1`, `+pe 4` | RDMA between hosts |

In each layout run `d2dtest` with no flag (checks 1-7), with `-p equal` and
with `-m +balancer RotateLB` (check 9, the migration hold), which must print
`d2dtest PASS`, and with `-p larger` and `-p smaller`,
which must exit nonzero with `the post entry method changed the length
parameter` (the message the `LENGTH_MSG` line of its Makefile gives). Check 1
fails a run whose transfers did not take the path the layout makes reachable.
Run `-m +balancer RotateLB` also with three processes, `+pe 6`: until a device
message from a process with an element's old location is handled, it must exit
nonzero after `hold round 3` with `Destination process does not match the one
the sender determined` (d2dtest's README.txt). Run `tests/charm++/ckdyn`'s
`ckdyntest +pe 4` in the first layout and with one process; its `device/migrate`
phase must print PASS.

Then run the host posts with several operations per message, two nodes with one
process each and `+lci_ndevices 2`, from the build directory's
`tests/charm++/zerocopy`: `zc_post_rules +pe 4 two_ops` and `zc_post_rules +pe
4 two_ops -mixed` in `zc_post_rules`, which must print `zc_post_rules: two_ops
passed`, and `post_early_late_late +pe 4` and `post_early_late_early +pe 4` in
`zc_post_async/post_early_late`, which must print `All post tests have
successfully completed`. These runs spread different messages over the two
devices; they do not give the operations of one message to two devices. A get
uses the device of the PE that registered its source, and the sources of one
message in these tests are made on one PE. The two completions of one message
run on different threads in `two_ops -mixed`: the registered source's get
completes in the progress call of the PE that polls the device, and the
`CK_BUFFER_UNREG` source's as an `EM_ACK` message on the destination PE (CI
runs this shape at two processes on one host). One message on two devices needs
its sources registered on PEs bound to different devices, which no test does
yet.

## 8. Zero-byte transfer run

Charm++ registers a buffer of 0 bytes in two places: the `registerMem()` that
charmxi generates for a `nocopy` parameter, and `performEmApiRget` for the
receiver's buffer of a `nocopy` or `nocopypost` parameter. libfabric's tcp
provider, which CI uses, registers 0 bytes without complaint; the efa provider
of AWS refuses, and reconverse's LCI backend needs reconverse #397 to handle
the refusal. On an AWS cluster with efa, build with `--with-production`, `make` in
the build directory's `tests/charm++/zerocopy/nocopy_empty` and
`tests/charm++/zerocopy/zc_post_async/ref_post`, and run with two processes
(`srun -N 2 -n 2 --ntasks-per-node=1`, or `lcrun -n 2` on one node):

| program | arguments | must print |
|---|---|---|
| `nocopy_empty` | `+pe 2`, then `+pe 4` | `nocopy_empty: PASS` |
| `ref_post` | `+pe 2` | `All tests passed` |

`nocopy_empty` sends an empty `nocopy` array between processes; `ref_post`
posts a zero-length array (its transfer id 4). Both also check the
registrations every process holds at the end. CI runs `ref_post` but not
`nocopy_empty`: on tcp both pass with or without #397.
