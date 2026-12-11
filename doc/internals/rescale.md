# No-restart rescale: the Charm++ side

A build with `--enable-shrinkexpand` can take a running job through reconverse's rescale point and survivor pass (reconverse's chapter: `contrib/reconverse/doc/internals/rescale.md`; its README, section "No-restart rescale", has the Converse API). This version carries out only the no-op rescale, in which every process and every PE stays. PE 0 orders a rescale point with `CkRescaleOrderPoint`; every PE runs reconverse's rescale point from a Converse handler; every process then runs `_initCharm` a second time, which keeps all Charm++ state and returns. How a program uses it is in the manual, section "Malleability: Shrink/Expand Number of Processors".

This version runs no check of Charm++'s own state at the rescale point: the caller must order it when no Charm++ message, reduction round or migration is in progress, for example at quiescence (`tests/charm++/rescale -raw`). Reconverse's own checks (messages between processes in flight, Converse reductions open) still apply.

## Build and start

`--enable-shrinkexpand` (`-DSHRINKEXPAND=ON`) sets reconverse's `RECONVERSE_SHRINK_EXPAND` before the reconverse subdirectory is added (`CMakeLists.txt`), and writes `CMK_SHRINK_EXPAND` into `conv-mach-opt.h` and `conv-mach-opt.mak`: Charm++ code does not include reconverse's `converse_config.h`, and test Makefiles read the `.mak`.

A build with the option still runs several PEs per process, so a run asks for rescaling with `+rescalable`. `charm_main` (`src/ck-core/init.C`) removes the flag from `argv` before `ConverseInit`, sets `_ckRescalable`, sets the resume hook (`CmiSetRescaleResumeHook(_ckRescaleResumeHook)`) and starts the run with `ConverseInitRescalable` instead of `ConverseInit`. Reconverse then refuses more than one PE per process at startup (exit status 1). In a build without the option, `_initCharm` aborts on `+rescalable`. The interoperation entry points (`CharmLibInit`, `CharmBeginInit`) do not go through `charm_main` and cannot rescale; reconverse refuses interoperation in `ConverseInitRescalable` anyway.

On the first pass of a rescalable run, `_initCharm` replaces its `argv` with a copy (`CmiCopyArgs`) that the run keeps. Reconverse frees the first pass's array at the first survivor pass, and `CkpvAccess(Ck_argv)` and the mainchares' `CkArgMsg` point into Charm++'s array, so they stay valid, with Charm++'s options already removed.

## The rescale point

`CkRescaleOrderPoint(done)` (`src/ck-core/ckrescale.C`) runs on PE 0. It sets the PE's "ordered" mark, keeps `done`, and broadcasts a plain Converse message to every PE with handler `_ckRescalePointHandlerIdx`. The message is not a Charm++ message: quiescence detection does not count it, and it is never held in `_buffQ`. It aborts off PE 0, in a run that cannot rescale, and while a rescale point is ordered; once the exit has started on PE 0 it does nothing.

`_ckRescalePointHandler` runs on every PE. It frees the message first: `ConverseCleanup` does not return when the rescale is carried out, so nothing on the handler's stack may need to be released after it. It then calls `CmiRescaleRequest(NULL, n, n)` (the no-op), `CmiSetRescalePending(1)` and `ConverseCleanup()`. The handler is registered in every run, rescalable or not, so that handler indices do not depend on the option or the flag.

If `ConverseCleanup` returns `CMI_RESCALE_POSTPONED` (a Converse reduction was open), every PE withdraws the request with `CmiSetRescalePending(0)`, so that a later exit does not meet a pending rescale, and PE 0 clears its mark, releases a held exit request (below) and sends `done` with `CK_RESCALE_POSTPONED`.

## The survivor pass of `_initCharm`

After the jump, reconverse calls the resume hook and then `ConverseInit`, which calls `_initCharm` with a fresh copy of the first pass's arguments.

The resume hook, `_ckRescaleResumeHook`, points `_charmHandlerIdx` and `_bocHandlerIdx` at `_bufferHandler`: a Charm++ message that runs before the survivor path has finished is kept in `_buffQ`. In a no-op rescale nothing in the survivor path polls the scheduler, so the queue normally stays empty; with a membership change, a process that has finished its survivor path can send to one that has not.

`_initCharm` checks `CmiRescalePass()` first and, on a survivor pass, runs `_initCharmSurvivor` and returns. Nothing else of `_initCharm` runs again: the `Ckpv` and `Cksv` cells, the group and nodegroup tables, the readonlies, the mainchares, the registration tables, the initcalls, quiescence detection's `QdState`, the load balancer, tracing and `TopoManager` are all kept as they are.

### Keeping the handler registrations

Reconverse replays the start function's handler registrations on a survivor pass: registration k must get the index it got on the first pass, from the same function. `_initCharm` registers handlers in about a dozen module initializations and in every `initnode` and `initproc`, and each of these also allocates or resets state. The survivor path therefore keeps the registrations with `CmiRescaleKeepHandlers` instead of repeating them.

The CPU topology calls are the exception: they run again on every survivor pass, because after a membership change the topology must be gathered again for the job as it then is. On a no-op rescale `CmiInitCPUTopology` keeps the last gather's answers, registers its handlers again and raises `CcdTOPOLOGY_AVAIL`, without sending anything, and `CmiInitCPUAffinity` keeps the binding (reconverse's chapter, "Topology on a no-op rescale"). So the first pass records, with `CmiRescaleStartupHandlerCount()`, the number of registrations made before the topology calls (`_ckHandlersBeforeTopo`) and after them (`_ckHandlersAfterTopo`), and whether it called `CmiInitCPUAffinity` and `CmiInitMemAffinity` (not after `+restartaftercrash`). `_initCharmSurvivor` then:

1. keeps the registrations before the topology calls;
2. makes the same topology calls as the first pass, which register their handlers again;
3. aborts if the count is not the first pass's count after the calls;
4. keeps all registrations that remain, including those a mainchare constructor made on PE 0;
5. calls `CkRescaleResume`.

Under `+replay` the first pass makes no topology call, and the survivor path keeps every registration.

### `CkRescaleResume`

On every PE, `CkRescaleResume` points `_bocHandlerIdx` back at `_processHandler` and delivers `_buffQ` (`_processBufferedMsgs`, which also points `_charmHandlerIdx` back). On PE 0, when a rescale point was ordered, it clears the mark, releases a held exit request and sends `done` with `CK_RESCALE_CARRIED_OUT`. Messages that were queued at the rescale point are in reconverse's queues and run once `_initCharm` has returned.

## Exit against the rescale point

Reconverse requires one PE to order both exit and rescale (its chapter, "Exit against the rescale point"). In Charm++ that PE is PE 0, where every `CkExit` arrives as a `StartExitMsg`:

- `CkRescaleOrderPoint` does nothing once PE 0's exit has started.
- `_exitHandler` on PE 0 keeps a `StartExitMsg` or `ExitMsg` that arrives while a rescale point is ordered (`_heldExitMsgs`). PE 0 sends the held messages to itself when the rescale point has been carried out (`CkRescaleResume`) or postponed (the handler), and the exit then proceeds as usual.

`CkExit` sends the request to PE 0 and runs the scheduler until the exit ends the process. The rescale point can be ordered while it does, and its handler then runs inside that scheduler. On the PE's main thread this is allowed: the jump abandons the frame of `CkExit` and of the entry method that called it, which would not have returned in any case. Inside a user-level thread (a `[threaded]` entry method) `ConverseCleanup` aborts, so in a rescalable run `CkExit` called from a user-level thread suspends the thread instead, and the PE's own scheduler runs the handler.

## What this version does not do

- No check of Charm++'s state at the rescale point (open reduction rounds, reduction messages in flight, element migrations, migration holds). A rescale point ordered while one of these is in progress is carried out anyway.
- No request API, no CCS, and no link to load balancing: a program orders the rescale point itself.
- No membership change: nothing is renumbered, and nothing in Charm++ is rebuilt.

## Tests

`tests/charm++/rescale` (`rescale.C` describes the scenario). With the option: `-raw` (three or four rescales at quiescence in 1, 2 and 3 processes, checking on every PE the pass number and the state of array elements, a group, a nodegroup, a plain chare and the readonlies), `-exit` and `-exitthreaded` (exit requested in the entry method that ordered the rescale point), and two refusals (more than one PE per process; ordering without `+rescalable`). Without the option the test checks the two refusals of such a build. The `reconverse-linux-x86_64-shrinkexpand` CI job builds with the option and runs the whole `TEST_DIRS` list, this test included.

## Where in the source

- `src/ck-core/ckrescale.h`, `ckrescale.C`: `CkRescaleOrderPoint`, `_ckRescalePointHandler`, `_ckRescaleResumeHook`, `CkRescaleResume`.
- `src/ck-core/init.C`: `charm_main` (`+rescalable`), `_initCharm` and `_initCharmSurvivor`, `_ckHoldCharmMessages` and `_ckReleaseCharmMessages`, the exit hold in `_exitHandler` and `_ckReleaseHeldExit`, `CkExit`.
- `CMakeLists.txt`, `buildcmake`: the build option.
