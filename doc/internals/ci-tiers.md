# CI tiers

`.github/workflows/reconverse-ci.yaml` runs in two tiers. The files are the
workflow and three scripts in `.github/ci/`.

## The two tiers

| | pull request tier | full tier |
|---|---|---|
| runs on | a pull request | a push to `recharm`, the nightly schedule, a manual run |
| Linux x86_64 | `TEST_DIRS`, in one process (`reconverse-linux-x86_64`) and in two (`reconverse-linux-x86_64-2p`); `examples/charm++` and the `miniapps/charm++` applications in one process | the same, plus `examples/charm++` in two processes and the six-process interop exit |
| arm8, macOS, the shrinkexpand build | `SHORT_DIRS`, in one and two processes | `TEST_DIRS`; on macOS, in the nightly run and a manual run but not after a push, `MACOS_REPEAT_DIRS` five more times |
| Windows | compiles `TEST_DIRS`, runs `SHORT_DIRS` | compiles and runs `TEST_DIRS` |
| failures | fail the pull request | are filed as issues by the `report` job |

`TEST_DIRS`, `SHORT_DIRS` and `MACOS_REPEAT_DIRS` are in the workflow's
`env`. A new test directory goes in `TEST_DIRS`. It goes in `SHORT_DIRS` as
well only if no directory there reaches its subsystem, or if it depends on
the compiler or the platform.

The jobs that run these lists set the environment variable `TEST_TIER` to
`pr` or `full`. A test Makefile whose `make test` takes more than about a
minute may run a subset of its lines when `TEST_TIER` is `pr`; with the
variable unset (a developer's own run, the coverage run, a site run) it runs
all of them, as for `full`.

The `ampi-linux-x86_64` job is the only one that builds the `LIBS` target, so it
is the only one that compiles `src/libs/conv-libs` and `src/libs/ck-libs`. A test
or example that needs one of their modules (`tests/charm++/collide`,
`examples/charm++/wave2d`) runs in that job, and its directory is in the job's
list in `.github/ci/plan.py`.

`reconverse-linux-arm8` also builds AMPI with `--with-production` and runs
`tests/ampi/chkpt` and `tests/ampi/async_migrate`, whose ranks resume on another
PE. On arm64, optimized code can keep the address of a PE's thread-local data in
a register across a suspend; the `-g` builds of the other jobs do not.

## What a pull request's changed files leave out

The `plan` job (`.github/ci/plan.py`) lists the files a pull request changes
and sets outputs that the other jobs test with `if:`. A skipped job counts as
passed for a required check.

| the pull request changes only | what runs |
|---|---|
| `doc/`, `*.md`, `*.rst`, other `.github/` files, `coverage/` | `doc` and `shellcheck` |
| test, example and benchmark directories | on every platform, `SHORT_DIRS` plus the changed directories of `TEST_DIRS`; the AMPI, syncft, MPI interop, shared-library, stress and examples steps only if their own directories changed, and the miniapps steps not at all |
| `src/ck-ldb` and the above | the pull request tier without the MPI interop and shared-library jobs |
| anything else, including the workflow and `.github/ci/` | the pull request tier |

A file under `tests/` that is in no listed directory (`tests/common.mk`, a
directory no job runs) counts as "anything else", and so does a `Makefile`
or `*.mk` file under `examples/` or `benchmarks/` outside the directories a
job runs. A pull request of 3000 or more files, or one whose file list cannot
be read, runs the whole tier.

The jobs run unless the `plan` job's output for them is `false`. If `plan`
fails, they run with an empty directory list, which `run-tests.sh` refuses,
so the required checks fail.

## Running and recording

`.github/ci/run-tests.sh build|test <label>` runs `make` in every directory
of `$DIRS` and goes on after a failure, so one run shows every failing
directory; it builds `CI_PARALLEL` directories at a time. It writes one line per directory (job, label, directory, status,
exit code, seconds) to `ci-results/results.tsv` and keeps the last 200 lines
of a failed directory's output; each job uploads `ci-results` as an artifact.

## Reports

The `report` job (`.github/ci/report.py`) runs after a push to `recharm` or a
scheduled run, in `charmplusplus/charm` only. For each failing test directory it comments on the open issue titled
`CI failure: <directory>` (label `ci-failure`), or opens it. Pushes to
`recharm` do not cancel each other's runs: while one runs, only the newest
of the waiting ones is kept. A job that
failed outside a test directory, or had more than 10 failing
directories (a broken build or runner), is reported once, under the job's
name. A job that GitHub gave no runner (it ends cancelled without having run
a step; most often the macOS job) gets no issue: the table shows it as
"no runner", and `.github/workflows/ci-rerun.yaml` starts such jobs again,
once, when they are a run's only failures. After a scheduled run it also posts a table of the jobs on the
issue named by the repository variable `CI_STATUS_ISSUE`, if that is set.
A pull request that changes the workflow or `.github/ci/`, and a manual run
with `report: dry`, print the reports without posting them.

Close a `CI failure:` issue when its cause is fixed; a later failure of the
same directory then opens a new one.
