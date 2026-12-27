# Scheduled test runs on HPC sites

Pull-request and nightly CI run on GitHub's hosted runners: one network
(TCP), no GPUs, one node. The files here run the tests where those limits do
not hold. `doc/release-testing.md` lists what a release needs beyond this.

| file | what it is |
|---|---|
| `weekly.sh` | the weekly run on Purdue Anvil: `tests/reconverse-site-run.sh` on two CPU nodes, and the GPU directories on one node with two GPUs, each from a fresh build of the `recharm` branch |
| `gpu-dirs.txt` | the test directories the GPU job runs; add a new GPU test directory here |
| `report.py` | files the failures as issues, with the titles and the label the CI report uses (`CI failure: <directory>`, `ci-failure`); a new issue also gets `kind:ci` and `seen:run` |

## How it runs

Slurm's `scrontab` on Anvil starts `weekly.sh submit` once a week as a small
batch job. It looks up the commit at the tip of `recharm` and submits three
jobs, all for that commit: `charm-weekly-cpu`, `charm-weekly-gpu`, and
`charm-weekly-report`, which waits for the other two. The cpu and gpu jobs
each start by updating their own clone (one per build, because the tests find
the build through the tree's `bin` link).

A GPU job can wait days in the queue. The next week's `submit` cancels a cpu
or gpu job that is still pending, and last week's report then says that the
run did not start. If that report job is still in the queue, the new jobs wait
for it, because it reads the clones that they change.

Everything is under one directory, `$PROJECT/$USER/charm-weekly`: the copy of
`weekly.sh` that scrontab runs, the clones (`cpu/charm`, `gpu/charm`) and
`logs`. It is not under `$SCRATCH`, because scratch has a file-count quota
shared by many jobs and is purged. The jobs run the copy of `weekly.sh`, not
the one in the clones, so copy it again when it changes.

Set it up from a charm clone, in a login shell:

    root=$PROJECT/$USER/charm-weekly
    mkdir -p $root/logs
    cp tests/site/weekly.sh $root/

Then install the entry with `scrontab -e`, from the account that owns the
allocation. scrontab does not pass the user's environment to the job, so the
entry sets `WEEKLY_ROOT` itself; replace `<root>` with the full path of the
directory above in all three places:

    #SCRON -A asc050025
    #SCRON -p shared,highmem
    #SCRON -n 1
    #SCRON -t 20
    #SCRON -J charm-weekly-submit
    #SCRON -o <root>/logs/submit-%j.out
    17 3 * * 6 WEEKLY_ROOT=<root> MODE=live STATUS_ISSUE=<issue number> <root>/weekly.sh submit

Before installing it, run the entry's command once by hand with `MODE=dry`.
The report job then prints what it would file, in `logs/report-*.out`, and
posts nothing. `WEEKLY_REF` tests another branch, a tag or a full commit id.

## Issues

`report.py` comments on the open issue with the failure's title, or opens one.
The labels `likelihood:*` and `origin:*` are added by a person when the issue
is triaged. The summary of each run is a comment on `STATUS_ISSUE`, as is the
reason when `submit` fails. A report that cannot be posted is printed in the
report job's log, and that job fails.

## Credentials

The report job runs `gh` unattended on a shared cluster, so do not leave it to
the user's full `gh` login. Create a fine-grained token limited to
charmplusplus/charm with the one permission Issues (read and write), and put
it in a file that only the user can read:

    mkdir -p -m 700 ~/.config/charm-weekly
    (umask 077; cat > ~/.config/charm-weekly/gh-token)    # paste the token, then Ctrl-D
    chmod 600 ~/.config/charm-weekly/gh-token

`weekly.sh` passes the file's content to `gh` as `GH_TOKEN`.
`WEEKLY_TOKEN_FILE` names another file. In live mode without the file, the log
has a warning that the full login is used.

## Cost

The CPU job takes two whole nodes (256 cores) for the length of the build and
the run; the GPU job takes two GPUs for at most 30 minutes, which
includes the update of its clone and the build.
