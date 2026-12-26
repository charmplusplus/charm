# Scheduled test runs on HPC sites

Pull-request and nightly CI run on GitHub's hosted runners: one network
(TCP), no GPUs, one node. The files here run the tests where those limits do
not hold. `doc/release-testing.md` lists what a release needs beyond this.

| file | what it is |
|---|---|
| `weekly.sh` | the weekly run on Purdue Anvil: `tests/reconverse-site-run.sh` on two CPU nodes, and the GPU directories on one node with two GPUs, each from a fresh build of `origin/recharm` |
| `gpu-dirs.txt` | the test directories the GPU job runs; add a new GPU test directory here |
| `report.py` | files the failures as issues, with the titles and the label the CI report uses (`CI failure: <directory>`, `ci-failure`) |

## How it runs

Slurm's `scrontab` on Anvil starts `weekly.sh submit` once a week as a small
batch job. That job updates two clones under `$SCRATCH/charm-weekly` (one per
build, because the tests find the build through the tree's `bin` link) and
submits three jobs: `charm-weekly-cpu`, `charm-weekly-gpu`, and
`charm-weekly-report`, which waits for the other two. A GPU job can wait days
in the queue; the next week's `submit` cancels a run job that has not started,
and the report then says that the run did not start.

The entry, installed with `scrontab -e` by the account that owns the
allocation (the copy of `weekly.sh` it names is outside the clones, so that
`submit` can update them):

    #SCRON -A asc050025
    #SCRON -p shared,highmem
    #SCRON -n 1
    #SCRON -t 20
    #SCRON -J charm-weekly-submit
    #SCRON -o /anvil/scratch/x-lkale/charm-weekly/logs/submit-%j.out
    17 3 * * 6 MODE=live STATUS_ISSUE=<issue number> /anvil/scratch/x-lkale/charm-weekly/weekly.sh submit

Without `MODE=live` the report job prints what it would file and posts
nothing. `WEEKLY_REF` tests something other than `origin/recharm`.

## Cost

The CPU job takes two whole nodes (256 cores) for the length of the build and
the run; the GPU job takes two GPUs for at most 30 minutes.
