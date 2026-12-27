#!/bin/bash
# The weekly test run on Purdue Anvil: tests/reconverse-site-run.sh on two CPU
# nodes, and the GPU test directories of gpu-dirs.txt on one GPU node, each
# from a fresh build of the recharm branch, with the failures filed as issues
# by report.py.
#
#   weekly.sh submit   choose the commit to test and submit the cpu, gpu and
#                      report jobs. Slurm's scrontab runs this once a week,
#                      from a copy outside the clones (see README.md).
#   weekly.sh cpu | gpu | report
#                      the three jobs' own work; submit passes them to sbatch.
#                      The cpu and gpu jobs each update their own clone first.
#
# Environment (all optional):
#   WEEKLY_ROOT   where the clones and logs live (default
#                 $PROJECT/$USER/charm-weekly, or $SCRATCH/charm-weekly
#                 where PROJECT is not set)
#   WEEKLY_REF    what to test: a branch, a tag or a full commit id (default
#                 recharm)
#   MODE          live: report.py files issues; anything else: it prints them
#   STATUS_ISSUE  an issue that gets the summary comment in live mode
#   WEEKLY_TOKEN_FILE  a file with the GitHub token for gh (default
#                 $HOME/.config/charm-weekly/gh-token)
#   CPU_ACCOUNT, GPU_ACCOUNT, CPU_PARTITION, GPU_PARTITION
# submit sets WEEKLY_SHA (the commit) and WEEKLY_RUN (names this run's result
# files) for its jobs.
set -u
: "${USER:=$(id -un)}"   # a scrontab job may not have it
: "${HOME:=$(getent passwd "$USER" | cut -d: -f6)}"
REF=${WEEKLY_REF:-recharm}
CPU_ACCOUNT=${CPU_ACCOUNT:-asc050025}
GPU_ACCOUNT=${GPU_ACCOUNT:-asc050025-gpu}
CPU_PARTITION=${CPU_PARTITION:-wholenode,standard}
GPU_PARTITION=${GPU_PARTITION:-gpu}   # one name: sbatch refuses a partition list for the GPU account
URL=https://github.com/charmplusplus/charm
export PATH=$HOME/.local/bin:$PATH   # cmake 3.21 or newer, and gh

# This script, for submit to pass to sbatch. Only submit may use it: Slurm runs
# a job from a copy in its spool directory.
SELF=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")

# Give gh the token of WEEKLY_TOKEN_FILE instead of the user's own login.
use_token() {
  local f=${WEEKLY_TOKEN_FILE:-$HOME/.config/charm-weekly/gh-token}
  if [[ -s $f ]]; then
    GH_TOKEN=$(<"$f")
    export GH_TOKEN
  elif [[ ${MODE:-dry} == live ]]; then
    echo "warning: no token file $f; gh uses the user's full login" >&2
  fi
}

# say <text>: print it, and in live mode comment it on STATUS_ISSUE.
say() {
  echo "$1" >&2
  [[ ${MODE:-dry} == live && -n ${STATUS_ISSUE:-} ]] || return 0
  command -v gh > /dev/null || { echo "gh not found; not posted" >&2; return 0; }
  use_token
  gh issue comment "$STATUS_ISSUE" -R charmplusplus/charm --body "$1" ||
    echo "could not comment on issue $STATUS_ISSUE" >&2
}

# fail <reason>: end submit, cancelling the jobs it has already submitted.
submitted=
fail() {
  # shellcheck disable=SC2086
  [[ -n $submitted ]] && scancel $submitted
  say "Weekly run on anvil was not submitted: $1"
  exit 1
}

if [[ -n ${WEEKLY_ROOT:-} ]]; then ROOT=$WEEKLY_ROOT
elif [[ -n ${PROJECT:-} ]]; then ROOT=$PROJECT/$USER/charm-weekly
elif [[ -n ${SCRATCH:-} ]]; then ROOT=$SCRATCH/charm-weekly
else fail "none of WEEKLY_ROOT, PROJECT and SCRATCH is set"
fi

# A run's result file: the output of reconverse-site-run.sh, which report.py
# reads. It is outside the clone, so that it can record a failed clone, and
# named for the run, so that a job cancelled before it started does not leave
# last week's results to be reported again.
result_file() {
  echo "$ROOT/logs/site-run-$1-${WEEKLY_RUN:?is set by weekly.sh submit}.out"
}

# submit_job <cpu|gpu|report> <sbatch arguments>: sets id.
submit_job() {
  local err=$ROOT/logs/sbatch.err
  id=$(sbatch --parsable --export=ALL -J "charm-weekly-$1" "${@:2}" 2> "$err") ||
    fail "sbatch of the $1 job failed: $(tr '\n' ' ' < "$err")"
  id=${id%%;*}
  submitted="$submitted $id"
}

# Inside a job: a --cpus-per-task of the batch job would be inherited by
# every srun the tests make, and a CPU binding would pin all PEs of a
# process to one core.
job_env() {
  unset SLURM_CPUS_PER_TASK CC CXX
  export SLURM_CPU_BIND=none SRUN_CPU_BIND=none
}

# update <cpu|gpu>: a clone at $WEEKLY_SHA with no files left from the last run.
update() {
  local d=$ROOT/$1/charm
  mkdir -p "$ROOT/$1" || return 1
  [[ -d $d/.git ]] || git clone -q --recurse-submodules "$URL" "$d" || return 1
  git -C "$d" fetch -q origin || return 1
  # Forced: a tracked file that a scratch purge deleted or someone edited must
  # neither stay that way nor stop the checkout.
  git -C "$d" checkout -q -f --detach "$WEEKLY_SHA" || return 1
  git -C "$d" submodule -q update --init --force || return 1
  # -ff: the build directory holds a git clone (LCI) that one -f leaves, and
  # the build then refuses the half-removed directory.
  git -C "$d" clean -q -ffdx || return 1
  # The clean leaves the top-level bin, include and lib links of the last
  # build dangling until the build remakes them.
  echo "$1: charm $(git -C "$d" rev-parse --short=9 HEAD)"
}

# begin <cpu|gpu>: start the run's result file (its first line tells report.py
# that the job started), update the clone and go to it. Sets out.
begin() {
  local msg
  out=$(result_file "$1") || exit 1
  echo "started $(date), updating the clone and building" > "$out" || exit 1
  msg=$(update "$1" 2>&1) ||
    { echo "update failed: $(tr '\n' ' ' <<< "$msg" | cut -c1-300)" | tee -a "$out"; exit 1; }
  echo "$msg"
  cd "$ROOT/$1/charm" || exit 1
}

case "${1:-}" in
  submit)
    mkdir -p "$ROOT/logs" || fail "cannot create $ROOT/logs"
    # One commit for all jobs, however long each waits in the queue.
    if [[ $REF =~ ^[0-9a-f]{40}$ ]]; then
      WEEKLY_SHA=$REF
    else
      refs=$(git ls-remote "$URL" "$REF") || fail "git ls-remote $URL $REF failed"
      # ls-remote also lists names that only end in /$REF.
      WEEKLY_SHA=$(awk -v r="$REF" '$2 == "refs/heads/" r {h = $1} $2 == "refs/tags/" r {t = $1}
                                    END {print (h != "" ? h : t)}' <<< "$refs")
      [[ -n $WEEKLY_SHA ]] || fail "no branch or tag $REF in $URL"
    fi
    WEEKLY_RUN=$(date +%Y%m%d-%H%M%S)
    export WEEKLY_SHA WEEKLY_RUN WEEKLY_ROOT=$ROOT MODE=${MODE:-dry} STATUS_ISSUE=${STATUS_ISSUE:-}

    # Cancel last week's cpu and gpu jobs that are still pending. A running
    # one is left to finish.
    pending=$(squeue -u "$USER" -h -t PD -o '%i %j') || fail "squeue failed"
    pending=$(awk '$2 ~ /^charm-weekly-(cpu|gpu)$/ {print $1}' <<< "$pending")
    # shellcheck disable=SC2086
    [[ -n $pending ]] && scancel --state=PENDING $pending
    # Last week's report job reads the clones, which the new jobs change, so
    # the new jobs wait for it.
    old=$(squeue -u "$USER" -h -o '%i %j') || fail "squeue failed"
    old=$(awk '$2 == "charm-weekly-report" {printf ":%s", $1}' <<< "$old")
    after=()
    if [[ -n $old ]]; then
      after=(-d "afterany$old")
      # Said aloud: if that job is held, this week's jobs wait with it.
      say "Weekly run on anvil: this week's jobs wait for last week's report job (${old#:}), which is still in the queue."
    fi

    submit_job cpu -A "$CPU_ACCOUNT" -p "$CPU_PARTITION" ${after[@]+"${after[@]}"} \
      -N 2 --ntasks-per-node=16 --exclusive -t 120 -o "$ROOT/logs/cpu-$WEEKLY_RUN-%j.out" "$SELF" cpu
    cpu=$id
    submit_job gpu -A "$GPU_ACCOUNT" -p "$GPU_PARTITION" ${after[@]+"${after[@]}"} \
      -N 1 --ntasks=2 --cpus-per-task=8 --gres=gpu:2 -t 45 -o "$ROOT/logs/gpu-$WEEKLY_RUN-%j.out" "$SELF" gpu
    gpu=$id
    submit_job report -A "$CPU_ACCOUNT" -p shared,highmem -d "afterany:$cpu:$gpu$old" \
      -n 1 -t 10 -o "$ROOT/logs/report-$WEEKLY_RUN-%j.out" "$SELF" report
    echo "submitted: charm $WEEKLY_SHA, cpu $cpu, gpu $gpu, report $id"
    ;;

  cpu)
    job_env
    begin cpu
    module load python/3.9.5 hwloc
    module unload openmpi
    ./build charm++ reconverse-linux-x86_64 -j32 --with-production \
      --with-cmake-args="-DRECONVERSE_ENABLE_CPU_AFFINITY=ON -DHWLOC_ROOT_DIR=$RCAC_HWLOC_ROOT" \
      > build.out 2>&1 || { echo "build failed; see $PWD/build.out" | tee -a "$out"; exit 1; }
    # Runs of the one-process shape get 24 cores per process: some tests run
    # +p23, and the affinity check wants a core per PE. No -N1, because a
    # few of these tests start 6 processes (144 cores; a node has 128).
    # -m pack fills one node before the other, so the tests whose 2 or 3
    # processes must share a host (persistent's +ipc runs) get one.
    SITE=anvil NODES=2 PROCS=2 LAUNCHER_ARGS_SINGLE="-m pack -c24" CHARM_BUILD=$PWD/reconverse-linux-x86_64 \
      tests/reconverse-site-run.sh 2>&1 | tee -a "$out"
    ;;

  gpu)
    job_env
    begin gpu
    # The CUDA modules exist only under modtree/gpu, which also swaps gcc;
    # cuda goes last because hwloc's load brings an older one.
    module load modtree/gpu
    module load gcc/11.2.0 python/3.9.5 hwloc
    module unload openmpi
    module unload cuda
    module load cuda/13.1.0
    export LD_LIBRARY_PATH=${RCAC_HWLOC_ROOT:?}/lib:${LD_LIBRARY_PATH:-}
    ./build charm++ reconverse-linux-x86_64 cuda -j16 --with-production \
      --with-cmake-args="-DRECONVERSE_ENABLE_CPU_AFFINITY=ON -DHWLOC_ROOT_DIR=$RCAC_HWLOC_ROOT" \
      > build.out 2>&1 || { echo "build failed; see $PWD/build.out" | tee -a "$out"; exit 1; }
    mapfile -t dirs < <(grep -v -e '^#' -e '^$' tests/site/gpu-dirs.txt)
    # SITE=generic: the anvil profile would load hwloc again and with it the
    # older cuda. Both processes of a two-process run see both GPUs.
    SITE=generic NODES=1 PROCS=2 LAUNCHER="srun --mpi=pmi2" \
      LAUNCHER_ARGS_SINGLE="-N1 -c4 --gpus=2" LAUNCHER_ARGS_MULTI="-N1 -c4 --gpus=2" \
      CHARM_BUILD=$PWD/reconverse-linux-x86_64-cuda \
      tests/reconverse-site-run.sh "${dirs[@]}" 2>&1 | tee -a "$out"
    ;;

  report)
    if ! cd "$ROOT/cpu/charm" || [[ ! -f tests/site/report.py ]]; then
      say "Weekly run on anvil has no report: no tests/site/report.py in $ROOT/cpu/charm; see $ROOT/logs"
      exit 1
    fi
    cpu=$(result_file cpu) || exit 1
    gpu=$(result_file gpu) || exit 1
    use_token
    export LC_ALL=C.UTF-8      # or Python 3.6 fails on a test's non-ASCII output
    module load python/3.9.5   # the system python3 is 3.6
    python3 tests/site/report.py anvil "cpu-2nodes=$ROOT/cpu/charm=$cpu" "gpu-1node=$ROOT/gpu/charm=$gpu"
    ;;

  *) echo "usage: $0 submit|cpu|gpu|report" >&2; exit 2 ;;
esac
