#!/bin/bash
# The weekly test run on Purdue Anvil: tests/reconverse-site-run.sh on two CPU
# nodes, and the GPU test directories of gpu-dirs.txt on one GPU node, each
# from a fresh build of origin/recharm, with the failures filed as issues by
# report.py.
#
#   weekly.sh submit   update the two clones under $WEEKLY_ROOT and submit
#                      the cpu, gpu and report jobs. Slurm's scrontab runs
#                      this once a week, from a copy outside the clones
#                      (see README.md).
#   weekly.sh cpu | gpu | report
#                      the three jobs' own work; submit passes them to sbatch.
#
# Environment (all optional):
#   WEEKLY_ROOT   where the clones and logs live (default $SCRATCH/charm-weekly)
#   WEEKLY_REF    what to test (default origin/recharm)
#   MODE          live: report.py files issues; anything else: it prints them
#   STATUS_ISSUE  an issue that gets the summary comment in live mode
#   CPU_ACCOUNT, GPU_ACCOUNT, CPU_PARTITION, GPU_PARTITION
set -u
ROOT=${WEEKLY_ROOT:-${SCRATCH:?}/charm-weekly}
REF=${WEEKLY_REF:-origin/recharm}
CPU_ACCOUNT=${CPU_ACCOUNT:-asc050025}
GPU_ACCOUNT=${GPU_ACCOUNT:-asc050025-gpu}
CPU_PARTITION=${CPU_PARTITION:-wholenode,standard}
GPU_PARTITION=${GPU_PARTITION:-gpu}   # one name: sbatch refuses a partition list for the GPU account
URL=https://github.com/charmplusplus/charm
export PATH=$HOME/.local/bin:$PATH   # cmake 3.21 or newer, and gh

# Slurm copies a batch script to its spool directory, so the jobs find this
# file in the clone they test, not through $0.
SELF_IN() { echo "$ROOT/$1/charm/tests/site/weekly.sh"; }

# Inside a job: a --cpus-per-task of the batch job would be inherited by
# every srun the tests make, and a CPU binding would pin all PEs of a
# process to one core.
job_env() {
  unset SLURM_CPUS_PER_TASK CC CXX
  export SLURM_CPU_BIND=none SRUN_CPU_BIND=none
}

# update <cpu|gpu>: a clone at $REF with no files left from the last run.
update() {
  local d=$ROOT/$1/charm
  mkdir -p "$ROOT/$1" || return 1
  [[ -d $d/.git ]] || git clone -q --recurse-submodules "$URL" "$d" || return 1
  git -C "$d" fetch -q origin || return 1
  git -C "$d" checkout -q --detach "$REF" || return 1
  git -C "$d" submodule -q update --init || return 1
  # -ff: the build directory holds a git clone (LCI) that one -f leaves, and
  # the build then refuses the half-removed directory.
  git -C "$d" clean -q -ffdx || return 1
  # The clean leaves the top-level bin, include and lib links of the last
  # build dangling until the build remakes them.
  echo "$1: charm $(git -C "$d" rev-parse --short=9 HEAD)"
}

case "${1:-}" in
  submit)
    mkdir -p "$ROOT/logs" || exit 1
    # Last week's jobs that never started: cancel the runs, and let their
    # report job (which waits for them) finish before the clones change.
    old=$(squeue -u "$USER" -h -o '%i %j' | awk '$2 ~ /^charm-weekly-(cpu|gpu)$/ {print $1}')
    # shellcheck disable=SC2086
    [[ -n $old ]] && scancel $old
    for _ in $(seq 60); do
      squeue -u "$USER" -h -o '%j' | grep -q '^charm-weekly-report$' || break
      sleep 10
    done
    update cpu || { echo "could not update the cpu clone"; exit 1; }
    update gpu || { echo "could not update the gpu clone"; exit 1; }
    stamp=$(date +%Y%m%d)
    export WEEKLY_ROOT=$ROOT MODE=${MODE:-dry} STATUS_ISSUE=${STATUS_ISSUE:-}
    common=(--parsable --export=ALL)
    cpu=$(sbatch "${common[@]}" -J charm-weekly-cpu -A "$CPU_ACCOUNT" -p "$CPU_PARTITION" \
            -N 2 --ntasks-per-node=16 --exclusive -t 120 -o "$ROOT/logs/cpu-$stamp-%j.out" \
            "$(SELF_IN cpu)" cpu) || exit 1
    gpu=$(sbatch "${common[@]}" -J charm-weekly-gpu -A "$GPU_ACCOUNT" -p "$GPU_PARTITION" \
            -N 1 --ntasks=2 --cpus-per-task=8 --gres=gpu:2 -t 30 -o "$ROOT/logs/gpu-$stamp-%j.out" \
            "$(SELF_IN gpu)" gpu) || exit 1
    cpu=${cpu%%;*}; gpu=${gpu%%;*}
    rep=$(sbatch "${common[@]}" -J charm-weekly-report -A "$CPU_ACCOUNT" -p shared,highmem \
            -n 1 -t 10 -d "afterany:$cpu:$gpu" -o "$ROOT/logs/report-$stamp-%j.out" \
            "$(SELF_IN cpu)" report) || exit 1
    echo "submitted: cpu $cpu, gpu $gpu, report ${rep%%;*}"
    ;;

  cpu)
    job_env
    cd "$ROOT/cpu/charm" || exit 1
    rm -f site-run.out
    module load python/3.9.5 hwloc
    module unload openmpi
    ./build charm++ reconverse-linux-x86_64 -j32 --with-production \
      --with-cmake-args="-DRECONVERSE_ENABLE_CPU_AFFINITY=ON -DHWLOC_ROOT_DIR=$RCAC_HWLOC_ROOT" \
      > build.out 2>&1 || { echo "build failed; see $PWD/build.out" | tee site-run.out; exit 1; }
    # Runs of the one-process shape get 24 cores per process: some tests run
    # +p23, and the affinity check wants a core per PE. No -N1, because a
    # few of these tests start 6 processes (144 cores; a node has 128).
    # -m pack fills one node before the other, so the tests whose 2 or 3
    # processes must share a host (persistent's +ipc runs) get one.
    SITE=anvil NODES=2 PROCS=2 LAUNCHER_ARGS_SINGLE="-m pack -c24" CHARM_BUILD=$PWD/reconverse-linux-x86_64 \
      tests/reconverse-site-run.sh 2>&1 | tee site-run.out
    ;;

  gpu)
    job_env
    cd "$ROOT/gpu/charm" || exit 1
    rm -f site-run.out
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
      > build.out 2>&1 || { echo "build failed; see $PWD/build.out" | tee site-run.out; exit 1; }
    mapfile -t dirs < <(grep -v -e '^#' -e '^$' tests/site/gpu-dirs.txt)
    # SITE=generic: the anvil profile would load hwloc again and with it the
    # older cuda. Both processes of a two-process run see both GPUs.
    SITE=generic NODES=1 PROCS=2 LAUNCHER="srun --mpi=pmi2" \
      LAUNCHER_ARGS_SINGLE="-N1 -c4 --gpus=2" LAUNCHER_ARGS_MULTI="-N1 -c4 --gpus=2" \
      CHARM_BUILD=$PWD/reconverse-linux-x86_64-cuda \
      tests/reconverse-site-run.sh "${dirs[@]}" 2>&1 | tee site-run.out
    ;;

  report)
    cd "$ROOT/cpu/charm" || exit 1
    module load python/3.9.5   # the system python3 is 3.6
    python3 tests/site/report.py anvil "cpu-2nodes=$ROOT/cpu/charm" "gpu-1node=$ROOT/gpu/charm"
    ;;

  *) echo "usage: $0 submit|cpu|gpu|report" >&2; exit 2 ;;
esac
