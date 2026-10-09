#!/bin/bash
# Drive a shrink/expand campaign against qdtest and score it strictly.
#
# usage: run_campaign.sh <tag> <npes> <ccsport> <campaign> -- <app args>
#   e.g. run_campaign.sh chain 4 1306 s2,s1,e,e -- 32 2 500 20 600
#   campaign: comma-separated steps, s<PE> = shrink by removing that PE,
#             e = expand by one (a newcomer is spawned and registered first)
# env: EXTRA    extra runtime flags for every process ("_" stands for a space,
#               e.g. +randomizedqueue_8)
#      RTFLAGS  rescale-mode flags (default: barrier-less GreedyRefineCentralLB)
#      SETTLE   progress lines required after each COMMIT (default 5)
#      BIN, APPDIR, PROGRESS  run another application (PROGRESS is the regex
#               of one progress line)
#      RUNS     where logs go (default /tmp/qd-rescale-runs)
#      CHARM_LIB  Charm++ library directory (default: this tree's lib)
#      LCI_LIB  LCI library directory; must be a CUDA-free build when the GPU
#               driver is unhealthy (LCI calls cuInit unconditionally)
#
# The application directory needs the launch helpers next to the binary:
# charmrun_elastic, charmrun_ssh and charm_coordinator from the build
# directory (bin/charm_coordinator), charmrun (charmc's link step copies it),
# the CCS client from ../client, and mynodelist (one host per line).
#
# A step passes only if the coordinator logs a new COMMIT *and* the
# application then completes SETTLE more QD-terminated phases. "Still
# running" is not a pass.

set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
CHARM="$(cd "$DIR/../../../.." && pwd)"
RUNS=${RUNS:-/tmp/qd-rescale-runs}
tag=$1; npes=$2; ccs=$3; campaign=$4; shift 4
[ "${1:-}" = "--" ] && shift
appargs=("$@")
settle=${SETTLE:-5}
bin=${BIN:-./qdtest_norand}
DIR=${APPDIR:-$DIR}
progress_re=${PROGRESS:-"QDTEST phase .* ok"}
rtbase=${RTFLAGS:-"+balancer GreedyRefineCentralLB +rescalebarrierless"}
coordport=$((40000 + ccs))
mkdir -p "$RUNS"
log=$RUNS/$tag.log; coordlog=$log.coord; nlog=$log.newcomers
rm -f "$log" "$coordlog" "$nlog"

export CHARM_LAUNCHER=ssh
export CHARM_COORDINATOR=$DIR/charm_coordinator
export CHARM_COORDINATOR_PUSH_RECONFIG=1
export CHARM_COORDINATOR_PORT=$coordport
export CHARM_COORDINATOR_LOG=$coordlog
export CHARM_COORDINATOR_HOST=127.0.0.1
export LD_LIBRARY_PATH=${LCI_LIB:-$HOME/lci_install/lib}:${CHARM_LIB:-$CHARM/lib}

extra=${EXTRA:-}
rtflags=(${rtbase//_/ } ${extra//_/ })

cd "$DIR" || exit 2
./charmrun_elastic "$bin" "${appargs[@]}" "${rtflags[@]}" \
    ++nodelist mynodelist +p"$npes" ++server ++server-port "$ccs" >"$log" 2>&1 &

phases()  { grep -c -E "$progress_re" "$log" 2>/dev/null; }
commits() { grep -c "COMMIT" "$coordlog" 2>/dev/null; }
failed()  { grep -qE "QDTEST FAIL|SSSP FAIL|BCAST FAIL|Called CmiAbort|Rescale invariant violated|Segmentation|SIGSEGV|CkAbort|Assertion" "$log" "$nlog" 2>/dev/null; }
verdict() { echo "RESULT $tag: $1"; pkill -x "$(basename "${bin%_norand}")"; sleep 1; exit "$2"; }

# wait_for <description> <timeout s> <command...>: poll until the command succeeds.
wait_for() {
  local what=$1 t=$2; shift 2
  local end=$((SECONDS + t))
  while ! "$@"; do
    failed && verdict "FAIL (app reported failure while waiting for $what)" 1
    [ $SECONDS -ge $end ] && return 1
    sleep 0.2
  done
}

ge_phases()  { [ "$(phases)" -ge "$1" ]; }
gt_commits() { [ "$(commits)" -gt "$1" ]; }

wait_for "startup" 60 ge_phases 3 || verdict "FAIL (no phases at startup)" 1

cur=$npes
step=0
IFS=',' read -ra steps <<<"$campaign"
for st in "${steps[@]}"; do
  step=$((step + 1))
  c0=$(commits); p0=$(phases)
  t0=$(date +%s.%N)
  case "$st" in
    s*)
      victim=${st#s}
      ./client 127.0.0.1 "$ccs" "$cur" 1 "$victim" 0 >/dev/null 2>&1
      cur=$((cur - 1)) ;;
    e)
      "$bin" +newcomer +coordinator 127.0.0.1:"$coordport" +restart /dev/shm \
          "${appargs[@]}" "${rtflags[@]}" >>"$nlog" 2>&1 &
      sleep 3
      ./client 127.0.0.1 "$ccs" "$cur" 0 1 >/dev/null 2>&1
      cur=$((cur + 1)) ;;
    *) verdict "FAIL (bad step $st)" 2 ;;
  esac
  wait_for "COMMIT of step $step ($st)" 90 gt_commits "$c0" \
    || verdict "FAIL (step $step $st: no COMMIT; phases $p0 -> $(phases))" 1
  pc=$(phases)
  wait_for "progress after step $step ($st)" 90 ge_phases $((pc + settle)) \
    || verdict "FAIL (step $step $st: COMMIT seen but QD phases stalled at $(phases), were $pc at commit)" 1
  printf "  step %d %-3s -> %d PEs: committed, phases %d -> %d (%.1fs)\n" \
    "$step" "$st" "$cur" "$p0" "$(phases)" "$(echo "$(date +%s.%N) - $t0" | bc)"
done

failed && verdict "FAIL (failure reported in log)" 1
verdict "PASS ($step steps, $(commits) commits, $(phases) phases)" 0
