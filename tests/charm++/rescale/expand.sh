#!/bin/sh
# expand.sh <procs> <joining> <program> <args>: runs the job in <procs> processes
# with +rescale_contact and starts <joining> processes that join it, each with
# TESTRUN (bin/testrun of the build). A joining process that fails ends the job,
# which would otherwise wait for it.
procs=$1 joining=$2
shift 2
run=${TESTRUN:-../../../bin/testrun}
dir=$(mktemp -d) || exit 1
trap 'rm -rf "$dir"' EXIT

killtree() {
  for c in $(pgrep -P $1); do killtree $c; done
  kill $1 2>/dev/null
}

TESTRUN_PROCS=$procs $run "$@" +p$procs +rescalable +rescale_contact "$dir/contact" &
job=$!
pids=
i=0
while [ $i -lt $joining ]; do
  (
    TESTRUN_PROCS=1 $run "$@" +p1 +rescalable +rescale_join "$dir/contact"
    rc=$?
    [ $rc -eq 0 ] || killtree $job
    exit $rc
  ) &
  pids="$pids $!"
  i=$((i + 1))
done
wait $job
status=$?
for p in $pids; do
  [ $status -eq 0 ] || killtree $p
  wait $p || { echo "expand.sh: a process that joined failed"; [ $status -ne 0 ] || status=1; }
done
exit $status
