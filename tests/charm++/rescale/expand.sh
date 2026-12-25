#!/bin/sh
# expand.sh <procs> <joining> <program> <args>: runs the job in <procs> processes
# with +rescale_contact and starts <joining> processes that join it, each with
# TESTRUN (bin/testrun of the build).
procs=$1 joining=$2
shift 2
run=${TESTRUN:-../../../bin/testrun}
dir=$(mktemp -d) || exit 1
trap 'rm -rf "$dir"' EXIT
TESTRUN_PROCS=$procs $run "$@" +p$procs +rescalable +rescale_contact "$dir/contact" &
job=$!
pids=
i=0
while [ $i -lt $joining ]; do
  TESTRUN_PROCS=1 $run "$@" +p1 +rescalable +rescale_join "$dir/contact" &
  pids="$pids $!"
  i=$((i + 1))
done
wait $job
status=$?
for p in $pids; do
  [ $status -eq 0 ] || { pkill -P $p; kill $p; } 2>/dev/null
  wait $p || { echo "expand.sh: a process that joined failed"; [ $status -ne 0 ] || status=1; }
done
exit $status
