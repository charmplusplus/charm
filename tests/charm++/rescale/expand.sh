#!/bin/sh
# expand.sh <procs> <joining> <program> <args>: runs the job in <procs> processes
# with +rescale_contact and starts <joining> processes that join it. LAUNCHER is
# the command that takes the number of processes ("lcrun -n").
procs=$1 joining=$2 prog=$3
shift 3
dir=$(mktemp -d) || exit 1
trap 'rm -rf "$dir"' EXIT
$LAUNCHER $procs $prog "$@" +pe $procs +rescalable +rescale_contact "$dir/contact" &
job=$!
pids=
i=0
while [ $i -lt $joining ]; do
  $prog "$@" +rescalable +rescale_join "$dir/contact" +pe 1 &
  pids="$pids $!"
  i=$((i + 1))
done
wait $job
status=$?
for p in $pids; do
  [ $status -eq 0 ] || kill $p 2>/dev/null
  wait $p || { echo "expand.sh: a process that joined failed"; [ $status -ne 0 ] || status=1; }
done
exit $status
