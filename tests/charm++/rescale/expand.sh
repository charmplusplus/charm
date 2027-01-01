#!/bin/sh
# expand.sh <procs> <joining> <program> <args>: runs the job in <procs> processes
# and starts <joining> processes that join it, each with TESTRUN (bin/testrun of
# the build), all with the charm_coordinator that it starts first. If JOIN_ARGS is
# set, the joining processes get it instead of <args>. A process that aborts ends the
# whole job; a joining one that the job refuses is waited for in vain, so this script
# ends the job then. With REFUSED=1 the job must end without
# taking them in. FOREIGN is an assignment to the environment that makes a process
# that of another program: one is started with it before the others, must be refused
# for that with status 1, and the job goes on. FOREIGN_PROG is, instead, a program
# that is refused for its build id.
procs=$1 joining=$2
shift 2
run=${TESTRUN:-../../../bin/testrun}
dir=$(mktemp -d) || exit 1
CHARM_COORDINATOR_TOKEN=test-$$; export CHARM_COORDINATOR_TOKEN
"$(dirname "$run")/charm_coordinator" --port 0 2> "$dir/coord" &
cpid=$!
trap 'kill $cpid; wait $cpid 2>/dev/null; cat "$dir/coord"; rm -rf "$dir"' EXIT
port=
while [ -z "$port" ]; do
  kill -0 $cpid 2>/dev/null || { echo "expand.sh: the coordinator has exited"; exit 1; }
  port=$(sed -n 's/.*listening on port \([0-9]*\),.*/\1/p' "$dir/coord")
  [ -n "$port" ] || sleep 0.1
done
# A site launcher may put the job on other hosts.
host=127.0.0.1
[ -z "$TESTRUN_LAUNCHER" ] || host=$(hostname)
at="+coordinator $host:$port"
prog=$1
joinargs="$prog ${JOIN_ARGS:-$(shift; echo "$@")}"

killtree() {
  for c in $(pgrep -P $1); do killtree $c; done
  kill $1 2>/dev/null
}

# Whether process $1 ends within 30 s. One that does not is killed: it should
# have ended with the job.
endsoon() {
  n=0
  while [ $n -lt 300 ]; do
    case "$(ps -o stat= -p $1)" in ''|*Z*) return 0 ;; esac
    sleep 0.1
    n=$((n + 1))
  done
  echo "expand.sh: $2 did not end with the job"
  killtree $1
  return 1
}

TESTRUN_PROCS=$procs $run "$@" +p$procs +rescalable $at &
job=$!
if [ -n "$FOREIGN$FOREIGN_PROG" ]; then
  differs="program with"
  [ -z "$FOREIGN_PROG" ] || differs="build id"
  env ${FOREIGN:+"$FOREIGN"} TESTRUN_PROCS=1 $run ${FOREIGN_PROG:-$prog} ${joinargs#"$prog "} +p1 +rescalable $at +newcomer > "$dir/foreign" 2>&1
  rc=$?
  cat "$dir/foreign"
  { [ $rc -eq 1 ] && grep -q "this process did not join: it has .$differs" "$dir/foreign"; } ||
    { echo "expand.sh: the process of another program was not refused (exit $rc)"; killtree $job; exit 1; }
fi
pids=
i=0
while [ $i -lt $joining ]; do
  (
    TESTRUN_PROCS=1 $run $joinargs +p1 +rescalable $at +newcomer > "$dir/join$i" 2>&1
    rc=$?
    cat "$dir/join$i"
    # a process that waits when the job ends exits with status 0
    if [ -n "$REFUSED" ]; then
      grep -q "this process did not join: the job has ended" "$dir/join$i" || rc=1
    else
      ! grep -q "this process did not join" "$dir/join$i" || { rc=1; killtree $job; }
    fi
    [ $rc -eq 0 ] || endsoon $job "the job, a joining process of which failed,"
    exit $rc
  ) &
  pids="$pids $!"
  i=$((i + 1))
done
wait $job
status=$?
for p in $pids; do
  [ $status -eq 0 ] || endsoon $p "a joining process"
  wait $p || { echo "expand.sh: a process that joined failed"; [ $status -ne 0 ] || status=1; }
done
exit $status
