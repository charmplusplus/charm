#!/bin/sh
# Usage: test.sh <mode> <server command...>
# Starts the server command with "++server-port 0" (the OS picks the port),
# waits until it prints its port and "server: ready", sends rescale requests
# with ./client, checks each reply, sends "quit" and checks the number of
# rescales the server reports. Modes:
#   rescale       the run can rescale: a same-size request is carried out,
#                 without and with a keep list; requests for one more PE, for
#                 0 and -1 PEs, and keep lists that drop the last PE or PE 0
#                 are refused with [combo P26] or [combo P25]; two malformed
#                 payloads are refused with seq=0;
#   rescale-short the run can rescale: a same-size request is carried out
#                 and a request for one more PE is refused with [combo P26];
#   supersede     the server holds its Cells until request 2 is announced
#                 (-hold 2): a first client's request is superseded by a
#                 second client's, which is carried out;
#   refuse-flag   a build with --enable-shrinkexpand, run without
#                 +rescalable: a request is refused, naming +rescalable;
#   refuse-build  a build without the option: a request is refused, naming
#                 --enable-shrinkexpand.
# Each reply is awaited for at most 60 s; the server is killed if it has not
# exited 60 s after quit.
mode=$1; shift
out=server.out
"$@" ++server-port 0 > "$out" 2>&1 &
spid=$!
# The launcher (testrun) runs the server as its child; in a 2-process run the
# servers are lcrun's children, below testrun.
# descendants <pid>: every process below pid.
descendants() { for c in $(pgrep -P "$1" 2>/dev/null); do echo "$c"; descendants "$c"; done; }
# stop: the whole tree is listed first, so no process is missed when a parent
# exits; SIGTERM lets lcrun clean up, then SIGKILL ends what is left.
stop() {
  pids="$(descendants $spid) $spid"
  kill -TERM $pids 2>/dev/null; sleep 2; kill -9 $pids 2>/dev/null
}
# waitfor <pattern>: waits up to 60 s for a line of server.out matching pattern.
waitfor() {
  i=0
  while [ $i -lt 600 ]; do
    grep -q "$1" "$out" && return 0
    if ! kill -0 $spid 2>/dev/null; then cat "$out"; echo "test.sh: server exited before '$1'"; exit 1; fi
    sleep 0.1; i=$((i+1))
  done
  cat "$out"; echo "test.sh: no '$1' after 60 s"; stop; exit 1
}
waitfor "server: ready"
waitfor "Server port = "
port=$(sed -n 's/.*Server port = \([0-9][0-9]*\).*/\1/p' "$out" | head -1)
npes=$(sed -n 's/^server: ready, \([0-9][0-9]*\) PEs.*/\1/p' "$out")
# The client runs here. Under a launcher (a site run inside a batch
# allocation) the server may be on another node, so use the address it prints.
host=127.0.0.1
if [ -n "$TESTRUN_LAUNCHER" ]; then
  h=$(sed -n 's/.*Server IP = \([0-9.][0-9.]*\),.*/\1/p' "$out" | head -1)
  [ -n "$h" ] && host=$h
fi
rc=0
# expect <pattern> <client arguments...>: the reply line must match pattern.
expect() {
  pattern=$1; shift
  line=$(./client "$host" "$port" "$@")
  echo "$line"
  if ! echo "$line" | grep -q "$pattern"; then
    echo "test.sh: client $*: expected a reply matching '$pattern'"; rc=1
  fi
}
all=""; i=0; while [ $i -lt "$npes" ]; do all="${all}1"; i=$((i+1)); done
case "$mode" in
rescale)
  rescales=2
  expect "^client: rescale: CARRIED_OUT seq=1 step=[0-9]* postponements=0: carried out" rescale "$npes" all 60
  expect "^client: rescale: CARRIED_OUT seq=2 step=[0-9]*" rescale "$npes" "$all" 60
  expect "^client: rescale: REFUSED seq=3 step=-1 postponements=0: the request asks for $((npes + 1)) PEs.*\[combo P26\]" rescale $((npes + 1)) all 60
  expect "^client: rescale: REFUSED seq=4 step=-1 postponements=0: the request asks for 0 PEs.*\[combo P26\]" rescale 0 all 60
  expect "^client: rescale: REFUSED seq=5 step=-1 postponements=0: the request asks for -1 PEs.*\[combo P26\]" rescale -1 all 60
  if [ "$npes" -gt 1 ]; then
    expect "^client: rescale: REFUSED seq=6 step=-1 postponements=0: the request asks for $npes PEs and keeps $((npes - 1)) of the $npes.*\[combo P26\]" rescale "$npes" "1${all#??}0" 60
    expect "^client: rescale: REFUSED seq=7 step=-1 postponements=0: the request names PE 0 as leaving \[combo P25\]" rescale "$npes" "0${all#?}" 60
  else
    expect "^client: rescale: REFUSED seq=6 step=-1 postponements=0: the request names PE 0 as leaving \[combo P25\]" rescale 1 0 60
  fi
  expect "^client: raw: REFUSED seq=0 step=-1 postponements=0: the payload has 3 bytes" raw 3 60
  expect "^client: raw: REFUSED seq=0 step=-1 postponements=0: the payload has $((8 + npes)) bytes and an entry count of 0" raw $((8 + npes)) 60
  ;;
supersede)
  rescales=1
  ./client "$host" "$port" rescale "$npes" all 60 > client1.out &
  c1=$!
  waitfor "server: announced 1"
  expect "^client: rescale: CARRIED_OUT seq=2 step=[0-9]* postponements=0: carried out" rescale "$npes" all 60
  wait $c1
  line=$(cat client1.out); echo "$line"; rm -f client1.out
  if ! echo "$line" | grep -q "^client: rescale: SUPERSEDED seq=1 step=-1 postponements=0: superseded by request 2"; then
    echo "test.sh: the first client: expected SUPERSEDED seq=1"; rc=1
  fi
  ;;
refuse-flag)
  rescales=0
  expect "^client: rescale: REFUSED seq=1 step=-1 postponements=0: this run cannot rescale: .*: start the program with +rescalable" rescale "$npes" all 60
  ;;
refuse-build)
  rescales=0
  expect "^client: rescale: REFUSED seq=1 step=-1 postponements=0: this run cannot rescale: .*build it with --enable-shrinkexpand" rescale "$npes" all 60
  ;;
rescale-short)
  rescales=1
  expect "^client: rescale: CARRIED_OUT seq=1 step=[0-9]* postponements=0: carried out" rescale "$npes" all 60
  expect "^client: rescale: REFUSED seq=2 step=-1 postponements=0: the request asks for $((npes + 1)) PEs.*\[combo P26\]" rescale $((npes + 1)) all 60
  ;;
*)
  echo "test.sh: unknown mode $mode"; stop; exit 2
  ;;
esac
./client "$host" "$port" quit || rc=1
i=0
while kill -0 $spid 2>/dev/null && [ $i -lt 600 ]; do sleep 0.1; i=$((i+1)); done
if kill -0 $spid 2>/dev/null; then echo "test.sh: server did not exit after quit; killing it"; stop; rc=1; fi
wait $spid || rc=1
if ! grep -q "^server: quit after $rescales rescales" "$out"; then
  echo "test.sh: expected 'server: quit after $rescales rescales'"; rc=1
fi
echo "--- server output ---"; cat "$out"; rm -f "$out"
[ $rc -eq 0 ] && echo "test.sh: $mode: PASS"
exit $rc
