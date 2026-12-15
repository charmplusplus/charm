#!/bin/sh
# Usage: test.sh <mode> <server command...>
# Starts the server command with "++server-port 0" (the OS picks the port),
# waits until it prints its port and "server: ready", sends rescale requests
# with ./client, checks each reply, and sends "quit". Modes:
#   rescale  the run can rescale: a same-size realloc and a same-size
#            set_bitmap are carried out, a realloc to one more PE is refused
#            with [combo P26], and with more than one PE a request sent to
#            PE 1 is refused with [combo P27];
#   refuse   the run cannot rescale: a same-size realloc is refused.
# Each reply is awaited for at most 60 s; the server is killed if it has not
# exited 60 s after quit.
mode=$1; shift
out=server.out
"$@" ++server-port 0 > "$out" 2>&1 &
spid=$!
# The launcher (testrun) runs the server as its child.
stop() { pkill -9 -P $spid 2>/dev/null; kill -9 $spid 2>/dev/null; }
port=""
i=0
while [ $i -lt 600 ]; do
  port=$(sed -n 's/.*Server port = \([0-9][0-9]*\).*/\1/p' "$out" | head -1)
  [ -n "$port" ] && grep -q "server: ready" "$out" && break
  if ! kill -0 $spid 2>/dev/null; then cat "$out"; echo "test.sh: server exited before it was ready"; exit 1; fi
  sleep 0.1; i=$((i+1))
done
if [ -z "$port" ] || ! grep -q "server: ready" "$out"; then
  cat "$out"; echo "test.sh: server not ready after 60 s"; stop; exit 1
fi
npes=$(sed -n 's/^server: ready, \([0-9][0-9]*\) PEs.*/\1/p' "$out")
rc=0
# expect <pattern> <client arguments...>: the reply line must match pattern.
expect() {
  pattern=$1; shift
  line=$(./client 127.0.0.1 "$port" "$@")
  echo "$line"
  if ! echo "$line" | grep -q "$pattern"; then
    echo "test.sh: client $*: expected a reply matching '$pattern'"; rc=1
  fi
}
if [ "$mode" = rescale ]; then
  expect "^client: realloc: CARRIED_OUT seq=1 step=[0-9]* postponements=0: carried out" realloc "$npes" 60
  keep=""; i=0; while [ $i -lt "$npes" ]; do keep="${keep}1"; i=$((i+1)); done
  expect "^client: set_bitmap: CARRIED_OUT seq=2 step=[0-9]*" set_bitmap "$npes" "$keep" 60
  expect "^client: realloc: REFUSED seq=3 step=-1 postponements=0: the request asks for $((npes + 1)) PEs.*\[combo P26\]" realloc $((npes + 1)) 60
  if [ "$npes" -gt 1 ]; then
    expect "^client: realloc: REFUSED seq=0 step=-1 postponements=0: the request was sent to PE 1 \[combo P27\]" -pe 1 realloc "$npes" 60
  fi
else
  expect "^client: realloc: REFUSED seq=1 step=-1 postponements=0: this run cannot rescale" realloc "$npes" 60
fi
./client 127.0.0.1 "$port" quit || rc=1
i=0
while kill -0 $spid 2>/dev/null && [ $i -lt 600 ]; do sleep 0.1; i=$((i+1)); done
if kill -0 $spid 2>/dev/null; then echo "test.sh: server did not exit after quit; killing it"; stop; rc=1; fi
wait $spid || rc=1
echo "--- server output ---"; cat "$out"; rm -f "$out"
[ $rc -eq 0 ] && echo "test.sh: $mode: PASS"
exit $rc
