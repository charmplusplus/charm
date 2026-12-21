#!/bin/sh
# Checks the output of a gpumapnone run (file $1): the PASS line, no note of a
# completion detected by event query, and, when the runtime detects
# completions by pinned flags, no +gpucompletionstats line with a completion
# by event query.
out=$1
grep -q "gpumapnone PASS" "$out" || { echo "check-output: no PASS line"; exit 1; }
if grep "completion by event" "$out"; then
  echo "check-output: a completion was detected by event query"
  exit 1
fi
if grep -q "Completion detection: pinned flags" "$out"; then
  grep -q "completions: .* by pinned flag" "$out" ||
    { echo "check-output: no +gpucompletionstats lines"; exit 1; }
  if grep "completions: .* by pinned flag" "$out" | grep -v ", 0 by event query"; then
    echo "check-output: a PE counted completions by event query"
    exit 1
  fi
fi
echo "check-output: ok"
