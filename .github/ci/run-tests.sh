#!/bin/bash
# Build or test every directory in $DIRS, going on after a failure.
#
#   run-tests.sh build <label> [-- make arguments]
#   run-tests.sh test  <label> [-- make arguments]
#
# "test" runs "make -C <dir> test" under a time limit of $CI_TIMEOUT seconds
# (default 900) where timeout or gtimeout exists. One line per directory goes
# to $CI_RESULTS/results.tsv (job, label, directory, status, exit code,
# seconds), and the end of a failed directory's output to a file beside it;
# the report job of reconverse-ci.yaml reads both. Exits 1 if any directory
# failed.

mode=$1
label=$2
shift 2
if [[ ${1:-} == -- ]]; then shift; fi

out=${CI_RESULTS:-$PWD/ci-results}
mkdir -p "$out"

limit=()
target=()
if [[ $mode == test ]]; then
  target=(test)
  for t in timeout gtimeout; do
    if command -v "$t" > /dev/null 2>&1; then
      limit=("$t" "${CI_TIMEOUT:-900}")
      break
    fi
  done
fi

failed=()
for d in $DIRS; do
  log=$out/$label-${d//\//_}.log
  start=$SECONDS
  echo "::group::$label $d"
  "${limit[@]}" make -C "$d" "${target[@]}" "$@" > "$log" 2>&1 &
  pid=$!
  tail -f "$log" &
  follower=$!
  wait "$pid"
  rc=$?
  sleep 1
  kill "$follower" 2> /dev/null
  wait "$follower" 2> /dev/null
  echo "::endgroup::"
  secs=$((SECONDS - start))
  status=pass
  if [[ $rc -eq 124 ]]; then
    status=timeout
  elif [[ $rc -ne 0 ]]; then
    status=fail
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "${CI_JOB:-job}" "$label" "$d" "$status" "$rc" "$secs" >> "$out/results.tsv"
  if [[ $status == pass ]]; then
    rm -f "$log"
  else
    tail -n 200 "$log" > "$log.tail"
    mv "$log.tail" "$log"
    failed+=("$d ($status)")
    echo "::error::$label $d: $status (exit code $rc) after $secs s"
  fi
done

if [[ ${#failed[@]} -gt 0 ]]; then
  {
    echo "### $label: ${#failed[@]} failed"
    printf -- '- %s\n' "${failed[@]}"
  } >> "${GITHUB_STEP_SUMMARY:-/dev/null}"
  exit 1
fi
