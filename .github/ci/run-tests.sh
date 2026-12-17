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
# failed. With CI_PARALLEL=<n>, "build" builds n directories at a time.

mode=$1
label=$2
shift 2
if [[ ${1:-} == -- ]]; then shift; fi

if [[ -z ${DIRS// /} ]]; then
  echo "::error::run-tests.sh: no directories in DIRS (did the plan job fail?)"
  exit 1
fi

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

# Runs make in one directory; output to its log, "<exit code> <seconds>" to
# its .rc file.
run_one() {
  local d=$1 name=${1//\//_} start=$SECONDS rc=0
  "${limit[@]}" make -C "$d" "${target[@]}" "${makeargs[@]}" > "$out/$label-$name.log" 2>&1 || rc=$?
  echo "$rc $((SECONDS - start))" > "$out/$label-$name.rc"
}

# Records one finished directory.
record() {
  local d=$1 name=${1//\//_} rc=1 secs=0 status=pass
  read -r rc secs < "$out/$label-$name.rc" || rc=1
  rm -f "$out/$label-$name.rc"
  if [[ $rc -eq 124 ]]; then
    status=timeout
  elif [[ $rc -ne 0 ]]; then
    status=fail
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "${CI_JOB:-job}" "$label" "$d" "$status" "$rc" "$secs" >> "$out/results.tsv"
  if [[ $status == pass ]]; then
    rm -f "$out/$label-$name.log"
  else
    tail -n 200 "$out/$label-$name.log" > "$out/$label-$name.tail"
    mv "$out/$label-$name.tail" "$out/$label-$name.log"
    failed+=("$d ($status)")
    echo "::error::$label $d: $status (exit code $rc) after $secs s"
  fi
}

makeargs=("$@")
failed=()
if [[ $mode == build && ${CI_PARALLEL:-1} -gt 1 ]]; then
  # Builds of separate directories do not depend on each other: run
  # $CI_PARALLEL at a time, then print each one's output.
  batch=()
  flush() {
    wait
    for d in "${batch[@]}"; do
      echo "::group::$label $d"
      cat "$out/$label-${d//\//_}.log"
      echo "::endgroup::"
      record "$d"
    done
    batch=()
  }
  for d in $DIRS; do
    run_one "$d" &
    batch+=("$d")
    if [[ ${#batch[@]} -ge $CI_PARALLEL ]]; then flush; fi
  done
  if [[ ${#batch[@]} -gt 0 ]]; then flush; fi
else
  for d in $DIRS; do
    name=${d//\//_}
    start=$SECONDS
    echo "::group::$label $d"
    "${limit[@]}" make -C "$d" "${target[@]}" "${makeargs[@]}" 2>&1 | tee "$out/$label-$name.log"
    echo "${PIPESTATUS[0]} $((SECONDS - start))" > "$out/$label-$name.rc"
    echo "::endgroup::"
    record "$d"
  done
fi

if [[ ${#failed[@]} -gt 0 ]]; then
  {
    echo "### $label: ${#failed[@]} failed"
    printf -- '- %s\n' "${failed[@]}"
  } >> "${GITHUB_STEP_SUMMARY:-/dev/null}"
  exit 1
fi
