#!/bin/bash
# apt-install.sh <package>...: apt-get update and install, with a time limit
# and one retry. On 2026-12-26 two jobs sat in "install dependencies" for
# their whole 90 minutes because the runner's Ubuntu mirror
# (azure.archive.ubuntu.com) did not answer and apt-get kept waiting. Here a
# stalled attempt ends after at most 10 minutes, and the second attempt often
# reaches a mirror that answers; if both fail the step fails within about 20
# minutes and the job can be rerun.
set -u
for try in 1 2; do
  if sudo timeout 180 apt-get update && sudo timeout 420 apt-get install -y "$@"; then
    exit 0
  fi
  echo "apt-install.sh: attempt $try failed or timed out" >&2
  [ "$try" = 2 ] || sleep 30
done
exit 1
