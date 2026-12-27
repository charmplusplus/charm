#!/bin/bash
# apt-install.sh <package>...: apt-get update and install, with time limits
# and one retry. On 2026-12-26 two jobs sat in "install dependencies" until
# their 90-minute limit: azure.archive.ubuntu.com timed out, apt-get update
# went on to archive.ubuntu.com, printed a few InRelease lines from it and
# then produced no more output. Why it stalled there is not known. Here a
# stalled update ends after 3 minutes and is tried once more; if both
# attempts fail the step fails and the job can be rerun.
#
# The download has its own, longer limit (a successful one that day took
# 10 min 39 s for 64 MB), and is separate from the install so that a limit
# reached while downloading never interrupts dpkg. -k: a program that does
# not end on SIGTERM is killed 15 s later.
set -u
attempt() {
  sudo timeout -k 15 180 apt-get update &&
    sudo timeout -k 15 900 apt-get install -y -d "$@" &&
    sudo timeout -k 15 600 apt-get -o DPkg::Lock::Timeout=60 install -y "$@"
}
for try in 1 2; do
  attempt "$@" && exit 0
  echo "apt-install.sh: attempt $try failed or timed out" >&2
  [ "$try" = 2 ] && break
  sleep 30
  # In case the install itself was interrupted.
  sudo dpkg --configure -a || true
done
exit 1
