#!/bin/sh
# Installs the Debian packages it is given, as the CI jobs do, and tries 3 times. A stalled or crawling mirror fails the
# attempt instead of hanging the job until its timeout (ml#559, ml#654): apt gives up on a connection that is silent for
# 30 s, and `timeout` ends an update or an install that is still running at its cap (apt keeps the partial downloads, so
# the next attempt resumes them).
#
# The three attempts share a budget (APT_INSTALL_BUDGET seconds, 570 by default, under the 10 minutes of the CI steps
# that call it): each gets an equal part of what is left, so a slow first attempt cannot starve the others and the script
# ends inside the step's timeout. A killed apt can leave dpkg half done, so before a retry `dpkg --configure -a` finishes
# what it began (what apt itself tells to run after an interrupted install). Raise the budget with the step's
# `timeout-minutes` to give each attempt its full 240 s; the caps are APT_UPDATE_CAP and APT_INSTALL_CAP (the
# last two, APT_RETRY_PAUSE and APT_KILL_GRACE exist for the test).
#
#   sh tools/apt-install.sh PACKAGE...
set -eu

opts="-o Acquire::Retries=3 -o Acquire::http::Timeout=30 -o Acquire::https::Timeout=30 -o DPkg::Lock::Timeout=60"
budget=${APT_INSTALL_BUDGET:-570}
update_cap=${APT_UPDATE_CAP:-180}
install_cap=${APT_INSTALL_CAP:-240}
pause=${APT_RETRY_PAUSE:-15}
grace=${APT_KILL_GRACE:-10}
start=$(date +%s)

left() { echo $((budget - ($(date +%s) - start))); }

# capped SECONDS COMMAND...: root's `timeout` runs the command, so its KILL reaches apt-get (a user's `timeout` cannot
# signal what sudo started); the cap and the grace for the KILL never go past `until`.
capped() {
  cap=$1
  shift
  room=$((until - $(date +%s) - grace))
  if [ "$room" -lt 1 ]; then return 124; fi
  if [ "$cap" -gt "$room" ]; then cap=$room; fi
  sudo timeout -k "$grace" "$cap" "$@"
}

for attempt in 1 2 3; do
  if [ "$attempt" -gt 1 ]; then
    until=$(($(date +%s) + 60 + grace))
    if [ "$until" -gt $((start + budget)) ]; then until=$((start + budget)); fi
    capped 60 dpkg --configure -a || echo "apt-install: dpkg --configure -a failed" >&2
  fi
  remaining=$((4 - attempt))
  share=$((($(left) - pause * (remaining - 1)) / remaining))
  if [ "$share" -lt $((2 * grace)) ]; then
    echo "apt-install: no time left for attempt $attempt of 3" >&2
    exit 1
  fi
  until=$(($(date +%s) + share))
  # shellcheck disable=SC2086
  if capped "$update_cap" apt-get $opts update && capped "$install_cap" apt-get $opts install -y --no-install-recommends "$@"; then
    exit 0
  fi
  echo "apt-install: attempt $attempt of 3 failed" >&2
  if [ "$attempt" -lt 3 ]; then sleep "$pause"; fi
done
exit 1
