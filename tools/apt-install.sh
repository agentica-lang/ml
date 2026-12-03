#!/bin/sh
# Installs the Debian packages it is given, as the CI jobs do, and tries 3 times. A stalled mirror fails the attempt
# instead of hanging the job until its timeout (ml#559): apt gives up on a connection that is silent for 30 s, and
# `timeout` ends an update that still hangs.
#
#   sh tools/apt-install.sh PACKAGE...
set -eu

opts="-o Acquire::Retries=3 -o Acquire::http::Timeout=30 -o Acquire::https::Timeout=30"
for attempt in 1 2 3; do
  # shellcheck disable=SC2086
  if timeout 180 sudo apt-get $opts update && sudo apt-get $opts install -y --no-install-recommends "$@"; then
    exit 0
  fi
  echo "apt-install: attempt $attempt of 3 failed" >&2
  if [ "$attempt" -lt 3 ]; then sleep 15; fi
done
exit 1
