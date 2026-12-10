#!/bin/sh
# Installs the Debian packages it is given, as the CI jobs do, and tries 3 times. A stalled or crawling mirror fails the
# attempt instead of hanging the job until its timeout (ml#559, ml#654): apt gives up on a connection that is silent for
# 30 s, and `timeout` ends an update or an install that is still running at its cap (apt keeps the partial downloads, so
# the next attempt resumes them).
#
# The three attempts share a budget (APT_INSTALL_BUDGET seconds, 570 by default, under the 10 minutes of the CI steps
# that call it). An attempt may use all the time left except what the attempts after it need: APT_MIN_ATTEMPT seconds
# (120) each and the pause between them (15). With the defaults the first attempt gets up to 300 s: its install is cut at
# 240 s (APT_INSTALL_CAP), or at 300 s minus the 10 s grace and the time `update` took, whichever comes first. If it
# used all of that, the second gets about 120 s and the third what is left (also about 120 s), so their installs are cut
# at about 90 s each; they resume the partial downloads. A healthy install (the slowest green runs took about 180 s) is
# not cut. The script always ends inside the budget, so inside the step's `timeout-minutes`.
#
# Some runners of the ubuntu-26.04 image 20261207.23 come up with an empty /etc/apt/sources.list.d/ubuntu.sources
# (actions/runner-images#15501), so `apt-get update` reads only packages.microsoft.com and no Ubuntu package has a
# candidate. When no Ubuntu archive or mirror source is configured, the script writes one for the running release first.
#
# A killed apt can leave dpkg half done, so before a retry `dpkg --configure -a` finishes what it began (what apt itself
# tells to run after an interrupted install). `timeout` runs as root, under sudo, so its KILL can reach apt-get.
#
#   sh tools/apt-install.sh PACKAGE...
#
# The caps are APT_UPDATE_CAP (180) and APT_INSTALL_CAP (240); APT_MIN_ATTEMPT, APT_RETRY_PAUSE, APT_KILL_GRACE, APT_ETC
# and APT_OS_RELEASE exist for the test.
set -eu

opts="-o Acquire::Retries=3 -o Acquire::http::Timeout=30 -o Acquire::https::Timeout=30 -o DPkg::Lock::Timeout=60"
budget=${APT_INSTALL_BUDGET:-570}
update_cap=${APT_UPDATE_CAP:-180}
install_cap=${APT_INSTALL_CAP:-240}
min_attempt=${APT_MIN_ATTEMPT:-120}
pause=${APT_RETRY_PAUSE:-15}
grace=${APT_KILL_GRACE:-10}
etc=${APT_ETC:-/etc/apt}
os_release=${APT_OS_RELEASE:-/etc/os-release}
start=$(date +%s)

left() { echo $((budget - ($(date +%s) - start))); }

# ensure_archive: writes a deb822 source for the running release unless an Ubuntu archive or mirror list is configured.
ensure_archive() {
  if grep -Ehs '(archive|ports|security)\.ubuntu\.com|apt-mirrors' "$etc/sources.list" "$etc"/sources.list.d/* |
    grep -vq '^[[:space:]]*#'; then
    return 0
  fi
  codename=$(. "$os_release" && echo "${VERSION_CODENAME:-}")
  if [ -z "$codename" ]; then
    echo "apt-install: no Ubuntu archive source and no VERSION_CODENAME in $os_release" >&2
    return 0
  fi
  case $(uname -m) in
    x86_64) uri=http://archive.ubuntu.com/ubuntu ;;
    *) uri=http://ports.ubuntu.com/ubuntu-ports ;;
  esac
  echo "apt-install: no Ubuntu archive source configured, adding $uri $codename"
  printf 'Types: deb\nURIs: %s\nSuites: %s %s-updates %s-security\nComponents: main universe\nSigned-By: %s\n' \
    "$uri" "$codename" "$codename" "$codename" /usr/share/keyrings/ubuntu-archive-keyring.gpg |
    sudo tee "$etc/sources.list.d/ubuntu-archive.sources" >/dev/null
}

# capped SECONDS COMMAND...: the command as root, with no questions from dpkg, under root's `timeout` (a user's `timeout`
# cannot signal what sudo started); the cap and the grace for the KILL never go past `deadline`.
capped() {
  cap=$1
  shift
  room=$((deadline - $(date +%s) - grace))
  if [ "$room" -lt 1 ]; then return 124; fi
  if [ "$cap" -gt "$room" ]; then cap=$room; fi
  sudo env DEBIAN_FRONTEND=noninteractive timeout -k "$grace" "$cap" "$@"
}

ensure_archive

for attempt in 1 2 3; do
  if [ "$attempt" -gt 1 ]; then
    deadline=$(($(date +%s) + 60 + grace))
    if [ "$deadline" -gt $((start + budget)) ]; then deadline=$((start + budget)); fi
    capped 60 dpkg --configure -a || echo "apt-install: dpkg --configure -a failed" >&2
  fi
  later=$((3 - attempt))
  share=$(($(left) - later * (pause + min_attempt)))
  full=$((update_cap + install_cap + 2 * grace))
  if [ "$later" -eq 0 ]; then share=$(left); fi
  if [ "$share" -gt "$full" ]; then share=$full; fi
  if [ "$share" -lt $((2 * grace)) ]; then
    echo "apt-install: no time left for attempt $attempt of 3" >&2
    exit 1
  fi
  deadline=$(($(date +%s) + share))
  # shellcheck disable=SC2086
  if capped "$update_cap" apt-get $opts update && capped "$install_cap" apt-get $opts install -y --no-install-recommends "$@"; then
    exit 0
  fi
  echo "apt-install: attempt $attempt of 3 failed" >&2
  if [ "$attempt" -lt 3 ]; then sleep "$pause"; fi
done
exit 1
