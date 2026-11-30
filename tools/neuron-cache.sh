#!/bin/sh
# Keeps a local copy of a Neuron machine's compile cache, so that a new machine starts with the programs compiled before.
#
#   tools/neuron-cache.sh pull HOST   # HOST's cache into .neuron/cache/neuronxcc-<version>/
#   tools/neuron-cache.sh push HOST   # .neuron/cache/neuronxcc-<version>/ into HOST's cache
#
# HOST is an ssh host. <version> is the version of HOST's neuronx-cc (NEURONXCC_VERSION sets it): a cache only serves
# the compiler that wrote it. The cache on HOST is NEURON_COMPILE_CACHE_URL of the Neuron guide,
# /var/tmp/neuron-compile-cache (NEURON_CACHE_REMOTE sets it). Neither way deletes a file, and push keeps what HOST has.
# Locally the script writes only under .neuron/cache/ of the repository it is in (git-ignored).
set -eu

usage() {
  echo "usage: tools/neuron-cache.sh pull|push HOST" >&2
  exit 2
}

fail() {
  echo "neuron-cache: $*" >&2
  exit 1
}

[ $# -eq 2 ] || usage
mode=$1
host=$2
case $mode in pull | push) ;; *) usage ;; esac
case $host in '' | -*) usage ;; esac

root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel 2>/dev/null) || fail "$0 is not inside a git repository"
root=$(cd "$root" && pwd -P)
remote=${NEURON_CACHE_REMOTE:-/var/tmp/neuron-compile-cache}
printf '%s\n' "$remote" | grep -Eqx '/[A-Za-z0-9/._-]*' || fail "NEURON_CACHE_REMOTE must be an absolute path of [A-Za-z0-9/._-]"

# The compiler on PATH, else the one of the JAX environment of the AMI (the guide's), else any Neuron environment's.
version=${NEURONXCC_VERSION:-$(ssh -o BatchMode=yes "$host" \
  'for c in neuronx-cc /opt/aws_neuronx_venv_jax_*/bin/neuronx-cc /opt/aws_neuronx_venv_*/bin/neuronx-cc; do
     if command -v "$c" >/dev/null 2>&1; then "$c" --version 2>/dev/null; exit; fi
   done' | sed -n 's/.*[Vv]ersion[: ]*\([0-9][0-9.]*\(+[0-9a-f]*\)\{0,1\}\).*/\1/p' | head -n 1 || true)}
printf '%s\n' "$version" | grep -Eqx '[0-9]+(\.[0-9]+){2,3}(\+[0-9a-f]+)?' ||
  fail "no neuronx-cc version from $host (got '$version'); set NEURONXCC_VERSION"

# Each folder is made here, never followed through a link, so nothing lands outside the repository.
for d in "$root/.neuron" "$root/.neuron/cache" "$root/.neuron/cache/neuronxcc-$version"; do
  [ -L "$d" ] && fail "$d is a symbolic link"
  [ -d "$d" ] || mkdir "$d"
done
here=$root/.neuron/cache/neuronxcc-$version
[ "$(cd "$here" && pwd -P)" = "$here" ] || fail "$here leads outside the repository"
there=$remote/neuronxcc-$version

case $mode in
  pull)
    ssh -o BatchMode=yes "$host" "test -d '$there'" || {
      rmdir "$here" 2>/dev/null || true
      fail "$host has no $there"
    }
    rsync -a -e "ssh -o BatchMode=yes" "$host:$there/" "$here/"
    ;;
  push)
    [ -n "$(ls -A "$here")" ] || fail "nothing to push in $here"
    ssh -o BatchMode=yes "$host" "mkdir -p '$there'"
    rsync -a --ignore-existing -e "ssh -o BatchMode=yes" "$here/" "$host:$there/"
    ;;
esac
echo "$mode $host: $(find "$here" -maxdepth 1 -name 'MODULE_*' | wc -l | tr -d ' ') modules in $here"
