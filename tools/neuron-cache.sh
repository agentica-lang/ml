#!/bin/sh
# Keeps a local copy of a Neuron machine's compile cache, so that a new machine starts with the programs compiled before.
#
#   tools/neuron-cache.sh pull HOST   # HOST's cache into .neuron/cache/neuronxcc-<version>/
#   tools/neuron-cache.sh push HOST   # .neuron/cache/neuronxcc-<version>/ into HOST's cache
#
# HOST is an ssh host. <version> is the version of HOST's neuronx-cc (NEURONXCC_VERSION sets it): a cache only serves
# the compiler that wrote it. The cache on HOST is NEURON_COMPILE_CACHE_URL of the Neuron guide,
# /var/tmp/neuron-compile-cache (NEURON_CACHE_REMOTE sets it). Neither way deletes a file, and push keeps what HOST has.
# Locally the script writes only under .neuron/cache/ of the repository (git-ignored).
set -eu

usage() {
  echo "usage: tools/neuron-cache.sh pull|push HOST" >&2
  exit 2
}

[ $# -eq 2 ] || usage
mode=$1
host=$2
case $mode in pull | push) ;; *) usage ;; esac
case $host in '' | -*) usage ;; esac

root=$(cd "$(dirname "$0")/.." && pwd -P)
remote=${NEURON_CACHE_REMOTE:-/var/tmp/neuron-compile-cache}

version=${NEURONXCC_VERSION:-$(ssh -o BatchMode=yes "$host" \
  'for c in neuronx-cc /opt/aws_neuronx_venv_*/bin/neuronx-cc; do
     if command -v "$c" >/dev/null 2>&1; then "$c" --version 2>&1; exit; fi
   done' | grep -Eo '[0-9]+(\.[0-9]+){2,3}(\+[0-9a-f]+)?' | head -n 1 || true)}
if ! printf '%s\n' "$version" | grep -Eqx '[0-9]+(\.[0-9]+){2,3}(\+[0-9a-f]+)?'; then
  echo "neuron-cache: no neuronx-cc version from $host (got '$version'); set NEURONXCC_VERSION" >&2
  exit 1
fi

mkdir -p "$root/.neuron/cache"
cache=$(cd "$root/.neuron/cache" && pwd -P)
if [ "$cache" != "$root/.neuron/cache" ]; then
  echo "neuron-cache: $root/.neuron/cache leads outside the repository ($cache)" >&2
  exit 1
fi
here=$cache/neuronxcc-$version
there=$remote/neuronxcc-$version

case $mode in
  pull)
    mkdir -p "$here"
    rsync -a -e "ssh -o BatchMode=yes" "$host:$there/" "$here/"
    ;;
  push)
    [ -d "$here" ] || { echo "neuron-cache: no $here to push" >&2; exit 1; }
    ssh -o BatchMode=yes "$host" "mkdir -p '$there'"
    rsync -a --ignore-existing -e "ssh -o BatchMode=yes" "$here/" "$host:$there/"
    ;;
esac
echo "$mode $host: $(find "$here" -maxdepth 1 -name 'MODULE_*' | wc -l | tr -d ' ') modules in $here"
