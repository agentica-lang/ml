#!/bin/sh
# Builds the pinned ggml submodule (`third_party/ggml`) that the native `ggml`
# module links, and prints the environment it needs.
#
# Linux x86_64 and aarch64 (the Vulkan build: x86_64 only).
#
# Usage, from anywhere, in the shell that then runs agentica:
#
#   eval "$(sh tools/build-engine.sh | grep '^export ')"          # CPU only (CI)
#   eval "$(sh tools/build-engine.sh vulkan | grep '^export ')"   # CPU + Vulkan
#   eval "$(sh tools/build-engine.sh cuda | grep '^export ')"     # CPU + CUDA (needs a CUDA toolkit)
#   JOBS=2 sh tools/build-engine.sh vulkan                        # parallel jobs
#   ENGINE_REBUILD=1 sh tools/build-engine.sh vulkan              # ignore the cache
#
# ggml is the pinned submodule and nothing else: no source is copied into the
# package. The build trees land in `third_party/ggml/build-tensor-<action>`
# (ignored by ggml's own .gitignore), but what the
# module links lives outside the checkout, in a cache shared by every
# worktree:
#
#   ${AGENTICA_ML_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/agentica-ml}/ggml/<key>/
#
# The key is the ggml commit, the action, a hash of the cmake flags and a hash
# of the `cc` and `c++` versions (on aarch64, where ggml builds for the CPU it
# runs on, also a hash of that CPU's part and features). The entry holds ggml's
# static archives (the Vulkan one with its shaders already compiled in) and
# `libtensor_ggml.a`, so
# it needs nothing from a build tree. A hit builds nothing: the same pinned
# ggml is never compiled twice. A miss builds in the tree (through ccache when
# it is on PATH) and then publishes the entry whole (a temp dir, then `mv`),
# under a lock per key, so two scripts that need the same entry build it once.
# `ENGINE_REBUILD=1` wipes the tree and rebuilds the entry. An inherited `CC` or
# `CXX` (`tools/build-torch.sh` sets `CC=g++` for the torch module) is ignored
# here: ggml is configured and built with the default `cc` and `c++`, so the
# key and the entry are the same whether or not torch was set up first.
#
# The module's build table names one library, `tensor_ggml`. This script
# writes it into the cache entry as a GNU ld linker script that lists ggml's
# static archives: the CPU entry lists ggml, ggml-cpu and ggml-base; the Vulkan
# entry adds ggml-vulkan and the Vulkan loader; the CUDA entry adds ggml-cuda
# and the CUDA runtime, cuBLAS and the driver stub. So one `agentica.toml` links
# either entry, CI needs no Vulkan, and the C module picks Vulkan up through
# ggml's backend registry at run time (no `#ifdef`). The entries have
# different `LIBRARY_PATH`s, so the package cache keeps one module per entry.
#
# The Vulkan build needs the Vulkan headers and loader (`libvulkan-dev`),
# `glslc` and `SPIRV-Headers`, looked for in `$VULKAN_SDK`, then
# `$HOME/.local/vulkan-sdk/usr`, then `/usr`. Missing ones are listed and the
# script exits 1.
#
# The CUDA build needs a CUDA toolkit (`nvcc`, cuBLAS) in `$CUDA_HOME`
# (default `/usr/local/cuda`); `CUDA_ARCHS` optionally pins
# `CMAKE_CUDA_ARCHITECTURES` (e.g. `89` for an RTX 40xx). On aarch64 the same
# flags apply (the CUDA build is unverified there); the Vulkan build is x86_64 only.
#
# It prints:
#
#   export C_INCLUDE_PATH="third_party/ggml/include:..."      ggml's headers (gcc)
#   export CPLUS_INCLUDE_PATH="third_party/ggml/include:..."  the same for g++, which
#                                                             tools/build-torch.sh makes CC
#   export LIBRARY_PATH="<cache>/ggml/<key>:..."              libtensor_ggml.a
set -eu

action=${1:-cpu}
case "$action" in
  cpu | vulkan | cuda) ;;
  *)
    echo "build-engine.sh: unknown argument '$action' (cpu, vulkan or cuda)" >&2
    exit 2
    ;;
esac

# The linker script below is GNU ld's.
machine="$(uname -s)/$(uname -m)"
case "$machine" in
  Linux/x86_64 | Linux/aarch64) ;;
  *)
    echo "build-engine.sh: Linux x86_64 or aarch64 only, got $machine" >&2
    exit 1
    ;;
esac

here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
root=$(CDPATH= cd -- "$here/../.." && pwd)
engine="$root/third_party/ggml"
build="$engine/build-tensor-$action"
jobs=${JOBS:-$(nproc 2> /dev/null || sysctl -n hw.ncpu 2> /dev/null || echo 4)}

[ -f "$engine/CMakeLists.txt" ] || {
  echo "build-engine.sh: no ggml at third_party/ggml (git submodule update --init third_party/ggml)" >&2
  exit 1
}

# On x86-64, GGML_NATIVE=OFF pins the instruction set to AVX2/FMA/F16C, so every
# AVX2 machine gets the same build. On aarch64 there is no such common floor
# (NEON everywhere, SVE and i8mm only from Graviton3 and Neoverse N2/V1 on), so
# GGML_NATIVE=ON lets ggml pick what the building machine has, and the cache key
# below names that CPU. GGML_OPENMP=OFF keeps ggml's own threads.
# GGML_LLAMAFILE=ON builds llamafile's sgemm, ggml's register-blocked F32 matmul for the CPU: it is off outside
# llama.cpp, and without it an F32 matmul is a row of dot products (about 70 GFLOPS here against 100 to 140).
case "$machine" in
  Linux/aarch64) native=ON ;;
  *) native=OFF ;;
esac
flags="-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DGGML_NATIVE=$native -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=ON -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF"
targets="ggml ggml-base ggml-cpu"
vulkan_lib=
cuda_home=
cuda_libs=

if [ "$action" = vulkan ]; then
  [ "$machine" = Linux/x86_64 ] || {
    echo "build-engine.sh: the Vulkan build is Linux x86_64 only; on $machine use the CPU build" >&2
    exit 1
  }
  sdk=
  for candidate in "${VULKAN_SDK:-}" "$HOME/.local/vulkan-sdk/usr" /usr; do
    if [ -n "$candidate" ] && [ -f "$candidate/include/vulkan/vulkan.h" ] && [ -d "$candidate/share/cmake/SPIRV-Headers" ]; then
      sdk=$candidate
      break
    fi
  done

  glslc=$(command -v glslc 2> /dev/null || true)
  if [ -z "$glslc" ] && [ -n "$sdk" ] && [ -x "$sdk/bin/glslc" ]; then
    glslc="$sdk/bin/glslc"
  fi

  for candidate in "$sdk/lib" "$sdk/lib/x86_64-linux-gnu" /usr/lib/x86_64-linux-gnu /usr/lib; do
    if [ -n "$sdk" ] && [ -f "$candidate/libvulkan.so" ]; then
      vulkan_lib="$candidate/libvulkan.so"
      break
    fi
  done

  if [ -z "$sdk" ] || [ -z "$glslc" ] || [ -z "$vulkan_lib" ]; then
    echo "build-engine.sh: ggml's Vulkan backend needs the Vulkan headers and loader, glslc and SPIRV-Headers" >&2
    echo "  (looked for include/vulkan/vulkan.h, share/cmake/SPIRV-Headers and lib/libvulkan.so in \$VULKAN_SDK," >&2
    echo "   $HOME/.local/vulkan-sdk/usr and /usr, and for glslc on PATH and in their bin/)" >&2
    echo "  a distribution has them in libvulkan-dev, glslc and spirv-headers" >&2
    exit 1
  fi

  # glslc needs the SDK's libshaderc at run time.
  VULKAN_SDK=$sdk
  PATH="$sdk/bin:$PATH"
  LD_LIBRARY_PATH="$sdk/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export VULKAN_SDK PATH LD_LIBRARY_PATH
  flags="$flags -DGGML_VULKAN=ON -DCMAKE_PREFIX_PATH=$sdk"
  targets="$targets ggml-vulkan"
elif [ "$action" = cuda ]; then
  cuda_home=${CUDA_HOME:-/usr/local/cuda}
  [ -x "$cuda_home/bin/nvcc" ] || {
    echo "build-engine.sh: ggml's CUDA backend needs the CUDA toolkit (nvcc)" >&2
    echo "  (looked for $cuda_home/bin/nvcc; set CUDA_HOME to the toolkit, e.g. /opt/cuda)" >&2
    exit 1
  }
  for lib in cudart cublas cublasLt; do
    [ -f "$cuda_home/lib64/lib$lib.so" ] || {
      echo "build-engine.sh: no $cuda_home/lib64/lib$lib.so (the CUDA toolkit is incomplete)" >&2
      exit 1
    }
    cuda_libs="$cuda_libs $cuda_home/lib64/lib$lib.so"
  done
  [ -f "$cuda_home/lib64/stubs/libcuda.so" ] || {
    echo "build-engine.sh: no $cuda_home/lib64/stubs/libcuda.so (the CUDA toolkit is incomplete)" >&2
    exit 1
  }
  cuda_libs="$cuda_libs $cuda_home/lib64/stubs/libcuda.so"
  # GGML_CUDA_NCCL=OFF: every graph here runs on one backend, so NCCL's multi-GPU
  # collectives inside ggml are never used, and off keeps the cache entry the same
  # on machines with and without NCCL. CUDA_ARCHS pins the GPU architectures
  # (75 for a T4, 89 for an RTX 40xx); unset, ggml's defaults for the toolkit apply.
  flags="$flags -DGGML_VULKAN=OFF -DGGML_CUDA=ON -DGGML_CUDA_NCCL=OFF -DCUDAToolkit_ROOT=$cuda_home -DCMAKE_CUDA_COMPILER=$cuda_home/bin/nvcc"
  if [ -n "${CUDA_ARCHS:-}" ]; then
    flags="$flags -DCMAKE_CUDA_ARCHITECTURES=$CUDA_ARCHS"
  fi
  targets="$targets ggml-cuda"
else
  flags="$flags -DGGML_VULKAN=OFF"
fi

rev=$(git -C "$engine" rev-parse HEAD 2> /dev/null || true)
[ -n "$rev" ] || {
  echo "build-engine.sh: cannot read the ggml commit of third_party/ggml" >&2
  exit 1
}
short_hash() { sha256sum | cut -c1-8; }
flags_hash=$(printf 'v1 %s' "$flags" | short_hash)
cc_hash=$({ cc --version | head -n 1; c++ --version | head -n 1; } 2> /dev/null | short_hash)
key="$(printf '%s' "$rev" | cut -c1-12)-$action-$flags_hash-$cc_hash"
# A CUDA entry is also tied to the toolkit: another nvcc (a different CUDA major)
# with the same flags would otherwise hit the entry built by the first.
if [ "$action" = cuda ]; then
  nvcc_hash=$("$cuda_home/bin/nvcc" --version 2> /dev/null | grep -E 'release' | head -n 1 | short_hash)
  key="$key-$nvcc_hash"
fi
# A native build runs only on CPUs with the features of the one that built it (an
# entry copied to an older machine would die with SIGILL), so the key of an
# aarch64 entry holds the implementer, part and feature flags of the first core.
if [ "$native" = ON ]; then
  cpu_hash=$(grep -E '^(CPU implementer|CPU part|Features)' /proc/cpuinfo | head -n 3 | short_hash)
  key="$key-$cpu_hash"
fi
cache="${AGENTICA_ML_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/agentica-ml}/ggml"
entry="$cache/$key"

print_exports() {
  echo "ggml $action build: $entry"
  echo "export C_INCLUDE_PATH=\"$engine/include\${C_INCLUDE_PATH:+:\$C_INCLUDE_PATH}\""
  echo "export CPLUS_INCLUDE_PATH=\"$engine/include\${CPLUS_INCLUDE_PATH:+:\$CPLUS_INCLUDE_PATH}\""
  echo "export LIBRARY_PATH=\"$entry\${LIBRARY_PATH:+:\$LIBRARY_PATH}\""
  # The CUDA entry links the toolkit's shared libraries by absolute path, but
  # they in turn need their own (libcudart needs nothing, libcuda resolves to
  # the driver's); say where they live so run time finds them anywhere.
  if [ "$action" = cuda ]; then
    echo "export LD_LIBRARY_PATH=\"$cuda_home/lib64\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}\""
  fi
}

# One lock per key, held to the end: a second script waits, then hits.
mkdir -p "$cache"
exec 9> "$cache/$key.lock"
flock 9

if [ -z "${ENGINE_REBUILD:-}" ] && [ -f "$entry/libtensor_ggml.a" ]; then
  echo "ggml $action: cache hit $key" >&2
  print_exports
  exit 0
fi

if [ -n "${ENGINE_REBUILD:-}" ]; then
  rm -rf "$build"
fi
if command -v ccache > /dev/null 2>&1; then
  flags="$flags -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache"
fi

mkdir -p "$build"
# shellcheck disable=SC2086
env -u CC -u CXX cmake -S "$engine" -B "$build" $flags > "$build/configure.log" 2>&1 || {
  echo "build-engine.sh: the $action configure failed; its log:" >&2
  tail -20 "$build/configure.log" >&2
  exit 1
}
# shellcheck disable=SC2086
env -u CC -u CXX cmake --build "$build" --target $targets -j"$jobs" >&2

tmp=$(mktemp -d "$cache/.tmp-XXXXXX")
chmod 755 "$tmp"
trap 'rm -rf "$tmp"' EXIT

archive() {
  found=$(find "$build/src" -name "lib$1.a" | head -n 1)
  [ -n "$found" ] || {
    echo "build-engine.sh: no lib$1.a under $build/src" >&2
    exit 1
  }
  cp "$found" "$tmp/lib$1.a"
  printf '%s' "$entry/lib$1.a"
}

libs="$(archive ggml) $(archive ggml-cpu) $(archive ggml-base)"
if [ "$action" = vulkan ]; then
  libs="$libs $(archive ggml-vulkan) $vulkan_lib"
elif [ "$action" = cuda ]; then
  libs="$libs $(archive ggml-cuda) $cuda_libs"
fi
printf '/* ggml for the tensor/ native module: tools/build-engine.sh %s */\nGROUP ( %s )\n' "$action" "$libs" > "$tmp/libtensor_ggml.a"

rm -rf "$entry.old"
[ ! -d "$entry" ] || mv "$entry" "$entry.old"
mv "$tmp" "$entry"
rm -rf "$entry.old"
print_exports
