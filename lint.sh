#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -n "${KESTREL_CUDA_ENV_SH:-}" ]]; then
  source "$KESTREL_CUDA_ENV_SH"
fi
tidy=${CLANG_TIDY:-clang-tidy}
if ! command -v "$tidy" >/dev/null; then
  echo 'clang-tidy not found. Set CLANG_TIDY to the executable.' >&2
  exit 1
fi
cuda=${CUDA_PATH:-${CUDA_HOME:-}}
if [[ -z "$cuda" ]]; then
  cuda=$(cd "$(dirname "$(command -v nvcc)")/.." && pwd)
fi
arch=${KESTREL_NVIDIA_ARCH:-}
if [[ -z "$arch" ]]; then
  cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | tr -d '\r' | sed -n '1p')
  arch="sm_${cap/./}"
fi
[[ "$arch" =~ ^sm_[0-9]+[a-z]?$ ]] || { echo 'Set one KESTREL_NVIDIA_ARCH, e.g. sm_75 or sm_120a' >&2; exit 2; }

checks=(
  '-*' 'clang-analyzer-core.*' 'clang-analyzer-cplusplus.*'
  bugprone-use-after-move bugprone-sizeof-expression bugprone-suspicious-memset-usage
  bugprone-undefined-memory-manipulation bugprone-integer-division
  bugprone-multiple-statement-macro bugprone-misplaced-widening-cast
  bugprone-infinite-loop bugprone-assert-side-effect
  performance-unnecessary-copy-initialization performance-for-range-copy
)
flags=(-std=c++17 -DKESTREL_BACKEND_PLUGIN_BUILD=1 "-DKESTREL_NVIDIA_ARCH_STR=\"$arch\""
       -Iabi/include -Isrc -isystem "$cuda/include" "--cuda-path=$cuda" "--cuda-gpu-arch=$arch")
sources=(src/*.cpp src/*.cu)
echo "clang-tidy: ${#sources[@]} C++ and CUDA sources ($arch)"
# Bound concurrent CUDA frontends to keep memory use predictable.
pids=()
for ((i=0; i<4; i++)); do
  batch=()
  for ((j=i; j<${#sources[@]}; j+=4)); do batch+=("${sources[j]}"); done
  "$tidy" --quiet "--checks=$(IFS=,; echo "${checks[*]}")" --warnings-as-errors='*' \
    "${batch[@]}" -- "${flags[@]}" &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
