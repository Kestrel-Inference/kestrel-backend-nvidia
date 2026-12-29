#!/usr/bin/env bash
# Build the Kestrel NVIDIA backend plugin for one or more CUDA architectures.
#
# Architecture selection (KESTREL_NVIDIA_ARCH):
#   - Single arch:  sm_86              minimal per-release build
#   - Multi arch:   sm_86,sm_89        comma/space-separated list for
#                                      multi-GPU / mixed-card test builds
#   - Unset:        auto-detected from local GPUs via
#                   `nvidia-smi --query-gpu=compute_cap --format=csv,noheader`
# Set KESTREL_NVIDIA_ARCH explicitly when cross-compiling or when nvidia-smi is
# unavailable. The arch written to build/plugin.json always matches the
# compile-time KESTREL_NVIDIA_ARCH_STR embedded in the plugin.
# Needs a CUDA toolkit on PATH or at /usr/local/cuda (KESTREL_CUDA_ENV_SH may
# point at a CUDA environment setup script).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CUDA_ENV_SH="${KESTREL_CUDA_ENV_SH:-}"
if [[ -n "$CUDA_ENV_SH" && -f "$CUDA_ENV_SH" ]]; then
  # shellcheck disable=SC1090
  source "$CUDA_ENV_SH"
fi
if ! command -v nvcc >/dev/null 2>&1 && [[ -x /usr/local/cuda/bin/nvcc ]]; then
  export PATH="/usr/local/cuda/bin:$PATH"
  export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
fi

if ! command -v nvcc >/dev/null 2>&1; then
  echo "error: nvcc not found; install CUDA toolkit / source the CUDA environment first" >&2
  exit 1
fi

NVCC_BIN="$(command -v nvcc)"
CUDA_ROOT_DIR="$(cd "$(dirname "$NVCC_BIN")/.." && pwd)"

ARCH_LIST=""
add_arch() {
  case " $ARCH_LIST " in
    *" $1 "*) ;;
    *) ARCH_LIST="${ARCH_LIST:+$ARCH_LIST,}$1" ;;
  esac
}

ARCH_RAW="${KESTREL_NVIDIA_ARCH:-}"
if [[ -n "${ARCH_RAW//[[:space:]]/}" ]]; then
  while IFS= read -r token; do
    [[ -z "$token" ]] && continue
    if [[ ! "$token" =~ ^sm_[0-9]+[a-z]?$ ]]; then
      echo "error: invalid KESTREL_NVIDIA_ARCH entry '$token'; expected sm_<digits>[a-z] (e.g. sm_86, sm_120a) or a comma/space-separated list" >&2
      exit 1
    fi
    add_arch "$token"
  done < <(printf '%s\n' "$ARCH_RAW" | tr ',' '\n' | tr -s '[:space:]' '\n')
else
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "error: KESTREL_NVIDIA_ARCH is unset and nvidia-smi was not found;" >&2
    echo "       set KESTREL_NVIDIA_ARCH=sm_XX (or a comma-separated list such as sm_86,sm_89)" >&2
    exit 1
  fi
  if ! CAPS_RAW="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null)"; then
    echo "error: KESTREL_NVIDIA_ARCH is unset and querying GPU compute capability via nvidia-smi failed;" >&2
    echo "       set KESTREL_NVIDIA_ARCH=sm_XX (or a comma-separated list such as sm_86,sm_89)" >&2
    exit 1
  fi
  while IFS= read -r cap; do
    cap="${cap//[[:space:]]/}"
    [[ -z "$cap" ]] && continue
    if [[ "$cap" =~ ^([0-9]+)\.([0-9]+)$ ]]; then
      major="${BASH_REMATCH[1]}"
      minor="${BASH_REMATCH[2]}"
      suffix=""
      # Blackwell (12.0/12.1) block-scaled NVFP4 MMA needs the
      # architecture-specific target (sm_120a/sm_121a); a plain sm_120
      # build compiles those kernels out and silently falls back to the
      # portable path.
      if [[ "$major" == "12" && ( "$minor" == "0" || "$minor" == "1" ) ]]; then
        suffix="a"
      fi
      add_arch "sm_${major}${minor}${suffix}"
    else
      echo "warning: ignoring unrecognized compute_cap '$cap' from nvidia-smi" >&2
    fi
  done <<< "$CAPS_RAW"
  if [[ -z "$ARCH_LIST" ]]; then
    echo "error: KESTREL_NVIDIA_ARCH is unset and nvidia-smi returned no valid compute_cap values;" >&2
    echo "       set KESTREL_NVIDIA_ARCH=sm_XX (or a comma-separated list such as sm_86,sm_89)" >&2
    exit 1
  fi
  echo "auto-detected CUDA architecture(s): $ARCH_LIST"
fi

IFS=',' read -r -a ARCHS <<< "$ARCH_LIST"
GENCODE_FLAGS=()
for arch in "${ARCHS[@]}"; do
  ARCH_NUM="${arch#sm_}"
  GENCODE_FLAGS+=(-gencode "arch=compute_${ARCH_NUM},code=sm_${ARCH_NUM}")
done

cd "$SCRIPT_DIR"
mkdir -p build

SOURCES=(
  src/runtime.cpp
  src/runtime_graph.cpp
  src/validation.cpp
  src/plugin.cpp
  src/ops_basic.cpp
  src/ops_rope_kv.cpp
  src/ops_attention.cpp
  src/ops_gemm.cpp
  src/ops_sample.cpp
  src/ops_hc.cpp
  src/ops_moe.cpp
  src/ops_gdn.cpp
  src/ops_ple.cpp
  src/ops_qsa.cpp
  src/ops_dflash2.cpp
  src/ops_dflash2_fast.cpp
  src/ops_mistral5.cpp
  src/ops_glimmer.cpp
  src/ops_vision.cpp
  src/kernels_basic.cu
  src/kernels_quant.cu
  src/kernels_attention.cu
  src/kernels_sample.cu
  src/kernels_hc.cu
  src/kernels_moe.cu
  src/kernels_moe_ring.cu
  src/kernels_gdn.cu
  src/kernels_gdn_fast.cu
  src/kernels_ple.cu
  src/kernels_qsa.cu
  src/kernels_kv_int8.cu
  src/kernels_fp4.cu
  src/kernels_dflash2.cu
  src/kernels_dflash2_fast.cu
  src/kernels_mistral5_wide.cu
  src/kernels_mistral5_gdp.cu
  src/kernels_mistral5_dsa.cu
  src/kernels_mistral5_moe.cu
  src/kernels_glimmer_kv.cu
  src/kernels_glimmer_attn.cu
  src/kernels_vision.cu
)

HOST_FLAGS=(-O2)
EXTRA_FLAGS=()
LIB_DIR=""
OUTPUT=""
PLATFORM=""
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*|Windows_NT)
    PLATFORM="windows"
    LIB_DIR="$CUDA_ROOT_DIR/lib/x64"
    OUTPUT="build/kestrel_backend_nvidia_v1.dll"
    HOST_FLAGS=(-O2 -MD -EHsc -W3)
    EXTRA_FLAGS+=(-D_CRT_SECURE_NO_WARNINGS)
    ;;
  Linux)
    PLATFORM="linux"
    LIB_DIR="$CUDA_ROOT_DIR/lib64"
    if [[ ! -d "$LIB_DIR" ]]; then LIB_DIR="$CUDA_ROOT_DIR/lib"; fi
    OUTPUT="build/libkestrel_backend_nvidia_v1.so"
    HOST_FLAGS=(-O2 -fPIC)
    ;;
  *)
    echo "error: unsupported host platform $(uname -s) for the NVIDIA plugin build" >&2
    exit 1
    ;;
esac

if (( ${#ARCHS[@]} > 1 )); then
  echo "== building NVIDIA backend plugin ($ARCH_LIST cubins, $PLATFORM, multi-arch test build) =="
else
  echo "== building NVIDIA backend plugin ($ARCH_LIST cubin, $PLATFORM) =="
fi
"$NVCC_BIN" -std=c++17 -O2 --shared \
  -DKESTREL_BACKEND_PLUGIN_BUILD=1 \
  -DKESTREL_NVIDIA_ARCH_STR="\"$ARCH_LIST\"" \
  "${EXTRA_FLAGS[@]}" \
  "${GENCODE_FLAGS[@]}" \
  -cudart static \
  "-Xcompiler=$(IFS=,; echo "${HOST_FLAGS[*]}")" \
  -I"abi/include" \
  -Isrc \
  "${SOURCES[@]}" \
  -o "$OUTPUT"

# The manifest schema requires a plain library file name next to plugin.json.
# build/plugin.json is generated from the neutral plugin.json template for the
# exact arch list compiled into the plugin; the loader checks that manifest
# arch matches the plugin's embedded KESTREL_NVIDIA_ARCH_STR.
write_build_manifest() {
  local src="$SCRIPT_DIR/plugin.json"
  local dst="$SCRIPT_DIR/build/plugin.json"
  local header="$SCRIPT_DIR/abi/include/kestrel_backend_v1.h"
  local lib_name abi_major abi_minor
  if [[ ! -f "$src" ]]; then
    echo "error: manifest template not found at $src" >&2
    exit 1
  fi
  if [[ ! -f "$header" ]]; then
    echo "error: backend ABI header not found at $header" >&2
    exit 1
  fi
  abi_major="$(sed -nE 's/^#define KESTREL_BACKEND_ABI_MAJOR ([0-9]+)u.*/\1/p' "$header" | head -n1)"
  abi_minor="$(sed -nE 's/^#define KESTREL_BACKEND_ABI_MINOR ([0-9]+)u.*/\1/p' "$header" | head -n1)"
  if [[ ! "$abi_major" =~ ^[0-9]+$ || ! "$abi_minor" =~ ^[0-9]+$ ]]; then
    echo "error: failed to read ABI version constants from $header" >&2
    exit 1
  fi
  lib_name="$(basename "$OUTPUT")"
  sed -E \
    -e "s/\"arch\"[[:space:]]*:[[:space:]]*\"[^\"]*\"/\"arch\": \"$ARCH_LIST\"/" \
    -e "s/\"abiMajor\"[[:space:]]*:[[:space:]]*[0-9]+/\"abiMajor\": $abi_major/" \
    -e "s/\"abiMinor\"[[:space:]]*:[[:space:]]*[0-9]+/\"abiMinor\": $abi_minor/" \
    -e "s#\"linuxX64\"[[:space:]]*:[[:space:]]*\"[^\"]*\"#\"linuxX64\": \"libkestrel_backend_nvidia_v1.so\"#" \
    -e "s#\"linuxArm64\"[[:space:]]*:[[:space:]]*\"[^\"]*\"#\"linuxArm64\": \"libkestrel_backend_nvidia_v1.so\"#" \
    -e "s#\"windowsX64\"[[:space:]]*:[[:space:]]*\"[^\"]*\"#\"windowsX64\": \"kestrel_backend_nvidia_v1.dll\"#" \
    -e "s#\"macosArm64\"[[:space:]]*:[[:space:]]*\"[^\"]*\"#\"macosArm64\": \"libkestrel_backend_nvidia_v1.dylib\"#" \
    "$src" > "$dst"
  if ! grep -q "\"arch\": \"$ARCH_LIST\"" "$dst"; then
    echo "error: failed to write arch '$ARCH_LIST' into $dst" >&2
    exit 1
  fi
  if ! grep -q "\"abiMajor\": $abi_major" "$dst" || ! grep -q "\"abiMinor\": $abi_minor" "$dst"; then
    echo "error: failed to write ABI version $abi_major.$abi_minor into $dst" >&2
    exit 1
  fi
  echo "build manifest: $dst (arch $ARCH_LIST, ABI $abi_major.$abi_minor, library $lib_name)"
}
write_build_manifest

echo "manifest library: $SCRIPT_DIR/$OUTPUT"
echo "built: $SCRIPT_DIR/$OUTPUT"
echo "runtime note: cudart is linked statically; CUDA device driver is required."
