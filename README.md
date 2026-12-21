# kestrel-backend-nvidia

Native NVIDIA CUDA/C++ backend plugin for **Kestrel Inference Runtime**.

Implements Kestrel Backend Plugin ABI v1.0 and model extension tables for Qwen4,
QSA, DFlash2, Glimmer 1.5, Mistral 5 and generic vision ops. No host logic;
per-architecture builds produce minimal plugins:

```bash
# Linux/macOS (CUDA toolkit on PATH or /usr/local/cuda), e.g. RTX 3090
KESTREL_NVIDIA_ARCH=sm_86 bash build.sh
# Multi-arch test build (RTX 3090 sm_86 + RTX 4090 sm_89)
KESTREL_NVIDIA_ARCH=sm_86,sm_89 bash build.sh
# Windows Git Bash: optionally source a CUDA env script first
KESTREL_CUDA_ENV_SH=/path/to/cuda/env.sh KESTREL_NVIDIA_ARCH=sm_75 bash build.sh
```

Output: `build/kestrel_backend_nvidia_v1.{dll,so,dylib}` plus generated
`build/plugin.json` matching the compiled architecture and ABI 1.0.

ABI headers used for standalone builds are pinned under `abi/include/` (synced
from `kestrel-core` v1.0.0 contracts).

Run `KESTREL_NVIDIA_ARCH=sm_75 bash lint.sh` with one target architecture at
a time. The script checks every C++ and CUDA translation unit and treats
selected analyzer, correctness and performance diagnostics as errors.
Set `CLANG_TIDY` if clang-tidy is outside PATH. The script uses the same
`KESTREL_CUDA_ENV_SH` as the build. Verified with LLVM 23 and CUDA 13.5.

Verify with a matching `kestrel-core` build:

```bash
kestrel conformance --plugin build/kestrel_backend_nvidia_v1.dll
```

Identity: `name=kestrel-backend-nvidia`, `pluginVersion=1.0.0`, `abiMajor=1`,
`abiMinor=0`, vendor `nvidia`.

## NVFP4 kernel checks

Aligned FP16 and BF16 single-row projections decode one scale group per
lane and accumulate in FP32. On builds targeting only SM80 or newer,
eligible multi-row BF16 projections unpack E2M1 codes with E4M3 scales
into BF16 fragments for Tensor Core MMA. They apply the tensor multiplier
after FP32 accumulation. This changes reduction order. Other shapes, bias
and unsupported scale combinations use the portable path.

When M is a multiple of 32 and both N and K are at least 4096, the BF16
MMA path reuses each unpacked weight fragment across 32 input rows.
Smaller projections and partial batches keep the 8- or 16-row path.

Run the standalone checks on an SM120 device in addition to conformance.
They cover packed code and scale decoding, all three MMA tile sizes,
partial tiles, multi-tile batches and a scalar dequantization reference.
`nvfp4_prefill` forces both 16- and 32-row kernels on the same inputs,
checks their BF16 outputs bit for bit, and reports the median GPU time
over 11 alternating pairs of six launches after warmup. The narrow
256-channel case measures the cost of forcing wide tiles where the
dispatcher keeps the 16-row path.

```bash
set -eu
out=$(mktemp -d)
for name in nvfp4_decode nvfp4_mma nvfp4_prefill; do
  nvcc -O2 -std=c++17 -arch=sm_120 '-DKESTREL_NVIDIA_ARCH_STR="sm_120"' \
    -Iabi/include -Isrc "tests/$name.cu" -o "$out/$name"
  "$out/$name"
done
```

## NVFP4 expert uploads

Large pageable NVFP4 transfers use 128 KiB chunks to overlap driver
staging with PCIe traffic. Pinned buffers keep one DMA submission per
segment. The plugin validates the complete batch before copying and drains
the stream once on return, including failures after submission.

On Linux, the following check uses the built plugin. It reads back the
packed bytes, group scales and FP32 scale trailers, checks a partial final
chunk and rejects an invalid last entry without changing earlier slots.
It reports elapsed host time including synchronization for one, four and
eight experts of 1,769,480 bytes each. Each case runs ten warmups and
100 measured uploads with pageable or pinned matrix data.

```bash
out=$(mktemp -d)
nvcc -O2 -std=c++17 -arch=sm_120 '-DKESTREL_NVIDIA_ARCH_STR="sm_120"' \
  -Iabi/include -Isrc tests/nvfp4_expert_upload.cu -Lbuild \
  -lkestrel_backend_nvidia_v1 -o "$out/upload"
LD_LIBRARY_PATH="$PWD/build:${LD_LIBRARY_PATH:-}" "$out/upload"
```

For single-sequence Glimmer BF16 queries with W4 KV, 128-channel heads and
16-token blocks, short batches split the visible history across eight warps.
Partial softmax results are merged in FP32. Larger batches use one warp per
query and head. Reduction order can change rounding. The glimmer_w4 test
checks both variants against a host reference on permuted pages, including
one-token windows and partially empty partitions.
