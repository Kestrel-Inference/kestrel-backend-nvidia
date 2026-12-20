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
