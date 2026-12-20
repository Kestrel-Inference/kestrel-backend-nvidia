# kestrel-backend-nvidia

本仓实现原生 C++/CUDA 算子。只在这里处理设备架构、流和内核布局。按目标架构构建，核对 abi/include 与核心的公开头，检查实际设备的能力报告。

仅对接 Kestrel v1.0 C ABI，版本和能力不符直接报错。禁止透传异常、panic 或语言运行时类型。通用策略放回核心。热路径不读环境变量，禁止 Python 和 libtorch。保护用户改动，权重、缓存和产物留在仓外。

按目标设备设置 KESTREL_NVIDIA_ARCH。运行 `bash lint.sh` 检查 C++ 和 CUDA，再用 `bash build.sh` 构建并运行匹配的 `kestrel conformance --plugin build/plugin.json` 验收。
同级有 kestrel-core 时遵循其 AGENTS.md，从核心目录执行 `bash scripts/check.sh --all`。按实际运行报告测试、设备、跳过项和未验证能力。
