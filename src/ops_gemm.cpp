#include "api_functions.h"

#include "kernels.h"
#include "kernels_fp4.h"
#include "kernels_quant.h"
#include "validation.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>

namespace kestrel_nvidia {

namespace {

/* Dense NVFP4 projection W4A4 prompt path thresholds. The fp4 GEMM kernel
 * tiles M by 64; below one tile the existing NVFP4 weight-only paths are
 * faster and preserve the m=1..63 behavior. n >= 64 avoids narrow grids where
 * activation quantization overhead dominates. */
constexpr uint64_t kFp4DenseMinM = 64;
constexpr uint64_t kFp4DenseMinN = 64;
constexpr uint64_t kFp4DenseKAlignment = 128;
constexpr uint64_t kFp4DenseBlockM = 64;
constexpr uint64_t kFp4DenseBlockN = 64;

bool fp4_dense_gemm_eligible(const WeightRef& weight,
                             const ViewRef& a,
                             const ViewRef& c,
                             bool has_bias,
                             float alpha,
                             float beta,
                             uint64_t m,
                             uint64_t n,
                             uint64_t k) {
    if (weight.kind != KESTREL_QUANT_NVFP4 ||
        a.dtype != KESTREL_DTYPE_BF16 || c.dtype != KESTREL_DTYPE_BF16 ||
        has_bias || alpha != 1.0f || beta != 0.0f || m < kFp4DenseMinM ||
        n < kFp4DenseMinN || (k % kFp4DenseKAlignment) != 0 ||
        (reinterpret_cast<uintptr_t>(weight.qdata) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(weight.scales) & 7u) != 0) {
        return false;
    }
    const uint64_t m_blocks = m / kFp4DenseBlockM +
                              (m % kFp4DenseBlockM != 0 ? 1u : 0u);
    const uint64_t n_blocks = n / kFp4DenseBlockN +
                              (n % kFp4DenseBlockN != 0 ? 1u : 0u);
    return m_blocks <= 65535u && n_blocks <= 0x7fffffffull;
}

bool fp4_align_up_8(uint64_t value, uint64_t* out) {
    if (value > std::numeric_limits<uint64_t>::max() - 7u) {
        return false;
    }
    *out = (value + 7u) & ~uint64_t(7u);
    return true;
}

bool fp4_workspace_layout(uint64_t m,
                          uint64_t k,
                          uint64_t* scale_offset,
                          uint64_t* globals_offset,
                          uint64_t* total_bytes) {
    uint64_t code_bytes = 0;
    uint64_t scale_bytes = 0;
    uint64_t globals_bytes = 0;
    if (checked_mul_u64(m, k / 2u, &code_bytes) != KESTREL_OK ||
        checked_mul_u64(m, k / 16u, &scale_bytes) != KESTREL_OK ||
        checked_mul_u64(m, sizeof(float), &globals_bytes) != KESTREL_OK ||
        !fp4_align_up_8(code_bytes, scale_offset)) {
        return false;
    }
    uint64_t scale_end = 0;
    if (scale_bytes > std::numeric_limits<uint64_t>::max() - *scale_offset) {
        return false;
    }
    scale_end = *scale_offset + scale_bytes;
    if (!fp4_align_up_8(scale_end, globals_offset) ||
        globals_bytes >
            std::numeric_limits<uint64_t>::max() - *globals_offset) {
        return false;
    }
    const uint64_t total = *globals_offset + globals_bytes;
    if (total > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return false;
    }
    *total_bytes = total;
    return true;
}

constexpr uint64_t kW4PrequantMinM = 64;
constexpr uint64_t kW4PrequantMinN = 2048;
constexpr uint64_t kW4PrequantMinK = 1024;
constexpr uint64_t kW4PrequantKAlignment = 64;

bool w4_prequant_gemm_eligible(const WeightRef& weight,
                               const ViewRef& a,
                               const ViewRef& c,
                               bool has_bias,
                               float alpha,
                               float beta,
                               uint64_t m,
                               uint64_t n,
                               uint64_t k) {
    if (weight.kind != KESTREL_QUANT_BLOCK_SCALED ||
        a.dtype != KESTREL_DTYPE_BF16 || c.dtype != KESTREL_DTYPE_BF16 ||
        has_bias || alpha != 1.0f || beta != 0.0f ||
        m < kW4PrequantMinM || n < kW4PrequantMinN ||
        k < kW4PrequantMinK || (k % kW4PrequantKAlignment) != 0 ||
        (reinterpret_cast<uintptr_t>(a.data) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(weight.qdata) & 7u) != 0 ||
        (reinterpret_cast<uintptr_t>(weight.scales) & 1u) != 0) {
        return false;
    }
    const uint64_t m_tiles = (m + 127u) / 128u;
    const uint64_t n_tiles = (n + 127u) / 128u;
    return m_tiles != 0 && n_tiles != 0 &&
           m_tiles <= 0x7FFFFFFFull / 8u && n_tiles <= 0x7FFFFFFFull &&
           m_tiles * n_tiles <= 0x7FFFFFFFull;
}

bool w4_prequant_workspace_layout(uint64_t m,
                                  uint64_t k,
                                  uint64_t* scale_offset,
                                  uint64_t* total_bytes) {
    uint64_t code_bytes = 0;
    uint64_t scale_elems = 0;
    uint64_t scale_bytes = 0;
    if (checked_mul_u64(m, k, &code_bytes) != KESTREL_OK ||
        checked_mul_u64(m, k / 32u, &scale_elems) != KESTREL_OK ||
        checked_mul_u64(scale_elems, sizeof(float), &scale_bytes) !=
            KESTREL_OK ||
        !fp4_align_up_8(code_bytes, scale_offset) ||
        scale_bytes >
            std::numeric_limits<uint64_t>::max() - *scale_offset) {
        return false;
    }
    const uint64_t total = *scale_offset + scale_bytes;
    if (total > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return false;
    }
    *total_bytes = total;
    return true;
}

}  // namespace

KestrelStatus api_gemm(KestrelContext* context,
                      KestrelStream* stream,
                      const KestrelGemmArgs* args) {
    return guarded([&]() -> KestrelStatus {
        KestrelStatus status = validate_context_stream(context, stream);
        if (status != KESTREL_OK) {
            return status;
        }
        if (args == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->struct_size < sizeof(KestrelGemmArgs)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->flags != 0) {
            return KESTREL_ERR_UNSUPPORTED;
        }
        if (args->weight == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        WeightRef weight;
        status = parse_weight_ref(context, args->weight, &weight);
        if (status != KESTREL_OK) {
            return status;
        }
        ViewRef a;
        ViewRef c;
        OptionalView bias_opt;
        status = parse_required_view(context, args->a, &a);
        if (status != KESTREL_OK) {
            return status;
        }
        status = parse_required_view(context, args->c, &c);
        if (status != KESTREL_OK) {
            return status;
        }
        status = parse_optional_view(context, args->bias, &bias_opt);
        if (status != KESTREL_OK) {
            return status;
        }
        status = require_float_dtype(a);
        if (status != KESTREL_OK) {
            return status;
        }
        status = require_float_dtype(c);
        if (status != KESTREL_OK) {
            return status;
        }
        if (bias_opt.has_value) {
            status = require_float_dtype(bias_opt.view);
            if (status != KESTREL_OK) {
                return status;
            }
        }
        if (a.dtype != c.dtype) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (bias_opt.has_value && bias_opt.view.dtype != a.dtype) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (a.rank != 2 || c.rank != 2) {
            return KESTREL_ERR_INVALID_ARG;
        }
        const uint64_t m = a.shape[0];
        const uint64_t k = a.shape[1];
        const uint64_t n = weight.rows;
        if (weight.cols != k) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (c.shape[0] != m || c.shape[1] != n) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (bias_opt.has_value) {
            const ViewRef& bias = bias_opt.view;
            if (bias.rank != 1 || bias.shape[0] != n) {
                return KESTREL_ERR_INVALID_ARG;
            }
        }
        if (!std::isfinite(args->alpha) || !std::isfinite(args->beta)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (m == 0 || n == 0) {
            return KESTREL_OK;
        }
        if (weight.kind == KESTREL_QUANT_NONE) {
            return launch_gemm(
                a.data, weight.values, c.data,
                bias_opt.has_value ? bias_opt.view.data : nullptr,
                bias_opt.has_value ? 1 : 0, a.dtype, m, n, k, args->alpha,
                args->beta, stream->cuda_stream);
        }
        auto launch_quantized = [&]() -> KestrelStatus {
            return launch_gemm_quantized(
                weight_desc_from_ref(weight), a.data, c.data,
                bias_opt.has_value ? bias_opt.view.data : nullptr,
                bias_opt.has_value ? 1 : 0, a.dtype, m, n, k, args->alpha,
                args->beta, stream->cuda_stream);
        };
        if (fp4_dense_gemm_eligible(weight, a, c, bias_opt.has_value,
                                    args->alpha, args->beta, m, n, k)) {
            status = activate_context(context);
            if (status != KESTREL_OK) {
                return status;
            }
            if (!fp4_mma_available()) {
                return launch_quantized();
            }
            uint64_t scale_offset = 0;
            uint64_t globals_offset = 0;
            uint64_t total_bytes = 0;
            if (!fp4_workspace_layout(m, k, &scale_offset, &globals_offset,
                                      &total_bytes)) {
                return launch_quantized();
            }
            std::unique_lock<std::mutex> lock(stream->mutex);
            void* workspace = nullptr;
            status = ensure_workspace_locked(
                stream, static_cast<size_t>(total_bytes), &workspace);
            if (status == KESTREL_ERR_UNSUPPORTED) {
                lock.unlock();
                return launch_quantized();
            }
            if (status != KESTREL_OK) {
                return status;
            }
            auto* base = static_cast<uint8_t*>(workspace);
            auto* a_codes = base;
            auto* a_scales = base + scale_offset;
            auto* a_globals = reinterpret_cast<float*>(base + globals_offset);
            status = launch_nvfp4_quantize_dense_bf16(
                a.data, a_codes, a_scales, a_globals, m, k,
                stream->cuda_stream);
            if (status == KESTREL_ERR_UNSUPPORTED) {
                status = launch_fp4_quantize_activations(
                    a.data, KESTREL_DTYPE_BF16, a_codes, a_scales, a_globals,
                    m, k, stream->cuda_stream);
            }
            if (status == KESTREL_OK) {
                const WeightDesc desc = weight_desc_from_ref(weight);
                if (m >= 128) {
                    status = launch_nvfp4_dense_gemm_128(
                        a_codes, a_scales, a_globals, desc, c.data,
                        KESTREL_DTYPE_BF16, m, n, k, stream->cuda_stream);
                    if (status == KESTREL_ERR_UNSUPPORTED) {
                        status = launch_fp4_gemm(
                            a_codes, a_scales, a_globals, desc, c.data,
                            KESTREL_DTYPE_BF16, m, n, k,
                            stream->cuda_stream);
                    }
                } else {
                    status = launch_fp4_gemm(
                        a_codes, a_scales, a_globals, desc, c.data,
                        KESTREL_DTYPE_BF16, m, n, k, stream->cuda_stream);
                }
            }
            lock.unlock();
            if (status == KESTREL_ERR_UNSUPPORTED) {
                return launch_quantized();
            }
            return status;
        }
        if (w4_prequant_gemm_eligible(weight, a, c, bias_opt.has_value,
                                      args->alpha, args->beta, m, n, k)) {
            status = activate_context(context);
            if (status != KESTREL_OK) {
                return status;
            }
            uint64_t scale_offset = 0;
            uint64_t total_bytes = 0;
            if (w4_prequant_workspace_layout(m, k, &scale_offset,
                                             &total_bytes)) {
                std::unique_lock<std::mutex> lock(stream->mutex);
                void* workspace = nullptr;
                status = ensure_workspace_locked(
                    stream, static_cast<size_t>(total_bytes), &workspace);
                if (status == KESTREL_ERR_UNSUPPORTED) {
                    lock.unlock();
                    return launch_quantized();
                }
                if (status != KESTREL_OK) {
                    return status;
                }
                auto* base = static_cast<uint8_t*>(workspace);
                void* a_codes = base;
                auto* a_scales = reinterpret_cast<float*>(base + scale_offset);
                status = launch_w4_quantize_dense_bf16(
                    a.data, a_codes, a_scales, m, k, stream->cuda_stream);
                if (status == KESTREL_OK) {
                    status = launch_w4_gemm_prequant_bf16(
                        a_codes, a_scales, weight_desc_from_ref(weight), c.data,
                        m, n, k, stream->cuda_stream);
                }
                lock.unlock();
                if (status != KESTREL_ERR_UNSUPPORTED) {
                    return status;
                }
            }
            return launch_quantized();
        }
        return launch_quantized();
    });
}

}  // namespace kestrel_nvidia
