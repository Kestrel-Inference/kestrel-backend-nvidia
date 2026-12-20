#ifndef KESTREL_NVIDIA_NATIVE_QUANT_H
#define KESTREL_NVIDIA_NATIVE_QUANT_H

#include "kestrel_backend_v1.h"

#include <cstdint>
#include <limits>

namespace kestrel_nvidia {

/* Returns whether `kind` is a native GGUF/OCP MX raw-block quant kind
 * implemented by this plugin and reports its block geometry. */
inline bool native_quant_block_info(uint32_t kind,
                                    uint32_t* out_block_elements,
                                    uint32_t* out_block_bytes) {
    uint32_t elements = 0;
    uint32_t bytes = 0;
    switch (kind) {
        case KESTREL_QUANT_GGUF_Q4_0:
            elements = 32;
            bytes = 18;
            break;
        case KESTREL_QUANT_GGUF_Q4_1:
            elements = 32;
            bytes = 20;
            break;
        case KESTREL_QUANT_GGUF_Q5_0:
            elements = 32;
            bytes = 22;
            break;
        case KESTREL_QUANT_GGUF_Q5_1:
            elements = 32;
            bytes = 24;
            break;
        case KESTREL_QUANT_GGUF_Q8_0:
            elements = 32;
            bytes = 34;
            break;
        case KESTREL_QUANT_GGUF_Q8_1:
            elements = 32;
            bytes = 36;
            break;
        case KESTREL_QUANT_GGUF_Q2_K:
            elements = 256;
            bytes = 84;
            break;
        case KESTREL_QUANT_GGUF_Q3_K:
            elements = 256;
            bytes = 110;
            break;
        case KESTREL_QUANT_GGUF_Q4_K:
            elements = 256;
            bytes = 144;
            break;
        case KESTREL_QUANT_GGUF_Q5_K:
            elements = 256;
            bytes = 176;
            break;
        case KESTREL_QUANT_GGUF_Q6_K:
            elements = 256;
            bytes = 210;
            break;
        case KESTREL_QUANT_GGUF_Q8_K:
            elements = 256;
            bytes = 292;
            break;
        case KESTREL_QUANT_GGUF_IQ4_NL:
            elements = 32;
            bytes = 18;
            break;
        case KESTREL_QUANT_GGUF_IQ4_XS:
            elements = 256;
            bytes = 136;
            break;
        case KESTREL_QUANT_GGUF_IQ3_XXS:
            elements = 256;
            bytes = 98;
            break;
        case KESTREL_QUANT_GGUF_IQ3_S:
            elements = 256;
            bytes = 110;
            break;
        case KESTREL_QUANT_GGUF_IQ2_XXS:
            elements = 256;
            bytes = 66;
            break;
        case KESTREL_QUANT_GGUF_IQ2_XS:
            elements = 256;
            bytes = 74;
            break;
        case KESTREL_QUANT_GGUF_IQ2_S:
            elements = 256;
            bytes = 82;
            break;
        case KESTREL_QUANT_GGUF_IQ1_S:
            elements = 256;
            bytes = 66;
            break;
        case KESTREL_QUANT_GGUF_IQ1_M:
            elements = 256;
            bytes = 56;
            break;
        case KESTREL_QUANT_MXFP4:
            elements = 32;
            bytes = 17;
            break;
        case KESTREL_QUANT_MXFP8_E4M3:
            elements = 32;
            bytes = 33;
            break;
        case KESTREL_QUANT_MXFP8_E5M2:
            elements = 32;
            bytes = 33;
            break;
        default:
            return false;
    }
    if (out_block_elements != nullptr) {
        *out_block_elements = elements;
    }
    if (out_block_bytes != nullptr) {
        *out_block_bytes = bytes;
    }
    return true;
}

inline bool is_nvfp4_quant_kind(uint32_t kind) {
    return kind == KESTREL_QUANT_NVFP4;
}

/* Exact canonical NVFP4 lengths for `[rows, cols]`: data bytes (raw E2M1
 * nibbles) and E4M3 scale bytes WITHOUT the canonical host trailing 4-byte
 * global scale (global scale is carried separately by prepared weights/pools). */
inline KestrelStatus nvfp4_quant_matrix_bytes(uint64_t rows,
                                             uint64_t cols,
                                             uint64_t* out_data_bytes,
                                             uint64_t* out_scale_bytes) {
    if (out_data_bytes == nullptr || out_scale_bytes == nullptr) {
        return KESTREL_ERR_INVALID_ARG;
    }
    *out_data_bytes = 0;
    *out_scale_bytes = 0;
    if (rows == 0 || cols == 0 || (cols % 16u) != 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
    if (rows > max_u64 / cols) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t numel = rows * cols;
    if ((numel % 2u) != 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t groups_per_row = cols / 16u;
    if (rows > max_u64 / groups_per_row) {
        return KESTREL_ERR_INVALID_ARG;
    }
    *out_data_bytes = numel / 2u;
    *out_scale_bytes = rows * groups_per_row;
    return KESTREL_OK;
}

/* Canonical host scales length (E4M3 groups plus trailing 4-byte global). */
inline KestrelStatus nvfp4_host_scales_bytes(uint64_t rows,
                                             uint64_t cols,
                                             uint64_t* out_bytes) {
    if (out_bytes == nullptr) {
        return KESTREL_ERR_INVALID_ARG;
    }
    uint64_t data_bytes = 0;
    uint64_t scale_bytes = 0;
    KestrelStatus status =
        nvfp4_quant_matrix_bytes(rows, cols, &data_bytes, &scale_bytes);
    if (status != KESTREL_OK) {
        return status;
    }
    if (scale_bytes > std::numeric_limits<uint64_t>::max() - 4u) {
        return KESTREL_ERR_INVALID_ARG;
    }
    *out_bytes = scale_bytes + 4u;
    return KESTREL_OK;
}

inline bool is_native_quant_kind(uint32_t kind) {
    uint32_t elements = 0;
    uint32_t bytes = 0;
    return native_quant_block_info(kind, &elements, &bytes);
}

inline constexpr uint64_t kNativeQuantMask =
    KESTREL_QUANT_BIT(KESTREL_QUANT_GGUF_Q4_0) |
    KESTREL_QUANT_BIT(KESTREL_QUANT_GGUF_Q4_1) |
    KESTREL_QUANT_BIT(KESTREL_QUANT_GGUF_Q5_0) |
    KESTREL_QUANT_BIT(KESTREL_QUANT_GGUF_Q5_1) |
    KESTREL_QUANT_BIT(KESTREL_QUANT_GGUF_Q8_0) |
    KESTREL_QUANT_BIT(KESTREL_QUANT_GGUF_Q8_1) |
    KESTREL_QUANT_BIT(KESTREL_QUANT_GGUF_Q2_K) |
    KESTREL_QUANT_BIT(KESTREL_QUANT_GGUF_Q3_K) |
    KESTREL_QUANT_BIT(KESTREL_QUANT_GGUF_Q4_K) |
    KESTREL_QUANT_BIT(KESTREL_QUANT_GGUF_Q5_K) |
    KESTREL_QUANT_BIT(KESTREL_QUANT_GGUF_Q6_K) |
    KESTREL_QUANT_BIT(KESTREL_QUANT_GGUF_Q8_K) |
    KESTREL_QUANT_BIT(KESTREL_QUANT_GGUF_IQ4_NL) |
    KESTREL_QUANT_BIT(KESTREL_QUANT_GGUF_IQ4_XS) |
    KESTREL_QUANT_BIT(KESTREL_QUANT_GGUF_IQ3_XXS) |
    KESTREL_QUANT_BIT(KESTREL_QUANT_GGUF_IQ3_S) |
    KESTREL_QUANT_BIT(KESTREL_QUANT_GGUF_IQ2_XXS) |
    KESTREL_QUANT_BIT(KESTREL_QUANT_GGUF_IQ2_XS) |
    KESTREL_QUANT_BIT(KESTREL_QUANT_GGUF_IQ2_S) |
    KESTREL_QUANT_BIT(KESTREL_QUANT_GGUF_IQ1_S) |
    KESTREL_QUANT_BIT(KESTREL_QUANT_GGUF_IQ1_M) |
    KESTREL_QUANT_BIT(KESTREL_QUANT_MXFP4) |
    KESTREL_QUANT_BIT(KESTREL_QUANT_MXFP8_E4M3) |
    KESTREL_QUANT_BIT(KESTREL_QUANT_MXFP8_E5M2);

/* Exact raw-block byte count for a `[rows, cols]` native matrix. */
inline KestrelStatus native_quant_matrix_bytes(uint32_t kind,
                                               uint64_t rows,
                                               uint64_t cols,
                                               uint64_t* out_bytes) {
    if (out_bytes == nullptr) {
        return KESTREL_ERR_INVALID_ARG;
    }
    *out_bytes = 0;
    uint32_t block_elements = 0;
    uint32_t block_bytes = 0;
    if (!native_quant_block_info(kind, &block_elements, &block_bytes)) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    if (rows == 0 || cols == 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if ((cols % block_elements) != 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t blocks_per_row = cols / block_elements;
    const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
    if (rows > max_u64 / blocks_per_row) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t blocks = rows * blocks_per_row;
    if (blocks > max_u64 / block_bytes) {
        return KESTREL_ERR_INVALID_ARG;
    }
    *out_bytes = blocks * block_bytes;
    return KESTREL_OK;
}

}  // namespace kestrel_nvidia

#endif /* KESTREL_NVIDIA_NATIVE_QUANT_H */