#include "glimmer_kernels.h"

#include "kernels.h"
#include "kernels_common.cuh"
#include "kernels_mistral5_common.cuh"
#include "kestrel_glimmer_ext_v1.h"

#include <cstdint>

namespace kestrel_nvidia {

namespace {

__global__ void glimmer_logit_softcap_kernel(uint32_t dtype,
                                             const void* input,
                                             void* out,
                                             uint64_t count,
                                             float cap,
                                             float multiplier) {
    const uint64_t stride =
        static_cast<uint64_t>(blockDim.x) * static_cast<uint64_t>(gridDim.x);
    const double cap_d = static_cast<double>(cap);
    const double mult_d = static_cast<double>(multiplier);
    for (uint64_t index =
             static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count; index += stride) {
        const float value = m5_load_f32(dtype, input, index);
        const double scaled = static_cast<double>(value) * mult_d / cap_d;
        const float result = static_cast<float>(cap_d * tanh(scaled));
        m5_store_f32(dtype, out, index, result);
    }
}

__device__ __forceinline__ float glimmer_warp_max(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = fmaxf(value, __shfl_xor_sync(0xFFFFFFFFu, value, offset));
    }
    return value;
}

__device__ __forceinline__ uint8_t glimmer_quant_code(float value,
                                                      float scale,
                                                      uint32_t quant_kind) {
    if (scale == 0.0f || isnan(value)) {
        return 0u;
    }
    const float ratio = value / scale;
    if (quant_kind == KESTREL_GLIMMER_KV_QUANT_INT8) {
        const float rounded = rintf(ratio);
        int code = static_cast<int>(rounded);
        if (code > 127) {
            code = 127;
        } else if (code < -127) {
            code = -127;
        }
        return static_cast<uint8_t>(static_cast<int8_t>(code));
    }
    if (quant_kind == KESTREL_GLIMMER_KV_QUANT_FP8) {
        return m5_e4m3_encode(ratio);
    }
    const float rounded = rintf(ratio);
    int code = static_cast<int>(rounded);
    if (code > 7) {
        code = 7;
    } else if (code < -8) {
        code = -8;
    }
    return static_cast<uint8_t>(code) & 0x0Fu;
}

__device__ __forceinline__ void glimmer_quantize_row_warp(
    uint32_t dtype,
    const void* input,
    uint8_t* cache,
    uint64_t token_head_row,
    uint64_t cache_row_offset,
    uint64_t head_dim,
    uint32_t quant_kind,
    uint64_t groups,
    uint64_t data_bytes_per_group,
    unsigned lane,
    uint8_t* shared_codes) {
    const float qmax = quant_kind == KESTREL_GLIMMER_KV_QUANT_INT8
                           ? 127.0f
                           : (quant_kind == KESTREL_GLIMMER_KV_QUANT_FP8 ? 448.0f
                                                                         : 7.0f);
    const uint64_t data_start = groups * 2ull;
    for (uint64_t group = 0; group < groups; ++group) {
        const uint64_t input_index =
            token_head_row * head_dim + group * 32ull + lane;
        const float value = m5_load_f32(dtype, input, input_index);
        const float amax = glimmer_warp_max(fabsf(value));
        const uint16_t bits =
            amax == 0.0f ? static_cast<uint16_t>(0u)
                         : m5_f32_to_f16_bits(amax / qmax);
        const float scale = m5_f16_bits_to_f32(bits);
        if (lane == 0u) {
            cache[cache_row_offset + group * 2ull] =
                static_cast<uint8_t>(bits & 0xFFu);
            cache[cache_row_offset + group * 2ull + 1ull] =
                static_cast<uint8_t>((bits >> 8u) & 0xFFu);
        }
        const uint8_t code = glimmer_quant_code(value, scale, quant_kind);
        if (quant_kind == KESTREL_GLIMMER_KV_QUANT_W4) {
            shared_codes[lane] = code;
            __syncwarp();
            if (lane < 16u) {
                const uint8_t low = shared_codes[lane * 2u] & 0x0Fu;
                const uint8_t high = shared_codes[lane * 2u + 1u] & 0x0Fu;
                cache[cache_row_offset + data_start +
                      group * data_bytes_per_group + lane] =
                    static_cast<uint8_t>(low | (high << 4u));
            }
            __syncwarp();
        } else {
            cache[cache_row_offset + data_start +
                  group * data_bytes_per_group + lane] = code;
        }
    }
}

__global__ void glimmer_kv_write_quant_kernel(
    uint32_t dtype,
    const void* k,
    const void* v,
    uint8_t* k_cache,
    uint8_t* v_cache,
    const int32_t* slot_mapping,
    uint64_t total_rows,
    uint64_t tokens,
    uint64_t block_size,
    uint64_t num_kv_heads,
    uint64_t head_dim,
    uint32_t quant_kind,
    uint64_t groups,
    uint64_t data_bytes_per_group,
    uint64_t row_bytes,
    uint64_t total_slots) {
    __shared__ uint8_t shared_codes[32];
    const unsigned lane = threadIdx.x & 31u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x);
    for (uint64_t row = blockIdx.x; row < total_rows; row += stride) {
        const uint64_t token = row / num_kv_heads;
        if (token >= tokens) {
            continue;
        }
        const uint64_t head = row % num_kv_heads;
        const int32_t slot = slot_mapping[token];
        if (slot < 0) {
            continue;
        }
        const uint64_t slot_u = static_cast<uint64_t>(slot);
        if (slot_u >= total_slots) {
            continue;
        }
        const uint64_t row_index = slot_u * num_kv_heads + head;
        const uint64_t cache_offset = row_index * row_bytes;
        glimmer_quantize_row_warp(dtype, k, k_cache, row, cache_offset,
                                  head_dim, quant_kind, groups,
                                  data_bytes_per_group, lane, shared_codes);
        glimmer_quantize_row_warp(dtype, v, v_cache, row, cache_offset,
                                  head_dim, quant_kind, groups,
                                  data_bytes_per_group, lane, shared_codes);
    }
}

KestrelStatus require_glimmer_float_dtype(uint32_t dtype) {
    if (dtype == KESTREL_DTYPE_F32 || dtype == KESTREL_DTYPE_F16 ||
        dtype == KESTREL_DTYPE_BF16) {
        return KESTREL_OK;
    }
    return KESTREL_ERR_UNSUPPORTED;
}

}  // namespace

KestrelStatus launch_glimmer_logit_softcap(uint32_t dtype,
                                          const void* input,
                                          void* out,
                                          uint64_t count,
                                          float cap,
                                          float multiplier,
                                          cudaStream_t stream) {
    KestrelStatus status = require_glimmer_float_dtype(dtype);
    if (status != KESTREL_OK) {
        return status;
    }
    if (count == 0) {
        return KESTREL_OK;
    }
    const unsigned blocks = grid_stride_blocks(static_cast<size_t>(count));
    glimmer_logit_softcap_kernel<<<blocks, 256, 0, stream>>>(
        dtype, input, out, count, cap, multiplier);
    return check_kernel_launch();
}

KestrelStatus launch_glimmer_kv_write_quant(uint32_t dtype,
                                           const void* k,
                                           const void* v,
                                           void* k_cache,
                                           void* v_cache,
                                           const void* slot_mapping,
                                           uint64_t tokens,
                                           uint32_t num_blocks,
                                           uint32_t block_size,
                                           uint32_t num_kv_heads,
                                           uint32_t head_dim,
                                           uint32_t quant_kind,
                                           cudaStream_t stream) {
    (void)block_size;
    KestrelStatus status = require_glimmer_float_dtype(dtype);
    if (status != KESTREL_OK) {
        return status;
    }
    if (tokens == 0) {
        return KESTREL_OK;
    }
    if (num_blocks == 0u || block_size == 0u) {
        return KESTREL_ERR_INVALID_ARG;
    }
    uint64_t total_slots = 0;
    if (static_cast<uint64_t>(num_blocks) >
        UINT64_MAX / static_cast<uint64_t>(block_size)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    total_slots = static_cast<uint64_t>(num_blocks) *
                  static_cast<uint64_t>(block_size);
    uint64_t total_rows = 0;
    if (tokens > UINT64_MAX / num_kv_heads) {
        return KESTREL_ERR_INVALID_ARG;
    }
    total_rows = tokens * num_kv_heads;
    const uint64_t groups = head_dim / 32ull;
    const uint64_t data_bytes_per_group =
        quant_kind == KESTREL_GLIMMER_KV_QUANT_W4 ? 16ull : 32ull;
    const uint64_t row_bytes =
        groups * 2ull + groups * data_bytes_per_group;
    unsigned blocks =
        total_rows > 65535ull ? 65535u : static_cast<unsigned>(total_rows);
    if (blocks == 0u) {
        blocks = 1u;
    }
    glimmer_kv_write_quant_kernel<<<blocks, 32, 0, stream>>>(
        dtype, k, v, static_cast<uint8_t*>(k_cache),
        static_cast<uint8_t*>(v_cache),
        static_cast<const int32_t*>(slot_mapping), total_rows, tokens,
        block_size, num_kv_heads, head_dim, quant_kind, groups,
        data_bytes_per_group, row_bytes, total_slots);
    return check_kernel_launch();
}

}  // namespace kestrel_nvidia