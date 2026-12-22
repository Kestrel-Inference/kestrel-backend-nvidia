#ifndef KESTREL_NVIDIA_KERNELS_COMMON_CUH
#define KESTREL_NVIDIA_KERNELS_COMMON_CUH

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#include <type_traits>

#include "native_quant.cuh"
#include "types.h"

namespace kestrel_nvidia {

/* Signal programmatic dependent launch completion to the next kernel in the
 * stream. Only SM90+ targets export griddepcontrol; older targets compile the
 * call away and the host dispatcher never enables PDL for them. */
__device__ __forceinline__ void kestrel_pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ float to_float(float value) { return value; }
__device__ __forceinline__ float to_float(__half value) {
    return __half2float(value);
}
__device__ __forceinline__ float to_float(__nv_bfloat16 value) {
    return __bfloat162float(value);
}

/* Loads VEC contiguous elements of type T as floats using naturally aligned
 * vector loads. Callers must guarantee `ptr` alignment for VEC*sizeof(T). */
template <typename T, int VEC>
__device__ __forceinline__ void load_vec_as_float(
    const T* __restrict__ ptr, float out[VEC]) {
    static_assert(std::is_trivially_copyable_v<T>);
    alignas(16) T tmp[VEC];
    if constexpr (sizeof(tmp) == 16) {
        const uint4 packed = *reinterpret_cast<const uint4*>(ptr);
        memcpy(tmp, &packed, sizeof(tmp));
    } else if constexpr (sizeof(tmp) == 8) {
        const uint2 packed = *reinterpret_cast<const uint2*>(ptr);
        memcpy(tmp, &packed, sizeof(tmp));
    } else if constexpr (sizeof(tmp) == 4) {
        const uint32_t packed = *reinterpret_cast<const uint32_t*>(ptr);
        memcpy(tmp, &packed, sizeof(tmp));
    } else {
        memcpy(tmp, ptr, sizeof(tmp));
    }
#pragma unroll
    for (int i = 0; i < VEC; ++i) {
        out[i] = to_float(tmp[i]);
    }
}

__device__ __forceinline__ float f16_bits_to_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
}

__device__ __forceinline__ uint32_t bf16x2_pack_bits(__nv_bfloat162 v) {
    const uint32_t lo =
        static_cast<uint32_t>(__bfloat16_as_ushort(__low2bfloat16(v)));
    const uint32_t hi =
        static_cast<uint32_t>(__bfloat16_as_ushort(__high2bfloat16(v)));
    return lo | (hi << 16);
}

__device__ __forceinline__ uint32_t half2_pack_bits(__half2 v) {
    const uint32_t lo =
        static_cast<uint32_t>(__half_as_ushort(__low2half(v)));
    const uint32_t hi =
        static_cast<uint32_t>(__half_as_ushort(__high2half(v)));
    return lo | (hi << 16);
}

__device__ __forceinline__ float int4_nibble_to_f32(uint32_t nibble) {
    const int32_t value =
        static_cast<int32_t>((nibble & 0x0Fu) ^ 8u) - 8;
    return static_cast<float>(value);
}

__device__ __forceinline__ uint4 load_uint4_safe(const void* ptr,
                                                 bool aligned) {
    if (aligned) {
        return *reinterpret_cast<const uint4*>(ptr);
    }
    alignas(16) uint8_t tmp[16];
    const uint8_t* bytes = static_cast<const uint8_t*>(ptr);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        tmp[i] = bytes[i];
    }
    return *reinterpret_cast<const uint4*>(tmp);
}

/* Loads 16 contiguous x values into floats. Vectorized when the 16-byte
 * aligned fast path is legal; otherwise falls back to scalar loads. */
__device__ __forceinline__ void load_x16_values(const float* __restrict__ ptr,
                                                bool aligned,
                                                float out[16]) {
    if (aligned) {
        const float4* base = reinterpret_cast<const float4*>(ptr);
        const float4 v0 = base[0];
        const float4 v1 = base[1];
        const float4 v2 = base[2];
        const float4 v3 = base[3];
        out[0] = v0.x;
        out[1] = v0.y;
        out[2] = v0.z;
        out[3] = v0.w;
        out[4] = v1.x;
        out[5] = v1.y;
        out[6] = v1.z;
        out[7] = v1.w;
        out[8] = v2.x;
        out[9] = v2.y;
        out[10] = v2.z;
        out[11] = v2.w;
        out[12] = v3.x;
        out[13] = v3.y;
        out[14] = v3.z;
        out[15] = v3.w;
    } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            out[i] = ptr[i];
        }
    }
}

__device__ __forceinline__ void load_x16_values(const __half* __restrict__ ptr,
                                                bool aligned,
                                                float out[16]) {
    if (aligned) {
        alignas(16) __half tmp[16];
        *reinterpret_cast<uint4*>(tmp) =
            *reinterpret_cast<const uint4*>(ptr);
        *reinterpret_cast<uint4*>(tmp + 8) =
            *reinterpret_cast<const uint4*>(ptr + 8);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            out[i] = __half2float(tmp[i]);
        }
    } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            out[i] = __half2float(ptr[i]);
        }
    }
}

__device__ __forceinline__ void load_x16_values(
    const __nv_bfloat16* __restrict__ ptr, bool aligned, float out[16]) {
    if (aligned) {
        alignas(16) __nv_bfloat16 tmp[16];
        *reinterpret_cast<uint4*>(tmp) =
            *reinterpret_cast<const uint4*>(ptr);
        *reinterpret_cast<uint4*>(tmp + 8) =
            *reinterpret_cast<const uint4*>(ptr + 8);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            out[i] = __bfloat162float(tmp[i]);
        }
    } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            out[i] = __bfloat162float(ptr[i]);
        }
    }
}

__device__ __forceinline__ void unpack_int8_16(const int8_t* __restrict__ ptr,
                                               bool aligned,
                                               float out[16]) {
    alignas(16) int8_t tmp[16];
    if (aligned) {
        *reinterpret_cast<uint4*>(tmp) =
            *reinterpret_cast<const uint4*>(ptr);
    } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            tmp[i] = ptr[i];
        }
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        out[i] = static_cast<float>(static_cast<int>(tmp[i]));
    }
}

/* Sum of 32 INT4-group elements (packed low nibble first) times xs. Four
 * independent accumulators break the FMA dependency chain across the 32
 * elements while preserving the same sum order across lanes. */
__device__ __forceinline__ float dot_int4_group32(const uint4& packed,
                                                  const float xs[32]) {
    const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
    float sums[4] = {};
#pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        const uint32_t word = words[wi];
#pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const uint32_t byte = (word >> (bi * 8)) & 0xFFu;
            const int q0 = static_cast<int>((byte & 0x0Fu) ^ 8u) - 8;
            const int q1 = static_cast<int>(((byte >> 4) & 0x0Fu) ^ 8u) - 8;
            const int j = wi * 8 + bi * 2;
            sums[bi] = fmaf(static_cast<float>(q0), xs[j], sums[bi]);
            sums[bi] = fmaf(static_cast<float>(q1), xs[j + 1], sums[bi]);
        }
    }
    return (sums[0] + sums[2]) + (sums[1] + sums[3]);
}

/* Variant of dot_int4_group32 using a 16-entry shared-memory signed int4
 * lookup table. All 16 entries occupy distinct banks, so lookups are
 * conflict-free and avoid the per-element int->float conversion pipe. */
__device__ __forceinline__ float dot_int4_group32_lut(const uint4& packed,
                                                      const float xs[32],
                                                      const float* lut) {
    const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
    float sums[4] = {};
#pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        const uint32_t word = words[wi];
#pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const uint32_t byte = (word >> (bi * 8)) & 0xFFu;
            const int j = wi * 8 + bi * 2;
            sums[bi] = fmaf(lut[byte & 0x0Fu], xs[j], sums[bi]);
            sums[bi] = fmaf(lut[byte >> 4], xs[j + 1], sums[bi]);
        }
    }
    return (sums[0] + sums[2]) + (sums[1] + sums[3]);
}

/* Reads one logical weight element from dense f32 or a canonical quantized
 * layout. rows/cols are logical dimensions; row-major. */
__device__ __forceinline__ float weight_at(const WeightDesc& weight,
                                           uint64_t row,
                                           uint64_t col,
                                           uint64_t cols) {
    if (weight.kind == KESTREL_QUANT_BLOCK_SCALED) {
        const uint8_t* row_bytes = weight.qdata + row * (cols >> 1);
        const uint8_t byte = row_bytes[col >> 1];
        const uint32_t nibble = (col & 1u) ? (byte >> 4) : (byte & 0x0Fu);
        const uint64_t groups = cols >> 5;
        const float scale =
            f16_bits_to_f32(weight.scales[row * groups + (col >> 5)]);
        return int4_nibble_to_f32(nibble) * scale;
    }
    if (weight.kind == KESTREL_QUANT_PER_CHANNEL) {
        const int8_t q = reinterpret_cast<const int8_t*>(weight.qdata)[row * cols + col];
        return static_cast<float>(q) * f16_bits_to_f32(weight.scales[row]);
    }
    if (native_device_is_weight_codec(weight.kind)) {
        return native_weight_at(weight, row, col, cols);
    }
    return weight.values[row * cols + col];
}

__device__ __forceinline__ float warp_reduce_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xFFFFFFFFu, value, offset);
    }
    return value;
}

__device__ __forceinline__ double warp_reduce_sum_f64(double value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xFFFFFFFFu, value, offset);
    }
    return value;
}

__device__ __forceinline__ float warp_all_reduce_sum_f32(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xFFFFFFFFu, value, offset);
    }
    return value;
}

__device__ __forceinline__ double warp_all_reduce_sum_f64(double value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xFFFFFFFFu, value, offset);
    }
    return value;
}

/* Cooperative dot product of x[0..cols) with logical weight row `row`.
 * All 32 lanes must participate. The reduced sum is valid on lane 0. */
template <typename XT>
__device__ __forceinline__ float warp_dot_weight_row(const WeightDesc& weight,
                                                     uint64_t row,
                                                     uint64_t cols,
                                                     const XT* x,
                                                     unsigned lane) {
    if (weight.kind == KESTREL_QUANT_BLOCK_SCALED) {
        const uint64_t groups = cols >> 5;
        const uint8_t* row_bytes = weight.qdata + row * (cols >> 1);
        const uint16_t* row_scales = weight.scales + row * groups;
        const bool w_aligned =
            (reinterpret_cast<uintptr_t>(row_bytes) & 15u) == 0;
        const bool x_aligned =
            (reinterpret_cast<uintptr_t>(x) & 15u) == 0;
        float sum = 0.0f;
        for (uint64_t group = lane; group < groups; group += 32) {
            const uint4 packed =
                load_uint4_safe(row_bytes + (group << 4), w_aligned);
            const float scale = f16_bits_to_f32(row_scales[group]);
            const uint64_t base_col = group << 5;
            float xs[32];
            load_x16_values(x + base_col, x_aligned, xs);
            load_x16_values(x + base_col + 16, x_aligned, xs + 16);
            sum += dot_int4_group32(packed, xs) * scale;
        }
        return warp_reduce_sum(sum);
    }
    if (weight.kind == KESTREL_QUANT_PER_CHANNEL) {
        const int8_t* row_data =
            reinterpret_cast<const int8_t*>(weight.qdata) + row * cols;
        const float scale = f16_bits_to_f32(weight.scales[row]);
        const bool w_aligned =
            (reinterpret_cast<uintptr_t>(row_data) & 15u) == 0;
        const bool x_aligned =
            (reinterpret_cast<uintptr_t>(x) & 15u) == 0;
        float sum = 0.0f;
        const uint64_t chunks = cols >> 4;
        for (uint64_t chunk = lane; chunk < chunks; chunk += 32) {
            const uint64_t col = chunk << 4;
            float wf[16];
            float xf[16];
            unpack_int8_16(row_data + col, w_aligned, wf);
            load_x16_values(x + col, x_aligned, xf);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                sum = fmaf(wf[i], xf[i], sum);
            }
        }
        for (uint64_t col = (chunks << 4) + lane; col < cols; col += 32) {
            sum = fmaf(static_cast<float>(row_data[col]), to_float(x[col]),
                       sum);
        }
        return warp_reduce_sum(sum) * scale;
    }
    if (native_device_is_weight_codec(weight.kind)) {
        float sum = 0.0f;
        for (uint64_t col = lane; col < cols; col += 32) {
            sum = fmaf(native_weight_at(weight, row, col, cols),
                       to_float(x[col]), sum);
        }
        return warp_reduce_sum(sum);
    }
    const float* row_values = weight.values + row * cols;
    float sum = 0.0f;
    for (uint64_t col = lane; col < cols; col += 32) {
        sum = fmaf(row_values[col], to_float(x[col]), sum);
    }
    return warp_reduce_sum(sum);
}

/* Block-wide sum valid on every thread. `shared` must hold at least 32
 * floats. All block threads must call this function. */
__device__ __forceinline__ float block_reduce_sum_f32(float value,
                                                      unsigned tid,
                                                      unsigned block_threads,
                                                      float* shared) {
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned warps = (block_threads + 31u) >> 5;
    value = warp_reduce_sum(value);
    if (lane == 0) {
        shared[warp] = value;
    }
    __syncthreads();
    if (warp == 0) {
        float total = (lane < warps) ? shared[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) {
            shared[0] = total;
        }
    }
    __syncthreads();
    return shared[0];
}

/* Cooperative block-level dot of x[0..cols) with logical weight row `row`.
 * All block threads must participate; returns the sum on every thread.
 * `shared` must hold at least 32 floats. */
template <typename XT>
__device__ __forceinline__ float block_dot_weight_row(const WeightDesc& weight,
                                                      uint64_t row,
                                                      uint64_t cols,
                                                      const XT* x,
                                                      unsigned tid,
                                                      unsigned block_threads,
                                                      float* shared) {
    float local = 0.0f;
    float row_scale = 1.0f;
    if (weight.kind == KESTREL_QUANT_BLOCK_SCALED) {
        const uint64_t groups = cols >> 5;
        const uint8_t* row_bytes = weight.qdata + row * (cols >> 1);
        const uint16_t* row_scales = weight.scales + row * groups;
        const bool w_aligned =
            (reinterpret_cast<uintptr_t>(row_bytes) & 15u) == 0;
        const bool x_aligned =
            (reinterpret_cast<uintptr_t>(x) & 15u) == 0;
        for (uint64_t group = tid; group < groups; group += block_threads) {
            const uint4 packed =
                load_uint4_safe(row_bytes + (group << 4), w_aligned);
            const float scale = f16_bits_to_f32(row_scales[group]);
            const uint64_t base_col = group << 5;
            float xs[32];
            load_x16_values(x + base_col, x_aligned, xs);
            load_x16_values(x + base_col + 16, x_aligned, xs + 16);
            local += dot_int4_group32(packed, xs) * scale;
        }
    } else if (weight.kind == KESTREL_QUANT_PER_CHANNEL) {
        const int8_t* row_data =
            reinterpret_cast<const int8_t*>(weight.qdata) + row * cols;
        const bool w_aligned =
            (reinterpret_cast<uintptr_t>(row_data) & 15u) == 0;
        const bool x_aligned =
            (reinterpret_cast<uintptr_t>(x) & 15u) == 0;
        const uint64_t chunks = cols >> 4;
        for (uint64_t chunk = tid; chunk < chunks; chunk += block_threads) {
            const uint64_t col = chunk << 4;
            float wf[16];
            float xf[16];
            unpack_int8_16(row_data + col, w_aligned, wf);
            load_x16_values(x + col, x_aligned, xf);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                local = fmaf(wf[i], xf[i], local);
            }
        }
        for (uint64_t col = (chunks << 4) + tid; col < cols;
             col += block_threads) {
            local = fmaf(static_cast<float>(row_data[col]), to_float(x[col]),
                         local);
        }
        row_scale = f16_bits_to_f32(weight.scales[row]);
    } else if (native_device_is_weight_codec(weight.kind)) {
        for (uint64_t col = tid; col < cols; col += block_threads) {
            local = fmaf(native_weight_at(weight, row, col, cols),
                         to_float(x[col]), local);
        }
    } else {
        const float* row_values = weight.values + row * cols;
        for (uint64_t col = tid; col < cols; col += block_threads) {
            local = fmaf(row_values[col], to_float(x[col]), local);
        }
    }
    const float total = block_reduce_sum_f32(local, tid, block_threads, shared);
    return total * row_scale;
}

__device__ __forceinline__ float from_double(double value) {
    return static_cast<float>(value);
}

__device__ __forceinline__ void store_float(float* dst, float value) {
    *dst = value;
}
__device__ __forceinline__ void store_float(__half* dst, float value) {
    *dst = __float2half_rn(value);
}
__device__ __forceinline__ void store_float(__nv_bfloat16* dst, float value) {
    *dst = __float2bfloat16_rn(value);
}

__device__ __forceinline__ float sigmoid_f32(float value) {
    const double x = static_cast<double>(value);
    return static_cast<float>(1.0 / (1.0 + exp(-x)));
}

__device__ __forceinline__ float silu_f32(float value) {
    const double x = static_cast<double>(value);
    return static_cast<float>(x / (1.0 + exp(-x)));
}

__device__ __forceinline__ float softplus_f32(float value) {
    const double x = static_cast<double>(value);
    const double positive = x > 0.0 ? x : 0.0;
    return static_cast<float>(positive + log1p(exp(-fabs(x))));
}

__device__ __forceinline__ void resolve_seq_launch_metadata(
    const SeqLaunchMetadata& meta,
    uint64_t* token_offset,
    uint64_t* seq_len,
    uint64_t* slot) {
    if (meta.use_device != 0) {
        uint64_t offset = 0;
        for (uint64_t index = 0; index < meta.seq_index; ++index) {
            offset += static_cast<uint64_t>(meta.query_lens_device[index]);
        }
        *token_offset = offset;
        *seq_len = static_cast<uint64_t>(
            meta.query_lens_device[meta.seq_index]);
        *slot = static_cast<uint64_t>(
            meta.seq_slots_device[meta.seq_index]);
        return;
    }
    *token_offset = meta.token_offset;
    *seq_len = meta.seq_len;
    *slot = meta.slot;
}

__host__ __device__ __forceinline__ unsigned int grid_stride_blocks(
    size_t total) {
    const size_t blocks = (total + 255u) / 256u;
    if (blocks == 0) {
        return 1;
    }
    if (blocks > 65535u) {
        return 65535u;
    }
    return static_cast<unsigned int>(blocks);
}

}  // namespace kestrel_nvidia

#endif /* KESTREL_NVIDIA_KERNELS_COMMON_CUH */
