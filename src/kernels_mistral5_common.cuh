#ifndef KESTREL_NVIDIA_KERNELS_MISTRAL5_COMMON_CUH
#define KESTREL_NVIDIA_KERNELS_MISTRAL5_COMMON_CUH

#include "kernels.h"
#include "kernels_common.cuh"
#include "mistral5_types.h"

namespace kestrel_nvidia {

/* ------------------------- Dtype load / store -------------------------- */

__device__ __forceinline__ uint16_t m5_u16_le(const uint8_t* p) {
    return static_cast<uint16_t>(
        static_cast<uint16_t>(p[0]) |
        (static_cast<uint16_t>(p[1]) << 8u));
}

__device__ __forceinline__ uint32_t m5_u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

/* Mirrors the CPU reference f16_bits_to_f32 conversion bit-for-bit. */
__device__ __forceinline__ float m5_f16_bits_to_f32(uint16_t bits) {
    const uint32_t sign = (static_cast<uint32_t>(bits) & 0x8000u) << 16u;
    const uint32_t exp = (static_cast<uint32_t>(bits) >> 10u) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(bits) & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) {
            return __uint_as_float(sign);
        }
        uint32_t normalized = mant;
        int32_t unbiased = -14;
        while ((normalized & 0x0400u) == 0u) {
            normalized <<= 1u;
            --unbiased;
        }
        const uint32_t f32_exp = static_cast<uint32_t>(unbiased + 127);
        const uint32_t f32_mant = (normalized & 0x03FFu) << 13u;
        return __uint_as_float(sign | (f32_exp << 23u) | f32_mant);
    }
    if (exp == 31u) {
        return __uint_as_float(sign | (0xFFu << 23u) | (mant << 13u));
    }
    const uint32_t f32_exp = exp + (127u - 15u);
    return __uint_as_float(sign | (f32_exp << 23u) | (mant << 13u));
}

__device__ __forceinline__ float m5_bf16_bits_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16u);
}

__device__ __forceinline__ bool m5_f16_round_shift(uint32_t value,
                                                   uint32_t shift,
                                                   uint32_t* out) {
    const uint32_t remainder_mask = (1u << shift) - 1u;
    const uint32_t truncated = value >> shift;
    const uint32_t remainder = value & remainder_mask;
    const uint32_t half = 1u << (shift - 1u);
    const bool round_up =
        remainder > half || (remainder == half && (truncated & 1u) == 1u);
    const uint32_t rounded = round_up ? (truncated + 1u) : truncated;
    *out = rounded & 0x03FFu;
    return rounded >= 0x0400u;
}

/* Mirrors the CPU reference f32_to_f16_bits byte-for-byte, including
 * ties-to-even rounding. */
__device__ __forceinline__ uint16_t m5_f32_to_f16_bits(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint16_t sign = static_cast<uint16_t>((bits >> 16u) & 0x8000u);
    const int32_t exp = static_cast<int32_t>((bits >> 23u) & 0xFFu);
    const uint32_t mant = bits & 0x007FFFFFu;
    if (exp == 0xFF) {
        if (mant == 0u) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
        const uint16_t payload =
            static_cast<uint16_t>((mant >> 13u) & 0x03FFu) | 0x0200u;
        return static_cast<uint16_t>(sign | 0x7C00u | payload);
    }
    const int32_t unbiased = exp - 127;
    if (unbiased > 15) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (unbiased >= -14) {
        const uint16_t half_exp = static_cast<uint16_t>(unbiased + 15);
        uint32_t mantissa = 0;
        const bool carry = m5_f16_round_shift(mant, 13u, &mantissa);
        if (carry) {
            const uint16_t next_exp = static_cast<uint16_t>(half_exp + 1u);
            if (next_exp >= 31u) {
                return static_cast<uint16_t>(sign | 0x7C00u);
            }
            return static_cast<uint16_t>(sign | (next_exp << 10u));
        }
        return static_cast<uint16_t>(sign | (half_exp << 10u) | mantissa);
    }
    if (unbiased < -25) {
        return sign;
    }
    const uint32_t full_mant = mant | 0x00800000u;
    const uint32_t shift = static_cast<uint32_t>(-unbiased - 1);
    uint32_t mantissa = 0;
    const bool carry = m5_f16_round_shift(full_mant, shift, &mantissa);
    if (carry) {
        return static_cast<uint16_t>(sign | 0x0400u);
    }
    return static_cast<uint16_t>(sign | mantissa);
}

__device__ __forceinline__ uint16_t m5_f32_to_bf16_bits(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t exp = (bits >> 23u) & 0xFFu;
    const uint32_t mant = bits & 0x007FFFFFu;
    if (exp == 0xFFu) {
        const uint16_t high = static_cast<uint16_t>(bits >> 16u);
        if (mant == 0u) {
            return high;
        }
        return static_cast<uint16_t>(high | 0x0040u);
    }
    const uint32_t bias = 0x7FFFu + ((bits >> 16u) & 1u);
    return static_cast<uint16_t>((bits + bias) >> 16u);
}

__device__ __forceinline__ float m5_load_f32(uint32_t dtype,
                                             const void* base,
                                             uint64_t index) {
    if (dtype == KESTREL_DTYPE_F32) {
        const uint8_t* p =
            static_cast<const uint8_t*>(base) + index * 4ull;
        if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
            return *reinterpret_cast<const float*>(p);
        }
        return __uint_as_float(m5_u32_le(p));
    }
    const uint8_t* p = static_cast<const uint8_t*>(base) + index * 2ull;
    const uint16_t bits = m5_u16_le(p);
    return dtype == KESTREL_DTYPE_F16 ? m5_f16_bits_to_f32(bits)
                                     : m5_bf16_bits_to_f32(bits);
}

__device__ __forceinline__ void m5_store_f32(uint32_t dtype,
                                              void* base,
                                              uint64_t index,
                                              float value) {
    if (dtype == KESTREL_DTYPE_F32) {
        uint8_t* p = static_cast<uint8_t*>(base) + index * 4ull;
        if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
            *reinterpret_cast<float*>(p) = value;
            return;
        }
        const uint32_t bits = __float_as_uint(value);
        p[0] = static_cast<uint8_t>(bits & 0xFFu);
        p[1] = static_cast<uint8_t>((bits >> 8u) & 0xFFu);
        p[2] = static_cast<uint8_t>((bits >> 16u) & 0xFFu);
        p[3] = static_cast<uint8_t>((bits >> 24u) & 0xFFu);
        return;
    }
    const uint16_t bits = dtype == KESTREL_DTYPE_F16 ? m5_f32_to_f16_bits(value)
                                                    : m5_f32_to_bf16_bits(value);
    uint8_t* p = static_cast<uint8_t*>(base) + index * 2ull;
    p[0] = static_cast<uint8_t>(bits & 0xFFu);
    p[1] = static_cast<uint8_t>((bits >> 8u) & 0xFFu);
}

__device__ __forceinline__ uint32_t m5_load_u32(const void* base,
                                                uint64_t index) {
    const uint8_t* p = static_cast<const uint8_t*>(base) + index * 4ull;
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
        return *reinterpret_cast<const uint32_t*>(p);
    }
    return m5_u32_le(p);
}

__device__ __forceinline__ int32_t m5_load_i32(const void* base,
                                               uint64_t index) {
    return static_cast<int32_t>(m5_load_u32(base, index));
}

/* Derives one sequence's `{slot, start, len}` from the device-resident
 * `seq_slots`/`query_lens` tensors inside the kernel. This keeps sequence
 * metadata device-only during CUDA graph capture (no host D2H validation or
 * metadata upload inside the op). Invalid bounds yield len 0 so the block
 * exits without touching out-of-range memory. */
__device__ __forceinline__ M5SeqInfo m5_resolve_seq_info(
    const void* seq_slots,
    const void* query_lens,
    uint64_t seq_index,
    uint64_t tokens,
    uint64_t max_slots,
    M5SeqInfo* shared_info,
    unsigned tid) {
    if (tid == 0u) {
        M5SeqInfo info{max_slots, 0ull, 0ull};
        const uint64_t slot =
            static_cast<uint64_t>(m5_load_u32(seq_slots, seq_index));
        const uint64_t len =
            static_cast<uint64_t>(m5_load_u32(query_lens, seq_index));
        uint64_t start = 0ull;
        bool valid = slot < max_slots;
        for (uint64_t i = 0; valid && i < seq_index; ++i) {
            const uint64_t prev_len =
                static_cast<uint64_t>(m5_load_u32(query_lens, i));
            if (prev_len > tokens || start > tokens - prev_len) {
                valid = false;
                break;
            }
            start += prev_len;
        }
        if (valid && (len > tokens || start > tokens - len)) {
            valid = false;
        }
        if (valid) {
            info.slot = slot;
            info.start = start;
            info.len = len;
        }
        *shared_info = info;
    }
    __syncthreads();
    return *shared_info;
}

/* ------------------------- FP32 scalar math ---------------------------- */

__device__ __forceinline__ float m5_sigmoid_f32(float value) {
    const double x = static_cast<double>(value);
    return static_cast<float>(1.0 / (1.0 + exp(-x)));
}

__device__ __forceinline__ float m5_silu_f32(float value) {
    const double x = static_cast<double>(value);
    return static_cast<float>(x / (1.0 + exp(-x)));
}

__device__ __forceinline__ float m5_softplus_f32(float value) {
    if (value > 20.0f) {
        return value;
    }
    const double x = static_cast<double>(value);
    const double positive = x > 0.0 ? x : 0.0;
    return static_cast<float>(positive + log1p(exp(-fabs(x))));
}

__device__ __forceinline__ float m5_clamped_relu2_f32(float value,
                                                       float clamp_scale) {
    const float clamped = clamp_scale * tanhf(value / clamp_scale);
    const float relu = clamped > 0.0f ? clamped : 0.0f;
    return relu * relu;
}

/* --------------------- FP8 E4M3 / UE8M0 semantics ---------------------- */

__device__ __forceinline__ float m5_e4m3_decode(uint8_t byte) {
    const float sign = (byte & 0x80u) != 0u ? -1.0f : 1.0f;
    const uint32_t exp = (static_cast<uint32_t>(byte) >> 3u) & 0x0Fu;
    const uint32_t frac = static_cast<uint32_t>(byte) & 0x07u;
    if (exp == 0u) {
        return sign * static_cast<float>(frac) / 512.0f;
    }
    if (exp == 15u && frac == 7u) {
        return __uint_as_float(0x7FC00000u);
    }
    const float mantissa = 1.0f + static_cast<float>(frac) / 8.0f;
    const float scale = ldexpf(1.0f, static_cast<int>(exp) - 7);
    return sign * mantissa * scale;
}

__device__ __forceinline__ uint8_t m5_e4m3_encode(float value) {
    if (isnan(value)) {
        return 0x7Fu;
    }
    const uint8_t sign =
        (__float_as_uint(value) >> 31u) != 0u ? 0x80u : 0x00u;
    const float magnitude = fminf(fabsf(value), 448.0f);
    if (magnitude == 0.0f) {
        return sign;
    }
    uint8_t low = 0u;
    uint8_t high = 0x7Eu;
    while (low < high) {
        const uint8_t mid = static_cast<uint8_t>(
            low + (static_cast<uint32_t>(high - low) + 1u) / 2u);
        if (m5_e4m3_decode(mid) <= magnitude) {
            low = mid;
        } else {
            high = static_cast<uint8_t>(mid - 1u);
        }
    }
    const uint8_t lower = low;
    const uint8_t upper =
        static_cast<uint8_t>(low + 1u < 0x7Eu ? low + 1u : 0x7Eu);
    uint8_t chosen = lower;
    if (upper != lower) {
        const float low_value = m5_e4m3_decode(lower);
        const float upper_value = m5_e4m3_decode(upper);
        const float low_diff = magnitude - low_value;
        const float upper_diff = upper_value - magnitude;
        if (upper_diff < low_diff ||
            (upper_diff == low_diff && (upper & 1u) == 0u)) {
            chosen = upper;
        }
    }
    return static_cast<uint8_t>(sign | chosen);
}

__device__ __forceinline__ float m5_upward_pow2_scale(float amax) {
    if (amax <= 0.0f) {
        return 0.0f;
    }
    const float raw = amax / 448.0f;
    const uint32_t bits = __float_as_uint(raw);
    const uint32_t rounded = (bits + 0x007FFFFFu) & 0x7F800000u;
    return __uint_as_float(rounded);
}

__device__ __forceinline__ float m5_fp8_row_quantize_value(float value,
                                                            float scale) {
    if (scale == 0.0f) {
        return 0.0f;
    }
    const uint8_t encoded = m5_e4m3_encode(value / scale);
    return m5_e4m3_decode(encoded) * scale;
}

/* ------------------------- Weight element access ----------------------- */

/* Mirrors the CPU reference prepared-weight semantics for dense f32,
 * canonical W4/W8 and native raw-block kinds. */
__device__ __forceinline__ float m5_weight_at(const WeightDesc& weight,
                                              uint64_t row,
                                              uint64_t col,
                                              uint64_t cols) {
    if (weight.kind == KESTREL_QUANT_NONE) {
        return weight.values[row * cols + col];
    }
    if (weight.kind == KESTREL_QUANT_BLOCK_SCALED) {
        const uint8_t* row_bytes = weight.qdata + row * (cols >> 1);
        const uint8_t byte = row_bytes[col >> 1];
        const uint32_t nibble = (col & 1ull) != 0ull ? (byte >> 4u)
                                                     : (byte & 0x0Fu);
        const uint64_t groups = cols >> 5;
        const float scale =
            native_f16_bits_to_f32(weight.scales[row * groups + (col >> 5)]);
        if (scale == 0.0f) {
            return 0.0f;
        }
        return int4_nibble_to_f32(nibble) * scale;
    }
    if (weight.kind == KESTREL_QUANT_PER_CHANNEL) {
        const int8_t q = reinterpret_cast<const int8_t*>(weight.qdata)[
            row * cols + col];
        const float scale = native_f16_bits_to_f32(weight.scales[row]);
        if (scale == 0.0f) {
            return 0.0f;
        }
        return static_cast<float>(q) * scale;
    }
    return native_weight_at(weight, row, col, cols);
}

/* Serial row dot `weight[row] . x` with `x` a dense view of compute dtype. */
__device__ __forceinline__ float m5_dot_weight_row_view(const WeightDesc& weight,
                                                        uint64_t row,
                                                        uint64_t cols,
                                                        const void* x,
                                                        uint32_t x_dtype) {
    float sum = 0.0f;
    for (uint64_t col = 0; col < cols; ++col) {
        sum = fmaf(m5_weight_at(weight, row, col, cols),
                   m5_load_f32(x_dtype, x, col), sum);
    }
    return sum;
}

/* ------------------------- Reductions / top-k -------------------------- */

__device__ __forceinline__ double m5_warp_reduce_sum_f64(double value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xFFFFFFFFu, value, offset);
    }
    return value;
}

/* Block-wide sum valid on every thread; shared must hold >= 32 doubles. */
__device__ __forceinline__ double m5_block_reduce_sum_f64(
    double value, unsigned tid, unsigned block_threads, double* shared) {
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned warps = (block_threads + 31u) >> 5;
    value = m5_warp_reduce_sum_f64(value);
    if (lane == 0) {
        shared[warp] = value;
    }
    __syncthreads();
    if (warp == 0) {
        double total = lane < warps ? shared[lane] : 0.0;
        total = m5_warp_reduce_sum_f64(total);
        if (lane == 0) {
            shared[0] = total;
        }
    }
    __syncthreads();
    return shared[0];
}

__device__ __forceinline__ float m5_normalize_key(float value) {
    return isnan(value) ? __uint_as_float(0xFF800000u) : value;
}

__device__ __forceinline__ bool m5_key_better(float a_value,
                                              int32_t a_index,
                                              float b_value,
                                              int32_t b_index) {
    return a_value > b_value ||
           (a_value == b_value && a_index < b_index);
}

__device__ __forceinline__ bool m5_key_worse(float a_value,
                                             int32_t a_index,
                                             float b_value,
                                             int32_t b_index) {
    return a_value < b_value ||
           (a_value == b_value && a_index > b_index);
}

/* Fixed-capacity worst-at-root heap used on a single thread to implement
 * exact top-k selection (descending key, ties to smaller index). */
struct M5TopKHeap {
    float* values;
    int32_t* indices;
    uint32_t size;
    uint32_t capacity;
};

__device__ __forceinline__ void m5_heap_sift_up(M5TopKHeap* heap,
                                                uint32_t index) {
    while (index > 0u) {
        const uint32_t parent = (index - 1u) >> 1u;
        if (!m5_key_worse(heap->values[index], heap->indices[index],
                          heap->values[parent], heap->indices[parent])) {
            break;
        }
        const float tv = heap->values[index];
        const int32_t ti = heap->indices[index];
        heap->values[index] = heap->values[parent];
        heap->indices[index] = heap->indices[parent];
        heap->values[parent] = tv;
        heap->indices[parent] = ti;
        index = parent;
    }
}

__device__ __forceinline__ void m5_heap_sift_down(M5TopKHeap* heap,
                                                  uint32_t index) {
    for (;;) {
        const uint32_t left = index * 2u + 1u;
        if (left >= heap->size) {
            break;
        }
        const uint32_t right = left + 1u;
        uint32_t worst = left;
        if (right < heap->size &&
            m5_key_worse(heap->values[right], heap->indices[right],
                         heap->values[left], heap->indices[left])) {
            worst = right;
        }
        if (!m5_key_worse(heap->values[worst], heap->indices[worst],
                          heap->values[index], heap->indices[index])) {
            break;
        }
        const float tv = heap->values[index];
        const int32_t ti = heap->indices[index];
        heap->values[index] = heap->values[worst];
        heap->indices[index] = heap->indices[worst];
        heap->values[worst] = tv;
        heap->indices[worst] = ti;
        index = worst;
    }
}

__device__ __forceinline__ void m5_heap_push(M5TopKHeap* heap,
                                             float value,
                                             int32_t index) {
    value = m5_normalize_key(value);
    if (heap->size < heap->capacity) {
        const uint32_t pos = heap->size++;
        heap->values[pos] = value;
        heap->indices[pos] = index;
        m5_heap_sift_up(heap, pos);
        return;
    }
    if (heap->capacity == 0u) {
        return;
    }
    if (m5_key_better(value, index, heap->values[0], heap->indices[0])) {
        heap->values[0] = value;
        heap->indices[0] = index;
        m5_heap_sift_down(heap, 0u);
    }
}

__device__ __forceinline__ int32_t m5_heap_pop_worst(M5TopKHeap* heap) {
    const int32_t popped = heap->indices[0];
    heap->size -= 1u;
    if (heap->size > 0u) {
        heap->values[0] = heap->values[heap->size];
        heap->indices[0] = heap->indices[heap->size];
        m5_heap_sift_down(heap, 0u);
    }
    return popped;
}

}  // namespace kestrel_nvidia

#endif /* KESTREL_NVIDIA_KERNELS_MISTRAL5_COMMON_CUH */