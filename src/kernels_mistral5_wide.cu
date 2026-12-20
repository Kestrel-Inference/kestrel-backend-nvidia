#include "mistral5_kernels.h"

#include "kernels_mistral5_common.cuh"

#include <cuda_runtime.h>

namespace kestrel_nvidia {

namespace {

constexpr int kM5WideThreads = 256;
constexpr uint32_t kM5WideMaxVecHidden = 4096u;

inline bool m5_aligned16(const void* pointer) {
    return (reinterpret_cast<uintptr_t>(pointer) & 15u) == 0u;
}

template <uint32_t DT>
__host__ __device__ constexpr int m5_wide_vec_width() {
    return DT == KESTREL_DTYPE_F32 ? 4 : 8;
}

template <uint32_t DT>
__device__ __forceinline__ float m5_wide_decode_u16(uint16_t bits) {
    if constexpr (DT == KESTREL_DTYPE_F16) {
        return m5_f16_bits_to_f32(bits);
    } else {
        return m5_bf16_bits_to_f32(bits);
    }
}

template <uint32_t DT>
__device__ __forceinline__ uint16_t m5_wide_encode_u16(float value) {
    if constexpr (DT == KESTREL_DTYPE_F16) {
        return m5_f32_to_f16_bits(value);
    } else {
        return m5_f32_to_bf16_bits(value);
    }
}

/* Loads one 16-byte aligned vector (4 F32 values or 8 F16/BF16 values)
 * starting at `elem_offset` into floats. */
template <uint32_t DT>
__device__ __forceinline__ void m5_wide_load_vec(const void* base,
                                                 uint64_t elem_offset,
                                                 float* out) {
    if constexpr (DT == KESTREL_DTYPE_F32) {
        const uint8_t* p = static_cast<const uint8_t*>(base) +
                           elem_offset * 4ull;
        const float4 v = *reinterpret_cast<const float4*>(p);
        out[0] = v.x;
        out[1] = v.y;
        out[2] = v.z;
        out[3] = v.w;
    } else {
        static_assert(m5_wide_vec_width<DT>() == 8,
                      "16-bit wide vectors are 8 elements");
        const uint8_t* p = static_cast<const uint8_t*>(base) +
                           elem_offset * 2ull;
        const uint4 words = *reinterpret_cast<const uint4*>(p);
        out[0] = m5_wide_decode_u16<DT>(
            static_cast<uint16_t>(words.x & 0xFFFFu));
        out[1] = m5_wide_decode_u16<DT>(
            static_cast<uint16_t>((words.x >> 16u) & 0xFFFFu));
        out[2] = m5_wide_decode_u16<DT>(
            static_cast<uint16_t>(words.y & 0xFFFFu));
        out[3] = m5_wide_decode_u16<DT>(
            static_cast<uint16_t>((words.y >> 16u) & 0xFFFFu));
        out[4] = m5_wide_decode_u16<DT>(
            static_cast<uint16_t>(words.z & 0xFFFFu));
        out[5] = m5_wide_decode_u16<DT>(
            static_cast<uint16_t>((words.z >> 16u) & 0xFFFFu));
        out[6] = m5_wide_decode_u16<DT>(
            static_cast<uint16_t>(words.w & 0xFFFFu));
        out[7] = m5_wide_decode_u16<DT>(
            static_cast<uint16_t>((words.w >> 16u) & 0xFFFFu));
    }
}

template <uint32_t DT>
__device__ __forceinline__ void m5_wide_store_vec(void* base,
                                                  uint64_t elem_offset,
                                                  const float* in) {
    if constexpr (DT == KESTREL_DTYPE_F32) {
        uint8_t* p = static_cast<uint8_t*>(base) + elem_offset * 4ull;
        float4 v;
        v.x = in[0];
        v.y = in[1];
        v.z = in[2];
        v.w = in[3];
        *reinterpret_cast<float4*>(p) = v;
    } else {
        static_assert(m5_wide_vec_width<DT>() == 8,
                      "16-bit wide vectors are 8 elements");
        uint8_t* p = static_cast<uint8_t*>(base) + elem_offset * 2ull;
        const uint32_t w0 =
            static_cast<uint32_t>(m5_wide_encode_u16<DT>(in[0])) |
            (static_cast<uint32_t>(m5_wide_encode_u16<DT>(in[1])) << 16u);
        const uint32_t w1 =
            static_cast<uint32_t>(m5_wide_encode_u16<DT>(in[2])) |
            (static_cast<uint32_t>(m5_wide_encode_u16<DT>(in[3])) << 16u);
        const uint32_t w2 =
            static_cast<uint32_t>(m5_wide_encode_u16<DT>(in[4])) |
            (static_cast<uint32_t>(m5_wide_encode_u16<DT>(in[5])) << 16u);
        const uint32_t w3 =
            static_cast<uint32_t>(m5_wide_encode_u16<DT>(in[6])) |
            (static_cast<uint32_t>(m5_wide_encode_u16<DT>(in[7])) << 16u);
        uint4 words;
        words.x = w0;
        words.y = w1;
        words.z = w2;
        words.w = w3;
        *reinterpret_cast<uint4*>(p) = words;
    }
}

/* Single-pass vectorized wide read: factors cached in dynamic SMEM, mixed
 * values held in registers across at most kM5WideMaxVecHidden elements, one
 * sum-of-squares reduction plus normalized output pass with no second stream
 * read. Exact reference f64 accumulation semantics are preserved. */
template <uint32_t DT>
__global__ void m5_wide_read_kernel(const void* streams,
                                    const void* read_logit,
                                    const void* norm_weight,
                                    void* out,
                                    uint64_t tokens,
                                    uint32_t streams_count,
                                    uint32_t hidden,
                                    float eps) {
    constexpr int VEC = m5_wide_vec_width<DT>();
    constexpr int kMaxGroups = 16 / VEC;
    extern __shared__ float s_factors[];
    const uint64_t token = static_cast<uint64_t>(blockIdx.x);
    if (token >= tokens) {
        return;
    }
    const unsigned tid = threadIdx.x;
    const unsigned block_threads = blockDim.x;
    for (uint32_t s = tid; s < streams_count; s += block_threads) {
        s_factors[s] =
            m5_sigmoid_f32(m5_load_f32(KESTREL_DTYPE_F32, read_logit, s));
    }
    __syncthreads();
    const uint32_t groups = hidden / static_cast<uint32_t>(VEC);
    const uint64_t stream_row =
        token * static_cast<uint64_t>(streams_count) * hidden;
    float mix_regs[kMaxGroups][VEC];
    double local_sq = 0.0;
#pragma unroll
    for (int gi = 0; gi < kMaxGroups; ++gi) {
        const uint32_t group =
            tid + static_cast<uint32_t>(gi) * block_threads;
        if (group < groups) {
            double acc[VEC];
#pragma unroll
            for (int k = 0; k < VEC; ++k) {
                acc[k] = 0.0;
            }
            const uint64_t col = static_cast<uint64_t>(group) * VEC;
            for (uint32_t s = 0; s < streams_count; ++s) {
                float values[VEC];
                m5_wide_load_vec<DT>(
                    streams,
                    stream_row + static_cast<uint64_t>(s) * hidden + col,
                    values);
                const double factor = static_cast<double>(s_factors[s]);
#pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    acc[k] += factor * static_cast<double>(values[k]);
                }
            }
#pragma unroll
            for (int k = 0; k < VEC; ++k) {
                const float mixed = static_cast<float>(acc[k]);
                mix_regs[gi][k] = mixed;
                local_sq += static_cast<double>(mixed) *
                            static_cast<double>(mixed);
            }
        }
    }
    __shared__ double reduce_shared[32];
    const double sum_squares = m5_block_reduce_sum_f64(
        local_sq, tid, block_threads, reduce_shared);
    const double rstd =
        1.0 / sqrt(sum_squares / static_cast<double>(hidden) +
                   static_cast<double>(eps));
    const uint64_t out_row = token * static_cast<uint64_t>(hidden);
#pragma unroll
    for (int gi = 0; gi < kMaxGroups; ++gi) {
        const uint32_t group =
            tid + static_cast<uint32_t>(gi) * block_threads;
        if (group < groups) {
            const uint64_t col = static_cast<uint64_t>(group) * VEC;
            float norm_values[VEC];
            m5_wide_load_vec<DT>(norm_weight, col, norm_values);
            float results[VEC];
#pragma unroll
            for (int k = 0; k < VEC; ++k) {
                results[k] = static_cast<float>(
                    (static_cast<double>(mix_regs[gi][k]) * rstd) *
                    static_cast<double>(norm_values[k]));
            }
            m5_wide_store_vec<DT>(out, out_row + col, results);
        }
    }
}

/* Scalar single-block-per-token fallback for unaligned or non-vector-width
 * hidden sizes. Uses SMEM-cached factors when `kSmemFactors` is true and
 * recomputes them on the fly only for pathologically large stream counts. */
template <uint32_t DT, bool kSmemFactors>
__global__ void m5_wide_read_scalar_kernel(const void* streams,
                                           const void* read_logit,
                                           const void* norm_weight,
                                           void* out,
                                           uint64_t tokens,
                                           uint32_t streams_count,
                                           uint64_t hidden,
                                           float eps) {
    extern __shared__ float s_factors[];
    const uint64_t token = static_cast<uint64_t>(blockIdx.x);
    if (token >= tokens) {
        return;
    }
    const unsigned tid = threadIdx.x;
    const unsigned block_threads = blockDim.x;
    if constexpr (kSmemFactors) {
        for (uint32_t s = tid; s < streams_count; s += block_threads) {
            s_factors[s] =
                m5_sigmoid_f32(m5_load_f32(KESTREL_DTYPE_F32, read_logit, s));
        }
        __syncthreads();
    }
    __shared__ double reduce_shared[32];
    const uint64_t stream_row =
        token * static_cast<uint64_t>(streams_count) * hidden;
    double local_sq = 0.0;
    for (uint64_t d = tid; d < hidden; d += block_threads) {
        double mix = 0.0;
        for (uint32_t s = 0; s < streams_count; ++s) {
            float factor;
            if constexpr (kSmemFactors) {
                factor = s_factors[s];
            } else {
                factor = m5_sigmoid_f32(
                    m5_load_f32(KESTREL_DTYPE_F32, read_logit, s));
            }
            const float value = m5_load_f32(
                DT, streams,
                stream_row + static_cast<uint64_t>(s) * hidden + d);
            mix += static_cast<double>(factor) * static_cast<double>(value);
        }
        const float mixed = static_cast<float>(mix);
        local_sq += static_cast<double>(mixed) * static_cast<double>(mixed);
    }
    const double sum_squares = m5_block_reduce_sum_f64(
        local_sq, tid, block_threads, reduce_shared);
    const double rstd =
        1.0 / sqrt(sum_squares / static_cast<double>(hidden) +
                   static_cast<double>(eps));
    for (uint64_t d = tid; d < hidden; d += block_threads) {
        double mix = 0.0;
        for (uint32_t s = 0; s < streams_count; ++s) {
            float factor;
            if constexpr (kSmemFactors) {
                factor = s_factors[s];
            } else {
                factor = m5_sigmoid_f32(
                    m5_load_f32(KESTREL_DTYPE_F32, read_logit, s));
            }
            const float value = m5_load_f32(
                DT, streams,
                stream_row + static_cast<uint64_t>(s) * hidden + d);
            mix += static_cast<double>(factor) * static_cast<double>(value);
        }
        const float mixed = static_cast<float>(mix);
        const float norm_value = m5_load_f32(DT, norm_weight, d);
        const float result = static_cast<float>(
            (static_cast<double>(mixed) * rstd) *
            static_cast<double>(norm_value));
        m5_store_f32(DT, out, token * hidden + d, result);
    }
}

/* Vectorized wide write: one block per token, factors cached in dynamic
 * SMEM, loop over streams outside channel groups (no per-element div/mod),
 * update/extra loaded once per channel group. */
template <uint32_t DT>
__global__ void m5_wide_write_kernel(const void* streams,
                                     const void* update,
                                     const void* extra_update,
                                     bool has_extra,
                                     const void* write_logit,
                                     const void* retention_logit,
                                     void* out,
                                     uint64_t tokens,
                                     uint32_t streams_count,
                                     uint32_t hidden,
                                     float max_forget) {
    constexpr int VEC = m5_wide_vec_width<DT>();
    extern __shared__ float s_scratch[];
    const uint64_t token = static_cast<uint64_t>(blockIdx.x);
    if (token >= tokens) {
        return;
    }
    const unsigned tid = threadIdx.x;
    const unsigned block_threads = blockDim.x;
    for (uint32_t s = tid; s < streams_count; s += block_threads) {
        const float write_logit_value =
            m5_load_f32(KESTREL_DTYPE_F32, write_logit, s);
        const float retention_logit_value =
            m5_load_f32(KESTREL_DTYPE_F32, retention_logit, s);
        s_scratch[s] = 2.0f * m5_sigmoid_f32(write_logit_value);
        s_scratch[streams_count + s] =
            1.0f - max_forget * m5_sigmoid_f32(-retention_logit_value);
    }
    __syncthreads();
    const uint64_t width =
        static_cast<uint64_t>(streams_count) * hidden;
    const uint64_t base = token * width;
    const uint64_t update_base = token * static_cast<uint64_t>(hidden);
    const uint32_t groups = hidden / static_cast<uint32_t>(VEC);
    for (uint32_t group = tid; group < groups; group += block_threads) {
        const uint32_t col = group * static_cast<uint32_t>(VEC);
        float update_values[VEC];
        m5_wide_load_vec<DT>(update, update_base + col, update_values);
        if (has_extra) {
            float extra_values[VEC];
            m5_wide_load_vec<DT>(extra_update, update_base + col,
                                 extra_values);
#pragma unroll
            for (int k = 0; k < VEC; ++k) {
                update_values[k] = static_cast<float>(
                    static_cast<double>(update_values[k]) +
                    static_cast<double>(extra_values[k]));
            }
        }
        for (uint32_t s = 0; s < streams_count; ++s) {
            float stream_values[VEC];
            const uint64_t stream_offset =
                base + static_cast<uint64_t>(s) * hidden + col;
            m5_wide_load_vec<DT>(streams, stream_offset, stream_values);
            const float write = s_scratch[s];
            const float retention = s_scratch[streams_count + s];
            float results[VEC];
#pragma unroll
            for (int k = 0; k < VEC; ++k) {
                results[k] = static_cast<float>(
                    static_cast<double>(stream_values[k]) *
                        static_cast<double>(retention) +
                    static_cast<double>(update_values[k]) *
                        static_cast<double>(write));
            }
            m5_wide_store_vec<DT>(out, stream_offset, results);
        }
    }
}

template <uint32_t DT, bool kSmemFactors>
__global__ void m5_wide_write_scalar_kernel(
    const void* streams,
    const void* update,
    const void* extra_update,
    bool has_extra,
    const void* write_logit,
    const void* retention_logit,
    void* out,
    uint64_t tokens,
    uint32_t streams_count,
    uint64_t hidden,
    float max_forget) {
    extern __shared__ float s_scratch[];
    const uint64_t token = static_cast<uint64_t>(blockIdx.x);
    if (token >= tokens) {
        return;
    }
    const unsigned tid = threadIdx.x;
    const unsigned block_threads = blockDim.x;
    if constexpr (kSmemFactors) {
        for (uint32_t s = tid; s < streams_count; s += block_threads) {
            const float write_logit_value =
                m5_load_f32(KESTREL_DTYPE_F32, write_logit, s);
            const float retention_logit_value =
                m5_load_f32(KESTREL_DTYPE_F32, retention_logit, s);
            s_scratch[s] = 2.0f * m5_sigmoid_f32(write_logit_value);
            s_scratch[streams_count + s] =
                1.0f - max_forget * m5_sigmoid_f32(-retention_logit_value);
        }
        __syncthreads();
    }
    const uint64_t width =
        static_cast<uint64_t>(streams_count) * hidden;
    const uint64_t base = token * width;
    const uint64_t update_base = token * hidden;
    for (uint64_t channel = tid; channel < hidden; channel += block_threads) {
        const uint64_t update_index = update_base + channel;
        float total_update = m5_load_f32(DT, update, update_index);
        if (has_extra) {
            const float extra_value =
                m5_load_f32(DT, extra_update, update_index);
            total_update = static_cast<float>(
                static_cast<double>(total_update) +
                static_cast<double>(extra_value));
        }
        for (uint32_t s = 0; s < streams_count; ++s) {
            float write;
            float retention;
            if constexpr (kSmemFactors) {
                write = s_scratch[s];
                retention = s_scratch[streams_count + s];
            } else {
                const float write_logit_value =
                    m5_load_f32(KESTREL_DTYPE_F32, write_logit, s);
                const float retention_logit_value =
                    m5_load_f32(KESTREL_DTYPE_F32, retention_logit, s);
                write = 2.0f * m5_sigmoid_f32(write_logit_value);
                retention =
                    1.0f - max_forget *
                               m5_sigmoid_f32(-retention_logit_value);
            }
            const uint64_t stream_offset =
                base + static_cast<uint64_t>(s) * hidden + channel;
            const float stream_value = m5_load_f32(DT, streams, stream_offset);
            const float result = static_cast<float>(
                static_cast<double>(stream_value) *
                    static_cast<double>(retention) +
                static_cast<double>(total_update) *
                    static_cast<double>(write));
            m5_store_f32(DT, out, stream_offset, result);
        }
    }
}

template <uint32_t DT, bool kVectorized>
__global__ void m5_clamped_relu2_kernel(const void* input,
                                        void* out,
                                        uint64_t count,
                                        float clamp_scale) {
    const uint64_t stride =
        static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const uint64_t start =
        static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if constexpr (kVectorized) {
        constexpr int VEC = m5_wide_vec_width<DT>();
        const uint64_t vec_count = count / VEC;
        for (uint64_t i = start; i < vec_count; i += stride) {
            const uint64_t offset = i * VEC;
            float values[VEC];
            m5_wide_load_vec<DT>(input, offset, values);
            float results[VEC];
#pragma unroll
            for (int k = 0; k < VEC; ++k) {
                results[k] = m5_clamped_relu2_f32(values[k], clamp_scale);
            }
            m5_wide_store_vec<DT>(out, offset, results);
        }
        for (uint64_t index = vec_count * VEC + start; index < count;
             index += stride) {
            const float value = m5_load_f32(DT, input, index);
            m5_store_f32(DT, out, index,
                         m5_clamped_relu2_f32(value, clamp_scale));
        }
    } else {
        for (uint64_t index = start; index < count; index += stride) {
            const float value = m5_load_f32(DT, input, index);
            m5_store_f32(DT, out, index,
                         m5_clamped_relu2_f32(value, clamp_scale));
        }
    }
}

template <uint32_t DT>
KestrelStatus launch_wide_read_typed(const void* streams,
                                    const void* read_logit,
                                    const void* norm_weight,
                                    void* out,
                                    uint64_t tokens,
                                    uint32_t num_streams,
                                    uint32_t hidden,
                                    float eps,
                                    cudaStream_t stream) {
    const uint64_t shared_bytes64 =
        static_cast<uint64_t>(num_streams) * sizeof(float);
    const size_t max_shared = current_device_max_dynamic_shared_bytes();
    const bool smem_fits =
        shared_bytes64 <= static_cast<uint64_t>(max_shared);
    constexpr int VEC = m5_wide_vec_width<DT>();
    const bool vector_ok =
        smem_fits && hidden <= kM5WideMaxVecHidden &&
        (hidden % static_cast<uint32_t>(VEC)) == 0u &&
        m5_aligned16(streams) && m5_aligned16(norm_weight) &&
        m5_aligned16(out);
    static thread_local DynamicSharedKernelCache read_cache{};
    if (vector_ok) {
        KestrelStatus status = ensure_kernel_dynamic_shared(
            reinterpret_cast<const void*>(
                &m5_wide_read_kernel<DT>),
            static_cast<size_t>(shared_bytes64), max_shared, &read_cache);
        if (status != KESTREL_OK) {
            return status;
        }
        m5_wide_read_kernel<DT>
            <<<static_cast<unsigned>(tokens), kM5WideThreads,
               static_cast<size_t>(shared_bytes64), stream>>>(
                streams, read_logit, norm_weight, out, tokens,
                num_streams, hidden, eps);
        return check_kernel_launch();
    }
    if (smem_fits) {
        KestrelStatus status = ensure_kernel_dynamic_shared(
            reinterpret_cast<const void*>(
                &m5_wide_read_scalar_kernel<DT, true>),
            static_cast<size_t>(shared_bytes64), max_shared, &read_cache);
        if (status != KESTREL_OK) {
            return status;
        }
        m5_wide_read_scalar_kernel<DT, true>
            <<<static_cast<unsigned>(tokens), kM5WideThreads,
               static_cast<size_t>(shared_bytes64), stream>>>(
                streams, read_logit, norm_weight, out, tokens, num_streams,
                static_cast<uint64_t>(hidden), eps);
        return check_kernel_launch();
    }
    KestrelStatus status = ensure_kernel_dynamic_shared(
        reinterpret_cast<const void*>(
            &m5_wide_read_scalar_kernel<DT, false>),
        0, max_shared, &read_cache);
    if (status != KESTREL_OK) {
        return status;
    }
    m5_wide_read_scalar_kernel<DT, false>
        <<<static_cast<unsigned>(tokens), kM5WideThreads, 0, stream>>>(
            streams, read_logit, norm_weight, out, tokens, num_streams,
            static_cast<uint64_t>(hidden), eps);
    return check_kernel_launch();
}

template <uint32_t DT>
KestrelStatus launch_wide_write_typed(const void* streams,
                                     const void* update,
                                     const void* extra_update,
                                     bool has_extra,
                                     const void* write_logit,
                                     const void* retention_logit,
                                     void* out,
                                     uint64_t tokens,
                                     uint32_t num_streams,
                                     uint32_t hidden,
                                     float max_forget,
                                     cudaStream_t stream) {
    if (has_extra && extra_update == nullptr) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t shared_bytes64 =
        static_cast<uint64_t>(num_streams) * 2ull * sizeof(float);
    const size_t max_shared = current_device_max_dynamic_shared_bytes();
    const bool smem_fits =
        shared_bytes64 <= static_cast<uint64_t>(max_shared);
    constexpr int VEC = m5_wide_vec_width<DT>();
    const bool vector_ok =
        smem_fits && (hidden % static_cast<uint32_t>(VEC)) == 0u &&
        m5_aligned16(streams) && m5_aligned16(update) &&
        m5_aligned16(out) &&
        (!has_extra || m5_aligned16(extra_update));
    static thread_local DynamicSharedKernelCache write_cache{};
    if (vector_ok) {
        KestrelStatus status = ensure_kernel_dynamic_shared(
            reinterpret_cast<const void*>(
                &m5_wide_write_kernel<DT>),
            static_cast<size_t>(shared_bytes64), max_shared, &write_cache);
        if (status != KESTREL_OK) {
            return status;
        }
        m5_wide_write_kernel<DT>
            <<<static_cast<unsigned>(tokens), kM5WideThreads,
               static_cast<size_t>(shared_bytes64), stream>>>(
                streams, update, extra_update, has_extra, write_logit,
                retention_logit, out, tokens, num_streams, hidden,
                max_forget);
        return check_kernel_launch();
    }
    if (smem_fits) {
        KestrelStatus status = ensure_kernel_dynamic_shared(
            reinterpret_cast<const void*>(
                &m5_wide_write_scalar_kernel<DT, true>),
            static_cast<size_t>(shared_bytes64), max_shared, &write_cache);
        if (status != KESTREL_OK) {
            return status;
        }
        m5_wide_write_scalar_kernel<DT, true>
            <<<static_cast<unsigned>(tokens), kM5WideThreads,
               static_cast<size_t>(shared_bytes64), stream>>>(
                streams, update, extra_update, has_extra, write_logit,
                retention_logit, out, tokens, num_streams,
                static_cast<uint64_t>(hidden), max_forget);
        return check_kernel_launch();
    }
    KestrelStatus status = ensure_kernel_dynamic_shared(
        reinterpret_cast<const void*>(
            &m5_wide_write_scalar_kernel<DT, false>),
        0, max_shared, &write_cache);
    if (status != KESTREL_OK) {
        return status;
    }
    m5_wide_write_scalar_kernel<DT, false>
        <<<static_cast<unsigned>(tokens), kM5WideThreads, 0, stream>>>(
            streams, update, extra_update, has_extra, write_logit,
            retention_logit, out, tokens, num_streams,
            static_cast<uint64_t>(hidden), max_forget);
    return check_kernel_launch();
}

template <uint32_t DT>
KestrelStatus launch_clamped_relu2_typed(const void* input,
                                        void* out,
                                        uint64_t count,
                                        float clamp_scale,
                                        cudaStream_t stream) {
    uint64_t blocks = (count + kM5WideThreads - 1) / kM5WideThreads;
    if (blocks > 65535ull) {
        blocks = 65535ull;
    }
    const bool vector_ok =
        m5_aligned16(input) && m5_aligned16(out) &&
        count >= static_cast<uint64_t>(m5_wide_vec_width<DT>());
    if (vector_ok) {
        m5_clamped_relu2_kernel<DT, true>
            <<<static_cast<unsigned>(blocks), kM5WideThreads, 0, stream>>>(
                input, out, count, clamp_scale);
    } else {
        m5_clamped_relu2_kernel<DT, false>
            <<<static_cast<unsigned>(blocks), kM5WideThreads, 0, stream>>>(
                input, out, count, clamp_scale);
    }
    return check_kernel_launch();
}

}  // namespace

KestrelStatus launch_m5_wide_read(uint32_t dtype,
                                 const void* streams,
                                 const void* read_logit,
                                 const void* norm_weight,
                                 void* out,
                                 uint64_t tokens,
                                 uint32_t num_streams,
                                 uint32_t hidden,
                                 float eps,
                                 float* factors_workspace,
                                 cudaStream_t stream) {
    if (tokens == 0) {
        return KESTREL_OK;
    }
    if (tokens > 0x7FFFFFFFull || num_streams == 0 || hidden == 0 ||
        factors_workspace == nullptr) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            return launch_wide_read_typed<KESTREL_DTYPE_F32>(
                streams, read_logit, norm_weight, out, tokens,
                num_streams, hidden, eps, stream);
        case KESTREL_DTYPE_F16:
            return launch_wide_read_typed<KESTREL_DTYPE_F16>(
                streams, read_logit, norm_weight, out, tokens,
                num_streams, hidden, eps, stream);
        case KESTREL_DTYPE_BF16:
            return launch_wide_read_typed<KESTREL_DTYPE_BF16>(
                streams, read_logit, norm_weight, out, tokens,
                num_streams, hidden, eps, stream);
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
}

KestrelStatus launch_m5_wide_write(uint32_t dtype,
                                  const void* streams,
                                  const void* update,
                                  const void* extra_update,
                                  bool has_extra,
                                  const void* write_logit,
                                  const void* retention_logit,
                                  void* out,
                                  uint64_t tokens,
                                  uint32_t num_streams,
                                  uint32_t hidden,
                                  float max_forget,
                                  float* scratch_workspace,
                                  cudaStream_t stream) {
    if (tokens == 0) {
        return KESTREL_OK;
    }
    if (tokens > 0x7FFFFFFFull || num_streams == 0 || hidden == 0 ||
        scratch_workspace == nullptr) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            return launch_wide_write_typed<KESTREL_DTYPE_F32>(
                streams, update, extra_update, has_extra,
                write_logit, retention_logit, out, tokens, num_streams,
                hidden, max_forget, stream);
        case KESTREL_DTYPE_F16:
            return launch_wide_write_typed<KESTREL_DTYPE_F16>(
                streams, update, extra_update, has_extra,
                write_logit, retention_logit, out, tokens, num_streams,
                hidden, max_forget, stream);
        case KESTREL_DTYPE_BF16:
            return launch_wide_write_typed<KESTREL_DTYPE_BF16>(
                streams, update, extra_update, has_extra,
                write_logit, retention_logit, out, tokens, num_streams,
                hidden, max_forget, stream);
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
}

KestrelStatus launch_m5_clamped_relu2(uint32_t dtype,
                                     const void* input,
                                     void* out,
                                     uint64_t count,
                                     float clamp_scale,
                                     cudaStream_t stream) {
    if (count == 0) {
        return KESTREL_OK;
    }
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            return launch_clamped_relu2_typed<KESTREL_DTYPE_F32>(
                input, out, count, clamp_scale, stream);
        case KESTREL_DTYPE_F16:
            return launch_clamped_relu2_typed<KESTREL_DTYPE_F16>(
                input, out, count, clamp_scale, stream);
        case KESTREL_DTYPE_BF16:
            return launch_clamped_relu2_typed<KESTREL_DTYPE_BF16>(
                input, out, count, clamp_scale, stream);
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
}

}  // namespace kestrel_nvidia