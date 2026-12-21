#include "glimmer_kernels.h"
#include "glimmer_attention_w4.cuh"

#include "kernels.h"
#include "kernels_common.cuh"
#include "kernels_mistral5_common.cuh"
#include "kestrel_glimmer_ext_v1.h"

#include <cstdint>

namespace kestrel_nvidia {

namespace {

__device__ __forceinline__ double glimmer_warp_sum_f64(double value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xFFFFFFFFu, value, offset);
    }
    return value;
}

__device__ __forceinline__ void glimmer_map_token(
    const GlimmerAttentionParams& p,
    uint64_t token,
    uint64_t* seq_out,
    uint64_t* abs_pos_out) {
    if (p.decode != 0) {
        *seq_out = token;
        *abs_pos_out = static_cast<uint64_t>(p.seq_lens[token]) - 1ull;
        return;
    }
    uint64_t cursor = 0;
    for (uint64_t seq = 0; seq < p.num_seqs; ++seq) {
        const uint64_t qlen = static_cast<uint64_t>(p.query_lens[seq]);
        if (token < cursor + qlen) {
            const uint64_t seq_len = static_cast<uint64_t>(p.seq_lens[seq]);
            *seq_out = seq;
            *abs_pos_out = seq_len - qlen + (token - cursor);
            return;
        }
        cursor += qlen;
    }
    *seq_out = 0;
    *abs_pos_out = 0;
}

/* Decodes element `lane` of 32-element group `group` from a canonical
 * quantized row (scales at [groups*2] prefix, data after it). */
__device__ __forceinline__ float glimmer_decode_elem(
    const uint8_t* row,
    const GlimmerAttentionParams& p,
    uint64_t group,
    unsigned lane) {
    const uint16_t bits = static_cast<uint16_t>(
        static_cast<uint16_t>(row[group * 2ull]) |
        (static_cast<uint16_t>(row[group * 2ull + 1ull]) << 8u));
    const float scale = m5_f16_bits_to_f32(bits);
    const uint8_t* data =
        row + p.groups * 2ull + group * p.data_bytes_per_group;
    if (p.quant_kind == KESTREL_GLIMMER_KV_QUANT_INT8) {
        const int8_t code = static_cast<int8_t>(data[lane]);
        return static_cast<float>(code) * scale;
    }
    if (p.quant_kind == KESTREL_GLIMMER_KV_QUANT_FP8) {
        return m5_e4m3_decode(data[lane]) * scale;
    }
    const uint8_t byte = data[lane >> 1u];
    const uint32_t nibble =
        (lane & 1u) != 0u ? ((byte >> 4u) & 0x0Fu) : (byte & 0x0Fu);
    const int32_t signed_value = static_cast<int32_t>((nibble ^ 8u)) - 8;
    return static_cast<float>(signed_value) * scale;
}

__device__ __forceinline__ double glimmer_merge_weight(double warp_m,
                                                       double max_m) {
    if (isinf(max_m) && max_m > 0.0) {
        return (isinf(warp_m) && warp_m > 0.0) ? 1.0 : 0.0;
    }
    if (isinf(warp_m) && warp_m < 0.0) {
        return max_m == -INFINITY ? 1.0 : 0.0;
    }
    if (max_m == -INFINITY) {
        return 1.0;
    }
    return exp(warp_m - max_m);
}

template <int WARPS>
__global__ void glimmer_paged_attention_quant_kernel(
    GlimmerAttentionParams p) {
    extern __shared__ double smem[];
    const uint64_t hd = p.head_dim;
    double* s_acc = smem;
    double* s_q = s_acc + static_cast<uint64_t>(WARPS) * hd;
    double* s_m = s_q + hd;
    double* s_l = s_m + WARPS;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const uint64_t pairs = p.num_tokens * p.num_q_heads;
    const uint64_t grid_stride = static_cast<uint64_t>(gridDim.x);
    const uint64_t kv_group = p.num_q_heads / p.num_kv_heads;
    for (uint64_t pair = blockIdx.x; pair < pairs; pair += grid_stride) {
        const uint64_t token = pair / p.num_q_heads;
        const uint64_t head = pair % p.num_q_heads;
        uint64_t seq = 0;
        uint64_t abs_pos = 0;
        glimmer_map_token(p, token, &seq, &abs_pos);
        const uint64_t upper = abs_pos + 1ull;
        uint64_t lower = 0;
        if (p.sliding_window > 0) {
            const uint64_t window =
                static_cast<uint64_t>(p.sliding_window);
            lower = (upper > window) ? (upper - window) : 0;
        }
        const uint64_t out_base = (token * p.num_q_heads + head) * hd;
        __syncthreads();
        if (upper <= lower) {
            for (uint64_t d = tid; d < hd; d += blockDim.x) {
                m5_store_f32(p.dtype, p.out, out_base + d, 0.0f);
            }
            continue;
        }
        for (uint64_t d = tid; d < hd; d += blockDim.x) {
            s_q[d] = static_cast<double>(
                m5_load_f32(p.dtype, p.q, out_base + d));
        }
        for (uint64_t index = tid;
             index < static_cast<uint64_t>(WARPS) * hd;
             index += blockDim.x) {
            s_acc[index] = 0.0;
        }
        __syncthreads();
        const uint64_t kvh = head / kv_group;
        const uint64_t seq_row = seq * p.max_blocks;
        double m = -INFINITY;
        double l = 0.0;
        for (uint64_t position = lower + warp; position < upper;
             position += WARPS) {
            const uint64_t block_pos = position / p.block_size;
            const uint64_t offset = position % p.block_size;
            const int32_t block_id = p.block_table[seq_row + block_pos];
            const uint64_t row_index =
                (static_cast<uint64_t>(block_id) * p.block_size + offset) *
                    p.num_kv_heads +
                kvh;
            const uint64_t cache_offset = row_index * p.row_bytes;
            const uint8_t* k_row = p.k_cache + cache_offset;
            double dot = 0.0;
            uint64_t group = 0;
            for (uint64_t d = lane; d < hd; d += 32, ++group) {
                const float k_value = glimmer_decode_elem(k_row, p, group, lane);
                dot += s_q[d] * static_cast<double>(k_value);
            }
            const double score =
                glimmer_warp_sum_f64(dot) *
                static_cast<double>(p.softmax_scale);
            double new_m = m;
            double alpha = 0.0;
            double beta = 0.0;
            if (isinf(score) && score > 0.0) {
                new_m = score;
                if (isinf(m) && m > 0.0) {
                    alpha = 1.0;
                    beta = 1.0;
                } else {
                    alpha = 0.0;
                    beta = 1.0;
                }
            } else if (isinf(m) && m > 0.0) {
                new_m = m;
                alpha = 1.0;
                beta = 0.0;
            } else if (score == -INFINITY && m == -INFINITY) {
                new_m = -INFINITY;
                alpha = 0.0;
                beta = 1.0;
            } else {
                new_m = fmax(m, score);
                alpha = (m == -INFINITY) ? 0.0 : exp(m - new_m);
                beta = exp(score - new_m);
            }
            l = l * alpha + beta;
            m = new_m;
            const uint8_t* v_row = p.v_cache + cache_offset;
            group = 0;
            for (uint64_t d = lane; d < hd; d += 32, ++group) {
                const float v_value =
                    glimmer_decode_elem(v_row, p, group, lane);
                const uint64_t index =
                    static_cast<uint64_t>(warp) * hd + d;
                s_acc[index] =
                    s_acc[index] * alpha + beta * static_cast<double>(v_value);
            }
        }
        if (lane == 0u) {
            s_m[warp] = m;
            s_l[warp] = l;
        }
        __syncthreads();
        double max_m = -INFINITY;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            max_m = fmax(max_m, s_m[w]);
        }
        double denom = 0.0;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            denom += s_l[w] * glimmer_merge_weight(s_m[w], max_m);
        }
        for (uint64_t d = tid; d < hd; d += blockDim.x) {
            double numer = 0.0;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) {
                const double weight = glimmer_merge_weight(s_m[w], max_m);
                numer += s_acc[static_cast<uint64_t>(w) * hd + d] * weight;
            }
            const double value = denom > 0.0 ? numer / denom : 0.0;
            m5_store_f32(p.dtype, p.out, out_base + d,
                         static_cast<float>(value));
        }
        __syncthreads();
    }
}

KestrelStatus require_glimmer_attention_dtype(uint32_t dtype) {
    if (dtype == KESTREL_DTYPE_F32 || dtype == KESTREL_DTYPE_F16 ||
        dtype == KESTREL_DTYPE_BF16) {
        return KESTREL_OK;
    }
    return KESTREL_ERR_UNSUPPORTED;
}

template <int WARPS>
KestrelStatus launch_glimmer_attention_typed(
    const GlimmerAttentionParams& p_ref,
    cudaStream_t stream) {
    GlimmerAttentionParams p = p_ref;
    const uint64_t shared_floats =
        static_cast<uint64_t>(WARPS) * p.head_dim + p.head_dim +
        static_cast<uint64_t>(2 * WARPS);
    const uint64_t shared_bytes = shared_floats * sizeof(double);
    const size_t max_shared = current_device_max_dynamic_shared_bytes();
    if (shared_bytes > static_cast<uint64_t>(max_shared)) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    const uint64_t pairs = p.num_tokens * p.num_q_heads;
    const unsigned blocks =
        pairs > 65535ull ? 65535u : static_cast<unsigned>(pairs);
    auto kernel = glimmer_paged_attention_quant_kernel<WARPS>;
    static thread_local DynamicSharedKernelCache shared_cache{};
    KestrelStatus status = ensure_kernel_dynamic_shared(
        reinterpret_cast<const void*>(kernel),
        static_cast<size_t>(shared_bytes), max_shared, &shared_cache);
    if (status != KESTREL_OK) {
        return status;
    }
    kernel<<<blocks, WARPS * 32, static_cast<size_t>(shared_bytes), stream>>>(p);
    return check_kernel_launch();
}

}  // namespace

KestrelStatus launch_glimmer_paged_attention_quant(
    const GlimmerAttentionParams& params,
    cudaStream_t stream) {
    KestrelStatus status = require_glimmer_attention_dtype(params.dtype);
    if (status != KESTREL_OK) {
        return status;
    }
    if (params.num_tokens == 0) {
        return KESTREL_OK;
    }
    const size_t max_shared = current_device_max_dynamic_shared_bytes();
    if (params.dtype == KESTREL_DTYPE_BF16 &&
        params.quant_kind == KESTREL_GLIMMER_KV_QUANT_W4 &&
        params.num_seqs == 1 && params.head_dim == 128 &&
        params.block_size == 16 && params.row_bytes == 72 &&
        params.groups == 4 && params.data_bytes_per_group == 16) {
        const uint64_t pairs = params.num_tokens * params.num_q_heads;
        const unsigned blocks = pairs > 4ull * 65535 ? 65535u :
            static_cast<unsigned>((pairs + 3) / 4);
        if (pairs <= 1024) {
            glimmer_attention_w4_128<8><<<static_cast<unsigned>(pairs), 256, 0, stream>>>(params);
        } else {
            glimmer_attention_w4_128<1><<<blocks, 128, 0, stream>>>(params);
        }
        return check_kernel_launch();
    }
    const uint64_t shared4 =
        (5ull * params.head_dim + 8ull) * sizeof(double);
    if (shared4 <= static_cast<uint64_t>(max_shared)) {
        return launch_glimmer_attention_typed<4>(params, stream);
    }
    const uint64_t shared1 =
        (2ull * params.head_dim + 2ull) * sizeof(double);
    if (shared1 <= static_cast<uint64_t>(max_shared)) {
        return launch_glimmer_attention_typed<1>(params, stream);
    }
    return KESTREL_ERR_UNSUPPORTED;
}

}  // namespace kestrel_nvidia